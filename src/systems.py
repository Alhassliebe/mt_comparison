"""Wrappers of systems A1, A2 (NMT), B and C (Qwen3-4B without and with thinking).

Every system has a `name`, a `config()` (saved next to the outputs) and `translate(sources) -> list[dict]`
with at least 'hyp', 'gen_tokens' and 'seconds' (per segment), as required by the loop in run.py.
"""

import gc
import re
import time

import pysbd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.agent_translation import chat_generate

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def empty_cache() -> None:
    """Call after `del model`: one large model at a time fits on a T4."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---- A1, A2: encoder-decoder NMT ------------------------------------------------------------------------------

def load_seq2seq(model_id: str):
    """Load an encoder-decoder model, including OPUS-MT checkpoints saved in the legacy (pre-1.6) torch format.

    opus-mt-ru-en only ships a legacy pytorch_model.bin, which torch >= 2.6 refuses to open with weights_only=True
    (the default used by transformers). The file comes from the official Helsinki-NLP repository, so we load it
    with weights_only=False into a model built from its config.
    """
    try:
        return AutoModelForSeq2SeqLM.from_pretrained(model_id)
    except OSError:
        from huggingface_hub import hf_hub_download
        from transformers import AutoConfig
        state_dict = torch.load(hf_hub_download(model_id, "pytorch_model.bin"), map_location="cpu",
                                weights_only=False)
        model = AutoModelForSeq2SeqLM.from_config(AutoConfig.from_pretrained(model_id))
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        model.tie_weights()
        # Only buffers and tied embeddings may be missing; anything else means a wrong checkpoint.
        missing = [k for k in missing if "embed_positions" not in k and "lm_head" not in k and "embed_tokens" not in k]
        if missing or unexpected:
            raise RuntimeError(f"{model_id}: missing {missing}, unexpected {unexpected}")
        return model


class NMTTranslator:
    """OPUS-MT (A1) or NLLB-200 (A2), translating each paragraph whole or sentence by sentence."""

    def __init__(self, name: str, model_id: str, src_lang: str | None = None, split_sentences: bool = False,
                 pysbd_lang: str = "ru", batch_size: int = 16, num_beams: int = 4, max_new_tokens: int = 512):
        self.name, self.model_id, self.src_lang = name, model_id, src_lang
        self.split_sentences, self.pysbd_lang = split_sentences, pysbd_lang
        self.batch_size, self.num_beams, self.max_new_tokens = batch_size, num_beams, max_new_tokens
        # NLLB needs the source language on the tokenizer and English forced as the first generated token.
        self.tok = AutoTokenizer.from_pretrained(model_id, **({"src_lang": src_lang} if src_lang else {}))
        self.model = load_seq2seq(model_id).to(DEVICE).eval()
        self.forced_bos = self.tok.convert_tokens_to_ids("eng_Latn") if src_lang else None
        self.segmenter = pysbd.Segmenter(language=pysbd_lang, clean=False) if split_sentences else None

    def config(self) -> dict:
        return {"model": self.model_id, "src_lang": self.src_lang, "split_sentences": self.split_sentences,
                "decoding": {"num_beams": self.num_beams, "max_new_tokens": self.max_new_tokens},
                "batch_size": self.batch_size, "device": DEVICE}

    def _units(self, source: str) -> list[list[str]]:
        """Lines of the source, each line cut into sentences if split_sentences (line breaks are kept)."""
        lines = source.split("\n")
        if not self.segmenter:
            return [[line] for line in lines]
        return [[s.strip() for s in self.segmenter.segment(line) if s.strip()] or [line] for line in lines]

    def _generate(self, texts: list[str]) -> tuple[list[str], list[int]]:
        hyps, n_tokens = [], []
        for b in range(0, len(texts), self.batch_size):
            batch = texts[b:b + self.batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
            extra = {"forced_bos_token_id": self.forced_bos} if self.forced_bos is not None else {}
            with torch.inference_mode():
                out = self.model.generate(**enc, num_beams=self.num_beams, max_new_tokens=self.max_new_tokens,
                                          **extra)
            hyps += self.tok.batch_decode(out, skip_special_tokens=True)
            # Generated tokens: position 0 is the decoder start token, padding comes after the end of shorter outputs.
            n_tokens += [int((row[1:] != self.tok.pad_token_id).sum()) for row in out]
        return hyps, n_tokens

    def translate(self, sources: list[str]) -> list[dict]:
        t0 = time.time()
        units = [self._units(s) for s in sources]
        flat = [sent for doc in units for line in doc for sent in line if sent.strip()]
        hyps, n_tokens = self._generate(flat) if flat else ([], [])
        results, k = [], 0
        for doc in units:
            lines_out, tokens = [], 0
            for line in doc:
                parts = []
                for sent in line:
                    if sent.strip():
                        parts.append(hyps[k])
                        tokens += n_tokens[k]
                        k += 1
                lines_out.append(" ".join(parts))
            results.append({"hyp": "\n".join(lines_out).strip(), "gen_tokens": tokens})
        secs = (time.time() - t0) / max(len(sources), 1)
        return [{**r, "seconds": secs} for r in results]


# ---- B, C: decoder-only LLM -----------------------------------------------------------------------------------

# The same instruction is used for B and C, so that the comparison B vs C only measures the effect of thinking.
LLM_PROMPT = """You are a professional translator. Translate the {lang} text below into English.
- Keep the meaning complete: do not add, drop or summarise anything.
- Keep the register and tone of the original, and its formatting (line breaks, quotation marks, lists).
- Use the established English terms for technical and medical vocabulary, and the usual English spelling of names.
Output only the English translation, without any comment.

{lang} text:
{text}"""

_PREFIX = re.compile(r"^\s*(english translation|translation|english)\s*:\s*", re.I)


def clean_llm_output(text: str) -> str:
    """Remove the wrappers the model sometimes adds around its answer ('Translation:', tags)."""
    text = re.sub(r"</?translation>", "", text)
    text = _PREFIX.sub("", text)
    return text.strip()


class LLMTranslator:
    """Qwen3-4B in one call per segment, thinking disabled (B) or enabled (C), with the same weights."""

    def __init__(self, name: str, tok, model, lang_name: str, enable_thinking: bool, max_new_tokens: int,
                 batch_size: int = 8, prompt: str = LLM_PROMPT, keep_thinking: bool = True):
        self.name, self.tok, self.model, self.lang_name = name, tok, model, lang_name
        self.enable_thinking, self.max_new_tokens, self.batch_size = enable_thinking, max_new_tokens, batch_size
        self.prompt, self.keep_thinking = prompt, keep_thinking

    def config(self) -> dict:
        decoding = ({"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20} if self.enable_thinking
                    else {"do_sample": False})  # values hard-coded in chat_generate (Qwen3 recommendations)
        return {"model": getattr(self.model, "name_or_path", "Qwen/Qwen3-4B"), "enable_thinking": self.enable_thinking,
                "max_new_tokens": self.max_new_tokens, "decoding": decoding, "batch_size": self.batch_size,
                "dtype": str(self.model.dtype), "prompt": self.prompt}

    def translate(self, sources: list[str]) -> list[dict]:
        t0 = time.time()
        messages = [[{"role": "user", "content": self.prompt.format(lang=self.lang_name, text=s)}] for s in sources]
        outs = chat_generate(self.tok, self.model, messages, enable_thinking=self.enable_thinking,
                             max_new_tokens=self.max_new_tokens, batch_size=self.batch_size)
        secs = (time.time() - t0) / max(len(sources), 1)
        results = []
        for o in outs:
            # With thinking, a truncated output has no answer at all: hyp stays empty and is counted later.
            trace = {"truncated": o["truncated"], "raw": o["content"]}
            if self.enable_thinking and self.keep_thinking:
                trace["thinking"] = o["thinking"]
            results.append({"hyp": clean_llm_output(o["content"]), "gen_tokens": o["n_tokens"], "seconds": secs,
                            "trace": trace})
        return results


# ---- second opinion for the agent ------------------------------------------------------------------------------

def cached_translations(split: str, system_name: str, fallback=None):
    """Return a function sources -> hyps that reads an existing output file (e.g. A2's), by source text.

    The agent gets NLLB's translation as a second opinion without keeping NLLB in GPU memory next to Qwen.
    Sources not found in the file are translated with `fallback` (a system), if given.
    """
    from src.data import load_split, read_jsonl
    from src.run import output_path
    data = load_split(split)
    hyp_by_id = {r["id"]: r["hyp"] for r in read_jsonl(output_path(split, system_name))}
    by_source = {src: hyp_by_id[i] for i, src in zip(data["id"], data["source"]) if i in hyp_by_id}

    def second_opinion(sources: list[str]) -> list[str]:
        missing = [s for s in sources if s not in by_source]
        if missing and fallback is not None:
            for s, out in zip(missing, fallback.translate(missing)):
                by_source[s] = out["hyp"]
        return [by_source.get(s, "") for s in sources]

    return second_opinion
