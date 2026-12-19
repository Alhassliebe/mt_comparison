# Agentic translation (X → English)
# Provides: load_llm(), chat_generate(), make_cometkiwi_qe() and AgenticTranslator,
# whose .translate(sources) follows the interface of Task 2.
import json, re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LLM_ID = "Qwen/Qwen3-4B"   # thinking mode can be switched on/off with the same weights

def load_llm(model_id=LLM_ID):
    major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
    dtype = torch.bfloat16 if major >= 8 else (torch.float16 if major else torch.float32)  # T4: fp16
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype,
                                                 device_map="cuda" if major else None).eval()
    return tok, model

def chat_generate(tok, model, messages_list, enable_thinking=False, max_new_tokens=768, batch_size=8):
    # Batched chat generation. Returns, in input order: {"content", "thinking", "n_tokens", "truncated"}.
    think_end = tok.convert_tokens_to_ids("</think>") if "</think>" in tok.get_vocab() else None
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=enable_thinking) for m in messages_list]
    decoding = (dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if enable_thinking
                else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))  # longest first
    results = [None] * len(prompts)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **decoding)
        for k, ids in zip(idx, out[:, enc["input_ids"].shape[1]:].tolist()):
            ids = [t for t in ids if t != tok.pad_token_id]
            n, thinking = len(ids), ""
            if enable_thinking:
                if think_end in ids:
                    cut = n - 1 - ids[::-1].index(think_end)
                    thinking = tok.decode(ids[:cut], skip_special_tokens=True).replace("<think>", "").strip()
                    ids = ids[cut + 1:]
                else:   # ran out of tokens while thinking: no answer
                    results[k] = {"content": "", "thinking": tok.decode(ids, skip_special_tokens=True),
                                  "n_tokens": n, "truncated": True}
                    continue
            results[k] = {"content": tok.decode(ids, skip_special_tokens=True).strip(), "thinking": thinking,
                          "n_tokens": n, "truncated": n >= max_new_tokens}
    return results

def make_cometkiwi_qe(model_name="Unbabel/wmt22-cometkiwi-da", batch_size=16):
    # Reference-free quality estimation tool (gated model: accept its licence on Hugging Face first).
    from comet import download_model, load_from_checkpoint
    qe_model = load_from_checkpoint(download_model(model_name))
    def qe(srcs, hyps):
        data = [{"src": s, "mt": h if h.strip() else "-"} for s, h in zip(srcs, hyps)]
        out = qe_model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0,
                               progress_bar=False)
        return [float(x) for x in out.scores]
    return qe

# ---- prompts --------------------------------------------------------------------------------
def draft_messages(src, lang_name):
    return [{"role": "user", "content":
             f"Translate the following {lang_name} text into English. Preserve meaning, register and "
             f"formatting. Answer with the English translation only.\n\n{lang_name} text:\n{src}"}]

def critic_messages(src, hyp, lang_name, second=None):
    second_block = (f"\n\nAn independent machine translation of the same source (it may contain its own "
                    f"errors; use it only to spot possible problems):\n<other_translation>\n{second}\n"
                    f"</other_translation>") if second else ""
    user = f'''Review the English translation of the {lang_name} source text below.

<source>
{src}
</source>

<translation>
{hyp}
</translation>{second_block}

List every translation error: the erroneous English span (copied exactly), a category (accuracy/mistranslation, accuracy/omission, accuracy/addition, accuracy/untranslated, fluency/grammar, style/awkward, terminology, register, other), a severity (minor, major or critical) and a concrete suggestion.
Answer with JSON only: {{"errors": [{{"span": "...", "category": "...", "severity": "major", "suggestion": "..."}}]}}
Answer {{"errors": []}} if the translation has no error.'''
    return [{"role": "user", "content": user}]

def refine_messages(src, hyp, errors, lang_name, qe=None):
    feedback = "\n".join(f"- [{e.get('severity', '?')}] {e.get('category', '?')}: «{e.get('span', '')}» → "
                         f"{e.get('suggestion', '')}" for e in errors) or \
               "- No specific error was listed, but the automatic quality estimate is low."
    qe_txt = f"\nAn automatic quality-estimation tool scores the current translation {qe:.3f} (0–1)." if qe is not None else ""
    user = f'''Improve the English translation of the {lang_name} source text using the reviewer's feedback. Fix real errors only; leave correct parts unchanged; keep the formatting.

<source>
{src}
</source>

<current_translation>
{hyp}
</current_translation>

Reviewer's feedback:
{feedback}{qe_txt}

Output only the improved translation, inside <translation></translation> tags.'''
    return [{"role": "user", "content": user}]

def parse_errors(text):
    # List of error dicts, [] if none, None if the JSON could not be parsed.
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    for candidate in (m.group(0), re.sub(r",\s*([\]}])", r"\1", m.group(0))):
        try:
            obj = json.loads(candidate)
            return [e for e in obj.get("errors", []) if isinstance(e, dict)] if isinstance(obj, dict) else []
        except json.JSONDecodeError:
            continue
    return None

def extract_translation(text):
    found = re.findall(r"<translation>\s*(.*?)\s*</translation>", text, flags=re.S)
    if found:
        return found[-1].strip()
    return re.sub(r"</?translation>", "", text).strip()

# ---- the agent --------------------------------------------------------------------------------
class AgenticTranslator:
    """Draft → estimate (critic + optional second opinion + optional QE) → refine → verify, ≤ max_rounds.

    second_opinion_fn(list[str]) -> list[str]: another system's English output (e.g. your NLLB wrapper).
    qe_fn(srcs, hyps) -> list[float]: reference-free quality estimation (e.g. make_cometkiwi_qe()).
    """
    def __init__(self, tok, model, lang_name, name="D_agent", second_opinion_fn=None, qe_fn=None,
                 max_rounds=2, qe_threshold=0.80, refine_only_serious=True, select_by_qe=True, batch_size=8):
        self.tok, self.model, self.lang_name, self.name = tok, model, lang_name, name
        self.second_opinion_fn, self.qe_fn = second_opinion_fn, qe_fn
        self.max_rounds, self.qe_threshold = max_rounds, qe_threshold
        self.refine_only_serious, self.select_by_qe, self.batch_size = refine_only_serious, select_by_qe, batch_size

    def _gen(self, messages):
        return chat_generate(self.tok, self.model, messages, batch_size=self.batch_size)

    def translate(self, sources):
        t0, n = time.time(), len(sources)
        drafts = self._gen([draft_messages(s, self.lang_name) for s in sources])
        current = [d["content"] for d in drafts]
        tokens = [d["n_tokens"] for d in drafts]
        second = self.second_opinion_fn(sources) if self.second_opinion_fn else [None] * n
        qe_cur = self.qe_fn(sources, current) if self.qe_fn else [None] * n
        traces = [{"draft": c, "qe_draft": q, "rounds": []} for c, q in zip(current, qe_cur)]
        active = list(range(n))
        for r in range(self.max_rounds):
            if not active:
                break
            # ESTIMATE
            crit = self._gen([critic_messages(sources[i], current[i], self.lang_name, second[i]) for i in active])
            to_refine = []
            for j, i in enumerate(active):
                errs = parse_errors(crit[j]["content"])
                tokens[i] += crit[j]["n_tokens"]
                serious = [e for e in (errs or []) if str(e.get("severity", "")).lower() in ("major", "critical")]
                low_qe = qe_cur[i] is not None and qe_cur[i] < self.qe_threshold
                # DECIDE
                need = bool(serious) or low_qe or (not self.refine_only_serious and bool(errs))
                traces[i]["rounds"].append({"errors": errs, "parse_failed": errs is None,
                                            "qe_before": qe_cur[i], "decision": "refine" if need else "accept"})
                if need:
                    to_refine.append((i, errs or []))
            if not to_refine:
                break
            # REFINE
            ref = self._gen([refine_messages(sources[i], current[i], e, self.lang_name, qe_cur[i])
                             for i, e in to_refine])
            cands = [extract_translation(o["content"]) for o in ref]
            # VERIFY
            qe_new = self.qe_fn([sources[i] for i, _ in to_refine], cands) if self.qe_fn else [None] * len(cands)
            next_active = []
            for (i, _), cand, q, o in zip(to_refine, cands, qe_new, ref):
                tokens[i] += o["n_tokens"]
                rec = traces[i]["rounds"][-1]
                rec.update(candidate=cand, qe_candidate=q)
                if not cand.strip():
                    rec["outcome"] = "rejected_empty"
                elif self.select_by_qe and q is not None and qe_cur[i] is not None and q < qe_cur[i]:
                    rec["outcome"] = "rejected_by_qe"
                else:
                    rec["outcome"] = "accepted"
                    current[i], qe_cur[i] = cand, (q if q is not None else qe_cur[i])
                    next_active.append(i)
            active = next_active
        secs = (time.time() - t0) / max(n, 1)
        return [{"hyp": current[i], "gen_tokens": tokens[i], "seconds": secs,
                 "trace": {**traces[i], "final": current[i], "changed": current[i] != traces[i]["draft"]}}
                for i in range(n)]

# ---- usage --------------------------------------------------------------------------------------
# tok, llm = load_llm()
# qe = make_cometkiwi_qe()                       # optional tool
# agent = AgenticTranslator(tok, llm, "French", second_opinion_fn=my_nllb_hyps, qe_fn=qe)
# outputs = agent.translate(["Le patient présente une toux sèche depuis trois jours."])
# ablation without tools:
# agent0 = AgenticTranslator(tok, llm, "French", name="D0_reflection", max_rounds=1,
#                            refine_only_serious=False, select_by_qe=False)
