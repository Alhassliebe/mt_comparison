# From neural MT to agentic translation

Building and evaluating six machine translation systems **into English**, on two kinds of text: a specialised (health) text and a literary text. The goal is to find out which system works best for which kind of text, at what cost, and how confident we can be in the conclusions.

## Systems

| ID | Paradigm | Model |
|----|----------|-------|
| A1 | Bilingual NMT | `Helsinki-NLP/opus-mt-<lang>-en` (or `opus-mt-mul-en`) |
| A2 | Multilingual NMT | `facebook/nllb-200-distilled-600M` |
| B  | LLM, zero-shot | `Qwen/Qwen3-4B`, thinking disabled |
| C  | LLM with reasoning | `Qwen/Qwen3-4B`, thinking enabled |
| D  | Agentic workflow with tools | draft → critic + second opinion (A2) + quality estimation (CometKiwi) → refine → verify |
| D0 | Ablation of D | same workflow, no tools, a single round |

## Data

- **Specialised:** [TICO-19](https://tico-19.github.io/) (COVID-19 texts, PubMed documents kept when there are enough).
- **Literary:** the literary domain of [WMT24++](https://huggingface.co/datasets/google/wmt24pp).

Both test sets were translated *from* English, so the English reference is the original text and the source is a translation. Both are public, so contamination is possible. These caveats are discussed in the report.

Dev: 10 segments per text type, used for all design choices. Test: 50 segments per text type, run once with frozen settings.

## Repository layout

```
src/
  create_datasets.py     # builds data/<lang>/{dev,test}.jsonl (provided with the assignment)
  agent_translation.py   # LLM helpers and the agentic translator D/D0 (provided with the assignment)
data/                    # generated, not tracked
outputs/<lang>/<split>/  # one JSONL file per system, plus settings.json
```

## Running

Everything runs on a free Colab T4 GPU.

1. Install the dependencies (`pip install -r requirements.txt`) and restart the runtime.
2. Store a Hugging Face token as the Colab secret `HF_TOKEN` and accept the licence of [`Unbabel/wmt22-cometkiwi-da`](https://huggingface.co/Unbabel/wmt22-cometkiwi-da).
3. Set `LANG` in `src/create_datasets.py` and run it to build the data.

## Status

Work in progress.
