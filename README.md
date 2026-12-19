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
mt_comparison.ipynb      main notebook: Tasks 1 to 5 in order (Colab, T4 GPU)
src/create_datasets.py   builds data/ru/{dev,test}.jsonl (provided with the assignment, LANG = "ru")
src/agent_translation.py LLM helpers and the agentic translator D/D0 (provided with the assignment)
src/data.py              paths and loading of the splits
src/run.py               generic translation loop: resume, error handling, settings.json
src/systems.py           wrappers of A1, A2 (NMT) and B, C (Qwen3-4B), second opinion for the agent
src/evaluate.py          BLEU, chrF++, COMET-22, CometKiwi-22, paired bootstrap, sanity checks, human evaluation sheet
src/analysis.py          thinking traces of C, behaviour of the agent
data/ru/                 evaluation data (20 dev and 100 test segments)
outputs/ru/<split>/      one JSONL file per system, plus settings.json
results/                 segment scores, tables, human evaluation, metric signatures
report/                  report
```

## Running

[Open the notebook in Colab](https://colab.research.google.com/github/Alhassliebe/mt_comparison/blob/main/mt_comparison.ipynb)
with a T4 GPU.

1. Store a Hugging Face token as the Colab secret `HF_TOKEN` and accept the licence of
   [`Unbabel/wmt22-cometkiwi-da`](https://huggingface.co/Unbabel/wmt22-cometkiwi-da).
2. Run the first cell: it installs the dependencies and restarts the runtime. Then run all cells.

The notebook keeps `data/`, `outputs/` and `results/` in `MyDrive/mt_comparison` on Google Drive. A system whose
output file is complete is skipped, so after a disconnection the notebook can simply be run again.
The NMT outputs (A1, A2) in the repository were produced on CPU; the LLM systems need the GPU.

Locally: `pip install -r requirements.txt`, then `python src/create_datasets.py` from the repository root.

## Status

Data, NMT systems (A1, A2), loop, wrappers and evaluation code are done; the LLM systems (B, C, D, D0) and the
evaluation on test are run from the notebook.
