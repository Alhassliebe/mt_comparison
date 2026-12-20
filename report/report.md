---
title: "From neural MT to agentic translation: six systems for Russian → English"
author: "Alena Muravyeva"
date: "Machine translation (G. Wisniewski), M2 Computational Linguistics, Université Paris Cité, December 2026"
---

Code, data, outputs and the executed notebook: <https://github.com/Alhassliebe/mt_comparison>.

# 1 Task 0: the paradigms in our own words

Written before any run; revised after the results (Section 6).

| | A1 bilingual NMT (OPUS-MT ru-en) | A2 multilingual NMT (NLLB-200 600M) | B LLM (Qwen3-4B, no thinking) | C reasoning LLM (Qwen3-4B, thinking) | D agentic workflow |
|---|---|---|---|---|---|
| Training data | parallel ru–en sentences from OPUS (public corpora: subtitles, EU and UN texts, web crawls) | parallel data for 200 languages: public bitext, mined sentence pairs and back-translations; English-centric | tens of trillions of tokens of mostly monolingual web text, English-dominant, many languages; then instruction data | same weights as B; post-training also on long reasoning traces | no training of its own: B's model plus NLLB (A2) and CometKiwi (trained on human quality judgements) |
| Objective | cross-entropy of the target sentence given the source | same, many directions, then distillation from a larger model | next-token prediction, then supervised instruction tuning and RL | same, with "thinking" before the answer | none; a hand-written loop of prompts |
| What it sees | one sentence (or our segment), no context | one sentence, language codes | an instruction and the whole segment | the same, plus its own reasoning | the source, its draft, NLLB's output, a QE score, its own critique |
| Control at translation time | decoding only (beam size, length) | source/target language codes, decoding | prompt: register, glossary, context, output format | prompt, thinking on/off, token budget | prompts, number of rounds, QE threshold, which tools |
| Expected strengths | fast, cheap, faithful on sentences like its training data | robust across languages, fast, rarely adds content | fluent idiomatic English, handles paragraphs and context | ambiguous or terminology-heavy sentences | catches omissions and mistranslations of B's draft |
| Expected failures | literal, unidiomatic style; errors on long paragraphs; names | literal, omissions on long inputs, poor on rare names | fluent omissions and additions, hard to spot; output format | truncation before the answer, over-thinking, cost | "fixing" correct text, cost ×3–5, over-fitting its own QE metric |

**Where does an LLM's ability to translate come from?** From bilingual text that happens to be in the pre-training
data (parallel pages, quotations with translations, multilingual Wikipedia) and from the shared representations
learnt over many languages, which let the model align meanings across languages without explicit pairs. Instruction
tuning then contains translation examples, which teach the task format rather than the knowledge itself.

**Why could NLLB beat a 4B LLM for a low-resource language, and lose for French → English?** NLLB was built for
low-resource languages: mined and back-translated data give it millions of pairs where a general LLM saw only a few
pages, and all its capacity goes to translation. For French (and Russian), a 4B LLM has seen enough text in both
languages to translate well, and its much larger English language model gives more fluent, idiomatic output than a
600M-parameter NMT model.

**Why is translating into English easier for an LLM?** Generation is the hard part: the model must produce fluent
text in the target language, and English dominates its training data. Understanding the source only needs reading
competence, which is learnt from less data. Into English, the weak language is on the input side.

**What can an agentic workflow add, and at what cost?** It adds steps that training cannot: checking the output
against the source, consulting another system, using an external quality estimate, and revising. It costs several
model calls per segment (here up to five generations plus NLLB and CometKiwi), so roughly three to five times B's
tokens and time. The LLM and NLLB needed training data (and CometKiwi needed human quality judgements); the critic,
the refinement and the decision rules only need prompts and code.

**Which errors matter most?** In a medical text: accuracy errors (mistranslated terms, negation, doses, omitted
conditions), which can mislead a reader; NMT is expected to make terminology and literal errors, LLMs fluent
omissions or additions that a reader will not notice. In a novel: register, tone, dialogue and names, and a coherent
style; NMT is expected to produce literal, flat prose, LLMs to smooth or explain away the text.

**How the agent works (Appendix C).** `AgenticTranslator.translate` processes a batch in five modules. (1) *Draft*:
Qwen3-4B translates each source (greedy, no thinking). (2) *Estimate*: a critic prompt asks the same model to list
errors as JSON (span, category, severity, suggestion); it may see NLLB's translation as a second opinion, and
CometKiwi scores the current translation. (3) *Decide*: a segment is refined if the critic reports a major or
critical error or if the QE score is below 0.80 (D0: any error). (4) *Refine*: the model rewrites the translation
from the feedback and the score. (5) *Verify*: the candidate is kept only if it is not empty and its QE score is not
lower than the current one (not in D0). Accepted segments go through another round, at most two. Following
Anthropic (2024), this is a **workflow** rather than an agent: the model fills in each step, but the sequence of
steps, the tools and the stopping rule are fixed by the code. It can improve quality because errors are checked
against the source by a second pass, the external tools give a signal independent of the model's own judgement,
and the QE gate rejects revisions that make the translation worse.

# 2 Data (Task 1)

The source language is Russian. `src/create_datasets.py` (Appendix B) builds the data with seed 42 (Table 1).

| | Segments | Documents | Source words | Reference words | Origins |
|---|---|---|---|---|---|
| Specialised, dev | 10 | 2 | 17.8 | 17.6 | PubMed 8, CMU dialogue 2 |
| Specialised, test | 50 | 5 | 17.9 | 18.6 | PubMed 43, CMU dialogue 7 |
| Literary, dev | 10 | 1 | 37.0 | 44.0 | WMT24++ literary |
| Literary, test | 50 | 7 | 29.0 | 33.8 | WMT24++ literary |

Table 1. Evaluation data (mean lengths in words). Literary dev and test come from different documents.

Specialised segments are single sentences from a UK COVID-19 surveillance protocol and a doctor–patient dialogue:
medical and administrative terminology, acronyms, long nested clauses. Literary segments are paragraphs of fantasy
fiction: invented names and words, informal dialogue, long sentences. The 50 literary test segments come from only
7 documents and the dev segments from a single one, which limits what the literary results can show.

Reading dev source against reference shows that **the Russian does not always say what the English says**, since it
was translated from it: "primary care" became "отделение неотложной медицинской помощи" (emergency department) and
an acronym disappeared; the FAIR principles were spelled out; "when the corruption attacked your gods" became "when
your gods declined"; a swear word was softened. A faithful translation of the Russian is penalised on these segments
by every reference-based metric.

# 3 Set-up and choices made on dev (Task 2 and 3)

**Loop.** `run(systems, split)` (`src/run.py`) passes only the sources to the systems, appends finished batches to a
`.partial` file and renames the complete file at the end, so that a file with the final name is always complete and
an interrupted run resumes where it stopped. A failed batch is retried segment by segment; a failed segment gets an
empty output and is counted. The configuration of each system (model, prompt, decoding, splitting) is saved in
`settings.json` next to the outputs.

**A1, A2.** OPUS-MT `Helsinki-NLP/opus-mt-ru-en` only exists as a legacy PyTorch checkpoint that recent versions of
torch refuse to open by default; we load it explicitly from the official repository (`load_seq2seq`). Beam search
with 4 beams. On dev, sentence splitting with `pysbd` is better than translating each paragraph whole on literary
text for both models (Table 2) and identical on the one-sentence specialised segments; in paragraph mode OPUS-MT
dropped whole sentences. Both final NMT systems split into sentences.

| System | Mode | Specialised chrF++ | Specialised COMET | Literary chrF++ | Literary COMET |
|---|---|---|---|---|---|
| A1 OPUS-MT | paragraph | 54.1 | 0.861 | 40.9 | 0.689 |
| A1 OPUS-MT | sentences | 54.1 | 0.861 | 45.7 | 0.713 |
| A2 NLLB | paragraph | 51.2 | 0.854 | 39.2 | 0.703 |
| A2 NLLB | sentences | 52.3 | 0.855 | 44.0 | 0.715 |

Table 2. NMT on dev (10 segments per text type): whole paragraph against sentence by sentence.

**B, C.** Qwen3-4B in float16 on a T4, loaded with `load_llm` and run with `chat_generate` (Appendix C). Our prompt
asks for a complete translation keeping register, formatting and standard terminology, with the answer only. On
dev it is compared with a minimal prompt; the decision rule (keep the detailed prompt unless the minimal one has a
higher mean COMET) was fixed before the run. B decodes greedily (768 new tokens); C uses the same prompt with
thinking enabled, Qwen3's recommended sampling (temperature 0.6, top-p 0.95, top-k 20) and 2,048 new tokens, raised
to 3,072 if more than 10 % of the dev outputs were cut before the answer. [Dev results of the prompt comparison and
of C's budget: to be filled from the notebook.]

**D, D0.** Appendix C with its default settings. D's second opinion is A2's output, read from its output file; the
QE tool is CometKiwi-22.

# 4 Evaluation (Task 4)

Metrics, computed per text type on the 100 test segments (50 per type, the same segments for every system):
BLEU and chrF++ (sacreBLEU, signatures below), COMET-22 (`Unbabel/wmt22-comet-da`, main metric), CometKiwi-22
(`Unbabel/wmt22-cometkiwi-da`; not independent for D, which optimises it), generated tokens and seconds per segment.
Every difference called real has a 95 % confidence interval from a paired bootstrap (1,000 resamples of the
segments, the same indices for both systems) that excludes 0. Sanity checks count empty, truncated, failed,
untranslated (more than 20 % Cyrillic letters) and extreme-length outputs (length ratio to the reference outside
[0.5, 2]); the five worst outputs of each system were read. Human evaluation: 10 test segments per text type × 6
systems, shuffled with system names hidden, counting minor, major and critical errors against the source
(MQM-style penalty 1/5/10; guidelines in `results/human_eval/GUIDELINES.md`). An LLM judge pre-annotated the sheet
with the same guidelines, without the key; the final counts are the human annotator's, who first formed her own
judgement and then kept, changed or rejected each suggestion. We report the agreement between judge and human.

[Signatures: to be filled from `results/signatures.json`.]

# 5 Results

[Table 3 (system-level results per text type), Table 4 (bootstrap CIs), cost and sanity checks, human evaluation:
to be filled from `results/tables/ru/test/` after the test run.]

# 6 Interpretation (Task 5)

[To be written from the test results.]

# 7 Examples

[At least five commented examples.]

# 8 Limitations

- 50 segments per text type, and only 7 literary test documents: confidence intervals are wide and literary
  results may reflect a few stories.
- Translationese: the Russian sources were translated from English, and the English reference is the original, so
  the task is closer to back-translation than to translating original Russian text; source–reference mismatches
  (Section 2) penalise faithful translations.
- Contamination: TICO-19 (2020) and WMT24++ (2025) are public; Qwen3 may have seen the English originals.
- One reference per segment; one run of C (sampling).

# References

Anthropic (2024). Building effective agents. · Anastasopoulos et al. (2020). TICO-19. · Deutsch et al. (2025).
WMT24++. · NLLB Team (2022). No language left behind. · Post (2018). A call for clarity in reporting BLEU scores. ·
Qwen Team (2025). Qwen3 technical report. · Rei et al. COMET. · Tiedemann & Thottingal (2020). OPUS-MT. ·
Zebaze, Bawden & Sagot (2025). LLM reasoning for machine translation.
