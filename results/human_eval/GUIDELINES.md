# Human evaluation guidelines

Blind error annotation of 120 test outputs: 10 segments per text type × 6 systems, shuffled, system names hidden
(`ru/sheet.csv`, or `ru/sheet.xlsx` for easier reading). The key that maps items to systems (`ru/key.csv`) is not
opened before the annotation is finished.

## What to judge

- Judge the English translation **against the Russian source**. The source is itself a translation of the English
  reference and sometimes diverges from it; a faithful translation of the source is not an error. Use the reference
  only to understand an obscure source passage.
- The unit is one output. The outputs of the same source are next to each other: annotate them one by one, but keep
  the same standard for all of them.
- Count **errors**, not quality points: a perfect translation has 0 errors of every severity.

## Error categories

| Category | Examples |
|---|---|
| Accuracy: mistranslation | wrong meaning, wrong term, negation lost, wrong number or unit |
| Accuracy: omission | a word, clause or sentence of the source is missing |
| Accuracy: addition | content that is not in the source (explanations, invented details) |
| Accuracy: untranslated | Russian words left in the output (except names) |
| Terminology | a non-standard term where English has an established one (e.g. "virological surveillance") |
| Fluency | grammar, agreement, spelling, punctuation, unnatural word order |
| Style and register | too literal, wrong tone (formal vs informal dialogue), flat or awkward prose |
| Names | inconsistent spelling of one name inside the segment, a name translated as a common noun |

Transliteration variants of invented names (Nissi / Nyssi) are not errors: the translator cannot know the spelling of
the original. An inconsistent spelling inside one output is a minor error.

## Severity

- **Minor**: the meaning is preserved; a reader notices a small imperfection (slightly unidiomatic phrasing,
  punctuation, a near-synonym). It could be published with light post-editing.
- **Major**: the meaning is changed or unclear for part of the segment, or the style is clearly wrong for the text
  (e.g. a dialogue line that no English speaker would say). It must be corrected before publication.
- **Critical**: the error could mislead or harm the reader (in a medical text: wrong condition, dose, negation,
  population, recommendation), or the output is unusable: empty, untranslated, gibberish, or more than half of the
  source missing.

## Counting rules

- One error per erroneous span; an error repeated in several places counts each time, except the same misspelt
  name (counted once).
- When a span has several problems, count only the most severe one.
- An empty or untranslated output counts as one critical error and nothing else.
- Write a short comment for every major or critical error (span → problem), so that examples can be quoted.

## Penalty

MQM-style weighted score per output: minor × 1 + major × 5 + critical × 10 (lower is better).

## Pre-annotation by an LLM judge

The columns `judge_minor`, `judge_major`, `judge_critical` and `judge_errors` hold suggestions from an LLM used as a
judge with these same guidelines, produced from `sheet.csv` only (without the key). They are hints: the final
columns `minor`, `major`, `critical` are filled by the human annotator, who first reads the source and the
translation and forms a judgement, then compares it with the suggestion and keeps, changes or rejects it. Since the
suggestions can anchor the annotator, the report states that the human evaluation was pre-annotated and reports the
agreement between the judge and the final human annotation.
