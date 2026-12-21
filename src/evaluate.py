"""Evaluation (Task 4): surface metrics, COMET-22, CometKiwi-22, cost, paired bootstrap, sanity checks, human eval.

All results are computed separately for each text type. Segment scores are cached in
results/scores/<lang>/<split>/<system>.jsonl, so that the neural metrics run once per output file.
"""

import gc
import hashlib
import json
import re

import numpy as np
import pandas as pd
import torch
from sacrebleu.metrics import BLEU, CHRF

from src.data import LANG, RESULTS_DIR, TEXT_TYPES, load_split, read_jsonl, write_jsonl
from src.run import load_outputs

COMET_MODEL = "Unbabel/wmt22-comet-da"
KIWI_MODEL = "Unbabel/wmt22-cometkiwi-da"
_comet_models = {}


def bleu_metric(sentence: bool = False) -> BLEU:
    # Sentence-level BLEU needs smoothing; corpus-level BLEU uses the default (exp) as in sacreBLEU's CLI.
    return BLEU(effective_order=True) if sentence else BLEU()


def chrf_metric() -> CHRF:
    return CHRF(word_order=2)  # chrF++ = chrF with word bigrams


def signatures() -> dict:
    """sacreBLEU signatures and neural metric names, for the report."""
    import comet
    import sacrebleu
    bleu, chrf = bleu_metric(), chrf_metric()
    for metric in (bleu, chrf):  # sacreBLEU only knows the number of references after a first call
        metric.corpus_score(["a"], [["a"]])
    return {"BLEU": str(bleu.get_signature()), "chrF++": str(chrf.get_signature()),
            "COMET": f"{COMET_MODEL} (unbabel-comet {comet.__version__})",
            "CometKiwi": f"{KIWI_MODEL} (unbabel-comet {comet.__version__})", "sacrebleu": sacrebleu.__version__}


def load_comet(name: str):
    """Load a COMET checkpoint and keep it until unload_comet (the QE model is shared with the agent)."""
    if name not in _comet_models:
        from comet import download_model, load_from_checkpoint
        _comet_models[name] = load_from_checkpoint(download_model(name))
    return _comet_models[name]


def unload_comet(name: str | None = None) -> None:
    """Free one COMET model (or all). Each takes about 2.3 GB of RAM and twice that while loading: keeping
    COMET-22 and CometKiwi in memory together crashes the 12 GB of a free Colab session."""
    for key in [name] if name else list(_comet_models):
        _comet_models.pop(key, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def comet_scores(srcs: list[str], hyps: list[str], refs: list[str] | None = None, model_name: str = COMET_MODEL,
                 batch_size: int = 16) -> list[float]:
    """Segment-level COMET (with refs) or CometKiwi (refs=None). Empty hypotheses are scored as '-'."""
    model = load_comet(model_name)
    data = [{"src": s, "mt": h if h.strip() else "-", **({"ref": r} if refs is not None else {})}
            for s, h, r in zip(srcs, hyps, refs if refs is not None else [None] * len(srcs))]
    out = model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0,
                        progress_bar=False)
    # predict() moves the model to the GPU; move it back so that it does not take memory next to the LLM.
    model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return [float(x) for x in out.scores]


# ---- sanity checks -------------------------------------------------------------------------------------------

CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def cyrillic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum(bool(CYRILLIC.match(c)) for c in letters) / len(letters) if letters else 0.0


def sanity_flags(source: str, hyp: str, ref: str, out: dict) -> dict:
    """Empty, truncated, failed, untranslated outputs and extreme length ratios (hypothesis / reference)."""
    trace = out.get("trace") or {}
    ratio = len(hyp) / max(len(ref), 1)
    return {"empty": not hyp.strip(), "failed": bool(out.get("error")),
            "truncated": bool(trace.get("truncated")),
            "untranslated": bool(hyp.strip()) and (cyrillic_share(hyp) > 0.2 or hyp.strip() == source.strip()),
            "length_ratio": round(ratio, 3), "extreme_length": bool(hyp.strip()) and not 0.5 <= ratio <= 2.0}


# ---- segment scores ------------------------------------------------------------------------------------------

def _hash(texts: list[str]) -> str:
    return hashlib.md5("\x1e".join(texts).encode("utf-8")).hexdigest()


def _score_cache(split: str, name: str, lang: str):
    return RESULTS_DIR / "scores" / lang / split / f"{name}.jsonl"


def _cached_neural(split: str, name: str, hyps: list[str], lang: str) -> pd.DataFrame | None:
    """COMET and CometKiwi scores of an output file, if they were computed for exactly these hypotheses."""
    path = _score_cache(split, name, lang)
    cached = read_jsonl(path) if path.exists() else []
    if cached and cached[0].get("hyp_hash") == _hash(hyps) and cached[0].get("comet") is not None:
        return pd.DataFrame(cached)[["id", "comet", "kiwi"]]
    return None


def compute_neural(split: str, names: list[str], lang: str = LANG) -> None:
    """Score with COMET-22, then with CometKiwi, every system that has no cached scores yet.

    One metric model at a time: all systems are scored with COMET-22, the model is freed, then CometKiwi is loaded.
    """
    data = load_split(split, lang)
    outs = load_outputs(split, names, lang)
    hyps = {n: [o["hyp"] for o in outs[n]] for n in names}
    todo = [n for n in names if _cached_neural(split, n, hyps[n], lang) is None]
    if not todo:
        return
    srcs, refs = data["source"].tolist(), data["reference"].tolist()
    scores = {n: {} for n in todo}
    for metric, model_name, with_ref in (("comet", COMET_MODEL, True), ("kiwi", KIWI_MODEL, False)):
        for n in todo:
            scores[n][metric] = comet_scores(srcs, hyps[n], refs if with_ref else None, model_name)
        unload_comet(model_name)
    for n in todo:
        path = _score_cache(split, n, lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl([{"hyp_hash": _hash(hyps[n]), "id": i, "comet": c, "kiwi": k}
                     for i, c, k in zip(data["id"], scores[n]["comet"], scores[n]["kiwi"])], path)


def score_system(split: str, name: str, lang: str = LANG, with_neural: bool = True) -> pd.DataFrame:
    """One row per segment: metadata, hyp, sentence BLEU and chrF++, COMET, CometKiwi, cost, sanity flags."""
    data = load_split(split, lang)
    outs = load_outputs(split, [name], lang)[name]
    hyps = [o["hyp"] for o in outs]
    if with_neural:
        compute_neural(split, [name], lang)
        neural = _cached_neural(split, name, hyps, lang)
    else:
        neural = pd.DataFrame({"id": data["id"], "comet": None, "kiwi": None})
    bleu, chrf = bleu_metric(sentence=True), chrf_metric()
    rows = []
    for (_, seg), out in zip(data.iterrows(), outs):
        hyp = out["hyp"]
        rows.append({"id": seg["id"], "system": name, "text_type": seg["text_type"], "doc_id": seg["doc_id"],
                     "source": seg["source"], "reference": seg["reference"], "hyp": hyp,
                     "bleu": bleu.sentence_score(hyp, [seg["reference"]]).score,
                     "chrf": chrf.sentence_score(hyp, [seg["reference"]]).score,
                     "gen_tokens": out.get("gen_tokens"), "seconds": out.get("seconds"),
                     **sanity_flags(seg["source"], hyp, seg["reference"], out)})
    return pd.DataFrame(rows).merge(neural, on="id")


def evaluate(split: str, system_names: list[str], lang: str = LANG) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment-level scores of all systems and the system-level table, separately for each text type.

    Checks that every system was evaluated on exactly the same segments.
    """
    compute_neural(split, system_names, lang)
    seg = pd.concat([score_system(split, n, lang) for n in system_names], ignore_index=True)
    ids = {n: tuple(g["id"]) for n, g in seg.groupby("system")}
    assert len(set(ids.values())) == 1, "systems were not evaluated on the same segments"
    rows = []
    for (name, text_type), g in seg.groupby(["system", "text_type"], sort=False):
        hyps, refs = g["hyp"].tolist(), [g["reference"].tolist()]
        rows.append({"system": name, "text_type": text_type, "n": len(g),
                     "BLEU": bleu_metric().corpus_score(hyps, refs).score,
                     "chrF++": chrf_metric().corpus_score(hyps, refs).score,
                     "COMET": g["comet"].mean(), "CometKiwi": g["kiwi"].mean(),
                     "tokens/seg": g["gen_tokens"].mean(), "sec/seg": g["seconds"].mean(),
                     "empty": int(g["empty"].sum()), "truncated": int(g["truncated"].sum()),
                     "failed": int(g["failed"].sum()), "untranslated": int(g["untranslated"].sum()),
                     "extreme_length": int(g["extreme_length"].sum())})
    table = pd.DataFrame(rows)
    table["text_type"] = pd.Categorical(table["text_type"], TEXT_TYPES)
    table["system"] = pd.Categorical(table["system"], system_names)
    return seg, table.sort_values(["text_type", "system"]).reset_index(drop=True)


# ---- paired bootstrap ----------------------------------------------------------------------------------------

def paired_bootstrap(seg: pd.DataFrame, sys_a: str, sys_b: str, text_type: str, metric: str = "comet",
                     n_samples: int = 1000, seed: int = 42) -> dict:
    """95 % CI of the difference B - A, resampling segments with replacement (same indices for both systems).

    metric = 'comet' (mean of segment scores, x100) or 'chrf' (corpus-level chrF++ recomputed on each resample).
    """
    a = seg[(seg.system == sys_a) & (seg.text_type == text_type)].reset_index(drop=True)
    b = seg[(seg.system == sys_b) & (seg.text_type == text_type)].reset_index(drop=True)
    assert a["id"].tolist() == b["id"].tolist()
    rng = np.random.default_rng(seed)
    n = len(a)
    if metric == "comet":
        va, vb = a["comet"].to_numpy() * 100, b["comet"].to_numpy() * 100
        stat = lambda idx: vb[idx].mean() - va[idx].mean()  # noqa: E731
    elif metric == "chrf":
        chrf = chrf_metric()
        refs, ha, hb = a["reference"].tolist(), a["hyp"].tolist(), b["hyp"].tolist()
        stat = lambda idx: (chrf.corpus_score([hb[i] for i in idx], [[refs[i] for i in idx]]).score  # noqa: E731
                            - chrf.corpus_score([ha[i] for i in idx], [[refs[i] for i in idx]]).score)
    else:
        raise ValueError(metric)
    observed = stat(np.arange(n))
    diffs = np.array([stat(rng.integers(0, n, n)) for _ in range(n_samples)])
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"A": sys_a, "B": sys_b, "text_type": text_type, "metric": metric, "diff": observed,
            "ci_low": low, "ci_high": high, "p_B_better": float((diffs > 0).mean()),
            "significant": bool(low > 0 or high < 0)}


def bootstrap_table(seg: pd.DataFrame, pairs: list[tuple[str, str]], metrics=("comet", "chrf"),
                    n_samples: int = 1000) -> pd.DataFrame:
    return pd.DataFrame([paired_bootstrap(seg, a, b, t, m, n_samples) for a, b in pairs
                         for t in TEXT_TYPES for m in metrics])


def worst_outputs(seg: pd.DataFrame, system: str, n: int = 5, metric: str = "comet") -> pd.DataFrame:
    cols = ["id", "text_type", "source", "reference", "hyp", "comet", "chrf", "length_ratio"]
    return seg[seg.system == system].nsmallest(n, metric)[cols]


# ---- human evaluation ----------------------------------------------------------------------------------------

SEVERITIES = ["minor", "major", "critical"]
WEIGHTS = {"minor": 1, "major": 5, "critical": 10}


def make_blind_sheet(seg: pd.DataFrame, n_per_type: int = 10, seed: int = 42, lang: str = LANG) -> pd.DataFrame:
    """Shuffled sheet for blind annotation of n_per_type test segments per text type x all systems.

    Writes results/human_eval/<lang>/sheet.csv (what the annotator sees) and key.csv (item -> system).
    The final columns minor/major/critical are filled by the annotator (number of errors of each severity, see
    results/human_eval/GUIDELINES.md); the judge_* columns receive the suggestions of an LLM judge (add_judge).
    """
    rng = np.random.default_rng(seed)
    chosen = []
    for t in TEXT_TYPES:
        ids = sorted(seg.loc[seg.text_type == t, "id"].unique())
        chosen += rng.choice(ids, size=min(n_per_type, len(ids)), replace=False).tolist()
    items = seg[seg["id"].isin(chosen)].sample(frac=1, random_state=seed).reset_index(drop=True)
    items["item"] = [f"H{i:03d}" for i in range(len(items))]
    out_dir = RESULTS_DIR / "human_eval" / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = items[["item", "source", "hyp", "reference"]].assign(
        judge_minor="", judge_major="", judge_critical="", judge_errors="", minor="", major="", critical="",
        comment="")
    # Sorted by source, so that all translations of one segment are next to each other (in shuffled order).
    sheet = sheet.assign(_src=items["id"]).sort_values(["_src", "item"]).drop(columns="_src")
    sheet.to_csv(out_dir / "sheet.csv", index=False)
    items[["item", "id", "system", "text_type"]].to_csv(out_dir / "key.csv", index=False)
    return sheet


def add_judge(lang: str = LANG) -> pd.DataFrame:
    """Copy the LLM judge's suggestions (judge.csv: item, judge_minor, judge_major, judge_critical, judge_errors)
    into sheet.csv, and write sheet.xlsx for annotation. Final human columns are left untouched."""
    out_dir = RESULTS_DIR / "human_eval" / lang
    sheet = pd.read_csv(out_dir / "sheet.csv", keep_default_na=False, dtype=str)
    judge = pd.read_csv(out_dir / "judge.csv", keep_default_na=False, dtype=str).set_index("item")
    for col in ["judge_minor", "judge_major", "judge_critical", "judge_errors"]:
        sheet[col] = sheet["item"].map(judge[col]).fillna("")
    sheet.to_csv(out_dir / "sheet.csv", index=False)
    export_sheet_xlsx(sheet, out_dir / "sheet.xlsx")
    return sheet


def export_sheet_xlsx(sheet: pd.DataFrame, path) -> None:
    """Readable spreadsheet: wrapped text, wide text columns, frozen header, judge columns in grey."""
    from openpyxl.styles import Alignment, Font, PatternFill
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        sheet.to_excel(writer, index=False, sheet_name="annotation")
        ws = writer.sheets["annotation"]
        widths = {"item": 7, "source": 55, "hyp": 55, "reference": 45, "judge_errors": 50, "comment": 40}
        grey = PatternFill("solid", fgColor="EEEEEE")
        for j, col in enumerate(sheet.columns, start=1):
            letter = ws.cell(row=1, column=j).column_letter
            ws.column_dimensions[letter].width = widths.get(col, 9)
            ws.cell(row=1, column=j).font = Font(bold=True)
            for i in range(2, len(sheet) + 2):
                cell = ws.cell(row=i, column=j)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                if col.startswith("judge_"):
                    cell.fill = grey
        ws.freeze_panes = "B2"


def load_human_eval(lang: str = LANG, path=None) -> pd.DataFrame:
    """Join the annotated sheet (CSV or XLSX) with the key; adds the MQM-style penalty of the human annotation
    (penalty) and of the judge (judge_penalty)."""
    out_dir = RESULTS_DIR / "human_eval" / lang
    path = path or (out_dir / "sheet.xlsx" if (out_dir / "sheet.xlsx").exists() else out_dir / "sheet.csv")
    sheet = pd.read_excel(path) if str(path).endswith(".xlsx") else pd.read_csv(path)
    sheet = sheet.merge(pd.read_csv(out_dir / "key.csv"), on="item")
    for prefix in ("", "judge_"):
        for sev in SEVERITIES:
            sheet[prefix + sev] = pd.to_numeric(sheet[prefix + sev], errors="coerce").fillna(0).astype(int)
        sheet[prefix + "penalty"] = sum(sheet[prefix + s] * w for s, w in WEIGHTS.items())
    return sheet


def judge_agreement(human: pd.DataFrame) -> dict:
    """Agreement between the LLM judge and the final human annotation, per output."""
    same = {sev: float((human[sev] == human["judge_" + sev]).mean()) for sev in SEVERITIES}
    return {"exact_counts": float((human[SEVERITIES].to_numpy() == human[["judge_" + s for s in SEVERITIES]]
                                   .to_numpy()).all(axis=1).mean()),
            **{f"same_{k}": v for k, v in same.items()},
            "kendall_penalty": float(human["penalty"].corr(human["judge_penalty"], method="kendall")),
            "mean_penalty_human": float(human["penalty"].mean()),
            "mean_penalty_judge": float(human["judge_penalty"].mean())}


def save_table(df: pd.DataFrame, name: str, lang: str = LANG, split: str = "test") -> None:
    path = RESULTS_DIR / "tables" / lang / split / f"{name}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_json(obj, name: str, lang: str = LANG) -> None:
    path = RESULTS_DIR / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
