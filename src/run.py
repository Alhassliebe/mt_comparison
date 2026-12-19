"""Generic translation loop (Task 2): runs any system on any split, with resume and error handling.

Output: outputs/<lang>/<split>/<system>.jsonl, one line per segment (id, hyp, gen_tokens, seconds, trace, error),
and outputs/<lang>/<split>/settings.json with the configuration of every system run on this split.
"""

import json
import logging
import os
import platform
import time
import traceback
from datetime import datetime

from src.data import LANG, OUTPUT_DIR, load_split, read_jsonl

log = logging.getLogger("mt")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def output_path(split: str, system_name: str, lang: str = LANG):
    return OUTPUT_DIR / lang / split / f"{system_name}.jsonl"


def is_complete(path, ids: list[str]) -> bool:
    """A file is complete when it has exactly one line per segment id of the split."""
    if not path.exists():
        return False
    try:
        return [r["id"] for r in read_jsonl(path)] == ids
    except (json.JSONDecodeError, KeyError):
        return False


def _record(seg_id: str, out: dict | None, error: str | None = None) -> dict:
    out = out or {}
    rec = {"id": seg_id, "hyp": out.get("hyp", "") or "", "gen_tokens": out.get("gen_tokens"),
           "seconds": out.get("seconds", 0.0)}
    if out.get("trace") is not None:
        rec["trace"] = out["trace"]
    if error:
        rec["error"] = error
    return rec


def _translate_batch(system, ids: list[str], sources: list[str]) -> list[dict]:
    """Translate one batch; if it fails, retry segment by segment; a failed segment gets an empty output."""
    try:
        outs = system.translate(sources)
        if len(outs) != len(sources):
            raise ValueError(f"{len(outs)} outputs for {len(sources)} sources")
        return [_record(i, o) for i, o in zip(ids, outs)]
    except Exception as e:  # noqa: BLE001 - any failure of a system must not stop the loop
        log.warning("%s: batch of %d failed (%s), retrying one by one", system.name, len(ids), e)
    records = []
    for seg_id, src in zip(ids, sources):
        try:
            records.append(_record(seg_id, system.translate([src])[0]))
        except Exception as e:  # noqa: BLE001
            log.error("%s: segment %s failed: %s", system.name, seg_id, e)
            records.append(_record(seg_id, None, error=f"{type(e).__name__}: {e}"))
            log.debug(traceback.format_exc())
    return records


def save_settings(split: str, system, extra: dict | None = None, lang: str = LANG) -> None:
    """Add (or replace) the configuration of `system` in outputs/<lang>/<split>/settings.json."""
    path = OUTPUT_DIR / lang / split / "settings.json"
    settings = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    config = system.config() if hasattr(system, "config") else {}
    settings[system.name] = {**config, **(extra or {}), "date": datetime.now().isoformat(timespec="seconds"),
                             "python": platform.python_version()}
    path.write_text(json.dumps(settings, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def run(systems: list, split: str, batch_size: int = 8, lang: str = LANG, limit: int | None = None) -> dict:
    """Run each system on data/<lang>/<split>.jsonl; returns {system name: number of failed segments}.

    Only the sources are given to the systems. Finished batches are appended to a .partial file, so that an
    interrupted run restarts where it stopped; the final file only appears (atomic rename) once every segment
    is there, so a file with the final name is always complete. `limit` restricts the run to the first segments
    (quick tests; written to a separate file so that it is never mistaken for a full run).
    """
    data = load_split(split, lang)
    if limit:
        data = data.head(limit)
    ids, sources = data["id"].tolist(), data["source"].tolist()
    failures = {}
    for system in systems:
        name = system.name + (f"__first{limit}" if limit else "")
        path = output_path(split, name, lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        if is_complete(path, ids):
            log.info("%s/%s: complete, skipped", split, name)
            failures[name] = sum(bool(r.get("error")) for r in read_jsonl(path))
            continue
        partial = path.with_suffix(".jsonl.partial")
        done = {r["id"]: r for r in read_jsonl(partial)} if partial.exists() else {}
        todo = [k for k, i in enumerate(ids) if i not in done]
        log.info("%s/%s: %d segments to translate (%d already done)", split, name, len(todo), len(done))
        t0 = time.time()
        with open(partial, "a", encoding="utf-8") as f:
            for b in range(0, len(todo), batch_size):
                idx = todo[b:b + batch_size]
                for rec in _translate_batch(system, [ids[k] for k in idx], [sources[k] for k in idx]):
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done[rec["id"]] = rec
                f.flush()
                log.info("%s/%s: %d/%d", split, name, len(done), len(ids))
        # Rewrite in the order of the split, then rename: the final file never exists half-written.
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for i in ids:
                f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        partial.unlink()
        failures[name] = sum(bool(done[i].get("error")) for i in ids)
        save_settings(split, system, {"n_segments": len(ids), "failed_segments": failures[name],
                                      "wall_time_min": round((time.time() - t0) / 60, 2)}, lang)
        log.info("%s/%s: done in %.1f min, %d failed segments", split, name, (time.time() - t0) / 60, failures[name])
    return failures


def load_outputs(split: str, system_names: list[str], lang: str = LANG) -> dict[str, list[dict]]:
    """Outputs of several systems, in the order of the split; raises if a file is missing or incomplete."""
    ids = load_split(split, lang)["id"].tolist()
    outputs = {}
    for name in system_names:
        path = output_path(split, name, lang)
        if not is_complete(path, ids):
            raise FileNotFoundError(f"{path} is missing or incomplete")
        outputs[name] = read_jsonl(path)
    return outputs
