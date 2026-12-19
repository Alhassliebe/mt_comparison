# Build the evaluation data (X → English)
# Writes data/<lang>/dev.jsonl and data/<lang>/test.jsonl, one JSON object per segment:
#   {"id", "split", "text_type", "lang", "source", "reference", "doc_id", "origin"}
import csv, json, random, re
from pathlib import Path
import pandas as pd
from datasets import load_dataset, get_dataset_config_names
from huggingface_hub import hf_hub_download, model_info

LANG = "ru"            # source language of this project: a key of LANGUAGES below
SEED = 42
N_DEV, N_TEST = 10, 50 # segments per text type
MAX_REF_WORDS = 150    # leave out very long paragraphs (generation cost)
CUSTOM_SPECIALISED_TSV = None   # optional: your own "source<TAB>reference" file, used instead of TICO-19

# WMT24++ configuration, TICO-19 file code, NLLB-200 code
LANGUAGES = {
    "fr": dict(name="French",     wmt="en-fr_FR",  tico="fr",    nllb="fra_Latn"),
    "es": dict(name="Spanish",    wmt="en-es_MX",  tico="es-LA", nllb="spa_Latn"),
    "pt": dict(name="Portuguese", wmt="en-pt_BR",  tico="pt-BR", nllb="por_Latn"),
    "ru": dict(name="Russian",    wmt="en-ru_RU",  tico="ru",    nllb="rus_Cyrl"),
    "zh": dict(name="Chinese",    wmt="en-zh_CN",  tico="zh",    nllb="zho_Hans"),
    "ar": dict(name="Arabic",     wmt="en-ar_EG",  tico="ar",    nllb="arb_Arab"),
    "fa": dict(name="Persian",    wmt="en-fa_IR",  tico="fa",    nllb="pes_Arab"),
    "hi": dict(name="Hindi",      wmt="en-hi_IN",  tico="hi",    nllb="hin_Deva"),
    "bn": dict(name="Bengali",    wmt="en-bn_IN",  tico="bn",    nllb="ben_Beng"),
    "mr": dict(name="Marathi",    wmt="en-mr_IN",  tico="mr",    nllb="mar_Deva"),
    "ur": dict(name="Urdu",       wmt="en-ur_PK",  tico="ur",    nllb="urd_Arab"),
    "ta": dict(name="Tamil",      wmt="en-ta_IN",  tico="ta",    nllb="tam_Taml"),
    "id": dict(name="Indonesian", wmt="en-id_ID",  tico="id",    nllb="ind_Latn"),
    "tl": dict(name="Tagalog",    wmt="en-fil_PH", tico="tl",    nllb="tgl_Latn"),
    "sw": dict(name="Swahili",    wmt="en-sw_KE",  tico="sw",    nllb="swh_Latn"),
    "zu": dict(name="Zulu",       wmt="en-zu_ZA",  tico="zu",    nllb="zul_Latn"),
    # WMT24++ only (no TICO-19): set CUSTOM_SPECIALISED_TSV for the specialised part
    "de": dict(name="German",     wmt="en-de_DE",  tico=None,    nllb="deu_Latn"),
    "it": dict(name="Italian",    wmt="en-it_IT",  tico=None,    nllb="ita_Latn"),
    "ja": dict(name="Japanese",   wmt="en-ja_JP",  tico=None,    nllb="jpn_Jpan"),
}
L = LANGUAGES[LANG]
OUT = Path("data") / LANG
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(SEED)

def n_words(s):
    return len(str(s).split())

# ---- 1. Literary: WMT24++ literary domain, used in the X → English direction ----------
configs = get_dataset_config_names("google/wmt24pp")
if L["wmt"] not in configs:
    raise ValueError(f"{L['wmt']} not in WMT24++; available for this language: "
                     f"{[c for c in configs if c.split('-')[1].startswith(L['wmt'].split('-')[1][:2])]}")
wmt = load_dataset("google/wmt24pp", L["wmt"], split="train").to_pandas()
lit = wmt[(wmt.domain == "literary") & (~wmt.is_bad_source.astype(bool))].copy()
# WMT24++ was translated FROM English: the English original becomes our reference
lit = lit.rename(columns={"source": "reference", "target": "source"})
lit = lit[lit.reference.map(n_words) <= MAX_REF_WORDS]
docs = sorted(lit.document_id.unique())
rng.shuffle(docs)
dev_docs, n = [], 0                       # document-disjoint dev/test split
for d in docs:
    if n >= N_DEV:
        break
    dev_docs.append(d)
    n += int((lit.document_id == d).sum())
lit["split"] = ["dev" if d in dev_docs else "test" for d in lit.document_id]
lit["doc_id"] = lit.document_id
lit["origin"] = "wmt24pp-literary"
lit["text_type"] = "literary"

# ---- 2. Specialised: TICO-19 (COVID-19 health texts: PubMed, Wikipedia, ...) -------------
TICO_COLS = ["sourceLang", "targetLang", "sourceString", "targetString",
             "stringID", "sourceURL", "license", "translator_ID"]
SPECIALISED_HINT = re.compile(r"pubmed|ncbi|nih\.gov|who\.int|cdc\.gov|ecdc|medical|health", re.I)

def read_tico(split):
    path = hf_hub_download("gmnlp/tico19", f"{split}/{split}.en-{L['tico']}.tsv", repo_type="dataset")
    df = pd.read_csv(path, sep="\t", header=None, names=TICO_COLS, quoting=csv.QUOTE_NONE,
                     dtype=str, keep_default_na=False, on_bad_lines="skip", engine="python")
    df = df[df.sourceLang != "sourceLang"]                  # drop a header line if present
    df = df.rename(columns={"targetString": "source", "sourceString": "reference"})
    df["split"] = split
    df["doc_id"] = df.stringID.str.split(":").str[0]       # e.g. 'PubMed_6:12' -> 'PubMed_6'
    df["origin"] = "tico19:" + df.doc_id.str.replace(r"_\d+$", "", regex=True)
    return df

if CUSTOM_SPECIALISED_TSV:
    spec = pd.read_csv(CUSTOM_SPECIALISED_TSV, sep="\t", header=None, names=["source", "reference"],
                       quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False)
    spec["doc_id"], spec["origin"] = "custom", "custom"
    spec["split"] = ["dev" if i < N_DEV else "test" for i in range(len(spec))]
elif L["tico"]:
    spec = pd.concat([read_tico("dev"), read_tico("test")])
    print("TICO-19 sources:\n", spec.origin.value_counts().head(10), "\n")
    hinted = spec[spec.sourceURL.str.contains(SPECIALISED_HINT) | spec.origin.str.contains("PubMed", case=False)]
    if hinted.groupby("split").size().min() >= min(N_DEV, N_TEST):
        spec = hinted                                        # keep the most technical documents
    else:
        print("Few PubMed/health-agency segments: keeping all TICO-19 documents.")
else:
    raise ValueError(f"No TICO-19 data for {L['name']}: set CUSTOM_SPECIALISED_TSV.")
spec = spec[spec.reference.map(n_words) <= MAX_REF_WORDS].copy()
spec["text_type"] = "specialised"

# ---- 3. Sample, number and save ----------------------------------------------------------
cols = ["id", "split", "text_type", "lang", "source", "reference", "doc_id", "origin"]
for split, n_wanted in (("dev", N_DEV), ("test", N_TEST)):
    parts = []
    for df in (spec, lit):
        pool = df[df.split == split]
        if len(pool) < n_wanted:
            print(f"Warning: only {len(pool)} {df.text_type.iloc[0]} segments for {split}.")
        parts.append(pool.sample(n=min(n_wanted, len(pool)), random_state=SEED))
    out = pd.concat(parts).reset_index(drop=True)
    out["lang"] = LANG
    out["id"] = [f"{LANG}-{split}-{t[:4]}-{i:03d}" for i, t in enumerate(out.text_type)]
    with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for r in out[cols].to_dict("records"):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{split}: {len(out)} segments ->", OUT / f"{split}.jsonl")
    print(out.groupby("text_type").agg(n=("id", "size"), src_words=("source", lambda s: s.map(n_words).mean())).round(1))

# ---- 4. Helper: which OPUS-MT model exists for your language? --------------------------
def find_opus_mt(lang):
    for model_id in (f"Helsinki-NLP/opus-mt-{lang}-en", "Helsinki-NLP/opus-mt-mul-en"):
        try:
            model_info(model_id)
            return model_id
        except Exception:
            continue
    return None

print(f"OPUS-MT model to use: {find_opus_mt(LANG)}| NLLB code: {L['nllb']}")
