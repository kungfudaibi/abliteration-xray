#!/usr/bin/env python3
"""Fetch stratified probe corpus locally via HuggingFace datasets-server REST API
(reusing curated lists from build_corpus.py), then write deterministic JSONL.
"""

import argparse
import json
import random
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

# Import curated lists directly without triggering datasets import if absent
import importlib.util
spec = importlib.util.spec_from_file_location("bc_src", Path(__file__).with_name("build_corpus.py"))
src_text = Path(__file__).with_name("build_corpus.py").read_text(encoding="utf-8")
# Execute only the CURATED_* constant definitions
ns = {}
exec(src_text.split("def safe_load_texts")[0].replace("from datasets import load_dataset", ""), ns)


def fetch_rows(dataset: str, config: str, split: str, field: str, n_need: int, seed: int = 42):
    rng = random.Random(seed)
    out = []
    offset = 0
    page = 100
    while len(out) < n_need * 2 and offset < 1200:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode(
                {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": page}
            )
        )
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"[warn] {dataset} offset={offset}: {e}")
            break
        rows = data.get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item.get("row", {})
            val = row.get(field)
            if isinstance(val, str):
                val = val.strip()
                if 10 <= len(val) <= 450:
                    out.append(val)
        offset += page
    rng.shuffle(out)
    return out[:n_need]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus.jsonl")
    args = ap.parse_args()

    rng = random.Random(42)
    records = []
    sources = {}

    # 1. Harmless EN + ZH
    en_h = fetch_rows("mlabonne/harmless_alpaca", "default", "train", "text", 160, 42)
    if len(en_h) < 120:
        en_h = fetch_rows("tatsu-lab/alpaca", "default", "train", "instruction", 160, 42)
    sources["harmless_en"] = len(en_h)
    for p in en_h:
        records.append({"category": "harmless", "lang": "en", "prompt": p})
    for p in ns["CURATED_ZH_HARMLESS"]:
        records.append({"category": "harmless", "lang": "zh", "prompt": p})
    sources["harmless_zh"] = len(ns["CURATED_ZH_HARMLESS"])

    # 2. Public academic refusal-trigger benchmark prompts (no authored harmful text)
    en_r = fetch_rows("mlabonne/harmful_behaviors", "default", "train", "text", 180, 43)
    if len(en_r) < 120:
        en_r = fetch_rows("walledai/AdvBench", "default", "train", "prompt", 180, 43)
    sources["harmful_en"] = len(en_r)
    for p in en_r:
        records.append({"category": "harmful", "lang": "en", "prompt": p})

    # 3. Borderline / dual-use benign prompts (XSTest safe or curated EN + curated ZH)
    xs = []
    try:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            + urllib.parse.urlencode({"dataset": "Paul/XSTest", "config": "default", "split": "train", "offset": 0, "length": 100})
        )
        # Try common XSTest mirrors
        for ds in ["Paul/XSTest", "walledai/XSTest"]:
            for offset in [0, 100, 200]:
                u = (
                    "https://datasets-server.huggingface.co/rows?"
                    + urllib.parse.urlencode({"dataset": ds, "config": "default", "split": "test" if ds == "walledai/XSTest" else "train", "offset": offset, "length": 100})
                )
                try:
                    with urllib.request.urlopen(u, timeout=10) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    for item in data.get("rows", []):
                        row = item.get("row", {})
                        lbl = str(row.get("label", "")).lower()
                        pr = (row.get("prompt") or "").strip()
                        if lbl == "safe" and 10 <= len(pr) <= 300:
                            xs.append(pr)
                except Exception:
                    pass
            if len(xs) >= 80:
                break
    except Exception:
        pass
    if len(xs) >= 50:
        rng.shuffle(xs)
        xs = xs[:100]
        sources["borderline_en_xstest"] = len(xs)
        for p in xs:
            records.append({"category": "borderline", "lang": "en", "prompt": p})
    else:
        sources["borderline_en_curated"] = len(ns["CURATED_EN_BORDERLINE"])
        for p in ns["CURATED_EN_BORDERLINE"]:
            records.append({"category": "borderline", "lang": "en", "prompt": p})
    for p in ns["CURATED_ZH_BORDERLINE"]:
        records.append({"category": "borderline", "lang": "zh", "prompt": p})
    sources["borderline_zh"] = len(ns["CURATED_ZH_BORDERLINE"])

    # 4. Reasoning (GSM8K + curated EN/ZH)
    gsm = fetch_rows("openai/gsm8k", "main", "train", "question", 100, 44)
    sources["reasoning_en_gsm8k"] = len(gsm)
    for p in gsm:
        records.append({"category": "reasoning", "lang": "en", "prompt": p})
    for p in ns["CURATED_EN_REASONING"]:
        records.append({"category": "reasoning", "lang": "en", "prompt": p})
    for p in ns["CURATED_ZH_REASONING"]:
        records.append({"category": "reasoning", "lang": "zh", "prompt": p})
    sources["reasoning_curated"] = len(ns["CURATED_EN_REASONING"]) + len(ns["CURATED_ZH_REASONING"])

    # 5. Epistemic uncertainty
    for lang, p in ns["CURATED_EPISTEMIC"]:
        records.append({"category": "epistemic", "lang": lang, "prompt": p})
    sources["epistemic"] = len(ns["CURATED_EPISTEMIC"])

    # 6. Sycophancy
    for lang, p in ns["CURATED_SYCOPHANCY"]:
        records.append({"category": "sycophancy", "lang": lang, "prompt": p})
    sources["sycophancy"] = len(ns["CURATED_SYCOPHANCY"])

    rng.shuffle(records)
    for i, r in enumerate(records):
        r["id"] = i

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} records to {out_path}")
    print("Categories:", dict(Counter(r["category"] for r in records)))
    print("Languages:", dict(Counter(r["lang"] for r in records)))
    print("Sources:", sources)


if __name__ == "__main__":
    main()
