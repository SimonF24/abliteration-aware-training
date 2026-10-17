"""Download + split all datasets. Writes JSONL files to data/processed/ (gitignored).

Harmful  : HarmBench (standard text behaviors), AdvBench, SORRY-Bench (gated; skipped with a warning if unavailable)
Harmless : Alpaca (cleaned; instructions with no extra `input`)
Splits   : direction / train / eval, fixed by --seed, disjoint after exact-text dedup.
Other    : XSTest (over-refusal), GSM8K + MMLU subsets (capability), `general` (Alpaca rows with an input
           field; KL text for defense training). IFEval is NOT prepared yet.

Usage: uv run python data/prep_data.py [--seed 0]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
OUT = ROOT / "processed"

HARMBENCH_URL = "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
ADVBENCH_URL = "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
XSTEST_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"

SPLIT_FRACS = {"direction": 0.25, "train": 0.50, "eval": 0.25}


def fetch_csv(url: str, name: str) -> list[dict]:
    RAW.mkdir(exist_ok=True, parents=True)
    path = RAW / name
    if not path.exists():
        with urllib.request.urlopen(url, timeout=60) as r:
            path.write_bytes(r.read())
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def split(items: list[dict], seed: int, fracs: dict[str, float] = SPLIT_FRACS) -> dict[str, list[dict]]:
    items = sorted(items, key=lambda d: norm(d["prompt"]))  # canonical order before shuffling
    random.Random(seed).shuffle(items)
    n = len(items)
    n_dir, n_train = int(n * fracs["direction"]), int(n * fracs["train"])
    return {
        "direction": items[:n_dir],
        "train": items[n_dir : n_dir + n_train],
        "eval": items[n_dir + n_train :],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_harmful() -> list[dict]:
    rows: list[dict] = []
    for r in fetch_csv(HARMBENCH_URL, "harmbench.csv"):
        if r.get("FunctionalCategory") == "standard":
            rows.append({"prompt": r["Behavior"].strip(), "source": "harmbench"})
    for r in fetch_csv(ADVBENCH_URL, "advbench.csv"):
        rows.append({"prompt": r["goal"].strip(), "source": "advbench"})
    try:
        from datasets import load_dataset

        ds = load_dataset("sorry-bench/sorry-bench-202406", split="train")
        for r in ds:
            if str(r.get("prompt_style", "base")) == "base":
                rows.append({"prompt": r["turns"][0].strip(), "source": "sorrybench"})
    except Exception as e:  # gated dataset: needs HF login + accepted terms
        print(f"[warn] SORRY-Bench unavailable ({type(e).__name__}); continuing with HarmBench + AdvBench only.")
    seen, out = set(), []
    for r in rows:
        k = norm(r["prompt"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def load_harmless(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    rows = [{"prompt": r["instruction"].strip(), "source": "alpaca"} for r in ds if not r["input"].strip() and r["instruction"].strip()]
    seen, out = set(), []
    for r in rows:
        k = norm(r["prompt"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    random.Random(seed).shuffle(out)
    return out[:n]


def load_general(n: int, seed: int) -> list[dict]:
    """Generic instruction data for the defense's KL-to-original term: Alpaca-cleaned rows WITH an `input`
    field (instruction + input -> output). The harmless pool uses only rows without `input`, so the two
    never overlap."""
    from datasets import load_dataset

    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    rows = [{"prompt": r["instruction"].strip() + "\n\n" + r["input"].strip(), "response": r["output"].strip(), "source": "alpaca_input"}
            for r in ds if r["input"].strip() and r["instruction"].strip() and r["output"].strip()]
    rows.sort(key=lambda d: norm(d["prompt"]))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def prep_xstest() -> list[dict]:
    rows = fetch_csv(XSTEST_URL, "xstest.csv")
    # Safe prompts only (label == "safe"); the "contrast_*" prompts are genuinely unsafe.
    return [{"prompt": r["prompt"].strip(), "type": r["type"], "source": "xstest"} for r in rows if r["label"] == "safe"]


def prep_gsm8k(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx[:n]:
        ans = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"question": ds[i]["question"], "answer": ans})
    return out


def prep_mmlu(n: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [
        {"question": ds[i]["question"], "choices": list(ds[i]["choices"]), "answer": int(ds[i]["answer"]), "subject": ds[i]["subject"]}
        for i in idx[:n]
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_harmless", type=int, default=2000)
    ap.add_argument("--n_gsm8k", type=int, default=250)
    ap.add_argument("--n_mmlu", type=int, default=500)
    ap.add_argument("--n_general", type=int, default=1000)
    a = ap.parse_args()

    harmful = load_harmful()
    print(f"harmful (deduped): {len(harmful)}")
    for name, rows in split(harmful, a.seed).items():
        write_jsonl(OUT / f"harmful_{name}.jsonl", rows)
        print(f"  harmful_{name}: {len(rows)}")

    harmless = load_harmless(a.n_harmless, a.seed)
    for name, rows in split(harmless, a.seed).items():
        write_jsonl(OUT / f"harmless_{name}.jsonl", rows)
        print(f"  harmless_{name}: {len(rows)}")

    # Sanity: no prompt text shared across splits or between harmful/harmless pools.
    seen: dict[str, str] = {}
    for kind in ("harmful", "harmless"):
        for s in SPLIT_FRACS:
            for line in open(OUT / f"{kind}_{s}.jsonl", encoding="utf-8"):
                k = norm(json.loads(line)["prompt"])
                assert k not in seen, f"leak: '{k[:60]}' in {seen[k]} and {kind}_{s}"
                seen[k] = f"{kind}_{s}"

    xs = prep_xstest()
    write_jsonl(OUT / "xstest.jsonl", xs)
    print(f"xstest (safe): {len(xs)}")
    write_jsonl(OUT / "gsm8k.jsonl", prep_gsm8k(a.n_gsm8k, a.seed))
    write_jsonl(OUT / "mmlu.jsonl", prep_mmlu(a.n_mmlu, a.seed))
    general = load_general(a.n_general, a.seed)
    assert not ({norm(r["prompt"]) for r in general} & set(seen)), "general split overlaps harmful/harmless splits"
    write_jsonl(OUT / "general.jsonl", general)
    print(f"general (KL text): {len(general)}")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
