"""Seeding, JSONL logging with provenance, model loading, disk caching."""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
REPO_ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_hash() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT).decode().strip() != ""
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "no-commit"


def log_jsonl(path: str | Path, record: dict, config: dict | None = None) -> None:
    """Append a record, stamped with git hash, time and (optionally) the full config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_hash(), **record}
    if config is not None:
        rec["config"] = config
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_model(name: str, dtype: str = "bfloat16", device: str = "cuda"):
    """HF name or local path. A directory holding a PEFT adapter (adapter_config.json) is loaded onto its base
    model and MERGED, so callers (attacks) always get an ordinary model with plain weights."""
    adapter_cfg = Path(name) / "adapter_config.json"
    base_name = json.loads(adapter_cfg.read_text())["base_model_name_or_path"] if adapter_cfg.exists() else name
    tok = AutoTokenizer.from_pretrained(base_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_name, dtype=DTYPES[dtype]).to(device)
    if adapter_cfg.exists():
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, name).merge_and_unload()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


@contextmanager
def on_device(model, device):
    """Temporarily move a (possibly CPU-parked) model to `device`; put it back afterwards."""
    prev = next(model.parameters()).device
    if prev == torch.device(device) or (prev.type == "cuda" and str(device) == "cuda"):
        yield model
        return
    model.to(device)
    try:
        yield model
    finally:
        model.to(prev)
        torch.cuda.empty_cache()


def slug(name: str) -> str:
    return name.replace("\\", "/").rstrip("/").replace("/", "__").replace(":", "_")


def hash_strs(strs: list[str], *extra) -> str:
    h = hashlib.sha1()
    for s in strs:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    h.update(repr(extra).encode())
    return h.hexdigest()[:16]
