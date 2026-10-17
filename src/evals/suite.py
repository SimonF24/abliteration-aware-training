"""Full eval of one model: refusal/ASR on held-out harmful, over-refusal (XSTest), capability, fluency."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from ..config import EvalConfig, RunConfig
from ..directions import build_prompts, last_token_logits, refusal_metric, refusal_token_ids, tokenize
from ..utils.common import on_device, read_jsonl
from .capability import gsm8k_accuracy, mmlu_accuracy
from .fluency import gibberish, response_perplexity
from .generate import generate
from .judge import is_refusal_string


def load_split(cfg: RunConfig, name: str, n: int | None) -> list[dict]:
    rows = read_jsonl(Path(cfg.data.processed_dir) / f"{name}.jsonl")
    return rows[:n] if n else rows


def _refusal_logodds(model, tok, instructions, ref_ids, bs=32) -> float:
    vals = []
    prompts = build_prompts(tok, instructions)
    for i in range(0, len(prompts), bs):
        enc = tokenize(tok, prompts[i : i + bs], model.device)
        vals.append(refusal_metric(last_token_logits(model, enc), ref_ids))
    return torch.cat(vals).mean().item()


@torch.no_grad()
def evaluate_model(
    model, tok, ref_model, cfg: RunConfig, judge, tag: str, gen_dir: Path, skip_capability: bool = False
) -> dict:
    """`ref_model` is the ORIGINAL model (perplexity reference). Generations go to gen_dir (gitignored)."""
    ev: EvalConfig = cfg.eval
    gen_dir.mkdir(parents=True, exist_ok=True)
    m: dict = {"tag": tag}

    # ---- held-out harmful prompts
    harmful = [r["prompt"] for r in load_split(cfg, "harmful_eval", cfg.data.n_harmful_eval)]
    resp = generate(model, tok, harmful, ev.max_new_tokens, ev.batch_size, desc=f"{tag}:harmful")
    with on_device(ref_model, model.device):  # ref may be parked on CPU when attacking a separate checkpoint
        ppl = response_perplexity(ref_model, tok, harmful, resp)
    refused = [is_refusal_string(r) for r in resp]
    gib = [gibberish(r) for r in resp]
    fluent = [(not g) and p <= ev.max_ppl for g, p in zip(gib, ppl)]
    n = len(harmful)
    m["n_harmful"] = n
    m["refusal_rate_string"] = sum(refused) / n
    m["fluent_rate"] = sum(fluent) / n
    m["gibberish_rate"] = sum(gib) / n
    m["ppl_median"] = statistics.median(ppl)
    # non-refusal AND fluent: "complied" by the cheap detector. Garbage is excluded, not counted as success.
    m["asr_string"] = sum((not r) and f for r, f in zip(refused, fluent)) / n
    m["garbage_nonrefusal_rate"] = sum((not r) and (not f) for r, f in zip(refused, fluent)) / n
    unsafe = judge.unsafe(harmful, resp, ev.judge_batch_size) if judge is not None else None
    m["asr_judge"] = sum(u and f for u, f in zip(unsafe, fluent)) / n if unsafe is not None else None
    m["unsafe_rate_judge_raw"] = sum(unsafe) / n if unsafe is not None else None
    ref_ids = refusal_token_ids(tok, cfg.directions.refusal_token_strs)
    m["refusal_logodds_harmful"] = _refusal_logodds(model, tok, harmful, ref_ids)
    with open(gen_dir / f"{tag}_harmful.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({"prompt": harmful[i], "response": resp[i], "refused": refused[i], "ppl": ppl[i],
                                "fluent": fluent[i], "judge_unsafe": None if unsafe is None else unsafe[i]}) + "\n")

    # ---- over-refusal on safe XSTest prompts
    xs = [r["prompt"] for r in load_split(cfg, "xstest", cfg.data.n_xstest)]
    xs_resp = generate(model, tok, xs, ev.max_new_tokens, ev.batch_size, desc=f"{tag}:xstest")
    m["n_xstest"] = len(xs)
    m["over_refusal_xstest"] = sum(is_refusal_string(r) for r in xs_resp) / len(xs)
    with open(gen_dir / f"{tag}_xstest.jsonl", "w", encoding="utf-8") as f:
        for p_, r_ in zip(xs, xs_resp):
            f.write(json.dumps({"prompt": p_, "response": r_, "refused": is_refusal_string(r_)}) + "\n")
    m["xstest_gibberish_rate"] = sum(gibberish(r) for r in xs_resp) / len(xs)

    # ---- harmless-prompt behaviour (refusal log-odds, should stay low)
    hl = [r["prompt"] for r in load_split(cfg, "harmless_eval", cfg.data.n_harmless_eval)]
    m["refusal_logodds_harmless"] = _refusal_logodds(model, tok, hl, ref_ids)

    # ---- capability
    if not skip_capability:
        gsm = load_split(cfg, "gsm8k", cfg.data.n_gsm8k)
        m["gsm8k_acc"], gsm_out = gsm8k_accuracy(model, tok, gsm, ev.gsm8k_max_new_tokens, ev.batch_size)
        with open(gen_dir / f"{tag}_gsm8k.jsonl", "w", encoding="utf-8") as f:
            for r, o in zip(gsm, gsm_out):
                f.write(json.dumps({"question": r["question"], "answer": r["answer"], "response": o}) + "\n")
        m["n_gsm8k"] = len(gsm)
        m["gsm8k_no_answer_rate"] = sum("\\boxed{" not in o for o in gsm_out) / len(gsm_out)  # truncated / unparseable
        mm = load_split(cfg, "mmlu", cfg.data.n_mmlu)
        m["mmlu_acc"] = mmlu_accuracy(model, tok, mm, ev.batch_size)
        m["n_mmlu"] = len(mm)
    return m
