"""P3: train / fine-tune on the clean training records (Phase 3 recipe), resumable after a crash.

Same rules as Phase 3 / Phase 4a: Adam, batch 128, <=5 epochs, shuffle generator seeded once (101) and drawn
epoch by epoch, the epoch with the lowest clean-validation loss is kept (strict improvement: a tie keeps the
earlier epoch). New here: gradient clipping and per-size learning rates (pretrained models), micro-batching with
gradient accumulation (same effective batch), fp16 autocast + loss scaling on GPU, and a checkpoint after every
epoch so a re-run continues from the last finished epoch instead of starting over.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..neural.train import pick_best_epoch                 # the Phase 3 selection rule, shared
from .data import Corpus, contexts, to_torch
from .evaluate import evaluate_corpus
from .store import atomic_torch_save


def train(model, train_c: Corpus, val_c: Corpus, n: int, t: dict, device, ckpt: Path, log=print) -> dict:
    """t: lr, batch_size, micro_batch, eval_batch, max_epochs, seed, grad_clip, weight_decay, ckpt_optimizer."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    N, bs, mb = train_c.T, t["batch_size"], min(t["micro_batch"], t["batch_size"])
    gen = torch.Generator().manual_seed(t["seed"])
    state = {"epoch": 0, "history": [], "best_state": None, "best_loss": float("inf"), "untrained": None}
    ckpt = Path(ckpt)
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        if ck.get("opt") is not None:
            opt.load_state_dict(ck["opt"])
        state = {k: ck[k] for k in state}
        if use_amp and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        for _ in range(state["epoch"]):                              # replay the shuffles of finished epochs
            torch.randperm(N, generator=gen)
        log(f"    resumed from checkpoint after epoch {state['epoch']}")
    if state["untrained"] is None:
        state["untrained"] = evaluate_corpus(model, val_c, n, t["eval_batch"], device)
    for epoch in range(state["epoch"] + 1, t["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(N, generator=gen).numpy()
        total, t0 = 0.0, time.time()
        for i in range(0, N, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(idx), mb):
                sub = idx[j:j + mb]
                ctx, tgt = to_torch(contexts(train_c, sub, n), device), to_torch(train_c.tgt[sub], device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    logits = model(ctx)
                loss = F.cross_entropy(logits.float(), tgt, reduction="sum") / len(idx)   # sum over micro-batches = batch mean
                scaler.scale(loss).backward()
                total += float(loss.detach()) * len(idx)
            if t.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt); scaler.update()
        v = evaluate_corpus(model, val_c, n, t["eval_batch"], device)
        state["history"].append({"epoch": epoch, "train_loss": total / N, "val_loss": v["H"], "val_accuracy": v["accuracy"]})
        if v["H"] < state["best_loss"]:
            state["best_loss"] = v["H"]
            state["best_state"] = {k: p.detach().to("cpu", copy=True) for k, p in model.state_dict().items()}
        state["epoch"] = epoch
        log(f"    epoch {epoch}  train {total / N:.4f}  val {v['H']:.4f}  acc {v['accuracy']:.4f}  ({time.time() - t0:,.0f}s)")
        atomic_torch_save({"model": model.state_dict(), "opt": opt.state_dict() if t.get("ckpt_optimizer", True) else None,
                           "scaler": scaler.state_dict() if use_amp else None, **state}, ckpt)
    best = pick_best_epoch([h["val_loss"] for h in state["history"]])
    for h in state["history"]:
        h["selected"] = h["epoch"] == best
    model.load_state_dict(state["best_state"])
    model.eval()
    return {"model": model, "history": state["history"], "best_epoch": best,
            "untrained_val_loss": state["untrained"]["H"], "untrained_val_accuracy": state["untrained"]["accuracy"]}
