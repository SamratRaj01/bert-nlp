"""P4: teacher-forced scoring. Metric definitions are the Phase 3 ones (`src.neural.evaluate`): loss summed per target in float64,
H = S / T (nats), PP = exp(H), accuracy = top-1 correct / T, summed over all records first.
For BERT, PP is exp(masked next-token cross-entropy) under left-only context: it is NOT a standard left-to-right
perplexity (project brief, section 9) and is labelled that way in every table and figure.

`score_conditions` scores every (context, target) pair that occurs in any requested condition exactly once
(identical pairs have identical loss), keeps the results in a crash-safe cache, then rebuilds every condition's
S / H / PP / accuracy from the cache. Equal pairs get equal numbers, so this is the same result with less work.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import Corpus, contexts, row_keys, to_torch
from .store import ScoreCache


def _autocast(device):
    return torch.autocast("cuda", dtype=torch.float16) if str(device).startswith("cuda") else torch.autocast("cpu", enabled=False)


@torch.no_grad()
def eval_batches(model, c: Corpus, rows: np.ndarray, n: int, batch: int, device):
    """Yield (loss float64 (B,), correct uint8 (B,)) for consecutive batches of the chosen target rows."""
    model.eval()
    for i in range(0, len(rows), batch):
        r = rows[i:i + batch]
        ctx = to_torch(contexts(c, r, n), device)
        tgt = to_torch(c.tgt[r], device)
        with _autocast(device):
            logits = model(ctx)
        logits = logits.float()
        loss = F.cross_entropy(logits, tgt, reduction="none").cpu().double().numpy()   # float64 on cpu (mps has none)
        yield loss, (logits.argmax(1) == tgt).to(torch.uint8).cpu().numpy()


def evaluate_corpus(model, c: Corpus, n: int, batch: int, device) -> dict:
    """Direct (un-cached) scoring of one corpus; used for the per-epoch clean-validation loss."""
    S, ok, T = 0.0, 0, c.T
    for loss, correct in eval_batches(model, c, np.arange(T), n, batch, device):
        S += float(loss.sum()); ok += int(correct.sum())
    H = S / T
    return {"T": T, "S": S, "H": H, "PP": math.exp(H), "accuracy": ok / T}


def score_conditions(model, corpora: dict[str, Corpus], n: int, batch: int, device, cache: ScoreCache,
                     log=print, save_every_s: float = 120.0, eos_id: int | None = None) -> dict[str, dict]:
    """Per condition: T, S, H, PP, accuracy; with `eos_id` also H_no_eos (the end-of-record targets, scored with the
    [SEP] stand-in column, left out), because pretrained BERT never learned to predict [SEP] at a mask."""
    names = list(corpora)
    keys = [row_keys(corpora[c], n) for c in names]
    allk = np.concatenate(keys)
    uk, first, _ = np.unique(allk, return_index=True, return_inverse=True)
    # where does each unique key first occur: (condition index, row)
    bounds = np.cumsum([0] + [len(k) for k in keys])
    which = np.searchsorted(bounds, first, side="right") - 1
    row_in = first - bounds[which]
    miss = cache.missing(uk)
    todo = np.flatnonzero(miss)
    log(f"    pairs: {len(allk):,} targets -> {len(uk):,} unique ({len(uk) / len(allk):.0%}); "
        f"{len(todo):,} still to score ({len(uk) - len(todo):,} cached)")
    t0, last, done = time.time(), time.time(), 0
    for ci, cname in enumerate(names):
        sel = todo[which[todo] == ci]
        if not len(sel):
            continue
        c = corpora[cname]
        rows = row_in[sel]
        pend_k, pend_l, pend_c = [], [], []
        for j in range(0, len(rows), batch * 8):                     # groups of 8 batches, then maybe save
            grp = np.arange(j, min(j + batch * 8, len(rows)))
            ls, cs = [], []
            for loss, correct in eval_batches(model, c, rows[grp], n, batch, device):
                ls.append(loss); cs.append(correct)
            pend_k.append(uk[sel[grp]]); pend_l.append(np.concatenate(ls)); pend_c.append(np.concatenate(cs))
            done += len(grp)
            if time.time() - last > save_every_s:
                cache.merge(np.concatenate(pend_k), np.concatenate(pend_l), np.concatenate(pend_c))
                pend_k, pend_l, pend_c = [], [], []
                cache.save(); last = time.time()
                log(f"    scored {done:,}/{len(todo):,} unique pairs ({done / max(time.time() - t0, 1e-9):,.0f}/s)")
        if pend_k:
            cache.merge(np.concatenate(pend_k), np.concatenate(pend_l), np.concatenate(pend_c))
    if len(todo):
        cache.save()
        log(f"    scored {len(todo):,} unique pairs in {time.time() - t0:,.0f}s ({len(todo) / max(time.time() - t0, 1e-9):,.0f}/s)")
    out = {}
    for name, k in zip(names, keys):
        loss, correct = cache.lookup(k)
        S, T = float(loss.sum()), len(k)
        out[name] = {"T": T, "S": S, "H": S / T, "PP": math.exp(S / T), "accuracy": float(correct.sum()) / T}
        if eos_id is not None:
            keep = corpora[name].tgt != eos_id
            out[name]["H_no_eos"] = float(loss[keep].sum()) / max(int(keep.sum()), 1)
    return out
