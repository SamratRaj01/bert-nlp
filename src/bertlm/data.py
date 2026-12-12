"""P1: records -> (n-token context -> next token) examples, for any context length n.

The framing is the Phase 3 one (`src.neural.data`), generalised from n = 2 to any n: for a record with pieces
w1..wm the targets are w1..wm, EOS, and the context of target k is the n observed pieces before it, left-padded
with BOS (id -1) at the record start. Nothing crosses a record boundary and no future token is ever in a context.
At n = 2 the contexts are exactly `src.neural.data.encode_pieces(...).ctx` (tested).

Records are stored flat (one id array plus per-target offsets) and contexts are cut on demand, so a 32-token
context never has to be held for all 36K targets x 37 conditions at once.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

BOS = -1


@dataclass
class Corpus:
    """One condition (or the training set), flattened."""
    name: str
    flat_ids: np.ndarray        # all observed BERT ids, records concatenated
    rec_start: np.ndarray       # (T,) offset into flat_ids of the record each target belongs to
    k: np.ndarray               # (T,) position of the target inside its record (the EOS target has k = n_pieces)
    tgt: np.ndarray             # (T,) index in the K outputs
    n_records: int
    n_tokens: int               # observed pieces (EOS not counted)
    n_unk_targets: int          # observed pieces whose target is the [UNK] output
    n_empty_records: int
    n_continuation: int         # pieces starting with '##'

    @property
    def T(self) -> int:
        return int(len(self.tgt))

    def diagnostics(self) -> dict:
        """Same columns as the Phase 3 neural rows."""
        return {"N_records": self.n_records, "T": self.T, "n_tokens": self.n_tokens,
                "pieces_per_record": self.n_tokens / max(self.n_records, 1),
                "unk_targets": self.n_unk_targets, "unk_share": self.n_unk_targets / max(self.T, 1),
                "continuation_share": self.n_continuation / max(self.n_tokens, 1),
                "empty_records": self.n_empty_records}

    def truncated_share(self, n: int) -> float:
        """Share of targets whose n-token window reaches past the record start (their context is BOS-padded)."""
        return float((self.k < n).mean()) if self.T else 0.0


def encode_pieces(name: str, token_lists: list[list[str]], vocab, bert_ids: dict[str, int]) -> Corpus:
    flat, rec_start, ks, tgt = [], [], [], []
    n_tok = n_unk = n_empty = n_cont = 0
    for pieces in token_lists:
        off = len(flat)
        out = [vocab.map_token(p) for p in pieces] + [vocab.end_id]      # one end-of-record target
        flat.extend(bert_ids[p] for p in pieces)
        rec_start.extend([off] * len(out)); ks.extend(range(len(out))); tgt.extend(out)
        n_tok += len(pieces); n_empty += not pieces
        n_unk += sum(1 for p in pieces if vocab.is_unknown(p))
        n_cont += sum(1 for p in pieces if p.startswith("##"))
    return Corpus(name, np.asarray(flat, np.int64), np.asarray(rec_start, np.int64), np.asarray(ks, np.int64),
                  np.asarray(tgt, np.int64), len(token_lists), n_tok, n_unk, n_empty, n_cont)


def encode_texts(name: str, texts: list[str], pipeline, vocab, bert_ids: dict[str, int]) -> Corpus:
    """Tokenize whole records (no [CLS]/[SEP], no truncation), as in Phase 3."""
    return encode_pieces(name, pipeline.tokenize_batch(list(texts)), vocab, bert_ids)


def contexts(c: Corpus, rows: np.ndarray | slice, n: int) -> np.ndarray:
    """(len(rows), n) int64 contexts for the chosen targets; BOS (-1) where the window leaves the record start."""
    k, start = c.k[rows], c.rec_start[rows]
    idx = k[:, None] + np.arange(-n, 0)[None, :]
    if not len(c.flat_ids):
        return np.full(idx.shape, BOS, np.int64)
    ids = c.flat_ids[(start[:, None] + idx).clip(min=0, max=len(c.flat_ids) - 1)]
    return np.where(idx >= 0, ids, BOS)


def _multipliers(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(1, 2 ** 63, size=n + 1, dtype=np.uint64) | np.uint64(1)


def row_keys(c: Corpus, n: int, chunk: int = 20000) -> np.ndarray:
    """128-bit hash of each (context, target) pair as a structured array (a, b). Equal pairs -> equal keys."""
    m1, m2 = _multipliers(n, 12345), _multipliers(n, 98765)
    out = np.empty(c.T, np.dtype([("a", "<u8"), ("b", "<u8")]))
    with np.errstate(over="ignore"):
        for i in range(0, c.T, chunk):
            sl = slice(i, min(i + chunk, c.T))
            ctx = (contexts(c, sl, n) + 2).astype(np.uint64)               # BOS -> 1, ids -> id + 2
            tg = (c.tgt[sl] + 1).astype(np.uint64)
            out["a"][sl] = (ctx * m1[:n]).sum(1) + tg * m1[n]
            out["b"][sl] = (ctx * m2[:n]).sum(1) + tg * m2[n]
    return out


def to_torch(ctx: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(ctx).to(device)
