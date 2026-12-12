"""P2: BERT as an n-token-context next-token predictor.

Input per target: [CLS] c1 ... cn [MASK] [SEP]. A context slot before the record start (BOS, id -1) is [PAD] with
attention-mask 0, so [MASK] is always at position n+1. The MLM head is read at [MASK] and only the K output columns
are kept (softmax over K), EOS = the [SEP] column. At n = 2 this is exactly the Phase 4a layout.

Like the Phase 3 networks, the model returns raw logits; the softmax is inside the loss.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn

CLS, SEP, MASK, PAD = 101, 102, 103, 0


def vocab_hash(vocab: dict[str, int]) -> str:
    return hashlib.sha256(json.dumps(sorted(vocab.items()), ensure_ascii=True).encode()).hexdigest()


def output_columns(bert_id: list[int]) -> np.ndarray:
    """K output index -> BERT vocabulary column. EOS (exported as -1) uses [SEP]."""
    cols = np.asarray([SEP if b < 0 else b for b in bert_id], np.int64)
    if len(set(cols.tolist())) != len(cols):
        raise ValueError("two outputs map to the same BERT column")
    if (cols == SEP).sum() != 1 or {PAD, CLS, MASK} & set(cols.tolist()):
        raise ValueError("a special token ([PAD]/[CLS]/[MASK]/extra [SEP]) is used as an output")
    return cols


class BertNextToken(nn.Module):
    def __init__(self, mlm: nn.Module, out_cols: np.ndarray, n_ctx: int):
        super().__init__()
        self.mlm, self.n_ctx = mlm, int(n_ctx)
        self.register_buffer("out_cols", torch.as_tensor(out_cols, dtype=torch.long), persistent=False)

    @staticmethod
    def build_inputs(ctx: torch.Tensor):
        B, n = ctx.shape
        dev = ctx.device
        real = ctx >= 0
        ids = torch.cat([torch.full((B, 1), CLS, device=dev), torch.where(real, ctx, torch.full_like(ctx, PAD)),
                         torch.full((B, 1), MASK, device=dev), torch.full((B, 1), SEP, device=dev)], dim=1)
        ones = torch.ones((B, 1), dtype=torch.long, device=dev)
        attn = torch.cat([ones, real.long(), ones, ones], dim=1)
        return ids, attn

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:           # raw logits over the K outputs
        ids, attn = self.build_inputs(ctx)
        h = self.mlm.bert(input_ids=ids, attention_mask=attn).last_hidden_state[:, self.n_ctx + 1]
        return self.mlm.cls(h).index_select(1, self.out_cols)

    def counts(self) -> dict:
        return {"parameters": sum(p.numel() for p in self.mlm.parameters()),
                "non_embedding": sum(p.numel() for n_, p in self.mlm.named_parameters()
                                     if "embeddings" not in n_ and "cls.predictions" not in n_)}


def build_random(arch_cfg: dict, seed: int, dropout: float = 0.0):
    """Randomly initialised BertForMaskedLM from a BertConfig dict (the 'naked' model).
    BERT's default dropout is 0.1; the Phase 3 recipe is NO dropout, so it is set explicitly (default 0)."""
    from transformers import BertConfig, BertForMaskedLM
    torch.manual_seed(seed)
    return BertForMaskedLM(BertConfig(**arch_cfg, hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout))


def build_pretrained(name: str, revision: str | None = None, dropout: float = 0.0):
    """Published weights. Stops if any encoder or MLM-head weight was missing from the checkpoint: a randomly
    initialised head would make 'zero-shot' meaningless while still producing plausible-looking numbers."""
    from transformers import BertForMaskedLM
    mlm, info = BertForMaskedLM.from_pretrained(name, revision=revision, output_loading_info=True,
                                                hidden_dropout_prob=dropout, attention_probs_dropout_prob=dropout)
    info = {k: sorted(v) for k, v in info.items() if k in ("missing_keys", "unexpected_keys")}
    missing = [k for k in info["missing_keys"] if not k.endswith("position_ids")]
    if missing:
        raise RuntimeError(f"{name}: weights missing from the checkpoint (would be random): {missing[:5]}")
    info["commit"] = getattr(mlm.config, "_commit_hash", None)          # the Hub revision actually loaded
    return mlm, info


def check_vocab(name: str, expected_sha: str, revision: str | None = None) -> bool:
    from transformers import AutoTokenizer
    return vocab_hash(AutoTokenizer.from_pretrained(name, revision=revision).get_vocab()) == expected_sha


def state_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
