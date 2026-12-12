# CS620 Research Project — Phase 4 Plan

**Course:** CS620 Research Project, Fall 2026 (instructor: Chhabra)
**Phase:** 4 — *BERT as a next-token predictor under character noise*
**Team:** Samrat · Prazol (workstream split to be agreed)
**Current scope:** all three stages **ran on a Colab T4 on 2026-12-12** (22 model states × 37 conditions = 814 rows, ≈ 1 h 50 min, 1.76 compute units); write-up in `docs/phase4_summary.md`. The earlier Colab package (`experiment/`) was folded into the project layout and deleted: `src/bertlm/`, `configs/phase4.yaml`, `bert_next_token.py`, `tools/build_phase4_notebook.py` → `phase4.ipynb`, and `tests/test_bertlm.py`. BERT-Large was **dropped** from the size ladder (team decision, 2026-12-12).
**Status:** all results will be **preliminary validation results**. The test split stays sealed.

Source: the overall brief `docs/assignment/CS620 Research Project - Robust NLP Under Character Noise.pdf` (§9 Measures) and the Phase 3 plan's "next architecture" recommendation (§5).

---

## 1. What Phase 4 must show

> How does character noise change next-token prediction of BERT models, and does a **bigger model** or a
> **bigger input window** help?

We swap the Phase 3 FFNN for BERT's masked-LM head and keep **everything else identical**. Each target is predicted
from the n observed tokens before it:

```
[CLS] c1 … cn [MASK] [SEP]   →   read the MLM head at [MASK], keep the K = 29,525 output columns, softmax over K
```

- A context slot before the record start is `[PAD]` with attention-mask 0, so `[MASK]` is always at position n+1.
- End-of-record is scored with the `[SEP]` column. BERT has no EOS token, so this is a documented stand-in.
- No future token is ever visible, and nothing crosses a record boundary.

Metrics are the Phase 3 ones: summed loss S in float64, **H = S / T** (nats per target), exp(H), and top-1 accuracy.

**Not a claim about BERT's natural behaviour.** BERT was pretrained to fill masks with **both sides visible**, so the
left-only setup is out of its usual setting. Report null, mixed and contrary results, and compare each model with its
**own clean score** (ΔH), not raw levels across model families.

---

## 2. What carries forward (nothing is regenerated)

Phase 4 reads the **same files Phase 3 reads**, through the same helpers (`src.neural.run.build_output_space`,
`load_records`). It does not use copied or pre-tokenized data.

| Component | Source | Use |
|---|---|---|
| 500 clean training records (A1 slice) | `derived/phase2/train_a1_slice.jsonl` | training / fine-tuning, T = 35,642 |
| 37 noisy validation files (3 ops × p ∈ {0.01, 0.05, 0.10, 0.20} × seeds {11, 23, 47} + clean) | `derived/phase2/noisy/*.jsonl` | scoring |
| K = 29,525 output set, WordPiece pipeline | `src.lm.vocab.wordpiece_vocab`, `src.lm.tokenize` (`bert-base-uncased` @ `86b5e093…`) | outputs, tokenization; every model's vocab must hash-match |
| Expected target counts | `results/phase3/ngram_control.csv` (`T`) | the **run stops** if any T differs |
| Phase 3 FFNN rows and n-gram control | `results/phase3/neural_condition_rows.csv`, `ngram_control.csv` | comparison in stage 1 |
| Phase 4a BERT-Tiny rows (n = 2) | `results/phase4/phase4a/` (moved from the old package) | regression check S2-R |
| Selection rule | `src.neural.train.pick_best_epoch` | shared with Phase 3 |

**Salvage check (done before deleting `experiment/`).** The repo pipeline reproduces the old package's exported data
exactly: all 38 corpora (train + 37 conditions) have identical BERT ids and targets, and K, the output tokens, the BERT
output columns and the vocab hash are identical. At n = 2 the contexts, targets and diagnostics equal `src.neural.data`.
The Phase 3 reference CSVs in the package were identical in content to `results/phase3/`.

New in Phase 4: `configs/phase4.yaml`, `src/bertlm/`, `bert_next_token.py`, `phase4.ipynb`,
`tools/build_phase4_notebook.py`, `tests/test_bertlm.py`, `derived/phase4/`, `results/phase4/`.

---

## 3. Model states and training recipe

| State | Meaning |
|---|---|
| **naked** | random init (seed 101), never trained. It should score H ≈ ln K = 10.29. |
| **trained** | the same random init, trained on the 500 records |
| **pretrained** | published weights, zero-shot |
| **finetuned** | published weights, trained on the 500 records |

Recipe (Phase 3): Adam, batch 128, ≤ 5 epochs, seed 101, **dropout 0** (set explicitly, because BERT's library default is 0.1),
no weight decay. The epoch with the lowest clean-validation loss is kept, and the earlier epoch wins a tie.

| Who | Learning rate | Grad clip |
|---|---|---|
| random init (custom, tiny) | 1e-3 | none (the exact Phase 3 recipe) |
| fine-tuned tiny / small / base | 1e-3 / 3e-4 / 5e-5 | 1.0 |

On a GPU, training uses fp16 autocast with loss scaling and micro-batching with gradient accumulation (the effective batch
stays 128). Identical (context, target) pairs are scored once and shared across conditions. This gives the same numbers with less work.

---

## 4. Steps (do in order, one stage at a time)

Run from `phase4.ipynb` (walk-through) or `python bert_next_token.py [--stage …] [--sizes …]`. Both share
`derived/phase4/`, so work done in one is skipped in the other.

| Part | What | Check that it worked | Status |
|---|---|---|---|
| **P0** | Freeze `configs/phase4.yaml`; pick the device (`auto` = cuda, then mps, then cpu) | config loads; environment printed; cost floor shown | done |
| **P1** | Data from the repo files; n-token contexts | T parity: train 35,642, clean 35,971, all 37 conditions; n = 2 equals Phase 3 framing | done |
| **P2** | `BertNextToken`: `[CLS] c1…cn [MASK] [SEP]`, K output columns, EOS → `[SEP]` | layout and column tests pass; pretrained load stops on missing head weights | done |
| **T** | Tests and smoke run | `tests/test_bertlm.py` passes; `--smoke` and the notebook in smoke mode run end to end | done |
| **S1** | **Stage 1** (`stage1_custom`, n = 2): custom BERT (hidden 64, 1 layer, 2 heads, 2,071,226 params) naked + trained; BERT-Tiny naked + trained from scratch | naked clean H ≈ 10.29; compared with FFNN mean/concat and n-gram | done |
| **S2** | **Stage 2** (`stage2_sizes`, n = 2): tiny (4.4M), small (29M), base (110M), each zero-shot and fine-tuned | vocab hash matches; no missing weights; Hub commit recorded | done |
| **S2-R** | Regression check vs Phase 4a | tiny naked and pretrained within 1e-3 (cpu/mps) / 5e-3 (cuda). **Passed: mps pre-check max diff 1.7e-6; T4 run max diff 4.0e-4 (tolerance 5e-3), 74 rows.** Tiny *trained* is **expected** to differ (Phase 4a had dropout 0.1) | done |
| **S3** | **Stage 3** (`stage3_context`): tiny and base, zero-shot and fine-tuned, at n = **8, 16, 32**; each context fine-tuned separately | context-2 baseline from S2; clean H and ΔH at p = 0.10 against n | done |
| **F1** | `write_results()`: `results/phase4/bert_*.csv`, `bert_run_info.json`, figures | 10 states × 37 at n = 2, plus 4 states × 3 contexts × 37; seed min–max labelled "not a CI" | done |
| **F2** | Write-up `docs/phase4_summary.md` | every number traces to `rows.jsonl`; limits (§7) stated | done |

**Cost.** The package's own estimate (20 TFLOPs, unmeasured) is about **0.6 T4 GPU-hours** without BERT-Large. Stage 3 at
context 32 with base is the largest share (about 0.3 h). The real wall time will be higher (see nuance N9). The notebook logs the measured rate.

---

## 5. Questions each stage answers

1. **S1: architecture at a matched budget.** With roughly the same number of trainable parameters as the FFNNs and the same 500 records,
   does a (tiny) transformer predict better, and does it degrade differently under noise?
2. **S2: model size.** Does a bigger pretrained BERT have a lower clean H, and is its **ΔH under noise smaller**
   (more robust) or just shifted? Does fine-tuning change robustness, or only the level?
3. **S3: context length.** Does more left context help clean prediction, and does it **dilute** noise (more intact
   tokens to lean on) or **amplify** it (more corrupted tokens in view)?
4. **Across stages: which operation hurts most** (insertion / deletion / substitution), and does the ranking from Phases 2–3 hold for BERT?

---

## 6. Nuances found while reviewing the package (decide before running)

These come from reviewing the old `experiment/` package (now folded into `src/bertlm/`). Items marked **fix** are cheap and worth doing before the GPU run.
Items marked **state** belong in the write-up.

Status after the move into `src/bertlm/`: **resolved** items are built and tested; the rest stay open or go in the write-up.

| # | Nuance | Why it matters | Action |
|---|---|---|---|
| N1 | **The brief forbids calling a BERT score a standard left-to-right perplexity** (§9). The tables report `PP = exp(H)`. | A reviewer will flag it. | **resolved**: kept as `PP` for continuity with Phase 3, labelled "exp(H), not a left-to-right perplexity" in code, tables and figures. |
| N2 | **`H_true` is not carried forward.** Phase 3 E2 showed that H = S/T changes denominator with the operation, because insertion adds targets, and that the operation ranking changes on `S / T_clean`. | Without it, "which operation hurts most" is not comparable to Phase 3. | **resolved**: `H_true` and `dH_true` in every row and summary; operation ranking uses them. |
| N3 | **"Sized like the FFNNs" means total trainable count, not shape.** About 97% of the custom BERT's ≈ 2.0M parameters are its *random* 64-d word embeddings (30,522 × 64). The FFNN gets the *frozen pretrained* 768-d BERT table for free and trains ≈ 2.0M on top. | The S1 comparison is not like-for-like on information. | **state** it in S1. |
| N4 | **`[SEP]` right after `[MASK]` tells BERT the sequence ends there.** Zero-shot BERT will lean toward sentence-final tokens (".", EOS). Pretraining never masks `[SEP]`, so the EOS target (500 of 35,971 clean targets, 1.4%) is poorly defined for pretrained models. | Biases zero-shot rows; affects all sizes equally, so ΔH is safer than raw H. | **partly resolved**: `H_no_eos` in every row; the bias itself is stated. |
| N5 | **Long context is capped by record length.** Records average ~71 pieces and nothing crosses a record boundary, so at n = 32 the first 32 targets of every record see a padded, shorter context. That is **41.8%** of clean targets (22.0% at n = 16, 11.1% at n = 8), but only 28.3% under `ins-p0.10-s11`, because noisy records are longer. Noise also fragments words, so a fixed token window covers **fewer words** in noisy text. | "Context 32" is not 32 tokens for many targets, and the shortfall differs between clean and noisy conditions. Context and noise effects are entangled. | **resolved**: `ctx_truncated_share` in every row; notebook section 2 shows the shares. |
| N6 | **Left padding leaves a positional gap.** Pad slots sit between `[CLS]` and the first real token, so short contexts land at later position IDs than pretrained BERT is used to. | A small extra mismatch for zero-shot models near record starts. | **state**. |
| N7 | **Pretrained head is not verified.** `build_pretrained` records `missing_keys` but does not stop if `cls.predictions.*` is missing. A random head would make "zero-shot" meaningless. | Silent failure mode, especially for the Google miniatures. | **resolved**: `build_pretrained` stops on any missing weight. |
| N8 | **Reproducibility pins.** Colab runs `pip install transformers` unpinned, but the lock file has `transformers==5.16.1`. Only `bert-base-uncased` has a pinned revision; tiny and small do not. A change in init order across versions would break the S2-R naked regression. | Rerun drift; failed regression with no code change. | **partly resolved**: the notebook no longer pip-installs; it uses the project environment (`requirements.lock.txt`: transformers 5.16.1). The Hub commit actually loaded is recorded per cell. Tiny/small revisions are still unpinned. |
| N9 | **The cost estimate is a floor.** It counts encoder FLOPs only. It ignores the MLM head (hidden × 30,522 per scored pair), attention, Python/data overhead and Drive I/O, and it assumes 20 TFLOPs, which is optimistic for a T4. | Do not plan around 0.6 h. | Run S1 and tiny first, and read the logged pairs/s. |
| N10 | **Deduplication shrinks with context.** Unique pairs fall from 51% of 1.76M targets at n = 2 to 89% at n = 32, so the reuse saving mostly disappears in S3. | S3 costs more than its share of cells suggests. | **state** in run notes. |
| N11 | **fp16 on GPU.** Logits are computed under fp16 autocast and cast to float32 before the loss. Results are not bit-identical to Phase 4a's CPU run (hence the 5e-3 tolerance). | Fine for ΔH comparisons; not for claims at the 1e-3 level. | **state**. |
| N12 | **Uncertainty.** Seed min–max is variation across corruption draws, not a CI. The brief asks for "summary with uncertainty", and Phase 2 built article IDs for a document-level bootstrap. | The final paper needs real intervals. | Later: bootstrap over articles from the saved per-pair losses (the cache has them). |
| N13 | **Selection on the reported set.** The best epoch is chosen on the same 500 clean validation records that are reported, so clean scores are slightly optimistic. | Same caveat as Phase 3. | **state**. |
| N14 | **Pretraining overlap.** BERT was pretrained on BooksCorpus and English Wikipedia, and WikiText comes from Wikipedia. | Zero-shot clean levels may be inflated. | **state**; lean on ΔH. |
| N15 | **Provenance gaps in the repo.** The package README cites `tools/export_phase4_data.py` and `tools/build_phase4_notebook.py`, but neither is in the repo. The Phase 4a code is not in the repo either; only its result CSVs are copied. The repo-root `phase4.ipynb` is an **empty 0-byte file**. | The data copies and notebooks cannot be regenerated or audited from the repo. | **resolved**: data now comes from the repo, the notebook has a builder (`tools/build_phase4_notebook.py`), Phase 4a results live in `results/phase4/phase4a/`, and the empty `phase4.ipynb` was replaced. Phase 4a *code* is still not in the repo. |
| N16 | **Folder name.** Locally the package is `experiment/`, but the notebooks expect `MyDrive/phase4` on Colab. | A wrong name fails the setup assert. | **resolved**: the notebook runs from the repo root; on Colab set `REPO_ON_DRIVE`. |
| N17 | **Geometry is not in this package.** The brief's representation layer (layer-wise clean/noisy cosine) and the Phase 3 recommendation (frozen encoder, layer-wise drift, pseudo-perplexity) are not covered. | Phase 4 currently extends only the prediction workstream. | Decide whether a layer-wise drift workstream joins Phase 4 or is deferred. |

---

## 7. Limits to state in the write-up

- Left-only context is not BERT's training setting (§1), and the EOS target uses `[SEP]` (N4).
- Pretrained models may have seen overlapping Wikipedia text (N14). Compare ΔH, not raw H.
- Random-init models see only 500 records and overfit quickly. Small and base are never trained from scratch.
- Clean scores are slightly optimistic because of selection on the reported set (N13).
- fp16 GPU numbers are not bit-identical to CPU (N11). Seed min–max is not a CI (N12).
- BERT-Large is not run. The size ladder stops at base (110M).
- No causal claims. Ethics as in Phases 1–3: this is a robustness study, not filter evasion.

---

## 8. Outputs

- `derived/phase4/rows.jsonl` (one row per cell × condition, the source of truth) and `cells/*.json` (tracked).
  `models/`, `ckpt/` and `cache/` are git-ignored.
- `results/phase4/bert_condition_rows.csv`, `bert_noise_summary.csv`, `bert_training_history.csv`, `bert_run_info.json`.
- Figures in `results/phase4/figures/`: `stage1_custom_{H,dH,dH_true,accuracy}.png`, `stage2_sizes_{…}.png`,
  `stage3_context.png`, `stage3_{tiny,base}_dH.png`.
- `docs/phase4_summary.md`: method, checks, results and caveats.
