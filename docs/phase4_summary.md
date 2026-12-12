# Phase 4 — BERT as a next-token predictor under character noise: notes

**Status:** all three stages ran (22 model states × 37 conditions = 814 rows). All results are **preliminary validation results**; the test split is not opened.
**Run it:** `python bert_next_token.py` (resumable; `--stage`, `--sizes`, `--tables`) writes `derived/phase4/` and `results/phase4/`. Walk-through: `phase4.ipynb`. Plan and nuances: `docs/assignment/Phase-4/PHASE4_PLAN.md`.
**This run:** Colab Tesla T4, 2026-12-12, about 1 h 50 min, 1.76 compute units; torch 2.14.1+cu130, transformers 5.16.1, fp16 autocast. Full log: `derived/phase4/run.log`.

## Method
- **Task.** The Phase 3 task, unchanged. For every token in a record, predict it from the n previous observed tokens. Contexts reset at each record and are BOS-padded at the start, targets are `w1 … wm EOS`, and the run uses the same 500 clean training records (35,642 targets), the same 500 validation records with the 37 saved noisy versions, and the same K = 29,525 outputs.
- **Predictor.** BERT's masked-LM head on `[CLS] c1 … cn [MASK] [SEP]`. BOS slots are `[PAD]` with attention-mask 0, so `[MASK]` is always at position n+1. The head is read at `[MASK]` and restricted to the K output columns (softmax over K). The end-of-record output uses the `[SEP]` column, a stand-in, because BERT has no EOS token.
- **Model states.** *naked* = random init (seed 101), never trained; *trained* = the same init trained on the 500 records; *pretrained* = published weights, zero-shot; *finetuned* = published weights trained on the 500 records.
- **Models** (all share the pinned `bert-base-uncased` WordPiece vocabulary, checked by hash; Hub commits recorded):

  | Model | Parameters | Non-embedding | Hub commit |
  |---|---|---|---|
  | custom (hidden 64, 1 layer, 2 heads) | 2,071,226 | 49,984 | (random init) |
  | tiny `google/bert_uncased_L-2_H-128_A-2` | 4,416,698 | 396,544 | `30b0a37c` |
  | small `google/bert_uncased_L-4_H-512_A-8` | 28,795,194 | 12,609,536 | `606e4d55` |
  | base `bert-base-uncased` (pinned since Phase 1) | 109,514,298 | 85,054,464 | `86b5e093` |

  BERT-Large was dropped (team decision).
- **Training (Phase 3 recipe).** Adam, batch 128, ≤ 5 epochs, seed 101, no dropout (set explicitly; BERT's default is 0.1), no weight decay. The epoch with the lowest clean-validation loss is kept, and an exact tie keeps the earlier epoch. Random-init models use lr 1e-3 with no clipping. Fine-tuning uses lr 1e-3 (tiny), 3e-4 (small) or 5e-5 (base) with gradient clipping 1.0.
- **Stages.** (1) custom and tiny from scratch at n = 2; (2) tiny, small and base, zero-shot and fine-tuned, at n = 2; (3) tiny and base, zero-shot and fine-tuned, at n = 8, 16 and 32, each context fine-tuned separately.
- **Scoring.** Teacher-forced, with the Phase 3 metrics: `H = S / T` (nats), accuracy = top-1 correct / T, and `PP = exp(H)`. For BERT, `PP` is the exponential of masked next-token cross-entropy with left-only context, **not** a standard left-to-right perplexity. Also reported:
  - `H_true = S / 35,971`: the same denominator for every condition (Phase 3 E2).
  - `H_no_eos`: H with the end-of-record targets left out.
  - The share of targets whose context window is padded.

  Identical (context, target) pairs are scored once and reused across conditions.

## Checks that passed
- Target counts match Assignments 2–3 exactly: train 35,642, clean validation 35,971, and all 37 per-condition T.
- The repo data path reproduces the earlier Colab package's exported data exactly (all 38 corpora, K, output columns, vocab hash). At n = 2 the contexts, targets and diagnostics equal `src.neural.data`.
- **Regression against Phase 4a:** BERT-Tiny naked and pretrained at n = 2 (74 rows) reproduce the saved numbers within 4.0e-4 nats on the T4 (tolerance 5e-3) and within 1.7e-6 on mps.
- Naked models score H ≈ ln K = 10.29 (custom 10.31, tiny 10.29).
- No pretrained checkpoint had missing encoder or MLM-head weights. Weight hashes were identical before and after scoring for every cell.
- Zero-shot base's unusual clean loss (below) was re-computed in fp32 on mps and matched the fp16 T4 value: 15.5414 both times.
- 9 Phase 4 tests pass (`tests/test_bertlm.py`).

## Results — clean validation
| Model | n = 2 | n = 8 | n = 16 | n = 32 |
|---|---|---|---|---|
| *Phase 3 FFNN concat (reference)* | 7.283 (13.8%) | | | |
| *Phase 3 FFNN mean (reference)* | 7.503 (9.8%) | | | |
| *n-gram control, A2 (reference)* | 7.549 | | | |
| custom, trained from scratch | 7.301 (10.4%) | | | |
| tiny, trained from scratch | 7.198 (12.9%) | | | |
| tiny, zero-shot | 7.276 (6.3%) | 7.187 (6.6%) | 7.909 (5.4%) | 8.132 (5.2%) |
| tiny, fine-tuned | 6.594 (17.8%) | 6.379 (18.6%) | 6.402 (18.5%) | 6.383 (18.5%) |
| small, zero-shot | 7.007 (9.7%) | | | |
| small, fine-tuned | 6.067 (19.0%) | | | |
| base, zero-shot | 15.541 (3.1%) | 14.190 (4.0%) | 13.915 (4.4%) | 14.241 (4.6%) |
| base, fine-tuned | 5.508 (21.5%) | 4.562 (29.1%) | 4.261 (31.8%) | **4.100 (33.3%)** |

Loss H in nats per target (top-1 accuracy in brackets). Lower H is better; uniform guessing is ln K = 10.29.

- **Architecture at a matched budget (stage 1).** Trained from scratch on the 500 records, the 2.0M custom BERT (7.30) is level with the FFNN concatenation model (7.28), and BERT-Tiny's architecture is slightly better (7.20). Tiny trained from scratch beats FFNN concat in all 12 noisy operation × rate cells, by 0.08–0.18 nats. A transformer is not worse than the FFNN at this budget, even though the custom model's embeddings are random and the FFNN's are pretrained.
- **Model size (stage 2).** After fine-tuning, a bigger model gives lower clean loss at every step: tiny 6.59, small 6.07, base 5.51. All three beat the FFNNs and the n-gram. Zero-shot does not follow the same order: small (7.01) beats tiny (7.28), but base is far worse (see the next point).
- **Zero-shot base is worse than uniform guessing (15.54 nats).** In our input `[SEP]` follows `[MASK]` directly, which tells BERT the mask is the last token of the sequence. Zero-shot base predicts "." for 78% and ";" for 18% of targets, so 88% of targets score worse than uniform (median loss 16.0 nats). Leaving out the end-of-record targets barely changes this (H_no_eos 15.47). Tiny and small make the same assumption less confidently, so it costs them less. More context weakens the effect (14.19 at n = 8, 13.92 at n = 16) but does not remove it. Fine-tuning removes it completely. This is the left-only, `[SEP]`-terminated setup at work, not evidence that base is a poor language model.
- **Context length (stage 3).** Fine-tuned base keeps improving with more context: 5.51 → 4.56 → 4.26 → 4.10 from n = 2 to 32, and accuracy rises from 21.5% to 33.3%. Fine-tuned tiny improves only up to n = 8 (6.38) and is flat after that. Zero-shot tiny gets *worse* beyond n = 8 (8.13 at n = 32).
- **Overfitting.** Every trained or fine-tuned model reached its lowest validation loss at **epoch 1**, and validation loss rose in every later epoch. For example, fine-tuned tiny at n = 8 went 6.38, 7.00, 7.78, 8.62, 9.52, and fine-tuned base at n = 32 went 4.10, 4.43, 4.90, 5.19, 5.38.

## Results — under noise
Increase in per-target loss over each model's own clean loss (ΔH, nats), and the drop in accuracy (points), at p = 0.10, mean of seeds 11, 23 and 47:

| Model | ΔH del | ΔH ins | ΔH sub | Δacc del | Δacc ins | Δacc sub |
|---|---|---|---|---|---|---|
| n-gram control (A2) | 0.60 | 0.97 | 0.93 | — | — | — |
| FFNN concat | 0.82 | 1.34 | 1.27 | −4.7 | −6.4 | −6.0 |
| tiny, trained from scratch | 0.80 | 1.27 | 1.21 | −4.1 | −5.7 | −5.4 |
| tiny, fine-tuned (n = 2) | 1.47 | 2.03 | 1.95 | −7.3 | −9.0 | −8.7 |
| small, fine-tuned (n = 2) | 1.60 | 2.10 | 2.01 | −8.3 | −10.0 | −9.7 |
| base, fine-tuned (n = 2) | 1.96 | 2.50 | 2.36 | −9.9 | −11.7 | −11.4 |
| base, fine-tuned (n = 8) | 2.69 | 3.27 | 3.14 | −15.3 | −17.5 | −17.4 |
| base, fine-tuned (n = 32) | 2.87 | 3.45 | 3.34 | −17.6 | −20.2 | −20.1 |

- **Noise raises loss and lowers accuracy** in all 720 noisy rows of the trained, fine-tuned and zero-shot models (every operation, rate and seed). The increase grows with the rate everywhere except two zero-shot models at n = 32: base for all three operations, and tiny for insertion and substitution. These rise to p = 0.10 and then fall back slightly at p = 0.20 (zero-shot base at n = 32, deletion: 0.14, 0.49, 0.58, 0.32). The only models noise does not hurt are the two naked ones, which are near-uniform: their loss barely moves (|ΔH| < 0.01 nats), and 51 of their noisy rows are a hair below their own clean value.
- **Better models lose more.** The ordering of ΔH follows clean quality: n-gram < FFNN ≈ tiny from scratch < fine-tuned tiny < small < base, and base loses more again with longer context. At p = 0.20 insertion, fine-tuned base at n = 32 rises by 4.22 nats and loses 26.0 accuracy points; the n-gram rises by 1.38. Pretraining, fine-tuning, size and context all improve clean prediction more than they protect it from noise.
- **…but the best model is still best in absolute terms.** Fine-tuned base at n = 32 has the lowest raw H in all 12 operation × rate cells. Its margin over the n-gram shrinks from about 3 nats at p = 0.01 to 0.61–0.73 nats at p = 0.20. If the trend continues, heavier noise would erase the advantage, but Phase 4 does not test rates above 0.20.
- **Which operation hurts most.** On ΔH, insertion > substitution > deletion in 66 of 88 model × rate cells. Most exceptions are at p = 0.01, where substitution edges out insertion. This is the same ranking as Phases 2–3. On `H_true` (fixed denominator) the ranking is the same, but those numbers also grow with the number of extra targets each operation creates (insertion at p = 0.20 nearly doubles T, from 35,971 to 69,947), so ΔH is the cleaner robustness comparison.
- **Zero-shot base is the exception on accuracy:** it barely loses any (−0.4 to −1.2 points), because it was barely right on clean text either (3.1%).

## Caveats
- BERT was pretrained to fill masks with **both sides visible**. Left-only context, with `[SEP]` right after the mask, is not its natural setting, and the zero-shot rows mostly measure that mismatch. Compare each model with its own clean score, not raw levels across model families.
- The end-of-record target uses the `[SEP]` column. Removing those targets changes clean H by −0.07 to +0.16 nats, depending on the model.
- **Long contexts are capped by the record.** Nothing crosses a record boundary, so the n-token window is BOS-padded for 2.8%, 11.1%, 22.0% and 41.8% of clean targets at n = 2, 8, 16 and 32. Noise makes records longer, which lowers those shares (22.5% at n = 32 under `ins-p0.20-s11`). Context-length and noise effects are therefore entangled.
- Pretrained models may have seen Wikipedia text that overlaps WikiText, which can flatter zero-shot and fine-tuned clean levels.
- 500 training records against 29,525 outputs: every trained model overfits after one epoch. Epoch selection uses the same clean validation records that are reported, so clean scores are slightly optimistic.
- One run per cell (seed 101). The min–max over the 3 corruption seeds is variation across random corruptions of one model, **not** a confidence interval.
- This run used fp16 autocast on a T4. It is not bit-identical to cpu/mps (Phase 4a check: max difference 4.0e-4 nats). Trained weights were not kept (only their SHA-256 in `derived/phase4/cells/`), so re-scoring a trained cell means retraining it.
- Tiny and small have no pinned revision in the config; the commits actually loaded are recorded above.
- No causal claims. No claim is made about how BERT's internal representations change under noise; this phase measures prediction only.

## Files
`configs/phase4.yaml`, `src/bertlm/{data,model,train,evaluate,store,figures,run}.py`, `bert_next_token.py`, `tools/build_phase4_notebook.py`, `phase4.ipynb`, `tests/test_bertlm.py`,
`derived/phase4/{rows.jsonl, cells/*.json, run.log}`,
`results/phase4/{bert_condition_rows.csv, bert_noise_summary.csv, bert_training_history.csv, bert_run_info.json, figures/*.png, phase4a/}`.
