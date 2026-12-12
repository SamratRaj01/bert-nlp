"""Generate phase4.ipynb — the runnable Phase 4 entry point (BERT next-token prediction, parts P0–P7).

    .venv/bin/python tools/build_phase4_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace phase4.ipynb      # needs a GPU for base

PHASE4_SMOKE=1 runs the tiny CPU self-test instead (derived/phase4/smoke, results/phase4/smoke).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# CS620 Research Project — Phase 4: BERT as a Next-Token Predictor under Character Noise

**Question:** how does character noise change next-token prediction of BERT models, and does a **bigger model** or a
**bigger input window** help?

> **Matched comparison.** Everything about the task is the Phase 3 one: the same 500 clean training records, the same
> 500 validation records and 37 saved noisy files (3 operations × p ∈ {0.01, 0.05, 0.10, 0.20} × seeds {11, 23, 47},
> plus clean), the same K = 29,525 outputs, the same targets and target counts T, the same metrics.
> **Only the model (stages 1–2) or the context length (stage 3) changes.**

All results here are **preliminary validation results**; the test split is never opened.
Plan, design decisions and the nuances behind them: `docs/assignment/Phase-4/PHASE4_PLAN.md`.

| Part | What | Section |
|---|---|---|
| P0 | Config, environment, cost floor | 1 |
| P1 | Data: n-token contexts, targets, parity with Assignments 2–3 | 2 |
| P2 | How BERT predicts the next token; model states | 3 |
| S1 | Stage 1: custom BERT (≈ 2.0M) and BERT-Tiny from scratch, context 2 | 4 |
| S2 | Stage 2: tiny / small / base, zero-shot and fine-tuned, context 2 | 5 |
| S2-R | Regression check against Phase 4a | 6 |
| S3 | Stage 3: tiny and base at contexts 8, 16, 32 | 7 |
| P7 | Final tables and figures, which operation hurts most | 8 |
| — | What we can and cannot claim | 9 |

**Resumable.** Every finished (model, condition) result is saved to `derived/phase4/rows.jsonl` at once. Re-running
any cell skips finished work (`skipped (done)`), continues interrupted training from its last finished epoch, and
keeps the pairs an interrupted scoring run already scored. Stages 1–2 (tiny, small) run on a laptop (cpu or Apple
`mps`); base, and stage 3 in particular, want a CUDA GPU.

**Colab.** Put the repository folder on Google Drive, set `REPO_ON_DRIVE` below, choose *Runtime → Change runtime
type → T4 GPU*, and run all. Results are written into the repository folder on Drive.
""")

md("## 0. Setup")
code(r"""
import os, sys, json
from pathlib import Path

REPO_ON_DRIVE = "MyDrive/Bert-Project"        # Colab only: where the repository folder sits on Google Drive
try:
    from google.colab import drive             # noqa: F401
    drive.mount("/content/drive")
    os.chdir(f"/content/drive/{REPO_ON_DRIVE}")
except ImportError:
    pass
sys.path.insert(0, str(Path.cwd()))

import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.bertlm.run import (Experiment, load_phase4_config, reference_rows, regression_check, summarise,
                            DERIVED_P4_DIR, RESULTS_P4_DIR, T_CLEAN)
from src.bertlm import figures as F
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)

SMOKE = bool(os.environ.get("PHASE4_SMOKE"))   # tiny CPU self-test; never used for reported results
""")

md(r"""
## 1. P0 — Configuration and environment

`configs/phase4.yaml` inherits the records, noise grid, tokenizer revision and target framing from Phases 2–3 and
records only what is new: the models, the per-size learning rates and the three stages. **BERT-Large was dropped**
(team decision, 2026-12-12); the size ladder stops at base (110M).
""")
code(r"""
cfg = load_phase4_config(smoke=SMOKE)
ex = Experiment(cfg)
print("work dir :", ex.work)
print("device   :", ex.device)
print("label    :", cfg["label"])
print("environment:", ex.environment())
for st in cfg["stages"]:
    print(f"  {st['name']:15} contexts {st['contexts']}  cells {[f'{s}/{t}' for s, t in st['cells']]}")
""")
code(r"""
cost = ex.cost_table()
print(f"Encoder-FLOP floor at an assumed {cfg['runtime']['assumed_tflops']} TFLOPs (UNMEASURED; ignores the MLM head, "
      "attention and I/O, so real time is higher). The run logs the measured pairs/s.")
display(cost.round({"est_gpu_hours": 3}))
print(f"total floor ~ {cost.est_gpu_hours.sum():.2f} GPU hours")
""")

md(r"""
## 2. P1 — Data: n-token contexts and targets

Same framing as Phase 3 (`src.neural.data`), generalised from 2 to n previous tokens: targets are `w1 … wm EOS` for
every record, the context of a target is the n observed pieces before it, BOS-padded at the record start, and nothing
crosses a record boundary. At n = 2 the contexts equal the Phase 3 ones exactly (`tests/test_bertlm.py`).

The run **stops** unless every target count matches Assignments 2–3 (train 35,642; clean validation 35,971; all 37
per-condition T).

**Long contexts are capped by the record.** With about 71 pieces per record, a 32-token window reaches past the
record start for a large share of targets, and that share differs between clean and noisy text (noise makes records longer).
""")
code(r"""
c = ex.conds["clean"]
print("train:", ex.train_c.diagnostics())
print("clean:", c.diagnostics())
trunc = pd.DataFrame([{"condition": name, **{f"n={n}": k.truncated_share(n) for n in (2, 8, 16, 32)}}
                      for name, k in ex.conds.items() if name in ("clean", "ins-p0.10-s11", "del-p0.10-s11", "sub-p0.10-s11")])
print("share of targets whose n-token context is padded (window reaches past the record start):")
display(trunc.round(3))
""")

md(r"""
## 3. P2 — How BERT predicts the next token

Input per target: `[CLS] c1 … cn [MASK] [SEP]`. A slot before the record start is `[PAD]` with attention-mask 0, so
`[MASK]` is always at position n+1. The MLM head is read at `[MASK]` and restricted to the same K outputs as
Assignments 2–3 (softmax over K only). BERT has no EOS token, so the end-of-record target uses the `[SEP]` column, a
documented stand-in; `H_no_eos` reports the loss without those targets.

| State | Meaning |
|---|---|
| **naked** | random init (seed 101), never trained; should score H ≈ ln K = 10.29 |
| **trained** | the same random init, trained on the 500 records |
| **pretrained** | published weights, zero-shot |
| **finetuned** | published weights, trained on the 500 records |

Training recipe (Phase 3): Adam, batch 128, ≤ 5 epochs, seed 101, **no dropout** (set explicitly; BERT's library
default is 0.1), no weight decay, and the epoch with the lowest clean-validation loss is kept (an exact tie keeps the earlier epoch).
Random-init models use lr 1e-3 without clipping. Fine-tuning uses 1e-3 (tiny), 3e-4 (small) or 5e-5 (base) with
gradient clipping 1.0, because 1e-3 would wreck pretrained weights.

**Metrics** (Phase 3): `H = S / T` (nats), `H_true = S / T_clean` (the same denominator for every condition, Phase 3
extension E2), `PP = exp(H)` (exp of masked next-token cross-entropy, **not** a standard left-to-right perplexity),
and top-1 accuracy. Identical (context, target) pairs are scored once and reused across conditions.
""")
code(r"""
from src.bertlm.model import BertNextToken
ids, attn = BertNextToken.build_inputs(torch.tensor([[-1, 2023, 2003]]))      # BOS, "this", "is"
print("input ids     :", ids.tolist()[0], "  ([CLS] [PAD] this is [MASK] [SEP])")
print("attention mask:", attn.tolist()[0])
""")

md(r"""
## 4. Stage 1 — custom BERT sized like the FFNNs (context 2)

A `BertConfig` with hidden size 64, 1 layer and 2 heads has about 2.0M parameters, the trainable budget of the Phase 3
FFNNs, plus BERT-Tiny's architecture, both naked and trained from scratch on the 500 records.

> **Not like-for-like on information.** About 97% of the custom model's parameters are its *random* 64-d word
> embeddings; the FFNN gets the *frozen pretrained* 768-d BERT table for free and trains its 2.0M on top.
""")
code(r"""
ex.run_stage("stage1_custom")
""")
code(r"""
df = ex.frame()
d1 = df[df.stage == "stage1_custom"]
if len(d1):
    print("parameters:", {f"{i['size']}/{i['state']}": f"{i['parameters']:,}" for i in ex.cells_info() if i["stage"] == "stage1_custom"})
    ref = reference_rows()
    cols = ["stage", "size", "state", "context", "H", "H_true", "accuracy", "best_epoch"]
    display(pd.concat([d1[d1.condition_id == "clean"][cols], ref[ref.condition_id == "clean"][cols]]).round(4).reset_index(drop=True))
    s1 = summarise(pd.concat([ref, d1], ignore_index=True))
    for m in ("H", "dH"):
        F.plot_ops(s1, m, "Stage 1: custom BERT and BERT-Tiny vs Phase 3 FFNNs and n-gram"); plt.show()
""")

md(r"""
## 5. Stage 2 — model size ladder (context 2): tiny, small, base

One cell per model, run **in this order** (each does zero-shot, then fine-tuning), so tiny and small can be checked
before spending GPU time on base. Each published checkpoint must use the pinned `bert-base-uncased` vocabulary (hash
check) and must load every encoder and MLM-head weight. The run stops otherwise, because a random head would make
"zero-shot" meaningless.
""")
md("### 5.1 tiny (4.4M)")
code(r"""ex.run_stage("stage2_sizes", sizes=["tiny"])""")
md("### 5.2 small (29M)")
code(r"""ex.run_stage("stage2_sizes", sizes=["small"])""")
md("### 5.3 base (110M, the pinned checkpoint; the slowest stage-2 cell)")
code(r"""ex.run_stage("stage2_sizes", sizes=["base"])""")
code(r"""
df = ex.frame()
d2 = df[df.stage == "stage2_sizes"]
if len(d2):
    display(d2[d2.condition_id == "clean"][["size", "state", "H", "H_no_eos", "H_true", "accuracy", "best_epoch"]].round(4).reset_index(drop=True))
    s2 = summarise(d2)
    for m in ("H", "dH", "accuracy"):
        F.plot_ops(s2, m, "Stage 2: model sizes, zero-shot and fine-tuned"); plt.show()
""")

md(r"""
## 6. S2-R — Regression check against Phase 4a

BERT-Tiny **naked** and **pretrained** at context 2 involve no training, so this code must reproduce the saved Phase 4a
numbers (`results/phase4/phase4a/`): within 1e-3 nats on cpu/mps, within 5e-3 on a CUDA GPU (fp16). The Phase 4a
**trained** row is *not* expected to match, because that run left BERT's default dropout (0.1) on and this run trains without dropout.
""")
code(r"""
df = ex.frame()
if SMOKE:
    print("smoke mode scores a 40-record subset; the comparison with Phase 4a is skipped")
elif len(df):
    chk = regression_check(df, cfg, ex.device)
    if len(chk):
        print(f"max |difference| in H over {len(chk)} rows ({sorted(chk.state.unique())}): {chk.abs_diff.max():.2e} "
              f"(tolerance {chk.attrs['tolerance']}) ->", "OK" if chk.ok.all() else "MISMATCH, investigate")
    ref4a = pd.read_csv(RESULTS_P4_DIR / "phase4a" / "bert_condition_rows.csv")
    tr = df[(df["size"] == "tiny") & (df.state == "trained") & (df.context == 2) & (df.condition_id == "clean")]
    old = ref4a[(ref4a.model == "trained") & (ref4a.condition_id == "clean")]
    if len(tr) and len(old):
        print(f"tiny trained, clean H: this run (no dropout) {tr.H.iloc[0]:.4f} vs Phase 4a (dropout 0.1) {old.H.iloc[0]:.4f}")
""")

md(r"""
## 7. Stage 3 — bigger input space (tiny and base; contexts 8, 16, 32)

Same models, targets and noisy files; only the number of previous tokens shown to BERT changes, and each context
length gets its own fine-tuning. The context-2 baseline comes from stage 2. Unique pairs grow from about 51% of all
targets at n = 2 to about 89% at n = 32, so deduplication saves much less here.
""")
code(r"""
ex.run_stage("stage3_context")
""")
code(r"""
df = ex.frame()
d3 = df[df["size"].isin(["tiny", "base"]) & df.state.isin(["pretrained", "finetuned"])]
if d3.context.nunique() > 1:
    display(d3[d3.condition_id == "clean"][["size", "state", "context", "H", "H_true", "accuracy", "ctx_truncated_share"]]
            .sort_values(["size", "state", "context"]).round(4).reset_index(drop=True))
    F.plot_context(d3); plt.show()
""")

md(r"""
## 8. P7 — Final tables and figures (rebuilt from the saved rows only)

Writes `results/phase4/`: `bert_condition_rows.csv`, `bert_noise_summary.csv`, `bert_training_history.csv`,
`bert_run_info.json` and `figures/`. Safe to run after a partial run; it covers whatever has finished.
""")
code(r"""
out = ex.write_results()
if out:
    summ = out["summary"]
    print("change in TRUE loss (S / T_clean) at p = 0.10, mean over seeds; larger = hurts more:")
    display(summ[summ.p == 0.10].pivot_table(index="model", columns="operation", values="dH_true_mean").round(3))
    rank = (summ[summ.p == 0.10].pivot_table(index="model", columns="operation", values="dH_true_mean")
            .apply(lambda r: " > ".join(r.sort_values(ascending=False).index), axis=1))
    print(rank.to_string())
""")

md(r"""
## 9. What we can and cannot claim

* BERT was trained to fill masks with **both sides visible**; left-only context is not its natural setting, and the
  `[SEP]` right after `[MASK]` tells it the sequence ends there (it leans toward sentence-final tokens).
* The end-of-record target uses the `[SEP]` column, a stand-in; `H_no_eos` shows how much it matters.
* Pretrained models may have seen Wikipedia text overlapping WikiText. Compare each model's **change from its own clean loss**, not raw levels.
* `PP` is exp(masked next-token cross-entropy), **not** a standard left-to-right perplexity.
* Long contexts are capped by the record (section 2), so context and noise effects are entangled.
* Random-init models see only 500 records and overfit quickly; small and base are never trained from scratch.
* Model selection uses the clean validation loss on the same 500 records that are reported, so clean scores are slightly optimistic.
* fp16 on a CUDA GPU is not bit-identical to cpu/mps. Seed min–max is variation across corruption draws, not a confidence interval.
* BERT-Large is not run.
* No causal claims. Ethics as in Phases 1–3: a robustness study, not filter evasion.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, "phase4.ipynb")
print(f"wrote phase4.ipynb ({len(cells)} cells)")
