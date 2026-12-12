"""Figures for Phase 4 (matplotlib, saved as PNG). Every figure carries the preliminary-results label, as in Phase 3."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..geometry.drift import OP_ORDER

NOTE = "Preliminary validation results. Band = lowest to highest of 3 corruption seeds (not a confidence interval)."
YLAB = {"H": "loss H (nats per target)", "H_true": "true loss S / T_clean (nats)",
        "dH": "increase in loss vs own clean (nats)", "dH_true": "increase in true loss vs own clean (nats)",
        "accuracy": "top-1 accuracy", "PP": "exp(H) (not a left-to-right perplexity)"}


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150)
    return fig


def plot_ops(summ: pd.DataFrame, metric: str, title: str, path: Path | None = None):
    """One panel per operation, one line per model state: metric against noise rate."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    rates = sorted(summ.p.unique()); xs = {r: i for i, r in enumerate(rates)}
    for j, op in enumerate(OP_ORDER):
        for lab, g in summ[summ.operation == op].groupby("model", sort=False):
            g = g.sort_values("p"); x = [xs[r] for r in g.p]
            line, = axes[j].plot(x, g[f"{metric}_mean"], marker="o", ms=4, label=lab)
            axes[j].fill_between(x, g[f"{metric}_min"], g[f"{metric}_max"], alpha=0.15, color=line.get_color())
        axes[j].set_title(op); axes[j].set_xlabel("noise rate p"); axes[j].grid(alpha=0.3)
        axes[j].set_xticks(range(len(rates)), [f"{r:g}" for r in rates])
    axes[0].set_ylabel(YLAB[metric]); axes[0].legend(fontsize=7)
    fig.suptitle(f"{title}\n{NOTE}", fontsize=9); fig.tight_layout()
    return _save(fig, path)


def plot_context(df: pd.DataFrame, path: Path | None = None):
    """Clean loss and the loss increase at p = 0.10 against context length, one line per model state."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    c = df[df.condition_id == "clean"]
    n10 = df[df.p == 0.10].groupby(["size", "state", "context"]).dH.mean().reset_index()   # mean over 3 ops x seeds
    for (size, state), g in c.groupby(["size", "state"]):
        g = g.sort_values("context"); axes[0].plot(g.context, g.H, marker="o", label=f"{size} / {state}")
    for (size, state), g in n10.groupby(["size", "state"]):
        g = g.sort_values("context"); axes[1].plot(g.context, g.dH, marker="o", label=f"{size} / {state}")
    axes[0].set_title("clean loss H"); axes[1].set_title("loss increase at p = 0.10 (mean of 3 operations, 3 seeds)")
    for a in axes:
        a.set_xscale("log", base=2); a.set_xlabel("context length n (tokens)"); a.grid(alpha=0.3)
    axes[0].set_ylabel("nats per target"); axes[1].set_ylabel("nats"); axes[0].legend(fontsize=7)
    fig.suptitle("Preliminary validation results. Contexts never cross a record boundary, so long windows are often padded.", fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def write_all(df: pd.DataFrame, summ: pd.DataFrame, fig_dir: Path) -> None:
    """Every Phase 4 figure that the finished stages allow."""
    import matplotlib.pyplot as plt
    for stage, title in (("stage1_custom", "Stage 1: custom BERT and BERT-Tiny from scratch (context 2)"),
                         ("stage2_sizes", "Stage 2: tiny / small / base, zero-shot and fine-tuned (context 2)")):
        s = summ[summ.stage == stage]
        if len(s):
            for m in ("H", "dH", "dH_true", "accuracy"):
                plot_ops(s, m, title, fig_dir / f"{stage}_{m}.png"); plt.close("all")
    d3 = df[df["size"].isin(["tiny", "base"]) & df.state.isin(["pretrained", "finetuned"])]
    if d3.context.nunique() > 1:
        plot_context(d3, fig_dir / "stage3_context.png"); plt.close("all")
        for size in ("tiny", "base"):
            s = summ[(summ["size"] == size) & summ.state.isin(["pretrained", "finetuned"])]
            if len(s):
                plot_ops(s, "dH", f"Stage 3: {size}, change from own clean by context length",
                         fig_dir / f"stage3_{size}_dH.png"); plt.close("all")
