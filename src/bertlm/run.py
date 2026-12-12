"""P0-P7 as one resumable pipeline; `bert_next_token.py` (repo root) is a thin wrapper and `phase4.ipynb` the walk-through.

Reuses the Assignment 2 records, noisy files, output vocabulary and WordPiece pipeline exactly as Phase 3 does
(`src.neural.run`), and the Phase 3 metric definitions. A "cell" = one model state at one context length.

Every finished (cell, condition) result is appended to `derived/phase4/rows.jsonl` at once; a re-run skips whatever
is already there, resumes interrupted training from its last finished epoch, and reuses the score cache of
interrupted scoring. Tables and figures in `results/phase4/` are rebuilt from the saved rows only.
"""
from __future__ import annotations

import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from ..config import ROOT
from ..geometry.drift import OP_ORDER, condition_ids, parse_condition
from ..geometry.embeddings import RESULTS_P3_DIR
from ..neural.run import build_output_space, load_records
from ..neural.train import resolve_device
from ..phase2_config import load_phase2_config
from .data import encode_texts, row_keys
from .evaluate import score_conditions
from .model import SEP, BertNextToken, build_pretrained, build_random, check_vocab, output_columns, state_sha256, vocab_hash
from .store import Rows, ScoreCache, atomic_torch_save, atomic_write_bytes, cfg_hash
from .train import train

PHASE4_CONFIG_PATH = ROOT / "configs" / "phase4.yaml"
DERIVED_P4_DIR = ROOT / "derived" / "phase4"
RESULTS_P4_DIR = ROOT / "results" / "phase4"
PHASE4A_DIR = RESULTS_P4_DIR / "phase4a"
T_CLEAN = 35971                                   # clean validation target count, the H_true denominator
T_TRAIN = 35642


def load_phase4_config(path: Path | str = PHASE4_CONFIG_PATH, smoke: bool = False) -> dict:
    """The `bert:` block of configs/phase4.yaml, with the smoke-test reductions applied when asked."""
    p4 = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = dict(p4["bert"], label=p4["label"], smoke_mode=bool(smoke))
    if smoke:
        s = cfg["smoke"]
        cfg["training"] = dict(cfg["training"], max_epochs=s["max_epochs"])
        keep = {tuple(c) for c in s["cells"]}
        st = [{**x, "contexts": [n for n in x["contexts"] if n in s["contexts"]],
               "cells": [c for c in x["cells"] if tuple(c) in keep]} for x in cfg["stages"]]
        cfg["stages"] = [x for x in st if x["contexts"] and x["cells"]]
    return cfg


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return resolve_device(name)


class Experiment:
    def __init__(self, cfg: dict, work: Path | None = None, log=print):
        self.cfg, self.log = cfg, log
        self.smoke = cfg["smoke_mode"]
        self.work = Path(work) if work else DERIVED_P4_DIR / ("smoke" if self.smoke else "")
        self.device = pick_device(cfg["runtime"]["device"])
        torch.set_num_threads(int(cfg["runtime"]["torch_threads"]))
        self.rows = Rows(self.work / "rows.jsonl")
        self._load_data()

    # ---- P1: data -----------------------------------------------------------------------------------
    def _load_data(self) -> None:
        p2 = load_phase2_config()
        pipe, vocab, _, hf_ids = build_output_space(p2)
        self.vocab, self.K, self.eos_id = vocab, vocab.size, vocab.end_id
        self.bert_vocab_sha256 = vocab_hash(hf_ids)
        self.out_cols = output_columns([SEP if t == vocab.end else hf_ids[t] for t in vocab.tokens])
        train_rec, cond_rows = load_records()
        names = condition_ids(p2)
        sm = self.cfg["smoke"] if self.smoke else {}
        if self.smoke:
            names = [c for c in sm["conditions"] if c in names]
            train_rec = train_rec[:sm["train_records"]]
        elif self.cfg["evaluation"]["conditions"] == "seed11":
            names = [c for c in names if c == "clean" or c.endswith("-s11")]
        lim = sm.get("eval_records")
        self.cond_names = names
        self.train_c = encode_texts("train", [r["text"] for r in train_rec], pipe, vocab, hf_ids)
        self.conds = {c: encode_texts(c, [r["noisy_text"] for r in cond_rows[c][:lim]], pipe, vocab, hf_ids) for c in names}
        if not self.smoke:                                         # exact parity with Assignments 2-3
            exp = pd.read_csv(RESULTS_P3_DIR / "ngram_control.csv").set_index("condition_id")["T"]
            bad = {c: (k.T, int(exp[c])) for c, k in self.conds.items() if k.T != int(exp[c])}
            if bad or self.train_c.T != T_TRAIN:
                raise RuntimeError(f"target-count parity failed: train T={self.train_c.T}, bad={bad}")
            self.log(f"K={self.K} outputs | train targets {self.train_c.T} | clean validation targets "
                     f"{self.conds['clean'].T} | parity with Assignments 2-3: all {len(self.conds)} conditions OK")
        else:
            self.log(f"SMOKE data: {self.train_c.T} train targets, {len(self.conds)} conditions (no parity check)")
        self.val = self.conds["clean"]

    # ---- cells --------------------------------------------------------------------------------------
    @staticmethod
    def is_random(state: str) -> bool:
        return state in ("naked", "trained")

    def _train_cfg(self, size: str, state: str, n: int) -> dict:
        t, m = self.cfg["training"], self.cfg["models"][size]
        rnd = self.is_random(state)
        tokens = t["micro_tokens_random_init"] if rnd else m["micro_tokens"]
        return {"lr": t["random_init_lr"] if rnd else m["lr"], "batch_size": t["batch_size"],
                "micro_batch": max(1, min(t["batch_size"], tokens // (n + 3))),
                "eval_batch": max(1, self.cfg["evaluation"]["eval_tokens"] // (n + 3)), "max_epochs": t["max_epochs"],
                "seed": self.cfg["seed"], "grad_clip": None if rnd else t["grad_clip"],   # random init: exact Phase 3 recipe
                "weight_decay": t["weight_decay"], "ckpt_optimizer": t["ckpt_optimizer"]}

    def cell_id(self, size: str, state: str, n: int) -> str:
        """Readable prefix + hash of everything that changes the cell's numbers (not memory-only settings)."""
        m = self.cfg["models"][size]
        tr = self._train_cfg(size, state, n) if state in ("trained", "finetuned") else None
        spec = {"model": {k: m.get(k) for k in ("arch", "pretrained", "revision")}, "state": state, "n": n,
                "seed": self.cfg["seed"], "smoke": self.smoke, "dropout": self.cfg["training"]["dropout"],
                "train": {k: v for k, v in tr.items() if k not in ("micro_batch", "eval_batch", "ckpt_optimizer")} if tr else None}
        return f"{size}-{state}-n{n}-{cfg_hash(spec)}"

    def _build(self, size: str, state: str, n: int):
        m = self.cfg["models"][size]
        if self.is_random(state):
            return BertNextToken(build_random(m["arch"], self.cfg["seed"], self.cfg["training"]["dropout"]), self.out_cols, n), {}
        if not check_vocab(m["pretrained"], self.bert_vocab_sha256, m.get("revision")):
            raise RuntimeError(f"{m['pretrained']}: WordPiece vocabulary differs from the pinned bert-base-uncased")
        mlm, info = build_pretrained(m["pretrained"], m.get("revision"), self.cfg["training"]["dropout"])
        return BertNextToken(mlm, self.out_cols, n), info

    def run_cell(self, stage: str, size: str, state: str, n: int) -> None:
        cid = self.cell_id(size, state, n)
        keys = {c: f"{cid}|{c}" for c in self.cond_names}
        label = f"[{stage}] {size} / {state} / context {n}"
        if all(self.rows.has(k) for k in keys.values()):
            self.log(f"{label}: skipped (done)")
            return
        self.log(f"{label}: start")
        t0 = time.time()
        model, load_info = self._build(size, state, n)
        meta = {"cell": cid, "stage": stage, "size": size, "state": state, "n": n, **model.counts(), "device": str(self.device)}
        model = model.to(self.device)
        wpath, mpath = self.work / "models" / f"{cid}.pt", self.work / "cells" / f"{cid}.json"
        if state in ("trained", "finetuned"):
            if wpath.exists():
                model.load_state_dict(torch.load(wpath, map_location="cpu")); self.log("    loaded finished weights")
                prev = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
                meta.update({k: prev[k] for k in ("best_epoch", "history", "untrained_val_loss", "train_cfg") if k in prev})
            else:
                tc = self._train_cfg(size, state, n)
                tr = train(model, self.train_c, self.val, n, tc, self.device, self.work / "ckpt" / f"{cid}.pt", self.log)
                atomic_torch_save({k: v.detach().cpu() for k, v in model.state_dict().items()}, wpath)
                meta.update({"best_epoch": tr["best_epoch"], "history": tr["history"],
                             "untrained_val_loss": tr["untrained_val_loss"], "train_cfg": tc})
                (self.work / "ckpt" / f"{cid}.pt").unlink(missing_ok=True)       # finished: free the optimizer checkpoint
        model.eval()
        h0 = state_sha256(model)
        batch = max(1, self.cfg["evaluation"]["eval_tokens"] // (n + 3))
        cache = ScoreCache(self.work / "cache" / f"{cid}.npz")
        res = score_conditions(model, self.conds, n, batch, self.device, cache, self.log, eos_id=self.eos_id)
        if state_sha256(model) != h0:
            raise RuntimeError("weights changed during evaluation")
        meta.update({"sha256": h0, "seconds": time.time() - t0, "load_info": load_info})
        atomic_write_bytes(mpath, json.dumps(meta, default=str).encode())
        for c, r in res.items():
            op, p, seed = parse_condition(c)
            self.rows.add({"key": keys[c], "cell": cid, "stage": stage, "size": size, "state": state, "context": n,
                           "condition_id": c, "operation": op, "p": p, "seed": -1 if seed is None else seed,
                           **r, "H_true": r["S"] / self.val.T,          # = S / 35,971 outside smoke mode **self.conds[c].diagnostics(),
                           "ctx_truncated_share": self.conds[c].truncated_share(n), "best_epoch": meta.get("best_epoch")})
        clean = res["clean"]
        self.log(f"{label}: done in {time.time() - t0:,.0f}s | clean H={clean['H']:.4f} acc={clean['accuracy']:.4f}")
        del model                                      # release GPU memory so the next, larger model starts clean
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run_stage(self, stage_name: str, sizes: list[str] | None = None) -> None:
        """Run every cell of a stage in config order; `sizes` restricts it to some model sizes (e.g. ["tiny"])."""
        st = next((s for s in self.cfg["stages"] if s["name"] == stage_name), None)
        if st is None:
            self.log(f"=== {stage_name}: not in this configuration (smoke mode?) ==="); return
        self.log(f"=== {stage_name}{'' if sizes is None else ' | sizes ' + ', '.join(sizes)} ===")
        for n in st["contexts"]:
            for size, state in st["cells"]:
                if sizes is None or size in sizes:
                    self.run_cell(stage_name, size, state, n)

    def run_all(self) -> None:
        for st in self.cfg["stages"]:
            self.run_stage(st["name"])

    # ---- P0: cost estimate --------------------------------------------------------------------------
    def cost_table(self) -> pd.DataFrame:
        """Encoder FLOPs only, at an assumed (unmeasured) throughput: a floor, not a forecast."""
        tfl = self.cfg["runtime"]["assumed_tflops"] * 1e12
        rows, uniq = [], {}
        for st in self.cfg["stages"]:
            for n in st["contexts"]:
                if n not in uniq:
                    keys = np.concatenate([row_keys(c, n) for c in self.conds.values()])
                    uniq[n] = (len(keys), len(np.unique(keys)))
                tot, u = uniq[n]
                for size, state in st["cells"]:
                    p = self.cfg["models"][size]["non_embedding_params"]
                    flops = 2 * p * (n + 3) * (u if self.cfg["evaluation"]["deduplicate"] else tot)
                    if state in ("trained", "finetuned"):
                        e = self.cfg["training"]["max_epochs"]
                        flops += 6 * p * (n + 3) * self.train_c.T * e + 2 * p * (n + 3) * self.val.T * e
                    rows.append({"stage": st["name"], "model": size, "state": state, "context": n, "targets": tot,
                                 "unique_pairs": u, "est_gpu_hours": flops / tfl / 3600})
        return pd.DataFrame(rows)

    # ---- P5-P7: tables from the saved rows ----------------------------------------------------------
    def frame(self) -> pd.DataFrame:
        df = self.rows.frame()
        if df.empty:
            return df
        clean = df[df.condition_id == "clean"].set_index("cell")
        for m in ("H", "H_true", "accuracy"):
            df[f"d{m}" if m != "accuracy" else "dAccuracy"] = df[m] - df.cell.map(clean[m])
        return df

    def cells_info(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((self.work / "cells").glob("*.json"))]

    def environment(self) -> dict:
        import transformers
        return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
                "numpy": np.__version__, "pandas": pd.__version__, "device": str(self.device),
                "gpu": torch.cuda.get_device_name(0) if self.device.type == "cuda" else None,
                "torch_threads": torch.get_num_threads(), "smoke": self.smoke,
                "note": "a fixed seed does not guarantee identical results on different hardware; fp16 autocast on cuda only"}

    def write_results(self, out_dir: Path | str | None = None) -> dict:
        """Rebuild every table and figure in results/phase4/ from the saved rows (works after a partial run)."""
        from . import figures as F
        df = self.frame()
        out = Path(out_dir) if out_dir else (RESULTS_P4_DIR / "smoke" if self.smoke else RESULTS_P4_DIR)
        if df.empty:
            self.log("no finished cells yet"); return {}
        out.mkdir(parents=True, exist_ok=True)
        df = df.drop(columns=["key"]).sort_values(["stage", "size", "state", "context", "condition_id"]).reset_index(drop=True)
        summ = summarise(df)
        info = self.cells_info()
        hist = pd.DataFrame([{"cell": i["cell"], "size": i["size"], "state": i["state"], "context": i["n"], **h}
                             for i in info for h in i.get("history") or []])
        df.to_csv(out / "bert_condition_rows.csv", index=False)
        summ.to_csv(out / "bert_noise_summary.csv", index=False)
        hist.to_csv(out / "bert_training_history.csv", index=False)
        run_info = {"label": self.cfg["label"], "K_outputs": self.K, "bert_vocab_sha256": self.bert_vocab_sha256,
                    "conditions": self.cond_names, "settings": {k: v for k, v in self.cfg.items() if k != "smoke"},
                    "cells": [{k: v for k, v in i.items() if k != "history"} for i in info],
                    "environment": self.environment()}
        (out / "bert_run_info.json").write_text(json.dumps(run_info, indent=2, default=str), encoding="utf-8")
        import matplotlib
        matplotlib.use("Agg")
        F.write_all(df, summ, out / "figures")
        self.log(f"{len(df)} condition rows, {summ.model.nunique()} noisy model states; wrote {out}")
        return {"rows": df, "summary": summ, "history": hist, "info": run_info}


def label(df: pd.DataFrame) -> pd.Series:
    return df["size"] + " / " + df["state"] + " / ctx " + df["context"].astype(str)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean / min / max over the corruption seeds per (model state, context, operation, p), as in Phase 3.
    min-max is variation across corruption draws, NOT a confidence interval."""
    noisy = df[df.operation != "clean"].copy()
    noisy["model"] = label(noisy)
    group = ["model", "stage", "size", "state", "context", "operation", "p"]
    g = noisy.groupby(group, sort=False)
    out = g.size().rename("n_seeds").reset_index()
    for m in ("H", "H_true", "PP", "accuracy", "dH", "dH_true", "dAccuracy"):
        agg = g[m].agg(["mean", "min", "max"]).reset_index()
        out[f"{m}_mean"], out[f"{m}_min"], out[f"{m}_max"] = agg["mean"], agg["min"], agg["max"]
    out["operation"] = pd.Categorical(out.operation, OP_ORDER, ordered=True)
    return out.sort_values(group).reset_index(drop=True).astype({"operation": str})


def reference_rows() -> pd.DataFrame:
    """Phase 3 FFNNs and the Assignment 2 n-gram control (results/phase3/), shaped like the BERT rows."""
    nn = pd.read_csv(RESULTS_P3_DIR / "neural_condition_rows.csv")
    ng = pd.read_csv(RESULTS_P3_DIR / "ngram_control.csv").assign(model="ngram", accuracy=float("nan"))
    df = pd.concat([nn, ng], ignore_index=True)
    names = {"mean": "FFNN mean", "concat": "FFNN concat", "ngram": "n-gram (A2)"}
    out = pd.DataFrame({"stage": "phase3", "size": df.model.map(names), "state": "trained", "context": 2,
                        "condition_id": df.condition_id, "operation": df.operation.fillna("clean"), "p": df.p,
                        "seed": df.seed, "S": df.H * df["T"], "T": df["T"], "H": df.H, "PP": df.PP, "accuracy": df.accuracy})
    out["H_true"] = out.S / T_CLEAN
    out["best_epoch"] = float("nan")              # Phase 3 histories live in results/phase3/neural_training_history.csv
    out["cell"] = out["size"]
    clean = out[out.condition_id == "clean"].set_index("cell")
    for m in ("H", "H_true", "accuracy"):
        out[f"d{m}" if m != "accuracy" else "dAccuracy"] = out[m] - out.cell.map(clean[m])
    return out


def regression_check(df: pd.DataFrame, cfg: dict, device: torch.device) -> pd.DataFrame:
    """P5: BERT-Tiny naked and pretrained at n = 2 involve no training, so they must reproduce Phase 4a."""
    ref = pd.read_csv(ROOT / cfg["regression"]["source"])
    tol = cfg["regression"]["tolerance_gpu" if device.type == "cuda" else "tolerance_cpu"]
    out = []
    for state in ("naked", "pretrained"):
        mine = df[(df["size"] == "tiny") & (df.state == state) & (df.context == 2)]
        old = ref[ref.model == state].set_index("condition_id")
        for _, r in mine.iterrows():
            out.append({"state": state, "condition_id": r.condition_id, "H_now": r.H, "H_phase4a": old.loc[r.condition_id, "H"]})
    out = pd.DataFrame(out, columns=["state", "condition_id", "H_now", "H_phase4a"])
    out["abs_diff"] = (out.H_now - out.H_phase4a).abs()
    out["ok"] = out.abs_diff < tol
    out.attrs["tolerance"] = tol
    return out
