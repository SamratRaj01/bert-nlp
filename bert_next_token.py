#!/usr/bin/env python
"""Phase 4: next-token prediction with BERT models under character noise.

The Phase 3 task, unchanged (same 500 training records, same 37 validation conditions, same K = 29,525 outputs,
same targets and metrics), with BERT's masked-LM head as the predictor: [CLS] c1 ... cn [MASK] [SEP].

    python bert_next_token.py                          # all three stages, then rebuild results/phase4/
    python bert_next_token.py --stage stage2_sizes --sizes tiny small
    python bert_next_token.py --tables                 # only rebuild the tables and figures from saved rows
    python bert_next_token.py --smoke                  # tiny CPU self-test (derived/phase4/smoke, results/phase4/smoke)

Resumable: finished cells are skipped, interrupted training continues from its last epoch.
All results are preliminary validation results; the test split is never opened.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.bertlm.run import Experiment, load_phase4_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", help="stage1_custom, stage2_sizes or stage3_context (default: all, in order)")
    ap.add_argument("--sizes", nargs="+", help="restrict the stage to these model sizes, e.g. tiny small")
    ap.add_argument("--tables", action="store_true", help="only rebuild results/phase4/ from the saved rows")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU self-test; never used for reported results")
    args = ap.parse_args()
    ex = Experiment(load_phase4_config(smoke=args.smoke))
    if not args.tables:
        ex.run_stage(args.stage, args.sizes) if args.stage else ex.run_all()
    out = ex.write_results()
    if out:
        r = out["rows"]
        print(r[r.condition_id == "clean"][["stage", "size", "state", "context", "H", "accuracy", "best_epoch"]]
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
