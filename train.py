"""Cross-validate, fit on all of train.csv, and write predictions for test.csv.

    python train.py              # CV + final fit + outputs/predictions.csv
    python train.py --skip-cv    # skip CV, use --rounds directly
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import gpu_model as g

# Chosen by spec-grouped CV (see README). Shallow trees generalize best to unseen specs.
PARAMS = dict(learning_rate=0.08, max_depth=3)
OUT_DIR = Path(__file__).resolve().parent / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--rounds", type=int, default=2700, help="boosting rounds when --skip-cv is set")
    args = ap.parse_args()

    train, test = g.load_data()
    n_unique = g.spec_key(train, g.SPEC_COLUMNS).nunique()
    print(f"train: {len(train)} rows, {n_unique} unique specs | test: {len(test)} rows")

    rounds = args.rounds
    if not args.skip_cv:
        cv = g.cross_validate(train, params=PARAMS, dedupe=True, log_target=True)
        print("Spec-grouped 5-fold CV (validation specs never seen in training):")
        print(f"  per unique spec: {cv['spec']}")
        print(f"  per original row: {cv['row']}")
        # Final model trains on all specs (1.25x the data of a CV fold), so give it a bit more rounds.
        rounds = int(cv["best_rounds"] * 1.1)
        print(f"  rounds: {cv['best_rounds']} (CV mean) -> {rounds} for the final fit")

    model = g.SpecAwareModel(params=PARAMS, n_rounds=rounds, dedupe=True, log_target=True).fit(train)
    pred = model.predict(test)
    seen = model.is_seen(test)
    print(f"test rows with a spec seen in train (exact lookup): {seen.sum()} ({seen.mean():.1%}); "
          f"predicted by XGBoost: {(~seen).sum()}")

    OUT_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame({g.ID: test[g.ID], g.TARGET: pred})
    out.to_csv(OUT_DIR / "predictions.csv", index=False)
    print(f"wrote {OUT_DIR / 'predictions.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
