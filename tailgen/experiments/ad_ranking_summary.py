"""The AD ranking table as a CSV, so the printed numbers can be checked against the run.

Reads ad_ranking.csv (eight unsupervised detectors, mean over --runs fits) and
probe_labels.csv (the supervised upper bound and the prevalence a random ranker
scores) and writes ad_ranking_summary.csv with one row per table row and one
column per extractor and pair.

Only AP is reported, at the 3 decimals the table prints. AUROC, the standard
deviations and the permuted-label null stay in the two source CSVs.

    python tailgen/experiments/ad_ranking_summary.py
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DIR = os.path.join(REPO, "output", "09_hands_ad_ranking")
EXTRACTORS = ["inception", "clip", "dinov2"]
DETECTORS = ["kNN", "Mahalanobis", "LOF", "IForest", "OCSVM", "PCA", "ECOD", "COPOD"]


def build(ad: pd.DataFrame, probe: pd.DataFrame) -> pd.DataFrame:
    rows = []

    prev = {p: probe[probe.pair == p].prevalence.iloc[0] for p in ("2v1", "3v1")}
    rows.append({"row": "Random (prevalence)",
                 **{f"{e}_AP_{p}": prev[p] for e in EXTRACTORS for p in ("2v1", "3v1")}})

    for det in DETECTORS:
        r = {"row": det}
        for e in EXTRACTORS:
            s = ad[(ad.extractor == e) & (ad.detector == det)]
            if len(s) != 1:
                raise SystemExit(f"{e}/{det}: expected one row, found {len(s)}")
            for p in ("2v1", "3v1"):
                r[f"{e}_AP_{p}"] = float(s[f"ap_{p}_mean"].iloc[0])
        rows.append(r)

    r = {"row": "Supervised Probe"}
    for e in EXTRACTORS:
        for p in ("2v1", "3v1"):
            s = probe[(probe.extractor == e) & (probe.pair == p) & (probe.setting == "labels")]
            if len(s) != 1:
                raise SystemExit(f"{e}/{p}: expected one probe row, found {len(s)}")
            r[f"{e}_AP_{p}"] = float(s.ap.iloc[0])
    rows.append(r)

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in", dest="inp", default=DEFAULT_DIR,
                    help="Where ad_ranking.csv and probe_labels.csv live.")
    ap.add_argument("--out", default=None, help="Default: alongside the inputs.")
    ap.add_argument("--decimals", type=int, default=3, help="As the table prints them.")
    args = ap.parse_args()

    out = args.out or args.inp
    os.makedirs(out, exist_ok=True)
    table = build(pd.read_csv(os.path.join(args.inp, "ad_ranking.csv")),
                  pd.read_csv(os.path.join(args.inp, "probe_labels.csv")))
    value_cols = [c for c in table.columns if c != "row"]
    table[value_cols] = table[value_cols].round(args.decimals)

    dst = os.path.join(out, "ad_ranking_summary.csv")
    table.to_csv(dst, index=False, float_format=f"%.{args.decimals}f")
    print(table.to_string(index=False))
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
