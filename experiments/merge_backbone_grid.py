"""Fold ONE backbone's sweep columns into the shared per-scenario grid.

``sweep_grid.py`` writes a whole ``grid_<scenario>.csv`` per backbone, holding
that backbone's columns and nothing else. The shared grid the figures and the
2x2 read is those files merged side by side. Running a new backbone must ADD its
columns without disturbing the ones already there -- re-scoring the finished
backbones would cost GPU-hours to reproduce numbers that cannot have changed.

THE CELL'S IDENTITY IS (scenario, alpha, delta_pct) AND NOTHING ELSE.

``s_in``, ``n_inliers``, ``n_anomalies`` and ``n_total`` are DERIVED -- ``s_in``
from ``delta_pct`` through ``s_for_pct``, the counts from ``alpha`` and ``n`` --
so joining on them adds no discrimination and exactly one failure mode: ``s_in``
is a float computed independently on each side, and two evaluations of one
formula can land a unit in the last place apart. Measured here, they did:
121.43758852675396 against 121.43758852675397, on 3 of 11 delta levels. Joined
on, that turns a 121-cell merge into 154 rows -- 88 matched, 33 orphans on each
side -- and every downstream consumer either sees holes or, if it validates,
refuses to run. Hence: identity columns only, rounded, which is the same
precaution ``aggregation_2x2.py`` takes before ITS join.

A LEFT JOIN THAT MAY NOT CHANGE THE ROW COUNT. The new backbone's grid covers
the same cells as the shared one, so anything else is a mismatch to raise on
rather than to write out.

Run::

    python experiments/merge_backbone_grid.py --grid ./output/underdetermination \\
        --tag dae --scenarios ood-faces attribute-bald
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tailgen.data.registry import list_pairs

KEY = ["scenario", "alpha", "delta_pct"]


def round_keys(df: pd.DataFrame) -> pd.DataFrame:
    """Round the float identity columns, so two writers' last digits cannot differ."""
    for c in ("alpha", "delta_pct"):
        df[c] = df[c].round(6)
    return df


def merge_one(grid_dir: str, tag: str, scenario: str, require_fd: bool = True) -> str:
    dst = os.path.join(grid_dir, f"grid_{scenario}.csv")
    src = os.path.join(grid_dir, f"_{tag}", f"grid_{scenario}.csv")
    if not os.path.exists(src):
        raise SystemExit(f"no sweep for {tag}/{scenario} at {src}")
    # round_trip: pandas' default csv float parser is ~1 ULP lossy, which is the
    # very failure this module exists to avoid.
    new = round_keys(pd.read_csv(src, float_precision="round_trip"))
    cols = KEY + [c for c in new.columns if c.startswith(f"{tag}_")]

    if os.path.exists(dst):
        old = round_keys(pd.read_csv(dst, float_precision="round_trip"))
        # Drop this tag's existing columns FIRST: re-running after a retrained
        # encoder must replace them, not collide into _x/_y suffixes.
        old = old.drop(columns=[c for c in old.columns if c.startswith(f"{tag}_")])
        merged = old.merge(new[cols], on=KEY, how="left", validate="one_to_one")
        if len(merged) != len(old):
            raise SystemExit(f"{dst}: merge changed the row count {len(old)} -> "
                             f"{len(merged)}; refusing to write")
    else:
        merged = new

    added = [c for c in merged.columns if c.startswith(f"{tag}_")]
    holes = {c: int(merged[c].isna().sum()) for c in added}
    if require_fd and f"{tag}_fd" not in merged.columns:
        raise SystemExit(f"{dst}: the sweep produced no {tag}_fd column; "
                         f"aggregation_2x2.py joins it and will refuse to run")
    bad = {c: n for c, n in holes.items() if n}
    if bad:
        raise SystemExit(f"{dst}: {bad} cells have no value after the join; "
                         f"refusing to write a grid with holes in it")
    merged.to_csv(dst, index=False)
    print(f"  grid_{scenario}.csv  {len(merged)} cells, "
          f"{len(added)} {tag} columns: {' '.join(added)}")
    return dst


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--grid", default=os.path.join(REPO, "output", "underdetermination"),
                   help="Directory holding grid_<scenario>.csv and _<tag>/.")
    p.add_argument("--tag", required=True, help="Backbone whose columns to fold in.")
    p.add_argument("--scenarios", nargs="+", default=list_pairs())
    p.add_argument("--no-require-fd", action="store_true",
                   help="Allow a sweep that did not compute fd. The 2x2 joins "
                        "<tag>_fd, so this is only for a metrics subset run.")
    args = p.parse_args()
    for sc in args.scenarios:
        merge_one(args.grid, args.tag, sc, require_fd=not args.no_require_fd)


if __name__ == "__main__":
    main()
