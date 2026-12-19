"""Roll the four degradation families' finished CSVs into one readable report.

Pure reduction: it reads only artifacts that stages 02 and 05 already wrote and
recomputes nothing, so every number here is traceable to the grid or the
ceilings run that produced it. Elastic lives at the top of each output
directory, the three new families in a ``<family>/`` subdirectory.

    python tailgen/experiments/family_report.py

Outputs, under ``--out``::

    SUMMARY.md                      the tables, as read
    ceilings_all_families.csv       05_ceilings rows, + a degradation column
    exchange_rate_all_families.csv  02 exchange rates, FD rows
    monotonicity.csv                FD along delta at alpha=0, per cell
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from tailgen.degradation import list_families, get_family

# The four the reviewer asked about, in the order the paper reports them.
FAMILIES = ["elastic", "noise", "blur", "jpeg"]

# All five scenarios: attribute-glasses was added to the three new families on
# 2026-11-09, so every family now covers the same set as the elastic run.
SCENARIOS = ["ood-faces", "ood-scenes", "attribute-bald", "attribute-glasses",
             "count-shapes"]
SHORT = {"ood-faces": "faces", "ood-scenes": "scenes",
         "attribute-bald": "bald", "attribute-glasses": "glasses",
         "count-shapes": "shapes"}
BACKBONES = ["inception", "clip", "dinov2"]


def to_md(df: pd.DataFrame, index: bool = True, dec: int = 3) -> str:
    """Render a frame as a markdown pipe table.

    Hand-rolled rather than ``to_markdown``, which needs ``tabulate``: this
    reducer exists to make the finished numbers readable and is not worth a
    dependency the rest of the repo does not have.
    """
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{round(v, dec):g}")
        else:
            d[c] = d[c].astype(str)
    head = ([str(d.index.name or "")] if index else []) + [str(c) for c in d.columns]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join("---" for _ in head) + "|"]
    for key, row in d.iterrows():
        cells = ([str(key)] if index else []) + list(row.values)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def d_windows(root: str) -> dict[str, tuple[float, float]]:
    """The per-family D window, read off the stage script that applied it.

    ``scripts/05_ceilings.sh`` is the single source of truth for which delta
    range the reported median is taken over; parsing it here keeps the report
    from carrying a second, driftable copy of those numbers.
    """
    path = os.path.join(root, "scripts", "05_ceilings.sh")
    out: dict[str, tuple[float, float]] = {}
    if not os.path.exists(path):
        return out
    pat = re.compile(r'^\s*(\w+)\)\s+H=\S+\s+D_WINDOW=\$\{D_WINDOW:-"([\d.]+)\s+([\d.]+)"\}')
    for line in open(path):
        m = pat.match(line)
        if m:
            out[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return out


def fam_dir(stage: str, family: str, root: str) -> str:
    """Every family lives in its own subdirectory, elastic included."""
    return os.path.join(root, "output", stage, family)


def ceilings(root: str) -> pd.DataFrame:
    out = []
    for f in FAMILIES:
        df = pd.read_csv(os.path.join(fam_dir("05_ceilings", f, root),
                                      "ceilings_summary.csv"))
        df = df[df.scenario.isin(SHORT.values())].copy()
        df.insert(0, "degradation", f)
        df.insert(1, "delta_unit", get_family(f).unit_short)
        df.insert(2, "h", get_family(f).step)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def exchange(root: str) -> pd.DataFrame:
    out = []
    for f in FAMILIES:
        df = pd.read_csv(os.path.join(fam_dir("02_underdetermination", f, root),
                                      "exchange_rate.csv"))
        df = df[df.scenario.isin(SCENARIOS)].copy()
        df.insert(0, "degradation", f)
        df.insert(1, "delta_unit", get_family(f).unit_short)
        out.append(df)
    return pd.concat(out, ignore_index=True)


def monotonicity(root: str) -> pd.DataFrame:
    """FD along the degradation axis at alpha=0, per (family, scenario, backbone).

    The alpha=0 column IS the clean degradation sweep: no contamination, one
    level per row. A negative step means the metric read a more degraded set as
    closer to the reference, which is worth knowing per cell rather than as a
    single pass/fail for the family.
    """
    rows = []
    for f in FAMILIES:
        d = fam_dir("02_underdetermination", f, root)
        for sc in SCENARIOS:
            p = os.path.join(d, f"grid_{sc}.csv")
            if not os.path.exists(p):
                continue
            g = pd.read_csv(p)
            g = g[g.alpha == 0].sort_values("delta_pct")
            lv = g.delta_pct.to_numpy(float)
            for bb in BACKBONES:
                col = f"{bb}_fd"
                if col not in g.columns:
                    continue
                v = g[col].to_numpy(float)
                dv = np.diff(v)
                swing = float(v[-1] - v[0])
                down = dv < -1e-12
                i = int(dv.argmin()) if len(dv) else -1
                rows.append({
                    "degradation": f, "delta_unit": get_family(f).unit_short,
                    "scenario": SHORT[sc], "backbone": bb,
                    "delta_lo": lv[0], "delta_hi": lv[-1],
                    "fd_lo": v[0], "fd_hi": v[-1], "swing": swing,
                    "monotone": bool(not down.any()),
                    "n_steps_down": int(down.sum()),
                    "worst_step": float(dv.min()) if len(dv) else float("nan"),
                    "worst_step_from": lv[i] if i >= 0 else float("nan"),
                    "worst_step_to": lv[i + 1] if i >= 0 else float("nan"),
                    "worst_step_pct_of_swing":
                        100.0 * abs(min(dv.min(), 0.0)) / swing if swing else float("nan"),
                })
    return pd.DataFrame(rows)


def claim_checks(root: str) -> pd.DataFrame:
    """The paper's structural claims, re-tested once per family.

    These are the statements that have to survive a change of degradation
    family for the manuscript's conclusions to be unchanged. Each is evaluated
    per (family, scenario, backbone) cell and reduced to a count, so a family
    that breaks one is visible rather than averaged away.

    drift_above_null
        One step of the axis moves the inliers further than the estimator's own
        floor. Tested on D * h, the raw TV across one step, NOT on D: D is a TV
        per unit delta and the four families' units differ, while the null is a
        plain TV, so only D * h is on the same scale as the floor.
    trades
        The exchange rate for FD is finite and positive: degradation can be
        traded against contamination at some rate.
    underdetermined
        The grid holds two cells of near-equal FD that are far apart, i.e. the
        metric cannot tell the two failures apart.
    clean_vs_contaminated
        The strong form of the above: one of those cells is UNCONTAMINATED
        (alpha = 0) and the other is heavily contaminated (alpha >= 0.08).
    """
    rows = []
    for f in FAMILIES:
        fa = get_family(f)
        ceil = pd.read_csv(os.path.join(fam_dir("05_ceilings", f, root),
                                        "ceilings_summary.csv"))
        ceil = ceil[ceil.scenario.isin(SHORT.values())]
        exc = pd.read_csv(os.path.join(fam_dir("02_underdetermination", f, root),
                                       "exchange_rate.csv"))
        exc = exc[(exc.stat == "fd") & exc.scenario.isin(SCENARIOS)]
        iso = pd.read_csv(os.path.join(fam_dir("02_underdetermination", f, root),
                                       "iso_pairs.csv"))
        iso = iso[iso.metric.str.endswith("_fd") & iso.scenario.isin(SCENARIOS)]

        tv_step = ceil.D_median * fa.step
        strong = 0
        for _, r in iso.iterrows():
            lo, hi = sorted([(r.alpha_A, r.value_A), (r.alpha_B, r.value_B)],
                            key=lambda t: t[0])
            strong += int(lo[0] == 0 and hi[0] >= 0.08)
        rate = exc.rate_per_alpha.to_numpy(float)
        rows.append({
            "degradation": f,
            "cells": len(ceil),
            "drift_above_null": int((tv_step > ceil.null_median).sum()),
            "min_drift_over_null": float((tv_step / ceil.null_median).min()),
            "trades": int((np.isfinite(rate) & (rate > 0)).sum()),
            "underdetermined": int(len(iso)),
            "clean_vs_contaminated": strong,
            "median_iso_gap_pct": float(
                (100 * (iso.value_A - iso.value_B).abs()
                 / iso[["value_A", "value_B"]].min(axis=1)).median()),
        })
    return pd.DataFrame(rows)


def grid_table(df: pd.DataFrame, value: str, dec: int = 3) -> str:
    p = df.pivot(index="scenario", columns="backbone", values=value)
    p = p.reindex(index=[SHORT[s] for s in SCENARIOS]).reindex(columns=BACKBONES)
    return to_md(p, index=True, dec=dec)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "output", "11_degradation_families")
    os.makedirs(out, exist_ok=True)

    ceil = ceilings(args.root)
    exc = exchange(args.root)
    mono = monotonicity(args.root)

    ceil.to_csv(os.path.join(out, "ceilings_all_families.csv"), index=False)
    exc.to_csv(os.path.join(out, "exchange_rate_all_families.csv"), index=False)
    mono.to_csv(os.path.join(out, "monotonicity.csv"), index=False)

    L: list[str] = []
    L.append("# Degradation families: noise, blur, JPEG alongside the elastic warp\n")
    L.append("Same scenarios, same extractors, same metrics, same estimators as the "
             "elastic run. The only thing that changed is which pixel-space "
             "operation the degradation axis applies.\n")

    win = d_windows(args.root)
    L.append("## The axes\n")
    L.append("| family | delta range | step h | unit | levels | D window |")
    L.append("|---|---|---|---|---|---|")
    for f in FAMILIES:
        fa = get_family(f)
        w = win.get(f)
        ws = f"{w[0]:g} - {w[1]:g}" if w else "all levels"
        L.append(f"| {f} | {min(fa.levels):g} - {max(fa.levels):g} | {fa.step:g} | "
                 f"{fa.unit} | {len(fa.levels)} | {ws} |")
    L.append("")
    L.append("`D window` is the delta range the median in `D_median` is taken over; "
             "`D_median_all_levels` in the CSV is the same median without it.\n")

    L.append("## G, the gap ceiling at delta = 0\n")
    L.append("Identical across all four families by construction: delta = 0 is the "
             "exact identity, so this column is the same cache in every run. It is "
             "reproduced per family as a consistency check, not as four results.\n")
    L.append(grid_table(ceil[ceil.degradation == "elastic"], "G_at_0"))
    L.append("")
    agree = all(
        np.allclose(ceil[ceil.degradation == f].sort_values(["scenario", "backbone"])
                    .G_at_0.to_numpy(float),
                    ceil[ceil.degradation == "elastic"].sort_values(["scenario", "backbone"])
                    .G_at_0.to_numpy(float), atol=1e-9)
        for f in FAMILIES)
    L.append(f"All four families agree on G(0) to 1e-9: **{agree}**\n")

    L.append("## D, the drift ceiling (median over the reported delta window)\n")
    L.append("D is a secant, TV per unit delta, so it is comparable across "
             "scenarios and extractors WITHIN a family and not across families: "
             "the four axes carry four different units.\n")
    for f in FAMILIES:
        fa = get_family(f)
        L.append(f"**{f}** -- TV per {fa.unit_short}, h = {fa.step:g}\n")
        L.append(grid_table(ceil[ceil.degradation == f], "D_median"))
        L.append("")

    L.append("### The null column, for scale\n")
    L.append("Two disjoint draws from the same distribution, same estimator. "
             "Anything at this level is indistinguishable from no drift.\n")
    for f in FAMILIES:
        L.append(f"**{f}**\n")
        L.append(grid_table(ceil[ceil.degradation == f], "null_median"))
        L.append("")

    L.append("## Exchange rate, d(delta)/d(alpha) for FD\n")
    L.append("How much degradation buys the same FD as one unit of contamination. "
             "In each family's own delta unit, so read down a column, not across "
             "families.\n")
    for f in FAMILIES:
        fa = get_family(f)
        sub = exc[(exc.degradation == f) & (exc.stat == "fd")]
        L.append(f"**{f}** -- {fa.unit_short} per unit alpha\n")
        L.append(grid_table(sub, "rate_per_alpha"))
        L.append("")

    L.append("## FD along delta at alpha = 0\n")
    L.append("The clean degradation sweep. `swing` is the full range the axis "
             "moves FD; a step down means the metric read a more degraded set as "
             "closer to the reference.\n")
    cols = ["degradation", "scenario", "backbone", "fd_lo", "fd_hi", "swing",
            "monotone", "n_steps_down", "worst_step", "worst_step_pct_of_swing"]
    L.append(to_md(mono[cols], index=False))
    L.append("")
    bad = mono[~mono.monotone]
    L.append(f"Non-monotone cells: **{len(bad)} of {len(mono)}**.\n")
    if len(bad):
        L.append(to_md(bad[["degradation", "scenario", "backbone", "worst_step",
                            "worst_step_from", "worst_step_to", "swing",
                            "worst_step_pct_of_swing"]], index=False))
        L.append("")

    L.append("## Do the paper's claims survive the change of family?\n")
    L.append("Each row counts the (scenario, backbone) cells, out of "
             f"{len(SCENARIOS) * len(BACKBONES)}, in which the claim holds. "
             "`drift_above_null` is tested on D*h, the TV across one step, "
             "because D itself carries the family's own delta unit.\n")
    cl = claim_checks(args.root)
    L.append(to_md(cl, index=False))
    L.append("")
    cl.to_csv(os.path.join(out, "claim_checks.csv"), index=False)
    L.append("")

    L.append("## Where the artifacts are\n")
    for f in FAMILIES:
        L.append(f"- **{f}**: contours and exchange rate in "
                 f"`{os.path.relpath(fam_dir('02_underdetermination', f, args.root), args.root)}/`, "
                 f"ceilings in "
                 f"`{os.path.relpath(fam_dir('05_ceilings', f, args.root), args.root)}/`")
    L.append("- strips of every level: `output/10_supporting_figures/degradation/`")
    L.append("")

    md = os.path.join(out, "SUMMARY.md")
    with open(md, "w") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    print(f"\n-> {md}")
    for n in ("ceilings_all_families.csv", "exchange_rate_all_families.csv",
              "monotonicity.csv", "claim_checks.csv"):
        print(f"-> {os.path.join(out, n)}")


if __name__ == "__main__":
    main()
