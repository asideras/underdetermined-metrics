"""Figures, CSVs and the OpenReview table for the two extra metrics.

    python extra_metrics/plot_extra.py

The exchange rates are NOT recomputed here: ``plot_exchange_rate.exchange_rates``
is called on the new grids, so the estimator behind every number is the one
Figure 8 uses, by construction rather than by agreement. The panels copy that
figure's layout, symlog axis, scenario order and fonts
so they can sit beside the paper's appendix
family figures (``--symlog --linthresh 0.1 --symtop 100``).

Outputs, under ``--root`` (default output/extra_metrics)::

    exchange_rate_extra_all_families.csv   every rate, + the paper's for comparison
    exchange_rate_extra_<family>.png       one figure per family, Figure 8's layout
    halluc_kept.csv                        TopP's discarded-hallucination fraction
    rebuttal_table.md / .tex / .csv        the comment-sized table, DINOv2
    SUMMARY.md                             the above, as read
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tailgen", "experiments"))

import plot_exchange_rate as X
import plot_underdetermination as P
from family_report import to_md
from register import PLOTTED, PRETTY

# Four new series. Deliberately disjoint from the six standard-metric colours in
# plot_exchange_rate.PALETTE, so a reader putting the two figures side by side
# cannot read a new bar as an old one.
PALETTE = ["#0f6f6f", "#9b1d64", "#6b7f1f", "#3c4a8a"]
PAPER_DIR = os.path.join(REPO, "output", "02_underdetermination")
MAIN_BB = "dinov2"


def rates(root: str, families, scenarios, backbones) -> pd.DataFrame:
    """The new metrics' exchange rates, per family, + the paper's six alongside.

    A (scenario, backbone, stat) with no row at all is a metric that was
    CONSTANT over the grid: every finite-difference slope is -0/0, so
    ``exchange_rates`` drops it. That is a result -- the metric did not move --
    so it is reinstated here as an explicit ``constant`` row rather than being
    silently absent from the figure.
    """
    out = []
    for fam in families:
        inp = os.path.join(root, fam)
        have = [sc for sc in scenarios
                if os.path.exists(os.path.join(inp, f"grid_{sc}.csv"))]
        if not have:
            continue
        t = X.exchange_rates(inp, have, backbones, PLOTTED)
        t.insert(0, "degradation", fam)
        t["constant"] = False
        idx = {(r.scenario, r.backbone, r.stat) for r in t.itertuples()}
        for sc in have:
            df = pd.read_csv(os.path.join(inp, f"grid_{sc}.csv"))
            for bb in backbones:
                for s in PLOTTED:
                    c = f"{bb}_{s}"
                    if c in df.columns and (sc, bb, s) not in idx:
                        out.append(pd.DataFrame([{
                            "degradation": fam, "scenario": sc, "backbone": bb,
                            "stat": s, "constant": True,
                            "signed_norm": 0.0 if df[c].std() == 0 else np.nan,
                        }]))
        out.append(t)
    new = pd.concat(out, ignore_index=True)

    # The paper's own rates, read not rewritten, so the table can put the new
    # bars next to the standard ones they are meant to be compared with.
    old = []
    for fam in families:
        p = os.path.join(PAPER_DIR, fam, "exchange_rate.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d.insert(0, "degradation", fam)
            d["constant"] = False
            old.append(d)
    paper = pd.concat(old, ignore_index=True) if old else pd.DataFrame()
    return new, paper


def halluc_kept(root: str, families, scenarios, backbones) -> pd.DataFrame:
    """The fraction of hallucinations TopP&R's support estimate KEEPS, per cell.

    This is the mechanism the reply turns on: a metric that is robust to outliers
    is one that discards them, and this says how many it discards before scoring.
    Averaged over delta at each alpha.
    """
    rows = []
    for fam in families:
        for sc in scenarios:
            p = os.path.join(root, fam, f"grid_{sc}.csv")
            if not os.path.exists(p):
                continue
            df = pd.read_csv(p)
            for bb in backbones:
                c = f"{bb}_topp_halluc_kept"
                if c not in df.columns:
                    continue
                for a, g in df[df.alpha > 0].groupby("alpha"):
                    rows.append({"degradation": fam,
                                 "scenario": X.SHORT_SC.get(sc, sc), "backbone": bb,
                                 "alpha": float(a), "kept_mean": float(g[c].mean()),
                                 "kept_min": float(g[c].min()),
                                 "kept_max": float(g[c].max())})
    return pd.DataFrame(rows)


def figure(new: pd.DataFrame, fam: str, scenarios, backbones, out: str,
           value: str = "signed_norm", fidelity_only: bool = False,
           dpi: int = 300, linthresh: float = 0.1,
           symtop: float = 100.0) -> None:
    """Figure 8's layout, with the new metrics' bars. Conventions from
    plot_exchange_rate.main's four-family appendix figures: symlog axis
    (linthresh 0.1, top 100), nothing clipped, zero line, scenario order from P.SCENARIO_ORDER, same fonts and figure size."""
    t = new[new.degradation == fam]
    stats = ["topp", "ip_alpha"] if fidelity_only else list(PLOTTED)
    stats = [s for s in stats if s in set(t.stat)]
    sc_order = [s for s in P.SCENARIO_ORDER if s in set(t.scenario)]
    bbs = [b for b in P.BACKBONE_ORDER if b in set(t.backbone)]
    if not (stats and sc_order and bbs):
        return

    w = 0.8 / len(stats)
    fig, axes = plt.subplots(1, len(bbs), figsize=(3.3 * len(bbs), 2.5),
                             sharey=True, squeeze=False)
    x = np.arange(len(sc_order), dtype=float)
    for i, bb in enumerate(bbs):
        ax = axes[0][i]
        for j, s in enumerate(stats):
            v, const = [], []
            for sc in sc_order:
                r = t[(t.scenario == sc) & (t.backbone == bb) & (t.stat == s)]
                v.append(float(r[value].iloc[0]) if len(r) else np.nan)
                const.append(bool(r["constant"].iloc[0]) if len(r) else False)
            v = np.array(v, float)
            xs = x + (j - (len(stats) - 1) / 2) * w
            # Symlog, as the four-family appendix figures: nothing clipped, no carets.
            ax.bar(xs, v, w * 0.9,
                   color=PALETTE[j % len(PALETTE)], edgecolor="black",
                   linewidth=0.4, zorder=2, label=PRETTY.get(s, s))
            for xi, cc in zip(xs, const):
                if cc:
                    # A metric that never moved has no level set to take a slope
                    # along; an empty slot would read as missing data.
                    ax.plot(xi, 0, marker="_", ms=4.5, color=PALETTE[j % len(PALETTE)],
                            mew=1.2, zorder=6)
        # Same axis as plot_exchange_rate --symlog --linthresh 0.1 --symtop 100:
        # the linear band is the "within +/-0.1" band, -1 is a decade gridline,
        # and one fixed top keeps the four families (and the paper's) comparable.
        ax.set_yscale("symlog", linthresh=linthresh, linscale=1.0)
        ax.set_ylim(-symtop, symtop)
        dec = [10.0 ** k for k in range(int(np.log10(linthresh)) + 1,
                                        int(np.log10(symtop)) + 1)]
        ax.set_yticks([-d for d in reversed(dec)] + [-linthresh, 0, linthresh] + dec)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.axhline(0, color="black", lw=0.8, zorder=4)
        ax.set_xlim(-0.5, len(sc_order) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels([X.SHORT_SC.get(s_, s_) for s_ in sc_order],
                           fontsize=7.5, rotation=18, ha="right")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_title(X.SHORT_BB.get(bb, bb), fontsize=9, fontweight="bold", pad=3)
        ax.grid(False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if i == 0:
            ax.set_ylabel(r"$\tilde{\rho}$", fontsize=10)
            ax.text(0.02, 0.98, "contours rise", fontsize=6.8, va="top",
                    transform=ax.transAxes)
            ax.text(0.02, 0.02, "contours fall", fontsize=6.8, va="bottom",
                    transform=ax.transAxes)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7.5, ncol=len(stats), frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.1, handlelength=1.2, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print(f"-> {out}")


def cellstr(v) -> str:
    return "n/a" if v is None or not np.isfinite(v) else f"{v:+.3f}"


def rebuttal_table(new: pd.DataFrame, paper: pd.DataFrame, families, scenarios):
    """DINOv2 rho-tilde, scenario x family, as `TopP / IPa (Precision)`.

    OpenReview comments are markdown text with no image upload, so this table is
    what the reply carries. Precision is in brackets as the standard-metric
    reference point -- read from the committed exchange_rate.csv, never written.
    """
    def get(df, fam, sc, stat):
        r = df[(df.degradation == fam) & (df.scenario == sc)
               & (df.backbone == MAIN_BB) & (df.stat == stat)]
        if not len(r):
            return None
        if "constant" in r and bool(r["constant"].iloc[0]):
            return np.nan
        return float(r["signed_norm"].iloc[0])

    rows, long = [], []
    for sc in [s for s in P.SCENARIO_ORDER if s in scenarios]:
        row = {"scenario": X.SHORT_SC.get(sc, sc)}
        for fam in families:
            tp, ip = get(new, fam, sc, "topp"), get(new, fam, sc, "ip_alpha")
            pr = get(paper, fam, sc, "precision") if len(paper) else None
            row[fam] = f"{cellstr(tp)} / {cellstr(ip)} ({cellstr(pr)})"
            for stat, v in (("topp", tp), ("topr", get(new, fam, sc, "topr")),
                            ("ip_alpha", ip), ("ir_beta", get(new, fam, sc, "ir_beta"))):
                long.append({"degradation": fam, "scenario": X.SHORT_SC.get(sc, sc),
                             "backbone": MAIN_BB, "stat": stat,
                             "rho_tilde": v if v is not None else np.nan})
            for stat in ("fd", "precision", "density", "recall", "coverage", "mmd"):
                long.append({"degradation": fam, "scenario": X.SHORT_SC.get(sc, sc),
                             "backbone": MAIN_BB, "stat": f"paper_{stat}",
                             "rho_tilde": get(paper, fam, sc, stat)
                             if len(paper) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows).set_index("scenario"), pd.DataFrame(long)


def to_tex(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    L = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
         " & ".join([df.index.name or ""] + cols) + r" \\", r"\midrule"]
    for k, r in df.iterrows():
        L.append(" & ".join([str(k)] + [str(v) for v in r.values]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=os.path.join(REPO, "output", "extra_metrics"))
    ap.add_argument("--families", default="elastic noise blur jpeg")
    ap.add_argument("--scenarios",
                    default="ood-faces ood-scenes attribute-bald "
                            "attribute-glasses count-shapes")
    ap.add_argument("--backbones", default="inception clip dinov2")
    ap.add_argument("--value", default="signed_norm",
                    choices=["signed_norm", "signed_rate"])
    ap.add_argument("--fidelity-only", action="store_true",
                    help="Draw TopP and IP_alpha alone, dropping the two "
                         "diversity series.")
    ap.add_argument("--linthresh", type=float, default=0.1)
    ap.add_argument("--symtop", type=float, default=100.0)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    families = args.families.split()
    scenarios = args.scenarios.split()
    backbones = args.backbones.split()

    new, paper = rates(args.root, families, scenarios, backbones)
    new.to_csv(os.path.join(args.root, "exchange_rate_extra_all_families.csv"),
               index=False)
    print(f"-> {os.path.join(args.root, 'exchange_rate_extra_all_families.csv')}")

    kept = halluc_kept(args.root, families, scenarios, backbones)
    kept.to_csv(os.path.join(args.root, "halluc_kept.csv"), index=False)
    print(f"-> {os.path.join(args.root, 'halluc_kept.csv')}")

    for fam in families:
        suffix = "_fidelity" if args.fidelity_only else ""
        figure(new, fam, scenarios, backbones,
               os.path.join(args.root, f"exchange_rate_extra_{fam}{suffix}.png"),
               value=args.value, fidelity_only=args.fidelity_only, dpi=args.dpi,
               linthresh=args.linthresh, symtop=args.symtop)

    tab, long = rebuttal_table(new, paper, families, scenarios)
    long.to_csv(os.path.join(args.root, "rebuttal_table.csv"), index=False)
    md_tab = to_md(tab, index=True)
    open(os.path.join(args.root, "rebuttal_table.md"), "w").write(md_tab + "\n")
    open(os.path.join(args.root, "rebuttal_table.tex"), "w").write(to_tex(tab) + "\n")

    L = ["# TopP&R and alpha-Precision/beta-Recall on the (alpha, delta) grid\n",
         "Same grid, same scenarios, same extractors, same exchange-rate "
         "estimator as the paper's Figure 8. The only change is which scorer "
         "reads the two feature clouds.\n",
         "## rho-tilde, DINOv2: TopP / IP_alpha (Precision, from the paper)\n",
         md_tab, "",
         "Negative = the two failures trade along a level set; ~0 = the metric "
         "does not react; positive = hallucinations improve the score.\n"]

    if len(kept):
        L.append("## What fraction of the hallucinations TopP&R actually scores\n")
        L.append("`topp_halluc_kept`: the share of the contaminating samples "
                 "that survive TopP&R's support estimate, averaged over delta. "
                 "Everything it discards is invisible to TopP by construction.\n")
        k = kept[(kept.backbone == MAIN_BB) & kept.alpha.isin([0.01, 0.1])]
        if len(k):
            pv = k.pivot_table(index="scenario", columns=["degradation", "alpha"],
                               values="kept_mean")
            pv.columns = [f"{c[0]} a={c[1]:g}" for c in pv.columns]
            L.append(to_md(pv, index=True, dec=3))
            L.append("")

    for fam in families:
        t = new[(new.degradation == fam) & (new.backbone == MAIN_BB)]
        if not len(t):
            continue
        L.append(f"## {fam}: all four new metrics, DINOv2\n")
        pv = t.pivot_table(index="scenario", columns="stat", values="signed_norm")
        pv.index = [X.SHORT_SC.get(s, s) for s in pv.index]
        pv = pv.reindex([X.SHORT_SC.get(s, s) for s in P.SCENARIO_ORDER
                         if X.SHORT_SC.get(s, s) in set(pv.index)])
        pv.index.name = "scenario"
        L.append(to_md(pv, index=True))
        L.append("")

    md = os.path.join(args.root, "SUMMARY.md")
    open(md, "w").write("\n".join(L))
    print("\n".join(L))
    for n in ("rebuttal_table.md", "rebuttal_table.tex", "rebuttal_table.csv",
              "SUMMARY.md"):
        print(f"-> {os.path.join(args.root, n)}")


if __name__ == "__main__":
    main()
