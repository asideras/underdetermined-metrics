"""Register ``toppr`` and ``apbr`` into tailgen's metric registry.

Importing this module is the whole integration. ``sweep_grid.py`` reads METRICS
from ``tailgen.metrics.registry`` at run time and validates ``--metrics`` after
parsing, so a registration that happens before the script's ``main()`` makes
``--metrics toppr apbr`` legal without a line changing under ``tailgen/``.

Both entries use the per-sample amortisation ``Ctx`` was built for. The cell's
generated set is ``concat(f_deg[:n_inliers], f_anom_all[:n_anomalies])``, so any
score that depends on a sample and the FIXED reference alone is computed once per
degradation level over the whole pool and prefix-sliced per alpha: 11 + 1 passes
instead of 121. That covers the reference KDE at the generated samples (TopP's
numerator) and the distances to the reference centre (all of alpha-Precision).
What is left per cell is the part that genuinely depends on Pg as a whole:
TopP&R's generated-side bandwidth and confidence band, and beta-Recall's pass.
"""

from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tailgen.metrics.registry import Ctx, register

import alpha_pr
import topp_r


@register("toppr")
def toppr(ctx: Ctx) -> Dict[str, float]:
    """TopP&R. Keys: topp, topr + four diagnostics (see topp_r.py)."""
    sc = ctx.scratch.setdefault("extra_toppr", {})
    ref = sc.get("ref")
    if ref is None:
        ref = sc["ref"] = topp_r.reference_side(ctx.f_ref, ctx.device)
    chunk = ref["chunk"]

    z_deg = sc.setdefault("z_deg", {})
    p_deg = sc.setdefault("p_deg", {})
    if ctx.delta not in z_deg:
        # One delta is live at a time (the sweep's outer loop), but the pools are
        # 9500 x 32 float64 = 2.4 MB each, so there is nothing to evict.
        z_deg[ctx.delta] = topp_r.project(ctx.f_deg, ref["proj_w"], ctx.device)
        p_deg[ctx.delta] = topp_r._kde(ref["z_ref"], z_deg[ctx.delta],
                                       ref["h_ref"], chunk=chunk)[0]
    if "z_anom" not in sc and len(ctx.f_anom_all):
        sc["z_anom"] = topp_r.project(ctx.f_anom_all, ref["proj_w"], ctx.device)
        sc["p_anom"] = topp_r._kde(ref["z_ref"], sc["z_anom"], ref["h_ref"],
                                   chunk=chunk)[0]

    zs = [z_deg[ctx.delta][: ctx.n_inliers]]
    ps = [p_deg[ctx.delta][: ctx.n_inliers]]
    if ctx.n_anomalies:
        zs.append(sc["z_anom"][: ctx.n_anomalies])
        ps.append(sc["p_anom"][: ctx.n_anomalies])
    return topp_r.top_pr_from_parts(ref, torch.cat(zs, 0), torch.cat(ps, 0),
                                    ctx.n_anomalies)


@register("apbr")
def apbr(ctx: Ctx) -> Dict[str, float]:
    """Integrated alpha-Precision and beta-Recall. Keys: ip_alpha, ir_beta,
    p_a95, ipa_closed_form_gap."""
    sc = ctx.scratch.setdefault("extra_apbr", {})
    ref = sc.get("ref")
    if ref is None:
        ref = sc["ref"] = alpha_pr.reference_side(ctx.f_ref, ctx.device)

    d_deg = sc.setdefault("d_deg", {})
    if ctx.delta not in d_deg:
        d_deg[ctx.delta] = alpha_pr.dist_to_centre(ctx.f_deg, ref)
    if "d_anom" not in sc and len(ctx.f_anom_all):
        sc["d_anom"] = alpha_pr.dist_to_centre(ctx.f_anom_all, ref)

    parts = [d_deg[ctx.delta][: ctx.n_inliers]]
    if ctx.n_anomalies:
        parts.append(sc["d_anom"][: ctx.n_anomalies])
    out = alpha_pr.alpha_precision(np.concatenate(parts), ref)
    out.update(alpha_pr.beta_recall(ctx.f_ref, ctx.f_fake, ctx.ref_radii,
                                    ctx.device))
    return out


# What the plots draw, and what is logged for the mechanism but not plotted.
PLOTTED = ["topp", "topr", "ip_alpha", "ir_beta"]
DIAGNOSTIC = ["topp_halluc_kept", "topp_supp_q_frac", "topp_h_fake",
              "topp_c_fake", "p_a95", "ipa_closed_form_gap",
              "ipa_sign_violation", "r_b1"]
PRETTY = {"topp": "TopP", "topr": "TopR", "ip_alpha": r"IP$_\alpha$",
          "ir_beta": r"IR$_\beta$"}

__all__ = ["toppr", "apbr", "PLOTTED", "DIAGNOSTIC", "PRETTY"]
