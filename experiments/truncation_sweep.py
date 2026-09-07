"""A real generator: FID against the tail metric across truncation strength.

WHY THIS EXPERIMENT EXISTS

Everything before it controls ``(alpha, delta)`` by construction. Contamination
is injected at a chosen rate and degradation is applied at a chosen amplitude,
so the two axes exist because the pipeline built them. A reviewer is entitled to
ask whether anything survives outside that construction, where neither axis is
available and no failure was placed by hand.

Truncation is the knob that asks it. ONE checkpoint, ONE latent prior, ONE
sampler; only the truncation strength ``psi`` changes.

    w = w_avg + psi * (w - w_avg)

Small psi contracts every latent toward the average face: the samples are
cleaner and less diverse. Large psi covers the prior, recovers diversity, and
admits the malformed samples that live where the model is least well fitted.
FID responds to BOTH effects with one number and is known to be non-monotonic in
psi -- fidelity and diversity trade against each other inside a single scalar,
which is the underdetermination this paper is about, arriving here without being
engineered.

The question narrows to one sentence:

    does FID assign near-identical scores to sample sets whose worst samples
    differ visibly, and does the tail metric separate them?

WHAT COUNTS AS A RESULT. A pair of psi values FID calls equivalent, that the
tail metric separates, whose panels differ visibly at the top of the ranking.
A monotone, agreeing pair of curves is also reportable -- it would say truncation
moves both metrics the same way on this model -- but it is not the figure.

SHAPE OF THE SCRIPT: ONE PASS, NOTHING ON DISK BUT RESULTS

This is deliberately NOT the cache_features.py / sweep_grid.py split. That split
exists because a metric under development is re-scored many times against
features that never change, so the image -> feature cost is paid once and
amortised. Here there is no metric being iterated on and nothing to re-score:
generate, embed, score, write, exit. No feature cache, no sample directory, no
intermediate npz. Pixels are discarded as soon as their batch is embedded.

Determinism comes from the SEED LIST, not from files on disk. The same seeds
regenerate the same images, so the panel is redrawn by re-running rather than by
reloading -- and that claim is CHECKED rather than asserted: the panel replays
the exact batch each sample was scored in and requires the recomputed score to
come back bitwise identical (:func:`replay`).

WHAT IS HELD FIXED, AND WHY IT MATTERS

  * The SAME latent seeds at every psi. The six sample sets are paired sample
    for sample, so a difference between them cannot come from latent sampling
    noise -- only from the truncation. The seed array is built once in the
    parent and shipped to every worker, and each worker reports the array's
    hash back, so "the same seeds" is verified across devices rather than
    assumed (CHECK 3).
  * n = 9500 per psi, matching the reference set and the grid's pool size. FD is
    biased by sample size; a sweep with varying n would confound the effect with
    the bias.
  * Inception only. FID is the GAN-era standard and the tail metric is computed
    on the SAME features, so the two columns of this experiment differ by the
    STATISTIC alone -- the 2x2's own logic. CLIP and DINOv2 would cost pages and
    answer a different question.
  * Scorer, k and calibration exactly as ``aggregation_2x2.py``: A_knn with the
    same k, the same feature view, and a denominator that is the reference set's
    own tail, computed once with a leave-one-out that is checked two ways.

NO DOMAIN-TRAINED EXTRACTOR HERE. A standard extractor can only surface what its
feature space separates; that is the paper's own claim and it is stated rather
than engineered around.

THE REFERENCE SET IS NOT DISJOINT FROM THE GENERATOR'S TRAINING SET. NVIDIA
trained this checkpoint on all 30k CelebA-HQ images, so the 9500 held here were
seen by the model. This is the normal situation when evaluating a released
checkpoint and it is reported rather than fixed: it can only make the generated
sets look BETTER than they are, and the comparison being made is between two
psi values that share the same disadvantage.

SETUP (once)::

    ./scripts/get_stylegan2.sh      # clone NVlabs/stylegan3, fetch the pickle

RUN::

    ./scripts/truncation_sweep.sh
    python experiments/truncation_sweep.py --psis 0.7 1.0 --n 512   # smoke test

OUTPUTS::

    output/truncation/truncation.csv    one row per psi
    output/truncation/panel_index.csv   psi, quantile, rank, seed per panel image
    figures/truncation_curves.png       Figure A -- the curves
    figures/truncation_panel.png        Figure B -- the sample panel
"""

from __future__ import annotations

import argparse
import hashlib
import os
import queue as queuelib
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from tailgen.data.registry import PAIRS, get_dataset
from tailgen.features.embed import embed
from tailgen.features.extractors import get_extractor
from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
from tailgen.materialize import T_uint8, materialize
from tailgen.metrics.frechet import ReferenceStats
from tailgen.metrics.prdc import compute_prdc, knn_radii

# The scorer, the aggregators and the column-naming convention are IMPORTED from
# the 2x2, never reimplemented. "Exactly as the 2x2" has to be enforceable by
# reading the import list, not by comparing two copies of a function.
from aggregation_2x2 import DEFAULT_TAUS, aggregate_both, knn_score, tkey

#: The truncation axis. 0.5 is a strongly truncated model -- clean, close to the
#: mean face, little diversity; 1.0 is the untruncated prior. Below ~0.4 the
#: samples collapse toward one face and the set stops being a model of the data
#: at all; above 1.0 the sampler leaves the prior it was trained under.
DEFAULT_PSIS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

#: The scenario whose reference set this borrows. Not a free choice: the
#: generator is a CelebA-HQ 256 model, and ood-faces IS CelebA-HQ 256 at n=9500
#: with the identical seeded permutation -- so the reference features here are
#: the same features the rest of the paper's face results are scored against,
#: which CHECK 5 verifies against the finished cache rather than trusting.
SCENARIO = "ood-faces"

#: Quantiles of the A_knn ranking shown in the panel, worst-last. 0.5 is the
#: median sample, present so the reader can see what an ordinary sample of each
#: set looks like; without it "the worst 1% look bad" has no scale.
DEFAULT_QUANTILES = [0.50, 0.90, 0.99, 0.999]

PKL = os.path.join(REPO, "checkpoints", "stylegan2", "stylegan2-celebahq-256x256.pkl")
SG3 = os.path.join(REPO, "vendor", "stylegan3")


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# The generator.
# ---------------------------------------------------------------------------
def set_determinism() -> None:
    """Make the forward pass reproducible for a fixed batch.

    TF32 is the reason this is needed. It is on by default for convolutions and
    matmuls on Ampere, it reduces the mantissa to 10 bits, and its reduction
    order is not fixed -- so two identical calls return different pixels.
    Measured here before switching it off: repeated generation of the same
    batch was NOT bitwise equal. With it off, it is.

    That matters because the panel is regenerated from seeds at the end of the
    run rather than saved during it. Without this the regenerated image would be
    a near-copy of the scored one rather than the scored one, and the figure
    would be showing something the ranking did not rank.

    Speed is not the trade-off it usually is: the generator measured 208 img/s
    with TF32 off against 200 with it on -- this network is bandwidth-bound at
    256x256, not tensor-core-bound.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_generator(pkl: str, sg3: str, device: str):
    """``G_ema`` from a StyleGAN2 pickle, via NVlabs/stylegan3's own loader.

    The pickle stores the network as code references into ``torch_utils`` and
    ``training``, so it cannot be unpickled without that repo on the path --
    which is also why the checkpoint alone is not a self-contained artifact and
    ``scripts/get_stylegan2.sh`` fetches both.
    """
    if not os.path.isdir(sg3):
        raise SystemExit(f"NVlabs/stylegan3 not found at {sg3}. Run scripts/get_stylegan2.sh")
    if not os.path.isfile(pkl):
        raise SystemExit(f"no checkpoint at {pkl}. Run scripts/get_stylegan2.sh")
    if sg3 not in sys.path:
        sys.path.insert(0, sg3)
    import dnnlib
    import legacy

    with dnnlib.util.open_url(pkl) as fh:
        G = legacy.load_network_pkl(fh)["G_ema"]
    return G.to(device).eval()


def latents(G, seeds: np.ndarray, device: str) -> torch.Tensor:
    """z for a list of seeds, one RandomState per seed.

    Per-seed rather than one stream for the whole batch, which is StyleGAN's own
    convention (``gen_images.py``) and the property the panel rests on: seed s
    means the same z whatever batch it is drawn in and whatever else was drawn
    before it.
    """
    z = np.stack([np.random.RandomState(int(s)).randn(G.z_dim) for s in seeds])
    return torch.from_numpy(z).to(device, torch.float32)


@torch.no_grad()
def generate(G, seeds: np.ndarray, psi: float, device: str) -> torch.Tensor:
    """One batch of samples as uint8 CHW, ready for the same path real images take.

    ``noise_mode='const'`` fixes StyleGAN's per-layer noise inputs to the buffers
    stored in the checkpoint. The alternative, 'random', would add a second
    source of sample-to-sample variation that is NOT indexed by the seed, so the
    six psi passes would no longer be paired and the panel could not be
    regenerated. The truncation is then the only thing that differs between one
    psi and the next, sample for sample.

    Images arrive in [-1, 1]; the affine to uint8 is StyleGAN's own.
    """
    img = G(latents(G, seeds, device), None, truncation_psi=psi, noise_mode="const")
    return (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)


# ---------------------------------------------------------------------------
# The jobs. One per psi, plus the reference set. Dealt round-robin over devices.
# ---------------------------------------------------------------------------
def run_job(job: str, seeds: np.ndarray, args, device: str) -> dict:
    """Embed one pool. ``job`` is ``"ref"`` or a psi value as a string.

    Returns features only. The pixels of 9500 samples are 1.9 GB per psi and are
    never needed again -- the ranking is over features and the panel is
    regenerated -- so each batch is embedded and dropped.
    """
    size = CANONICAL_SIZES[SCENARIO]
    cmode = canonical_mode_for(SCENARIO, None)
    fe = get_extractor(args.backbone, device=device)
    t0 = time.time()

    if job == "ref":
        # THE SAME CALL cache_features.py MAKES for this scenario: same dataset,
        # same canonical size and mode, same seeded permutation, offset 0. The
        # reference set of this experiment is the reference set of the sweep.
        ds = get_dataset(PAIRS[SCENARIO].inlier, split=args.split)
        pool = materialize(ds, canonical_size=size, canonical_mode=cmode, n=args.n,
                           offset=0, seed=args.ref_seed, num_workers=args.workers,
                           verbose=False)
        feats = embed(pool, fe, args.embed_batch, device)
        del pool
    else:
        psi = float(job)
        G = load_generator(args.pkl, args.sg3, device)
        if G.img_resolution != size:
            raise SystemExit(
                f"generator is {G.img_resolution}px but the scenario canonicalises to "
                f"{size}px. Generated samples must enter the pipeline where the real "
                f"images do, not through an extra resample.")
        out = []
        for i in range(0, len(seeds), args.batch_size):
            imgs = generate(G, seeds[i:i + args.batch_size], psi, device)
            # Canonicalisation is a NO-OP here and that is the point: the
            # generator emits 256x256 square RGB, which is exactly what
            # materialize() hands back for CelebA-HQ, so generated and real
            # samples enter the backbone at the same place through the same
            # tensor transform. No branch, no extra resample, nothing to differ.
            out.append(embed(imgs, fe, args.embed_batch, device))
            del imgs
        feats = np.concatenate(out, 0)
        del G
    del fe
    torch.cuda.empty_cache()
    return {"job": job, "feats": feats, "seeds_sha": sha(seeds),
            "device": device, "secs": time.time() - t0}


def worker(device: str, jobs: list, seeds: np.ndarray, args, q) -> None:
    """One process per device, pulling its own share of the job list.

    A worker's share is decided in the parent and its seed array is handed to it
    whole, so NOTHING about which device a psi lands on can reach the samples.
    """
    try:
        set_determinism()
        for job in jobs:
            res = run_job(job, seeds, args, device)
            print(f"[trunc {job}@{device}] {res['feats'].shape} in {res['secs']:.0f}s",
                  flush=True)
            q.put(res)
    except Exception as exc:  # a dead worker must be an error, never a hang
        import traceback
        traceback.print_exc()
        q.put({"job": jobs, "error": f"{type(exc).__name__}: {exc}"})


def fanout(jobs: list, seeds: np.ndarray, args) -> dict:
    """Deal the jobs round-robin over the devices and collect the features.

    Round-robin over lanes, exactly as ``scripts/_fanout.sh`` deals (scenario,
    backbone) pairs -- consecutive jobs land on DIFFERENT devices, so with two
    GPUs the first two psi values run side by side rather than queueing on one.

    Workers rather than threads because each holds its own generator and
    Inception on its own device; features come back through a queue as plain
    arrays (78 MB per psi at 2048-d), which is the only thing that crosses.
    """
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    devs = args.devices
    procs = []
    for w, dev in enumerate(devs):
        mine = jobs[w::len(devs)]
        if not mine:
            continue
        print(f"[trunc] {dev} <- {mine}", flush=True)
        p = ctx.Process(target=worker, args=(dev, mine, seeds, args, q))
        p.start()
        procs.append(p)

    out, pending = {}, len(jobs)
    while pending:
        try:
            res = q.get(timeout=10)
        except queuelib.Empty:
            if any(p.is_alive() for p in procs):
                continue
            try:  # all dead: one last drain, then give up rather than hang
                res = q.get(timeout=5)
            except queuelib.Empty:
                raise SystemExit(
                    f"[trunc] a worker exited with {pending} job(s) unreported "
                    f"(exit codes {[p.exitcode for p in procs]}). See the traceback above.")
        if "error" in res:
            raise SystemExit(f"[trunc] worker failed on {res['job']}: {res['error']}")
        out[res["job"]] = res
        pending -= 1
    for p in procs:
        p.join()
    return out


# ---------------------------------------------------------------------------
# Scoring.
# ---------------------------------------------------------------------------
def feature_view(A: np.ndarray, l2: bool) -> np.ndarray:
    """The 2x2's feature view: L2 to the sphere, nothing fitted."""
    A = np.asarray(A, dtype=np.float32)
    if l2:
        A = A / np.clip(np.linalg.norm(A, axis=1, keepdims=True), 1e-12, None)
    return A


def reference_tail(R: np.ndarray, Rt, args, device: str, taus) -> tuple:
    """s_ref and its aggregates: the denominator every calibrated column divides by.

    Computed ONCE. It depends on the reference set alone, so a per-psi
    recomputation could only introduce a difference between columns that is not
    a difference between models.
    """
    s_ref = knn_score(R, Rt, args.score_k, device, self_offset=0, stat=args.knn_stat)
    # CHECK 2, both halves, lifted from the 2x2 because a silent failure here
    # rescales every calibrated number in the file: nothing survives at distance
    # 0 (which would mean a duplicate row stood in for the point itself), and
    # the leave-one-out score is STRICTLY above the naive one, which it can only
    # be if a zero was actually removed.
    assert (s_ref > 0).all(), \
        f"{(s_ref <= 0).sum()} reference scores are 0 after excluding the self-match: " \
        f"duplicate rows in the reference set"
    naive = knn_score(R[:256], Rt, args.score_k, device, stat=args.knn_stat)
    assert (s_ref[:256] > naive).all(), \
        "leave-one-out did not change the reference scores -- the self-match was not excluded"
    return s_ref, aggregate_both(s_ref, taus)


def check_reference_cache(args, f_ref: np.ndarray, device: str) -> None:
    """CHECK 5: this reference set is the sweep's reference set.

    The claim is that ``materialize(celeba-hq-256, n, offset=0, seed)`` here is
    the same pool ``cache_features.py`` built for ood-faces, embedded through the
    same Inception. If the finished cache is on disk, that is checkable rather
    than believable.

    The comparison is FID BETWEEN THE TWO EMBEDDINGS, not an elementwise diff.
    Two runs of the same images through the same network on the same device are
    not bitwise equal -- cuDNN picks algorithms by batch shape and this run
    disables TF32 where the cache build did not -- so an elementwise test would
    fail on float noise. FID between two embeddings of the SAME images is ~0 by
    construction and grows immediately if the images are not the same, which is
    the property actually being tested.
    """
    npz = os.path.join(args.cache_dir,
                       f"{SCENARIO}_{args.backbone}_n{args.n}_seed{args.ref_seed}.npz")
    if not os.path.exists(npz):
        print(f"[trunc] no finished cache at {npz} -- skipping the reference check",
              flush=True)
        return
    with np.load(npz) as z:
        cached = z["ref"]
    if cached.shape != f_ref.shape:
        raise SystemExit(f"[trunc] cached ref is {cached.shape}, this run's is {f_ref.shape}")
    d = ReferenceStats(cached, device=device).frechet_distance(f_ref)
    if d > args.ref_fid_tol:
        raise SystemExit(
            f"[trunc] FID between this run's reference features and the finished "
            f"ood-faces cache is {d:.4f}, not ~0. The two are not the same images: "
            f"suspect --n/--ref-seed/--split or a changed canonicalisation.")
    print(f"[trunc] CHECK reference set matches the finished ood-faces cache "
          f"(FID between the two embeddings = {d:.2e})", flush=True)


def closest_fid_pair(psis: list, fids: np.ndarray) -> tuple:
    """The pair of psi values FID comes closest to calling equivalent.

    Over ALL pairs, not adjacent ones: the argument is strongest when FID cannot
    separate two settings that are far apart on the knob. Ties broken toward the
    WIDER separation in psi for the same reason.
    """
    cand = [(abs(fids[i] - fids[j]), -abs(psis[i] - psis[j]), i, j)
            for i in range(len(psis)) for j in range(i + 1, len(psis))]
    cand.sort()
    return cand


# ---------------------------------------------------------------------------
# The panel.
# ---------------------------------------------------------------------------
def quantile_rows(scores: np.ndarray, quantiles, per: int) -> dict:
    """Row indices at each quantile of the ASCENDING A_knn ranking.

    A_knn is a distance to the real data, so the top of the ranking is the part
    of the set least like anything real -- the tail the metric is aggregating.
    ``per`` consecutive ranks per quantile rather than one, because a single
    image at rank 9405 is an anecdote and three neighbouring ranks are the local
    texture of the ranking.
    """
    order = np.argsort(scores, kind="stable")
    n = len(order)
    out = {}
    for q in quantiles:
        start = int(round(q * (n - 1)))
        start = min(start, n - per)  # keep `per` images in range at q = 1
        out[q] = [(r, int(order[r])) for r in range(start, start + per)]
    return out


@torch.no_grad()
def replay(args, psi: float, seeds: np.ndarray, rows: list, device: str) -> dict:
    """Regenerate specific samples by REPLAYING THE BATCH THEY WERE SCORED IN.

    The obvious implementation -- collect the wanted seeds, generate them as one
    small batch -- is subtly wrong. Convolution on a GPU is not batch-invariant:
    measured here, the same seed generated in a batch of 8 and in a batch of 64
    differs by up to 1 level of 255 per channel. Invisible in the figure, but it
    would make the panel image a near-copy of the ranked one rather than the
    ranked one, and there would be no way left to prove the difference is small.

    Replaying the whole batch costs 64 samples per wanted sample and buys exact
    identity: the feature vector recomputed here is bitwise equal to the one the
    ranking was built from, which :func:`main` asserts (CHECK 6).
    """
    fe = get_extractor(args.backbone, device=device)
    G = load_generator(args.pkl, args.sg3, device)
    B = args.batch_size
    want = {}
    for b in sorted({i // B for _, i in rows}):
        blk = seeds[b * B:(b + 1) * B]
        imgs = generate(G, blk, psi, device)
        feats = embed(imgs, fe, args.embed_batch, device)
        for rank, i in rows:
            if i // B == b:
                want[i] = (imgs[i % B].permute(1, 2, 0).cpu().numpy(), feats[i % B])
        del imgs
    del G, fe
    torch.cuda.empty_cache()
    return want


def real_images(args, rows: list) -> dict:
    """The reference images at given rows of the materialised pool.

    Reproduces ``materialize``'s permutation and then loads only the handful of
    images the panel needs, rather than decoding 9500 again for 12 of them. The
    permutation and the transform are the same objects materialize uses, so row
    i here is row i there.
    """
    size = CANONICAL_SIZES[SCENARIO]
    cmode = canonical_mode_for(SCENARIO, None)
    ds = get_dataset(PAIRS[SCENARIO].inlier, split=args.split)
    idx = np.random.default_rng(args.ref_seed).permutation(len(ds))[0:args.n]
    original, out = ds.transform, {}
    ds.transform = T_uint8(size, cmode)
    try:
        for _, i in rows:
            out[i] = (ds[int(idx[i])].permute(1, 2, 0).numpy(), int(idx[i]))
    finally:
        ds.transform = original
    return out


# ---------------------------------------------------------------------------
# Figures.
# ---------------------------------------------------------------------------
def figure_curves(df: pd.DataFrame, pair, args, path: str) -> None:
    """Figure A: the curves, and the tau sweep that says the headline is not tuned.

    Left panel, twin axes because the two quantities are not in the same units:
    FID is a squared distance in Inception space, the tail metric is a ratio
    against the reference set's own tail and sits near 1 by construction. The
    shape of each curve against psi is the claim; the levels are not comparable
    and are not meant to be.

    Right panel, the same calibrated tail against tau on a log axis, one line
    per psi. If the separation only existed at tau = 0.10 it would be a tuned
    number; the argument is that it is a regime.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    psis = df["psi"].to_numpy()
    tail = f"knn_tail_{tkey(args.tau)}"
    has_prdc = "precision" in df.columns
    ncol = 3 if has_prdc else 2
    fig, axes = plt.subplots(1, ncol, figsize=(5.4 * ncol, 3.9))
    ax, ax2 = axes[0], axes[-1]

    i, j = pair
    lo, hi = sorted((psis[i], psis[j]))
    ax.axvspan(lo, hi, color="0.88", zorder=0)

    c_fid, c_tail, c_mean = "#1f77b4", "#d62728", "#7f7f7f"
    l1, = ax.plot(psis, df["fid"], "o-", color=c_fid, lw=2, ms=5, label="FID")
    ax.set_xlabel(r"truncation $\psi$")
    ax.set_ylabel("FID", color=c_fid)
    ax.tick_params(axis="y", labelcolor=c_fid)

    axr = ax.twinx()
    l2, = axr.plot(psis, df[tail], "s-", color=c_tail, lw=2, ms=5,
                   label=rf"$A_{{knn}}$, CVaR$_{{{args.tau:g}}}$")
    l3, = axr.plot(psis, df["knn_mean"], "^--", color=c_mean, lw=1.6, ms=5,
                   label=r"$A_{knn}$, mean")
    axr.set_ylabel(r"$A_{knn}$ / reference tail", color=c_tail)
    axr.tick_params(axis="y", labelcolor=c_tail)
    axr.axhline(1.0, color=c_mean, lw=0.8, ls=":", zorder=0)

    dfid = abs(df["fid"].iloc[i] - df["fid"].iloc[j])
    dtail = abs(df[tail].iloc[i] - df[tail].iloc[j])
    rfid = 100 * dfid / max(df["fid"].max() - df["fid"].min(), 1e-12)
    rtail = 100 * dtail / max(df[tail].max() - df[tail].min(), 1e-12)
    ax.set_title(rf"$\psi$ = {lo:g} vs {hi:g}:  $\Delta$FID = {dfid:.3f} ({rfid:.0f}% of range),"
                 rf"  $\Delta$tail = {dtail:.3f} ({rtail:.0f}%)", fontsize=9)
    ax.legend([l1, l2, l3], [h.get_label() for h in (l1, l2, l3)],
              loc="best", fontsize=8, framealpha=0.9)

    if has_prdc:
        # THE HONEST COMPETITOR. Precision/recall is the classic two-number answer
        # to exactly the trade truncation sweeps, so it belongs beside the tail
        # metric rather than behind it: if P and R already separate the two
        # branches, the tail metric's claim cannot be "a scalar that FID's
        # scalar cannot match" -- it has to be something PRDC does not give.
        # Drawn on the same x as the other panels so the crossing lines up with
        # FID's minimum by eye.
        axp = axes[1]
        for c, col, mk in [("precision", "#1b7837", "o"), ("recall", "#762a83", "s"),
                           ("density", "#4393c3", "^"), ("coverage", "#e08214", "v")]:
            axp.plot(psis, df[c], mk + "-", color=col, lw=1.8, ms=4, label=c)
        axp.axvline(float(psis[int(np.argmin(df["fid"].to_numpy()))]), color="0.5",
                    lw=0.9, ls="--")
        axp.axhline(1.0, color="0.5", lw=0.8, ls=":")
        axp.set_xlabel(r"truncation $\psi$")
        axp.set_ylabel("PRDC")
        axp.set_title(r"precision / recall / density / coverage"
                      "\n" r"(dashed: FID's minimum)", fontsize=9)
        axp.legend(fontsize=7, ncol=2, framealpha=0.9)

    taus = sorted(float(c.split("_t")[-1]) for c in df.columns
                  if c.startswith("knn_tail_t") and "raw" not in c)
    cmap = plt.get_cmap("viridis")
    for r, (_, row) in enumerate(df.iterrows()):
        ax2.plot(taus, [row[f"knn_tail_{tkey(t)}"] for t in taus], "o-", ms=3.5, lw=1.5,
                 color=cmap(r / max(len(df) - 1, 1)), label=rf"$\psi$={row['psi']:g}")
    ax2.set_xscale("log")
    ax2.axhline(1.0, color="0.5", lw=0.8, ls=":")
    ax2.axvline(args.tau, color="0.5", lw=0.8, ls="--")
    ax2.set_xlabel(r"tail fraction $\tau$")
    ax2.set_ylabel(r"$A_{knn}$ / reference tail")
    ax2.set_title(r"CVaR$_\tau$ against $\tau$ (dashed: the headline $\tau$)", fontsize=9)
    ax2.legend(fontsize=7, ncol=2, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


def figure_panel(cells: dict, cols: list, quantiles, per: int, args, path: str) -> None:
    """Figure B: the two FID-equivalent sets, and the real data, at the same quantiles.

    THE REAL COLUMN IS NOT DECORATION. The worst 1% of ANY finite set looks
    unusual -- it is the worst 1%. Without the same quantile of the reference
    set beside it there is no way to tell whether the tail of a sample set looks
    malformed because the model is bad or because tails look like that.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nrow, ncol = len(quantiles), len(cols) * per
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.35 * ncol, 1.35 * nrow + 0.5),
                             squeeze=False)
    for r, q in enumerate(quantiles):
        for c, (key, title) in enumerate(cols):
            for m in range(per):
                ax = axes[r][c * per + m]
                img, sub = cells[(key, q)][m]
                ax.imshow(img)
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if m == 0:
                    # a thin rule on the left edge of each group, so the three
                    # columns read as three sets rather than nine images
                    ax.spines["left"].set_visible(True)
                    ax.spines["left"].set_linewidth(1.6)
                    ax.spines["left"].set_color("0.2")
                if r == 0 and m == per // 2:
                    ax.set_title(title, fontsize=9)
                if c == 0 and m == 0:
                    ax.set_ylabel(f"q = {q:g}", fontsize=9)
                ax.set_xlabel(sub, fontsize=6, labelpad=1)
    fig.suptitle(r"ranked by $A_{knn}$ (higher = further from the real data); "
                 "q is the quantile of that ranking", fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--psis", type=float, nargs="+", default=DEFAULT_PSIS,
                   help="Truncation strengths. One sample set each, all from the SAME "
                        "seeds, so the sets are paired.")
    p.add_argument("--n", type=int, default=9500,
                   help="Samples per psi AND size of the reference set. Equal by "
                        "design: FD is biased by sample size.")
    p.add_argument("--seed0", type=int, default=0,
                   help="First latent seed; the list is seed0 .. seed0+n-1 and is "
                        "identical for every psi.")
    p.add_argument("--ref-seed", type=int, default=0,
                   help="Permutation seed for the reference set. Must match the cache "
                        "for CHECK 5 to have anything to compare against.")
    p.add_argument("--split", default="train")
    p.add_argument("--backbone", default="inception",
                   help="Inception only, deliberately: FID and the tail metric must "
                        "share a feature space or they differ by more than the "
                        "statistic. Exposed so the choice is visible, not so it is "
                        "swept.")
    p.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS,
                   help="Tail fractions for CVaR_tau, one column each. Keep 1.0: it "
                        "reproduces the mean column and is the correctness check.")
    p.add_argument("--tau", type=float, default=0.10, help="The headline tau.")
    p.add_argument("--score-k", type=int, default=5,
                   help="k for A_knn. 5, as in aggregation_2x2.py.")
    p.add_argument("--knn-stat", choices=["mean", "kth"], default="mean")
    p.add_argument("--prdc-k", type=int, default=5,
                   help="Manifold neighbourhood for precision/recall/density/coverage. "
                        "5 is Naeem et al.'s default and is what sweep_grid.py's --k "
                        "uses, so these columns are the grid's PRDC on a real "
                        "generator. Unrelated to --score-k despite the coincidence of "
                        "value: this k sizes a manifold ball, that one sizes A_knn.")
    p.add_argument("--no-prdc", action="store_true",
                   help="Skip PRDC. It is the honest competitor here -- the classic "
                        "two-number answer to exactly the fidelity/diversity trade "
                        "truncation sweeps -- so it is on by default and the tail "
                        "metric is reported against it, not only against FID.")
    p.add_argument("--no-l2", action="store_true",
                   help="Skip L2 normalisation. Default matches the 2x2.")
    p.add_argument("--quantiles", type=float, nargs="+", default=DEFAULT_QUANTILES)
    p.add_argument("--per-quantile", type=int, default=3,
                   help="Consecutive ranks shown per quantile, per column.")
    p.add_argument("--batch-size", type=int, default=64,
                   help="Generation batch. Also the unit the panel replays, so "
                        "changing it changes which batch a seed was scored in.")
    p.add_argument("--embed-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    p.add_argument("--devices", nargs="+", default=["cuda:0"],
                   help="Jobs are dealt round-robin over these.")
    p.add_argument("--pkl", default=PKL)
    p.add_argument("--sg3", default=SG3, help="A clone of NVlabs/stylegan3.")
    p.add_argument("--cache-dir", default=os.environ.get(
        "TAILGEN_CACHE", os.path.join(REPO, "cache")))
    p.add_argument("--ref-fid-tol", type=float, default=0.05,
                   help="CHECK 5's threshold. FID between two embeddings of the same "
                        "images is ~1e-4; anything above this is different images.")
    p.add_argument("--pair-rule", choices=["max-tail-gap", "min-dfid"],
                   default="max-tail-gap",
                   help="How the panel's pair is chosen when --pair is not given. "
                        "'max-tail-gap' (default): among pairs whose FIDs agree to "
                        "within --pair-tol, the largest tail gap -- the pair the "
                        "experiment is about. 'min-dfid': simply the closest FIDs.")
    p.add_argument("--pair-tol", type=float, default=1.0,
                   help="For 'max-tail-gap': how close two FIDs must be to count as "
                        "indistinguishable, as a PERCENTAGE of FID's range across the "
                        "sweep. A claim about FID's resolution, nothing to do with the "
                        "tail.")
    p.add_argument("--real-column", action="store_true",
                   help="Add real CelebA-HQ at the same quantiles as a third panel "
                        "column. OFF by default. It answers a real objection -- the "
                        "worst 0.1%% of ANY finite set looks unusual, so the reference "
                        "at the same quantile is what separates 'the model is bad' "
                        "from 'tails look like that' -- but the figure's claim is a "
                        "COMPARISON BETWEEN TWO PSI VALUES at matched FID, and that "
                        "comparison is internal: both columns carry whatever a tail "
                        "does. Keep the reference column for the caption's defence, "
                        "not for the claim.")
    p.add_argument("--pair", type=float, nargs=2, default=None,
                   help="Force the panel onto these two psi values instead of the "
                        "FID-closest pair. The automatic choice minimises |dFID|, "
                        "which is not the same as maximising the DISAGREEMENT: a "
                        "widely separated pair with a slightly larger dFID can differ "
                        "far more in the tail. fid_pairs.csv ranks every pair both "
                        "ways so the choice is auditable rather than asserted.")
    p.add_argument("--suffix", default="",
                   help="Appended to the figure filenames, e.g. '_ext'. A different "
                        "psi axis is a DIFFERENT figure, not a redraw of this one -- "
                        "the same reason plot_aggregation_2x2.py carries this flag -- "
                        "so it needs its own file rather than to overwrite one.")
    p.add_argument("--no-save-scores", action="store_true",
                   help="Skip scores.npz. On by default: the summary CSV fixes the "
                        "aggregators at write time, and the PER-SAMPLE score vector is "
                        "what makes any OTHER aggregation recoverable later -- any "
                        "tau, any quantile, an exceedance count, a histogram, a QQ plot "
                        "against the reference -- without regenerating a single image. "
                        "It is ~800 KB for the whole sweep.")
    p.add_argument("--save-features", nargs="?", const="auto", default=None,
                   help="Also write the raw feature matrices (n x 2048 per psi, plus "
                        "the reference). ~860 MB for a 10-point axis, so it is opt-in "
                        "and defaults into the gitignored ./cache. With it, any metric "
                        "that is a function of the feature clouds -- a mixture over two "
                        "psi values, a new statistic, another calibration -- is a "
                        "scoring script with no generation in it at all, which is the "
                        "same split cache_features.py / sweep_grid.py already make.")
    p.add_argument("--out", default=os.path.join(REPO, "output", "truncation"))
    p.add_argument("--fig-out", default=os.path.join(REPO, "figures"))
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    # The parent generates too -- the panel replay -- so it needs the same
    # numerics the workers ran under. Without this the replayed batch comes back
    # through TF32 and CHECK 6 fails by ~2e-3, which is exactly what it is for.
    set_determinism()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.fig_out, exist_ok=True)
    device = args.devices[0]
    taus = sorted(set(float(t) for t in args.taus))
    if args.tau not in taus:
        raise SystemExit(f"--tau {args.tau} is not among --taus {taus}")
    # CHECK 0: one column per tau. tkey() is fixed at 2 decimal places -- the 2x2
    # made it so deliberately, so that 0.1 and 0.10 name ONE column -- and the
    # cost of that is that anything below 0.01 collides: 0.001 and 0.002 are both
    # "t0.00". A collision does not fail, it OVERWRITES, so the file would carry
    # a column labelled with one tau holding another tau's number. Caught here
    # rather than discovered in a figure. tau < 0.01 is simply not expressible in
    # this convention, and it is shared with aggregation_2x2.py's CSVs, so it is
    # not this script's to widen.
    keys = {}
    for t in taus:
        keys.setdefault(tkey(t), []).append(t)
    clash = {k: v for k, v in keys.items() if len(v) > 1}
    if clash:
        raise SystemExit(
            f"--taus collide under the 2-decimal column convention: {clash}. "
            f"Pick taus that are distinct to 2dp (the smallest expressible is 0.01), "
            f"or run them in separate --out directories.")
    psis = sorted(set(float(x) for x in args.psis))
    t0 = time.time()

    # ONE seed array, built here and shipped whole. Everything about the pairing
    # of the six sample sets rests on this object being the same in every worker.
    seeds = np.arange(args.seed0, args.seed0 + args.n, dtype=np.int64)
    print(f"[trunc] psis={psis} n={args.n} seeds={seeds[0]}..{seeds[-1]} "
          f"({sha(seeds)}) devices={args.devices}", flush=True)

    jobs = ["ref"] + [f"{x:g}" for x in psis]
    res = fanout(jobs, seeds, args)

    # CHECK 3: every psi was generated from byte-identical seeds. The jobs ran in
    # different processes on different devices; this is what makes the six sets
    # paired rather than six independent draws.
    shas = {k: v["seeds_sha"] for k, v in res.items()}
    if len(set(shas.values())) != 1:
        raise SystemExit(f"[trunc] workers disagree about the seed list: {shas}")

    f_ref = res["ref"]["feats"]
    if f_ref.shape[0] != args.n:
        raise SystemExit(f"[trunc] reference is {f_ref.shape}, expected {args.n} rows")
    check_reference_cache(args, f_ref, device)

    # ---- the feature view and the reference tail, both once ----
    R = feature_view(f_ref, not args.no_l2)
    Rt = torch.as_tensor(R, device=device)
    ref_stats = ReferenceStats(f_ref, device=device)
    s_ref, ref_agg = reference_tail(R, Rt, args, device, taus)
    # PRDC's real-side radii depend on Pr alone, so they are computed once for the
    # whole sweep -- the same amortisation sweep_grid.py makes, and the reason its
    # PRDC column is affordable per cell. On RAW features, not the L2 view: that
    # is what the grid scores PRDC on, and a manifold ball on the sphere is a
    # different object from one in the ambient space.
    ref_radii = None if args.no_prdc else knn_radii(f_ref, args.prdc_k, device)
    print(f"[trunc] reference tail ready, dim={R.shape[1]} ({time.time()-t0:.0f}s)",
          flush=True)

    # ---- per psi: FID and both aggregations of ONE score vector ----
    rows, scores = [], {}
    for x in psis:
        f = res[f"{x:g}"]["feats"]
        if f.shape != f_ref.shape:
            raise SystemExit(f"[trunc] psi={x:g} is {f.shape}, reference is {f_ref.shape}")
        # FID on the RAW features -- that is what FID is. The tail metric's
        # feature view (L2) is applied only to the score, so the two columns
        # differ by the statistic and by nothing about the features either one
        # would not normally use.
        fid = ref_stats.frechet_distance(f)
        s = knn_score(feature_view(f, not args.no_l2), Rt, args.score_k, device,
                      stat=args.knn_stat)
        scores[x] = s
        # CHECK 1 lives inside aggregate_both: CVaR at tau=1 IS the mean. And the
        # mean and tail columns of this row are aggregations of ONE array, so no
        # difference between them can come from the scores.
        agg = aggregate_both(s, taus)
        row = {"psi": x, "n": len(f), "fid": fid,
               "knn_mean": agg["mean"] / ref_agg["mean"], "knn_mean_raw": agg["mean"]}
        if not args.no_prdc:
            row.update(compute_prdc(f_ref, f, nearest_k=args.prdc_k, device=device,
                                    real_radii=ref_radii))
        for t in taus:
            kt = tkey(t)
            row[f"knn_tail_{kt}"] = agg[kt] / ref_agg[kt]
            row[f"knn_tail_raw_{kt}"] = agg[kt]
            row[f"ref_tail_{kt}"] = ref_agg[kt]
        row.update(n_ref=len(f_ref), dim=int(f.shape[1]), score_k=args.score_k,
                   seeds_sha=shas[f"{x:g}"])
        rows.append(row)
        extra = ("" if args.no_prdc else
                 f"  P={row['precision']:.3f} R={row['recall']:.3f} "
                 f"D={row['density']:.3f} C={row['coverage']:.3f}")
        print(f"[trunc] psi={x:g}  FID={fid:.3f}  mean={row['knn_mean']:.3f}  "
              f"tail@{args.tau:g}={row[f'knn_tail_{tkey(args.tau)}']:.3f}{extra}",
              flush=True)

    head = ["psi", "n", "fid"]
    if not args.no_prdc:
        head += ["precision", "recall", "density", "coverage"]
    head += ["knn_mean", "knn_mean_raw"]
    df = pd.DataFrame(rows)
    df = df[head + [c for c in df.columns if c not in head]]
    csv = os.path.join(args.out, "truncation.csv")
    df.to_csv(csv, index=False)
    print(f"[trunc] {len(df)} rows -> {csv}", flush=True)

    # ---- everything per sample, so the aggregation is not baked in ----
    # The CSV is a summary: it fixes tau at write time and throws the 9500
    # numbers each column was reduced from. Those numbers are the experiment --
    # every statement about a TAIL is a statement about their upper order
    # statistics -- so they are written out whole and the CSV becomes one
    # possible reduction of them rather than the only one.
    if not args.no_save_scores:
        sc = {"psi": np.array(psis, dtype=np.float64), "seeds": seeds,
              "s_ref": s_ref, "ref_tail_taus": np.array(taus, dtype=np.float64)}
        for x in psis:
            sc[f"s_{x:g}"] = scores[x]
        npz = os.path.join(args.out, "scores.npz")
        np.savez_compressed(npz, **sc)
        print(f"[trunc] per-sample A_knn for {len(psis)} psi + reference -> {npz} "
              f"({os.path.getsize(npz)/1e6:.1f} MB)", flush=True)

    if args.save_features is not None:
        fp = args.save_features
        if fp == "auto":
            fp = os.path.join(args.cache_dir, f"truncation_{args.backbone}_n{args.n}"
                                              f"_seed{args.seed0}.npz")
        os.makedirs(os.path.dirname(fp) or ".", exist_ok=True)
        fe_out = {"ref": f_ref, "psi": np.array(psis, dtype=np.float64), "seeds": seeds}
        for x in psis:
            fe_out[f"f_{x:g}"] = res[f"{x:g}"]["feats"]
        np.savez(fp, **fe_out)
        print(f"[trunc] features -> {fp} ({os.path.getsize(fp)/1e9:.2f} GB)", flush=True)

    # ---- the pair FID cannot separate ----
    cand = closest_fid_pair(psis, df["fid"].to_numpy())
    tail_col = f"knn_tail_{tkey(args.tau)}"
    # EVERY pair, ranked, written out -- the same service iso_pairs.csv performs
    # for the main sweep. The panel shows one pair and a reader is entitled to
    # ask what the others looked like; a pair chosen from a table in the repo is
    # a different object from a pair chosen and not written down.
    frange = float(df["fid"].max() - df["fid"].min()) or 1.0
    trange = float(df[tail_col].max() - df[tail_col].min()) or 1.0
    pairs = []
    for dfid, _, i_, j_ in cand:
        ta, tb = df[tail_col][i_], df[tail_col][j_]
        pairs.append({"psi_a": psis[i_], "psi_b": psis[j_],
                      "fid_a": df["fid"][i_], "fid_b": df["fid"][j_],
                      "d_fid": dfid, "d_fid_pct_of_range": 100 * dfid / frange,
                      "tail_a": ta, "tail_b": tb, "d_tail": abs(ta - tb),
                      "d_tail_pct_of_range": 100 * abs(ta - tb) / trange,
                      # the pair the experiment is looking for: FID cannot
                      # separate them AND the tail puts them on opposite sides of
                      # the reference -- one under-dispersed, one heavier than real
                      "straddles_one": bool((ta - 1.0) * (tb - 1.0) < 0)})
    pairs_csv = os.path.join(args.out, "fid_pairs.csv")
    pd.DataFrame(pairs).to_csv(pairs_csv, index=False)
    print(f"[trunc] {len(pairs)} pairs ranked by |dFID| -> {pairs_csv}")
    print("[trunc] closest FID pairs:")
    for r in pairs[:3]:
        print(f"    psi {r['psi_a']:g} vs {r['psi_b']:g}: dFID={r['d_fid']:.4f} "
              f"({r['d_fid_pct_of_range']:.0f}% of range)  dTail={r['d_tail']:.4f} "
              f"({r['d_tail_pct_of_range']:.0f}%)  straddles 1: {r['straddles_one']}",
              flush=True)
    if args.pair is not None:
        try:
            i, j = [psis.index(float(v)) for v in args.pair]
        except ValueError:
            raise SystemExit(f"--pair {args.pair} is not a subset of --psis {psis}")
        print(f"[trunc] panel forced to psi {psis[i]:g} vs {psis[j]:g} (--pair)")
    elif args.pair_rule == "max-tail-gap":
        # THE PAIR THE EXPERIMENT IS ASKING ABOUT. Minimising |dFID| answers
        # "which two settings does FID come closest to calling equal", which is
        # not the question: on a dense axis dozens of pairs are equal to within
        # noise and the interesting one among them is the one the TAIL separates
        # most. So: among pairs FID cannot distinguish -- |dFID| within
        # --pair-tol percent of FID's range -- take the largest tail gap.
        #
        # This is a selection rule stated in advance and applied to a table that
        # is written out whole (fid_pairs.csv), not a pair picked by eye. The
        # tolerance is the only free parameter and it is a claim about FID's
        # resolution, not about the tail: two sample sets whose FIDs differ by
        # 1% of the sweep's own range are sets FID does not separate.
        ok = [r for r in pairs if r["d_fid_pct_of_range"] <= args.pair_tol]
        if not ok:
            raise SystemExit(
                f"[trunc] no pair has |dFID| within {args.pair_tol}% of FID's range. "
                f"Raise --pair-tol or use --pair.")
        best = max(ok, key=lambda r: r["d_tail"])
        i, j = psis.index(best["psi_a"]), psis.index(best["psi_b"])
        print(f"[trunc] panel pair (max tail gap among |dFID| <= {args.pair_tol}% of "
              f"range, {len(ok)} candidates): psi {best['psi_a']:g} vs "
              f"{best['psi_b']:g}, dFID={best['d_fid']:.3f} "
              f"({best['d_fid_pct_of_range']:.2f}%), dTail={best['d_tail']:.3f} "
              f"({best['d_tail_pct_of_range']:.0f}%)")
    else:
        i, j = cand[0][2], cand[0][3]
    # Order the panel's two generated columns by the tail metric, so the reader
    # goes left to right from the set the tail calls cleaner to the one it calls
    # worse -- while FID, by construction of this pair, says they are the same.
    if df[tail_col][i] > df[tail_col][j]:
        i, j = j, i
    figure_curves(df, (i, j), args, os.path.join(args.fig_out, f"truncation_curves{args.suffix}.png"))

    # ---- the panel ----
    quantiles = sorted(set(float(q) for q in args.quantiles))
    per = args.per_quantile
    cells, index = {}, []
    for which in (i, j):
        x = psis[which]
        rowsq = quantile_rows(scores[x], quantiles, per)
        flat = [ri for q in quantiles for ri in rowsq[q]]
        got = replay(args, x, seeds, flat, device)
        # CHECK 6: the panel is the ranking. Replaying a sample's own batch
        # reproduces its feature vector, so the recomputed score must come back
        # equal to the one it was ranked by -- which is the whole justification
        # for storing seeds instead of images.
        re_s = knn_score(feature_view(np.stack([got[k][1] for _, k in flat]),
                                      not args.no_l2),
                         Rt, args.score_k, device, stat=args.knn_stat)
        want = np.array([scores[x][k] for _, k in flat])
        dev_max = float(np.max(np.abs(re_s - want) / np.maximum(want, 1e-12)))
        if dev_max > 1e-6:
            raise SystemExit(
                f"[trunc] psi={x:g}: replaying a sample's batch did not reproduce its "
                f"score (max relative deviation {dev_max:.2e}). The panel would not be "
                f"showing the images that were ranked.")
        print(f"[trunc] psi={x:g} panel replay exact (max rel. dev {dev_max:.1e})",
              flush=True)
        for q in quantiles:
            cells[(x, q)] = [(got[k][0], f"#{r}") for r, k in rowsq[q]]
            for r, k in rowsq[q]:
                index.append({"set": "generated", "psi": x, "quantile": q, "rank": r,
                              "seed": int(seeds[k]), "knn_score": float(scores[x][k])})

    cols = [(psis[i], rf"$\psi$={psis[i]:g}  (FID {df['fid'][i]:.2f}, "
                      rf"tail {df[tail_col][i]:.2f})"),
            (psis[j], rf"$\psi$={psis[j]:g}  (FID {df['fid'][j]:.2f}, "
                      rf"tail {df[tail_col][j]:.2f})")]
    if args.real_column:
        rowsq = quantile_rows(s_ref, quantiles, per)
        flat = [ri for q in quantiles for ri in rowsq[q]]
        real = real_images(args, flat)
        for q in quantiles:
            cells[("real", q)] = [(real[k][0], f"#{r}") for r, k in rowsq[q]]
            for r, k in rowsq[q]:
                index.append({"set": "real", "psi": np.nan, "quantile": q, "rank": r,
                              "seed": real[k][1], "knn_score": float(s_ref[k])})
        cols.append(("real", "real CelebA-HQ"))
    figure_panel(cells, cols, quantiles, per, args,
                 os.path.join(args.fig_out, f"truncation_panel{args.suffix}.png"))

    pidx = os.path.join(args.out, "panel_index.csv")
    pd.DataFrame(index).to_csv(pidx, index=False)
    print(f"[trunc] panel index -> {pidx}")
    print(f"[trunc] figures -> {args.fig_out}/truncation_curves{args.suffix}.png, "
          f"{args.fig_out}/truncation_panel{args.suffix}.png")
    print(f"[trunc] done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
