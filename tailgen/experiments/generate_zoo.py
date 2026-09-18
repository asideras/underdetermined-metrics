"""Phase 1 of the zoo: sample every model, save the pixels, embed in all three spaces.

WHAT THIS PRODUCES AND WHY IT IS SPLIT OUT

Generation is the expensive half -- measured on two A6000s, 1.7 h for the DDPM
and 2.4 h for the LDM against about a minute for StyleGAN -- and scoring is the
half that gets iterated on. So this script does the expensive half ONCE and
writes plain arrays; ``score_zoo.py`` and ``panel_zoo.py`` read those and never
touch a generator. That is the same cache_features / sweep_grid split the rest of
the repo uses, and for the same reason.

It departs from that split in one way: THE PIXELS ARE KEPT. Discarding them and
regenerating the handful a panel needs by replaying the exact batch is viable
for a GAN, which draws a 9500-sample pool in 45 s. It is not viable here --
replaying one LDM batch costs a minute, and measured, the same seed drawn at two
different batch sizes differs by up to 0.19 in [0,1]
through the VQ decoder, so a replayed image would not be the ranked image. 10k
lossless PNGs per model is 1.3 GB and settles it: the panel reads the exact
pixels that were embedded.

  <out>/images/<model>/<row>.png    row is the FEATURE ROW. This is the index.
  <out>/index_<model>.csv           row, seed, path, and the settings that made it
  <out>/features/<model>_<be>.npy   (n, D) float32, row-aligned with the above
  <out>/features/real_<be>.npy      the reference set, same three backbones
  <out>/meta.json                   every knob, for the table's footnote

WHY ALL THREE BACKBONES IN ONE PASS. Inception, CLIP and DINOv2 disagree about
what a generator's failures are -- that disagreement is the paper's subject, and
it is only readable if the three are looking at THE SAME IMAGES. Embedding in one
pass makes that true by construction rather than by matching seeds across three
runs.

HOW THE TWO GPUS ARE USED. Not one model per GPU: the roster is five entries
whose costs differ by a factor of 150, so a per-model split would leave one
device idle for hours. Each model instead gets BOTH devices and its seed list is
partitioned. That is only sound because the per-seed noise is drawn on the CPU
(see model_zoo.py), so which device drew a sample cannot reach it.

Run::

    ./scripts/06_celeba_zoo.sh
    python tailgen/experiments/generate_zoo.py --models stylegan2-psi1 --n 64   # smoke

Reruns are cheap: a model whose features and index are already complete is
skipped, so an interrupted run resumes at the model it died in.
"""

from __future__ import annotations

import argparse
import json
import os
import queue as queuelib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from tailgen.data.registry import get_dataset
from tailgen.features.embed import embed
from tailgen.features.extractors import get_extractor
from tailgen.features.preprocess import CANONICAL_SIZES, canonical_mode_for
from tailgen.materialize import materialize

from model_zoo import (PKL, ROSTERS, SG3, build_sampler, get_spec, list_models,
                       set_determinism)

#: The three pretrained spaces the paper reports. Not STANDARD_BACKBONES from the
#: registry, because the order here is the order the table's column groups run in.
BACKBONES = ["inception", "clip", "dinov2"]


def feat_path(out: str, tag: str, backbone: str) -> str:
    return os.path.join(out, "features", f"{tag}_{backbone}.npy")


def index_path(out: str, model: str) -> str:
    return os.path.join(out, f"index_{model}.csv")


def is_complete(out: str, model: str, backbones, n: int) -> bool:
    """Has this model already been generated in full?

    Checked on the FINISHED artifacts -- every backbone's feature file at the
    right row count, plus an index of the same length -- rather than on a
    sentinel file, so a run killed midway through writing leaves nothing that
    claims to be done.
    """
    if not os.path.exists(index_path(out, model)):
        return False
    try:
        if len(pd.read_csv(index_path(out, model))) != n:
            return False
        for be in backbones:
            p = feat_path(out, model, be)
            if not os.path.exists(p) or len(np.load(p, mmap_mode="r")) != n:
                return False
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# The reference set. One pass, in the parent: it is 10k JPEG decodes and three
# forward passes, which is minutes, and it is needed before any model is worth
# scoring.
# ---------------------------------------------------------------------------
def build_reference(args) -> None:
    """Embed the real CelebA-HQ pool in all three spaces.

    THE SAME CALL cache_features.py makes for ood-faces: same dataset key, same
    canonical size and mode, same seeded permutation, offset 0. n differs (10000
    here against the repo's 9500) because the zoo's sample count is 10k and FD is
    biased by sample size -- comparing a 10k model against a 9500 reference would
    put a bias term in every row. The row index of this pool is saved so a real
    image can be pulled back out the way a generated one can.
    """
    todo = [be for be in args.backbones
            if not (os.path.exists(feat_path(args.out, "real", be))
                    and len(np.load(feat_path(args.out, "real", be), mmap_mode="r")) == args.n)]
    if not todo:
        print(f"[zoo] reference: all {len(args.backbones)} backbones cached", flush=True)
        return

    device = args.devices[0]
    roster = ROSTERS[args.roster]
    size = CANONICAL_SIZES[roster.scenario]
    cmode = canonical_mode_for(roster.scenario, None)
    t0 = time.time()
    ds = get_dataset(roster.real_dataset, split=args.split)
    print(f"[zoo] reference: materialising {args.n} of {len(ds)} {roster.real_dataset} "
          f"images at {size}px/{cmode}", flush=True)
    pool = materialize(ds, canonical_size=size, canonical_mode=cmode, n=args.n,
                       offset=0, seed=args.ref_seed, num_workers=args.workers,
                       verbose=False)
    if pool.shape[-1] != roster.resolution:
        raise SystemExit(f"[zoo] reference pool is {tuple(pool.shape)}, expected "
                         f"{roster.resolution}px -- generated and real must not differ in "
                         f"how much resampling they saw")
    print(f"[zoo] reference: pool {tuple(pool.shape)} in {time.time()-t0:.0f}s", flush=True)

    idx = np.random.default_rng(args.ref_seed).permutation(len(ds))[:args.n]
    index = {"row": np.arange(args.n), "dataset_index": idx}
    # A folder dataset can name the file behind each row, so a real image is pulled
    # back from its feature row the same way a generated one is. Hub datasets have
    # no stable path, and their index stays as it was.
    if hasattr(ds, "path"):
        index["image"] = [os.path.relpath(ds.path(i), REPO) for i in idx]
    pd.DataFrame(index).to_csv(index_path(args.out, "real"), index=False)

    for be in todo:
        t1 = time.time()
        fe = get_extractor(be, device=device)
        f = embed(pool, fe, args.embed_batch, device)
        np.save(feat_path(args.out, "real", be), f.astype(np.float32))
        print(f"[zoo] reference: {be} -> {f.shape} in {time.time()-t1:.0f}s", flush=True)
        del fe
        torch.cuda.empty_cache()
    del pool


# ---------------------------------------------------------------------------
# The workers. One per (model, device); each owns a contiguous slice of the seeds.
# ---------------------------------------------------------------------------
def chunk_path(out: str, model: str, backbone: str, chunk: int) -> str:
    return os.path.join(out, "_shards", f"{model}_{backbone}_c{chunk:04d}.npy")


def chunk_done(out: str, model: str, backbones, chunk: int, n: int) -> bool:
    """Is this chunk already on disk, complete, for every backbone?"""
    for be in backbones:
        p = chunk_path(out, model, be, chunk)
        if not os.path.exists(p):
            return False
        try:
            if len(np.load(p, mmap_mode="r")) != n:
                return False
        except Exception:   # truncated by a kill mid-write
            return False
    return True


def chunk_worker(device: str, model: str, chunks: list, args, q) -> None:
    """Generate, save and embed a list of CHUNKS of one model's seed list.

    WHY CHUNKS RATHER THAN ONE SLICE PER DEVICE. The DDPM entry is ~32 h of
    ancestral sampling. With one shard per device a crash at hour 30 loses
    everything, and over a run that long the probability of some interruption --
    a driver reset, an OOM from another process, a reboot -- is not negligible.
    Each chunk instead writes its own finished feature file the moment it
    completes, and a rerun skips chunks already on disk. Worst-case loss is one
    chunk, not one model.

    It also load-balances. Chunks are dealt round-robin, so a device that draws
    a slow stretch does not hold up the other for hours the way a fixed halving
    would.

    The sampler and the three extractors are built ONCE per worker and reused
    across its chunks -- loading a UNet per chunk would be most of the cost at
    small chunk sizes.

    Images are written by a small thread pool. PNG encoding is ~15 ms and the
    GIL is released inside zlib, so at a minute per diffusion batch the writes
    disappear entirely into the generation; on StyleGAN, where a batch is 0.3 s,
    they are the reason this is a pool and not an inline call.
    """
    try:
        # TF32 is a per-model decision, not a global: it is nine hours on the
        # DDPM entry and nothing on StyleGAN. See model_zoo.set_determinism.
        set_determinism(allow_tf32=get_spec(model).allow_tf32)
        sample = build_sampler(model, device, args.pkl, args.sg3)
        fes = {be: get_extractor(be, device=device) for be in args.backbones}
        imgdir = os.path.join(args.out, "images", model)
        os.makedirs(imgdir, exist_ok=True)
        os.makedirs(os.path.join(args.out, "_shards"), exist_ok=True)

        from PIL import Image

        def save_png(row: int, arr: np.ndarray) -> None:
            Image.fromarray(arr).save(os.path.join(imgdir, f"{row:06d}.png"),
                                      compress_level=args.png_level)

        total = sum(len(s) for _, _, s in chunks)
        t0, done = time.time(), 0
        for cid, row0, seeds in chunks:
            feats = {be: [] for be in args.backbones}
            with ThreadPoolExecutor(max_workers=args.io_threads) as pool:
                pending = []
                for i in range(0, len(seeds), args.batch_size):
                    blk = seeds[i:i + args.batch_size]
                    imgs = sample(blk)                   # (b, 3, 256, 256) uint8
                    hwc = imgs.permute(0, 2, 3, 1).cpu().numpy()
                    for j in range(len(blk)):
                        pending.append(pool.submit(save_png, row0 + i + j, hwc[j]))
                    for be, fe in fes.items():
                        feats[be].append(embed(imgs, fe, args.embed_batch, device))
                    del imgs, hwc
                    done += len(blk)
                    if (done // args.batch_size) % args.log_every == 0 or done == total:
                        el = time.time() - t0
                        rate = done / max(el, 1e-9)
                        print(f"[zoo {model}@{device}] chunk {cid} | {done}/{total} "
                              f"({100*done/total:5.1f}%)  {rate:.2f} img/s  "
                              f"elapsed {el/60:.1f}m  "
                              f"eta {(total-done)/max(rate,1e-9)/60:.1f}m", flush=True)
                for f in pending:  # a failed write must be an error, not a gap
                    f.result()
            # Write to a temp name and rename: a kill during np.save would
            # otherwise leave a short file that chunk_done() has to guess about.
            for be in args.backbones:
                arr = np.concatenate(feats[be], 0).astype(np.float32)
                if len(arr) != len(seeds):
                    raise RuntimeError(f"{be} chunk {cid}: {len(arr)} features for "
                                       f"{len(seeds)} seeds")
                dst = chunk_path(args.out, model, be, cid)
                np.save(dst + ".tmp.npy", arr)
                os.replace(dst + ".tmp.npy", dst)
            del feats

        sample.close()
        del fes
        torch.cuda.empty_cache()
        q.put({"model": model, "device": device, "chunks": [c for c, _, _ in chunks],
               "secs": time.time() - t0})
    except Exception as exc:  # a dead worker must be an error, never a hang
        import traceback
        traceback.print_exc()
        q.put({"model": model, "device": device,
               "error": f"{type(exc).__name__}: {exc}"})


def run_model(model: str, seeds: np.ndarray, args) -> None:
    """Deal one model's chunks over the devices, then stitch them in order."""
    import torch.multiprocessing as mp

    spec = get_spec(model)
    size = args.chunk_size or int(np.ceil(len(seeds) / len(args.devices)))
    plan = [(c, s, seeds[s:s + size])
            for c, s in enumerate(range(0, len(seeds), size))]
    todo = [t for t in plan
            if not chunk_done(args.out, model, args.backbones, t[0], len(t[2]))]
    print(f"[zoo] {model} ({spec.arch}, {spec.source}): {len(seeds)} samples in "
          f"{len(plan)} chunk(s) of {size}; {len(plan)-len(todo)} already on disk, "
          f"{len(todo)} to run over {len(args.devices)} device(s)", flush=True)

    t0 = time.time()
    if todo:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        procs = []
        for w, dev in enumerate(args.devices):
            # Round-robin, so consecutive chunks land on DIFFERENT devices and a
            # device that draws a slow stretch does not stall the other.
            mine = todo[w::len(args.devices)]
            if not mine:
                continue
            ids = [c for c, _, _ in mine]
            print(f"[zoo]   {dev} <- {len(mine)} chunk(s): "
                  f"{ids[:6]}{'...' if len(ids) > 6 else ''}", flush=True)
            p = ctx.Process(target=chunk_worker, args=(dev, model, mine, args, q))
            p.start()
            procs.append(p)

        pending = len(procs)
        while pending:
            try:
                res = q.get(timeout=30)
            except queuelib.Empty:
                if any(p.is_alive() for p in procs):
                    continue
                try:
                    res = q.get(timeout=5)
                except queuelib.Empty:
                    raise SystemExit(
                        f"[zoo] {model}: a worker exited with {pending} lane(s) "
                        f"unreported (exit codes {[p.exitcode for p in procs]}). "
                        f"Finished chunks are on disk -- rerunning resumes from them.")
            if "error" in res:
                raise SystemExit(
                    f"[zoo] {model} on {res['device']} failed: {res['error']}. "
                    f"Finished chunks are on disk -- rerunning resumes from them.")
            pending -= 1
        for p in procs:
            p.join()

    missing = [c for c, _, s in plan
               if not chunk_done(args.out, model, args.backbones, c, len(s))]
    if missing:
        raise SystemExit(f"[zoo] {model}: chunks {missing} did not complete")
    os.makedirs(os.path.join(args.out, "features"), exist_ok=True)
    for be in args.backbones:
        arr = np.concatenate([np.load(chunk_path(args.out, model, be, c))
                              for c, _, _ in plan], 0)
        if len(arr) != len(seeds):
            raise SystemExit(f"[zoo] {model}/{be}: chunks stitch to {len(arr)} rows, "
                             f"expected {len(seeds)}")
        np.save(feat_path(args.out, model, be), arr)
        print(f"[zoo] {model}: {be} features {arr.shape} -> "
              f"{os.path.basename(feat_path(args.out, model, be))}", flush=True)

    rows = np.arange(len(seeds))
    pd.DataFrame({
        "row": rows,
        "seed": seeds,
        # Relative, so the whole output directory can be moved or shipped and the
        # index still resolves. The panel joins on `row`, which is the feature row.
        "image": [os.path.join("images", model, f"{r:06d}.png") for r in rows],
        "model": model,
        "psi": spec.psi if spec.psi is not None else "",
        "steps": spec.steps if spec.steps is not None else "",
        "batch_size": args.batch_size,
    }).to_csv(index_path(args.out, model), index=False)

    # The chunks are now redundant -- the stitched feature file holds every row --
    # and they are the bulk of the run's disk. Removed only AFTER the stitched
    # file and the index are both written, so a kill in between leaves the
    # resumable chunks rather than nothing.
    if not args.keep_chunks:
        for be in args.backbones:
            for c, _, _ in plan:
                p = chunk_path(args.out, model, be, c)
                if os.path.exists(p):
                    os.remove(p)
    print(f"[zoo] {model}: done in {(time.time()-t0)/60:.1f} min", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--roster", default="celebahq", choices=sorted(ROSTERS),
                   help="Which zoo: its models, real reference set, canonical size and "
                        "output directory. celebahq = the released checkpoints; hands = "
                        "the models trained here on data/hands128/train.")
    p.add_argument("--models", nargs="+", default=None, choices=list_models(),
                   help="Zoo entries to generate (default: the roster's). StyleGAN psi "
                        "values are one checkpoint and are the calibration bar, not "
                        "separate models.")
    p.add_argument("--backbones", nargs="+", default=BACKBONES,
                   help="Embedded in ONE pass over the images, so the three spaces "
                        "are guaranteed to be describing the same samples.")
    p.add_argument("--n", type=int, default=10000,
                   help="Samples per model, and rows of the reference set. FD is "
                        "biased by sample size, so the two must match.")
    p.add_argument("--seed0", type=int, default=0,
                   help="Seeds are seed0 .. seed0+n-1, the same convention as "
                        "one RandomState per seed. Every model sees the SAME seed list; "
                        "for the diffusion models that fixes the initial noise, so "
                        "the roster is paired sample for sample where it can be.")
    p.add_argument("--ref-seed", type=int, default=0)
    p.add_argument("--split", default="train")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Generation batch. Recorded in the index: convolution is not "
                        "batch-invariant, so it is part of what reproduces a sample.")
    p.add_argument("--embed-batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    p.add_argument("--io-threads", type=int, default=4, help="PNG writer threads.")
    p.add_argument("--png-level", type=int, default=6,
                   help="PNG compression. Lossless at every level; 6 is Pillow's "
                        "default and the speed/size knee.")
    p.add_argument("--log-every", type=int, default=10, help="Progress every N batches.")
    p.add_argument("--chunk-size", type=int, default=0,
                   help="Rows per resumable chunk. A chunk writes its own finished "
                        "feature file and a rerun skips chunks already on disk, so "
                        "this is the WORST-CASE LOSS from an interruption. 0 means "
                        "one chunk per device, which is fine for the minute-long "
                        "StyleGAN entries and reckless for the ~32 h DDPM one.")
    p.add_argument("--keep-chunks", action="store_true",
                   help="Do not delete the per-chunk files after stitching.")
    p.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"],
                   help="Each model's seed list is PARTITIONED over these, rather "
                        "than one model per device: the roster's costs differ by 150x "
                        "and a per-model split would idle a GPU for hours.")
    p.add_argument("--pkl", default=PKL)
    p.add_argument("--sg3", default=SG3, help="A clone of NVlabs/stylegan3.")
    p.add_argument("--out", default=None, help="Default: the roster's output directory.")
    p.add_argument("--force", action="store_true",
                   help="Regenerate models that are already complete.")
    args = p.parse_args()
    roster = ROSTERS[args.roster]
    args.models = args.models or list(roster.models)
    args.out = args.out or roster.out
    wrong = [m for m in args.models if get_spec(m).resolution != roster.resolution]
    if wrong:
        raise SystemExit(f"[zoo] {wrong} emit a different resolution from the "
                         f"{args.roster} roster's {roster.resolution}px reference set")

    os.makedirs(os.path.join(args.out, "features"), exist_ok=True)
    seeds = np.arange(args.seed0, args.seed0 + args.n, dtype=np.int64)
    t0 = time.time()

    build_reference(args)

    for model in args.models:
        if not args.force and is_complete(args.out, model, args.backbones, args.n):
            print(f"[zoo] {model}: already complete, skipping (--force to redo)",
                  flush=True)
            continue
        run_model(model, seeds, args)

    meta = {
        "n": args.n, "seed0": args.seed0, "ref_seed": args.ref_seed,
        "split": args.split, "roster": args.roster, "resolution": roster.resolution,
        "scenario": roster.scenario, "real_dataset": roster.real_dataset,
        "backbones": args.backbones,
        "batch_size": args.batch_size, "devices": args.devices,
        "models": {m: get_spec(m).__dict__ for m in args.models},
    }
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[zoo] all done in {(time.time()-t0)/60:.1f} min -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
