"""The generator zoo: several architectures, ONE training set, behind one call.

WHY THIS FILE EXISTS

Every experiment before this one varies a knob inside a single generator --
truncation psi, an injected contamination rate, a degradation amplitude. That is
what makes them controlled, and it is also what makes them attackable: the
failure being measured is a failure the pipeline arranged.

This is the uncontrolled counterpart. Nothing is injected and no defect is
placed. Several released checkpoints, all trained on CelebA-HQ 256, are sampled
at their own default settings and scored against the SAME reference set in the
SAME three feature spaces. Whatever separates them is what those models actually
do differently, and the question is which statistic reports it.

THE ROSTER, AND WHY EACH ENTRY IS ON IT

  stylegan2-psi{0.7,1.0,1.3}   NVlabs StyleGAN2, one checkpoint at three
                               truncations. NOT three models -- one model with a
                               knob, present as the CALIBRATION BAR. It says how
                               much metric spread a single generator can produce
                               on its own, so the between-architecture spread can
                               be read against something rather than in the
                               abstract. psi = 1.3 leaves the trained prior and
                               is the one entry whose defect is known in advance.
  ddpm-celebahq                google/ddpm-celebahq-256: pixel-space DDPM, the
                               Ho et al. UNet, sampled with DDIM.
  ldm-celebahq                 CompVis/ldm-celebahq-256: latent diffusion over a
                               VQ autoencoder. A different generative mechanism
                               AND a lossy decoder, which is a failure mode
                               neither of the other two has.

DELIBERATELY ABSENT. ``fusing/ddim-celeba-hq`` is not a fourth model: its own
config records ``name_or_path: fusing/ddpm-celeba-hq`` and an architecture
(ch=128, ch_mult=[1,1,2,2,4,4], attention at 16) identical to
google/ddpm-celebahq-256. It is the same network in a diffusers-alpha wrapper
that current diffusers cannot load, so including it would have put one model in
the table twice. ``google/ncsnpp-celebahq-256`` IS a distinct architecture and
would belong here, but its VE-SDE sampler needs 2000 steps on a larger UNet --
measured, that is ~35 h for 10k samples on two A6000s against 1.7 h for the DDPM.
It is left out on cost, not on principle.

SAMPLING SETTINGS ARE THE MODEL'S OWN DEFAULTS, and they are recorded in the
CSV. A step count is not a free parameter to tune until a story appears: it is
part of what "sampling this checkpoint" means, and a reader has to be able to see
which one was used.

DETERMINISM IS PER SEED, AND THE GENERATOR IS ON THE CPU. StyleGAN's convention
is one ``RandomState`` per seed; the diffusers path matches it with one
``torch.Generator`` per seed. Both are built on the CPU, so the latent noise for
seed s does not depend on which GPU drew it -- which is what makes splitting the
10k seeds across two devices a partition of one run rather than two runs.

That fixes the NOISE, not the pixels. Convolution is not batch-invariant, and
measured here the same seed drawn in a batch of 4 and a batch of 2 differs by
~1/255 per channel for the DDPM and considerably more for the LDM, whose VQ
decoder amplifies it. The zoo therefore SAVES ITS IMAGES rather than promising to
regenerate them; ``--batch-size`` and the shard layout are recorded alongside so
a rerun is reproducible, but the panel reads pixels off disk and never re-runs a
sampler to draw one.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: Every checkpoint here emits 256x256 RGB, which is also what ``materialize``
#: hands back for celeba-hq-256. Generated and real images therefore enter the
#: backbones through the SAME tensor transform with no extra resample on either
#: side -- the property truncation_sweep.py relies on, kept here as an assertion.
RESOLUTION = 256

PKL = os.path.join(REPO, "checkpoints", "stylegan2", "stylegan2-celebahq-256x256.pkl")
SG3 = os.path.join(REPO, "vendor", "stylegan3")
#: Where scripts/train_hands.sh writes. The environment override lets a smoke test
#: point the hands roster at checkpoints/hands/_smoke without editing the table.
HANDS_CKPT = os.environ.get("HANDS_CKPT", os.path.join(REPO, "checkpoints", "hands"))


@dataclass(frozen=True)
class ModelSpec:
    """One row of the zoo: what it is, how it is sampled, and what to call it."""

    key: str
    family: str            # gan | pixel-diffusion | latent-diffusion
    arch: str              # the architecture, for the table
    source: str            # the checkpoint, verbatim
    label: str             # short name for figures
    #: Sampling settings, recorded in the CSV. None where the notion does not apply.
    steps: Optional[int] = None
    scheduler: Optional[str] = None
    psi: Optional[float] = None
    dtype: str = "float32"
    #: Latent scale the decoder is fed at. See _diffusers_sampler: for
    #: CompVis/ldm-celebahq-256 this MUST be pinned, because the checkpoint
    #: predates the field and diffusers otherwise substitutes Stable Diffusion's.
    vae_scaling_factor: Optional[float] = None
    #: May this entry use TF32? See set_determinism -- it is a pure speed knob
    #: here because the zoo SAVES its pixels instead of regenerating them.
    allow_tf32: bool = False
    notes: str = ""
    #: Pixels the sampler emits -- and so the canonical size of its reference set.
    resolution: int = RESOLUTION
    #: A LOCAL checkpoint for models trained in this repo: a StyleGAN pickle or a
    #: diffusers pipeline directory. None means ``source`` loads as given (a hub id,
    #: or for StyleGAN the ``--pkl`` path).
    checkpoint: Optional[str] = None


ZOO: dict[str, ModelSpec] = {
    # --- GAN, one checkpoint at three truncations -------------------------
    # psi is the calibration bar, not three models. 0.7 is the setting
    # truncation_mixture.py calls unambiguously clean; 1.0 is the untruncated
    # prior and the convention under which a generator's FID is reported; 1.3 is
    # outside the prior the model was trained under, so its defect is the one
    # thing in this table known before the run.
    # THE PSI AXIS IS DENSE ON PURPOSE, and the reason is the ranking inversion
    # this experiment exists to find.
    #
    # An inversion needs two models whose per-sample score DISTRIBUTIONS cross:
    # one with the better bulk and the fatter tail. Precision and density are
    # means of bounded per-sample quantities and CVaR is a tail mean of the same
    # score, so that crossing is exactly the condition under which they disagree
    # about which model is better.
    #
    # psi is a continuous dial along precisely that axis -- raising it fattens
    # the tail and lowers precision together -- and StyleGAN costs about a minute
    # per 10k samples. So rather than betting that one psi lands in the inversion
    # zone against the diffusion models, the axis is swept finely enough that the
    # crossing can be LOCATED. Nine points at ~1 min each is ~9 minutes against a
    # ~4 h roster: the cheapest part of the run and the one carrying the result.
    **{
        f"stylegan2-psi{psi:g}": ModelSpec(
            key=f"stylegan2-psi{psi:g}", family="gan", arch="StyleGAN2",
            source="NVlabs stylegan2-celebahq-256x256.pkl",
            label=rf"StyleGAN2 $\psi$={psi:g}", psi=psi,
            notes=note)
        for psi, note in [
            (0.5, "strongly truncated: near the mean face, little diversity"),
            (0.6, ""),
            (0.7, "truncated: cleaner, less diverse"),
            (0.8, ""),
            (0.9, ""),
            (1.0, "untruncated prior -- the FID-reporting convention"),
            (1.1, ""),
            (1.2, ""),
            (1.3, "beyond the trained prior -- a KNOWN defect, globally applied"),
        ]
    },
    # --- pixel-space diffusion -------------------------------------------
    # DDIM rather than the 1000-step ancestral sampler: 100 steps is the standard
    # accelerated setting for this checkpoint and costs 1.7 h against ~17 h for
    # the full chain. The scheduler is recorded in the CSV because it is a
    # property of the SAMPLES, not an implementation detail.
    # THE EMA CHECKPOINT, AND fp32. Both were measured, not assumed, on 200
    # samples against a 200-sample real reference (see the config study):
    #
    #   checkpoint  dtype  G-B     FD_incep  P      D        real CelebA-HQ: G-B +13.0
    #   ddpm        fp16   +43.1   94.5      0.595  0.371    <- WRONG on every axis
    #   ddpm-ema    fp16    +9.3   86.1      0.740  0.538
    #   ddpm-ema    fp32    +8.4   85.0      0.755  0.558    <- used
    #   ddpm-ema    fp32    +8.3   86.3      0.735  0.539    (DDIM-250: buys nothing)
    #
    # google/ddpm-celebahq-256 is the NON-EMA checkpoint. Ho et al. report their
    # FID from the EMA weights, and the raw ones are not the model the paper
    # describes -- they cost 0.16 of precision here. They are also what made fp16
    # catastrophic: their activations do not survive it, and the failure is a
    # uniform green cast rather than a crash, which is the shape of a bug that
    # reaches a results table. With EMA weights fp16 is within n=200 noise of
    # fp32, so fp32 is not bought for accuracy -- it is bought to remove "we
    # sampled in fp16" as a footnote, for 1.7 h on a one-time run.
    # THE SAMPLER IS ANCESTRAL DDPM AT ITS FULL 1000 STEPS, and that is the
    # expensive decision in this file: ~32 h for 10k samples on two A6000s
    # against 3.4 h for DDIM-100. It was measured, not assumed:
    #
    #   sampler          G-R    G-B   FD_incep  P      D       real: G-R -25.8, G-B +13.0
    #   DDIM-100 fp32   -17.5   +8.4  85.0      0.755  0.558
    #   DDIM-250 fp32   -17.1   +8.3  86.3      0.735  0.539   <- MORE DDIM STEPS DO NOTHING
    #   DDPM-1000 fp32  -23.5  +14.3  81.8      0.800  0.769   <- used
    #
    # The middle row is the one that forces the choice. If DDIM-250 had beaten
    # DDIM-100 the gap would be a step budget and could be bought down cheaply;
    # it does not, so the gap is the SAMPLER FAMILY, and no affordable DDIM
    # setting closes it. Ancestral sampling also lands the colour statistics on
    # top of the real data's, which DDIM misses in the same direction at every
    # step count.
    #
    # WHY IT IS WORTH 32 h HERE SPECIFICALLY. Density is one of the two metrics
    # the ranking-inversion result is defined against. Shipping DDPM at density
    # 0.558 when the checkpoint delivers 0.769 would mean StyleGAN's advantage on
    # density is partly an artifact of how its competitor was sampled -- and the
    # inversion would be attackable as "you crippled the diffusion model" rather
    # than a statement about the metrics. That is the one objection this
    # experiment cannot absorb, so the cost is paid.
    "ddpm-celebahq": ModelSpec(
        key="ddpm-celebahq", family="pixel-diffusion", arch="DDPM UNet (Ho et al.)",
        source="google/ddpm-ema-celebahq-256", label="DDPM (ancestral, 1000)",
        steps=1000, scheduler="DDPM", dtype="float32", allow_tf32=True,
        notes="EMA weights, the ones Ho et al. report FID from; ancestral sampling "
              "at the full 1000 steps -- DDIM-100 and DDIM-250 both measured "
              "0.21 lower in density"),
    # --- latent diffusion -------------------------------------------------
    # fp32, not by preference: the deprecated unconditional LDM pipeline builds
    # its latents in float32 regardless of the module dtype, so fp16 fails
    # outright with a bias-dtype mismatch rather than silently degrading.
    "ldm-celebahq": ModelSpec(
        key="ldm-celebahq", family="latent-diffusion", arch="LDM UNet + VQ-VAE",
        source="CompVis/ldm-celebahq-256", label="LDM (200 steps)",
        steps=200, scheduler="DDIM", dtype="float32", vae_scaling_factor=1.0,
        allow_tf32=True,
        notes="samples in a 64x64 latent, decodes through a lossy VQ autoencoder; "
              "vae_scaling_factor pinned to 1.0 -- see _diffusers_sampler"),
    # --- the hands zoo: the same three families, TRAINED HERE ---------------
    # On data/hands128/train (1K images, 128px) by scripts/train_hands.sh, each at
    # its CelebA counterpart's architecture scaled down (see train_diffusion.py and
    # the script's header). Sampled exactly as the CelebA rows are: StyleGAN at a
    # fixed psi with const noise, DDPM ancestral at 1000 steps from EMA weights in
    # fp32, LDM DDIM-200 with the decoder scale pinned.
    **{
        f"stylegan2-hands-psi{psi:g}": ModelSpec(
            key=f"stylegan2-hands-psi{psi:g}", family="gan", arch="StyleGAN2-ADA (cbase 16384)",
            source="trained here: vendor/stylegan3/train.py --cfg=stylegan2, hands128-train",
            label=rf"StyleGAN2 $\psi$={psi:g}", psi=psi, resolution=128,
            checkpoint=os.path.join(HANDS_CKPT, "stylegan2", "best.pkl"),
            notes="G_ema of the best fid50k_full snapshot (FID vs the 1K training set)")
        for psi in (0.7, 1.0)
    },
    "ddpm-hands": ModelSpec(
        key="ddpm-hands", family="pixel-diffusion", arch="DDPM UNet (Ho et al.), base width 64",
        source="trained here: experiments/train_diffusion.py --space pixel, hands128-train",
        label="DDPM (ancestral, 1000)", steps=1000, scheduler="DDPM", dtype="float32",
        allow_tf32=True, resolution=128,
        checkpoint=os.path.join(HANDS_CKPT, "ddpm", "pipeline"),
        notes="EMA weights; ancestral 1000 steps, as ddpm-celebahq"),
    "ldm-hands": ModelSpec(
        key="ldm-hands", family="latent-diffusion",
        arch="LDM UNet (base width 128) + CelebA-HQ LDM's VQ-f4, frozen",
        source="trained here: experiments/train_diffusion.py --space latent, hands128-train",
        label="LDM (200 steps)", steps=200, scheduler="DDIM", dtype="float32",
        vae_scaling_factor=1.0, allow_tf32=True, resolution=128,
        checkpoint=os.path.join(HANDS_CKPT, "ldm", "pipeline"),
        notes="EMA weights; 32x32x3 latent through the lossy VQ decoder; "
              "vae_scaling_factor pinned to 1.0"),
    # --- the ADM reproduction ---------------------------------------------
    # Aithal et al. (NeurIPS 2024) 4.5 / A.4, trained by experiments/train_adm.py on
    # 5000 images. NOT a fourth zoo family: a reproduction target, at 64px and base
    # width 128 so it trains overnight. Its sampler is the spec's own -- 500 steps
    # respaced out of the 1000-step cosine chain, with the betas rebuilt for the
    # respaced chain and the learned variance -- which no diffusers pipeline does.
    "adm-hands64": ModelSpec(
        key="adm-hands64", family="adm",
        arch="ADM UNet (base 128 x1,2,3,4; 3 res blocks; attn 32/16/8)",
        source="trained here: experiments/train_adm.py, data/hands128/train5k",
        label="ADM (respaced, 500)", steps=500, scheduler="DDPM-respaced",
        dtype="float32", allow_tf32=True, resolution=64,
        checkpoint=os.path.join(HANDS_CKPT, "adm64"),
        notes="EMA weights; trained on 5000 images of which 4000 are ALSO in the 10k "
              "reference, so its precision/density/CVaR are optimistic by construction"),
    # The spec's own width and resolution, for when the 64px run says the recipe is
    # worth the two days. Deliberately NOT in a roster's default list: it is generated
    # against the 128px hands reference with
    #     generate_zoo.py --roster hands --models adm-hands128
    # so adding it cannot change what a rerun of the four-model roster produces.
    "adm-hands128": ModelSpec(
        key="adm-hands128", family="adm",
        arch="ADM UNet (base 256 x1,1,2,3,4; 3 res blocks; attn 32/16/8)",
        source="trained here: experiments/train_adm.py, data/hands128/train5k",
        label="ADM (respaced, 500)", steps=500, scheduler="DDPM-respaced",
        dtype="float32", allow_tf32=True, resolution=128,
        checkpoint=os.path.join(HANDS_CKPT, "adm128"),
        notes="543M params, the guided-diffusion FFHQ-128 width; same 5000 training "
              "images as adm-hands64, 4000 of them also in the 10k reference"),
    # --- the 5000-image retrains, so the 128px table is like for like -------
    # ldm-hands and stylegan2-hands-* above were trained on 1000 images and are kept
    # as they are; these are their counterparts on data/hands128/train5k, the set the
    # ADM entries use.
    "ldm-hands5k": ModelSpec(
        key="ldm-hands5k", family="latent-diffusion",
        arch="LDM UNet (base width 128) + CelebA-HQ LDM's VQ-f4, frozen",
        source="trained here: experiments/train_diffusion.py --space latent, hands128/train5k",
        label="LDM (200 steps)", steps=200, scheduler="DDIM", dtype="float32",
        vae_scaling_factor=1.0, allow_tf32=True, resolution=128,
        checkpoint=os.path.join(HANDS_CKPT, "ldm_5k", "pipeline"),
        notes="EMA weights; 5000 training images, 4000 of them also in the 10k reference"),
    **{
        f"stylegan2-hands5k-psi{psi:g}": ModelSpec(
            key=f"stylegan2-hands5k-psi{psi:g}", family="gan",
            arch="StyleGAN2-ADA (cbase 16384)",
            source="trained here: vendor/stylegan3/train.py --cfg=stylegan2, hands128/train5k",
            label=rf"StyleGAN2 $\psi$={psi:g}", psi=psi, resolution=128,
            checkpoint=os.path.join(HANDS_CKPT, "stylegan2_5k", "best.pkl"),
            notes="G_ema of the best fid50k_full snapshot; 5000 training images")
        for psi in (0.7, 1.0)
    },
}

#: The default roster, in the order the table reports it: the GAN's psi curve
#: first, then the two diffusion families as the fixed points it is read against.
DEFAULT_MODELS = [f"stylegan2-psi{p:g}" for p in
                  (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)] + \
                 ["ddpm-celebahq", "ldm-celebahq"]

#: The reference set. Not a free choice -- every checkpoint in the roster was
#: trained on CelebA-HQ, and this is the same dataset key, canonical size and
#: canonicalisation mode the rest of the paper's face results use.
SCENARIO = "ood-faces"
REAL_DATASET = "celeba-hq-256"

HANDS_MODELS = ["stylegan2-hands-psi0.7", "stylegan2-hands-psi1", "ddpm-hands", "ldm-hands"]
HANDS5K_MODELS = ["stylegan2-hands5k-psi0.7", "stylegan2-hands5k-psi1",
                  "ldm-hands5k", "adm-hands128"]


@dataclass(frozen=True)
class Roster:
    """One zoo: which models, scored against which real set, at what size, written where."""

    models: tuple
    real_dataset: str
    scenario: str          # keys CANONICAL_SIZES / CANONICAL_MODES
    resolution: int
    out: str


#: celebahq is the released-checkpoint zoo, unchanged; hands is the trained-here one.
#: A roster's reference set is scored at the size its generators emit, so no side of
#: the comparison sees a resample the other does not.
ROSTERS: dict[str, Roster] = {
    "celebahq": Roster(tuple(DEFAULT_MODELS), REAL_DATASET, SCENARIO, RESOLUTION,
                       os.path.join(REPO, "output", "model_zoo")),
    "hands": Roster(tuple(HANDS_MODELS), "hands128-reference", "hands", 128,
                    os.path.join(REPO, "output", "model_zoo_hands")),
    "hands64": Roster(("adm-hands64",), "hands128-reference", "hands64", 64,
                      os.path.join(REPO, "output", "model_zoo_hands64")),
    # Every model trained on the SAME 5000 images, so the rows are comparable.
    "hands5k": Roster(tuple(HANDS5K_MODELS), "hands128-reference", "hands", 128,
                      os.path.join(REPO, "output", "model_zoo_hands5k")),
}


def list_models() -> list[str]:
    return list(ZOO)


def get_spec(key: str) -> ModelSpec:
    if key not in ZOO:
        raise KeyError(f"unknown model {key!r}; available: {sorted(ZOO)}")
    return ZOO[key]


# ---------------------------------------------------------------------------
# Samplers. Each returns a callable ``seeds -> (B, 3, 256, 256) uint8``.
#
# uint8 CHW is where the real images arrive too (``materialize``), so a sample
# and a photograph reach the backbone through one code path with no branch.
# ---------------------------------------------------------------------------
def set_determinism(allow_tf32: bool = False) -> None:
    """Pick deterministic cuDNN algorithms; TF32 is a per-model decision.

    TF32 reduces the mantissa to 10 bits with an unfixed reduction order, so two
    identical calls do not return identical pixels. truncation_sweep.py switches
    it off unconditionally because its panel is REGENERATED from seeds and must
    come back bitwise identical. The zoo does not regenerate anything -- it saves
    every PNG it embeds -- so here TF32 costs nothing but speed, and how much
    speed depends entirely on the network:

      StyleGAN2 at 256px   208 img/s with TF32 off against 200 with it on.
                           Bandwidth-bound; TF32 is not worth having, so the
                           GAN entries keep the stricter setting for free.
      DDPM UNet at 256px   measured 61.8 s/img with TF32 off against 48.9 s/img
                           with it on, at 1000 ancestral steps. That is 41 h
                           against 32 h for 10k samples on two A6000s -- nine
                           hours bought by a flag whose only cost is bitwise
                           reproducibility this experiment does not use.

    So it is a per-spec field rather than a global. fp16 would have been faster
    still (~18 h) and was REJECTED on quality, not on speed: at 1000 ancestral
    steps it drifts the colour statistics away from the real data in the same
    direction that made the non-EMA checkpoint unusable (G-R -14.3 against fp32's
    -21.6 and the real data's -25.8) and it produced a washed-out non-face in a
    sample of 20.
    """
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = allow_tf32
    torch.backends.cudnn.deterministic = not allow_tf32


def _stylegan_sampler(spec: ModelSpec, device: str, pkl: str, sg3: str) -> Callable:
    """StyleGAN2 at a fixed psi, via NVlabs/stylegan3's own loader.

    Imported from truncation_sweep rather than reimplemented: ``latents`` fixes
    one RandomState per seed and ``generate`` fixes ``noise_mode='const'``, and
    those two choices are what make a seed mean the same latent everywhere in
    this repo. A second copy of them would be a second definition of "seed".
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import truncation_sweep as TS

    G = TS.load_generator(spec.checkpoint or pkl, sg3, device)
    if G.img_resolution != spec.resolution:
        raise SystemExit(
            f"{spec.key}: generator is {G.img_resolution}px, the zoo canonicalises "
            f"to {spec.resolution}px. Samples must enter the pipeline where the real "
            f"images do, not through an extra resample.")

    def sample(seeds: np.ndarray) -> torch.Tensor:
        return TS.generate(G, seeds, spec.psi, device)

    sample.close = lambda: None  # the pickle's modules stay loaded; nothing to free
    return sample


def _diffusers_sampler(spec: ModelSpec, device: str) -> Callable:
    """A diffusers pipeline, seeded ONE GENERATOR PER SAMPLE on the CPU.

    The per-sample generator list is the diffusers equivalent of StyleGAN's
    per-seed RandomState: seed s draws the same initial noise whatever else is
    in its batch and whatever else was drawn before it. Building them on the CPU
    rather than the device is what makes the noise identical across the two
    GPUs, so a shard boundary cannot change a sample.

    The unconditional LDM pipeline additionally REQUIRES a CPU generator -- it
    builds its latents on the CPU and raises on a CUDA one -- so the CPU choice
    is forced there and merely correct everywhere else.
    """
    from diffusers import DDIMPipeline, DDPMPipeline, DiffusionPipeline

    dtype = getattr(torch, spec.dtype)
    # The pipeline class IS the sampler family, so it is keyed off the recorded
    # scheduler rather than off the family: pixel-space diffusion can be sampled
    # either way and this roster measured that the choice matters more than any
    # step count. DiffusionPipeline resolves the latent-diffusion entry from its
    # own model_index.json.
    cls = {"DDPM": DDPMPipeline, "DDIM": DDIMPipeline}.get(spec.scheduler) \
        if spec.family == "pixel-diffusion" else DiffusionPipeline
    if cls is None:
        raise SystemExit(f"{spec.key}: no pipeline for scheduler {spec.scheduler!r}")
    pipe = cls.from_pretrained(spec.checkpoint or spec.source, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)

    # THE LATENT SCALE, AND WHY IT IS PINNED RATHER THAN INHERITED.
    #
    # LDMPipeline decodes with `latents / vqvae.config.scaling_factor`.
    # CompVis/ldm-celebahq-256 was published under diffusers 0.0.4, before that
    # field existed, so its vqvae/config.json does not set it -- and VQModel's
    # class default is 0.18215, which is STABLE DIFFUSION's KL autoencoder
    # constant and has nothing to do with this VQ one. Inheriting it multiplies
    # every latent by ~5.5 before the decoder.
    #
    # It does not crash and it does not look like a crash: the samples are still
    # faces, just oversaturated and posterised, which is exactly the shape of a
    # bug that survives into a results table. Measured on this roster it moved
    # FD_DINOv2 from ~1350 to ~1940 and coverage from 0.70 to 0.30 -- so the LDM
    # row would have been reporting a decoder misconfiguration as a property of
    # latent diffusion. The checkpoint's own run.py decodes with no scaling at
    # all, which is 1.0, and that is what is pinned here.
    if spec.vae_scaling_factor is not None:
        vae = getattr(pipe, "vqvae", None) or getattr(pipe, "vae", None)
        if vae is None:
            raise SystemExit(f"{spec.key}: vae_scaling_factor set but the pipeline "
                             f"has no vqvae/vae to pin it on")
        vae.register_to_config(scaling_factor=spec.vae_scaling_factor)

    def sample(seeds: np.ndarray) -> torch.Tensor:
        gens = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]
        img = pipe(batch_size=len(seeds), generator=gens,
                   num_inference_steps=spec.steps, output_type="np").images
        # diffusers' own float -> uint8, matching its numpy_to_pil exactly, so
        # the saved PNG is the image the pipeline says it produced.
        u8 = (np.asarray(img) * 255).round().clip(0, 255).astype(np.uint8)
        if u8.shape[1:3] != (spec.resolution, spec.resolution):
            raise SystemExit(f"{spec.key}: emitted {u8.shape[1:3]}, expected "
                             f"{spec.resolution}x{spec.resolution}")
        return torch.from_numpy(u8).permute(0, 3, 1, 2).contiguous()

    def close():
        nonlocal pipe
        del pipe
        torch.cuda.empty_cache()

    sample.close = close
    return sample


def _adm_sampler(spec: ModelSpec, device: str) -> Callable:
    """The ADM reproduction's own sampler; see experiments/adm_sampling.py.

    It is a class rather than a diffusers pipeline because respacing has to rebuild
    the betas and feed the model its ORIGINAL timesteps, and because the variance
    comes from the model's second three channels.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from adm_sampling import ADMSampler

    sampler = ADMSampler(spec.checkpoint, device, steps=spec.steps,
                         dtype=getattr(torch, spec.dtype))
    if sampler.res != spec.resolution:
        raise SystemExit(f"{spec.key}: checkpoint emits {sampler.res}px, the roster "
                         f"canonicalises to {spec.resolution}px")
    return sampler


def build_sampler(key: str, device: str, pkl: str = PKL, sg3: str = SG3) -> Callable:
    """``seeds -> (B, 3, 256, 256) uint8`` for one zoo entry, on one device.

    The returned callable carries a ``.close()`` that releases the network; a
    worker holds one sampler and three feature extractors at once, and the DDPM
    UNet alone is 13.5 GB of activations at batch 64.
    """
    spec = get_spec(key)
    if spec.family == "gan":
        return _stylegan_sampler(spec, device, pkl, sg3)
    if spec.family == "adm":
        return _adm_sampler(spec, device)
    return _diffusers_sampler(spec, device)


__all__ = ["ZOO", "DEFAULT_MODELS", "HANDS_MODELS", "ROSTERS", "Roster", "ModelSpec",
           "RESOLUTION", "SCENARIO", "REAL_DATASET", "PKL", "SG3", "HANDS_CKPT",
           "build_sampler", "get_spec", "list_models", "set_determinism"]
