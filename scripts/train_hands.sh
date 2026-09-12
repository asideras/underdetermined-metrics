#!/usr/bin/env bash
# Train the hands zoo on data/hands128/train (1000 images, 128px): StyleGAN2-ADA,
# pixel DDPM and latent diffusion, over the two GPUs.
#
#   ./scripts/train_hands.sh              # both lanes; logs in logs/train_hands_*.log
#   LANES=gpu0 ./scripts/train_hands.sh   # one lane only
#
# LAYOUT, from measured throughput on one A6000:
#   lane gpu1   DDPM (pixel)     189 img/s = 2.95 it/s          150k steps  ~14 h
#   lane gpu0   StyleGAN2-ADA    11.5 s/kimg                    3000 kimg   ~10 h (+ FID evals)
#               then LDM         561 img/s = 8.8 it/s           150k steps  ~ 5 h
# The GPU0 pair runs IN SEQUENCE, not side by side. Measured side by side,
# StyleGAN fell to 36 s/kimg and the LDM to 272 img/s -- together about 80% of
# one GPU's work, so sharing lost a fifth of the device. In sequence both lanes
# end at about the same time and StyleGAN gets its whole budget at full speed.
#
# DDPM and LDM get the SAME 150k steps x batch 64 (and every other training choice,
# see experiments/train_diffusion.py), so the two differ only in the space denoised.
#
# STYLEGAN2 SETTINGS. --cfg=stylegan2 with --cbase=16384, the low-resolution width;
# ADA on (the default) because 1000 images is the regime it was built for; --mirror=1
# because a mirrored right hand is a left hand and the data holds both; --gamma=0.1 is
# ADA's own heuristic 0.0002 * res^2 / batch at 128px, batch 32. FID against the 1K
# training set every 400 kimg is a divergence monitor and the snapshot criterion,
# never a reported number. When the lane ends, link the chosen snapshot as
# $OUT/stylegan2/best.pkl -- the path model_zoo.py's stylegan2-hands-* entries load.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-checkpoints/hands}
KIMG=${KIMG:-3000}
STEPS=${STEPS:-150000}
HOURS=${HOURS:-15}
LANES=${LANES:-"gpu0 gpu1"}
mkdir -p "$OUT" logs

for lane in $LANES; do
  case $lane in
    gpu0)
      (
        CUDA_VISIBLE_DEVICES=0 python vendor/stylegan3/train.py \
            --outdir="$PWD/$OUT/stylegan2" --cfg=stylegan2 --data="$PWD/data/hands128/train" \
            --gpus=1 --batch=32 --gamma=0.1 --mirror=1 --cbase=16384 \
            --kimg="$KIMG" --snap=100 --metrics=fid50k_full --workers=4 \
            > logs/train_hands_stylegan2.log 2>&1
        python experiments/train_diffusion.py --space latent --out "$OUT/ldm" --device cuda:0 \
            --steps "$STEPS" --hours "$HOURS" --save-every 10000 \
            > logs/train_hands_ldm.log 2>&1
      ) &
      ;;
    gpu1)
      python experiments/train_diffusion.py --space pixel --out "$OUT/ddpm" --device cuda:1 \
          --steps "$STEPS" --hours "$HOURS" --save-every 10000 \
          > logs/train_hands_ddpm.log 2>&1 &
      ;;
    *) echo "unknown lane $lane"; exit 1 ;;
  esac
done
wait
