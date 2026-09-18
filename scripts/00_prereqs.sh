#!/usr/bin/env bash
# STAGE 00 -- third-party artifacts nothing in this repo produces.
#
#   ./scripts/00_prereqs.sh
#
# Needed by: 06_celeba_zoo.sh (which evaluates the released CelebA-HQ StyleGAN2)
# and 07_hands_train.sh (which trains with NVlabs' train.py).
#
# TWO artifacts, because a StyleGAN pickle is not self-contained: it stores the
# network as code references into `torch_utils` and `training`, so unpickling it
# needs NVlabs/stylegan3 on the path. stylegan3 is the maintained descendant of
# stylegan2-ada-pytorch and its `legacy.py` loads StyleGAN2 pickles unchanged.
#
# The checkpoint is the CelebA-HQ 256x256 StyleGAN2 released by NVIDIA. The zoo
# evaluates it at two truncations, as its own calibration bar.
#
# It also needs `ninja`: the generator's bias_act and upfirdn2d ops are compiled
# on first use, and unlike stylegan2-ada-pytorch, stylegan3 raises rather than
# falling back to its reference implementations when the compiler is missing.
source "$(dirname "$0")/_lib.sh"

SG3=${SG3:-vendor/stylegan3}
# PINNED. An unpinned `clone --depth 1` takes whatever NVlabs HEAD is on the day,
# and this repo does not merely import stylegan3 -- it UNPICKLES through it. A
# StyleGAN2 .pkl stores the network as code references into `torch_utils` and
# `training`, so a change upstream to either is a change to what our checkpoints
# deserialise into. This is the commit every reported number was produced with.
SG3_COMMIT=${SG3_COMMIT:-c233a919a6faee6e36a316ddd4eddababad1adf9}
CKPT_DIR=${CKPT_DIR:-checkpoints/stylegan2}
PKL=stylegan2-celebahq-256x256.pkl
URL=https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/$PKL

banner "STAGE 00  prerequisites"

python -c "import ninja" 2>/dev/null || pip install ninja

if have "$SG3/legacy.py"; then
    skip "NVlabs/stylegan3 clone ($(git -C "$SG3" rev-parse --short HEAD 2>/dev/null || echo '?'))"
else
    mkdir -p "$(dirname "$SG3")"
    rm -rf "$SG3"
    # A full clone, not --depth 1: the repo is small and a shallow clone cannot
    # check out an arbitrary commit.
    git clone https://github.com/NVlabs/stylegan3 "$SG3" || fail "cloning stylegan3"
    git -C "$SG3" checkout --quiet "$SG3_COMMIT" \
        || fail "checking out stylegan3 $SG3_COMMIT"
fi
AT=$(git -C "$SG3" rev-parse HEAD 2>/dev/null || echo "")
[ "$AT" = "$SG3_COMMIT" ] || log "WARNING: $SG3 is at ${AT:-unknown}, not the pinned $SG3_COMMIT"

mkdir -p "$CKPT_DIR"
if have "$CKPT_DIR/$PKL"; then
    skip "StyleGAN2 checkpoint ($(du -h "$CKPT_DIR/$PKL" | cut -f1))"
else
    curl -L --retry 3 --fail -o "$CKPT_DIR/$PKL" "$URL" || fail "downloading $PKL"
fi

# Load it once HERE rather than discovering a broken download inside a two-GPU
# run. This also pays the one-time CUDA plugin compile (~30 s) up front.
log "loading the generator once, to verify the download and compile the CUDA ops"
python - "$SG3" "$CKPT_DIR/$PKL" <<'PY' || fail "the checkpoint did not load"
import sys
sys.path.insert(0, sys.argv[1])
import torch, dnnlib, legacy
with dnnlib.util.open_url(sys.argv[2]) as f:
    G = legacy.load_network_pkl(f)['G_ema'].to('cuda:0').eval()
with torch.no_grad():
    img = G(torch.randn(2, G.z_dim, device='cuda:0'), None, truncation_psi=0.7,
            noise_mode='const')
print(f"[ok] {G.img_resolution}px, z_dim={G.z_dim}, c_dim={G.c_dim}, "
      f"sample {tuple(img.shape)} in [{img.min():.2f}, {img.max():.2f}]")
PY

produced "$SG3" "$CKPT_DIR/$PKL"
summary
