#!/usr/bin/env bash
# Fetch the generator this section evaluates. Run ONCE; both artifacts are
# gitignored and neither is produced by anything in this repo.
#
#   ./scripts/get_stylegan2.sh
#
# TWO artifacts, because a StyleGAN pickle is not self-contained: it stores the
# network as code references into `torch_utils` and `training`, so unpickling it
# needs NVlabs/stylegan3 on the path. stylegan3 is the maintained descendant of
# stylegan2-ada-pytorch and its `legacy.py` loads StyleGAN2 pickles unchanged.
#
# The checkpoint is the CelebA-HQ 256x256 StyleGAN2 released by NVIDIA -- one
# checkpoint, one latent prior, one sampler, so the only thing the experiment
# varies is truncation.
#
# It also needs `ninja`: the generator's bias_act and upfirdn2d ops are compiled
# on first use, and unlike stylegan2-ada-pytorch, stylegan3 raises rather than
# falling back to its reference implementations when the compiler is missing.
set -eu
cd "$(dirname "$0")/.."

SG3=${SG3:-vendor/stylegan3}
CKPT_DIR=${CKPT_DIR:-checkpoints/stylegan2}
PKL=stylegan2-celebahq-256x256.pkl
URL=https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/$PKL

python -c "import ninja" 2>/dev/null || pip install ninja

if [ -d "$SG3" ]; then
  echo "[get] $SG3 already present"
else
  mkdir -p "$(dirname "$SG3")"
  git clone --depth 1 https://github.com/NVlabs/stylegan3 "$SG3"
fi

mkdir -p "$CKPT_DIR"
if [ -s "$CKPT_DIR/$PKL" ]; then
  echo "[get] $CKPT_DIR/$PKL already present ($(du -h "$CKPT_DIR/$PKL" | cut -f1))"
else
  curl -L --retry 3 --fail -o "$CKPT_DIR/$PKL" "$URL"
fi

# Load it once here rather than discovering a broken download inside a two-GPU
# run. This also pays the one-time CUDA plugin compile (~30 s) up front.
python - "$SG3" "$CKPT_DIR/$PKL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import torch, dnnlib, legacy
with dnnlib.util.open_url(sys.argv[2]) as f:
    G = legacy.load_network_pkl(f)['G_ema'].to('cuda:0').eval()
with torch.no_grad():
    img = G(torch.randn(2, G.z_dim, device='cuda:0'), None, truncation_psi=0.7,
            noise_mode='const')
print(f"[get] OK: {G.img_resolution}px, z_dim={G.z_dim}, c_dim={G.c_dim}, "
      f"sample {tuple(img.shape)} in [{img.min():.2f}, {img.max():.2f}]")
PY
