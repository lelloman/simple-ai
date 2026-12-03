#!/usr/bin/env bash
# Run on each vision runner host. Builds the environment used by
# simple-ai-vision-provider.py and downloads the default models, so the
# provider can start offline (the runner sets HF_HUB_OFFLINE=1):
#   <install_dir>/.venv                    Python 3.12 venv
#   ~/.cache/huggingface                   open_clip weights (SigLIP2 by default)
#   <install_dir>/insightface/models/<pack> InsightFace pack (buffalo_l by default)
# Safe to rerun. Usage:
#   setup-vision.sh [install_dir] [open_clip_model] [open_clip_pretrained] [insightface_pack]
#
# Licences: SigLIP2 weights are Apache-2.0. InsightFace's pretrained packs
# (buffalo_l, ...) are for non-commercial research use only.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
install_dir="${1:-$HOME/simple-ai-vision}"
clip_model="${2:-ViT-B-16-SigLIP2}"
clip_pretrained="${3:-webli}"
face_pack="${4:-buffalo_l}"

mkdir -p "$install_dir"
venv="$install_dir/.venv"
if [ ! -x "$venv/bin/python" ]; then
  python3.12 -m venv "$venv"
fi
"$venv/bin/pip" install --quiet --upgrade pip
"$venv/bin/pip" install --quiet -r "$script_dir/vision-requirements.txt"
# GPU face models: swap the CPU onnxruntime insightface depends on for the GPU
# build. Set VISION_CPU_ONLY=1 to keep the CPU build.
if [ -z "${VISION_CPU_ONLY:-}" ]; then
  "$venv/bin/pip" uninstall --quiet -y onnxruntime onnxruntime-gpu
  "$venv/bin/pip" install --quiet --no-deps onnxruntime-gpu==1.32.0
fi

HF_HUB_OFFLINE=0 "$venv/bin/python" - "$install_dir" "$clip_model" "$clip_pretrained" "$face_pack" <<'PY'
import sys
import numpy as np
import onnxruntime
import open_clip
import torch
from insightface.app import FaceAnalysis

install_dir, clip_model, clip_pretrained, face_pack = sys.argv[1:5]
open_clip.create_model_and_transforms(clip_model, pretrained=clip_pretrained)
open_clip.get_tokenizer(clip_model)
app = FaceAnalysis(name=face_pack, root=f"{install_dir}/insightface",
                   allowed_modules=["detection", "recognition"],
                   providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
app.get(np.zeros((64, 64, 3), dtype=np.uint8))
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "onnxruntime", onnxruntime.get_available_providers())
PY
echo "Vision environment ready: $install_dir"
echo "Runner model args for faces: --insightface-root $install_dir/insightface --insightface-pack $face_pack"
