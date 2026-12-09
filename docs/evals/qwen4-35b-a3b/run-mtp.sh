#!/bin/bash
# Runs each model alone on :18036 with identical llama.cpp flags, then chat_ab.py.
set -u
cd ~/qwen4-eval
IMG=ghcr.io/ggml-org/llama.cpp:server-vulkan
run() {  # name alias gguf
  local name=$1 alias=$2 gguf=$3
  echo "=== $name $(date -Is)"
  podman rm -f qwen4-eval-srv >/dev/null 2>&1
  local t0=$(date +%s)
  podman run -d --name qwen4-eval-srv --network host --device /dev/dri --group-add keep-groups \
    --security-opt label=disable -v ~/model-catalog:/mc:ro -v ~/qwen4-eval/models:/q4:ro -v ~/.cache/huggingface/hub:/home/lelloman/.cache/huggingface/hub:ro -v ~/flash-next/rocmfpx/drafts:/drafts:ro $IMG \
    -m "$gguf" --alias "$alias" --host 127.0.0.1 --port 18036 --device Vulkan0 -ngl 999 \
    -c 65536 -np 1 -fa on -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 -t 16 --jinja --metrics ${EXTRA:-} >/dev/null
  for i in $(seq 600); do curl -sf http://127.0.0.1:18036/health >/dev/null && break; sleep 1; done
  curl -sf http://127.0.0.1:18036/health >/dev/null || { echo "server never became healthy"; podman logs qwen4-eval-srv > "results/$name.server.log" 2>&1; return 1; }
  echo "load_seconds=$(( $(date +%s) - t0 ))"
  free -g | sed -n 2p
  python3 chat_ab.py --url http://127.0.0.1:18036 --model "$alias" --out "results/$name" --repeats 2 \
    || echo "chat_ab FAILED for $name"
  free -g | sed -n 2p
  podman logs qwen4-eval-srv > "results/$name.server.log" 2>&1
  podman rm -f qwen4-eval-srv >/dev/null
}
MTP="--spec-type draft-mtp --spec-draft-ngl all --spec-draft-device Vulkan0 -ctkd q4_0 -ctvd q4_0"
EXTRA="-md /q4/mtp-Qwen4-35B-A3B-Q4_0.gguf $MTP --spec-draft-n-max 3" run q4-mtp-n3 qwen4-35b-a3b /q4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
EXTRA="-md /q4/mtp-Qwen4-35B-A3B-Q4_0.gguf $MTP --spec-draft-n-max 7 --spec-draft-p-min 0.75" run q4-mtp-n7 qwen4-35b-a3b /q4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
EXTRA="-md /drafts/Qwen3.6-35B-A3B-MTP-q4_0.gguf $MTP --spec-draft-n-max 7 --spec-draft-p-min 0.75" run q36-mtp-n7 qwen3.6-35b-a3b /mc/Qwen3.6-35B-A3B-MXFP4_MOE.gguf
echo "ALL DONE $(date -Is)"
