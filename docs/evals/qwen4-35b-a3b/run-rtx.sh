#!/bin/bash
# RTX 3090: production Qwen3.6 baseline vs Qwen4 UD-IQ4_XS (blonestar "agent" profile).
# Stops simple-ai-runner for the duration; the trap always restarts it.
set -u
cd ~/qwen4-eval
until grep -q DONE ~/qwen4-models/download.log; do grep -q "curl:" ~/qwen4-models/download.log && { echo "download failed"; exit 1; }; sleep 10; done
echo "=== stopping runner $(date -Is)"
systemctl --user stop simple-ai-runner
trap 'pkill -f "llama-server.*18036"; sleep 3; systemctl --user start simple-ai-runner; echo "runner restarted: $(systemctl --user is-active simple-ai-runner) $(date -Is)"' EXIT
for i in $(seq 60); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 600 ] && break; sleep 2; done
echo "gpu used after stop: ${used} MiB"
serve() {  # name binary args...
  local name=$1 bin=$2; shift 2
  echo "=== $name $(date -Is)"
  "$bin" --host 127.0.0.1 --port 18036 "$@" > "results/$name.server.log" 2>&1 &
  local pid=$! t0=$(date +%s)
  for i in $(seq 900); do curl -sf http://127.0.0.1:18036/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  curl -sf http://127.0.0.1:18036/health >/dev/null || { echo "server never became healthy"; return 1; }
  echo "load_seconds=$(( $(date +%s) - t0 )) vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; free -g | sed -n 2p
}
stop() { kill $(pgrep -f "llama-server.*18036") 2>/dev/null; sleep 5; }
mkdir -p results quality
serve rtx-q36 ~/llama.cpp/build/bin/llama-server -m ~/models/Qwen3.6-35B-A3B-MXFP4_MOE.gguf --alias qwen3.6-35b-a3b \
  -ngl 99 -c 131072 -np 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --reasoning off --jinja \
  && python3 chat_ab.py --url http://127.0.0.1:18036 --model qwen3.6-35b-a3b --out results/rtx-q36 --repeats 2
echo "peak vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; stop
Q4=~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
serve rtx-q4 ~/llama.cpp-qwen4/build/bin/llama-server -m $Q4 --alias qwen4-35b-a3b -ngl 99 -c 131072 -t 8 -np 1 \
  -b 512 -ub 512 --flash-attn on --cache-type-k q4_0 --cache-type-v q4_0 --fit off --no-context-shift --jinja \
  --moe-cache-mib 0 --lazy-mode off --load-mode none --override-tensor 'per_layer_token_embd.*=CPU' \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0.0 --spec-draft-p-split 0.10 --spec-draft-ngl 99 \
  && python3 chat_ab.py --url http://127.0.0.1:18036 --model qwen4-35b-a3b --out results/rtx-q4 --repeats 2 \
  && python3 quality_eval.py run --url http://127.0.0.1:18036 --model qwen4-35b-a3b --out quality/rtx-q4 --samples 1 > quality/rtx-q4.progress.log 2>&1
echo "peak vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; free -g | sed -n 2p; stop
echo "ALL DONE $(date -Is)"
