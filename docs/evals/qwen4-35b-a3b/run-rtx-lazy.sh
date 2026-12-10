#!/bin/bash
# RTX: Qwen4 with the n-gram table read lazily from NVMe, plus smoke tests of the
# new llama.cpp binary on the other llama_cpp models. Runner stopped; trap restarts it.
set -u
cd ~/qwen4-eval
BIN=~/llama.cpp-qwen4/build/bin/llama-server
echo "=== stopping runner $(date -Is)"
systemctl --user stop simple-ai-runner
trap 'pkill -f "llama-server.*18036"; sleep 3; systemctl --user start simple-ai-runner; echo "runner restarted: $(systemctl --user is-active simple-ai-runner) $(date -Is)"' EXIT
for i in $(seq 60); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$used" -lt 600 ] && break; sleep 2; done
serve() {  # name args...
  local name=$1; shift
  echo "=== $name $(date -Is)"
  $BIN --host 127.0.0.1 --port 18036 "$@" > "results/$name.server.log" 2>&1 &
  local pid=$! t0=$(date +%s)
  for i in $(seq 900); do curl -sf http://127.0.0.1:18036/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  curl -sf http://127.0.0.1:18036/health >/dev/null || { echo "server never became healthy"; tail -5 "results/$name.server.log"; return 1; }
  echo "load_seconds=$(( $(date +%s) - t0 )) vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
}
mem() { echo "llama-server RSS_MiB=$(( $(ps -o rss= -p $(pgrep -f 'llama-server.*18036' | head -1)) / 1024 )) $(free -m | awk 'NR==2{print "used_MiB="$3" available_MiB="$7}')"; }
stop() { kill $(pgrep -f "llama-server.*18036") 2>/dev/null; sleep 5; }
Q4=~/qwen4-models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
serve rtx-q4-lazy -m $Q4 --alias qwen4-35b-a3b -ngl 99 -c 131072 -t 8 -np 1 -b 512 -ub 512 --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 --fit off --no-context-shift --jinja --moe-cache-mib 0 \
  --load-mode mmap --lazy-mode on --override-tensor 'per_layer_token_embd.*=CPU' \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 0 --spec-draft-p-min 0.0 --spec-draft-p-split 0.10 --spec-draft-ngl 99 \
  && mem && python3 chat_ab.py --url http://127.0.0.1:18036 --model qwen4-35b-a3b --out results/rtx-q4-lazy --repeats 2 && mem
echo "peak vram_mib=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; stop
# Smoke tests: the other llama_cpp models with the new binary and production-like flags.
serve smoke-cyber -m ~/simple-ai-fast-models/Qwen3.8-27B-Uncensored-Cyber-Q4_K_M.gguf -ngl 99 -c 32768 \
  --reasoning off --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  && curl -sf http://127.0.0.1:18036/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"messages":[{"role":"user","content":"Reply with exactly: BLUE HERON 913."}],"max_tokens":20,"temperature":0}' \
     | python3 -c "import json,sys; d=json.load(sys.stdin); print('cyber reply:', repr(d['choices'][0]['message']['content']), d['timings']['predicted_per_second'])"
stop
serve smoke-embed -m ~/simple-ai-fast-models/Qwen3-Embedding-8B-Q4_K_M.gguf -ngl 99 -c 8192 --embedding --flash-attn on \
  && curl -sf http://127.0.0.1:18036/v1/embeddings -H 'Content-Type: application/json' -d '{"input":["hello world","ciao mondo"]}' \
     | python3 -c "import json,sys,math; d=json.load(sys.stdin)['data']; a,b=d[0]['embedding'],d[1]['embedding']; print('embed dims', len(a), 'cos', round(sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b)),3))"
stop
echo "ALL DONE $(date -Is)"
