#!/usr/bin/env bash
# Runs one rank of DeepSeek V4.1 Flash split across halo1 and halo2 over the
# USB4 RDMA link, in Gufo's container, and supervises it.
#
#   gufo-rank.sh 0   on halo2: serves HTTP on loopback; simple-ai-deepseek.service
#   gufo-rank.sh 1   on halo1: waits for rank 0, then runs its half of the model
#
# Both ranks must get the same model, options and files, or they refuse to pair.
# While rank 1 is paired it keeps halo1's GPU reserved and halo1 awake, so its
# runner can't load another model on top of the 107 GiB it holds.
set -euo pipefail

RANK=${1:?usage: gufo-rank.sh 0|1}
HERE=$(cd "$(dirname "$0")" && pwd)
IMAGE=${GUFO_IMAGE:-ghcr.io/gufo-org/toolboxes/gufo-runtime:0.44.0}
RANK0_PAIR=${GUFO_RANK0_PAIR:-192.168.1.103:29600}
HTTP_PORT=${GUFO_HTTP_PORT:-8732}
CONTEXT=${GUFO_CONTEXT:-262144}
SESSIONS=${GUFO_SESSIONS:-2}
MODELS=${GUFO_MODELS:-$HOME/gufo-models}
USB4=${GUFO_USB4:-$HOME/gufo-usb4}
PROVIDER=$USB4/rdma-core/build/lib/libusb4_rdma-rdmav65.so
NAME=simple-ai-deepseek-rank$RANK
# Folder under $MODELS: deepseek41-q2 is Unsloth's UD-Q2_K_XL as published;
# deepseek41-q2-uncensored is the same files with dealignai's edits patched in
# (see uncensored/README.md). Both ranks must use the same one.
VARIANT=${GUFO_VARIANT:-deepseek41-q2-uncensored}
M=/models/$VARIANT

for f in "$PROVIDER" "$USB4/tp.token" "$MODELS/$VARIANT/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf"; do
    [[ -r $f ]] || { echo "missing $f" >&2; exit 1; }
done
devices=()
for f in /dev/infiniband/uverbs* /dev/infiniband/rdma_cm; do
    [[ -e $f ]] && devices+=(--device "$f")
done
(( ${#devices[@]} > 2 )) || { echo "no USB4 RDMA devices; is thunderbolt_ibverbs loaded?" >&2; exit 1; }

if [[ $RANK == 0 ]]; then
    serve=(--host 127.0.0.1 --port "$HTTP_PORT")
    tp=(--tp-bind "$RANK0_PAIR")
else
    serve=()
    tp=(--tp-peer "$RANK0_PAIR")
fi

stop() {
    # A graceful stop lets the peer exit cleanly too.
    podman stop -t 120 "$NAME" >/dev/null 2>&1 || true
    podman rm -f "$NAME" >/dev/null 2>&1 || true
    [[ $RANK == 1 ]] && "$HERE/pair-reserve.sh" release http://127.0.0.1:8080
    return 0
}
trap 'stop; exit 143' TERM INT

podman rm -f "$NAME" >/dev/null 2>&1 || true
# SELinux labels are off for this container: it can't open the uverbs nodes
# otherwise. The image's rdma-core has no USB4 provider, so RDMAV_DRIVERS adds
# the one built by build-usb4-provider.sh.
podman run -d --name "$NAME" --network host \
    --userns=keep-id:uid=1000,gid=1000 --group-add keep-groups \
    --device /dev/kfd --device /dev/dri "${devices[@]}" \
    --security-opt label=disable --ulimit memlock=-1 \
    -v "$MODELS:/models:ro" -v "$USB4/tp.token:/run/tp.token:ro" \
    -v "$PROVIDER:/opt/usb4/libusb4_rdma-rdmav65.so:ro" \
    -e RDMAV_DRIVERS=/opt/usb4/libusb4_rdma \
    -v gufo-state:/home/gufo/.local/share/gufo \
    "$IMAGE" \
    gufo serve "${serve[@]}" llm \
    --model "$M/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf" \
    --context "$CONTEXT" --sessions "$SESSIONS" \
    --speculative dspark --dspark-model "$M/DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf" \
    --mmproj "$M/mmproj-BF16.gguf" \
    --tp-world-size 2 --tp-rank "$RANK" "${tp[@]}" \
    --tp-token-file /run/tp.token --tp-gid-index 1 >/dev/null

# The container logs to journald, so its output is already in this unit's journal.

running() {
    [[ $(podman inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null) == true ]]
}
while running; do
    if [[ $RANK == 0 ]]; then
        "$HERE/pair-reserve.sh" renew
    elif podman logs "$NAME" 2>&1 | grep -q 'event=tp_paired'; then
        "$HERE/pair-reserve.sh" renew http://127.0.0.1:8080
    fi
    sleep 30 &
    wait $! || true
done

status=$(podman inspect -f '{{.State.ExitCode}}' "$NAME" 2>/dev/null || echo 1)
stop
exit "$status"
