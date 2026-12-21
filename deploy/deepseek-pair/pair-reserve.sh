#!/usr/bin/env bash
# Holds halo1's GPU for the DeepSeek pair through halo1's runner, and keeps
# halo1 awake through idle-manager.
#
#   pair-reserve.sh acquire [runner-url]  wake halo1, then reserve its GPU; returns
#                                         once halo1's own models are stopped
#   pair-reserve.sh renew   [runner-url]  renew the reservation and keep halo1 awake
#   pair-reserve.sh release [runner-url]  give the GPU back to halo1's runner
#   pair-reserve.sh holder  [runner-url]  print the current holder, or nothing
#
# runner-url defaults to halo1's runner on the LAN; rank 1 passes its local one.
# The holder is deepseek-pair:<model folder> (PAIR_HOLDER, set by the units),
# which tells rank 1 what to load.
# The token is the runner's [reservations] token, in a file readable only by
# the user.
set -euo pipefail

ACTION=${1:?usage: pair-reserve.sh acquire|renew|release|holder [runner-url]}
RUNNER=${2:-${PAIR_PEER_RUNNER:-http://192.168.1.102:8080}}
IDLE_MANAGER=${IDLE_MANAGER:-http://192.168.1.101:8090}
NODE=${PAIR_PEER_NODE:-strix-halo-01}
GROUP=${PAIR_RESOURCE_GROUP:-gpu:0}
HOLDER=${PAIR_HOLDER:-deepseek-pair}
TTL=${PAIR_RESERVATION_TTL_SECS:-180}
TOKEN_FILE=${PAIR_TOKEN_FILE:-$HOME/.config/simple-ai/reservation.token}

token() {
    [[ -r $TOKEN_FILE ]] || { echo "missing $TOKEN_FILE" >&2; exit 1; }
    tr -d '[:space:]' <"$TOKEN_FILE"
}

keepalive() {
    curl -s -m 5 -o /dev/null -X POST "$IDLE_MANAGER/nodes/$NODE/keepalive" || true
}

# PUT blocks until the runner has finished halo1's in-flight work.
reserve() {
    local max_time=$1
    curl -sS -f -m "$max_time" -X PUT "$RUNNER/resource-reservations/$GROUP" \
        -H "Authorization: Bearer $(token)" -H 'Content-Type: application/json' \
        -d "{\"holder\":\"$HOLDER\",\"ttl_secs\":$TTL}" -o /dev/null
}

case $ACTION in
acquire)
    curl -s -m 5 -o /dev/null -X POST "$IDLE_MANAGER/nodes/$NODE/wake" || true
    for _ in $(seq 1 60); do
        curl -s -f -m 3 -o /dev/null "$RUNNER/health" && break
        keepalive
        sleep 5
    done
    keepalive
    # The previous variant's reservation can outlive it by a renewal, up to
    # its TTL; keep trying past that.
    deadline=$((SECONDS + TTL + 60))
    until reserve 900; do
        (( SECONDS < deadline )) || { echo "could not reserve $GROUP on $RUNNER" >&2; exit 1; }
        keepalive
        sleep 5
    done
    echo "reserved $GROUP on $RUNNER for $HOLDER"
    ;;
renew)
    keepalive
    reserve 30 || echo "renewing the reservation on $RUNNER failed" >&2
    ;;
release)
    curl -s -m 10 -o /dev/null -X DELETE \
        "$RUNNER/resource-reservations/$GROUP?holder=$HOLDER" \
        -H "Authorization: Bearer $(token)" || true
    ;;
holder)
    # Fails, printing nothing, while the runner is unreachable.
    body=$(curl -s -f -m 5 "$RUNNER/resource-reservations/$GROUP" -H "Authorization: Bearer $(token)")
    python3 -I -c 'import json, sys; print(json.loads(sys.argv[1]).get("holder") or "")' "$body"
    ;;
*)
    echo "unknown action $ACTION" >&2
    exit 2
    ;;
esac
