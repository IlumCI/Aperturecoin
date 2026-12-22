#!/bin/bash
# Wait until the mainnet genesis time (2026-12-25 00:00 UTC / 1798156800).
#
# CMainParams sets the genesis nTime to 1798156800. A node started before
# that rejects the genesis block as "from the future" (src/init.cpp) and
# exits. This script is run as ExecStartPre so the unit waits instead of
# restart-looping (and wearing the SD card). Near the deadline it polls every
# second so the node starts promptly when genesis becomes valid.
GENESIS=1798156800
echo "aperture-wait-genesis: now $(date -u +%FT%TZ) (epoch $(date +%s)); waiting for $GENESIS ($(date -u -d "@$GENESIS" +%FT%TZ))"
while :; do
    now=$(date +%s)
    if [ "$now" -ge "$GENESIS" ]; then
        break
    fi
    remaining=$((GENESIS - now))
    if [ "$remaining" -gt 300 ]; then
        sleep 60
    elif [ "$remaining" -gt 60 ]; then
        sleep 10
    else
        sleep 1
    fi
done
echo "aperture-wait-genesis: genesis time reached at $(date -u +%FT%TZ); starting node"
