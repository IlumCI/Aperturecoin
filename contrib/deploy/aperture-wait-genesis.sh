#!/bin/bash
# Wait until the mainnet genesis time (2026-12-25 00:00 UTC).
#
# CMainParams sets the genesis nTime to 1798156800. A node started before
# that rejects the genesis block as "from the future" (src/init.cpp) and
# exits. This script is run as ExecStartPre so the unit waits instead of
# restart-looping (and wearing the SD card).
GENESIS=1798156800
while [ "$(date +%s)" -lt "$GENESIS" ]; do
    sleep 60
done
