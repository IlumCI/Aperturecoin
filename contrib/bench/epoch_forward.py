#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Time one epoch forward pass: the cost of a block attempt on this machine.

`getblocktemplate` assembles a block, and on this chain that means running
the epoch model's forward pass over the height's batch - the dominant cost
of mining, on every miner and every node. It refuses on mainnet unless the
node has a peer, so this harness gives it one: a local socket that accepts
the connection and holds it. Nothing is exchanged - the node only asks that
a connection exists - and the node's retry loop keeps one open.

    python3 contrib/bench/epoch_forward.py --datadir /tmp/aperture-bench

Needs the epoch's files (-powv3model, -powv3corpus) and a built node.

The RPC is called directly, not through aperture-cli, because a client's own
timeout would give up before a slow forward returns.

Before the genesis birthday, the node's clock has to be moved past it:

    --mocktime 1798243200    # 2026-12-26 00:00 UTC
"""

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
NODE = os.path.join(REPO, "src", "apertured")
RPC_PORT = 9432


def rpc(datadir, method, params, timeout):
    """One JSON-RPC call, with the node's cookie, and no client-side give-up."""
    # The cookie sits in the datadir, or under the chain's subdirectory.
    for candidate in (os.path.join(datadir, ".cookie"), os.path.join(datadir, "regtest", ".cookie")):
        if os.path.exists(candidate):
            break
    else:
        raise FileNotFoundError("no RPC cookie in %s yet" % datadir)
    with open(candidate, encoding="utf-8") as f:
        cookie = f.read().strip()
    body = json.dumps({"jsonrpc": "1.0", "id": 1, "method": method, "params": params}).encode()
    request = urllib.request.Request("http://127.0.0.1:%d" % RPC_PORT, body,
                                     {"Content-Type": "application/json"})
    request.add_header("Authorization", "Basic " + base64.b64encode(cookie.encode()).decode())
    with urllib.request.urlopen(request, timeout=timeout) as response:
        answer = json.loads(response.read())
    if answer.get("error"):
        raise RuntimeError("%s: %s" % (method, answer["error"].get("message", answer["error"])))
    return answer["result"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datadir", default="/tmp/aperture-bench")
    ap.add_argument("--model", default="/home/lummy/models/RexZar/rexzar-final-q4km.apm")
    ap.add_argument("--corpus", default="/home/lummy/models/RexZar/corpus.bin")
    ap.add_argument("--mocktime", type=int, default=0, help="the node's clock, if the genesis is in the future")
    ap.add_argument("--timeout", type=int, default=3600, help="the most seconds to wait for the template")
    args = ap.parse_args()

    # The peer the node is allowed to see: accept and hold.
    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    port = server.getsockname()[1]
    held = []

    def hold():
        while True:
            connection, _ = server.accept()
            held.append(connection)

    threading.Thread(target=hold, daemon=True).start()

    os.makedirs(args.datadir, exist_ok=True)
    command = [NODE, "-datadir=" + args.datadir,
               "-powv3model=" + args.model, "-powv3corpus=" + args.corpus,
               "-connect=127.0.0.1:%d" % port,
               "-listen=0", "-dnsseed=0", "-discover=0", "-daemon=0"]
    if args.mocktime:
        command.append("-mocktime=%d" % args.mocktime)
    node = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            try:
                rpc(args.datadir, "getblockcount", [], timeout=2)
                break
            except (OSError, RuntimeError):
                time.sleep(1)
        else:
            sys.exit("the node did not start")
        print("node up; timing one getblocktemplate (one forward pass)", flush=True)
        while not held:
            time.sleep(0.1)
        start = time.time()
        template = rpc(args.datadir, "getblocktemplate", [{"rules": ["segwit"]}], timeout=args.timeout)
        print("seconds: %.1f" % (time.time() - start))
        print("height: %d, transactions: %d" % (template["height"], len(template["transactions"])))
    finally:
        if node.poll() is None:
            node.terminate()
        code = node.wait()
        if code != 0:
            print("the node exited with %d" % code, flush=True)


if __name__ == "__main__":
    main()
