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

Needs the epoch's files (-powv3model, -powv3corpus) and a built node. It
prints the seconds the template took, which is one forward pass over the
batch: the floor under the block interval.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLI = os.path.join(REPO, "src", "aperture-cli")
NODE = os.path.join(REPO, "src", "apertured")


def cli(datadir, *argv):
    return subprocess.run([CLI, "-datadir=" + datadir] + list(argv), capture_output=True, text=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datadir", default="/tmp/aperture-bench")
    ap.add_argument("--model", default="/home/lummy/models/RexZar/rexzar-final-q4km.apm")
    ap.add_argument("--corpus", default="/home/lummy/models/RexZar/corpus.bin")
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
    node = subprocess.Popen([NODE, "-datadir=" + args.datadir,
                             "-powv3model=" + args.model, "-powv3corpus=" + args.corpus,
                             "-connect=127.0.0.1:%d" % port,
                             "-listen=0", "-dnsseed=0", "-discover=0", "-daemon=0"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(180):
            if cli(args.datadir, "getblockcount").returncode == 0:
                break
            time.sleep(1)
        else:
            sys.exit("the node did not start")
        print("node up; timing one getblocktemplate (one forward pass)", flush=True)
        start = time.time()
        while True:
            if time.time() - start > args.timeout:
                sys.exit("no template within %d seconds" % args.timeout)
            while not held:
                time.sleep(0.1)
            result = cli(args.datadir, "getblocktemplate", '{"rules":["segwit"]}')
            if result.returncode == 0:
                break
            if "not connected" not in result.stderr:
                sys.exit("getblocktemplate failed: " + result.stderr)
            time.sleep(1)
        seconds = time.time() - start
        template = json.loads(result.stdout)
        print("seconds: %.1f" % seconds)
        print("height: %d, transactions: %d" % (template["height"], len(template["transactions"])))
    finally:
        node.terminate()
        node.wait()


if __name__ == "__main__":
    main()
