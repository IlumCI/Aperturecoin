#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The research market's command line: every role of a round, against a node.

The market has four roles, and each has its commands here:

    evaluator   register    bond SCIENCE and declare the hardware classes
    proposer    commit      commit a round's plan (the inputs' commitment)
                settle      post a settlement, with the committee's signatures
                dispute     dispute a settlement, with a bond
                resolve     post the re-sampled committee's resolution
    anyone      state       read the registry at the tip

A command builds the marker transaction, has the node's wallet fund and sign
it, and broadcasts it - so the node needs a wallet, and the markers are the
ones the chain's rules parse.

The connection is the node's RPC. For a cookie-authenticated node:

    aperture_market.py --datadir ~/.aperture state
    aperture_market.py --url http://127.0.0.1:19543 --cookie <path> register ...

The signatures a settlement needs are made by the committee's members, off
line, and passed in as hex: this tool never holds an evaluator's key.
"""

import argparse
import base64
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_sdk import round as R  # noqa: E402
from aperture_sdk import tx as T  # noqa: E402
from aperture_sdk import evaluator as E  # noqa: E402


class Rpc:
    def __init__(self, url, user=None, password=None, cookie=None):
        self.url = url
        if cookie:
            with open(cookie, encoding="utf-8") as f:
                user, password = f.read().strip().split(":")
        self.user = user
        self.password = password
        self.seq = 0

    def __call__(self, method, *params):
        self.seq += 1
        body = json.dumps({"jsonrpc": "1.0", "id": self.seq, "method": method, "params": list(params)}).encode()
        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        if self.user is not None:
            auth = base64.b64encode(("%s:%s" % (self.user, self.password)).encode()).decode()
            request.add_header("Authorization", "Basic " + auth)
        with urllib.request.urlopen(request) as response:
            answer = json.loads(response.read())
        if answer.get("error"):
            raise RuntimeError("%s: %s" % (method, answer["error"].get("message", answer["error"])))
        return answer["result"]


def send_marker(rpc, tx_out, patch):
    """Fund a transaction with a placeholder output, patch it, sign it, send it.

    `tx_out` is the output list of the base transaction, with a placeholder
    `OP_RETURN` where the marker goes. `patch(tx)` edits the funded transaction
    (the marker's script, or a bond's index), and returns nothing.
    """
    base = T.Tx()
    base.vout = tx_out
    funded = rpc("fundrawtransaction", T.serialize(base).hex())
    tx = T.parse(bytes.fromhex(funded["hex"]))
    patch(tx)
    signed = rpc("signrawtransactionwithwallet", T.serialize(tx).hex())
    if not signed.get("complete"):
        raise RuntimeError("the wallet could not sign: %s" % signed)
    return rpc("sendrawtransaction", signed["hex"])


def placeholder_index(tx):
    """The index of the placeholder: a zero-valued OP_RETURN with no data."""
    for i, (value, script) in enumerate(tx.vout):
        if value == 0 and script == b"\x6a":
            return i
    raise RuntimeError("no placeholder output")


def cmd_state(rpc, args):
    state = rpc("getresearchstate")
    if args.family is not None:
        state["families"] = [f for f in state["families"] if f["family"] == args.family]
    print(json.dumps(state, indent=1, sort_keys=True))


def cmd_register(rpc, args):
    key = bytes.fromhex(args.key)
    owner = bytes.fromhex(rpc("getaddressinfo", args.owner)["scriptPubKey"])

    def patch(tx):
        bond_vout = next(i for i, (value, script) in enumerate(tx.vout)
                         if value == args.bond and script == E.bond_script())
        tx.vout[placeholder_index(tx)][1] = bytes(R.evaluator_registration_script(key, args.classes, bond_vout, owner))

    txid = send_marker(rpc, [[0, b"\x6a"], [args.bond, E.bond_script()]], patch)
    print("registered in %s" % txid)


def cmd_commit(rpc, args):
    commit = R.RoundCommit(args.round, bytes.fromhex(args.inputs))

    def patch(tx):
        tx.vout[placeholder_index(tx)][1] = commit.marker_script()

    print("committed in %s" % send_marker(rpc, [[0, b"\x6a"]], patch))


def _attestation(args):
    return R.Attestation(args.round, bytes.fromhex(args.result), args.score, bytes.fromhex(args.heldout),
                        seed=bytes.fromhex(args.seed),
                        submitter_hash=E.script_hash(bytes.fromhex(args.submitter_script)),
                        committee_hash=E.script_hash(bytes.fromhex(args.committee_script)))


def cmd_settle(rpc, args):
    att = _attestation(args)
    sigs = [bytes.fromhex(x) for x in args.sig]
    marker = R.settlement_script(args.family, att, sigs, bytes.fromhex(args.submitter_script),
                                bytes.fromhex(args.committee_script))

    def patch(tx):
        tx.vout[placeholder_index(tx)][1] = marker

    print("settled in %s" % send_marker(rpc, [[0, b"\x6a"]], patch))


def cmd_dispute(rpc, args):
    def patch(tx):
        bond_vout = next(i for i, (value, script) in enumerate(tx.vout)
                         if value == args.bond and script == E.bond_script())
        tx.vout[placeholder_index(tx)][1] = R.make_dispute_script(args.round, bond_vout)

    print("disputed in %s" % send_marker(rpc, [[0, b"\x6a"], [args.bond, E.bond_script()]], patch))


def cmd_resolve(rpc, args):
    att = _attestation(args)
    marker = R.make_resolution_script(args.round, att, [bytes.fromhex(x) for x in args.sig])

    def patch(tx):
        tx.vout[placeholder_index(tx)][1] = marker

    print("resolved in %s" % send_marker(rpc, [[0, b"\x6a"]], patch))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:19543", help="the node's RPC URL (regtest's port by default)")
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--cookie", help="the node's RPC cookie file (the user and password are read from it)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("state", help="the registry at the tip")
    s.add_argument("--family", type=int)
    s.set_defaults(fn=cmd_state)

    s = sub.add_parser("register", help="register an evaluator with a bond")
    s.add_argument("--key", required=True, help="the evaluator's x-only public key, hex")
    s.add_argument("--classes", type=int, default=0, help="the hardware classes declared, one bit each")
    s.add_argument("--bond", type=int, required=True, help="the bond's value, in satoshis")
    s.add_argument("--owner", required=True, help="the address the bond returns to")
    s.set_defaults(fn=cmd_register)

    s = sub.add_parser("commit", help="commit a round's plan")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--inputs", required=True, help="the inputs' commitment, 32 bytes hex")
    s.set_defaults(fn=cmd_commit)

    for name, fn, help_text in (("settle", cmd_settle, "post a settlement"), ("resolve", cmd_resolve, "post a resolution")):
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--round", type=int, required=True)
        s.add_argument("--result", required=True, help="the result's root, 32 bytes hex")
        s.add_argument("--score", type=int, required=True, help="the measured score, Q16")
        s.add_argument("--heldout", required=True, help="the held-out set's root, 32 bytes hex")
        s.add_argument("--seed", required=True, help="the round's seed, 32 bytes hex")
        s.add_argument("--submitter-script", required=True, help="the submitter's payout script, hex")
        s.add_argument("--committee-script", required=True, help="the committee's payout script, hex")
        s.add_argument("--sig", action="append", default=[], help="a committee signature, hex (repeat)")
        if name == "settle":
            s.add_argument("--family", type=int, default=0)
        s.set_defaults(fn=fn)

    s = sub.add_parser("dispute", help="dispute a settlement, with a bond")
    s.add_argument("--round", type=int, required=True)
    s.add_argument("--bond", type=int, required=True, help="the dispute's bond, in satoshis")
    s.set_defaults(fn=cmd_dispute)

    args = ap.parse_args()
    rpc = Rpc(args.url, args.user, args.password, args.cookie)
    args.fn(rpc, args)


if __name__ == "__main__":
    main()
