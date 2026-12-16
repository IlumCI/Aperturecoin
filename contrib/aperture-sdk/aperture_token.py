#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The token launch command line: genesis, mint, distribute, info.

The wallet's token RPCs create a category and move tokens that exist; this
tool adds the two steps they lack - minting new supply from the minting NFT,
and paying many recipients in one transaction - through aperture_sdk.token,
against a node's RPC:

    aperture_token.py --cookie ~/.aperture/regtest/.cookie \
        genesis --address <addr> --nft-capability minting
    aperture_token.py ... mint --category <cat> --address <addr> --amount 1000000
    aperture_token.py ... distribute --category <cat> --to <addr>:100 --to <addr>:50
    aperture_token.py ... info --category <cat>

The node needs a wallet, and the launch is the flow in doc/token-launch.md:
genesis creates the category and the minting NFT, mint spends the minting NFT
to create supply (and returns it, so it can mint again), distribute pays the
holders. A recipients file holds one "address amount [nft commitment]" per
line, # starting a comment - an airdrop list.
"""

import argparse
import base64
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_sdk import token as TK  # noqa: E402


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


def _nft(args):
    if args.nft_capability is None:
        if args.nft_commitment:
            raise SystemExit("--nft-commitment needs --nft-capability")
        return None
    return TK.NFT(args.nft_capability, bytes.fromhex(args.nft_commitment))


def _recipient(spec):
    """'ADDRESS:AMOUNT[:COMMITMENT]' or 'ADDRESS AMOUNT [COMMITMENT]'."""
    parts = spec.replace(",", " ").split()
    if len(parts) == 1:
        parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise SystemExit("a recipient is ADDRESS:AMOUNT[:NFT_COMMITMENT] or ADDRESS AMOUNT [NFT_COMMITMENT]: %r" % spec)
    return (parts[0], int(parts[1]), parts[2] if len(parts) == 3 else None)


def _recipients(args):
    recipients = [_recipient(spec) for spec in args.to]
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    recipients.append(_recipient(line))
    if not recipients:
        raise SystemExit("no recipients: give --to or --file")
    return recipients


def cmd_genesis(rpc, args):
    print(json.dumps(TK.genesis(rpc, args.address, args.amount, _nft(args)), indent=1, sort_keys=True))


def cmd_mint(rpc, args):
    txid = TK.mint(rpc, args.category, args.address, args.amount, _nft(args), args.change,
                   args.minting_commitment, args.value)
    print("minted in %s" % txid)


def cmd_distribute(rpc, args):
    for txid in TK.distribute(rpc, args.category, _recipients(args), args.change, args.value, args.batch_size):
        print("sent in %s" % txid)


def cmd_info(rpc, args):
    data = rpc("listtokens")
    if args.category:
        data["balances"] = {k: v for k, v in data["balances"].items() if k == args.category}
        data["outputs"] = [o for o in data["outputs"] if o["tokenData"]["category"] == args.category]
    print(json.dumps(data, indent=1, sort_keys=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:19543", help="the node's RPC URL (regtest's port by default)")
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--cookie", help="the node's RPC cookie file (the user and password are read from it)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("genesis", help="create a category (and optionally its minting NFT)")
    s.add_argument("--address", required=True, help="recipient of the new tokens")
    s.add_argument("--amount", type=int, default=0, help="the initial fungible supply")
    s.add_argument("--nft-capability", choices=TK.CAPABILITIES)
    s.add_argument("--nft-commitment", default="", help="the NFT's commitment, hex")
    s.set_defaults(fn=cmd_genesis)

    s = sub.add_parser("mint", help="create supply or an NFT from the wallet's minting NFT")
    s.add_argument("--category", required=True)
    s.add_argument("--address", required=True, help="recipient of the minted tokens")
    s.add_argument("--amount", type=int, default=0, help="the fungible amount to mint")
    s.add_argument("--nft-capability", choices=TK.CAPABILITIES)
    s.add_argument("--nft-commitment", default="", help="the minted NFT's commitment, hex")
    s.add_argument("--minting-commitment", help="which minting NFT to spend, by commitment")
    s.add_argument("--change", help="where the minting NFT returns (default: a new change address)")
    s.add_argument("--value", default=TK.TOKEN_VALUE, help="SCIENCE carried by each token output")
    s.set_defaults(fn=cmd_mint)

    s = sub.add_parser("distribute", help="pay many recipients, in batches")
    s.add_argument("--category", required=True)
    s.add_argument("--to", action="append", default=[], help="ADDRESS:AMOUNT[:NFT_COMMITMENT] (repeat)")
    s.add_argument("--file", help="recipients file: 'address amount [nft commitment]' per line")
    s.add_argument("--change", help="where the token change returns (default: a new change address)")
    s.add_argument("--batch-size", type=int, default=100, help="recipients per transaction")
    s.add_argument("--value", default=TK.TOKEN_VALUE, help="SCIENCE carried by each token output")
    s.set_defaults(fn=cmd_distribute)

    s = sub.add_parser("info", help="the wallet's token balances and outputs")
    s.add_argument("--category", help="only this category")
    s.set_defaults(fn=cmd_info)

    args = ap.parse_args()
    rpc = Rpc(args.url, args.user, args.password, args.cookie)
    args.fn(rpc, args)


if __name__ == "__main__":
    main()
