#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The token half of a cross-chain swap, against an EVM node.

aperture_swap.py is the SCIENCE half (doc/swap.md); this tool is the other
one, driven by cast (Foundry): deploy the swap contract from an offer's
signed terms, deposit the token, claim it with the secret, or refund it after
the timeout. Every calldata is the SDK's encoding (aperture_sdk.swap), never a
hand-typed opcode.

    # anvil's first account sends; the swap is deployed from the offer
    aperture_evm.py --from <addr> deploy \\
        --artifact contrib/evm/out/SwapERC20.sol/SwapERC20.json --offer final.json

    aperture_evm.py --from <addr> approve --token <erc20> --swap <swap> --amount 500
    aperture_evm.py --from <addr> deposit --swap <swap>
    aperture_evm.py --from <addr> claim --swap <swap> --secret <32 bytes hex>
    aperture_evm.py --from <addr> refund --swap <swap>
    aperture_evm.py balance --token <erc20> --of <addr>

The sender is either an unlocked node account (`--from`, as anvil has) or a
local key (`--private-key`). cast must be on PATH or in ~/.foundry/bin.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_sdk import swap  # noqa: E402

FOUNDRY_BIN = os.path.expanduser("~/.foundry/bin")


def cast_path():
    path = os.environ.get("PATH", "").split(os.pathsep) + [FOUNDRY_BIN]
    for directory in path:
        candidate = os.path.join(directory, "cast")
        if os.path.exists(candidate):
            return candidate
    raise SystemExit("cast is not installed (Foundry): https://getfoundry.sh")


def cast(*argv):
    out = subprocess.run([cast_path()] + list(argv), capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("cast %s failed:\n%s" % (" ".join(argv), out.stderr.strip()))
    return out.stdout


def send(args, *argv):
    """An EVM transaction; returns its receipt after checking that it succeeded."""
    base = ["send", "--rpc-url", args.rpc_url, "--json"]
    if args.private_key:
        base += ["--private-key", args.private_key]
    else:
        base += ["--unlocked", "--from", args.sender]
    receipt = json.loads(cast(*(base + list(argv))))
    if int(receipt["status"], 16) != 1:
        raise SystemExit("the transaction failed: %s" % receipt["transactionHash"])
    return receipt


def bytecode_of(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["bytecode"]["object"]


def offer_of(path):
    """An offer from a bare dict or an exchange envelope."""
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    return swap.Offer.from_dict(value.get("offer", value))


def cmd_deploy(args):
    code = bytecode_of(args.artifact)
    if args.offer:
        code += swap.evm_constructor_args(offer_of(args.offer)).hex()
    print(send(args, "--create", code)["contractAddress"])


def cmd_approve(args):
    send(args, args.token, "approve(address,uint256)", args.swap, str(args.amount))


def cmd_deposit(args):
    send(args, args.swap, "--data", "0x" + swap.evm_init_data().hex())


def cmd_claim(args):
    secret = bytes.fromhex(args.secret)
    if len(secret) != 32:
        raise SystemExit("the secret is 32 bytes")
    send(args, args.swap, "--data", "0x" + swap.evm_claim_data(secret).hex())


def cmd_refund(args):
    send(args, args.swap, "--data", "0x" + swap.evm_refund_data().hex())


def cmd_balance(args):
    out = cast("call", "--rpc-url", args.rpc_url, args.token, "balanceOf(address)(uint256)", args.of)
    print(int(out.split()[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rpc-url", default="http://127.0.0.1:8545", help="the EVM node's RPC URL (anvil's default)")
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--from", dest="sender", help="an unlocked node account (anvil)")
    who.add_argument("--private-key", help="a local key (hex)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("deploy", help="deploy a contract, with the offer's terms if it is the swap")
    s.add_argument("--artifact", required=True, help="the compiled contract's JSON")
    s.add_argument("--offer", help="the signed offer: its terms become the constructor's arguments")
    s.set_defaults(fn=cmd_deploy)

    s = sub.add_parser("approve", help="let the swap take the token")
    s.add_argument("--token", required=True)
    s.add_argument("--swap", required=True)
    s.add_argument("--amount", type=int, required=True)
    s.set_defaults(fn=cmd_approve)

    commands = (("deposit", cmd_deposit, "deposit the token into the swap"),
                ("refund", cmd_refund, "take the token back after the timeout"))
    for name, fn, help_text in commands:
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--swap", required=True)
        s.set_defaults(fn=fn)

    s = sub.add_parser("claim", help="take the token with the secret")
    s.add_argument("--swap", required=True)
    s.add_argument("--secret", required=True, help="32 bytes hex")
    s.set_defaults(fn=cmd_claim)

    s = sub.add_parser("balance", help="an ERC-20 balance")
    s.add_argument("--token", required=True)
    s.add_argument("--of", required=True)
    s.set_defaults(fn=cmd_balance)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
