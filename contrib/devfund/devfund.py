#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Development fund: 2-of-3 P2WSH multisig (doc/devfund.md, doc/devfund-key-ceremony.md).

The fund output is

    wsh(multi(2, K1, K2, K3))

with the witness script

    OP_2 <K1> <K2> <K3> OP_3 OP_CHECKMULTISIG

The mainnet parameter is

    consensus.devFundScript = 00207b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6

which is OP_0 PUSH32 SHA256(witness_script) for the three keys in
doc/devfund.md. `multi` preserves the order the keys are given in.

Commands (a spend is a JSON session file that holders pass around, like a PSBT):

    devfund.py keygen [-o FILE]
        A new holder key from the OS CSPRNG. Run it on an offline machine; keep
        the private key file there and publish only the compressed public key.
    devfund.py script KEY KEY KEY [--threshold=2] [--hrp=sci]
        Witness script, scriptPubKey, address, descriptor and chainparams line.
    devfund.py create KEY KEY KEY --utxo=TXID:VOUT:AMOUNT ... --pay=SCRIPTHEX:AMOUNT ... [--fee=SAT] -o session.json
        Unsigned spend. Amounts are in satoshis.
    devfund.py sign session.json --privkey=HEX
        Adds this holder's ECDSA signatures (SIGHASH_ALL, one per input).
    devfund.py finalize session.json
        Prints the final transaction hex once the threshold is met.

The Python secp256k1 used here is not constant-time. Sign on an offline
machine, or with a signer that supports P2WSH multisig.
"""

import argparse
import hashlib
import json
import os
import secrets
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "test", "functional"))

from test_framework.descriptors import descsum_create  # noqa: E402
from test_framework.key import ECKey, SECP256K1_ORDER  # noqa: E402
from test_framework.messages import COutPoint, CTransaction, CTxIn, CTxInWitness, CTxOut, FromHex, ToHex  # noqa: E402
from test_framework.script import CScript, OP_CHECKMULTISIG, SIGHASH_ALL, SegwitV0SignatureHash  # noqa: E402
from test_framework.segwit_addr import encode_segwit_address  # noqa: E402


def parse_keys(keys):
    out = []
    for k in keys:
        raw = bytes.fromhex(k)
        if len(raw) != 33 or raw[0] not in (0x02, 0x03):
            raise SystemExit("keys must be compressed 33-byte public keys (hex, 02/03 prefix)")
        out.append(raw)
    if len(set(out)) != len(out):
        raise SystemExit("keys must be distinct")
    return out


def witness_script(keys, threshold):
    if not keys:
        raise SystemExit("at least one key is required")
    return CScript([threshold, *keys, len(keys), OP_CHECKMULTISIG])


def script_pubkey(keys, threshold):
    ws = witness_script(keys, threshold)
    return ws, bytes([0x00, 0x20]) + hashlib.sha256(ws).digest()


def descriptor(keys, threshold):
    return descsum_create(f"wsh(multi({threshold},{','.join(k.hex() for k in keys)}))")


def cmd_keygen(args):
    # secrets (the OS CSPRNG), not the test framework's generate_privkey(), which uses random.
    priv = (1 + secrets.randbelow(SECP256K1_ORDER - 1)).to_bytes(32, "big")
    key = ECKey()
    key.set(priv, True)
    pub = key.get_pubkey().get_bytes().hex()
    if args.output:
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump({"privkey": priv.hex(), "pubkey": pub}, f, indent=2)
        print(json.dumps({"pubkey": pub, "privkey_file": args.output}, indent=2))
    else:
        print(json.dumps({"privkey": priv.hex(), "pubkey": pub}, indent=2))


def cmd_script(args):
    keys = parse_keys(args.keys)
    ws, spk = script_pubkey(keys, args.threshold)
    print(json.dumps({
        "descriptor": descriptor(keys, args.threshold),
        "witness_script": ws.hex(),
        "script_pubkey": spk.hex(),
        "address": encode_segwit_address(args.hrp, 0, spk[2:]),
        "chainparams": f'consensus.devFundScript = ParseHex("{spk.hex()}");',
    }, indent=2))


def cmd_create(args):
    keys = parse_keys(args.keys)
    ws, spk = script_pubkey(keys, args.threshold)
    tx = CTransaction()
    tx.nVersion = 2
    spent = []
    for u in args.utxo:
        txid, vout, amount = u.split(":")
        tx.vin.append(CTxIn(COutPoint(int(txid, 16), int(vout)), nSequence=0xfffffffd))
        spent.append(int(amount))
    for p in args.pay:
        script, amount = p.split(":")
        tx.vout.append(CTxOut(int(amount), bytes.fromhex(script)))
    if sum(spent) - sum(o.nValue for o in tx.vout) != args.fee:
        raise SystemExit(f"inputs {sum(spent)} - outputs {sum(o.nValue for o in tx.vout)} != fee {args.fee}")
    session = {"keys": [k.hex() for k in keys], "threshold": args.threshold, "tx": ToHex(tx),
               "spent": [{"amount": a, "script": spk.hex()} for a in spent], "sigs": {}}
    with open(args.output, "w", encoding="utf8") as f:
        json.dump(session, f, indent=2)
    print(f"wrote {args.output} ({ws.hex()})")


def load(path):
    with open(path, encoding="utf8") as f:
        s = json.load(f)
    keys = parse_keys(s["keys"])
    ws, spk = script_pubkey(keys, s["threshold"])
    tx = FromHex(CTransaction(), s["tx"])
    spent = [CTxOut(e["amount"], bytes.fromhex(e["script"])) for e in s["spent"]]
    for e in s["spent"]:
        if e["script"] != spk.hex():
            raise SystemExit("session input is not this fund's scriptPubKey")
    return s, keys, ws, spk, tx, spent


def sighashes(tx, spent, ws):
    return [SegwitV0SignatureHash(ws, tx, i, SIGHASH_ALL, spent[i].nValue) for i in range(len(tx.vin))]


def cmd_sign(args):
    s, keys, ws, spk, tx, spent = load(args.session)
    priv = bytes.fromhex(args.privkey)
    key = ECKey()
    key.set(priv, True)
    pub = key.get_pubkey().get_bytes()
    if pub not in keys:
        raise SystemExit("this key is not one of the fund's keys")
    s["sigs"][pub.hex()] = [(key.sign_ecdsa(m) + bytes([SIGHASH_ALL])).hex() for m in sighashes(tx, spent, ws)]
    with open(args.session, "w", encoding="utf8") as f:
        json.dump(s, f, indent=2)
    print(f"signed by {pub.hex()} ({len(s['sigs'])} of {s['threshold']})")


def cmd_finalize(args):
    s, keys, ws, spk, tx, spent = load(args.session)
    if len(s["sigs"]) < s["threshold"]:
        raise SystemExit(f"{len(s['sigs'])} signatures, {s['threshold']} needed")
    # CHECKMULTISIG requires signatures in the same order as the public keys
    # in the witness script; the extra dummy item works around its off-by-one.
    signers = [k for k in keys if k.hex() in s["sigs"]][:s["threshold"]]
    tx.wit.vtxinwit = []
    for i in range(len(tx.vin)):
        w = CTxInWitness()
        w.scriptWitness.stack = [b""] + [bytes.fromhex(s["sigs"][k.hex()][i]) for k in signers] + [bytes(ws)]
        tx.wit.vtxinwit.append(w)
    print(ToHex(tx))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("keygen")
    p.add_argument("-o", "--output", help="write the key to this new file (mode 600) instead of stdout")
    p = sub.add_parser("script")
    p.add_argument("keys", nargs="+")
    p.add_argument("--threshold", type=int, default=2)
    p.add_argument("--hrp", default="sci")
    p = sub.add_parser("create")
    p.add_argument("keys", nargs="+")
    p.add_argument("--threshold", type=int, default=2)
    p.add_argument("--utxo", action="append", required=True)
    p.add_argument("--pay", action="append", required=True)
    p.add_argument("--fee", type=int, required=True)
    p.add_argument("-o", "--output", required=True)
    p = sub.add_parser("sign")
    p.add_argument("session")
    p.add_argument("--privkey", required=True)
    p = sub.add_parser("finalize")
    p.add_argument("session")
    args = ap.parse_args()
    if args.cmd in ("script", "create") and not 1 <= args.threshold <= len(args.keys) <= 16:
        raise SystemExit("threshold must be between 1 and the number of keys (at most 16)")
    {"keygen": cmd_keygen, "script": cmd_script, "create": cmd_create, "sign": cmd_sign, "finalize": cmd_finalize}[args.cmd](args)


if __name__ == "__main__":
    main()
