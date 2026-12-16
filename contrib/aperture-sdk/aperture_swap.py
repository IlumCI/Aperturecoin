#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The SCIENCE half of a cross-chain swap, against a node's RPC.

A swap is two HTLCs bound to one secret (doc/swap.md, aperture_sdk/swap.py).
The token half is the EVM contract in contrib/evm; this tool is the ApertureCoin
half: the offer, the HTLC's funding, and its two spends.

    initiator  init     choose the secret and the terms, with this party's key
    other side accept   read the offer, add this party's key, sign it
    initiator  adopt    take the accepted offer back, check it, sign it too
    other side finalize take the fully signed offer into this party's file
    SCIENCE    lock     fund the HTLC from the wallet
    token side claim    take the HTLC with the secret
    SCIENCE    refund   take it back after the timeout

An offer is the terms, and both sides sign the final one with their HTLC keys:
a lock is refused unless the two signatures verify, so a tampered offer cannot
misdirect anyone's coins.

The swap file holds the offer, this party's private key and (for the initiator)
the secret: it is a key file, keep it like a wallet. Every command reads it and
writes it back, except the ones that only print.

A command builds the transaction, has the node's wallet fund and sign it where
a wallet input is needed, and broadcasts it. The connection is the node's RPC:

    aperture_swap.py --cookie ~/.aperture/regtest/.cookie init --role science ...
"""

import argparse
import json
import os
import sys
import time
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_sdk import htlc, keystore, swap  # noqa: E402
from aperture_sdk.swap import Offer, check_offer, sha256  # noqa: E402

# aperture_sdk put test/functional on sys.path: the SDK reuses its primitives.
from test_framework.key import ECKey, sign_schnorr  # noqa: E402
from test_framework.messages import (  # noqa: E402
    COutPoint, CTransaction, CTxIn, CTxInWitness, CTxOut, FromHex, ToHex,
)
from test_framework.script import (  # noqa: E402
    CScript, LEAF_VERSION_TAPSCRIPT, SIGHASH_DEFAULT, TaprootSignatureHash, taproot_construct,
)

#: BIP341's H: no known discrete log, so only the HTLC's script paths spend it.
NUMS = bytes.fromhex("50929b74c1a04954b78b4b6035e97a5e078a5a0f28ec96d547bfee9ace803ac0")
COIN = 100_000_000
DEFAULT_FEE = "0.001"
FILE_MODE = 0o600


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
        import base64
        import urllib.request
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


def read_passphrase(args):
    """The passphrase, from --passphrase-file, or None."""
    path = getattr(args, "passphrase_file", None)
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def load(path, passphrase=None):
    """A JSON file; a keystore envelope is decrypted with the passphrase."""
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    if isinstance(value, dict) and keystore.is_envelope(value.get("keystore")):
        if passphrase is None:
            raise SystemExit("%s is encrypted: --passphrase-file" % path)
        try:
            value = json.loads(keystore.decrypt(value["keystore"], passphrase))
        except ValueError as e:
            raise SystemExit("%s: %s" % (path, e))
    return value


def save(path, data, passphrase=None):
    text = json.dumps(data, indent=1, sort_keys=True) + "\n"
    if passphrase is not None:
        text = json.dumps({"keystore": keystore.encrypt(text.encode(), passphrase)},
                          indent=1, sort_keys=True) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def file_arg(parser, help_text="this party's swap file"):
    parser.add_argument("--file", required=True, help=help_text)
    parser.add_argument("--passphrase-file", help="a file holding the passphrase, if the swap file is encrypted")


def sats(amount):
    """SCIENCE (as the RPCs take it) to satoshis."""
    value = int(Decimal(str(amount)) * COIN)
    if value <= 0:
        raise SystemExit("an amount must be positive")
    return value


def clean_hex(value, size, name):
    try:
        raw = bytes.fromhex(value)
    except ValueError:
        raise SystemExit("%s is not hex: %r" % (name, value))
    if len(raw) != size:
        raise SystemExit("%s is %d bytes, not %d" % (name, len(raw), size))
    return raw.hex()


def key_of(data):
    key = ECKey()
    key.set(bytes.fromhex(data["key"]), True)
    return key


def xonly(key):
    return key.get_pubkey().get_bytes()[1:]


def complete_offer(data):
    if data["offer"].get("token_key") is None or data["offer"].get("science_key") is None:
        return None
    return Offer.from_dict(data["offer"])


def require_offer(data):
    offer = complete_offer(data)
    if offer is None:
        raise SystemExit("the offer is not complete: accept the draft, and adopt the accepted offer")
    return offer


def verify_signatures(offer, signatures):
    """Check every signature against the offer's own two keys."""
    keys = {offer.science_key.hex(), offer.claim_key.hex()}
    for key, sig in signatures.items():
        if key not in keys:
            raise SystemExit("a signature is from %s, which is not one of the offer's keys" % key)
        if not swap.verify_offer(offer, bytes.fromhex(key), bytes.fromhex(sig)):
            raise SystemExit("the signature of %s does not verify" % key)


def require_signed(data):
    """The completed offer, with both sides' signatures verified."""
    offer = require_offer(data)
    signatures = data.get("signatures", {})
    verify_signatures(offer, signatures)
    if set(signatures) != {offer.science_key.hex(), offer.claim_key.hex()}:
        raise SystemExit("the offer is not signed by both sides")
    return offer


def envelope(offer, signatures):
    return json.dumps({"offer": offer, "signatures": signatures}, indent=1, sort_keys=True)


def htlc_contract(offer):
    """The HTLC's tapscript, taproot output and control block."""
    script = swap.science_htlc(offer)
    tap = taproot_construct(NUMS, [("htlc", CScript(script))])
    leaf = tap.leaves["htlc"]
    control = bytes([leaf.version + tap.negflag]) + tap.inner_pubkey + leaf.merklebranch
    return CScript(script), tap.scriptPubKey, control


def check_offer_now(rpc, offer):
    reason = check_offer(offer, rpc("getblockcount"), int(time.time()))
    if reason:
        raise SystemExit("the offer is not safe to lock against: " + reason)


def cmd_init(rpc, args):
    key = ECKey()
    key.generate()
    secret = os.urandom(32)
    now = int(time.time())
    offer = {
        "token": clean_hex(args.token, 20, "the token address"),
        "token_amount": args.token_amount,
        "science_amount": sats(args.amount),
        "secret_hash": sha256(secret).hex(),
        "science_timeout": rpc("getblockcount") + args.science_timeout_blocks,
        "evm_timeout": now + args.evm_timeout_secs,
        "science_key": xonly(key).hex() if args.role == "science" else None,
        "claim_key": xonly(key).hex() if args.role == "token" else None,
        "token_key": clean_hex(args.evm_address, 20, "the EVM address"),
        "receiver": clean_hex(args.receiver, 20, "the receiver"),
        "science_is_initiator": args.role == "science",
        "expiry": now + args.expiry_secs,
    }
    if offer["token_amount"] <= 0 or offer["science_amount"] <= 0:
        raise SystemExit("an amount must be positive")
    data = {"version": 1, "role": args.role, "key": key.get_bytes().hex(), "secret": secret.hex(),
            "offer": offer, "signatures": {}}
    save(args.file, data, read_passphrase(args))
    print(envelope(offer, {}))


def cmd_accept(rpc, args):
    draft = load(args.offer)["offer"]
    initiator_role = "science" if draft["science_is_initiator"] else "token"
    if args.role == initiator_role:
        raise SystemExit("the two sides cannot both be %s" % args.role)
    field = "science_key" if args.role == "science" else "claim_key"
    if draft.get(field) is not None:
        raise SystemExit("the draft already has the %s side's key" % args.role)
    key = ECKey()
    key.generate()
    offer_dict = dict(draft)
    offer_dict[field] = xonly(key).hex()
    offer = Offer.from_dict(offer_dict)
    check_offer_now(rpc, offer)
    # Agreeing to an offer is signing it: the signature is over every field.
    signatures = {xonly(key).hex(): swap.sign_offer(offer, key.get_bytes()).hex()}
    data = {"version": 1, "role": args.role, "key": key.get_bytes().hex(), "offer": offer_dict,
            "signatures": signatures}
    save(args.file, data, read_passphrase(args))
    print(envelope(offer_dict, signatures))


def cmd_adopt(rpc, args):
    passphrase = read_passphrase(args)
    data = load(args.file, passphrase)
    accepted_envelope = load(args.offer)
    accepted, their_signatures = accepted_envelope["offer"], accepted_envelope.get("signatures", {})
    mine = data["offer"]
    for field in Offer.FIELDS:
        if field in ("science_key", "claim_key"):
            continue
        if mine.get(field) != accepted.get(field):
            raise SystemExit("the accepted offer changed %s: %r != %r" % (field, accepted.get(field), mine.get(field)))
    my_field = "science_key" if data["role"] == "science" else "claim_key"
    if accepted.get(my_field) != mine.get(my_field):
        raise SystemExit("the accepted offer does not carry this party's key")
    offer = Offer.from_dict(accepted)
    verify_signatures(offer, their_signatures)
    other_key = offer.claim_key if data["role"] == "science" else offer.science_key
    if set(their_signatures) != {other_key.hex()}:
        raise SystemExit("the accepted offer must carry the other side's signature, and only it")
    check_offer_now(rpc, offer)
    data["offer"] = accepted
    data["signatures"] = dict(their_signatures)
    key = key_of(data)
    data["signatures"][xonly(key).hex()] = swap.sign_offer(offer, key.get_bytes()).hex()
    save(args.file, data, passphrase)
    print(envelope(accepted, data["signatures"]))


def cmd_encrypt(rpc, args):
    passphrase = read_passphrase(args)
    if passphrase is None:
        raise SystemExit("--passphrase-file is needed")
    save(args.file, load(args.file), passphrase)
    print("encrypted %s" % args.file)


def cmd_decrypt(rpc, args):
    data = load(args.file, read_passphrase(args))
    save(args.file, data)
    print("decrypted %s" % args.file)


def cmd_finalize(rpc, args):
    passphrase = read_passphrase(args)
    data = load(args.file, passphrase)
    final = load(args.offer)
    if final["offer"] != data["offer"]:
        raise SystemExit("the final offer is not the one this file accepted")
    offer = Offer.from_dict(final["offer"])
    verify_signatures(offer, final.get("signatures", {}))
    if set(final.get("signatures", {})) != {offer.science_key.hex(), offer.claim_key.hex()}:
        raise SystemExit("the offer is not signed by both sides")
    check_offer_now(rpc, offer)
    data["signatures"] = final["signatures"]
    save(args.file, data, passphrase)
    print("final: both signatures verify")


def cmd_lock(rpc, args):
    passphrase = read_passphrase(args)
    data = load(args.file, passphrase)
    if data["role"] != "science":
        raise SystemExit("only the SCIENCE side funds the HTLC")
    offer = require_signed(data)
    if offer.science_key != xonly(key_of(data)):
        raise SystemExit("the offer's SCIENCE key is not this file's key")
    check_offer_now(rpc, offer)
    script, script_pub_key, control = htlc_contract(offer)
    tx = CTransaction()
    tx.vout = [CTxOut(offer.science_amount, script_pub_key)]
    funded = rpc("fundrawtransaction", ToHex(tx))
    funded_tx = FromHex(CTransaction(), funded["hex"])
    vout = next(i for i, out in enumerate(funded_tx.vout) if out.scriptPubKey == script_pub_key)
    signed = rpc("signrawtransactionwithwallet", funded["hex"])
    if not signed.get("complete"):
        raise SystemExit("the wallet did not sign: %s" % signed.get("errors", signed))
    txid = rpc("sendrawtransaction", signed["hex"])
    data["htlc"] = {"txid": txid, "vout": vout, "value": offer.science_amount,
                    "script": bytes(script).hex(), "control": control.hex(),
                    "script_pub_key": bytes(script_pub_key).hex()}
    save(args.file, data, passphrase)
    print("locked %d satoshis in %s:%d" % (offer.science_amount, txid, vout))


def _htlc_out(rpc, args, data, offer):
    """The HTLC output: this file's, or one looked up by --outpoint and checked.

    The side that did not fund the HTLC learns the outpoint from the chain (or
    from the other side), so it must verify what it finds: the script is the
    offer's HTLC and the value is the offer's amount.
    """
    if args.outpoint:
        txid, vout = args.outpoint.split(":")
        vout = int(vout)
        unspent = rpc("gettxout", txid, vout, True)
        if unspent is None:
            raise SystemExit("no unspent output at %s" % args.outpoint)
        script, script_pub_key, control = htlc_contract(offer)
        if unspent["scriptPubKey"]["hex"] != bytes(script_pub_key).hex():
            raise SystemExit("%s is not this offer's HTLC" % args.outpoint)
        value = int(Decimal(str(unspent["value"])) * COIN)
        if value != offer.science_amount:
            raise SystemExit("%s holds %d satoshis, the offer says %d" % (args.outpoint, value, offer.science_amount))
        data["htlc"] = {"txid": txid, "vout": vout, "value": value,
                        "script": bytes(script).hex(), "control": control.hex(),
                        "script_pub_key": bytes(script_pub_key).hex()}
        save(args.file, data)
    htlc_out = data.get("htlc")
    if not htlc_out:
        raise SystemExit("the HTLC is not locked yet: --outpoint finds it on chain")
    return htlc_out


def _htlc_spend(rpc, args, data, script_witness):
    """Build, sign with this party's key and broadcast a spend of the HTLC.

    script_witness(sig) returns the witness stack, so the claim and the refund
    differ only in what they put around the signature.
    """
    htlc_out = data["htlc"]
    destination = CScript(bytes.fromhex(rpc("getaddressinfo", args.to)["scriptPubKey"]))
    fee = sats(args.fee)
    spent = CTxOut(htlc_out["value"], CScript(bytes.fromhex(htlc_out["script_pub_key"])))
    tx = CTransaction()
    tx.nLockTime = args.locktime
    tx.vin = [CTxIn(COutPoint(int(htlc_out["txid"], 16), htlc_out["vout"]),
                    nSequence=0xfffffffe if args.locktime else 0xffffffff)]
    tx.vout = [CTxOut(htlc_out["value"] - fee, destination)]
    script = CScript(bytes.fromhex(htlc_out["script"]))
    sighash = TaprootSignatureHash(tx, [spent], SIGHASH_DEFAULT, 0,
                                   scriptpath=True, script=script, leaf_ver=LEAF_VERSION_TAPSCRIPT)
    sig = sign_schnorr(bytes.fromhex(data["key"]), sighash)
    tx.wit.vtxinwit = [CTxInWitness()]
    tx.wit.vtxinwit[0].scriptWitness.stack = script_witness(sig, script, bytes.fromhex(htlc_out["control"]))
    return rpc("sendrawtransaction", ToHex(tx))


def cmd_claim(rpc, args):
    data = load(args.file, read_passphrase(args))
    if data["role"] != "token":
        raise SystemExit("only the token side holds the claim key")
    offer = require_signed(data)
    if offer.claim_key != xonly(key_of(data)):
        raise SystemExit("the offer's claim key is not this file's key")
    secret = bytes.fromhex(args.secret) if args.secret else None
    if secret is None and data.get("secret"):
        secret = bytes.fromhex(data["secret"])
    if secret is None:
        raise SystemExit("the secret is needed: --secret, as the other side's claim revealed it")
    if sha256(secret) != offer.secret_hash:
        raise SystemExit("the secret does not match the offer")
    _htlc_out(rpc, args, data, offer)
    txid = _htlc_spend(rpc, args, data, lambda sig, script, control: htlc.claim_witness(sig, secret, script, control))
    print("claimed in %s" % txid)


def cmd_refund(rpc, args):
    data = load(args.file, read_passphrase(args))
    if data["role"] != "science":
        raise SystemExit("only the SCIENCE side holds the refund key")
    offer = require_signed(data)
    if offer.science_key != xonly(key_of(data)):
        raise SystemExit("the offer's SCIENCE key is not this file's key")
    height = rpc("getblockcount")
    if height < offer.science_timeout:
        raise SystemExit("the timeout is at height %d, the tip is %d" % (offer.science_timeout, height))
    args.locktime = height
    _htlc_out(rpc, args, data, offer)
    txid = _htlc_spend(rpc, args, data, lambda sig, script, control: htlc.refund_witness(sig, script, control))
    print("refunded in %s" % txid)


def cmd_status(rpc, args):
    data = load(args.file, read_passphrase(args))
    offer = complete_offer(data)
    height = rpc("getblockcount")
    now = int(time.time())
    out = {"role": data["role"], "offer": data["offer"], "height": height, "time": now,
           "signed": sorted(data.get("signatures", {}))}
    if offer is not None:
        out["margin"] = check_offer(offer, height, now)
    htlc_out = data.get("htlc")
    if htlc_out:
        unspent = rpc("gettxout", htlc_out["txid"], htlc_out["vout"], True)
        out["htlc"] = {"outpoint": "%s:%d" % (htlc_out["txid"], htlc_out["vout"]),
                       "funded": unspent is not None,
                       "refundable": offer is not None and height >= offer.science_timeout}
    print(json.dumps(out, indent=1, sort_keys=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:19543", help="the node's RPC URL (regtest's port by default)")
    ap.add_argument("--user")
    ap.add_argument("--password")
    ap.add_argument("--cookie", help="the node's RPC cookie file (the user and password are read from it)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="the initiator: choose the secret and the terms")
    s.add_argument("--role", required=True, choices=("science", "token"), help="this party's side")
    file_arg(s)
    s.add_argument("--token", required=True, help="the ERC-20's address, 20 bytes hex")
    s.add_argument("--evm-address", required=True, help="the EVM side's address, 20 bytes hex")
    s.add_argument("--receiver", required=True, help="the SCIENCE side's EVM address, 20 bytes hex")
    s.add_argument("--token-amount", type=int, required=True)
    s.add_argument("--amount", required=True, help="the SCIENCE amount")
    s.add_argument("--science-timeout-blocks", type=int, default=720)
    s.add_argument("--evm-timeout-secs", type=int, default=21600)
    s.add_argument("--expiry-secs", type=int, default=86400)
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("accept", help="the other side: read the offer and add this party's key")
    s.add_argument("--role", required=True, choices=("science", "token"), help="this party's side")
    s.add_argument("--offer", required=True, help="the draft offer, as JSON")
    file_arg(s)
    s.set_defaults(fn=cmd_accept)

    s = sub.add_parser("adopt", help="the initiator: take the accepted offer back, and sign it")
    s.add_argument("--offer", required=True, help="the accepted offer, as JSON")
    file_arg(s)
    s.set_defaults(fn=cmd_adopt)

    s = sub.add_parser("finalize", help="the other side: take the fully signed offer")
    s.add_argument("--offer", required=True, help="the fully signed offer, as JSON")
    file_arg(s)
    s.set_defaults(fn=cmd_finalize)

    s = sub.add_parser("lock", help="the SCIENCE side: fund the HTLC")
    s.add_argument("--file", required=True)
    s.set_defaults(fn=cmd_lock)

    spends = (("claim", cmd_claim, "the token side: spend the HTLC with the secret"),
              ("refund", cmd_refund, "the SCIENCE side: spend it back after the timeout"))
    for name, fn, help_text in spends:
        s = sub.add_parser(name, help=help_text)
        s.add_argument("--file", required=True)
        s.add_argument("--to", required=True, help="where the coins go")
        s.add_argument("--fee", default=DEFAULT_FEE, help="the fee, in SCIENCE")
        s.add_argument("--outpoint", help="the HTLC's TXID:VOUT, looked up on chain if this file does not know it")
        if name == "claim":
            s.add_argument("--secret", help="the secret, 32 bytes hex (the initiator has it in its file)")
        s.set_defaults(fn=fn)

    s = sub.add_parser("status", help="the offer and the HTLC's state")
    file_arg(s)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("encrypt", help="encrypt the swap file with a passphrase")
    file_arg(s)
    s.set_defaults(fn=cmd_encrypt)

    s = sub.add_parser("decrypt", help="remove the passphrase from the swap file")
    file_arg(s)
    s.set_defaults(fn=cmd_decrypt)

    args = ap.parse_args()
    if args.cmd not in ("init", "accept", "adopt", "status"):
        args.locktime = 0
    rpc = Rpc(args.url, args.user, args.password, args.cookie)
    args.fn(rpc, args)


if __name__ == "__main__":
    main()
