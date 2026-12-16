# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""Native tokens: the prefix codec, and the launch flow (doc/token-launch.md).

The chain's token layer (doc/tokens.md) is CashTokens semantics: an output
carries fungible amounts and/or an NFT under a category, and a category is
created by a transaction that spends an outpoint with index 0 - that
outpoint's txid is the category. There are no issuer contracts and no
registry.

This module is the SDK side of that:

- the codec (`TokenData`, `NFT`, `encode_prefix`, `parse_prefix`), a second
  implementation of src/primitives/token.cpp;
- the launch flow against a node's RPC (`genesis`, `mint`, `distribute`):
  the wallet's tokengenesis for a category, then the two steps no wallet RPC
  has - minting new supply from the minting NFT, and paying many recipients
  in one transaction.

Conventions, the same ones the RPCs use: a category is the display hex (64
characters, the reverse of the wire order the prefix stores), an amount is
an integer in base units, and a capability is "none", "mutable" or
"minting".
"""

from . import tx as T
from .tx import ser_compact

PREFIX_TOKEN = 0xef
RESERVED_BIT = 0x80
HAS_COMMITMENT_LENGTH = 0x40
HAS_NFT = 0x20
HAS_AMOUNT = 0x10
CAPABILITY_MASK = 0x0f
CAPABILITIES = ("none", "mutable", "minting")
MAX_COMMITMENT_LENGTH = 40
MAX_AMOUNT = 2**63 - 1

#: The SCIENCE attached to each token output this module builds, as the RPC
#: takes amounts (10,000 satoshis: above dust for any ordinary locking script).
TOKEN_VALUE = "0.0001"


class NFT:
    """A non-fungible token: a capability and a commitment of up to 40 bytes."""

    def __init__(self, capability="none", commitment=b""):
        if capability not in CAPABILITIES:
            raise ValueError("a capability is none, mutable or minting: %r" % (capability,))
        commitment = bytes(commitment)
        if len(commitment) > MAX_COMMITMENT_LENGTH:
            raise ValueError("a commitment is at most %d bytes" % MAX_COMMITMENT_LENGTH)
        self.capability = capability
        self.commitment = commitment

    def to_json(self):
        return {"capability": self.capability, "commitment": self.commitment.hex()}

    @classmethod
    def from_json(cls, d):
        return cls(d.get("capability", "none"), bytes.fromhex(d.get("commitment", "")))

    def __eq__(self, other):
        return (isinstance(other, NFT) and self.capability == other.capability
                and self.commitment == other.commitment)

    def __repr__(self):
        return "NFT(%r, %s)" % (self.capability, self.commitment.hex())


class TokenData:
    """An output's token payload, in the RPC's JSON shape.

    category is the display hex the RPCs report (the prefix stores it
    reversed); amount is the fungible amount; nft is an NFT or None.
    """

    def __init__(self, category, amount=0, nft=None):
        self.category = category
        self.amount = int(amount)
        self.nft = NFT.from_json(nft) if isinstance(nft, dict) else nft

    def to_json(self):
        d = {"category": self.category, "amount": str(self.amount)}
        if self.nft is not None:
            d["nft"] = self.nft.to_json()
        return d

    @classmethod
    def from_json(cls, d):
        nft = d.get("nft")
        return cls(d["category"], int(d.get("amount", 0)), NFT.from_json(nft) if nft is not None else None)

    def __eq__(self, other):
        return (isinstance(other, TokenData) and self.category == other.category
                and self.amount == other.amount and self.nft == other.nft)

    def __repr__(self):
        return "TokenData(%s, %d, %r)" % (self.category, self.amount, self.nft)


def is_valid(token_data):
    """Structural validity, mirroring token::IsValid. Returns (ok, reason)."""
    if token_data.nft is None and token_data.amount == 0:
        return False, "token-no-nft-or-amount"
    if token_data.amount < 0 or token_data.amount > MAX_AMOUNT:
        return False, "token-amount-range"
    if token_data.nft is not None:
        if token_data.nft.capability not in CAPABILITIES:
            return False, "token-bad-capability"
        if len(token_data.nft.commitment) > MAX_COMMITMENT_LENGTH:
            return False, "token-commitment-oversize"
    return True, None


def _require_valid(token_data):
    ok, reason = is_valid(token_data)
    if not ok:
        raise ValueError("invalid token data: " + reason)


def _read_compact(raw, off):
    """Read a canonical CompactSize: the shortest encoding, as the node demands."""
    if off >= len(raw):
        raise ValueError("token-prefix-malformed")
    first = raw[off]
    off += 1
    if first < 0xfd:
        return first, off
    size = {0xfd: 2, 0xfe: 4, 0xff: 8}[first]
    if off + size > len(raw):
        raise ValueError("token-prefix-malformed")
    value = int.from_bytes(raw[off:off + size], "little")
    off += size
    if value < {2: 0xfd, 4: 0x10000, 8: 0x100000000}[size]:
        raise ValueError("token-prefix-malformed")
    return value, off


def encode_prefix(token_data):
    """The token prefix bytes: 0xef || category || bitfield || [commitment] || [amount]."""
    _require_valid(token_data)
    category = bytes.fromhex(token_data.category)
    if len(category) != 32:
        raise ValueError("a category is 32 bytes")
    bitfield = 0
    body = b""
    if token_data.nft is not None:
        bitfield |= HAS_NFT | CAPABILITIES.index(token_data.nft.capability)
        if token_data.nft.commitment:
            bitfield |= HAS_COMMITMENT_LENGTH
            body += ser_compact(len(token_data.nft.commitment)) + token_data.nft.commitment
    if token_data.amount:
        bitfield |= HAS_AMOUNT
        body += ser_compact(token_data.amount)
    return bytes([PREFIX_TOKEN]) + category[::-1] + bytes([bitfield]) + body


def encode(token_data, locking_bytecode):
    """A full scriptPubKey: the token prefix in front of the locking bytecode."""
    return encode_prefix(token_data) + bytes(locking_bytecode)


def parse_prefix(script_pub_key):
    """Split a scriptPubKey into (TokenData or None, locking bytecode).

    Mirrors token::Parse: a script without the prefix returns (None, script);
    a malformed prefix raises ValueError naming the same reason the node
    does, so a tool fails exactly where the node would.
    """
    script = bytes(script_pub_key)
    if not script or script[0] != PREFIX_TOKEN:
        return None, script
    if len(script) < 34:
        raise ValueError("token-prefix-truncated")
    category = script[1:33]
    bitfield = script[33]
    if bitfield & RESERVED_BIT:
        raise ValueError("token-reserved-bit")
    capability = bitfield & CAPABILITY_MASK
    has_nft = bool(bitfield & HAS_NFT)
    has_commitment = bool(bitfield & HAS_COMMITMENT_LENGTH)
    has_amount = bool(bitfield & HAS_AMOUNT)
    if not has_nft and not has_amount:
        raise ValueError("token-no-nft-or-amount")
    if not has_nft and (has_commitment or capability != 0):
        raise ValueError("token-nft-flags-without-nft")
    if capability > 2:
        raise ValueError("token-bad-capability")
    off = 34
    nft = None
    if has_nft:
        commitment = b""
        if has_commitment:
            length, off = _read_compact(script, off)
            if length == 0:
                raise ValueError("token-commitment-empty")
            if length > MAX_COMMITMENT_LENGTH:
                raise ValueError("token-commitment-oversize")
            if off + length > len(script):
                raise ValueError("token-prefix-malformed")
            commitment = script[off:off + length]
            off += length
        nft = NFT(CAPABILITIES[capability], commitment)
    amount = 0
    if has_amount:
        amount, off = _read_compact(script, off)
        if amount == 0:
            raise ValueError("token-amount-zero")
        if amount > MAX_AMOUNT:
            raise ValueError("token-amount-overflow")
    return TokenData(category[::-1].hex(), amount, nft), script[off:]


def category_from_outpoint(txid, vout):
    """A genesis category: the outpoint's txid, which must be spent at index 0."""
    if vout != 0:
        raise ValueError("a genesis spends an outpoint with index 0, not %d" % vout)
    if len(txid) != 64 or any(c not in "0123456789abcdefABCDEF" for c in txid):
        raise ValueError("a txid is 32 bytes of hex")
    return txid.lower()


def _token_coins(rpc, category):
    """The wallet's spendable outputs of a category, as listtokens reports them."""
    return [out for out in rpc("listtokens")["outputs"] if out["tokenData"]["category"] == category]


def _amount(coin):
    return int(coin["tokenData"].get("amount", 0))


def genesis(rpc, address, amount=0, nft=None):
    """Create a category through the wallet, and check the genesis rule.

    The wallet's tokengenesis does the work; the SDK reads the transaction
    back and checks what makes it a genesis: the category is the txid of an
    outpoint with index 0 that the transaction spends.
    """
    args = [address, amount]
    if nft is not None:
        args.append(nft.to_json())
    result = rpc("tokengenesis", *args)
    tx = rpc("getrawtransaction", result["txid"], True)
    spent = [(vin["txid"], vin["vout"]) for vin in tx["vin"]]
    if (result["category"], 0) not in spent:
        raise RuntimeError("the genesis %s does not spend (%s, 0)" % (result["txid"], result["category"]))
    return result


def mint(rpc, category, address, amount=0, nft=None, change_address=None,
         minting_commitment=None, value=TOKEN_VALUE):
    """Mint fungible tokens and/or one NFT from the wallet's minting NFT.

    The minting NFT is an input and comes back to the change address
    unchanged, so the supply can grow again; minting_commitment picks it when
    the wallet holds several. No wallet RPC does this: sendtoken only moves
    what already exists.
    """
    if amount < 0 or amount > MAX_AMOUNT:
        raise ValueError("an amount is 0 .. 2^63-1")
    if amount == 0 and nft is None:
        raise ValueError("nothing to mint")
    change_address = change_address or rpc("getrawchangeaddress")
    if address == change_address:
        raise ValueError("the recipient and the change address must differ")
    minting = [coin for coin in _token_coins(rpc, category)
               if (coin["tokenData"].get("nft") or {}).get("capability") == "minting"
               and (minting_commitment is None
                    or coin["tokenData"]["nft"]["commitment"] == minting_commitment)]
    if not minting:
        raise RuntimeError("no minting NFT of %s in the wallet" % category)
    coin = minting[0]
    minted = {"category": category, "amount": amount}
    if nft is not None:
        minted["nft"] = nft.to_json()
    # The minting NFT comes back unchanged, with whatever fungible amount its
    # coin carried: a mint never burns the minting coin's balance.
    back = {"category": category,
            "nft": {"capability": "minting", "commitment": coin["tokenData"]["nft"]["commitment"]}}
    if _amount(coin):
        back["amount"] = _amount(coin)
    outputs = {
        address: {"amount": value, "token": minted},
        change_address: {"amount": value, "token": back},
    }
    return _sign_and_send(rpc, [{"txid": coin["txid"], "vout": coin["vout"]}], outputs)


def _sign_and_send(rpc, inputs, outputs):
    """Build, fund, sign and broadcast: the wallet pays the fee and adds its change."""
    raw = rpc("createrawtransaction", inputs, outputs)
    funded = rpc("fundrawtransaction", raw)
    signed = rpc("signrawtransactionwithwallet", funded["hex"])
    if not signed.get("complete"):
        raise RuntimeError("the wallet did not sign: %s" % signed.get("errors", signed))
    return rpc("sendrawtransaction", signed["hex"])


def distribute(rpc, category, recipients, change_address=None, value=TOKEN_VALUE, batch_size=100):
    """Pay many recipients of one category, in batches of one transaction each.

    recipients is a list of (address, amount) or (address, amount,
    nft_commitment): fungible amounts, and optionally the wallet's NFT with
    that commitment. Each batch spends the wallet's coins of the category and
    returns the rest - the fungible change and every NFT not sent - to the
    change address. Returns the transaction ids.

    The coins are read once and tracked locally across batches (a batch never
    spends what an earlier batch paid out, nor re-pays a recipient's output).
    """
    if not recipients:
        raise ValueError("no recipients")
    if batch_size < 1:
        raise ValueError("a batch holds at least one recipient")
    change_address = change_address or rpc("getrawchangeaddress")
    normalized = []
    for recipient in recipients:
        address, amount = recipient[0], int(recipient[1])
        commitment = recipient[2] if len(recipient) > 2 else None
        if amount < 0 or amount > MAX_AMOUNT:
            raise ValueError("an amount is 0 .. 2^63-1")
        if amount == 0 and commitment is None:
            raise ValueError("nothing to send to %s" % address)
        normalized.append((address, amount, commitment))
    coins = _token_coins(rpc, category)
    # Refuse the whole list before sending part of it: a batch that fails
    # half way would leave half an airdrop paid.
    available = sum(_amount(c) for c in coins)
    needed = sum(r[1] for r in normalized)
    if needed > available:
        raise RuntimeError("insufficient token balance: %d < %d" % (available, needed))
    commitments = [r[2] for r in normalized if r[2] is not None]
    if len(set(commitments)) != len(commitments):
        raise ValueError("an NFT commitment is requested twice")
    held = {c["tokenData"]["nft"]["commitment"] for c in coins if c["tokenData"].get("nft")}
    missing = [c for c in commitments if c not in held]
    if missing:
        raise RuntimeError("no NFT with commitment %s of %s in the wallet" % (missing[0], category))
    txids = []
    for start in range(0, len(normalized), batch_size):
        chunk = normalized[start:start + batch_size]
        txids.append(_distribute_batch(rpc, category, chunk, change_address, value, coins))
    return txids


def _distribute_batch(rpc, category, batch, change_address, value, coins):
    """Send one batch; updates coins in place and returns the txid."""
    if len({address for address, _, _ in batch}) != len(batch):
        raise ValueError("duplicate recipient address in one transaction")
    if any(address == change_address for address, _, _ in batch):
        raise ValueError("a recipient is the change address")
    selected, selected_outpoints = [], set()

    def take(coin):
        selected.append(coin)
        selected_outpoints.add((coin["txid"], coin["vout"]))

    nft_for = {}
    for i, (_, _, commitment) in enumerate(batch):
        if commitment is None:
            continue
        coin = next((c for c in coins if (c["txid"], c["vout"]) not in selected_outpoints
                     and (c["tokenData"].get("nft") or {}).get("commitment") == commitment), None)
        if coin is None:
            raise RuntimeError("no NFT with commitment %s of %s in the wallet" % (commitment, category))
        nft_for[i] = coin
        take(coin)
    needed = sum(amount for _, amount, _ in batch)
    have = sum(_amount(c) for c in selected)
    for coin in coins:
        if have >= needed:
            break
        if (coin["txid"], coin["vout"]) in selected_outpoints or _amount(coin) == 0:
            continue
        take(coin)
        have += _amount(coin)
    if have < needed:
        raise RuntimeError("insufficient token balance: %d < %d" % (have, needed))

    outputs = []
    for i, (address, amount, commitment) in enumerate(batch):
        token = {"category": category, "amount": amount}
        if commitment is not None:
            token["nft"] = nft_for[i]["tokenData"]["nft"]
        outputs.append({address: {"amount": value, "token": token}})

    # Change: the fungible remainder and every selected NFT not sent, one
    # output each (a first address for the first, fresh ones after it).
    change_addresses = [change_address]
    change_amount = have - needed
    sent = {(c["txid"], c["vout"]) for c in nft_for.values()}
    kept = [c["tokenData"]["nft"] for c in selected
            if c["tokenData"].get("nft") and (c["txid"], c["vout"]) not in sent]
    for i, nft in enumerate(kept):
        if i >= len(change_addresses):
            change_addresses.append(rpc("getrawchangeaddress"))
        token = {"category": category, "nft": nft}
        if i == 0 and change_amount:
            token["amount"] = change_amount
        outputs.append({change_addresses[i]: {"amount": value, "token": token}})
    if not kept and change_amount:
        outputs.append({change_address: {"amount": value,
                                         "token": {"category": category, "amount": change_amount}}})

    inputs = [{"txid": c["txid"], "vout": c["vout"]} for c in selected]
    raw = rpc("createrawtransaction", inputs, outputs)
    funded = rpc("fundrawtransaction", raw)
    signed = rpc("signrawtransactionwithwallet", funded["hex"])
    if not signed.get("complete"):
        raise RuntimeError("the wallet did not sign: %s" % signed.get("errors", signed))
    txid = rpc("sendrawtransaction", signed["hex"])

    # Track the batch locally: the spent coins leave, the change outputs join.
    tx = T.parse(bytes.fromhex(signed["hex"]))
    spent = {(vin[0][::-1].hex(), vin[1]) for vin in tx.vin}
    coins[:] = [c for c in coins if (c["txid"], c["vout"]) not in spent]
    change_scripts = {bytes.fromhex(rpc("getaddressinfo", a)["scriptPubKey"]) for a in change_addresses}
    for vout, (_, script) in enumerate(tx.vout):
        try:
            token_data, locking = parse_prefix(script)
        except ValueError:
            continue
        if token_data is not None and locking in change_scripts:
            coins.append({"txid": txid, "vout": vout, "tokenData": token_data.to_json()})
    return txid
