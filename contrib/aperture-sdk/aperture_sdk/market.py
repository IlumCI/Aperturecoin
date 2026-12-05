# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The compute market: jobs with checkable results (doc/compute-market.md).

The market is a frequent batch auction (doc/batch-auctions.md) whose commodity
is not a fungible token but a *job*: the result of a pinned computation, which
the buyer can re-execute and check.

The pieces
----------

* **The credit.** The unit the buyer pays in: a fungible token category whose
  value is pegged to the dollar. Credits are minted only against a burn of
  SCIENCE: the minting capability is held in a covenant-locked output, and the
  covenant requires the minting transaction to burn SCIENCE (an unspendable
  output). Every credit in circulation is therefore backed by burned SCIENCE.

* **The job.** A pinned description of a computation. Its result is a token of
  the job's own category, an NFT whose commitment is the *result root*: the
  root of the result the buyer asked for. Because the computation is
  deterministic, the result root is known before anyone runs it, so the buyer
  can put it in the order and the provider's result is checked against it.

* **The orders.** The buyer posts a buy order that escrows the credits; the
  provider posts a sell order that holds the job's minting capability. Both
  are sealed Taproot outputs: the price and the job are hidden until
  settlement.

* **The settlement.** One transaction, one clearing price in the market's
  marker output, and the same price for both sides: the buyer's fill leaf
  checks that the provider is paid exactly quantity x price, and the
  provider's fill leaf checks the same number from the other side. That is
  what makes the price uniform without a consensus rule.

* **The escrow.** The buyer's credits sit in the order until the settlement.
  The provider cannot take them without delivering a result that matches the
  job's result root, and the buyer does not sign the settlement until it has
  re-executed the job and compared the bytes. An unfilled order can be
  cancelled and the escrow returned.

Prices are integers in credit base units per job.
"""

from test_framework.key import sign_schnorr
from test_framework.messages import COutPoint, CTransaction, CTxIn, CTxInWitness, CTxOut
from test_framework.script import (
    CScript, OP_1ADD, OP_1SUB, OP_CAT, OP_CHECKSIG, OP_DUP, OP_EQUALVERIFY, OP_GREATERTHANOREQUAL,
    OP_INPUTINDEX, OP_LESSTHANOREQUAL, OP_MUL, OP_NUMEQUAL, OP_NUMEQUALVERIFY, OP_OUTPUTBYTECODE,
    OP_OUTPUTVALUE,
    OP_OUTPUTTOKENAMOUNT, OP_OUTPUTTOKENCATEGORY, OP_OUTPUTTOKENCOMMITMENT, OP_RETURN, OP_SIZE,
    OP_SWAP, OP_TXOUTPUTCOUNT, OP_UTXOVALUE, OP_VERIFY, TaprootSignatureHash, taproot_construct,
)

from . import auction
from . import scriptnum
from .payments import NUMS_XONLY

#: The market's marker tag. The batch auction's is "APXP".
TAG = b"APXM"

def clearing_price_whole(bids, asks):
    """The market's price discovery for whole jobs.

    A job is one result, so it is filled by one provider: the renter's bid
    against the providers' asks. Both sides' prices are sealed on chain (the
    orders are), so this runs where the parties agree - the renter's client,
    or the miner that builds the settlement.

    `bids` is a list of (bid, renter) and `asks` a list of (ask, provider),
    with the prices in credit base units. The result is (price, provider) for
    the best pair: the cheapest ask that the highest bid covers.

    Two properties matter for the on-chain part. The price is one price, so
    the fill cannot discriminate between the sides - and with one fill per
    job there is nobody to discriminate against. And the pairing is chosen
    by whoever builds the settlement, which the batch auction leaves to the
    miner as well (doc/batch-auctions.md, "Not enforced, and documented as
    such").
    """
    best = None
    for bid, renter in sorted(bids, key=lambda b: -b[0]):
        for ask, provider in sorted(asks, key=lambda a: a[0]):
            if ask <= bid:
                if best is None or ask < best[0]:
                    best = (ask, renter, provider)
                break
    return best if best is not None else (None, None, None)


#: The rate: how many satoshis of SCIENCE one credit redeems for. It is a
#: protocol constant, not a market price, which is what makes the peg a peg
#: rather than a floating rate: the reserve's orders are fixed at this rate,
#: so every credit in circulation has exactly this much SCIENCE behind it.
#: 1000 satoshis is a credit at the scale of a dollar, which is what the
#: credit is meant to be.
PEG_RATE = 1000

#: The reserve's order: the buy order that redeems the credits for SCIENCE.
#: It is an ordinary order of the batch auction (doc/batch-auctions.md) with
#: the credit category as the commodity - the treasury escrows SCIENCE and
#: buys the credits back - and it is fixed, so that the minting covenant can
#: pin its script.
def ReserveOrder(category_hex, quantity, owner_xonly, owner_spk, rate=PEG_RATE):
    """The reserve's order: it holds SCIENCE and buys the credits back."""
    return auction.Order("buy", category_hex, quantity, rate, owner_xonly, owner_spk)


def marker_prefix():
    """The marker of a market settlement: OP_RETURN "APXM".

    It carries no category: the job's result and the credit are different
    categories, and several providers may hold a minting capability for the
    same job, so the marker identifies the market and the price, and the
    leaves identify the rest.
    """
    return bytes([OP_RETURN, len(TAG)]) + TAG


def marker_script(price):
    p = scriptnum.encode(price)
    return CScript(marker_prefix() + bytes([len(p)]) + p)


def _marker_check():
    """Check that the last output is this market's marker for the price on the stack.

    The price stays on the stack: this tree's OP_SIZE does not pop its operand,
    which is what makes the check reusable.
    """
    return [OP_DUP, OP_SIZE, OP_SWAP, OP_CAT, marker_prefix(), OP_SWAP, OP_CAT,
            OP_TXOUTPUTCOUNT, OP_1SUB, OP_OUTPUTBYTECODE, OP_EQUALVERIFY]


class CreditMint:
    """The credit minting output: the minting capability, locked to the reserve.

    The covenant is checked when the output is spent, that is, in the minting
    transaction: the output right after the minting input must be the reserve's
    order and must hold at least `reserve_min_sats` of SCIENCE.

    The reserve's order is a *fixed* order (a fixed quantity and a fixed
    limit), so its script is a constant and the covenant can pin it. That is
    what makes the lock auditable: anyone can check that a mint left SCIENCE
    behind against the credits it issued.

    The lock is not a guarantee that the issuer is honest - the issuer holds
    the minting capability and could mint without backing. It is the issuer's
    own accounting, on chain, where the trust in the issuer's credit is
    exactly the trust this chain has chosen to take (doc/revenue.md, "Who is
    on the hook for the credit").
    """

    def __init__(self, owner_xonly, reserve_script, reserve_min_sats):
        self.reserve_min_sats = reserve_min_sats
        self.covenant = CScript([
            OP_INPUTINDEX, OP_1ADD, OP_OUTPUTBYTECODE, bytes(reserve_script), OP_EQUALVERIFY,
            OP_INPUTINDEX, OP_1ADD, OP_OUTPUTVALUE, reserve_min_sats, OP_GREATERTHANOREQUAL,
        ])
        cancel = CScript([owner_xonly, OP_CHECKSIG])
        self.info = taproot_construct(NUMS_XONLY, [("mint", self.covenant), ("cancel", cancel)])

    @property
    def script_pubkey(self):
        return self.info.scriptPubKey

    def control(self, name):
        leaf = self.info.leaves[name]
        return leaf, bytes([leaf.version + self.info.negflag]) + self.info.inner_pubkey + leaf.merklebranch

    def mint_witness(self):
        """The witness of the mint: the covenant leaf is satisfied by the burn."""
        leaf, control = self.control("mint")
        return [bytes(leaf.script), control]

    def cancel(self, outpoint, spent_output, owner_privkey, destination, fee):
        """Take the minting capability back, without minting."""
        tx = CTransaction()
        tx.nVersion = 2
        tx.vin = [CTxIn(COutPoint(int(outpoint[0], 16), outpoint[1]))]
        tx.vout = [CTxOut(spent_output.nValue - fee, CScript(bytes(destination)))]
        leaf, control = self.control("cancel")
        sighash = TaprootSignatureHash(tx, [spent_output], 0, 0, scriptpath=True, script=leaf.script)
        tx.wit.vtxinwit = [CTxInWitness()]
        tx.wit.vtxinwit[0].scriptWitness.stack = [sign_schnorr(owner_privkey, sighash), bytes(leaf.script), control]
        tx.rehash()
        return tx


class BuyOrder:
    """The buyer's order: the credits escrowed, the job and the price hidden.

    The escrow is the offer: the credits in the order are exactly what the
    provider is paid, so the settlement's price is fixed by the escrow and the
    buyer's limit is a ceiling on it.
    """

    def __init__(self, result_root, credit_category_hex, quantity, escrow, max_price, owner_xonly, owner_spk):
        self.result_root = result_root
        self.credit_category = credit_category_hex
        self.quantity = quantity
        self.escrow = escrow
        self.max_price = max_price
        self.owner_spk = bytes(owner_spk)
        fill = CScript([
            OP_DUP, max_price, OP_LESSTHANOREQUAL, OP_VERIFY,
            *_marker_check(),
            # My output carries the result: my script, and the result root
            # the buyer pinned. The result's identity is its commitment, so the
            # category is the issuer's business - which is what lets several
            # providers deliver the same job.
            OP_INPUTINDEX, OP_OUTPUTBYTECODE, self.owner_spk, OP_EQUALVERIFY,
            OP_INPUTINDEX, OP_OUTPUTTOKENCOMMITMENT, result_root, OP_EQUALVERIFY,
            # The provider's output (the one after mine) carries exactly the
            # credits: quantity times the clearing price, of the credit
            # category, and no more than the escrow. The price is duplicated
            # before the multiplication, because the comparison consumes it.
            OP_DUP, quantity, OP_MUL,
            OP_INPUTINDEX, OP_1ADD, OP_OUTPUTTOKENAMOUNT, OP_NUMEQUALVERIFY,
            OP_INPUTINDEX, OP_1ADD, OP_OUTPUTTOKENCATEGORY, bytes.fromhex(credit_category_hex)[::-1],
            OP_EQUALVERIFY,
            OP_DUP, escrow, OP_LESSTHANOREQUAL, OP_VERIFY,
        ])
        cancel = CScript([owner_xonly, OP_CHECKSIG])
        self.info = taproot_construct(NUMS_XONLY, [("fill", fill), ("cancel", cancel)])

    @property
    def script_pubkey(self):
        return self.info.scriptPubKey

    def control(self, name):
        leaf = self.info.leaves[name]
        return leaf, bytes([leaf.version + self.info.negflag]) + self.info.inner_pubkey + leaf.merklebranch

    def fill_witness(self, price):
        leaf, control = self.control("fill")
        return [scriptnum.encode(price), bytes(leaf.script), control]

    def cancel(self, outpoint, spent_output, owner_privkey, destination, fee):
        """Reclaim the escrow: the buyer takes the credits back, the job unfulfilled."""
        tx = CTransaction()
        tx.nVersion = 2
        tx.vin = [CTxIn(COutPoint(int(outpoint[0], 16), outpoint[1]))]
        tx.vout = [CTxOut(spent_output.nValue - fee, CScript(bytes(destination)))]
        leaf, control = self.control("cancel")
        sighash = TaprootSignatureHash(tx, [spent_output], 0, 0, scriptpath=True, script=leaf.script)
        tx.wit.vtxinwit = [CTxInWitness()]
        tx.wit.vtxinwit[0].scriptWitness.stack = [sign_schnorr(owner_privkey, sighash), bytes(leaf.script), control]
        tx.rehash()
        return tx


class SellOrder:
    """The provider's order: the job's minting capability, held until the fill.

    The fill leaf requires the clearing price to be at least the provider's
    minimum and the provider to be paid exactly quantity x price in credits.
    The result itself is checked by the buyer's leaf: the provider cannot take
    the credits without delivering the result the buyer pinned.
    """

    def __init__(self, job_category_hex, credit_category_hex, quantity, min_price, owner_xonly, owner_spk):
        self.job_category = job_category_hex
        self.credit_category = credit_category_hex
        self.quantity = quantity
        self.min_price = min_price
        self.owner_spk = bytes(owner_spk)
        fill = CScript([
            OP_DUP, min_price, OP_GREATERTHANOREQUAL, OP_VERIFY,
            *_marker_check(),
            OP_INPUTINDEX, OP_OUTPUTBYTECODE, self.owner_spk, OP_EQUALVERIFY,
            # I am paid exactly quantity times the clearing price, in credits.
            OP_DUP, quantity, OP_MUL,
            OP_INPUTINDEX, OP_OUTPUTTOKENAMOUNT, OP_NUMEQUALVERIFY,
            OP_INPUTINDEX, OP_OUTPUTTOKENCATEGORY, bytes.fromhex(credit_category_hex)[::-1], OP_EQUALVERIFY,
        ])
        cancel = CScript([owner_xonly, OP_CHECKSIG])
        self.info = taproot_construct(NUMS_XONLY, [("fill", fill), ("cancel", cancel)])

    @property
    def script_pubkey(self):
        return self.info.scriptPubKey

    def control(self, name):
        leaf = self.info.leaves[name]
        return leaf, bytes([leaf.version + self.info.negflag]) + self.info.inner_pubkey + leaf.merklebranch

    def fill_witness(self, price):
        leaf, control = self.control("fill")
        return [scriptnum.encode(price), bytes(leaf.script), control]

    def cancel(self, outpoint, spent_output, owner_privkey, destination, fee):
        """Take the minting capability back, the job unfulfilled."""
        tx = CTransaction()
        tx.nVersion = 2
        tx.vin = [CTxIn(COutPoint(int(outpoint[0], 16), outpoint[1]))]
        tx.vout = [CTxOut(spent_output.nValue - fee, CScript(bytes(destination)))]
        leaf, control = self.control("cancel")
        sighash = TaprootSignatureHash(tx, [spent_output], 0, 0, scriptpath=True, script=leaf.script)
        tx.wit.vtxinwit = [CTxInWitness()]
        tx.wit.vtxinwit[0].scriptWitness.stack = [sign_schnorr(owner_privkey, sighash), bytes(leaf.script), control]
        tx.rehash()
        return tx
