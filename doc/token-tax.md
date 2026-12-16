The treasury tax on tokens
==========================

Status: **design for decision, 2026-12-16. Nothing implemented.** This
document answers phase 2 of doc/token-launch.md: whether the token layer's
transfer accounting can carry a tax, which tax, and at what rate. Every rule
below is written against the code as it is, and each one says exactly where it
would be checked.

What the tax is for
-------------------

A token project uses the L1 for its ledger, its block space, its UTXO set and
- through the market - its verified compute. The tax is the L1's share of that
use. doc/token-launch.md names the destination: the research pool that pays
for the flagship's training.

Note what is already paid: a token transaction pays an ordinary fee to the
miner, like any other. The tax is on top of that fee, so it has to buy
something the fee does not: a claim on the project's success, or a price on
creating a category at all.

The chain already levies its emission: 250 bps of the subsidy to the research
pool and 150 bps to the development fund (until the first halving),
`src/chainparams.cpp`. The token tax would be the first levy on activity
rather than on emission.

Where it can be enforced
------------------------

Every non-coinbase transaction's tokens pass through `CheckTokenConservation`
(`src/consensus/tx_verify.cpp`), called from `Consensus::CheckTxInputs`. It
already parses every input's and output's token prefix and holds, per
category: the genesis set (index-0 inputs), the fungible sums in and out, the
minting capabilities in, and the NFT outputs. A check on where value goes is a
few lines in that pass, not a new subsystem.

Two facts constrain it:

- **The parameters are not there.** `CheckTxInputs` receives the spend height
  but not `Consensus::Params`, so a rate or a treasury script would have to be
  threaded in - the first consensus parameter used at transaction level (the
  development fund and the research share are checked at block level, in
  `validation.cpp`). That is a small signature change with a wide test.
- **The coinbase cannot carry tokens** (`bad-txns-coinbase-token`), so the tax
  cannot ride the coinbase like a research payout does. It must be an output
  of the token transaction itself.

Because the mempool runs the same `CheckTxInputs`, a rule there covers
relay, mining and validation at once.

What can be taxed
-----------------

For a category `c` in a transaction, write `in(c)` and `out(c)` for the
fungible sums and `genesis(c)` when an index-0 outpoint of `c` is spent.

### A. The genesis toll - SCIENCE, once per category

> For each category that appears in the outputs and has a genesis input, the
> transaction must pay `toll = subsidy(spend height) x bps / 10000` to the
> treasury script.

- **Check:** in `CheckTokenConservation`, after the output pass:
  `genesis_created = genesis x output categories`; sum the plain outputs whose
  `scriptPubKey` is the treasury script; require the sum to be at least
  `toll x |genesis_created|`.
- **No bypass:** a category first appears in exactly one transaction, and that
  transaction spends `(category, 0)`.
- **What it touches:** the wallet's `tokengenesis` must pay the toll, and so
  must every raw genesis builder - the SDK's `genesis` wraps the RPC, but
  `feature_tokens.py` and `test_token.py` build raw ones.
- **What it buys:** a launch costs something, once. It does not scale with the
  project's success, and it does not tax use.
- **Status (2026-12-16): implemented.** `nTokenTollAmount` in
  `Consensus::Params`, paid to `treasuryScript`, checked in
  `CheckTokenConservation` (`bad-txns-token-toll`); the wallet's
  `tokengenesis` pays it, and `feature_tokens.py` covers both the rejection
  and the payment. Mainnet carries 0.05 SCIENCE and an empty treasury script,
  so it is inactive until the script is set. The amount is flat rather than a
  share of the subsidy: the wallet needs it without the subsidy schedule, and
  a service price should not decay with the halvings.

### B. The issuance tax - the project's token, per category

> When a transaction creates fungible supply of `c` (genesis, or a minting
> capability in the inputs), the treasury must receive at least
> `bps / 10000` of what was created, as a token output of `c`.

- **Check:** `created = out(c) - in(c)` when positive (`in` is 0 at genesis),
  and `treasury` is the amount of `c` in outputs paying the treasury script.
  The rule is `treasury x 10000 >= (created - treasury) x bps`: the treasury
  gets its share of what the project keeps, and the treasury's own output is
  not taxed again. The amounts are the ones the conservation rule already
  computes.
- **Covers every mint:** the only ways to create supply are genesis and a
  minting NFT, and both are taxed. Transfers, splits and burns pay nothing;
  the minting coin's pre-existing amount is not newly created, so it is not
  taxed.
- **What it buys:** a stake in every project, growing with the project.
  The treasury holds the token itself, so its value is the project's value.
- **Its problem:** the L1 has no exchange. Until project tokens have a
  market, the tax is inventory, not revenue. It also gives the treasury a
  position in every project - a venture fund, not a cash flow.
- **Interaction:** the chain's own credit rail (doc/compute-market.md) is a
  token category too, so it would be taxed. If the credit treasury is the
  same script, the rule is satisfied by the treasury's own flows; if not, the
  research treasury takes a cut of the compute market.

### C. The transfer tax - every transaction

> A share of every token output, or a flat SCIENCE toll per token-carrying
> transaction.

- **Why not:** it taxes use, which is the thing the token is for. It makes
  airdrops proportional to their recipient count, it charges the treasury for
  spending its own coins, and it prices a 1-unit move like a 1M-unit one. A
  token whose every move costs extra is worse than a database.
- The per-output version is at least proportional to a real cost (the UTXO
  set grows forever); if a cost is wanted, the ordinary fee already prices
  block space, and a dust rule prices the UTXO set.

### D. The settlement tax - SCIENCE, at the market

> A share of every project settlement's payout, taken when the market pays.

- Enforced where settlements are paid (`ComputePayout`, `src/research/pool.cpp`,
  and the coinbase check in `validation.cpp`), not in the token layer.
- It taxes the value the project's compute actually delivered, at the moment
  it is paid, in SCIENCE.
- It needs phase 3: project families, token pools and settlements.

Gas: a tax on every transaction
-------------------------------

The owner's proposal: an ultra-low tax on transactions that acts as gas.

The ordinary fee is already gas - a market fee, paid to the miner, voluntary
only in name because block space enforces it. What a protocol gas tax adds is
a split: a share of that fee, or a floor under it, that consensus routes to
the L1 instead of the miner.

**The arithmetic decides the intent.** The research share is 1.25 SCIENCE per
block - 900 SCIENCE a day at 120 s blocks. A 1,000-satoshi toll on 10,000
transactions a day is 0.1 SCIENCE a day, a ten-thousandth of that. Even a busy
chain - 1,000 transactions a block - at 1,000 satoshis a transaction yields 7.2
SCIENCE a day, under 1% of it. Matching the research share at that volume would
take a 125,000-satoshi toll, 500 times the minimum relay fee of a typical
transaction. So gas is a principle or a floor, never funding at a rate a user
would not notice; there is no rate that is both ultra-low and material.

Three shapes:

### G1. The per-transaction floor

> For each non-coinbase transaction, the coinbase pays `toll` to the treasury;
> the miner's claimable reward is reduced by `toll` per transaction.

- **Where:** the coinbase check (`validation.cpp`) and the block template
  (`miner.cpp`) - the same place as the development fund output. No token-layer
  rule. The mempool should mirror it, or miners include transactions that lose
  them money.
- **What it does:** a minimum fee. A miner includes a transaction iff its fee
  covers the toll; at exactly the toll the miner is indifferent and the L1
  takes it all. The treasury takes the floor.
- **Cost:** one treasury UTXO per block (fine), and every micro-transaction
  pays the floor forever - the token layer, built for many small outputs,
  feels it most.

### G2. The per-output state toll

> Each output created pays `toll`.

- **Justification:** an output is permanent UTXO-set growth, and the ordinary
  fee does not price it - the one real externality gas could address. This is
  the shape closest to EVM gas (pay for the state you take).
- **Cost:** it charges exactly what this chain's token layer does: many
  outputs, in airdrops, token dust and change. At an ultra-low rate that is a
  rounding error; at a rate that matters it is a charge on the design.

### G3. The fee share

> `bps` of each block's fees is paid by the coinbase to the treasury; the
> miner keeps the rest.

- **Where:** the coinbase check only - `nFees` is already computed there, and
  the reward cap (`blockReward`) already limits what the coinbase may pay.
- **What it does:** the L1 takes a cut of every fee - as close to gas as
  possible without changing what a user pays. No floor, no per-transaction
  outputs, no UTXO bloat, no miner cost (they keep the rest), and it scales
  with real use.
- **Rate:** 1,000 bps (10%) matches the committee share; 250 bps matches the
  research share.
- **Status (2026-12-16): implemented.** `nTreasuryFeeBasisPoints` and
  `treasuryScript` are `Consensus::Params`, checked in `ConnectBlock`
  (`bad-cb-treasury`), paid by the block template and reported by
  `getblocktemplate`; `feature_treasury_fee.py` runs it end to end. Mainnet
  carries 1,000 bps and an empty script: the share is inactive until the
  treasury script is set before launch.

**Recommendation:** if gas is wanted, G3 at 1,000 bps, and after launch rather
than in it - at launch the fees are negligible, and it touches the coinbase
accounting the launch leans on. G1 only if a fee floor is the point, and then
at a deliberate rate. G2 not while airdrops and token dust are the token
layer's design.

Where the money goes
--------------------

1. **A treasury script (UTXO).** A chain parameter, like the development
   fund's 2-of-3 P2WSH. Whoever holds the keys spends it. It is the smallest
   change and it needs a ceremony for the keys.
2. **The research pool's balance.** The pool is not a UTXO
   (`src/research/pool.h`): its balance is the subsidy accrued minus what
   settlements paid. A tax could be burned - an output provably unspendable -
   and credited to the pool's accrual, so the pool's future payout creates the
   coins the burn removed. That is the best-aligned destination and the
   biggest change: the pool's balance would depend on replayed token data,
   which the research registry already walks but the pool does not.
3. **A burn.** No keys, no parameter, no governance. It raises every holder's
   share and funds no research, which is a different tax than the one asked
   for.

The rate
--------

The chain's existing shares are the reference: research 250 bps, development
fund 150 bps, a committee 1000 bps of a reward.

- **The genesis toll** is a flat 0.05 SCIENCE (5,000,000 satoshis) per
  category - 10 bps of the launch subsidy - and it stays flat through the
  halvings. The range 0.01 to 0.5 SCIENCE is defensible; above that, launching
  experiments gets expensive.
- **The issuance tax** at 250 bps matches the research share: a project that
  mints a million units gives the pool twenty-five thousand.

An honest scale check: the research share alone is 1.25 SCIENCE per block,
about 328,500 SCIENCE a year at 120 s blocks. Millions of genesis tolls would
be needed to match one year of it, and an issuance tax is worth what the
tokens are worth. The tax is not a revenue source at launch. Its value is that
the L1 stops giving its ledger away, and the precedent is set while the rules
are still cheap to change.

Recommendation
--------------

1. **A: the genesis toll, 0.05 SCIENCE, to a treasury script - implemented**
   (inactive while the script parameter is empty). It is certain, it does not
   tax use, and it is a contained consensus change with an end-to-end test.
2. **D later:** the settlement tax, when project settlements exist. It is the
   tax that can matter, in the unit that matters.
3. **B only if you want the stake**, and only with the understanding that the
   treasury becomes a holder in every project it taxes.
4. **Not C.**
5. **Gas: G3, the fee share at 1,000 bps - decided and implemented.** It adds
   a protocol take without a floor or state; the treasury script is the one
   parameter still to set.

If A is chosen: the change
--------------------------

A bounded picture of the implementation, so the decision has a size:

- **`Consensus::Params`**: `tokenTreasuryScript` (empty means no toll) and
  `nTokenTollBasisPoints`. Mainnet sets the script at launch; regtest gets an
  override flag for the tests.
- **The plumbing**: `CheckTxInputs` passes the treasury script and the toll
  into `CheckTokenConservation` (the subsidy is already available from the
  spend height).
- **The check**: the few lines described under A - the genesis-created
  categories, the treasury's plain outputs, the comparison.
- **The wallet**: `tokengenesis` adds the toll output to its recipients.
- **The tests**: a unit test of the rule (no toll, a short toll, the wrong
  script, a token-carrying output not counted, two categories in one
  transaction) and a functional test (a raw genesis without the toll is
  rejected by the mempool with the rule's reject reason; the wallet's genesis
  is accepted and the treasury's balance grows).

What the owner decides
----------------------

- The mechanism: A alone, A and B, or D when it exists.
- Gas: G3 in the first upgrade, at 1,000 or 250 bps - or none, since it is not
  funding at any rate a user would not notice.
- The destination: a treasury script (and its keys), or the research pool's
  balance (a bigger change).
- The rate: 10 bps of the subsidy for A, 250 bps for B.
- Whether the credit rail is exempt in spirit - the treasury scripts can make
  it so without a special case in consensus.
