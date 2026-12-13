The chain's economics
=====================

Status: **a design statement and a map of what the code already enforces.**
The numbers in it are the ones in `src/chainparams.cpp` and
`src/research/`, cited where they are used. The legal question - whether
the coin is a security anywhere - is the owner's to settle with counsel, and
this document only states what the design does and does not promise.

What the coin is
----------------

ApertureCoin is the ledger, the market and the reward of one machine: the
flagship model's training. The model is open-weight, the compute is
contributed by miners with heterogeneous hardware, and the chain records who
did what work and pays for it.

There is no pre-mine: the genesis coinbase pays an unspendable
`OP_RETURN "SCIENCE"` output (`CreateGenesisBlock`, `src/chainparams.cpp`).
There is no token sale and no vesting schedule of that kind. Coins come into
existence in the coinbase of a block whose proof of work is the model's
training forward pass (`doc/pouw-v3.md`), and the only other destinations of
the coinbase are the development fund and the research pool, both of which
are code-enforced shares of the same subsidy.

Emission
--------

- The subsidy is 50 coins per block, halving every 1,051,200 blocks
  (`GetBlockSubsidy`, `src/validation.cpp`; about four years at the 120 s
  target).
- The development fund is 1.5% of the subsidy (150 basis points,
  `consensus.nDevFundBasisPoints`) and ends at the first halving
  (`nDevFundEndHeight`). It pays to a script fixed in the chain parameters.
- The research pool is a share of the subsidy set by
  `nResearchBasisPoints`. It is paid out only through settlements of
  research rounds, which the research market decides
  (`doc/research-market.md`).
- Transaction fees go to the miner's coinbase output, as usual.

The research pool's spend is deliberately not a tap: an epoch can spend at
most 20% of the pool's balance (`EPOCH_SPEND_BPS`) and at most twice what
the previous epoch accrued (`EpochBudget`, `src/research/pool.cpp`), so a
settled round cannot drain the pool faster than the pool earned.

The market
----------

Research is a market, not a grant. A round is committed, revealed, judged by
a sampled committee (7 members, 5 signatures, `nCommitteeSize` and
`nCommitteeThreshold`), settled with a payout, and held for a dispute window
before its outputs mature. Evaluators post bonds and vest for 4,032 blocks
(`nEvaluatorVesting`) before they can be sampled; a committee signer on the
losing side of a dispute is slashed, 50% of it burned (`SLASH_BURN_BPS`),
and a settlement pays the committee 10% of the round's share
(`COMMITTEE_SHARE_BPS`).

Where the value comes from
--------------------------

1. **The cost of the work.** The proof of work is a real training pass over a
   fixed corpus, so a coin's marginal cost is bounded below by the compute
   and energy spent to produce it. That is an anchor, not a price.
2. **The model as a public good.** The trained weights are pinned by the
   chain, and the model is open-weight. Anyone can use it without holding a
   coin, which is the point - and which also means the coin's demand is not
   derived from a licence to use the model.
3. **The market for research.** Settlements pay for measurable improvements,
   and the improvement is the payout's condition, not a promise.
4. **Scarcity of the block space.** The subsidy declines, so the long-run
   revenue is fees plus the research pool's value.

Nothing in (1)-(4) is a promise of profit, and the chain pays no yield.

Why it is not built as a yield product
--------------------------------------

The chain deliberately has no staking reward, no dividend, no buy-back and
no revenue share to holders. What a holder can do is what anyone can do:
hold it, spend it, or sell it. What earns coins is work - a block's training
pass, or a settled research round - and the work is paid for whether or not
the worker holds anything.

That is the design's answer to the "investment contract" question, and it is
an answer about the *design*, not a legal conclusion: no common enterprise
that takes money and promises profits from the efforts of others is offered.
Whether a given sale of the coin is a security is a question of law for each
jurisdiction, and it needs counsel. This document does not settle it.

What is not yet decided or built
--------------------------------

- **The research share is zero by default.** `nResearchBasisPoints` is 0
  unless `-researchbps` sets it; a launched chain that wants the research
  pool has to set it in its parameters. That is a launch decision.
- **The development fund's key ceremony.** The fund's script is a chain
  parameter, and the ceremony that produces it is the owner's.
- **The genesis block's timestamp and the first epoch's corpus**, which fix
  the starting point of the schedule.
- **The elastic block interval's ceiling and the dispute window's unit**
  (`doc/pouw-v3.md`), which change the market's timing assumptions.
- **Fee policy.** The subsidy carries the miner today; as it halves, the fee
  market has to carry more, and the mempool's policy is the chain's answer.

The unit economic question
--------------------------

The chain pays 50 coins per block for one stage's forward pass, while the
step's backward pass is paid from the research pool. As the flagship grows,
a forward pass costs more per token, and the subsidy halves on a fixed
schedule - so the share of the work the subsidy pays for falls unless the
coin's price rises. That is not hidden: it is the reason the research
market exists, and the reason a block's work is split into stages that a
small machine can run.
