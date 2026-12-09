Autoresearch, integrated
========================

Status: **the loop's on-chain half is built; its full market is not.** The
registry, the settlement rule, the bond and its seizure, the dispute game and
the pool's payout are in consensus (`src/research/`), and the off-chain half
is `micromax/tools/ar` for the owner's training and
`contrib/aperture-model/distill.py plan` for the chain's own metric. What is
not built is the market's remaining edges (the dispute's bond payout, an
experiment surface wider than the round's knobs) and the proposer that
generates hypotheses.

This document is the plan for it. It takes the loop's discipline from
autoresearch and says what the chain keeps, what it drops, and how each piece
maps onto something the chain already has.

What we take, and what we do not
--------------------------------

Karpathy's `autoresearch` (March 2026, MIT) is a small single-GPU training
repo with three files that matter: `prepare.py`, fixed, which holds the data
preparation, the dataloader and the `val_bpb` evaluator; `train.py`, the one
file the agent edits, holding the model, the optimizer and the loop; and
`program.md`, the human's instruction surface, which is where the "research
org" is actually programmed. The agent changes `train.py`, trains for a
fixed five wall-clock minutes, reads `val_bpb`, and either commits the win
or resets the loss - about a hundred experiments a night.

Its discipline, which we keep:

- **one editable surface** - in the original, a training file; in micromax,
  a typed knob schema (the proposer is a 3B-active model that cannot edit
  code, but it can fill a schema - and the chain's version is narrower still);
- **a fixed budget per experiment** - a fixed wall-clock time in the
  original, the same compute, data and count in micromax, so "keep" cannot
  mean "trained longer". The chain's budget is the round's own epoch window;
- **one scalar verdict with a decision** - KEEP / DISCARD / AMBIGUOUS - and an
  appendable ledger (the original's is git, ours is the chain);
- **never ask the human whether to continue** - a queue keeps the machine
  busy and the human only sees promotions.

What the chain does not keep:

- **The unenforced edit surface.** In the original, the "only edit
  `train.py`" rule is an instruction in `program.md`, not a sandbox, and the
  evaluator is imported by the file the agent edits - so the metric can be
  moved without the model improving (the failure micromax's program cites as
  issue #599). The chain binds the metric twice over: the round's inputs are
  one canonical encoding whose commitment goes on chain, and the round is
  *replayable* - a verifier re-executes it and reaches the same weights bit
  for bit. A receipt says what produced a number; a replay says the number is
  not a claim at all.
- **The code-editing proposer.** The profile's code is consensus; no
  proposer may edit it. What a proposer may choose is the **plan**: the
  corpus, the incumbent, the optimizer's constants, the seed, the repetitions
  and the margin. This is a plan search, not a code search, and it is the
  honest name for what the chain's loop is.
- **The branch-and-reset ledger.** The chain's ledger is the chain. A
  promotion is a registry entry, not a git checkout.

The one thing the original has that the chain does not: an agent that
*generates the hypotheses*. In the chain the hypothesis comes from whoever
pays for the round - the market - and the chain prices and records the
outcome rather than inventing the next idea.

The mapping
-----------

| `micromax/tools/ar` | The chain |
|---|---|
| `program.schema.json` (the typed knob surface) | `RoundInputs`' canonical encoding (`contrib/aperture-sdk/aperture_sdk/round.py`, `src/model/round.cpp`) |
| the proposer filling the spec | whoever commits a round (`OP_RETURN "APSC" <round_id> <inputs commitment>`), paying an anti-spam fee |
| the queue of pre-approved fallbacks | the mempool of committed rounds |
| the arbiter rendering the spec into the round | the node's deterministic re-execution (`run_round`, `replayround`) |
| the receipt (`spec, qids, graders, weights, real steps, seconds`) | the round's inputs commitment, the result root and the result commitment - all replayable, not merely bound |
| `promote.py`'s exact paired sign test | the settlement rule: the committee's held-out scores, the sign test, the family's margin |
| the compliance gate | the family's pinned evaluator image and the chain's policy rules |
| the append-only ledger | the registry, in the chainstate |
| a KEEP becoming the new baseline | the epoch schedule's next entry |

The last row is the one that matters most, and it is not autoresearch's: it
is where the promotion rule has to be decided.

How a promotion happens
-----------------------

**Decided: automatic.** The owner's rule is that a human is a bottleneck, so a
KEEP promotes without one. As in autoresearch, the decision is the measured
criterion's, and a human may roll back or change the spec - but nothing waits
for them.

That decides the shape of the epoch, and it is the opposite of the earlier
design:

- The epoch entry **names a round id**, and the node reads that round's
  accepted result from the registry at the activation height. The student is
  not a fixed value in the source; it is whatever the registry says that
  round produced.
- Consensus therefore **checks the registry** (open decision 1 below), so a
  block's validation depends on registry history. That is the price of
  automatic promotion, and it is paid deliberately.
- The `powV3RoundId` field that was removed from `Consensus::Params` because
  "a field nothing checks is a declaration" comes back **when the registry
  exists to check it** - not before. The check is `registry[round_id].result
  == spec.weights_root`: the round id is provenance, and the weights root is
  what consensus actually compares, so a wrong round id cannot activate a
  different model.

The guard rails that remain, and they are not human:

1. **The dispute window.** A settled result matures only after 144 blocks,
   and a dispute re-samples 3k evaluators and can replace it.
2. **The bond bound.** The value settled per epoch is at most a third of the
   vested bond, so capture costs more than it wins.
3. **A human rollback.** A release may change the spec or freeze the
   schedule; that is a brake, not a gate.
4. **The first epoch is pinned directly.** The chain's first student has no
   earlier accepted round to name, so its weights root is a fixed parameter.
   Automatic promotion applies from the second epoch on.

The bond
--------

The bond is the committee's collateral, and the literature is unusually clear
about what a bond has to do - and about what goes wrong when it is only a
deposit.

**What the research says.**

- **The verifier's dilemma.** Checkers have no dominant strategy to check:
  the game's only equilibrium is mixed, so a rational submitter cheats at
  random and a rational checker checks at random (Luu et al. 2015; opML,
  arXiv:2401.17555). The fix is not a bigger bond. It is a *designated*
  checker who must respond or be penalised - opML's attention challenge,
  Proof of Diligence's VRF-based proof that a watchtower actually executed
  the work (Sheng et al., AFT 2024), and the Randomized Attention Test
  (arXiv:2505.24393). A sampled committee member is already designated;
  what is missing is the penalty for not answering.
- **The optimal committee is the minimal feasible one.** The failure
  probability falls with stake and with the value at risk, but the optimal
  number of validators is the *smallest* that is feasible, not the largest
  (arXiv:2308.02880). Oversizing a committee buys cost, not safety.
- **The slash must cover the committee's cost.** In an optimistic-ML
  settlement the deposit has to be at least the committee's fee, which has
  to be at least its compute cost, or a lying submitter profits
  (OVIG, arXiv:2606.21045: `L >= F_K >= C_K`).
- **Delegated capital is efficient, if the stake is unique.** Restaking's
  savings over separate staked systems can grow like the square root of the
  number of positions, but reused collateral makes correlated slashes
  quadratic in breadth; unique stake keeps risk additive, and
  over-collateralisation bounds cascades (arXiv:2611.31700; Robust
  Restaking, ITCS 2025; arXiv:2505.24440).
- **Challenge periods are sized by censorship, not by the honest delay**
  (BoLD, arXiv:2404.10491) - on this chain the censorship analogue is a
  mining majority, so 144 blocks is an assumption to state, not a given.
- **Dispute rewards can be gamed** - the "hollow victory": the winner may
  not profit, so escrowed rewards and commit-reveal are needed
  (arXiv:2504.05094).

**What the chain can prove.** The seizure mechanism is not a free choice.
A tapscript cannot verify a signature over an attestation (OP_CHECKSIG is
over the transaction's sighash; there is no OP_CHECKSIGFROMSTACK and no
BLAKE3 opcode), so a script cannot prove equivocation. What the chain can
prove, it proves in consensus: equivocation is two conflicting signed
attestations in the chain's data, and a dispute's loss is the settlement's
own record. So seizure is a consensus rule, and the design choice is not
*whether* but *over what capital and with what fault rules*.

**The option adopted: the stacked bond.** Three layers, each covering a
different part of the risk, and each with a reason:

| Layer | What | Why |
|---|---|---|
| **Diligence** | a sampled member must attest by the deadline or be slashed out of the registry | the verifier's dilemma: without it the 7-member committee is 1-2 members in practice |
| **Self-bond** | a small, chain-tracked bond, seized for faults consensus proves (equivocation now, a dispute loss later) | the only seizure that is a check on everyone, and small keeps evaluating open to anyone |
| ~~**Underwriting**~~ | **dropped (owner, 2026-12-07): skip yield, keep earning** | a passive yield from an operator's work is the investment-contract shape, and the chain earns from work instead: mining, evaluation fees, the dev fund, market making |
| **Holdback** | the evaluator's unvested payouts are forfeitable | security that grows with the market's success without more capital |

**The sizing rule** follows from the literature rather than from taste: the
slash covers the committee's fee (`>= C_K`), the per-epoch settled value is
at most a third of the vested bond, and the committee is the smallest
feasible size. The bond's absolute number is therefore set *after* the
payout rule and the pool limit.

**The numbers (owner, 2026-12-07).** The significance margin is the 5%
convention (Q16 3277). A round's reward is 90% to the submitter and 10% to
the committee. A missed attestation costs 10% of the stake. The junior
tranche earns a 20% risk premium over the senior on its fee share. Each is
a named constant in `src/research/settlement.h`, so changing one is a
visible change to a consensus constant rather than a number buried in a
calculation.

**The counterfactuals** (a design is only as good as what happens when it
fails):

| Scenario | Promise bond (A) | Committee-seizable (B') | Chain-tracked (C) | Stacked bond |
|---|---|---|---|---|
| A member lies, no challenger | nothing happens | nothing unless the committee acts | nothing unless a dispute | the member's diligence stake and holdback are at risk; the result still needs a challenger |
| A member lies, challenged | bond not at risk | committee may seize | dispute may seize | dispute may seize |
| The committee itself is captured | bond stolen | bond stolen (self-defeating) | the record is wrong; the bond is a chain fact | the record is wrong; the bond is a chain fact; the underwriters lose too, so the pools police the operators |
| A sybil floods the registry | cheap | priced | priced | priced, and an underwriter has to back each one |
| The token collapses | no security | security collapses with it | same | same, plus the holdback is worthless |
| A fault rule has a bug | no harm | bonds lost at the committee's will | bonds lost by consensus | bonds lost by consensus |
| A holder wants in | no product | no product | no product | underwriting is the product |

The one thing the stacked bond does not fix is the last row's mirror: if
the token is worthless, no one underwrites, and the security is the small
self-bond again. That is a property of any bond denominated in the chain's
own asset, and the honest statement of it is that the security scales with
the chain's success - which is also the reason it is credible: an
underwriter is buying the thing it is securing.

**Legal.** Underwriting was the most securities-like arrangement of the
options - passive holders earning yield from a protocol's activity - and the
owner's decision to drop it removes that question. What remains is earned
income: mining, the evaluator's fee for work it performs, the dev fund and
market making. The GLaDOS buyback stays a private, discretionary purchase
rather than a published promise, because a promise of price support is the
investment-contract shape it would otherwise take.

The objects
-----------

**The program.** A round's inputs, already canonical: the corpus's root, the
seed, the incumbent's root and provenance, the optimizer's constants, the
repetitions, the margin. One hash of one encoding, so a round's plan is a
single value rather than a pile of fields that can be read two ways.

**The commit.** `OP_RETURN "APSC" <round_id> <inputs commitment>`, provably
unspendable, before the submit deadline. The commitment is the plan, and the
plan is what the round will be re-executed from.

**The reveal.** The bundle - the code, the config, the process trace, a
licence - and the salt, published before the reveal deadline. Unrevealed
bundles are dropped.

**The held-out draw.** A sealed pool of validation shards, indexed by a seed
that is the hash of a block *after* the reveal deadline. The proposer cannot
have seen the shard it will be scored on, and neither can the committee before
it is drawn.

**The settlement.** A transaction that pays the pool according to the payout
rule, carrying at least 5 of the 7 sampled committee signatures over
`(round_id, ranked results, scores, heldout_hash)`. It waits out a dispute
window of 144 blocks before its outputs mature. The signatures are BIP340;
they are the settlement's authorisation, and the payout rule is a covenant
over them.

**The registry.** Per family, the record: the best score, the round that set
it, the result root and the held-out root. It is chainstate with undo data,
so a reorg rolls it back with the blocks it came from.

**The epoch.** A chain parameter entry: the corpus root and length, the
student's weights root, the batch size, the seed and the optimizer's
constants. A new student is a new entry, never a change in an old entry's
meaning.

What is consensus, what is committee, what is market
----------------------------------------------------

| Layer | Decides | Trust |
|---|---|---|
| **Consensus** | the plan's encoding, the deadlines, the committee sampling from the registry snapshot, the signature threshold, the payout rule, the pool limit, the dispute window, the epoch parameters | none: every node checks it |
| **Committee** | that the round was re-executed correctly, and the held-out score | at least 2/3 of any sampled committee is honest, backed by bonds and the dispute game |
| **Market** | *what* to train: which corpus, which incumbent, which knobs | whoever pays |

Consensus never runs an evaluation. That is not a shortcut; it is the same
limit every verifiable-ML system reaches, and the chain's answer is the
committee plus the dispute plus replay.

The anti-gaming rules
---------------------

Each is a failure mode with a rule against it:

| Failure | Rule |
|---|---|
| the metric is unbound | the inputs' commitment plus replay (`replayround`) |
| the held-out set is optimised against | a sealed pool, drawn by a later block hash |
| the committee is captured or bribed | bonds, the economic-security bound (value settled per epoch at most a third of vested bond), the dispute's 3k re-sample, slashing |
| a record is hoarded | 20% of a reward vests to the earlier record holder whose work it builds on |
| noise wins | a continuous metric (bits per byte) and a margin set from evaluator repeat variance |
| a sponsor self-deals | it moves only the sponsor's own money |
| feedback is an oracle | submitters see pass/fail and their rank, never per-example scores |
| an evaluator is exploited | an exploit bounty, and the family's records set through the exploit are rolled back |

The epoch's plan
----------------

The chain's own epoch is one more round, and the same loop chooses its plan:
`distill.py plan` runs candidate plans through the round's loop, scores them
on a held-out set, and keeps only what the sign test promotes - with a receipt
per verdict in an append-only ledger. What it does not yet do is the on-chain
part: a committed plan, a committee's re-execution, a settlement.

Decisions
---------

Decided:

- The plan's surface is the round's typed inputs, not editable code.
- The metric is continuous (bits per byte) and the margin comes from repeat
  variance.
- The registry records a settled round's score and result.
- A new student is a new epoch entry, never a change in an old entry's
  meaning.
- Promotion is automatic: the epoch names a round, and the registry supplies
  the student. A human may roll back or change the spec, but nothing waits
  for them.
- The held-out set is sealed and drawn after the reveal.

Open, and the owner's to settle:

1. **Does the epoch check the registry?** Two shapes: (a) consensus pins only
   the student's weights root, and the round id is provenance that anyone can
   check against the registry off chain; (b) the epoch names a round id and
   consensus checks the root equals that round's accepted result. (b) makes
   every v3 block depend on registry history. (a) is the current code's
   shape, since a field nothing checks is a declaration. Recommendation: (a),
   with the round id in the release notes and the registry's record.
2. **Does the committee game run at launch?** A full 5-of-7 plus dispute
   needs external evaluators who do not exist yet. At bootstrap the committee
   is the project, which is disclosed, and the independent check is the
   buyer's own replay. The alternative is to gate the market on external
   evaluators, which delays it.
3. **The numbers:** bond size, the payout split, the dispute bond, the
   per-epoch pool limit, the family margins. Each follows from the
   economic-security bound, and the bound follows from the bond. The
   design they plug into is "The bond" above.

What is built, and what is not
-------------------------------

Built and tested:

- the attestation, the threshold check and the weighted committee sampling
  (`src/research/attestation.{h,cpp}`);
- the settlement and commit markers, the family record, the composed rule,
  the diligence rule (`src/research/settlement.{h,cpp}`);
- the evaluator registration, vesting and the registry snapshot
  (`src/research/evaluator.{h,cpp}`);
- the registry as a fold over per-block deltas, its storage in the block
  index database, its tip cache and the `getresearchstate` RPC
  (`src/research/registry.{h,cpp}`, `src/validation.cpp`);
- **the settlement rule in consensus**: a settlement is accepted only if its
  round was committed, the reveal window has passed, the committee drawn from
  the registry at the reveal deadline signed it with at least the chain's
  threshold, and it beats the family's record by the margin;
- **the epoch's student check**: if the epoch names a round, the student's
  weights root has to be that round's settled result (`powV3RoundId`);
- **the diligence rule**: the members that were drawn and did not attest are
  slashed out of the registry - their bond is out for good, and it cannot
  register again;
- **the bond's seizure**: a bond is a P2WSH over `OP_TRUE`, and the chain's
  rule is the whole authority over it. A registered bond is spent only as an
  unbond (after vesting, back to the owner named at registration, less a fee)
  or as a slash (with proof of equivocation - two conflicting attestations for
  one round, both signed by the holder - burning at least half). Registration
  is checked too: the bond output is a bond, and a bond registers once;
- **the dispute game's rules**: a dispute may be posted inside 144 blocks of a
  settlement, with a bond of its own; the resolution is the re-sampled
  committee's - drawn with the dispute block's hash, from the registry at that
  block, *without* the first committee - and it needs two thirds. The registry
  records both, and the resolution overturns or upholds the round's record.
  The losing side's bonds are slashed in the same block.

- **the research pool's accounting** (`src/research/pool.{h,cpp}`): the
  subsidy share, the pool's accrual as a closed form over the halving eras,
  its balance, the per-epoch budget `min(20% of the balance, twice the
  previous epoch's accrual)`, the relative improvement and the reward
  formula. The coinbase cannot claim the share, and the miner and the
  validator agree on that by construction (a functional test mines a block
  under a 10% share and checks the coinbase pays 45 of 50 SCIENCE).

Not built: **paying out of the pool**. The pool's balance is virtual - the
share is never created as a coin - so a payout either has to mint in a
non-coinbase transaction (an exemption to value conservation) or the pool has
to hold real UTXOs that a settlement spends. Both need the same thing the
bond needs: a consensus-tracked output whose spends ConnectBlock validates.
That is the shared design fork, and it is the next piece. The pool is
therefore **off on mainnet** (`nResearchBasisPoints = 0`) until the payout
exists: a share nothing can spend is a burn of the issuance, not a pool.

- **the dispute game, end to end** (`feature_research_dispute.py`): eight
  evaluators, a settlement of two drawn and one signing, the silent member's
  diligence slash, a dispute with its own bond, and a re-sampled committee of
  six - drawn with the dispute block's hash, without the first committee -
  overturning the round with four signatures. The first committee's signer is
  slashed and the disputer's bond survives. The SDK's `sample_committee` is
  the draw the test signs against, and a C++ unit test pins it against the
  node's.

- **the family rules are chain parameters**: each family's margin, pool
  weight, reference improvement and metric direction. A settlement for a
  family the chain does not name is invalid, so a family is a rule the chain
  carries rather than a number a submitter picks.

Also not built: the market's interface beyond the SDK and the CLI, and the
dispute's own bond payout beyond the slash. The family's metric and
margin are the same for every family in this first cut (bits per byte, lower
is better, the default margin); giving each family its own is a parameter
table, not a new mechanism.

The build order
---------------

1. **The settlement's encoding and its consensus rule.** The `APSS` marker,
   the BIP340 signature checks, the threshold, the deadlines, the pool limit.
2. **The registry.** Per family, in the chainstate, with the epoch's plan
   recorded.
3. **The epoch schedule.** The list of epochs, and the node's check that the
   active one is well formed.
4. **The dispute game.** The 3k re-sample, the bonds, the slashing.
5. **The SDK and the market's interface.** The proposer's tooling, the
   evaluator's, the sponsor's.

Steps 1 and 2 are what make a round's result a checkable fact; step 3 is what
lets the chain's own training move. The dispute (4) can follow the first
settlements, because the bond bound is what secures it, not the game's
completeness on day one.
