Autoresearch, integrated
========================

Status: **design draft.** The off-chain half of the loop exists
(`micromax/tools/ar` for the owner's training, `contrib/aperture-model/distill.py
plan` for the chain's own metric). The on-chain half - the settlement, the
registry and the epoch schedule - is not built.

This document is the plan for it. It takes the loop's discipline from
autoresearch and says what the chain keeps, what it drops, and how each piece
maps onto something the chain already has.

What we take, and what we do not
--------------------------------

Autoresearch's discipline, in the words of `micromax/tools/ar/program.md`:

- **one editable surface** - a typed knob schema, not a training script;
- **a fixed budget per experiment** - the same compute, the same data, the
  same count, so "keep" cannot mean "trained longer";
- **one scalar verdict with a decision** - KEEP / DISCARD / AMBIGUOUS - and an
  append-only ledger;
- **never ask the human whether to continue** - a queue keeps the machine
  busy and the human only sees promotions.

The chain keeps all four. What it does not keep:

- **The unbound metric.** This is autoresearch's known failure (issue #599):
  an agent could lower `val_bpb` without improving the model. The chain binds
  the metric twice over: the round's inputs are one canonical encoding whose
  commitment goes on chain, and the round is *replayable* - a verifier
  re-executes it and reaches the same weights bit for bit. A receipt says
  what produced a number; a replay says the number is not a claim at all.
- **The code-editing proposer.** The profile's code is consensus; no
  proposer may edit it. What a proposer may choose is the **plan**: the
  corpus, the incumbent, the optimizer's constants, the seed, the repetitions
  and the margin. This is a plan search, not a code search, and it is the
  honest name for what the chain's loop is.
- **The branch-and-reset ledger.** The chain's ledger is the chain. A
  promotion is a registry entry, not a git checkout.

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
   economic-security bound, and the bound follows from the bond.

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
