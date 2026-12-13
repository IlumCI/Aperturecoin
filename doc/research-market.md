Research market: proof of measured improvement (specification draft)
===================================================================

Status: **specification draft.** Nothing in this document is implemented. This
replaces the previous draft of this file, which specified the same mechanisms
but funded them from inflation and gated model activation on a human.

The loop's mapping onto the chain, the promotion rule and the build order are
planned in `doc/autoresearch.md`.

The purpose of this market is narrow and concrete: **pay for measured
improvement, and pay for nothing else.** A round that does not improve the
record earns nothing. A round that improves the record by a margin the
evaluation cannot distinguish from noise earns nothing either.

The change from the previous draft
----------------------------------

| | Previous draft | This draft |
|---|---|---|
| Funding | 10% of the block subsidy, ramping to 25% | Revenue first, subsidy as a floor (`doc/revenue.md`) |
| Model activation | Human-gated, at a height announced in a release | Automatic on the measured criterion; a human may roll back or change the spec |
| What the market pays for | Improvements to a protocol model, plus kernel and ML families | Measured improvement, with the pinned student as the primary family |
| The evaluation | Held-out problems chosen after the deadline | The same, plus a **continuous** metric for the student, and the repetition count and margin fixed in consensus |

The human-gate removal is the significant change. A forward gate makes the
chain's usefulness depend on one operator publishing a release, which is a
liability for something meant to be long-lived. The measurement already does
the safety work: the research tooling's own promotion decision rejected a
round that improved one task family and regressed another.

What this market does not do
----------------------------

- It does not compute a metric that consensus checks. **Consensus never runs
  an evaluation.** Whether an evaluation is correct rests on the committee and
  the dispute game. This is a trust assumption and it is stated as one.
- It does not pay for plans, ideas, or claims. Only for measured improvement.
- It does not pay for work on the protocol model's behalf by anyone other than
  the round's own participants.

Prior art, and what we take from it
------------------------------------

**Proof-of-Improvement** (Madrigal-Cianci and Chordia, "Probabilistic Audits
for Verifiable Training and Outcome Improvement in Decentralized Learning",
OpenReview phXKOiXC4x, ICLR 2026 submission; SSRN 6552219) is the closest
prior art to this document's central mechanism, and it states this market's
gap in its own words: *"prior Proof-of-Learning schemes focus only on the
process, failing to guarantee that the final model is actually better."* PoI
separates process verification - windowed commit-sample-reveal, Merkle roots
over parameter shards and step witnesses, committees replaying a random subset,
with detection probability exactly `δ(1) = αq` - from outcome verification,
using public randomness and a pre-declared test over a committed evaluation
root to certify milestone gains.

**The statistics have a sharp requirement.** The paired-bootstrap protocol
(Du, arXiv:2511.19794) trains baseline and candidate under identical
conditions across k seeds, records per-seed metric deltas, and analyses them
with BCa bootstrap intervals plus a sign-flip permutation test. Its finding
that matters: **with only three seeds, the protocol never declares
significance for gains of 0.6 to 2.0 points.** Those are exactly the sizes a
student round produces. So the repetition count and the significance threshold
are **consensus parameters**, not implementation choices. A market that lets
the proposer choose its own seed count is a market that pays for noise.

**Reward hacking is the normal case, not the exception.** One pre-registered
causal-contrast study found about **48% of rewarded false positives** in a
natural verifier were genuinely wrong code, with a task-cluster bootstrap
interval of [36.4%, 60.5%]. This is why the compliance gate below is a hard
gate, and why feedback to submitters is thresholded.

Architecture
------------

```
 coinbase ── research share ──► Research Pool (consensus balance)
                                     │  pays measured improvements
 sponsors ── bounty covenant ─────┐  │
                                  ▼  ▼
   Round:  commit ─► deadline ─► reveal ─► held-out draw ─► committee evaluation
                                                                          │
                                         settlement tx (≥ 5 of 7 committee) ◄┘
                                              dispute window ─► escalation ─► slashing
```

### 1. Research Pool (consensus)

- **Accrual.** The coinbase may claim at most
  `subsidy × (1 − dev_bps − research_bps) / 10000 + fees`. The research share
  is added to a pool balance kept in the chainstate, with undo data per
  block. It is not a UTXO, so no miner can spend it early.
- **Funding.** The pool is funded from **market revenue first**, with the
  subsidy share as a floor that shrinks as revenue grows
  (`doc/revenue.md`). The rule is in the chainstate, not in a policy: revenue
  received by the protocol is added to the pool, and disbursement draws from
  the pool.
- **Disbursement.** Only settlement transactions valid under section 4 can pay
  out. Payouts are limited per epoch (2,016 blocks) to
  `min(pool_balance × 20%, accrued in the previous epoch × 2)`.
- **Schedule.** `research_bps` is 250 at launch (the owner's choice; see
  `doc/economics.md`). Raising it restricts the coinbase further, so each
  step is a soft fork, and a step is planned rather than implied.

### 2. Families and challenges

A **family** is a long-running benchmark with a persistent record. Protocol
families are listed in `chainparams` and added or removed only by software
release, so there is no on-chain governance token.

| ID | Track | Submission | Held-out data | Metric |
|---|---|---|---|---|
| K0 | Kernels | Attack code against Assumption A1 and Fold (`doc/pouw-v3.md`) | Random sigma drawn from a later block hash | A break, paid a fixed bounty, not a record |
| K1 | Kernels | ApertureMatMul miner kernel | Random job batches and sigma from a later block hash, run on the protocol model | Correctness on all vectors, then tickets per second on the hardware class, median of the committee |
| K2 | Kernels | An int8 GEMM, attention or quantization kernel for a pinned operator spec | Random shapes and inputs from a later block hash | Exact or bounded-error correctness, then throughput, median of the committee |
| **M1** | **ML** | **A training round for the pinned student**: the spec's knobs, run from the pinned incumbent on the pinned corpus | A validation shard selected from a sealed pool index by a later block hash | **Held-out loss or bits per byte** (continuous - see below) |
| **M2** | **ML** | Compression or a language model under a size cap | Text appearing after the deadline in a pinned public feed; each committee member snapshots it independently and they must agree on the hash | Bits per byte |
| **M3** | **ML** | **A training recipe for the flagship** - code, config and process trace - run by the evaluator from scratch on a pinned train split within a FLOP budget | A validation shard from a sealed pool index | The flagship's task score against the pinned graders |

### Which family's result becomes the model

The families compete for the chain's model, and the competition's rules are
the part that has to be written down, because the families do not share a
metric:

- **Eligibility.** Only a family whose submission *is* a model can win: the
  protocol families that produce a weights root. A kernel family's result
  (a faster kernel, a broken assumption) is paid for but never adopted as
  the model, however large its improvement.
- **The measure is each family's own.** A candidate is scored by its
  relative improvement over its family's record - `(record - score) / record`
  for a lower-is-better metric, the mirror for higher-is-better
  (`RelativeImprovement`, `src/research/pool.cpp`). That is what makes the
  tracks comparable: a family's score is only ever compared with its own
  history, never with another family's absolute number.
- **The margin still applies.** A settlement is only valid if it beats its
  family's record by the family's significance margin, so a candidate has
  already cleared its own noise floor before it competes across families.
- **The chain's own held-out gate is the final word.** Different families
  evaluate on different held-out data, so the cross-family comparison is a
  *screening*, not a decision: the candidate is adopted only after the
  chain's pinned held-out evaluation (the epoch's `eval_root`) passes it.
  That field is not in the spec yet, and the adoption rule cannot be
  complete without it.
- **Ties.** The earlier settlement wins; at equal settlement heights, the
  lower round id.

The epoch's corpus is the adopted round's corpus, so the settlement has to
carry the corpus root (it currently carries the result root and the inputs'
commitment only). That is a settlement field to add with the adoption rule.

**M1's metric is continuous, and that is not a detail.** The pinned student is
at most about 0.5B parameters. A model that size scores near the floor on the
code benchmarks - the published figure for a 0.5B-class code model is
LiveCodeBench pass@1 of about 2.0 - so a binary pass/fail metric cannot
distinguish a real improvement from noise. A sign test over a metric with no
resolution is a coin flip dressed as science. M1's metric is therefore
**held-out loss, or bits per byte**, which has resolution at any scale.
Pass-rate is reported, but it does not gate.

M1 and M3 are the two halves of the lineage: M1 is the small substrate that
trains on-chain and improves in continuous terms; M3 is the flagship that
carries capability and is judged by the pinned graders that already exist in
the research tooling.

**Sponsor challenges** are permissionless and funded only by the sponsor's
bounty covenant, using the same settlement machinery. Self-dealing there
moves only the sponsor's own money. Sponsors commit to `H(heldout || salt)`
together with a bond and forfeit it if they do not reveal.

Each challenge round is recorded on chain as a challenge NFT (category = round
ID) whose commitment holds:

```
family_id | spec_hash | evaluator_image_digest (OCI sha256) | budget |
submit_deadline | reveal_deadline | heldout_rule | record_ref | payout_rule
```

### 3. Round lifecycle

1. **Commit.** The submitter posts
   `OP_RETURN "APSC" <round_id> <commitment>`, paying an anti-spam fee,
   before `submit_deadline`, where the commitment is the round's *inputs'*
   commitment: a hash of one canonical encoding of the corpus's root, the
   incumbent's root, the optimizer's constants, the seed, the number of
   repetitions and the significance margin. Everything after the `OP_RETURN`
   is a push, so the output is provably unspendable - an output that could
   be spent would let the commitment be put back into the chain's data,
   which would make the commit meaningless.

   The corpus is off chain: it is content addressed by the root the
   commitment carries, and a verifier fetches it by that root and checks the
   hash. The corpus's own canonical encoding is fixed width throughout - the
   count, then each sequence's length, then its token ids - so the encoding
   has exactly one reading.

   **The commitment is a Merkle root, not the hash of the flat list.** The
   proof of work's block has to carry the batch it trains on, and a node has
   to check that the batch is in the corpus. With a flat hash, checking one
   sequence means downloading the whole corpus; with a Merkle root over the
   sequences, the block carries the sequence and its membership proof, and
   the node checks the proof against the root the spec commits to. The tree
   is padded to a power of two with the zero hash, so its shape - and so
   which side of each pair a leaf sits on - follows from the leaf's index and
   the length of the proof, and a proof of the wrong length simply does not
   reproduce the root.

   The same machinery serves the committee's sampled re-execution: it can
   re-execute a random subset of the corpus's sequences with their proofs,
   rather than the whole corpus.
2. **Reveal.** Before `reveal_deadline` the submitter publishes the bundle and
   the salt. A bundle contains the code, its config, the process trace and a
   license. Unrevealed bundles are dropped.
3. **Held-out draw.** The seed is the hash of block `reveal_deadline + 6`.
   Protocol families derive their held-out selection from the seed.
4. **Committee.** k = 7 evaluators are sampled from the registry (section 5)
   using the seed.
   - Each runs the pinned image, without network access, on the reference
     hardware class. The run is deterministic: fixed seeds, and a fixed
     reduction order for every operation that can overflow.
   - Each evaluator signs `(round_id, ranked results, scores, heldout_hash)`.
   - Throughput metrics are the median of the committee; outliers are
     discarded and must fall within the family's tolerance.
5. **Settlement.** A settlement transaction carrying at least 5 of the 7
   sampled signatures pays out according to `payout_rule`. It then waits out a
   dispute window of 144 blocks before its outputs mature.
6. **Dispute.** Any submitter or registered evaluator can post a dispute bond
   within the window. A new committee of 3k is sampled from the seed at the
   dispute block, excluding the first committee.
   - Its 2/3 result replaces the original settlement.
   - First-committee signers on the losing side are slashed.
   - A dispute that fails forfeits its bond to the committee.

### The round's own determinism

For M1 and M3, the committee does not trust the submitter's numbers; it
re-executes the round's steps and reproduces the candidate's weights. The
re-execution is exact because the round is integer-only arithmetic, and
because the spec pins the corpus, the incumbent, the knobs, the seed, **and
the number of repetitions and the significance margin**.

This is the mechanism that makes M1's continuous metric meaningful rather
than self-reported. It is also why the profile's determinism rules
(`doc/pouw-v3.md`, "Determinism requirements") are consensus-critical rather
than an implementation detail: a profile that is only approximately
reproducible makes the committee's reproduction a judgement call rather than
a byte comparison.

**The result is bound to the inputs.** A round's result is a model, not one
matrix, so the result's hash covers the whole set of trained matrices: the
profile, then each matrix's name, shape, scale exponents and values, in the
order they are given. The names are in the hash, so a reordering of the
matrices changes the hash rather than going unnoticed. And the commitment
the market settles on is a hash of that root together with the round's
inputs' commitment, so a result cannot be carried over from another round:
the weights would have to be reproduced from those other inputs, and the
binding says which ones.

**The gradients are not committed.** A verifier re-executes the round, so it
recomputes the gradients; committing them would put on chain data that
nobody needs and everybody would have to download.

**The incumbent's provenance is pinned.** A round's inputs commit two
things about the model it starts from: its root, which says which weights
the round trains, and the *result commitment* of the round that produced
it, which says where those weights came from. The chain's first model has
no producing round, and its provenance is all zeroes.

The two together are the difference between a model the chain trained and a
model somebody uploaded. A weight file has a hash and nothing else, and a
hash says nothing about how the weights came to be - which is the half of
Pearl that a hash cannot cover. A result commitment does: it names the
round whose inputs produced the weights, and the round's inputs name the
corpus the round trained on and the incumbent it started from, so the
provenance is a chain rather than an assertion. A verifier that walks it
back reaches the chain's first model, and every link was a round the
committee re-executed.

The chain's record of the rounds it accepted is the other half: the
result commitment names the round, and the chain's record says which rounds
it accepted and what their inputs were.

**The round's steps are pinned.** The re-execution is only a byte
comparison if the steps themselves are fixed, so they are:

- a step is the corpus's sequences in the corpus's order, one optimizer
  step per sequence: the sequence's forward and backward pass give the
  gradient, and the gradient gives one optimizer step;
- a round runs `repetitions` passes over the corpus;
- the optimizer's state belongs to the round, from its first step.

The corpus's order is pinned by the corpus's commitment, so the seed is not
part of the round's arithmetic: it is the committee's. The round trains the
transformer matrices and the decoder head; the embedding is left alone,
because its scale is an activation scale and not the power of two the
optimizer's rule speaks.

The re-execution puts the trained weights back into the model, so the next
step sees them, and the result is hashed over the trained matrices
themselves rather than over the model image - the image's own hashes are of
the incumbent and are stale after a round.

### 4. Settlement validity (consensus)

Consensus checks only what is cheap and objective:

- the round exists and its deadlines have passed;
- the committee membership is recomputed deterministically from the seed and
  the registry snapshot at `reveal_deadline`;
- the signature threshold is met (BIP340 signatures, one per member; batch
  verification is an optimization the settlement may take later);
- payouts follow `payout_rule` given the signed scores and the recorded
  previous record;
- the per-epoch pool limit is respected;
- dispute and maturity rules are followed.

**Consensus never runs an evaluation.** Whether an evaluation is correct rests
on the committee plus the dispute game. **This is a trust assumption: at least
2/3 of any sampled committee is honest.** It is backed by bonds and made
expensive to break by the economic-security bound in section 5. It is the same
limit every verifiable-ML system reaches (Verde, TOPLOC, staked inference).
Nakamoto consensus cannot verify ML training.

### 5. Evaluator registry

- An evaluator registers by creating a bond output with the marker `"APEV"`.
  The output carries the evaluator key and the hardware classes it declares.
- The bond vests over 4,032 blocks before the evaluator can be sampled.
  Unbonding takes 4,032 blocks.
- Sampling weight is proportional to vested bond. Splitting a bond across
  outputs changes nothing, because influence stays proportional to bond.
- **Economic-security bound.** The value settled per epoch must not exceed a
  third of the total vested bond. Per-epoch pool limits and sponsor-bounty
  caps are derived from it, so bribing a committee costs more than it can
  win.
- **Slashing is history-dependent.** A first loss in a dispute costs 10% of
  the bond, a second 30%, and equivocation 100%. Equivocation is proven on
  chain by two conflicting signed attestations.
- **Payment.** Evaluators receive 10% of each payout, plus sponsor fees.

### 6. Payout rule (protocol families)

- The winner is the best-scoring valid submission.
- Payment is made only if the score beats the family record by the family's
  minimum significance margin. The margin is set from evaluator repeat
  variance, so noise cannot win.

```
Δ        = relative improvement over the record
reward   = min( pool_epoch_budget × w_family , pool_epoch_budget × w_family × Δ / Δ_ref )
split    = 90% submitter, 10% committee
record  := winning score (with the round reference)
```

- **Credit for marginal contribution.** When a submission builds on a previous
  record holder's released code, 20% of its reward vests to the earlier record
  holder, so a shared record of improvements does not become hoarding.
- **K0 breaks** pay a fixed bounty. A break freezes the PoW parameters for
  review.

### 7. Anti-gaming requirements for evaluator images

- No network access, no credentials, and a read-only train split. The held-out
  data is mounted only after the submission's training phase ends.
- The budget (FLOPs, wall-clock, memory) is enforced by the harness, and
  required components are checked against the spec.
- **Feedback is thresholded**: submitters see pass or fail plus their rank,
  never per-example scores. The measured rate of rewarded false positives in a
  natural verifier - about 48% - is the reason.
- **Exploit bounty.** Anyone who demonstrates an evaluator exploit is paid
  from the pool. The family's records set through that exploit are rolled
  back, and the image is re-pinned.
- The process trace is stored with the submission and can be audited in a
  dispute.

### 8. Scope

Challenges on chain are permissionless. Evaluators choose what they run.
Reference evaluator software refuses families and sponsor rounds whose spec
matches the published exclusion list: biological, chemical, nuclear and
radiological weapons uplift, cyber-offense against third parties, and removal
of safeguards from deployed systems. A round no committee will evaluate cannot
settle. Protocol families are defined in releases and stay within scope.

### 9. Agents as participants

- A **mandate** (`doc/agent-mandates.md`) caps an agent's spending on commit
  fees, dispute bonds and compute. Its owner can sweep it at any time.
- **Payments** (`doc/agent-payments.md`) buy compute or data from other
  agents atomically.
- **Tokens** (`doc/tokens.md`) represent shares in the rewards of a
  multi-agent team, with the split enforced by covenant.

Testnet gates for the subsidy ramp
----------------------------------

`RESEARCH_15` signalling starts only when all of these hold:

- at least 30 registered evaluators, on at least 3 hardware classes, with
  vested bonds;
- at least 8 settled rounds in every protocol family, with no unresolved
  dispute;
- at least one exploit-bounty cycle completed end to end, with rollback;
- the K0 bounty open for at least 4 weeks.

`RESEARCH_25` requires `RESEARCH_15` plus twice those counts.

Implementation plan
-------------------

1. **Consensus.** The pool balance in the chainstate, the coinbase limit, the
   epoch disbursement limit, and the revenue-first funding rule.
   Validation of the `APEV` registry, `APSC` commits and round NFTs.
   Validation of settlement and dispute transactions. Committee sampling.
2. **Evaluator.** `contrib/aperture-eval/`: a deterministic OCI runner with no
   network access and budget enforcement; a deterministic training profile
   with a fixed reduction order; committee attestation, and client code for
   disputes.
3. **SDK.** `aperture_sdk.research`, with commit and reveal, bundle building,
   and the mandate-funded agent flow.
4. **Families.** Specs and pinned images for K0, K1, K2, M1, M2 and M3.
5. **Tests.** Functional tests for: accrual and the coinbase limit; settlement
   with 5 of 7 signatures, and rejection of wrong members; a dispute that
   overrides the result and slashes; the epoch limit; an equivocation slash;
   and **a round whose candidate fails the committee's re-execution, so the
   committee's reproduction disagrees with the submitter's claim**.

Open items
----------

- **The committee-honesty assumption cannot be removed** on a proof-of-work
  chain without on-chain verification of ML, which does not exist at useful
  scales.
- **M2 depends on an external feed.** If committee members see different
  snapshots, the round does not settle.
- **Throughput metrics depend on hardware.** Families must name one hardware
  class, and results do not carry over between classes.
- **Miners can bias the committee seed by withholding a block**, at the cost
  of the block reward. The value at stake per round is capped below one block
  reward, or the seed is taken from a VDF over the block hash.
- **The significance margin must be set from measured evaluator repeat
  variance**, and it is a consensus parameter. Setting it by judgement makes
  the market pay for noise; setting it too high makes it never pay at all.
  Both failure modes are silent, which is why the round's promotion rate and
  score delta are published numbers (`doc/revenue.md`).
