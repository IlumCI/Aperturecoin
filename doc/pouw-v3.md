ApertureMatMul v3: proof of useful work by model training (specification draft)
================================================================================

Status: **the proof of work is implemented; the round's activation is not.**
The consensus half of this document - the spec, the batch, the recomputed
panel and the ticket over it - is in the tree and regtest-verified
(`src/model/powv3*.{h,cpp}`, `test/functional/feature_pouw_v3.py`). The
pipeline-stage split, its boundary commitment and its schedule are implemented
in both implementations (`src/model/stage.{h,cpp}`,
`contrib/aperture-model/test/test_stage.py`) and the schedule is in consensus:
the epoch's spec fixes the stage count and the walk, the height demands the
stage, and the block carries that stage's boundary commitments. What is not yet
implemented is the chain's record of accepted rounds and the activation rule
that turns a round's result into the next epoch's incumbent.

**v3 is the chain's proof of work.** The inference workload that preceded it
is gone from the tree, and this document is what replaces it: **training
rounds whose output is measured**.

Read `doc/research-findings.md` first. It records the literature and the
deployed-market evidence, including two places where an earlier draft of this
document was wrong: the claim that mining *is* the training, and the shape of
the pinned model's quantization. The corrections are stated inline below
rather than hidden.

Three decisions were taken before this draft was written, and they are not
reopened here:

- **The chain's model is a public good.** Revenue from the compute market funds
  buyback-and-burn and the training fund. No contributor gets a claim on model
  revenue, so there is no model hoarding and no winner-takes-all capture.
  (`doc/revenue.md`.)
- **Model activation is automatic** on a measured-improvement criterion. A
  human may roll back and may change the spec, but does not gate each
  generation. A forward gate would make the chain's usefulness depend on a
  single operator, which is a liability for a long-lived chain.
- **The pinned model's size is a trade with verification.** An earlier draft
  pinned a student of at most about 0.5B parameters so that a validating node
  could re-execute it per block. The owner's decision makes the flagship's
  training the mined work, and the flagship is Felixitas-class: 18.5B
  parameters, about 1.3B active. That cannot be re-executed per block by every
  node, so the work is split into pipeline stages and the model-dependent
  check moves to the stage's holder and the committee (below). Every node still
  checks the cheap structure. This is the one place where the design trades
  absolute verification for scale, and it is stated as a trade rather than
  hidden.

Why this is not Pearl
---------------------

Pearl's `cuPOW` verifies that a matrix product was computed correctly and
never verifies that the matrices came from anything useful. Its reference
`mine()` generates uniformly random matrices, and the dominant mining software
contained no inference code at all
([arXiv:2606.04819](https://arxiv.org/abs/2606.04819)). A deployment of about
320,000 GPU-equivalents and 112 MW produced zero useful computation while
inflating budget GPU rental prices by about 38 percent for independent
researchers.

Two facts from that study drive this design.

1. **Provenance cannot be checked statistically.** Uniform random matrices have
   kurtosis 1.79 and quantized network weights 3.33, so a kurtosis test would
   catch Pearl's miner. Adversarial Gaussian sampling produces kurtosis 2.97 at
   no additional cost, which defeats the test. A statistic is not a proof.
   Provenance must come from a **commitment**, and usefulness must come from
   **measuring the output**.
2. **The difficulty hash cannot reward useful inputs.** Every candidate has
   the same probability of passing the target regardless of content, so no
   incentive for useful computation can live inside the difficulty check. The
   incentive has to live outside it.

The structure is inverted here. A chain that verifies that the *computation*
was correct and separately trusts that the *workload* was useful has two
claims and one check. v3 makes the
workload a commitment (the spec pins corpus, model and knobs) and makes the
usefulness claim an output measurement (the candidate model is scored on
held-out data the submitter could not have seen).

This is the same rule the research market already uses for the promotion
decision, and it is why provenance is not needed: **a proposal is paid for
because it measurably improved the record, not because of where it came
from.**

How v3 closes the gap the earlier draft left open
--------------------------------------------------

An earlier draft of this document claimed that "the miner's forward pass is
simultaneously the training computation and the proof-of-work ticket source",
and that "a miner cannot mine without doing the training", and then withdrew
the claim: the activation panel is supplied by the miner, and KW's hardness
holds for *any* left-hand matrix, so a miner could present a fabricated
panel and still produce a valid ticket.

**That withdrawal was itself wrong, and the mistake was in the reasoning
rather than in the claim.** The panel was unauthenticated because nothing
*recomputed* it. A panel that is unauthenticated is only a problem if
consensus has no way to tell the real activation from a fabricated one -
and consensus can tell, because the real activation is a *function* of the
pinned model, the pinned corpus and the pinned window.

So v3 makes the panel a **derived** quantity:

- The **spec** pins the corpus's root, the model's weights' root, the
  optimizer's constants and the seed. It is a consensus parameter, so every
  node computes the same commitment from the same parameters.
- The **block** carries the **batch**: the corpus sequences the miner
  computed over, each with its Merkle membership proof against the corpus's
  root. The batch's window is derived from the **height** (the step it
  belongs to), so the miner does not choose the data it computes over - it
  can only choose the nonce.
- The node **recomputes the training's forward pass** over that batch and
  **recomputes the panel** from it, and compares the panel with the one the
  block carries. A block whose panel is not the model's activation panel is
  refused.

The consequence is the claim the earlier draft made, and it is now a
consensus rule rather than an intention:

> **A miner cannot mine without doing the training's forward pass over the
> epoch's pinned corpus, because the panel it publishes is recomputed from
> that forward pass.**

A Pearl-style miner can still multiply random matrices, and it can still
produce a *valid ticket hash* over any panel it likes - the ticket hash is
over the panel, so a fabricated panel gives a well-formed ticket. What it
cannot do is produce a block the chain accepts, because the chain does not
take the panel's word for what the activation was. That is the difference
between Pearl and this, and it is a difference in what the chain *checks*,
not in what the miner is asked to do.

In Basu's three-tier vocabulary (`doc/research-findings.md` section 3) the PoW
of v3 is tier **(a), enforced usefulness**: the work is required, and its
usefulness is checked rather than assumed. The chain's *output* claim - a
measurably improving model - remains a separate and stronger claim, and it
is what the research fund pays for.

Two design consequences follow, and they are the substance of the rest of this
document:

- **The recomputation is load-bearing, not decorative.** The ticket
  establishes that the block is expensive to produce; the recomputation
  establishes that the work was the training; the measured score establishes
  that the round was worth paying for.
- **The security budget comes from proof of work, not from usefulness.** This
  is not a workaround. The economics literature is clear that the useful part
  of a PoUW design does not contribute to the security budget
  (`doc/research-findings.md` section 2), so a design that leaned on the
  useful work for its security would be leaning on nothing. The election
  stays on proof of work; the usefulness is what the token is *for*.

What v3 does not claim
----------------------

- v3 does not claim that mining produces a model anyone will use. It claims
  that mining produces a *measured* improvement, and that the improvement is
  auditable.
- v3 does not claim the training is useful to a third party. The pinned model
  is the chain's own asset. External demand for compute is a separate market
  (`doc/revenue.md`), and it is the source of revenue, not a claim about the
  PoW.
- v3 does not remove the committee assumption. Section "Verification" says  exactly what is consensus-checked and what is committee-checked, and the
  distinction is the same one `doc/research-market.md` draws.

Prior art, and what we take from it
-----------------------------------

**NEB** (<https://github.com/SilasEigen/neb>, unreviewed technical
whitepaper) is the closest prior art to this document, and it changes the
design in two ways. A proof-of-work chain whose mining attempts *are*
training steps: one attempt takes a nonce, derives 16 samples from a dataset
the chain pins by hash, runs one forward, error and backward pass in exact
integer arithmetic, and hashes a digest of the clipped gradients. That hash is
the ticket. Every node rebuilds the model by replaying the share records listed
in the blocks, and a block is verified by re-execution, with no zero-knowledge
proof and no trusted hardware. A public test network has run since 7 November
2026 with independent miners and pools.

What we take from it: **the share binding.** NEB binds a share to the *parent*
of its round, not to the winning header, so every pool's attempts count
whichever block wins. NEB measured ten pools reaching 89.9% accuracy against
a single pool's 89.7%. Binding a share to the winning header instead collapses
the same experiment to 36.2%, because only the pool that built the header could
list that round's shares. A round whose work is pooled must not lose the
losers' contributions.

What we cannot take from it: its verification model. NEB's model is 26,000
weights and one attempt costs 0.5 ms on one core, because verification is
proportional to the model. At 0.5B parameters a training step is roughly a
million times more work, so **re-executing a whole step per block is not
affordable**. That is precisely why the ticket is over a single tile.

**Proof-of-Learning** (Jia et al., *IEEE S&P 2021*, arXiv:2103.05633,
peer-reviewed) is the other anchor: re-execution of a random subset of steps
from the previous checkpoint, with the log encrypted and signed so it can be
timestamped. It is also **broken** in ways we must design against: Zhang et
al. (*IEEE S&P 2022*, arXiv:2108.09454) forge a valid PoL at a fraction of the
cost, and Fang et al. (*EuroS&P 2022*) show stochastic spoofing that
reproduces across configurations. **Proof-of-Improvement**
(Madrigal-Cianci and Chordia, OpenReview phXKOiXC4x, ICLR 2026 submission) is
the closest prior art to our central idea, and states our gap in its own
words: *"prior Proof-of-Learning schemes focus only on the process, failing to
guarantee that the final model is actually better."*

The pinned model
----------------

The chain has one **protocol model** M, a decoder-only language model in the
integer profile, committed in consensus as `weights_root`.
Its size is at most about 0.5B parameters, at most about 500 MB in int8.
Every full node stores it and checks it against `weights_root` at startup.

The size bound is a governance constraint, not an engineering detail: it is
what keeps the verification set inside the set of people who own ordinary
hardware. A committee that must re-execute a training step on a datacenter GPU
is a smaller committee, and the chain becomes an institutional project. It
also follows from the arithmetic: a training step's cost is proportional to
the model's size, and re-executing one is what the committee does.

**The size bound is a verification-cost constraint, not a capability claim.**
This distinction is load-bearing, and an earlier draft of this document
collapsed it. Two facts from the research (`doc/research-findings.md`
section 5):

- The published state of the art in MoE-to-dense distillation is a **3.34B**
  student (Kim et al., arXiv:2605.28207, NeurIPS 2026 Oral). **No published
  MoE-to-dense distillation exists at 0.3-0.5B.** Any quality figure at our
  size is an estimate.
- A 0.5B model's *code* score is close to noise. Qwen2.5-Coder-0.5B-Instruct
  scores LiveCodeBench pass@1 **2.0** (the authors' own technical report,
  arXiv:2409.12186v3). We found no published SWE-bench Verified score above
  about 28% for any sub-1B model.

So the pinned student is **not** the flagship, and it does not try to be. It
is the *substrate* that trains on-chain and improves measurably in continuous
terms. The flagship that carries code capability is trained off-chain by the
compute market and judged by the research market's M1 family, using the
graders and the held-out set that already exist in the research tooling. Two
different artifacts, two different evaluation regimes, one shared lineage.

M is a **student** in a distillation lineage. The lineage is:

```
teacher_N  (ephemeral, cluster-trained, NEVER pinned in consensus)
   |  generates distillation outputs on the PINNED corpus
   v
student_N  (dense, <=0.5B, int8)  <-- pinned as weights_root
   |  scored on the PINNED held-out eval by the deterministic oracle
   v
beats the incumbent by the significance margin?
   | yes
   v
student_N becomes the new weights_root at an automatic activation height
teacher_{N+1} is initialized from student_N plus additional cluster compute
```

The chain pins **the student and its measured score**. It never pins the
teacher. This is what makes the recursion work at a bounded size: capability
accumulates in the teachers, which are large and ephemeral, and each
generation converts that capability back down into a student small enough for
every node to hold. The pinned artifact stays at about 500 MB forever.

The teacher's own size is therefore unconstrained by consensus. A teacher may
be the 35B-A3B hybrid lineage, a larger model, or an ensemble. Because
usefulness is decided on the student's measured output, a proposal is not
disadvantaged for having a weaker teacher; it is disadvantaged only for
producing a worse student.

The activation rule
-------------------

A candidate becomes the new `weights_root` when both of the following hold.

1. **Measured improvement.** The candidate scores better than the incumbent on
   the shared set of the pinned held-out evaluation, by the family's
   significance margin, under the exact paired sign test. This is the rule
   already implemented in the research tooling as the promotion decision:
   shared problems only, exact McNemar, and *AMBIGUOUS* is never promoted.
2. **No compliance regression.** Compliance is a hard gate, not a weighted
   term. A candidate that buys score by refusing or deflecting more is
   rejected regardless of its score.

**The primary metric of the pinned student is continuous, not pass-rate.** A
model at 0.5B parameters scores near the floor on the code benchmarks, so a
binary pass/fail metric cannot distinguish a real improvement from noise, and
a sign test over a metric with no resolution is a coin flip dressed as
science. The pinned student's metric is therefore **held-out loss, or bits
per byte**, which has resolution at any scale. Code pass-rate is reported as a
secondary metric on the flagship, not used as the promotion gate for the
student.

**The number of repetitions and the significance rule are fixed in
consensus.** The paired-bootstrap analysis (Du, arXiv:2511.19794) finds that
with only three seeds the protocol never declares significance for gains of
0.6 to 2.0 points, which is exactly the size of improvement a small student
round produces. A chain that pays for improvement must fix the evaluation set,
the repetition count and the significance threshold in consensus, or the
reward signal is gameable by whoever tunes the noise. The epoch's spec
therefore carries the seed count and the margin, and both are part of
`spec_root`.

Both are evaluations of the *output*. Neither inspects how the candidate was
produced. A human may roll back an activation, and may change the spec, but
does not gate each generation forward.

Rollback is cheap: the previous `weights_root` is retained, and a rollback is
a chain parameter change at a height. The previous model is the fallback, not
the forward gate.

The spec
--------

A **spec** is the complete description of one training round. It is a consensus
parameter. It contains:

| Field | Meaning |
|---|---|
| `corpus_root` | The content-addressed root of the pinned training corpus. |
| `weights_root` | The model the round starts from (the incumbent student). |
| `seed` | The round's seed. |
| `corpus_len` | How many sequences the corpus has. |
| `batch_size` | How many corpus sequences a block's batch has. |
| `knobs` | The optimizer's constants: the learning rate, the two betas and the epsilon. |
| `stage_order` | The epoch's pipeline: the stage count, and the order the heights walk the stages in. A permutation of the stage indices; one stage is the whole model. |

The spec's canonical encoding is fixed width throughout - the three 32-byte
roots, then the corpus's length (u64), the batch's size (u32), the four
optimizer's constants (u64 each), and the stage walk (u32 count, then one u32
per stage) - so the encoding has exactly one reading,
and the node and the SDK agree on it byte for byte
(`src/model/powv3.*`, `contrib/aperture-sdk/aperture_sdk/powv3.py`).

The `budget` and `eval_root` fields are not in the encoding yet: the compute
budget and the held-out evaluation belong to the round's *settlement*, which
is not implemented. They are listed here because the design calls for them.

Given the spec, the training step is **determined**. The corpus is fixed, the
starting weights are fixed, the knobs are fixed, the seed is fixed. So the
forward pass is fixed, and therefore **every activation panel in that forward
pass is determined**. A miner cannot choose what to compute; a miner can only
choose the nonce.

This is the whole anti-Pearl mechanism. The batch is fixed by the spec
before any computation happens, so job binding is total by construction, and
the pool has nothing to enforce as a *policy*: there is only one panel that
the chain accepts.

The batch is fixed *by the height* - more precisely by the step the height
belongs to - not by the miner: a step is the stage blocks of one training
step, and all its stages are slices of one forward pass, so they share one
batch. The epoch's steps walk the corpus in order, one window per step, and
the window wraps at the corpus's end. The block carries the window's
sequences with their Merkle membership proofs, so the node can check that the
batch is in the pinned corpus without downloading the corpus.

The knobs
---------

The knobs are the typed schema from the research loop, made a consensus
parameter. The proposal surface is a schema of typed values with fixed
enums and ranges, not a script and not a diff:

| Knob | Type | Meaning |
|---|---|---|
| `base` | enum | The incumbent this round starts from. |
| `data_mixture` | enum | Which part of the pinned corpus to train on. |
| `chosen_policy` | enum | How the chosen response of a preference pair is selected. |
| `prefer_reject` | enum | Which failure mode the rejected response is drawn from. |
| `rpo_alpha` | float | The strength of the preference objective. |
| `lora_rank` | enum | The adapter rank. |
| `dpo_beta` | float | The preference objective's regularization. |
| `dpo_epochs` | enum | Preference passes over the round's data. |
| `sample_k` | enum | Samples per problem. |
| `max_tokens` | enum | Generation cap. |
| `cpp_weight` | float | The weight of the C++ task family. |
| `refusal_prompt_pct` | enum | The share of refusal-family prompts in the round. |
| `method` | enum | `dpo` or `sft`. |
| `seed` | int | The round's seed. |

The schema's purpose is to make the proposal surface small and typed. A
proposer cannot edit the training code, cannot change the corpus, cannot
replace the grader, and cannot pick its own success criterion. The knobs
constrain the round; the spec pins everything else.

**Fixed per round, so that "keep" can only mean "better":** the same corpus,
the same evaluation set, the same grader files, the same compute budget, and
the same wall-clock cap. Without this, a round that trains longer looks
identical to a round that trains better, and the record means nothing.

The receipt
-----------

A round produces a receipt that binds the outcome to the thing that produced
it. The receipt is what makes the score mean something:

| Field | Binds |
|---|---|
| `spec_hash` | The exact knob values the round ran with. |
| `qids_hash` | The problem set. Two rounds may only be compared if this matches. |
| `grader_hash` | The grader files. A mismatch voids the round. |
| `incumbent_hash` | The weights the round started from. |
| `candidate_hash` | The weights it produced. |
| `steps` | The optimizer steps actually taken, read from the trainer's own log. |
| `gpu_seconds` | What the round cost. |
| `judged` | The decision, and why. |

A receipt is not a claim about the model. It is a claim about *what would have
to be tampered with to fake the score*, so that a later reader can tell. A
round whose metric is unbound is worthless: a proposer could lower the
measured loss without improving the model. Binding the metric to the spec, the
data, the graders and the weights closes that.

Mining
------

The proof of work is the **forward matmuls of the training step**.

1. The miner reads the spec: corpus, weights, knobs, seed, stage walk.
2. The miner runs the round's forward pass over the spec's batch, keeping the
   boundary commitments of the stage the height demands.
3. Every weight matmul in that pass emits proof-of-work tickets, by the
   Komargodski-Weinstein low-rank-noise construction
   ([arXiv:2504.09971](https://arxiv.org/abs/2504.09971)), which is described
   in `doc/tickets.md`. The miner's ticket has to be over one of its own
   stage's matmuls: a stage-holder holds its stage's weights, so another
   stage's panel is work it did not do.
4. When a ticket meets the target, the miner finishes the pass and publishes
   the block, carrying the ticket fields, the activation panel, and the
   stage record (the stage's index and its two boundary commitments).
5. A ticket that meets a *share* target, which is easier than the block
   target, is also recorded as a **share**, bound to the *parent* of the round
   rather than to the winning header, so that every pool's attempts reach the
   chain. This is NEB's mechanism and it is measured: ten pools reach 89.9%
   against a single pool's 89.7% under the parent binding, and 36.2% under the
   winning-header binding, where only the pool that built the header can list
   the round's shares.

The consequence is worth stating plainly, because it is the property that
distinguishes v3 from every matmul chain that has shipped:

> **The miner's forward pass is simultaneously the training computation and
> the proof-of-work ticket source. There is no wasted energy: a miner cannot
> mine without doing the training, because the tickets are derived from the
> training's own activations - and the panel is recomputed, so the miner
> cannot mine without having done it.**

A Pearl-style miner multiplying random matrices can produce a well-formed
ticket over any panel it likes, and its proof of work will pass. It cannot
produce a *block the chain accepts*, because the chain recomputes the panel
from the training's forward pass over the pinned corpus and finds it is not
the model's. The difference between Pearl and this is a difference in what
the chain checks.

Forward-only ticketing
-----------------------

**Only forward matmuls are ticketed.** This is a deliberate restriction, and it
has two separate reasons.

**Reason one: the operand must be consensus-derivable.** A forward weight
matmul's operand is the activation panel, which is determined by the spec. A
gradient matmul's operand is the upstream gradient `dY`, which is
miner-supplied and cannot be derived by anyone else. KW's hardness holds for
*any* left-hand matrix, which is exactly why the activation panel is
unauthenticated in consensus. Ticketing gradient matmuls would put an
unauthenticated operand inside the proof of work, and the fix would be a
pool-level panel-equality rule, which is a pool trust root — the shape Pearl
failed in.

The ticketed work is therefore the training's **forward** pass over the
epoch's batch: the pass the backward pass differentiates. That is the
training computation the miner's proof of work pays for, and it is the pass
whose activations the panel is cut from.

**Reason two: the payoff is in the forward pass anyway.** Backward matmuls
are roughly twice the cost of forward ones, so backward work is about two
thirds of the miner's total work and is unticketed. That is a deliberate
economic split, not an oversight:

| Work | Ticketed | Paid by |
|---|---|---|
| Forward matmuls of the pinned training step | yes, job-bound in consensus | the block subsidy |
| Backward matmuls and the weight update | no | the research fund, on measured improvement |

The block subsidy buys chain security. The research fund buys model
improvement. A miner that only mines earns the subsidy. A miner that also
trains earns the improvement payout, which is larger and which requires
actually training.

**What is not ticketed is not unverified.** The backward pass and the weight
update are verified by committee re-execution and by the measured score
(below). Not being ticketed means "not consensus-checked", not "unchecked".

Ticket mechanics
----------------

The ticket machinery is unchanged, and it is described in `doc/tickets.md`
rather than restated here. The parts that are v3's are the header and the
weight commitment:

```
version | prev | merkle_root | time | bits | nonce       (80 bytes, as v1)
spec_root (32)     BLAKE3 commitment to the spec
op         (u16)  index of the weight matmul in the model graph
tile_i     (u16)  token-row tile
tile_j     (u16)  output-feature tile
span_s     (u16)  K-block (width r)
panel      (compact size + r*r int8)  activation panel of the ticket
```

The header's model is implied by the epoch. The seed is
`BLAKE3("ApertureMatMul/v3/seed" || header[0:112])`, so it commits to the
spec before any computation happens.

Verification of a header:

1. read the weight panel from the node's local weights, checked against
   `weights_root` at startup;
2. derive the noise slices for the op and the tile from the seed;
3. compute the tile product, fold it, hash it, compare with the target.

The cost is about 3·r³ MACs, about 83 microseconds on one core in the
reference implementation.

**A note on the panel.** The activation panel is not *carried* as
proof of anything: the header's panel is the miner's word for what the
activation was, and KW hardness holds for any A, so the ticket hash over a
fabricated panel is perfectly well formed.

What is different in v3 is that the panel does not have to be believed. It is
**recomputed**: the node runs the training's forward pass over the block's
batch and cuts the panel out of it, and refuses a block whose panel is not
the model's activation panel for that batch. The header's panel is therefore a
*claim*, and the claim is checked.

That check has a sharp edge, and the kernel has to agree with it about where
the activation ends. The kernel pads the rows up to a multiple of the rank,
so its last tile reaches into the padding, where the activation is zero. A
panel of zeroes is a panel a miner can produce without running the forward
pass at all, so the v3 kernel sets a flag that keeps the search inside the
activation's real rows, and the panel check refuses a tile outside them.
Without that flag the two would disagree about which tiles exist, and the
disagreement would be exploitable.

Determinism requirements
------------------------

For the committee to reproduce a round, the arithmetic must be reproducible
across heterogeneous hardware. The requirements below are stated with their
evidence in `doc/research-findings.md` section 4, because several of them
correct an earlier draft of this document.

**The accumulator is the easy part, and it is exact.** Under a verified
no-overflow bound, the int8-by-int8-to-int32 dot product is exact and
order-independent, so the accumulator cannot be the source of any difference
between two implementations (arXiv:2608.13756). Integer addition is
associative, so the property extends to split-K. This is what makes a GPU
implementation bit-identical to a CPU one, and it already holds for the
ticket products.

**Three traps, all of which the kernels must avoid.**

- *Wrapping, never saturating.* x86 AVX-512 VNNI's `VPDPBUSD` accumulates
  into int32 with no saturation and wraps on overflow; NVIDIA's `mma.sync`
  applies `.satfinite` when asked, and must not be; the x86 non-VNNI path
  `PMADDUBSW` saturates int16 intermediates, which is the specific mechanism
  that breaks dispatch invariance on x86 (arXiv:2607.23227). The profile
  therefore **requires VNNI** and excludes the saturating path.
- *The epilogue, not the accumulator, is where implementations diverge.* Under
  a verified no-overflow bound the GEMM is exact; what differs is the scale
  application and the output rounding afterwards. So either the epilogue is
  integer, or its order is fixed by the profile.
- *AMD MFMA int8 overflow semantics are unverified.* No primary AMD document
  was found. This is an open item, not a solved one.

**Power-of-two weight scales.** Requantizing every weight scale to its
nearest power of two makes CUTLASS and Triton agree **bitwise at 196/196 and
252/252 linear layers**, versus 8/196 and 10/252 under the checkpoints' own
scales, and yields byte-identical token sequences at 1.7B, 8B and 14B, at a
perplexity cost whose 90% interval covers zero at 1.7B and 8B
(arXiv:2609.00363). The same work shows that under real scales the int8
differences stay within **one bf16 spacing**, so a one-spacing tolerance is
blind to the entire fault class. The profile therefore constrains weight
scales to powers of two.

**Per-tensor activation scales, not per-group.** The current profile
quantizes activations per group of 256 input channels
(`src/model/intmodel.cpp`, `GROUP = 256`). That is the wrong convention for
reproducibility: the published int8 W8A8 training recipe uses per-channel
weight scales with per-tensor activation scales (arXiv:2609.17380), and
per-group activation scales would break the dispatch-invariance property.
**The profile changes.** The per-256-channel grouping was chosen so that a
ticket's K-block always lies inside one scale group, which is a real
constraint on the ticket geometry, and the v3 profile keeps that property
while making the *scale* per-tensor.

**No floating point in the round.** Every operation - forward, backward,
weight update, optimizer update - is integer arithmetic, with fixed-point
optimizer state. The v0 profile already holds to this: its square root and its
attention scale are computed in integers, and `test/lint/lint-profile.sh` fails
the build if a float appears in the profile's arithmetic. The reason is that a
float's value depends on the machine's libm, so two nodes can disagree on it
without either being wrong. This is not exotic: integer-only training has prior art
(NITI, arXiv:2009.13108; arXiv:2610.16298, whose per-group velocity mechanism
with independent exponent tracking is the closest thing found to a fixed-point
Adafactor). Stochastic rounding, which NITI uses to remove the need for
external randomness, is incompatible with bitwise reproducibility unless it
is driven by a counter-based generator inside the optimizer; the simpler
route, used by the published int8 recipe, is to **not** round stochastically
and instead recompute the quantizer's step size deterministically each step.

**Fixed optimizer state.** The optimizer's state and its update rule are part
of the profile, so that a re-execution from the same spec reaches the same
weights.

These are requirements on the profile, and they are met: the int8 profile
is a decoder with a backward pass and a fixed-point optimizer
(`src/model/intmodel.h`: `TrainingTrace`, `Backprop`, and
`src/model/optim.{h,cpp}`), and the Python in
`contrib/aperture-model/aperture_model/intops.py` is the second
implementation of the same arithmetic.

Verification
------------

Three tiers, at deliberately different costs.

| Tier | Who | Cost | Checks |
|---|---|---|---|
| Per block | every node | one training forward pass over the batch, plus about 83 microseconds per ticket | ticket validity against the local weights, `spec_root` matches the active spec, the batch is in the pinned corpus and in the height's window, the stage is the height's, the ticket's op is one of that stage's layers, and the panel and the stage's boundary roots are the model's for that batch |
| Per round | committee | GPU-hours | re-execution of the round's steps, and reproduction of the candidate's weights |
| Value | committee plus the pinned held-out eval | GPU-hours | the measured improvement and the compliance gate |

The per-round re-execution does not re-run the whole round for every
committee member. The committee samples the round's steps under a seed
derived from the spec, so the sample is verifiable and not chosen by the
submitter, and each member re-executes the sampled steps. A member that
cannot reproduce a sampled step reports the divergence, and the round is
rejected. The candidate's final weights are re-derived from the incumbent
through the sampled steps and the receipt.

Consensus runs the training's *forward* pass - it has to, to recompute the
panel - but it never runs an evaluation, and it never judges whether the
round was worth paying for. The difference between "the computation was
correct" and "the computation was useful" is drawn at the same place
`doc/research-market.md` draws it: the first is consensus-checkable, the
second rests on a committee and a dispute game. That is a trust assumption,
and it is stated as one.

Fraud proofs
------------

A fraud proof exploits the fact that a forward pass can be re-executed one
layer at a time, so a challenger can name the first step where a miner's
commitments diverge from the honest computation.

v3 keeps the mechanism and re-points it at the round. The result carries the
round's per-step state commitments, so a challenger who observes a candidate
whose weights cannot be re-derived from the incumbent through the spec's
steps can name the first diverging step, and the challenge costs one step to
verify rather than a whole round.

Two limits, not yet solved:

- A challenge carries one step's state. For a large model that is large.
  Sub-step commitments, or a cap on the round's batch, are still open.
- The challenge window is the coinbase maturity, so fraud on one round can be
  punished only inside that window.

The committee path and the fraud-proof path are alternatives; the committee is
the primary mechanism and the fraud proof is the backstop for a committee that
misses a divergence.

The useful-work claim, stated exactly
--------------------------------------

This chain makes one claim about its proof of work, and it is narrow:

> **Every ticket is a product of the pinned model's weight matmul with the
> pinned corpus's activations, for a spec that was fixed before the block was
> mined - and the panel the ticket is over is recomputed from those
> activations, so a ticket over anything else is not a valid block.**

That is a claim about *provenance*, enforced by commitment and checked by
recomputation, and it is checkable by anyone who reads the spec, the weights
and the corpus.

The chain does **not** claim that the resulting model is good, that the round
was well-chosen, or that the training was efficient. Those are questions the
measured score answers, and the score is the only thing the research fund pays
for.

The distinction matters because it is the distinction Pearl did not draw. Pearl
claimed AI inference and delivered random GEMMs. This chain claims a
provenance property it enforces, and publishes a measured score it pays on.
If the score does not improve, the round is discarded and nothing is paid.

Sizing the epoch's student
--------------------------

Every node runs the training's forward pass over the block's batch before it
accepts a block, so the student's size is bounded by the block interval. The
measured cost on a laptop-class CPU (single-threaded, 8 sequences of 16
tokens), from the node's own code:

| Student | ms per token | Tokens in 60 s |
|---|---|---|
| ~100M | 9.2 | ~6,500 |
| ~250M | 16.9 | ~3,500 |
| ~500M | 28.5 | ~2,100 |

The block's work is `batch size x sequence length` tokens, so the student's
size and the corpus's sequence length are one decision: at 512-token
sequences and a batch of 8 (4,096 tokens), the ~100M student leaves real
headroom in a 120 s block and the ~500M one does not. A server CPU is
faster, and the numbers above are a floor rather than a ceiling - but they
are the measurement, not a guess.

Two things sharpen that. First, the measured models are dense, so their
active parameters are all of them; for a mixture of experts the block's
*compute* is the active parameters (attention, router, the chosen experts,
the shared one) while the *memory* is every expert. A 10B-active mixture may
hold 40B parameters.

Second, the node maps the student's file rather than reading it (a private
mapping, so a round's writes are copy-on-write and the file never changes),
which is how a validator holds a model larger than its RAM: the operating
system pages weights in from disk as the forward pass reaches them, and the
disk's bandwidth becomes part of the block's budget. The state of the art
for this is streaming weights through a bounded arena cache rather than
relying on the page cache alone, and that is an optimization this node has
not taken yet.

So the hard limits are: the block's compute (active parameters x tokens),
the I/O bandwidth to page in the weights the pass touches, and the block
interval that has to hold both. A laptop can validate a student whose
weights do not fit in its RAM, at a speed set by its disk; it cannot validate
one whose active parameters exceed what it can compute in the interval.

Useful-share accounting
-----------------------

The useful share is the fraction of the miner's work that was spent on the
spec's forward pass, which is all of it, by construction - and it is not a
claim, it is a *consequence*: the chain recomputes the panel, so a miner
whose work was not the spec's forward pass cannot produce a valid block at
all. The metric is therefore uninformative as a *measure*, and that is the
honest outcome: under v3 the useful share is not a measure of value, it is a
measure of whether the miner followed the spec.

The number that carries information is the **improvement rate**: the fraction
of rounds whose candidate was promoted, and the score delta per promoted round.
A chain where every round is promoted is not improving; it is measuring noise.
The score delta and the discard rate are the operational numbers, and they are
the ones to watch.

This replaces the old useful-share metric, which was bounded by demand per
block and therefore decayed towards zero as hash rate grew. Under v3 the work is
produced by the chain, not demanded by it, so there is no such ceiling. The
corresponding risk is the opposite one: that the rounds are pointless. The
measured score is the check on that, and it is the number to publish.

Implementation status
---------------------

**The proof of work is implemented; the round's activation is not.**

Implemented:

- `src/model/powv3.*`: the spec, the batch and the panel. The spec's
  canonical encoding and its commitment, the batch's encoding with the
  corpus's Merkle membership proofs, and the panel cut out of the training's
  forward pass. The node and the SDK agree on them byte for byte
  (`contrib/aperture-sdk/aperture_sdk/powv3.py`).
- `src/model/powv3block.*`: the block's body - the batch in one coinbase
  output and the stage record in another - and the validator's checks: the
  batch is in the pinned corpus, in the window the height gives, the stage is
  the height's, the ticket's op is one of that stage's layers, and the panel
  and the stage's boundary roots are the model's for that batch.
- `src/model/stage.*`: the stage plan and the boundary commitment, shared by
  the node and the Python twin (`contrib/aperture-model/aperture_model/stage.py`).
- `src/model/powv3mine.*`: the miner's flow. The batch comes from the epoch's
  corpus, the training's forward pass runs over it, and the ticket is one of
  the weight matmuls in that pass - restricted to the block's own stage.
- `src/model/roundmodel.*` and `src/model/corpusstore.*`: the round's model
  and the epoch's corpus, loaded at startup and checked against the chain's
  commitments.
- Consensus: `spec_root` in the header, the header's v3 extension, the
  version-bit rule that activates it at the activation height, and the
  panel's recomputation. The v3 seed has its own tag, so the proof of work's
  seed stream is its own.
- `src/model/intmodel.*`: the training's forward pass (`TrainingTrace`), which
  is the pass the panel comes from, with Python parity in
  `contrib/aperture-model/`.
- Tests: the spec, the batch and the panel have golden values in
  `protocolmodel_tests`; the kernel's `exact_rows` flag is tested; the stage
  split, its boundary commitment and its schedule are pinned in both
  implementations; and `test/functional/feature_pouw_v3.py` mines v3 blocks on
  regtest as a two-stage model, checks that the Python and the C++ compute the
  same ticket hash over the real panel, and checks that a block with a
  **fabricated** panel, a wrong stage, a missing stage, a fabricated output
  root or a ticket over another stage's op is refused - the panel check is
  the anti-Pearl one.

Not implemented:

- The chain's **record of accepted rounds** and the activation rule that
  turns a round's result into the next epoch's incumbent. The commit marker
  is parsed (`intmodel::FindCommits`) and nothing consumes it yet.
- The committee re-execution path and the re-pointed fraud proof.
- The activation-height schedule for `weights_root`, beyond the epoch's first
  one.
- `src/model/spec.*`: the knob schema as a consensus parameter, and the
  content-addressed eval root.
- `doc/protocol-model-v3.md`: the dense-code profile, the backward and
  optimizer arithmetic, and the determinism rules.

**Reused without change:** the KW ticket construction, the ticket
fold, the noise derivation, the BLAKE3 primitives, the CPU kernels and their
VNNI dispatch, the header's ticket fields, the panel trimming, the in-node
miner, and the Stratum V2 extension.

Stages: work larger than one node
---------------------------------

The pinned artifact's size is bounded by what a node can hold, and that bound
is the one thing about this design that does not scale. The owner's decision
is that mining itself is the flagship's training, and the flagship is a
Felixitas-class model: 18.5B parameters over 128 experts, about 1.3B active,
18.5 GB int8. No validating node holds that, and none should have to.

The mechanism is a **pipeline stage**: a contiguous range of layers that runs
over a block of activations and hands its output to the next stage. A worker
owns one stage and holds only that stage's weights; a six-layer stage of the
flagship is about 2.3 GB, which a small machine can hold.

The hand-off is a commitment, not a message. `src/model/stage.{h,cpp}` and
`contrib/aperture-model/aperture_model/stage.py` are the two implementations of

    BLAKE3("ApertureBoundary/v1" || rows u64 LE || cols u64 LE || x as int64 LE)

over the activation block at a boundary. The commitment does not name the
stage: a stage's output and the next stage's input are the same numbers, so
they are the same commitment, and which layers a worker ran is carried by the
block rather than by the root. The shape is in the hash, so a reshape is a
different commitment.

What this buys, exactly:

- **A plan's run is bit for bit the whole stack's run.** Splitting the tiny
  model into any number of stages, including one stage per layer and plans
  with an empty stage, reproduces the full forward pass exactly. Pinned in
  both implementations (`stage_*` in `src/test/modelprofile_tests.cpp`,
  `test/test_stage.py`).
- **A stage-holder verifies its own stage.** `VerifyStage` is given the
  activations at the stage's input and the roots the claimant committed to; it
  checks the input root, re-runs the stage and checks the output root. It needs
  that stage and nothing else. This is the shard-local check, and it is why
  verification scales with the work instead of against it.
- **A fabricated claim is refused.** A made-up input root, a made-up output
  root, and a stage held from a different model are all rejected - the last one
  is the important one, because it is what a claimant with the wrong weights
  would be trying.

What it does not buy, stated plainly:

- **A node that holds no stage verifies only the structure.** The aggregate
  equality, the inclusion proofs and the ticket are cheap and universal; the
  model-dependent claim is not. A node without weights is trusting the
  committee, and the dispute game is what makes that trust recoverable. The
  anti-Pearl property is therefore statistical and economic at flagship scale,
  not absolute.
- **Stages pipeline, they do not parallelise a single step's latency.** Stage
  k+1 needs stage k's output, so the fleet runs different steps of different
  stages at once: throughput is one step per stage-time, latency is the number
  of stages times the stage-time. That is the shape that makes "a cog in a
  bigger machine" literal - a worker owns a stage and contributes a slice of
  every step rather than a slice of one.
- **The weight-gradient claim is still not checkable per stage.** This header
  is the forward hand-off. The update is the fixed-order sum over the stages,
  and its aggregate is the proof-of-work's job.

Status: **the stage split, its boundary commitment and its schedule are in
the tree and in consensus.** The epoch's spec carries the stage count and the
walk (`PoWSpec::stage_order`, a permutation of the indices), the height
demands the stage (`StageIndexForHeight`), and the block carries the stage
record: its index and the commitments at its two boundaries
(`PoWStage`, `AperturePoWStage/v1`). The node checks that the index is the
height's, that the ticket's op is one of that stage's layers
(`StageContainsOp`), and that both roots are the boundary commitments of the
same forward pass the panel is cut from (`PoWBatchForward`) - one pass, not
two. Regtest covers it: the tiny decoder runs as two stages, and a wrong
stage, a missing stage, a fabricated output root and a ticket over another
stage's op are all refused (`feature_pouw_v3.py`).

What is still not built is the part that makes the claim enforceable against
a lying stage-holder: the sampled re-execution and the re-pointed fraud
proof, and the per-stage weight-gradient claim.

Implementation plan
-------------------

1. **The profile.** `doc/protocol-model-v3.md`: the dense-code architecture,
   the backward pass, the fixed-point optimizer, and the determinism rules.
   Python reference in `contrib/aperture-model/`, C++ in `src/model/`, golden
   vectors shared between them. **Implemented in both languages for the
   forward, backward and optimizer paths**; the `protocolmodel_tests` suite
   checks agreement.
2. **The backward pass and optimizer**, bit-exact and reproducible across
   CPU (AVX-512 VNNI) and GPU (int8 tensor cores). The CPU implementations and
   golden vectors are implemented; the cross-hardware GPU equality test is
   still part of the deliverable.
3. **Tickets over a training step.** The kernel keeps the machinery's
   structure: one nonce runs entirely on the device, and every ticket is
   bit-identical to the CPU reference.
4. **The spec type and the knob schema**, as consensus parameters, with the
   content-addressed corpus and eval roots. **The spec and the corpus are
   done**; the knob schema and the eval root are not.
5. **Consensus wiring**: `spec_root`, the header extension, the stage record
   in the coinbase, the round's receipt, the activation schedule. **The
   header, the batch and the stage record are done**; the receipt and the
   schedule are not.
6. **The committee path**: sampling, re-execution, and the activation
   decision, reusing the research market's committee, registry and dispute
   machinery.
7. **Tests**: ticket vectors; header sync with panels; rejection of a panel
   from the wrong spec; a round re-executed by a second node to identical
   weights; a rejected round; an activation and a rollback. **The first two
   are done**; the rest are not.

Open items
----------

- **The backward pass and optimizer exist in the int-v1 profile but are not
  ticketed or wired into the launch chain.** The launch epoch runs the
  forward proof-of-work path only; ticketing a training step, sampled
  re-execution and the round/settlement path remain unbuilt
  (`doc/protocol-model-v3.md` records the implemented profile arithmetic).
- **The pinned model's size and quality are unproven together.** A dense model
  of at most 0.5B parameters distilled from a much larger teacher may not be
  worth using for code. The activation rule does not care about the absolute
  score, only about improvement, but a lineage that cannot reach a useful
  score has nothing to improve from.
- **Most rounds will be discarded.** The measured record in the research
  tooling shows a round that improved one task family and regressed another,
  and was correctly rejected as ambiguous. The protocol and the funding must
  be built for a low promotion rate, and a chain that expects most rounds to
  succeed is a chain that will promote noise.
- **The corpus must be pinned and available.** The whole job-binding argument
  rests on the corpus being a fixed, content-addressed input. Its licensing
  and its availability are part of the spec, not an afterthought.
- **The teacher's licence must permit the student's redistribution.** Every
  node stores the pinned weights and redistributes them. The lineage's
  provenance has to be clear for the pinned generation.
- **Determinism across heterogeneous hardware** is asserted here as a
  requirement, not demonstrated. It must be demonstrated before v3 activates.
