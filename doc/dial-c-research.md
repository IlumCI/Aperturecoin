# Dial C: sampled verification and fraud proofs

Status: **research note, not consensus.** Written 2026-12-22. It proposes no
code. It exists because the launch cannot re-execute the epoch's forward pass
on the always-on machine, and because sampled verification is only sound if
its economics and its sampling are sound. The concern that prompted it is
real: a sampled verifier that is cheap to fool does not weaken a chain, it
ends one.

## The problem this has to solve

The launch's per-block check is a full re-execution: every node runs the
epoch model's training forward pass over the block's batch and recomputes the
ticket's panel (`doc/pouw-v3.md`, "Verification"). On the epoch model (RexZar
3B, `.apm` 4,213,310,464 bytes) that is expensive:

| Machine | Measurement |
|---|---|
| Raspberry Pi (3.8 GB RAM, 4 ARM cores) | >3.2 GB anonymous memory, forward not finished after ~73 minutes (measured 2026-12-21, guard-killed at 3.2 GB) |
| x86 laptop (15 GB RAM) | mining path (`getblocktemplate`) did not finish within 10 minutes; the validation path is structurally lighter but was not separately measured |

The block target is 120 s. A machine that cannot finish one forward in 73
minutes cannot follow the chain; the gap is about two orders of magnitude, not
a memory tuning problem. Dial A (stages) and Dial B (a smaller model) are the
launch-time options. Dial C is the architecture the design already names as
the first post-launch upgrade (`doc/launch.md`, "Consensus work after launch",
item 2; `doc/pouw-v3.md`, "Fraud proofs").

## What the design already commits to

From `doc/pouw-v3.md`:

- **Per block (today):** every node runs the training forward pass over the
  batch and recomputes the panel. The ticket is checked against the local
  weights.
- **Per round (not built):** a committee samples the round's steps under a
  seed derived from the spec, re-executes the sampled steps, and rejects the
  round if a member cannot reproduce a step. The candidate's final weights are
  re-derived from the incumbent through the sampled steps and the receipt.
- **Nodes without a stage** verify structure only: the aggregate equality,
  inclusion proofs and ticket are cheap and universal; the model-dependent
  claim is trusted to the committee, with the dispute game as recovery. The
  anti-Pearl property is described as "statistical and economic at flagship
  scale, not absolute."
- **Two unsolved limits:** a challenge carries one step's state, which is
  large for a big model (sub-step commitments or a batch cap are open); and
  the challenge window is the coinbase maturity (100 blocks, about 3.3 hours
  at 120 s).
- **Not built at launch:** the round record and the activation rule
  (`doc/epoch.md`), the sampled re-execution, the slashing rule, and the
  dispute window's unit (`doc/economics.md`).

This note assumes the design above and asks what has to be true for it not to
be a market-collapse vector.

## Threat model

**Actors**

- **Prover/miner:** submits a round and its receipt, wants the round accepted
  and paid.
- **Verifier/committee member:** paid from the research pool to re-execute
  sampled steps.
- **Challenger:** anyone who observes a divergence; may be a committee member
  or an outsider.
- **Relay/seed:** a node that validates structure (or less) and forwards
  blocks; the Pi in `-powv3nopanel` mode is one.
- **Market:** holders, borrowers, short sellers. The token's value depends on
  the epoch's model being what the chain says it is.

**Assets:** the epoch's model integrity, the token's market, the research
pool.

**Attacker goals:** get invalid work accepted, get paid for work not done,
advance a model that benefits the attacker, or profit from the disclosure of a
compromise (short the token, sell before the market reacts).

### 1. Sample evasion (grinding)

If the sample is a function of anything the miner can vary *before* the work
is committed - a header nonce, block hash, timestamp, ticket, batch ordering,
or a round id the miner picks - the miner grinds that input until the sample
hits only steps it actually computed. Then the effective detection probability
is not the sample rate; it is close to zero for an attacker with enough
grinding power.

**Requirement:** the sample seed must be fixed and unpredictable to the prover
before the work exists, and the commitment to the work must be fixed before
the seed is revealed. A previous-block hash is fixed but known to everyone;
a commit-reveal or a protocol beacon is unpredictable. The derivation must be
bound to the round's commitment so a prover cannot re-roll the round.

"Derived from the spec" as written is ambiguous: a fixed public seed tells the
prover the sample in advance. That is not automatically fatal if the work is
sequential and a sampled step forces all prior steps to have been computed,
but that property has to be proved, not assumed (see next attack).

### 2. Splicing (non-sequential samples)

Sampling `s` individual steps and checking each one against a receipt is not
a proof that the final weights descend from the incumbent. An attacker can
compute only the sampled steps from fabricated intermediate states, or
fabricate intermediates that match the sampled transitions, and commit a final
root the sampled checks never connect back to the incumbent's root.

**Requirement:** the round must commit to per-step (or sub-step) state roots,
and the sampled openings must form a chain of custody from the incumbent root
to the final root - or the receipt must carry a compact proof that every
unsampled step is the unique descendant of its predecessor. "Re-derived through
the sampled steps and the receipt" is only a proof if the receipt makes that
link checkable. Sub-step commitments, proof size, and a cap on the round's
batch are the open items the design already names.

### 3. Bond versus prize (the collapse case)

Deterrence requires

```
P(detect) x B  >  G  +  C_attack
```

where `B` is the bond actually slashed, `G` is the attacker's gain, and
`C_attack` is the cost of the attempt. `G` is not the block reward. It includes
the value of corrupting the epoch's model - the product the token's value
rests on - the profit from shorting or selling before disclosure, and any
research-pool payout.

Three failure modes follow:

- **Wrong unit.** If `G` is modeled as 50 coins, `B` is sized far below the
  market damage. The bond has to cover the value at risk, which is a market
  quantity, not a protocol constant.
- **Native-token bond.** If `B` is posted in the chain's own token, the attack
  is self-referential: an attacker can acquire or borrow the token, post it,
  attack, and profit from the crash that follows. A large native bond makes the
  token's market cap a target rather than a defense. Exogenous collateral,
  insurance, or a stake/reputation system with a cap is the alternative.
- **Borrowed/exit-able bond.** A bond locked only for the window can be
  borrowed and defaulted on if the attacker can exit the position during the
  window. The bond must be escrowed and slashable automatically on a proven
  challenge, and locked for the full window plus adjudication.

### 4. Verifier's dilemma

Re-executing a 3B model's steps costs GPU-hours. The committee is paid from the
2.5% research pool. If `r_verify < c_verify` (reward below cost), a rational
member does not verify; the sample becomes decorative and `P(detect)` collapses
toward zero. Payment must not depend on the round passing, or the committee is
paid to approve.

Two further hazards:

- **Collusion.** A small permissionless committee can be filled by one
  operator (Sybil); a permissioned one is a trusted set, which is the trust
  assumption the docs already admit. Either way, the number of independent
  verifiers and the cost of corrupting a quorum have to be stated.
- **Selection.** If the committee is chosen by the submitter, or by stake the
  submitter can borrow, the sample is chosen by the attacker.

### 5. Adjudication (the backstop regress)

A challenge carries one step's state - gigabytes for a 3B model - so it cannot
be checked on-chain. If an off-chain committee adjudicates, the backstop is
the same trust assumption one level down. If the challenger must run the whole
model, the cost of challenging is high, so few challenge, which lowers
`P(detect)` again.

**Requirement:** a fraud proof that a light client or a small bonded
adjudicator can check cheaply, with an appeal path. Until that exists,
"fraud proof" is a description of who one trusts, not a check.

### 6. Window versus exit

If fraud is detected after the challenge window, the only remedy is a reorg,
which is itself a market shock. An attacker can short the token, get a bad
round accepted, and exit before disclosure; the window has to exceed the time
to detect, verify, and submit a challenge, and the protocol has to make the
slashing automatic so there is no discretionary delay to trade against.

The launch window is coinbase maturity, 100 blocks. That is a protocol
constant, not a market constant; `doc/economics.md` already lists "the dispute
window's unit" as undecided. If the model grows, verification time grows, and
the window has to grow with it - or the window has to be priced by the
verification cost, not by block count.

### 7. Relay and seed poisoning

A seed that skips the panel (`-powv3nopanel`, added for the Pi on 2026-12-22)
accepts a structurally valid block without checking the model. A malicious
miner can feed it an invalid block; fresh peers that sync from it will
validate and reject, but they may waste time and momentarily see a bad tip.
The seed self-heals as miners extend the honest chain (most-work reorg), but
during the window it amplifies the attacker's block.

This is an operational risk, not a consensus change: seeds should connect to
several independent validating peers, prefer the most-work chain, and label
themselves non-validating. The flag's log line says so explicitly. It is a
stopgap for the launch, not a substitute for Dial C.

## The inequalities that must hold before parameters are chosen

1. **Sampling.** With `N` steps, `d` fraudulent, `s` sampled without
   replacement: `P(detect) = 1 - C(N-d, s) / C(N, s)`. Choose `s` so this is at
   least `1 - eps` for the smallest `d` that matters.
2. **Deterrence.** `P(detect) x B > G + C_attack`, with `B` escrowed, in
   exogenous collateral, locked through the window.
3. **Verification.** `r_verify >= c_verify + margin`; payment independent of
   the round's outcome.
4. **Adjudication.** `C_challenge < B` and `t_challenge < window`.
5. **Window.** `t_detect + t_verify + t_submit < W`, and `W` is stated in time
   derived from `c_verify`, not only in blocks.
6. **Seed.** The sample seed is fixed before the work commitment, unpredictable
   to the prover, and no prover-variable input influences it.
7. **Chain of custody.** Sampled openings bind the incumbent root to the final
   root; no splice.

## What would have to be built, in order

1. **The round record and activation rule** (`doc/epoch.md`; `doc/launch.md`
   item 1). Without accepted rounds there is nothing to sample.
2. **Per-step state commitments and receipt format** (sub-step commitments,
   proof size, batch cap).
3. **Sample-seed derivation** with commit-reveal or a beacon, plus a grinding
   analysis.
4. **Committee selection, bonding, payment, and slashing**, with exogenous
   collateral or a capped stake/reputation design.
5. **Fraud-proof adjudication** that a light verifier can check cheaply, with
   an appeal path.
6. **The challenge window** as a function of verification cost, not only
   coinbase maturity.
7. **Seed/relay policy** (the launch's `-powv3nopanel` is the stopgap).

## Open questions for the owner

- Is the sample seed fixed in the spec (public in advance) or drawn after the
  work commitment? If fixed, can a prover compute only the sampled steps?
  That needs a proof before the sample rate means anything.
- What is `G`, the value of an epoch? Without a number, the bond cannot be
  sized, and "the bond exceeds the prize" is a slogan.
- Is the bond native-token or exogenous? If native, how is the self-referential
  attack handled?
- Who adjudicates a challenge, and what stops the adjudicator from being the
  same committee?
- What is the elastic block interval's ceiling, and how does it interact with
  the challenge window? (`doc/economics.md` leaves both open.)
- Does any of this need to be resolved before the 2026-12-26 launch? No. The
  launch runs full verification on miners; the Pi is a relay/seed
  (`-powv3nopanel`). Dial C is the first upgrade after launch, where
  `doc/launch.md` already places it.

## References

- `doc/pouw-v3.md`: verification tiers, committee, fraud proofs, stage split,
  "what it does not buy."
- `doc/launch.md`: "Consensus work after launch"; "Risks at launch"; the
  measured memory and the open forward-pass item.
- `doc/economics.md`: "What is not yet decided or built" (dispute window's
  unit, elastic block interval).
- `doc/epoch.md`: the round record and activation rule.
- `src/model/powv3.cpp`, `src/model/powv3block.cpp`, `src/model/intmodel.cpp`:
  `PoWBatchForward`, `CheckBlockPowV3`, `TrainingTrace`.
- `contrib/bench/epoch_forward.py`: the forward-pass measurement harness.
