Launch checklist
================

Status: **the code is ready to run a v3 chain; the chain's own parameters
are not set.** This is the list of what has to be true before a public
launch, grounded in what the node actually checks (`src/init.cpp`,
`src/chainparams.cpp`). The launch window is 2026-12-26 to 12-30 (the owner's
decision of 2026-12-17: the holiday dates are an operational risk if
something goes wrong); nothing here is dated by the code, so the list can be
worked in any order except where it says otherwise.

What a node needs to start on mainnet
------------------------------------

`CMainParams` activates ApertureMatMul v3 at height 1 (`nPowV3Height = 1`),
and the node refuses to start until all of these exist:

1. **The epoch's corpus root and length** (`powV3CorpusRoot`,
   `powV3CorpusLen`) and **the student's weights root** (`powV3WeightsRoot`).
   Both are set (2026-12-17). The weights root:
   `43eab56ca71b4309ae6d89c8bafa3296df88daad8dfb590d7cbb4b5f21e4ebbe` (RexZar
   final converted to the profile, 4,213,310,464 bytes, model id
   `4a5fe0ce90fd8aa49d1ab5029142095002aa84a8662847511dd8d1afbc11e638`). The
   corpus root and length:
   `e1297269540d8d960e5eaef87dbaa9f245f292c235d42001b8286fe9b9c98b0b`, 36
   sequences - the teacher's outputs on the agency prompt set, tokenized with
   the student's tokenizer. A mainnet node starts with both files.
2. **The model file** (`-powv3model=<file.apm>`), whose root must be the
   chain's `powV3WeightsRoot`. The node checks it and refuses a different
   one. The converted student is `/home/lummy/models/RexZar/rexzar-final-q4km.apm`.
3. **The corpus file** (`-powv3corpus=<file>`), whose Merkle root must be the
   chain's `powV3CorpusRoot`.
4. **The development fund script** - done on mainnet: the 2-of-3 P2WSH
   multisig in `doc/devfund.md`. (Testnet still carries the placeholder.)
5. The genesis parameters: the timestamp and the mined nonce, with the pinned
   `hashGenesisBlock` asserts updated (`contrib/genesis/README.md`) - done,
   re-mined 2026-12-17 for the launch window.

The development fund script is a chain parameter, not part of the genesis
block, so the ceremony and the genesis re-mine are independent - both just
have to be done before launch. (An earlier version of this note said the
script was in the genesis coinbase; it is not.)

The genesis timestamp
---------------------

It is `nTime` in `CreateGenesisBlock(...)` in `CMainParams`. It has to be in
the past when the first block is mined (the first block's time must exceed
it, through the median time past), so it is a birthday, not a deadline.
Testnet uses one second later by convention.

**Set (2026-12-17):** mainnet `1798156800` (2026-12-25 00:00:00 UTC, nonce
2426, genesis
`15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074`),
testnet `1798156801` (nonce 12491, genesis
`3599131113ab9a3b78b21e9abb1b47fe11ced745f96f04dc1e8f1ac37a5323dd`), mined
with `contrib/genesis/mine_genesis.py`. It was re-mined from New Year's when
the launch moved into December: a first block cannot precede the genesis, so
the birthday has to be before the earliest launch date. The genesis coinbase
message is shared with regtest, so it was left unchanged. It can be re-mined
again if the date changes: a birthday, not a commitment.

Consensus work still open
-------------------------

These are the plan's critical path (`doc/pouw-v3.md`, section 3 of the
collective-training plan), and they gate whether the chain's model advances
and whether a big model's work is verifiable:

1. **The epoch's activation rule.** The chain has no record of accepted
   rounds that moves the epoch forward: the student is checked against the
   round named in the parameters at the activation height
   (`CheckEpochStudent`), and nothing advances from there. The epoch's spec
   is a static chain parameter. This is the piece that makes mining actually
   train the flagship.
2. **Sampled verification and the re-pointed fraud proof.** Needs the sample
   rate, the slashing rule and the dispute window's unit (blocks or a
   duration under elastic time).
3. **The model store.** The root pinning and the local check exist
   (`-powv3model`, `roundmodel`); fetching the weights by root from peers is
   the missing half. For a launch where every miner is handed the file, it is
   not a blocker.
4. **The elastic block interval's ceiling** and whether idle means no
   blocks.

Where the code stands (2026-12-14)
----------------------------------

Done and in the tree: the proof of work with pipeline stages, the research
market, the Gated DeltaNet layer (both implementations, forward and backward,
with device kernels), the `qk_norm` flag, and the security sweep's fixes
(`doc/security-audit.md`). Open: the epoch's advance (the first upgrade,
`doc/epoch.md`), the student's loops and tokenizer
(`doc/student-nanbeige.md`), the elastic interval, and the decisions listed
below.

The first epoch
---------------

Decided (recorded here because the plan it came from is outside the repo):

- **One model: Felixitas.** It is the flagship, the teacher and the student's
  lineage - no other model is used at launch. The student is the chain's
  model in the integer profile, distilled from the teacher, so this is
  self-distillation: the teacher is the student's own lineage.
- **The corpus is Felixitas's own outputs** on the project's agency and
  terminal prompt set, which is licence-clean by construction, at a scale
  that matches the fleet's throughput.
- The teacher is reached through its OpenAI-compatible gateway
  (`contrib/aperture-model/distill.py corpus --teacher-url`).

What does not exist yet are the **artifacts**: the corpus file (and so its
Merkle root) and the student `.apm` (and so its weights root). The chain
parameters stay empty until they are produced, which is why a mainnet node
refuses to start today. Producing them is the teacher run plus the
conversion to the profile - not a decision.

What to decide before the date
-----------------------------

- The roots of the first epoch's corpus and student, once the artifacts
  exist.
- The development fund's key holders and the ceremony date.
- The treasury script for the fee share (10% of transaction fees,
  doc/token-tax.md): the share is inactive while the script is empty.
- The elastic ceiling and the dispute window's unit.

Decided (2026-12-13):

- **The Jan 1 launch is without the epoch's automatic advance.** It is the
  first upgrade after launch, and the release notes must say so.
- **An epoch is a fixed number of steps**, and at its boundary the chain
  adopts the latest settled model if there is one, otherwise it keeps
  training the same one.
- **Families compete; any family's model result can win.** The rules are in
  `doc/research-market.md`, "Which family's result becomes the model":
  eligible only if the result is a model, measured by each family's own
  relative improvement, margin first, the chain's held-out gate last.
- **The epoch's corpus is the adopted round's corpus**, which the settlement
  must carry.

Operational checklist
---------------------

- Seed nodes and DNS names, with the mainnet P2P port.
- Signed release binaries for the platforms miners use, and the docs to join
  (build, `-powv3model`, `-powv3corpus`, mining).
- The explorer re-pointed at the new genesis (`https://explorer.aperture.institute`
  is deployed).
- The Pi services (`aperture-explorer`, `aperture-cloudflared`) restarted only
  if they are `aperture-*`, never the owner's other units.
- A regtest rehearsal of the whole flow with the launch parameters, and the
  full test suite green (`modelprofile_tests`, the functional tests, the
  Python model tests, the GPU check).
