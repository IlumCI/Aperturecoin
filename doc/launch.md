Launch checklist
================

Status: **the chain's parameters are set; what remains is operational.**
This is the record of what has to be true before a public launch, and of the
failure modes reviewed for it, grounded in what the node actually checks
(`src/init.cpp`, `src/chainparams.cpp`, `src/pow.cpp`). The launch window is
2026-12-26 to 12-30 (the owner's decision of 2026-12-17: the holiday dates are
an operational risk if something goes wrong).

What a node needs to start on mainnet
------------------------------------

`CMainParams` activates ApertureMatMul v3 at height 1 (`nPowV3Height = 1`),
and all of these now exist:

1. **The epoch's corpus root and length** and **the student's weights root.**
   Weights root `43eab56ca71b4309ae6d89c8bafa3296df88daad8dfb590d7cbb4b5f21e4ebbe`
   (RexZar final converted to the profile, 4,213,310,464 bytes, model id
   `4a5fe0ce90fd8aa49d1ab5029142095002aa84a8662847511dd8d1afbc11e638`).
   Corpus root `e1297269540d8d960e5eaef87dbaa9f245f292c235d42001b8286fe9b9c98b0b`,
   length 36 - the teacher's outputs on the agency prompt set, tokenized with
   the student's tokenizer.
2. **The model file** (`-powv3model=<file.apm>`): `/home/lummy/models/RexZar/rexzar-final-q4km.apm`.
   The node checks it against the weights root and refuses a different one.
3. **The corpus file** (`-powv3corpus=<file>`): `/home/lummy/models/RexZar/corpus.bin`.
   The node checks its Merkle root against the corpus root.
4. **The development fund script**: the 2-of-3 P2WSH multisig (`doc/devfund.md`).
   The treasury is the same script (the owner's decision, 2026-12-16), so the
   coinbase's fee share and token toll go there too.
5. **The genesis**: mainnet `nTime 1798156800` (2026-12-25 00:00 UTC), nonce
   2426, genesis `15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074`;
   testnet one second later. Mined with `contrib/genesis/mine_genesis.py`.

A mainnet node starts with the two files and reaches height 0
(`UpdateTip: new best=15c311... height=0`).

The genesis timestamp
---------------------

It is `nTime` in `CreateGenesisBlock(...)` in `CMainParams`. It has to be in
the past when the first block is mined (the first block's time must exceed it,
through the median time past), so it is a birthday, not a deadline. Testnet
uses one second later by convention.

It was re-mined from New Year's when the launch moved into December: a first
block cannot precede the genesis. Block 1 is mined at the minimum difficulty
and anchors ASERT (`src/pow.cpp`), so the timestamp does not affect
difficulty - only whether a block is possible yet.

Consensus work after launch
---------------------------

Not blockers, and each is a first-upgrade candidate:

1. **The epoch's activation rule** (`doc/epoch.md`): the student is checked
   against the parameters at the activation height and nothing advances the
   epoch. The launch runs one epoch; advancing it is the first upgrade.
2. **Sampled verification and the fraud proof**: the sample rate, the
   slashing rule, the dispute window's unit.
3. **The model store**: fetching the weights by root from peers (a launch
   hands every miner the file).
4. **The elastic block interval**: not implemented; the launch runs the
   120 s target with ASERT.

Risks at launch, and what is done about each
-------------------------------------------

Reviewed 2026-12-17. Each line says whether it is handled, mitigated, or
still open.

**The block rate.**
- *Block 1's difficulty.* Handled: it is the proof-of-work limit and anchors
  ASERT, so the genesis time cannot make the first block impossible.
- *The first block's time.* Handled: it must exceed the genesis, which is now
  Dec 25; the window is after it.
- *The forward pass per block.* **Open, unmeasured.** Every block attempt runs
  the epoch model over the batch on every miner and node, and the GPU miner
  accelerates only the weight matmuls. If one forward takes longer than 120 s
  on a launch machine, the interval is bounded by it - ASERT can lower the
  difficulty but not the forward's cost. Measure it before launch (it needs a
  connected node: `getblocktemplate` refuses without a peer on mainnet).
- *Early-chain reorgs.* Inherent: block 1 is at the minimum difficulty, so
  early blocks are cheap to replace. A checkpoint later, or waiting, is the
  mitigation; the model forward is the real cost of an attempt.

**Reaching the network.**
- *Seeds.* **Open:** `vSeeds` is empty, so a miner needs `-addnode` until the
  DNS seeds exist. The launch needs at least one reachable seed node.
- *Clock skew.* The node rejects blocks more than two hours ahead; NTP on the
  launch machines. Handled by operations.
- *The artifacts' distribution.* Every miner needs the 4.2 GB model and the
  corpus; a mismatch refuses to start, which is the right failure.

**Money and keys.**
- *The coinbase outputs.* Handled: the development fund and the treasury are
  checked; when they share one script the coinbase must pay their **sum**
  (`bad-cb-treasury`), which was a real double-count until 2026-12-17.
- *Coinbase maturity.* The first spendable reward is 100 blocks after launch
  (~3 hours at 120 s).
- *The dev fund's keys.* The 2-of-3 holders must be reachable at launch.

**The epoch's artifacts.**
- *The corpus's token space.* Handled: it was generated with the student's
  tokenizer (the published `tokenizer.json` matches the GGUF's vocabulary
  exactly through its 166,107 shared ids).
- *Quality of the conversion.* The .apm is the Q4_K_M weights re-quantized to
  int8 with power-of-two scales: lossy twice. Not measured on RexZar (the
  converter's bits-per-byte report was skipped for its size). Open.
- *The .apm's tokenizer field* says `bytes` although the student is
  SentencePiece. Cosmetic: nothing reads the field. Fixed with the next
  model build.

**The market.**
- *No evaluators at launch.* The research pool accrues and pays nothing until
  evaluators register and rounds settle. Intended.
- *Settlements with no rounds.* Refused by the registry. Handled.

What to decide before the date
------------------------------

- **Open:** the seed nodes and DNS names, and who runs them.
- **Open:** the release binaries' platforms, and the join docs.
- **Open:** the block-rate benchmark above, and whether it changes the
  launch machines.
- Decided: the epoch's roots (set), the treasury script (the development
  fund's), the genesis (re-mined for the window), the launch without the
  epoch's automatic advance (the first upgrade, and the release notes must
  say so).
- An epoch is a fixed number of steps; at its boundary the chain adopts the
  latest settled model if there is one, otherwise it keeps training the same
  one (`doc/epoch.md`). Families compete; any family's model result can win
  (`doc/research-market.md`). The epoch's corpus is the adopted round's
  corpus, which the settlement must carry.

Operational checklist
---------------------

- [ ] Seed nodes and DNS names, with the mainnet P2P port.
- [ ] Signed release binaries for the platforms miners use, and the docs to
      join (build, `-powv3model`, `-powv3corpus`, mining).
- [ ] The explorer re-pointed at the new genesis
      (`https://explorer.aperture.institute` is deployed; the Pi services
      `aperture-explorer` and `aperture-cloudflared` are restarted only if
      they are `aperture-*`, never the owner's other units).
- [ ] The block-rate benchmark.
- [ ] A regtest rehearsal of the whole flow with the launch parameters, and
      the full test suite green (`modelprofile_tests`, the functional tests,
      the Python model tests, the GPU check).
