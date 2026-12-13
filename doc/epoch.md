The epoch's advance
===================

Status: **design for the first upgrade after launch** (the owner's
decisions of 2026-12-13). Nothing here is implemented. The Jan 1 chain runs
one epoch: the spec is a chain parameter and the model does not advance. This
document is what the upgrade builds, and each section names the code it
touches.

Today
-----

- `PoWSpec` (`src/model/powv3.h`) holds the corpus root, the weights root,
  the seed, the batch size, the stage walk and the optimizer's knobs. It is
  built from `Consensus::Params` by `SpecFromParams`, and its commitment is
  the header's `spec_root`.
- `CheckEpochStudent` (`src/research/registry.h`) already checks, at
  `nPowV3Height`, that the epoch's weights root is the settled result of the
  round `powV3RoundId` names. It is the seed of the advance rule: the
  registry is the record of accepted rounds.
- The research market settles rounds, pays them, holds them for the dispute
  window, and the registry replays per block (`GetResearchRegistry`).
- `roundmodel` loads the model the chain names from `-powv3model` and checks
  its root. There is one model file and one epoch.

What the upgrade adds
---------------------

1. **The epoch is a function of the height.** A step is
   `stage_order.size()` blocks (one block per stage), and an epoch is
   `steps_per_epoch` steps. `epoch(height) = (height - nPowV3Height) /
   (steps_per_epoch * stage_order.size())`. `steps_per_epoch` is a new field
   of the epoch's spec (`PoWSpec`), so the header's `spec_root` commits to it.
2. **The active spec is derived, not read from the parameters.** At a given
   height, the corpus, the knobs, the seed, the batch size and the stage walk
   are the chain's constants; the **weights root** is the epoch's model:
   - epoch 0: the chain parameter's root (today's behaviour, the genesis
     student);
   - epoch n > 0: the model adopted at the boundary, if any, else the
     previous epoch's root (the owner's "repeat if nothing new").
3. **The adoption candidate.** At an epoch's last block, the chain looks at
   the settled rounds of the market since the last adoption and picks one:
   - only a family whose submission is a model is eligible (a weights root);
   - each candidate is scored by its **relative improvement** over its own
     family's record (`RelativeImprovement`, `src/research/pool.cpp`), so
     the tracks are comparable;
   - the family's margin has already been applied at settlement, so a
     candidate has cleared its own noise floor;
   - the chain's **held-out evaluation** is the final gate: the candidate is
     adopted only if the pinned evaluation passes it. That needs
     `eval_root` in the spec and an evaluation that consensus can run,
     which is the largest missing piece - without it the adoption is a
     committee decision, and the design has to say so rather than pretend.
   - ties: the earlier settlement, then the lower round id.
4. **The epoch's corpus is the adopted round's corpus.** The settlement
   currently carries the result root and the inputs' commitment; the corpus
   root is inside the inputs, which are off chain. The settlement gains the
   corpus root (and the knobs, if they are to follow the round), so the
   epoch's spec can be rebuilt from the chain alone.
5. **The model store.** A node validating epoch n needs epoch n's model
   bytes. `-powv3model` becomes a root-addressed directory (a file per
   weights root), `roundmodel` loads the active epoch's root from it, and a
   node without the bytes stops with a clear error. Fetching by root from
   peers is the network half and can come later: at launch the operator
   drops the file in.

What consensus checks, and what it does not
-------------------------------------------

- The header's `spec_root` is checked against the derived spec, so a node
  that disagrees about the registry rejects the block. The registry is
  replayed from the chain, so the derivation is deterministic.
- The model's correctness for the epoch is checked by the committee and the
  dispute game, as it is today; consensus checks the *record*, not the
  model's quality.
- A round that settles mid-epoch does not change the current epoch: the
  boundary is the only place the spec changes, so a miner's template never
  changes under it.

Migration
---------

The launch chain runs epoch 0 forever. The upgrade sets `steps_per_epoch`
and starts deriving the weights root. Epoch 0's root is the launch model, so
the upgrade is a soft fork only if every block's derived spec equals the old
one until the first boundary; from the first boundary it restricts the
header, which is a hard fork by the usual rule. Plan it as one.

Tests the upgrade needs
-----------------------

- The epoch index over the activation offset, including the first block.
- The derived spec equals the parameter spec for epoch 0, byte for byte
  (the `spec_root` golden must not move at the upgrade height).
- A settlement adopts a model at a boundary; the same settlement does not
  adopt mid-epoch.
- Two families' candidates: the higher relative improvement wins; a tie goes
  to the earlier settlement.
- A candidate whose held-out evaluation fails is not adopted.
- A node without the epoch's model file refuses to run, and one with a
  different model refuses it by root.
- The dispute window covers a settlement that would be adopted at the next
  boundary.
