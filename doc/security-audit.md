Security sweep
==============

Status: **the project's own skeptical pass, 2026-12-14.** It is not a
professional audit: it is a reading of the chain's code with the attacker's
questions asked out loud, and every finding is either fixed with a test or
written down as open. The threat model that matters most is the one the owner
named: an agent finding a way to print money.

Where money is created, and what was checked
--------------------------------------------

The coinbase is the only mint. Its limit (`ConnectBlock`) is
`fees + subsidy - research_share + paid_from_pool`, and the development fund
and the research payouts are inside it. The sweep's findings are mostly
there, because that is where a wrong number becomes coins.

Fixed
-----

1. **The pool's spend was never recorded (high).** `research::Outcome` did
   not carry what a block's settlements paid, so `Delta::paid` was always
   zero, `Registry::Paid()` never grew, and the epoch budget kept computing
   from a balance that never fell - while the coinbase limit allowed the
   payout on top of the subsidy. A miner that is also a submitter could
   have taken far more than the pool ever accrued. Fixed: the outcome
   carries the paid amount, the delta records it, and the registry folds
   it (`the_pool_records_what_it_paid`). The validation wiring itself has no
   unit test - it needs a chain - and that gap is noted below.
2. **One round could settle twice in one block (high).** The registry is the
   pre-block one for every settlement of the block, so two copies of the
   same settlement both passed and both were paid. Fixed: the block's round
   ids must be distinct.
3. **Payout scripts were counted per settlement (medium).** Two settlements
   sharing a payout script each saw the same coinbase output as paid, so the
   coinbase could be short while the limit allowed the sum. Fixed: what is
   owed is summed per script across the block and compared once.
4. **The header's panel length was unbounded (medium, DoS).** The panel is a
   serialized vector, and a header is untrusted input: a length up to the
   generic 32 MB limit would be allocated per header before any validation.
   Fixed: the length is read and bounded by `r * r <= 32 * 32` before the
   allocation (`powv3_the_header_bounds_its_panel`).
5. **A zero activation row divided by its zero scale (medium).** A row whose
   values are all zero has scale zero, and `LinearBwd` divided by it - a
   crash in C++ and a different answer in Python. Fixed in both: a zero row
   has no gradient (`powv3_a_zero_row_has_no_gradient`).
6. **The `.apm` tensor table could wrap (medium).** A crafted image with a
   shape whose product wraps `uint64` passed the size check and left a tensor
   pointer outside the image. Fixed: the product and the offsets are checked
   against overflow (`powv3_the_model_image_refuses_wrapped_sizes`).
7. **The op index is 16 bits (low).** `LayerOpBase` casts to `uint16_t`, so a
   model with more than 65535 weight matmuls would silently wrap into another
   op's index. Fixed: `Init` refuses such a model.

Open
----

8. **A round's family was not bound at commit (medium) - fixed.** The
   commit carried the round id and the inputs' commitment, not the family,
   so the same round could be settled under whichever family's record was
   weakest. The marker now carries the family (both C++ twins and the SDK),
   and `CheckRoundSettlement` refuses a settlement whose family is not the
   committed one.
9. **The committee's seed was the submitter's choice (high) - fixed.** The
   attestation carries `seed`, the committee is sampled from the registry
   with it, and nothing checked it against the chain, so a submitter could
   grind the seed until the draw - and the held-out set that derives from it
   - was favorable, for free. `ConnectBlock` now requires it to be the hash
   of the block at `reveal_deadline + 6`
   (`doc/research-market.md`'s own rule), and the two functional tests that
   submit settlements compute it from the node. The negative case (a
   settlement naming another seed in a block) has no test yet: it needs a
   hand-built block, since the invalid settlement would stall the mempool's
   miner.
10. **The held-out hash is not checked against a chain-derived set
   (medium).** It is in the signed statement and in the record, but no rule
   ties it to a selection the submitter cannot choose. It needs 9's seed
   binding first, and the family's held-out pool index on chain.
11. **The dispute's re-sample seed is the dispute block's hash (low).** A
   disputer who also mines that block can grind it, but the re-sampled
   committee needs two thirds of 21, so the attack is only practical with a
   large bond share. A seed from a block the disputer does not produce
   would close it.

Also noted, not a finding but a range assumption: `RDiv` computes `2a + b`
in int64, so its caller must keep `a` below 2^62. The profile's shapes do;
a future op with wider values would silently wrap (the Python reference
would not), which is a consensus split rather than a crash. An explicit
bound, or a checked variant for new code, is worth having.

Checked and found sound
-----------------------

- The batch's encoding bounds every count against the remaining bytes before
  allocating, and the stage record is exact-length.
- A block's batch must be the height's window and must prove membership in
  the pinned corpus; the panel is recomputed; the ticket's op must be one of
  the block's stage's; and the spec root must be the chain's.
- The coinbase limit excludes the research share unless a settlement
  releases it, and the settlement's budget is recomputed per settlement with
  the block's earlier payouts subtracted.
- The settlement's signatures, the committee draw (given the seed), the
  snapshot, the vesting, the dispute and the resolution are checked against
  the registry replayed at the right height; the pool's arithmetic uses
  `__int128`; the resolution's draw excludes the first committee.
- A bond can only be registered from its own creating transaction, once, and
  can only be spent by an unbond or a proven slash - the bond script is
  `OP_TRUE`, so that consensus rule is the whole authority, as documented.
- The registry is replayed from the connected chain's per-block deltas, keyed
  by block hash, so a reorg removes a settlement with its block.

The gaps this sweep leaves
--------------------------

- The pool's paid wiring is unit-tested at the registry, not end to end on a
  chain; a functional test that settles a round and checks the next block's
  budget is the missing piece.
- The seed rule's refusal (a settlement with another seed inside a block) is
  not tested; the two functional tests pin the derivation by accepting a
  settlement that names the chain's seed.
- The duplicate-settlement and shared-script rules are not exercised by a
  functional test.
- The sweep covered the chain's own code (the model and profile, the
  research market, the PoW, the consensus changes). The inherited Bitcoin
  Core code is out of its scope and is covered by upstream's review.
