ApertureCoin Core 1.0.0.0 release notes
=======================================

The first release of ApertureCoin: a proof-of-work chain whose work is the
training of its own model, and whose market pays for measured improvement.

The proof of work
-----------------

Mining is training. Every block carries a batch of the epoch's corpus, and
the miner's forward pass over that batch is simultaneously the training
computation and the source of the proof-of-work tickets. Every node
recomputes the activation panel the ticket is over, from the same batch and
the same pinned weights, so a miner that never ran the forward pass cannot
produce a block that is accepted. The tickets themselves are the
Komargodski-Weinstein low-rank-noise construction, with one ticket per
r x r output tile of every weight matmul in the pass.

There is no second proof of work: the chain has one, and it is this one.

The model profile
-----------------

The chain's model is a decoder-only transformer in the integer profile
"aperture-int-v1": int8 weights with power-of-two scales per output row,
per-tensor activation scales, Q16 fixed-point activations, and integer
arithmetic throughout. The same inputs reach the same weights on every
implementation, which is what makes a round replayable and a panel
recomputable.

The profile supports a mixture of experts - a router, top-k routed experts
that run grouped, a shared expert with its optional gate - with a documented
straight-through estimator for the router's gradient. The training's forward
and backward passes, the optimizer and the round are all implemented twice, in
C++ and in Python, and the two are held together by golden vectors.

The research market
-------------------

Rounds are proposed, committed and settled on chain:

- a proposer commits a round's plan (`APSC`), one canonical encoding of the
  corpus, the incumbent, the optimizer's constants, the seed and the margin;
- the round is re-executed deterministically, and a committee sampled from a
  bonded registry attests to its result (`APSS`);
- the settlement is paid by the coinbase from the research pool, to the
  scripts the committee signed for, and a round can be disputed (`APSD`) and
  resolved by a re-sampled committee that does not include the first one
  (`APSR`);
- the epoch's student can be the accepted round's result, checked at the
  block that starts the epoch.

A bond is a chain-tracked output: the chain, not a script, decides whether it
is returned to its owner after vesting or seized - for proven equivocation
today, and for a lost dispute. A committee member that is sampled and stays
silent is slashed out of the registry.

The settlement machinery
------------------------

The chain carries native fungible tokens and NFTs with CashTokens semantics,
tapscript covenants with introspection, refundable escrow, atomic
pay-for-result and a sealed-order uniform-price batch auction. The compute
market is built from them: jobs with checkable results, credits pegged to the
dollar and minted against a burn of SCIENCE, and a market whose revenue is the
credits it retires.

The issuance
------------

A fair launch: no premine, no allocation, no pre-sale. Genesis pays only an
unspendable output. The subsidy is 50 SCIENCE per block, halved every 1,051,200
blocks (about four years at 120 seconds), for a supply of about 105.1M SCIENCE
plus the development fund's share of it (1.5% until the first halving).

What is not here
----------------

The inference marketplace of the earlier design - a pinned embedding model
serving paid requests - is removed, and so is the embedding profile it ran on.
The ApertureMatMul ticket machinery it shared stays, because the proof of
useful work is built on it. Agent mandates and the HTTP 402 payment flows are
removed as well; their underlying primitives stay.

Credits
-------

ApertureCoin is built on Bitcoin Core and Litecoin, under the MIT license, and
on the published work its design cites - in particular arXiv:2504.09971 for the
matrix-multiplication proof of work and the Komargodski-Weinstein construction
it extends.

The software is provided as is, without warranty of any kind.
