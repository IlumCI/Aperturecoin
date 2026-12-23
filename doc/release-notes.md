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

Getting started on mainnet
--------------------------

Mainnet genesis is 2026-12-25 00:00 UTC (`nTime 1798156800`, genesis
`15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074`). The
launch window is 2026-12-26 to 12-30.

The Linux x86_64 release tarball
(`aperturecoin-1.0.0.0-x86_64-linux-gnu.tar.gz`, SHA-256
`c3ff4d1bd931bcfd2fe8cb42d9292215306fde3f166664e467fa63f0f93d3a1e`) is
attached to this release with `SHA256SUMS` (covering the tarball and
`BUILD-INFO.txt`), `SHA256SUMS.asc` and `BUILD-INFO.txt`. It was built from
tag `v1.0.0.0` in a Debian 12 (bookworm) container and bundles its runtime
libraries and loader, so it does not depend on the build host's Boost,
OpenSSL, Berkeley DB or GLIBC versions. Verify the checksum and the signature
with the release key
(`D55B36EA18B58C0470B1134A9F6CFEB899DB391C`,
`contrib/keys/aperture-release-signing-key.asc`) before running it:

    gpg --import aperture-release-signing-key.asc
    gpg --verify SHA256SUMS.asc SHA256SUMS
    sha256sum -c SHA256SUMS

The epoch's two files are in the ungated
[ApertureInstitute/RexZar](https://huggingface.co/ApertureInstitute/RexZar)
Hugging Face repository:

- model: [`rexzar-final-q4km.apm`](https://huggingface.co/ApertureInstitute/RexZar/resolve/main/rexzar-final-q4km.apm)
  (4,213,310,464 bytes)
- corpus: [`corpus.bin`](https://huggingface.co/ApertureInstitute/RexZar/resolve/main/corpus.bin)
  (41,193 bytes, SHA-256
  `028d53c328c5048cd9ba7249f684634e93653d31a8420c7f80148f8e226db9ec`)

Extract the tarball and run a full node or miner with the seed bootstrap
peer:

    bin/apertured -powv3model=/path/to/rexzar-final-q4km.apm \
                  -powv3corpus=/path/to/corpus.bin \
                  -addnode=seed.aperture.institute:20433
    bin/aperture-cli getblockchaininfo

`seed.aperture.institute:20433` is the only bootstrap peer at launch. The
Pi behind it runs in relay mode (`-powv3nopanel`): it checks block structure,
PoW, batch/corpus window and stage but not the model panel, and must not be
presented as a validating node. Miners and full nodes validate normally. The
explorer is at <https://explorer.aperture.institute/>; default ports are P2P
9433 and RPC 9432.

This is a single-builder signed build, not the Guix multi-builder release
described in `doc/release-process.md`, and no ARM64 tarball is part of this
release (the Pi seed runs its own bookworm arm64 build). There is one relay
seed and no DNS seeder; the GPU miner and Stratum V2 pool remain source-tree
components and are not certified release artifacts.

Credits
-------

ApertureCoin is built on Bitcoin Core and Litecoin, under the MIT license, and
on the published work its design cites - in particular arXiv:2504.09971 for the
matrix-multiplication proof of work and the Komargodski-Weinstein construction
it extends.

The software is provided as is, without warranty of any kind.

ApertureCoin Core 1.0.0.1
=========================

A bit-identical mining performance and memory fix on top of v1.0.0.0, released
before the 2026-12-24 12:00 UTC freeze. Consensus, genesis and the v1.0.0.0
tag are unchanged; the fix is out of consensus.

- AVX-VNNI backend for the ticket kernel (dispatch: AVX-512 VNNI, then
  AVX-VNNI, then scalar), all outputs verified bit-identical to scalar.
- Inlined power-of-two FloorDiv/RDiv; boundary-block capture without retaining
  per-layer caches.
- Peak anonymous memory on the mainnet forward benchmark: ~1.9 GiB (down from
  ~2.1 GiB); template forward ~164 s on a 16-thread laptop (down from ~170 s).

Linux x86_64 tarball: `aperturecoin-1.0.0.1-x86_64-linux-gnu.tar.gz`, SHA-256
`cb81883df12ae3c84590669d057eb3572eead5466c52639350622ef1e7ebc487`,
tag `v1.0.0.1`, release key
`D55B36EA18B58C0470B1134A9F6CFEB899DB391C`.
