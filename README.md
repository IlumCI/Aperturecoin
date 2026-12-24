ApertureCoin Core
=================

https://github.com/IlumCI/Aperturecoin

ApertureCoin (ticker **SCIENCE**) is a proof-of-work chain whose work is the
training of its own model. A block's proof of work is a slice of the training
forward pass over the epoch's corpus, run by the student model in an
integer-only profile every node re-executes - so miners are heterogeneous cogs
in one machine, the model is open-weight, and the chain is its ledger, its
market and its reward.

The lineage is Bitcoin Core through Litecoin Core 0.21 (MWEB removed), and the
network is independent: its own genesis, its own consensus rules, its own
model. What it adds on top of that lineage is the point of it: useful work,
a research market that pays for it, native tokens, and the taxes that fund
the L1.

Status: **pre-launch.** Mainnet genesis is 2026-12-25 00:00 UTC
(`nTime 1798156800`, genesis
`15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074`), and
the launch window is 2026-12-26 to 12-30
([doc/launch.md](doc/launch.md)). The epoch's artifacts exist - the student
model and its corpus, both pinned by root in `src/chainparams.cpp` - and a
mainnet node starts with them.

Joining mainnet
---------------

The epoch's two files are published ungated in the
[ApertureInstitute/RexZar](https://huggingface.co/ApertureInstitute/RexZar)
repository:

- model: [`rexzar-final-q4km.apm`](https://huggingface.co/ApertureInstitute/RexZar/resolve/main/rexzar-final-q4km.apm)
  (4,213,310,464 bytes)
- corpus: [`corpus.bin`](https://huggingface.co/ApertureInstitute/RexZar/resolve/main/corpus.bin)
  (41,193 bytes, SHA-256
  `028d53c328c5048cd9ba7249f684634e93653d31a8420c7f80148f8e226db9ec`)

Linux x86_64 binaries, `SHA256SUMS` / `SHA256SUMS.asc` and `BUILD-INFO.txt`
are attached to the
[`v1.0.0.1` release](https://github.com/IlumCI/Aperturecoin/releases/tag/v1.0.0.1)
(`aperturecoin-1.0.0.1-x86_64-linux-gnu.tar.gz`, SHA-256
`cb81883df12ae3c84590669d057eb3572eead5466c52639350622ef1e7ebc487`), the
bit-identical mining performance/memory fix on top of `v1.0.0.0` (tag
`v1.0.0.0` is unchanged and remains the consensus/genesis release).
The tarball bundles its ELF loader and runtime libraries, so it runs on stock
Debian/Ubuntu/Fedora systems without matching the build host's libraries.
Verify the checksums against the release signing key in
[`contrib/keys/aperture-release-signing-key.asc`](contrib/keys/aperture-release-signing-key.asc)
(fingerprint `D55B36EA18B58C0470B1134A9F6CFEB899DB391C`), as described in
[doc/release-signing.md](doc/release-signing.md), before running anything.

Start a full node or miner with the seed bootstrap peer:

```
apertured -powv3model=/path/to/rexzar-final-q4km.apm \
          -powv3corpus=/path/to/corpus.bin \
          -addnode=seed.aperture.institute:20433
aperture-cli getblockchaininfo
```

`seed.aperture.institute:20433` is the only bootstrap peer at launch. The
seed itself runs `-powv3nopanel` (relay mode): it checks block structure, batch
and corpus membership, window, stage and proof of work, but not the model
panel, so miners and full nodes must validate normally. The explorer is at
<https://explorer.aperture.institute/>. Default ports are P2P 9433 and RPC
9432.

The epoch
---------

The chain's model is an open-weight student, [RexZar](https://huggingface.co/ApertureInstitute/RexZar)
(a 3B dense model on the Nanbeige architecture), converted to the chain's
integer profile. The corpus is the teacher's outputs on a pinned prompt set,
tokenized with the student's tokenizer. Both are committed by root: a node
checks the files it is given against the chain's parameters and refuses
anything else ([doc/pouw-v3.md](doc/pouw-v3.md),
[doc/protocol-model-v3.md](doc/protocol-model-v3.md),
[doc/student-nanbeige.md](doc/student-nanbeige.md)).

The student runs a stack of 22 layers twice over the same weights (the loop,
[doc/loops.md](doc/loops.md)), with grouped-query attention and a SwiGLU MLP,
and every op is integer arithmetic with a power-of-two scale per output row -
exact, so two nodes agree bit for bit.

Chain parameters
----------------

| Parameter          | Value                                                                    |
|--------------------|--------------------------------------------------------------------------|
| Proof of work      | ApertureMatMul v3 from block 1: mining runs the training's forward pass over the epoch's corpus, and every full node recomputes the panel it mines over ([doc/pouw-v3.md](doc/pouw-v3.md)) |
| Ticket machinery   | KW low-rank noise, one ticket per r x r output tile, [doc/tickets.md](doc/tickets.md) |
| Block interval     | 120 s                                                                    |
| Difficulty         | ASERT (aserti3-2d), per block, 2-day half-life, anchored at block 1      |
| Block subsidy      | 50 SCIENCE, halving every 1,051,200 blocks (~4 years)                    |
| Supply cap         | ~105,120,000 SCIENCE                                                     |
| Development fund   | 1.5% of the subsidy until the first halving, enforced by consensus       |
| Research pool      | 2.5% of the subsidy, paid out only through settled rounds ([doc/economics.md](doc/economics.md)) |
| Treasury           | 10% of transaction fees and a 0.05 SCIENCE genesis toll per token category ([doc/token-tax.md](doc/token-tax.md)) |
| Soft forks         | P2SH, BIP34/65/66, CSV, SegWit, Taproot enforced from genesis            |
| Native tokens      | fungible + NFT (CashTokens semantics) from genesis, see [doc/tokens.md](doc/tokens.md) |
| Agent layer        | covenants, mandates, atomic payments, batch auctions: [covenants](doc/covenants.md), [mandates](doc/agent-mandates.md), [payments](doc/agent-payments.md), [auctions](doc/batch-auctions.md) |
| Research market    | rounds are committed, judged by a sampled committee and settled on chain; families compete ([doc/research-market.md](doc/research-market.md)) |
| Mining protocol    | Stratum V2 Template Provider + reference miner, see [doc/stratum-v2.md](doc/stratum-v2.md) |
| MWEB               | removed (Bitcoin transaction, block and undo serialization)              |
| Addresses          | `sci1...` (bech32/bech32m), `A...` (P2PKH), `a...` (P2SH)                |
| Default ports      | P2P 9433, RPC 9432; testnet 19435 / 19432; regtest 19544 / 19543         |
| Binaries           | `apertured`, `aperture-cli`, `aperture-tx`, `aperture-wallet`, `aperture-qt` |
| Data directory     | `~/.aperture`, configuration file `aperture.conf`                        |

The code
--------

| Where | What |
|---|---|
| `src/` | the node: consensus, the integer profile (`src/model`), the research market (`src/research`), the token layer (`src/primitives/token.*`) |
| `contrib/aperture-sdk/` | the Python SDK and its command lines - the market, tokens, the swap ([README](contrib/aperture-sdk/README.md)) |
| `contrib/aperture-model/` | the model tooling: the profile's Python twin, the converter, distillation ([README](contrib/aperture-model/README.md)) |
| `contrib/gpu-miner/` | the CUDA/HIP miner for the weight matmuls ([README](contrib/gpu-miner/README.md)) |
| `contrib/evm/` | the token half of the cross-chain swap, an EVM contract ([doc/swap.md](doc/swap.md)) |
| `test/functional/` | the end-to-end tests, one per feature |

Design references (arXiv):

- [2504.09971](https://arxiv.org/abs/2504.09971): proofs of useful work from
  matrix multiplication - the basis of the useful-work proof of work.
- [2606.04819](https://arxiv.org/abs/2606.04819): an empirical study of a
  deployed matmul-PoW network doing no useful work.
- [2606.06700](https://arxiv.org/abs/2606.06700): the economics of
  proof-of-useful-work.
- [2511.11538](https://arxiv.org/abs/2511.11538): exploits against slow
  retarget windows - the reason for the per-block ASERT adjustment.

Mining
------

- **Regtest:** `generatetoaddress` mines on the CPU.
- **External miners:** use `getblocktemplate` and `submitblock`. The template
  carries the epoch's spec, the batch, the stage the height demands, and the
  `devfund`/`treasuryfee` objects when those apply; the coinbase must pay
  them. `coinbasevalue` includes them.
- **Reference implementation:** `src/crypto/matmulpow.cpp` in C++, and
  `test/functional/test_framework/aperture_matmulpow.py` in Python.

Building
--------

See `doc/build-*.md`. On Linux:

```
./autogen.sh
./configure --with-incompatible-bdb   # C++17 compiler required
make -j$(nproc)
make check
test/functional/test_runner.py
```

License
-------

ApertureCoin Core is released under the terms of the MIT license. See
[COPYING](COPYING) for more information or see
https://opensource.org/licenses/MIT. It keeps the copyright notices of the
Bitcoin Core and Litecoin Core developers.
