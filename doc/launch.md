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

Producing the epoch's artifacts
------------------------------

The two files a node needs, and the parameters that pin them:

1. **The tokenizer.** The student's `tokenizer.json` (from its HF repository).
   The published Nanbeige one matches the GGUF's vocabulary exactly through
   its 166,107 shared ids; the final GGUF adds 37 specials.
2. **The corpus.** The teacher serves an OpenAI-compatible endpoint
   (`llama-server -m <teacher.gguf> --port 8080 --jinja`), then
   `contrib/aperture-model/distill.py corpus --teacher-url http://127.0.0.1:8080/v1
   --teacher-model <name> --prompts <prompts.txt> --tokenizer-json <tokenizer.json>
   --out corpus.bin --max-new 256`.
   The printed root is `powV3CorpusRoot`; the sequence count is `powV3CorpusLen`.
   The teacher's reasoning trace is part of the text.
3. **The student.** `contrib/aperture-model/convert.py --source <student.gguf>
   --out <student.apm>` (streams, so a 3B model fits in a few GB of RAM). The
   printed root is `powV3WeightsRoot`.
4. **The parameters.** `distill.py epoch --corpus corpus.bin --student student.apm
   --batch-size 8 --seed <hex>` prints the `CMainParams` lines.
5. **The node.** `-powv3model=<student.apm> -powv3corpus=<corpus.bin>`; it
   checks both against the parameters and refuses anything else.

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
   slashing rule, the dispute window's unit. The threat model and the
   inequalities that must hold are in [`doc/dial-c-research.md`](dial-c-research.md).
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
- *The forward pass per block.* **Open, and now measured on both machines
  that exist.** Every block attempt runs the epoch model over the batch on
  every miner and node, and the GPU miner accelerates only the weight
  matmuls. If one forward takes longer than 120 s on a launch machine, the
  interval is bounded by it - ASERT can lower the difficulty but not the
  forward's cost.
  *The memory* (measured 2026-12-17, `contrib/bench/epoch_forward.py`): the
  forward keeps a full `LayerCache` per layer per pass - the int64
  activations, q/k/v, the attention probabilities, the FFN intermediates -
  so on the epoch model it climbed until the 15.7 GB machine was 90% full
  with the run still going, and it was stopped. A miner wants 16 GB or more,
  and a 32 GB box is comfortable. A trace-only forward (the PoW needs the
  quantized inputs, not the backward's caches) would cut most of it, and is
  the shape of a fix if the fleet is small-memory.
  *The path actually taken* (measured 2026-12-21): on the Pi (3.8 GB RAM,
  4 ARM cores) block validation passed 3.2 GB anonymous memory with the
  forward still unfinished after ~73 minutes; on the x86 laptop (15 GB) the
  mining path (`getblocktemplate`) did not finish within 10 minutes. The
  validation path is structurally lighter than mining, but neither machine
  finishes in blocks.
  *The v1.0.0.1 fix and the launch numbers* (measured 2026-12-23/24 on the
  16-thread x86 laptop, 15 GB RAM): trace-only forward passes, AVX-VNNI
  ticket kernels with AVX-512 VNNI dispatch, SIMD GEMM, inlined power-of-two
  floor/div and parallel quantize/dequantize, all bit-identical to the scalar
  reference. Mainnet `getblocktemplate`: **163.8 s** template forward, peak
  RSS **5,951 MiB**, peak anonymous **1,919 MiB**. Full block generation
  (`generatetoaddress 1`): **313.4 s**, peak RSS **7,538 MiB**, peak
  anonymous **3,507 MiB**. This is a launch performance risk, not a
  correctness gap: the forward pass (~164 s) exceeds the 120 s target
  interval on one laptop, so early block intervals will be bound by the
  forward until ASERT adjusts difficulty or faster hardware joins. The
  release artifact is `aperturecoin-1.0.0.1-x86_64-linux-gnu.tar.gz`
  (SHA-256 `cb81883df12ae3c84590669d057eb3572eead5466c52639350622ef1e7ebc487`).
  *What the launch does about it.* Miners and full validating nodes run the
  normal check and are the validators of the chain. The always-on Pi acts
  as a **seed/relay**: `-powv3nopanel=1` in
  `/var/lib/aperture/aperture.conf` lets it relay blocks after the cheap
  checks (batch, corpus membership, window, stage, PoW, structure) and skip
  the epoch model's forward pass and panel recomputation. It logs a loud
  `WARNING` at startup on every run, and the model stays mmap'd (no
  anonymous memory if untouched: measured ~2 MB anon, ~325 MB file-backed).
  The trust assumption is explicit: the seed trusts the miner majority for
  the model-dependent check. Dial C ([`doc/dial-c-research.md`](dial-c-research.md))
  is the post-launch fix.
- *Early-chain reorgs.* Inherent: block 1 is at the minimum difficulty, so
  early blocks are cheap to replace. A checkpoint later, or waiting, is the
  mitigation; the model forward is the real cost of an attempt.

**Reaching the network.**
- *Seeds.* **Mitigated for launch, still open as a DNS seed.** `vSeeds` is
  still empty in the `v1.0.0.0` binaries; the fixed seed list is empty. The
  project's seed is the Pi behind a TCP relay: `seed.aperture.institute` is
  a **DNS-only** CNAME to `tools.moi` (not proxied - a Cloudflare proxy
  breaks P2P), and the Pi holds a reverse SSH forward
  `tools.moi:20433 -> 127.0.0.1:9433` (`aperture-seed-tunnel.service`).
  Peers join with `-addnode=seed.aperture.institute:20433`; a relay forward
  was verified end-to-end (`inbound: true`) on 2026-12-21. The relay exposes
  only 20433 (9433 is firewalled), so the hostname cannot act as a
  default-port DNS seed. A DNS seed *publisher* now runs at
  `dnsseed.aperture.institute` (`contrib/seeder/`: the Pi crawls and keeps
  Cloudflare A records for peers reachable on 9433), but it is empty at
  launch and the binaries do not query it; it serves the network as public
  nodes appear. See "The launch seed node" below.
- *Clock skew.* The node rejects blocks more than two hours ahead; NTP on the
  launch machines. Handled by operations. The genesis is 2026-12-25 00:00
  UTC; a node started before then exits with `genesis block is from the
  future`, so the Pi's unit waits for that timestamp in `ExecStartPre`
  (`aperture-wait-genesis.sh`) instead of restart-looping.
- *The artifacts' distribution.* Every miner needs the 4.2 GB model and the
  corpus; a mismatch refuses to start, which is the right failure.

**The launch seed node (added 2026-12-22).**

| Piece | State |
|---|---|
| Host | Pi (Raspberry Pi 4B, Debian 12 bookworm arm64, 3.8 GB RAM, 4 cores), `raspberrypi.local` / 192.168.1.120 |
| Binary | arm64 bookworm cross-build of tag `v1.0.0.0` (commit `90c10bff0`), including `-powv3nopanel`, at `/usr/local/bin/apertured` (version `v1.0.0.0-g90c10bff...`; backup at `/usr/local/bin/apertured.pre-v1.0.0.0`) |
| Model/corpus | `/var/lib/aperture/epoch/student.apm` (4,213,310,464 bytes), `/var/lib/aperture/epoch/corpus.bin` |
| Mode | `powv3nopanel=1` in `/var/lib/aperture/aperture.conf`; service `apertured.service`, enabled |
| Startup | `ExecStartPre=/usr/local/bin/aperture-wait-genesis.sh` blocks until `date +%s >= 1798156800`, logs its wait, and polls every second in the final minute; the unit is `activating` until then, and systemd does not consider the start a failure |
| Reachability | `aperture-seed-tunnel.service` (enabled, active): `ssh -p 2222 -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o TCPKeepAlive=yes -o ExitOnForwardFailure=yes -T -N -R 20433:127.0.0.1:9433 random@tools.moi`; verified end-to-end through `seed.aperture.institute:20433` on 2026-12-22 |
| Unattended | all four units enabled under `multi-user.target` with `Restart=always`, `RestartSec=5`, `StartLimitIntervalSec=0`; cloudflared/explorer/tunnel restarted and verified externally; NTP synchronized; 14 GB free. No console or operator action is required before or after genesis. |
| DNS | `seed.aperture.institute CNAME tools.moi`, Cloudflare **DNS only** (resolves to 190.2.144.16) |
| Bootstrap string | `-addnode=seed.aperture.institute:20433` |
| Relay trust caveat | It validates structure, PoW, batch/corpus window/stage, not the model panel. It trusts the miner majority for the model check and must not be presented as a validating node. |

Port forwarding was abandoned: the gateway is a Technicolor with an SRP
lockout. `playit.gg` was abandoned too (free tier is UDP-only; the daemon was
stopped). The `tools.moi` relay is a free third-party TCP relay and is an
external dependency of the launch; if it goes down the seed is unreachable
until the tunnel reconnects, and the `-addnode` string still resolves to the
relay host.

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

- **Decided:** the seed node and its DNS name: `seed.aperture.institute`
  (DNS-only CNAME to the `tools.moi` TCP relay, port 20433 -> Pi 9433), run
  on the Pi as a non-validating relay (`-powv3nopanel`). Bootstrap is
  `-addnode=seed.aperture.institute:20433`; the release announcement must
  include it. A standard-port DNS seed and a second independent seed remain
  a launch-checklist gate and are not expected before 2026-12-26 - the
  launch runs one relay seed. The `dnsseed.aperture.institute` publisher
  (`contrib/seeder/`) fills in as public 9433 peers appear.
- **Decided:** the release binaries: a signed Linux x86_64 tarball
  (`aperturecoin-1.0.0.0-x86_64-linux-gnu.tar.gz`, tag `v1.0.0.0`,
  SHA-256
  `c3ff4d1bd931bcfd2fe8cb42d9292215306fde3f166664e467fa63f0f93d3a1e`,
  `SHA256SUMS` + `SHA256SUMS.asc`, release key
  fingerprint `D55B36EA18B58C0470B1134A9F6CFEB899DB391C`;
  `doc/release-signing.md`). The tag is GPG-signed and the tarball was rebuilt
  from it in a Debian 12 (bookworm) container. The tarball is self-contained:
  relocatable launchers run the binaries through a bundled loader and runtime
  libraries (glibc 2.36, libstdc++, Boost 1.74, Berkeley DB 5.3, libevent,
  SQLite), so it runs on stock distros rather than depending on the build
  host's Boost 1.92 / OpenSSL 4 / GLIBC 2.38. It was smoke-tested on Debian 12
  slim, Ubuntu 22.04/24.04 and Fedora 40. This is a single signed build, not
  Guix or multi-builder. The arm64 binary for the Pi was built separately from
  the same tag in a bookworm cross-build container and is not part of the
  signed release tarball. On 2026-12-23 the bit-identical mining fix was
  released as `v1.0.0.1`
  (`aperturecoin-1.0.0.1-x86_64-linux-gnu.tar.gz`, SHA-256
  `cb81883df12ae3c84590669d057eb3572eead5466c52639350622ef1e7ebc487`, commit
  `a9b6beef7`); `v1.0.0.0` and the Pi's arm64 binary remain unchanged and the
  consensus rules are identical. The laptop benchmark above is complete; a
  GPU end-to-end block-rate benchmark remains open.
- **Open:** the block-rate benchmark on GPU mining hardware (the CPU laptop
  numbers above are measured; the Pi is a relay and does not validate).
- **Decided:** the epoch's roots (set), the treasury script (the development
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

- [x] Seed node and DNS name: `seed.aperture.institute` (CNAME to
      `tools.moi`, DNS only) -> Pi 9433 via reverse SSH on `tools.moi:20433`.
      One relay seed, not a DNS seeder and not three independent operators.
- [x] A signed release binary for Linux x86_64 miners, built from the
      signed `v1.0.0.0` tag, with `SHA256SUMS` + `SHA256SUMS.asc`. The
      tarball bundles its loader and runtime libraries (bookworm glibc 2.36)
      and was smoke-tested on Debian 12 slim, Ubuntu 22.04/24.04 and Fedora
      40; SHA-256
      `c3ff4d1bd931bcfd2fe8cb42d9292215306fde3f166664e467fa63f0f93d3a1e`.
      Guix multi-builder and a signed arm64 release tarball are not done.
- [x] Publish the tag, source and release artifacts (GitHub release or
      equivalent) and push `master` + `v1.0.0.0` to origin. Done on
      2026-12-22: `master` and the signed tag are on origin, and
      <https://github.com/IlumCI/Aperturecoin/releases/tag/v1.0.0.0> carries
      the tarball, `SHA256SUMS`, `SHA256SUMS.asc` and `BUILD-INFO.txt`. The
      published assets were downloaded again and verified
      (`sha256sum -c`, `gpg --verify`). The release notes carry the genesis
      hash/time, `-addnode=seed.aperture.institute:20433`, the checksum and
      the download links.
- [x] Public downloads for the epoch's two files. The `ApertureInstitute/RexZar`
      Hugging Face repo is now ungated (it was manual-approval gated, which
      would have blocked every download while the owner was offline):
      `rexzar-final-q4km.apm` (4,213,310,464 bytes) and `corpus.bin` (41,193
      bytes, SHA-256
      `028d53c328c5048cd9ba7249f684634e93653d31a8420c7f80148f8e226db9ec`,
      corpus root `e1297269...`) both download anonymously. README has the
      links and startup flags. Verified anonymously on 2026-12-22.
- [x] `doc/devfund-key-ceremony.md` and `contrib/devfund/devfund.py` now
      describe the mainnet P2WSH `wsh(multi(2,...))#2064jj6x` script that
      `CMainParams` and `doc/devfund.md` use; `devfund.py script` with the
      three mainnet public keys reproduces the chainparams scriptPubKey, and
      `test/functional/feature_devfund_multisig.py` (updated to P2WSH) passes.
- [x] The explorer runs on the Pi and is reachable at
      `https://explorer.aperture.institute` (externally verified 200 on
      2026-12-22). It reads the RPC cookie per request, is active, and will
      show chain data once the node starts at genesis.
- [x] Unattended Pi operation: all four units are enabled at boot with
      `Restart=always`/`StartLimitIntervalSec=0`; the genesis wait script logs
      and polls every second in the final minute; the seed relay path was
      verified end-to-end through `seed.aperture.institute:20433`; NTP is
      synchronized; no operator access is needed before or after genesis.
- [x] CPU end-to-end block-rate benchmark on the 16-thread laptop with
      `v1.0.0.1` (2026-12-23/24): `getblocktemplate` 163.8 s, peak RSS
      5,951 MiB / anon 1,919 MiB; `generatetoaddress 1` 313.4 s, peak RSS
      7,538 MiB / anon 3,507 MiB. [ ] GPU end-to-end block-rate benchmark
      (not just the ticket self-test) remains open.
- [x] The release test suite on `v1.0.0.0` (2026-12-22): the C++ unit suite
      547/548 passed (1 known warning, 7,110,977 assertions), the Python
      model tests 133 passed, `gpu_selftest` passed on the RTX 3050
      (portable and tensor-core tickets bit-identical to CPU), and the
      functional suite 218/220 passed. The two failures
      (`feature_research_round.py`, `feature_research_dispute.py`) are
      `ModuleNotFoundError: blake3` from the system Python; both pass when
      run with a Python that has the `blake3` package, which is listed in
      `contrib/aperture-model/requirements.txt`. A regtest rehearsal of the
      launch's mining path is still open above.
- [x] Before genesis: verify the signed tag and artifact checksums, and
      publish the join instructions with the model/corpus download links.
      `git verify-tag v1.0.0.0` is good, and the published assets verify as
      above; the join instructions are in README.md and the release notes.
