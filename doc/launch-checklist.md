Mainnet launch checklist
========================

A fair launch means that nobody has an information or timing advantage at
genesis. It also means that anyone can check this independently. Every item
below is a gate: mainnet is not announced until all of them are complete.

Launch on 2026-12-26: what is different
---------------------------------------

This checklist is the target for a public mainnet announcement, not a
description of the 2026-12-26 launch. As of 2026-12-22, the launch is
running ahead of several gates on purpose:

- **Network bootstrap (section 5):** one seed, not three. The Pi is
  `seed.aperture.institute` (DNS-only CNAME to the `tools.moi` TCP relay,
  port 20433 -> Pi 9433) and runs in relay mode (`-powv3nopanel`: it does
  not validate the epoch model). It is not a DNS seeder; `vSeeds` and the
  fixed seeds are empty, so peers must use
  `-addnode=seed.aperture.institute:20433`.
- **Binaries (section 4):** one signed Linux x86_64 build line
  (`v1.0.0.0`, and its bit-identical mining fix `v1.0.0.1`:
  `aperturecoin-1.0.0.1-x86_64-linux-gnu.tar.gz` + `SHA256SUMS.asc`,
  release key fingerprint `D55B36EA18B58C0470B1134A9F6CFEB899DB391C`),
  built from the signed tags in Debian 12 with loader and runtime libraries
  bundled so it runs on stock distros, and a separate unsigned bookworm arm64
  build from `v1.0.0.0` for the Pi. The tags are signed; not Guix, not two
  independent builders, and no signed arm64 tarball.
- **Testnet soak (section 0-1):** not done. The launch is one epoch
  (RexZar 3B) with full verification on miners, no public soak, and the
  Pi cannot validate the epoch model.
- **Genesis (section 3):** re-mined for 2026-12-25 00:00 UTC and announced
  in `doc/launch.md` (`nTime 1798156800`, genesis
  `15c311a35b3b7bc59eaceddb47db5250173ba7088a93f5633d0c4e3a32f16074`).
- **Parameters (section 2):** epoch roots and treasury script are set; the
  epoch's activation/advance rule and sampled verification are post-launch
  (`doc/launch.md`, `doc/dial-c-research.md`).

What is tracked for the 2026-12-26 launch itself is the operational
checklist at the end of `doc/launch.md`.

0. Viability gate (decided)
---------------------------

Mainnet is viable when the public testnet shows that the useful-work loop
works with people outside the project. All of these, measured over the
testnet soak:

- [ ] **Miners:** at least 5 independent mining operators (not the
      project), with at least one CPU and one GPU miner.
- [ ] **The epoch's assets:** the corpus and the student are the epoch's, and
      every node that joins the testnet computes the same spec from the
      chain's parameters - the same corpus root, the same weights root, the
      same seed, the same optimizer's constants.
- [ ] **Verification:** at least 2 independent full nodes have recomputed
      every block's panel over the whole soak with zero mismatches, and every
      round in the registry replays to the same weights on both of them
      (`replayround`).
- [ ] **Security assumption:** the bounty on assumption A1 and Fold
      (`doc/tickets.md`) has been open for at least 4 weeks without a break.
- [ ] **GPU:** `gpu_selftest` passes on at least one NVIDIA and one AMD GPU.
- [ ] **The one published number:** the Value Destruction Ratio
      (`doc/revenue.md`) is published, because it is the one auditable number
      that distinguishes this chain from Pearl.

There is deliberately no minimum useful share. The work is produced by the
chain rather than demanded by it, so there is no demand ceiling to decay
against - and the improvement rate (the fraction of rounds whose candidate
was promoted, and the score delta per promoted round) is the operational
number, not a publication obligation.

With a public testnet running, these gates can be met in about 5 to 6
weeks; the soak below is the long pole.

1. Testnet soak
---------------

- [ ] The public testnet has run for at least 4 weeks, with at least 5
      independent miners and both CPU and GPU miners represented.
- [ ] ASERT convergence is confirmed: the mean block interval over the last
      2,000 blocks is within 120 s ± 5%.
- [ ] No consensus failures, no crashes, and no unexplained reorgs deeper than
      2 blocks.
- [ ] The functional and unit test suites pass on the release tag, and CI is
      green (`.github/workflows/ci.yml`).

2. Parameters frozen
--------------------

- [ ] Initial difficulty (`powLimit` in `CMainParams`) is set from measured
      testnet hash rate. Block 1 is mined at `powLimit` and anchors ASERT, so
      if `powLimit` is too easy, the first blocks arrive faster than the
      120 s target until ASERT catches up. Aim for block 1 taking at least
      60 s at the expected launch hash rate.
- [ ] The epoch is built and announced: the corpus and the student exist,
      `contrib/aperture-model/distill.py epoch` has emitted the chain
      parameters, and `CMainParams` carries the corpus root and length, the
      student's weights root, the batch size, the seed and the optimizer's
      constants (`doc/pouw-v3.md`, `doc/distillation.md`). Until then a
      mainnet node refuses to start, which is the honest answer.
- [ ] The development fund script is set from the key ceremony
      (`doc/devfund-key-ceremony.md`). The unspendable placeholder is gone.
- [ ] No premine and no special allocations. Genesis pays only the unspendable
      `OP_RETURN "SCIENCE"`.

3. Genesis
----------

- [ ] The genesis timestamp is announced at least 7 days in advance, together
      with the release tag.
- [ ] The genesis timestamp message references something that proves it was
      not created earlier, for example a recent block hash of another chain or
      a same-day headline. The message is at most 87 bytes, because the
      coinbase scriptSig must stay at or below 100 bytes.
- [ ] The genesis block is re-mined with `contrib/genesis/mine_genesis.py`, and
      the asserts in `CMainParams` are updated.
- [ ] Anyone can reproduce the genesis hash from the published parameters with
      `contrib/genesis/mine_genesis.py`.

4. Binaries
-----------

- [ ] The release tag is signed by the maintainer. The tag's commit passes
      `contrib/verify-commits/verify-commits.py`.
- [ ] Guix builds (`contrib/guix/guix-build.sh`) come from at least 2
      independent builders, with matching `SHA256SUMS` published in
      `IlumCI/aperture-guix.sigs`.
- [ ] Source and binaries are published at the same moment. There is no
      early-access distribution.
- [ ] Miners can use the reference CPU miner, the GPU miner and the Stratum V2
      pool software on release day.

5. Network bootstrap
--------------------

- [ ] At least 3 independent DNS seed operators are live, on at least 2 hosting
      providers or ASNs (`doc/seeder-runbook.md`).
- [ ] Fixed seeds are generated from at least 2 operators' crawls.
- [ ] Bootstrap `-addnode` peers are posted in the release announcement.

6. After launch
---------------

- [ ] Publish block 1's hash and time.
- [ ] Monitor the block interval, orphan rate and mining pool distribution.
      Publish a report after the first 7 days.
- [ ] Update `nMinimumChainWork` and `defaultAssumeValid` in the first point
      release.
