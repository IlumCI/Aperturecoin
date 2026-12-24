Post-quantum signature upgrade (proposal)
=========================================

Status: **not part of v1.0.0.0 or v1.0.0.1.** Mainnet launches with the
existing secp256k1 ECDSA/Schnorr and P2WSH rules. This document records the
post-launch upgrade path and why a new signature scheme cannot be added to
the launch consensus now.

What is and is not quantum-sensitive
------------------------------------

- **Signatures.** All current addresses are secp256k1 (ECDSA or Taproot
  Schnorr). A cryptographically relevant quantum computer (CRQC) breaks them.
  P2WSH hides the witness script until spend, but the development-fund
  descriptor and public keys are published in `doc/devfund.md`, so the fund's
  ECDSA keys must be treated as exposed.
- **PoW and model execution.** The proof of work is the integer model forward
  pass, not a hash puzzle; there is no known quantum speed-up that changes
  its validation rule. SHA-256 is used inside tickets and commitments, where
  Grover gives a quadratic, not polynomial, speed-up.
- **The launch chain.** Consensus, genesis, the signed tags and the Pi's
  binary freeze make a signature-rule change before 2026-12-25 a new chain,
  not an upgrade. The launch proceeds as released; PQ support is the first
  consensus upgrade after it is stable.

Candidate signature schemes
---------------------------

### Falcon-1024

- NTRU-lattice signature selected by NIST for standardization; NIST category
  5. Public key 1,793 bytes, secret key 2,305 bytes; padded signature
  1,280 bytes (the original variable encoding is up to 1,462 bytes).
- Stateless, fast verification, compact compared with ML-DSA/SLH-DSA.
- FIPS 206 (FN-DSA) had no public draft as of December 2026 and NIST has
  proposed fixed-point-only key generation and signing; pin an exact
  specification and test vectors before consensus use.
- Implementation risk is side-channel correctness in Gaussian sampling and
  key generation; use a reviewed constant-time implementation (e.g. the
  reference Falcon code) and never a prototype in consensus.

### Winter Solstice (arXiv:2612.35465v1, 21 Dec 2026)

- Winternitz-family **one-time** signature using truncated SHA-256 chains,
  constant-sum encoding, nonce grinding, and public-key recovery; claimed
  198-byte (120-bit girth) or 227-byte (128-bit girth) signatures with no
  checksum chains.
- The public key is revealed when a transfer is signed; security is only
  against forgery during the exposure window (the paper assumes six blocks,
  one hour). Reusing a key for a second signature is catastrophic.
- The preprint is three days old at launch, unreviewed, has no formal
  security proof, and the associated repository is marked UNLICENSED with a
  patent-pending licensing claim. The paper reports 6,143 (set A) or 6,655
  (set B) SHA-256 compressions per verification and about 8.5 s for a full
  block on a Raspberry Pi 4 (4.6 s in the raised-target variants), before
  ApertureCoin's own replay overhead.
- **Do not put this in consensus yet.** It is not standardized, audited or
  clearly licensed, and its one-time-key wallet UX is a footgun for users.

Should the two be combined?
---------------------------

A hybrid output that requires both a Falcon-1024 signature and a Winter
Solstice one-time signature hedges two assumptions (lattice vs. hash), but
it also inherits every one-time-key restriction, increases witness size and
verification work, and adds two failure modes to every spend. It does not
make a coin more quantum secure than the stronger valid branch; it only
avoids relying on a single family. If a standardized hash-based hedge is
wanted later, a Falcon-1024 + SLH-DSA hybrid is the auditable choice. The
pragmatic order is:

1. **Falcon-1024 single-signature outputs** (new witness version) as the
   first post-launch soft-fork candidate, once the exact FN-DSA/Falcon
   specification and a constant-time implementation are pinned.
2. **Hybrid outputs** as an opt-in later: Falcon-1024 + SLH-DSA (both
   standardized/selected, no one-time keys), or Falcon-1024 + Winter Solstice
   only after peer review, a formal proof and a clear license.
3. Treat Winter Solstice as an experimental research candidate until then.

Upgrade path (post-launch, non-consensus now)
---------------------------------------------

1. Keep v1.0.0.0/v1.0.0.1 consensus untouched through launch and soak.
2. Define a new SegWit witness version (e.g. v2) carrying a PQ public key
   hash/program and a signature stack; specify address prefix/bech32m
   encoding, weight accounting, SIGHASH semantics and script limits.
3. Implement reference C++ validation, a minimal regtest functional test,
   wallet key generation and PSBT-like signing, and test on regtest then
   testnet. Verify bit-identical behavior across x86_64 and arm64.
4. Decide activation (versionbits/soft fork) and a migration window.
   Existing P2WSH/P2WPKH/P2TR outputs stay spendable under old rules; a coin
   is only PQ-safe once moved to a PQ output, and the old spend itself is
   still ECDSA/Schnorr.
5. Move the development fund and treasury to a PQ P2WSH/multisig once the
   rule is active; until then the published ECDSA keys remain the at-risk
   part of the fund.
6. Pi relay policy: `-powv3nopanel` skips only the model panel; PQ signature
   verification must stay cheap enough for the Pi or be explicitly part of
   the relay policy.
