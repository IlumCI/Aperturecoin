Research findings that change the design
=========================================

Collected 2026-12-03 while writing `doc/pouw-v3.md`. This file records what the
literature and the deployed-market evidence actually say, including the places
where it contradicts what we assumed. Claims here are marked with their source
and their review status; preprints are not peer-reviewed and market figures are
company-reported or secondary-blog.

Read this before changing `doc/pouw-v3.md`, `doc/revenue.md` or
`doc/research-market.md`. It is the audit trail for those three documents.

1. We are not first
--------------------

**NEB** — <https://github.com/SilasEigen/neb>, whitepaper at
`docs/whitepaper.md` in that repository. Not peer-reviewed; an unreviewed
technical whitepaper by the author.

A proof-of-work chain whose mining attempts *are* training steps. One attempt
takes a nonce, derives 16 samples from a dataset the chain pins by BLAKE3 hash,
runs one forward, error and backward pass in exact integer arithmetic (inputs
0..7, 4-bit weights, int32 sums, rounding shifts, clipping), and hashes a
digest of the clipped gradients. That hash is the ticket. Every node rebuilds
the model by replaying the share records listed in the blocks, and a block is
verified by re-execution — no zero-knowledge proof, no trusted hardware. A
public test network has been running since 7 November 2026 with independent
miners and pools; the models it trains reached 87.0% and 67.8% accuracy on
two scientific datasets.

This is the closest prior art to what `doc/pouw-v3.md` describes, and it
changes three things:

- **The ticket can be over the gradient.** NEB does not need the Komargodski–
  Weinstein low-rank noise. The ticket is a plain hash of a digest of the
  gradient. If the round is deterministic, the gradient is derivable, and
  verification is by re-execution.
- **NEB's model is tiny** (26,000 weights; 0.5 ms per attempt on one core;
  2 ms for the convolutional variants). Its verification cost is proportional
  to the model, which is what makes re-execution affordable. At 0.5B
  parameters a training step is roughly 10^6 times more work, so **NEB's
  verification model does not scale to our pinned model.** See section 4.
- **NEB's share mechanism is worth stealing.** A share is bound to the
  *parent* of its round, not to the winning header, so every pool's attempts
  count whichever block wins. NEB measured ten pools reaching 89.9% against a
  single pool's 89.7%; binding a share to the winning header instead collapses
  the same test to 36.2%, because only the pool that built the header could
  list that round's shares.

**Proof-of-Learning** — Jia, Yaghini, Choquette-Choo, Dullerud, Thudi,
Chandrasekaran, Papadimitriou, Papernot, "Proof-of-Learning: Definitions and
Practice", *42nd IEEE Symposium on Security and Privacy*, May 2021, pp.
1039–1056. arXiv:2103.05633. Peer-reviewed. Code:
<https://github.com/cleverhans-lab/Proof-of-Learning>.

Re-execution based. The prover logs per-step batch indices, data hashes and
periodic checkpoints, encrypts the log to the verifier's public key and signs
it, so it can be timestamped or published to a ledger to prevent replay. The
verifier queries a **random subset of steps** and re-executes them from the
previous checkpoint, comparing within a tolerance.

Correction to our earlier attribution: there is **no "publish-succeed-prove"
phase structure and no "vouching" scheme** in this paper — the terms do not
appear. The correct statements are the encrypted-and-signed publication step,
and the warm-start chain of trust where an earlier published PoL vouches for
the base weights. We must not attribute those names to Jia et al.

**Proof-of-Learning is broken, and the ways it is broken matter to us.**
Zhang et al., "'Adversarial Examples' for Proof-of-Learning", arXiv:2108.09454,
*IEEE S&P 2022* — an adversary makes an arbitrary chosen data point
"generate" a given model, producing a valid PoL at a fraction of the cost.
Fang, Jia, Thudi, Yaghini, Choquette-Choo, Chandrasekaran, Papernot,
"Proof-of-Learning is currently more broken than you think", *EuroS&P 2022* —
stochastic spoofing, reproducible across configurations. Kong et al. 2023.
The mitigation line is ISPoL (arXiv:2404.09005), which adds incentive
security, and PoTD (Choi, Shavit, Duvenaud, arXiv:2307.00682), which catches
the known attacks but assumes temporary overfitting.

**Verifiable Fine-Tuning** — arXiv:2510.16830 (preprint). ZK proofs that a
fine-tune reached its final weights from a public initialization under a
declared program and an auditable dataset commitment, with LoRA-restricted
circuits enforcing AdamW semantics, fixed-point plus lookup softmax and GELU
with explicit error budgets, and per-epoch aggregation into end-to-end
certificates. Measured: 16.8–31.2 s per-step prover, under 200 ms final
verification, 4–66 MB final proof, utility cost ROUGE-L/BLEU within 0.2 and
perplexity +2–3%. This is the closest prior art for verifying the specific
thing our rounds do.

2. The security-budget argument we needed
------------------------------------------

**SoK** — Dikshit, Emami, Sedir, Fridgen, "SoK: Is Proof-of-Useful-Work
Really Useful?", IACR ePrint 2025/1814 (preprint; retrieved via the
University of Luxembourg ORBilu mirror because eprint PDFs return 403).

The thesis is a negative result and it is the most important citation in this
file: *"PoUW is actually not as useful as expected, since the economic and
societal utility do not contribute to the security budget."* Operationally, a
computation is useful if someone is willing to pay for its solution in an
external setting. Hypothesis 3 is the core: **the security budget of useful
work does not contribute to the security of the chain.** Hypothesis 4: net
energy efficiency is 1/N, because only the winner's energy is useful, so
efficiency tends to zero as the number of miners grows.

The recommendation that matters for us is §9's: useful tasks must contribute
*directly* to the security budget.

**Demirel** — "Proof of Demand Is Not Proof of Work: On the Limits of
Demand-Weighted Consensus under Free Pseudonyms", IACR ePrint 2026/1492
(preprint; PDF via <https://opencryptology.org/2026/1492.pdf>, since the
eprint PDF is 403). This gives us the vocabulary we were missing:

- **W, work soundness**: producing a unit of consensus weight requires a
  lower-bounded *irrecoverable* computational cost.
- **B, job binding**: the computation is bound to an authorized, committed,
  fresh job and delivered under its acceptance contract.
- **E, demand exogeneity**: the requester's payment is economically
  independent of the worker and of any coalition containing it.

**Pearl is W=1, B=0, E=0** — usefulness collapse: the work remained costly,
consensus stayed secure, and what collapsed was usefulness. That is the
precise classification of the failure we are trying not to repeat, and it is
better than the "job binding" language we had been using.

Two results constrain our design:

- **Proposition 4**: demand-derived receipt weight cannot be a *necessary*
  leader-election resource. Corollary 4 and Corollary 5 give the caps: a
  stake-coupled cap `g_i ≤ κ s_i` is safe when the coalition's share stays
  below `1/(2+κ)`; an uncapped boost is safe for no positive coalition share;
  and if the honest demand-free weight is not bounded away from zero, no
  positive uniform boost is justified.
- **Remark 13**: a protocol prescribing a **zero-price self-authored job per
  epoch, with weight on the attested irrecoverable work**, satisfies the
  safety and liveness requirements — "proof of work in receipt syntax". This
  is our shape. Our chain prescribes the training job itself; the job is
  authorized by consensus, committed before the round, and fresh.

The corollary for us: **the compute market's receipts must not carry the
election.** Block subsidy and election stay on proof of work. Market receipts
pay providers out of the market's own escrow. That is also what makes E
meaningful: a customer-controlled identity paying a customer-controlled
provider is a recoverable transfer, so a provider's payment must come from
escrow that the customer can reclaim.

3. The verifiability-usefulness tension, sourced properly
-----------------------------------------------------------

**Basu** — arXiv:2606.04819 (preprint, self-labelled under review). The
empirical Pearl study. Its **Value Destruction Ratio** is the metric to
publish: `VDR = (E_cost − V_useful) / E_cost`. Measured: Bitcoin 1.0,
Filecoin about 0.6, Pearl marketed about 0, Pearl measured 1.0. The gap
between marketed and measured VDR is the "usefulness premium" that the token's
valuation was carrying.

Its three-tier disclosure framework is the honest vocabulary for our claims:
**enforced usefulness** (the protocol guarantees the work serves an external
purpose), **enabled usefulness** (the protocol permits it but does not
require it), **no usefulness claim**. We must say which tier we occupy.

Its closing list of ways to close the gap — distribution verification,
on-chain compute contracts, TEE attestation, cryptographic data commitments,
economic incentives — with the measured reason each is insufficient on its
own. Distribution verification fails to adversarial Gaussian sampling at zero
cost.

**Hoffmann** — "Challenges of Proof-of-Useful-Work (PoUW)", arXiv:2209.03865
(preprint, self-described as a draft). Correction: the paper does **not** use
the words "tension", "verifiability" or "trade-off". The phrase
"verifiability-usefulness tension" is **Basu's**, and Hoffmann's actual framing
is *"the main weakness that all presented PoUW approaches have in common is
the verification of results"*. Cite Hoffmann for the verification-difficulty
analysis and Basu for the named tension, not the other way round.

Hoffmann also names the failure that applies to us: **"as soon as better
performing models for a given task are discovered all previously published
models lose their usefulness."** A chain whose artifact is "the model" must
answer what happens to the previous generation. Our answer is the lineage:
the previous generation is the rollback target and the teacher's input.

**Pass** — "The Economics of Proof-of-Useful-Work", arXiv:2606.06700 (preprint).
Author is affiliated with Pearl Research Labs, which is worth stating. Three
regimes: Bitconia, Fortessia, Duplexia, indexed by a token-to-inference
ratio. Argues the "paid to attack" objection is a strawman once equilibrium
prices are accounted for, and that in Duplexia block rewards act as rebates on
inference prices, expanding socially useful computation monotonically in token
adoption. This is the most favourable published account of a matmul-PoUW
chain, and it is also the one to cite when arguing that the token needs an
inference market underneath it.

4. Determinism: what is actually achievable
--------------------------------------------

**arXiv:2608.13756** — "Localizing Cross-Kernel Divergence in INT8-Quantized
LLM Inference" (preprint, pre-registered protocol). The mathematical core of
our design: *"for shared INT8 operands under a verified no-overflow bound, the
INT32 dot product is exact and order-independent, so the accumulator cannot be
the source of any difference."* Order-independence extends to split-K, because
integer addition is associative.

**arXiv:2609.00363** — "Deterministic LLM Inference Across GPU Kernels:
Power-of-Two INT8 Quantization Scales and the Limits of Tolerance-Based
Conformance" (preprint). The most actionable finding in this file. Requantizing
every weight scale to its nearest power of two makes CUTLASS and Triton agree
**bitwise at 196/196 and 252/252 linear layers**, versus 8/196 and 10/252
under the checkpoints' own scales, and yields byte-identical token sequences
at 1.7B, 8B and 14B. Perplexity cost: +0.32%, −0.28%, +0.48% point
estimates, whose 90% intervals cover zero at 1.7B and 8B (not at 14B).

Its companion finding is the warning: under real (non-power-of-two) scales the
INT8 differences stay within **one bf16 spacing**, so a one-spacing tolerance
is blind to the entire fault class.

**The three concrete gotchas**, all of which our kernels must avoid:

- **x86 AVX-512 VNNI `VPDPBUSD`** accumulates into INT32 with **no
  saturation**; the sum wraps on overflow. The x86 non-VNNI path
  `PMADDUBSW` **saturates INT16 intermediates**, which is the specific
  mechanism that breaks dispatch invariance on x86 (arXiv:2607.23227,
  preprint). The same paper reports that on ARM, every intermediate INT32
  accumulator and every final output is byte-identical across 500 ImageNet
  images. So the fix is to require VNNI and to exclude the saturating path.
- **NVIDIA `mma.sync`** applies `.satfinite` when asked, limiting the
  accumulator to the INT32 range on overflow; without it, signed overflow
  wraps. We must not use `.satfinite`.
- **AMD MFMA int8** overflow semantics are **unverified** — no primary AMD
  document was found. Treat as open.

**The floating-point epilogue is the real divergence site.** Under a verified
no-overflow bound the GEMM accumulator is exact; what differs is the scale
application and the output rounding afterwards. So a design that pins
reduction order alone is not enough: either the epilogue is integer, or its
order is fixed.

**OPEN-1B** — Donaghy, Wilcox, Ersoy, Rastogi, St Arnaud, Titov, Greenberg,
Fielding, Grieve, "OPEN-1B: A Fully Auditable Training Run", arXiv:2609.17380
(preprint; technical report at <https://open1b.gensyn.ai/open1b-tech-report.pdf>).
This is the paper `doc/pouw-v2.md` cites for bit-exact replay, and it does
support the claim, with scope caveats:

- 1.61B parameters (1.08B non-embedding), 24 layers, d=2048, **int8 W8A8 LSQ
  quantization-aware training**, 400.0B tokens over 80,957 optimizer steps on
  48×H100, 29.5 days.
- **int8 versus bf16 cost about 0.2 nats of held-out cross-entropy** after
  400B tokens. Reproducible-bf16 was about 1.6× slower than
  reproducible-int8, so they chose int8. Total reproducibility overhead about
  **5×** versus optimized PyTorch; state hashing about 6.0 s per step.
- Their recipe: per-channel weight scales **re-pinned every optimizer step** to
  `2·mean(|w|)/sqrt(q_max)`; per-tensor activation scales; INT32 GEMM
  accumulation; straight-through estimation through the quantizers; a
  Walsh–Hadamard rotation along the contraction dimension in the backward pass
  to flatten gradient outliers, reducing relative weight-gradient error from
  about 5% to about 1%; **∇Q accumulated in 64-bit fixed point**; attention
  backward left unquantized; parameters in BF16 with **Adam moments in FP32**.
- Two failure modes they report and we must design against:
  **quantizer step-size drift** (AdamW normalizes against running gradient
  magnitudes, so small consistent gradients cause sustained drift, the
  quantization levels collapse, and the gradient norm diverges after about
  2,000 steps; their fix was to stop learning the step size and recompute it
  each step, about 2% of step time) and **gradient creep** (their int8 backward
  produced exactly zero gradient along the query branch, so a normalization gain
  grew monotonically to compensate).
- Scope: bitwise reproducibility is demonstrated for **x86_64 and ARM CPUs,
  Apple Silicon and NVIDIA GPUs**. **AMD ROCm and MFMA are not supported
  anywhere in this stack** — RepOps' own demo lists x86_64, arm64 and NVIDIA
  only. For floating point this is a software gap in their library, not a
  hardware impossibility, and for our pure-integer design it is ours to close.
- Their own conclusion is a caution for us: OPEN-1B **trails OLMo 2 1B on
  downstream benchmarks** (OLMES 50.1 versus 61.5) because it used an order of
  magnitude fewer tokens.

**Verde** — Arun, St. Arnaud, Titov, Wilcox, Kolobaric, Brinkmann, Ersoy,
Fielding, Bonneau, "Verde: Verification via Refereed Delegation for Machine
Learning Programs", arXiv:2502.19405 (preprint, ICML-format; peer-review
status unconfirmed). The arbitration half is the interesting part for us: when
providers disagree, a referee recomputes **one operator** rather than the
model, which is two orders of magnitude less work than the model and under one
order of magnitude versus the 10^4× of generic ZK. RepOps is the same group's
library and is described as proprietary.

**Optimistic Verifiable Training** — Srivastava, Arora, Boneh, arXiv:2403.09603,
*NeurIPS 2024* (peer-reviewed). Trains at higher precision than the target and
logs rounding decisions with adaptive thresholding, giving exact FP32
replication across three different NVIDIA GPUs (A40, Titan XP, RTX 2080 Ti) for
ResNet-50 and GPT-2 fine-tuning. Over 140× less storage than PoL; trainer time
×1.2–1.4, auditor ×1.3–1.7. Relevant as the tolerance-based alternative to
bit-exactness.

**TAO** — Yao et al., "Tolerance-Aware Optimistic Verification", arXiv:2510.16028,
*EuroSys 2026*. Operator-level acceptance regions instead of bitwise equality,
0.3% overhead on Qwen3-8B, deployed on Ethereum Holesky.

**Integer-only training exists and is not exotic.**

- **NITI** — Wang, Rasoulinezhad, Leong, So, "NITI: Training Integer Neural
  Networks Using Integer-only Arithmetic", arXiv:2009.13108. All parameters
  and intermediates are integers, with a pseudo-stochastic-rounding scheme
  that removes the need for external RNG — which matters to us, because
  stochastic rounding is otherwise incompatible with bitwise reproducibility
  unless driven by a counter-based generator inside the optimizer. On ImageNet
  they needed 16-bit integers for weight accumulation with an 8-bit datapath.
- **arXiv:2610.16298** — "Memory-Efficient Integer-Only Training of Deep
  Neural Networks" (preprint). The closest prior art to our profile: every
  tensor (weights, gradients, activations) stored as INT8, every operation
  (forward, backward, weight update, optimizer update) in integer arithmetic,
  using signed integer mantissas with explicit power-of-two exponents. Its
  **per-group velocity mechanism with independent exponent tracking** is the
  closest thing we found to a fixed-point Adafactor. We searched for a paper
  literally titled "fixed-point Adafactor" and found none.
- **tritify** — arXiv:2611.13730 (preprint) executes decoder-only and MoE
  forward passes entirely in exact integer arithmetic, claims bit-identical
  output across instruction sets and across CPU and GPU, and generates a 106.9B
  MoE's answer bit-identically across three machines.

5. The model: what is achievable at our size
----------------------------------------------

**Our premise was wrong in one place.** The state of the art in converting a
trained MoE into a dense student is 3.34B parameters, not 0.3–0.5B.

- **"Pruning and Distilling Mixture-of-Experts into Dense Language Models"**
  — Kim et al., arXiv:2605.28207, **NeurIPS 2026 (Oral)** (peer-reviewed).
  350 configurations on Qwen3-30B-A3B, cross-validated on DeepSeek-V2-Lite and
  GPT-OSS-20B. At matched parameter count, MoE-to-dense beats dense-to-dense
  pruning by **+6.3 points** average downstream accuracy after about 4B tokens
  of distillation (58.10% versus 51.84%), at 1.6× faster training wall-clock.
  Design findings: diversity-aware scoring dominates; **pure pruning beats
  merging**; forward KL beats reverse KL; iterative distillation beats
  one-shot by up to +6.9 points. The student's weights are 1.00 GiB in fp16.

We found **no published MoE-to-dense distillation at 0.3–0.5B student scale.**
Any quality figure at our size is an estimate, not a measurement.

**What small code models actually score.** Qwen2.5-Coder-0.5B-Instruct
(Apache-2.0), from the authors' own technical report arXiv:2409.12186v3:
HumanEval 61.6, HumanEval+ 57.3, MBPP 52.4, BigCodeBench Full 11.1, and
**LiveCodeBench pass@1 = 2.0** on the 2407–2409 window, non-reasoning.
K2 Horizon 0.9B reports LiveCodeBench v6 = 37.4 and HumanEval+ = 79.9
(model card and aggregator, license unverified). MobileLLM-R1-950M is
peer-reviewed (ICLR 2026). We found **no published SWE-bench Verified score
above about 28% for any sub-1B model.**

**Conclusion that changes the design.** A 0.5B model's *code* score is close
to noise, so it cannot be the primary metric of a round: a metric that cannot
distinguish 2% from 3% cannot support a sign test. The pinned model's metric
must therefore be **continuous** — held-out loss, or bits per byte, which
`doc/research-market.md` already proposes for the M2 family. Code pass-rate
is reported as a secondary metric on the flagship, not used as the promotion
gate for a small student.

**The pinned student is not the flagship.** The 0.5B cap is a
*verification-cost* constraint, not a capability claim. The chain's pinned
model is the substrate that trains on-chain and improves measurably in
continuous terms. The flagship that carries code capability is trained
off-chain by the market and scored by the research market's M1 family, where
the graders and the held-out set are the ones that already exist in
`micromax/tools/`.

**The lineage is MoE, not dense.** Our own teacher is Qwen3.6-35B-A3B
(Apache-2.0), a hybrid Gated-DeltaNet plus attention MoE, REAP-pruned
256→128 experts and Heretic-abliterated, 18.5B total and about 3B active.
Two consequences we had not accounted for:

- A **Gated-DeltaNet teacher's recurrent state** changes what distillation
  means for a dense student, and a dense student of a hybrid teacher is a much
  less studied object than a dense student of a plain MoE.
- The Felixitas lineage is a **pruned MoE**, so the natural "smaller child" in
  the lineage is a more aggressively pruned MoE, not a dense model. A dense
  0.5B student is a separate distillation exercise with no published results
  at that scale.

**int8 quality cost at our scale.** arXiv:2505.15030 (preprint) evaluates
0.5B–14B models under seven PTQ methods on commodity hardware; group-256
weight scales cost only 1/16 bit per weight over group-32
(arXiv:2507.17417, preprint). Per-group **activation** scales are the wrong
convention: OPEN-1B uses per-channel weight scales with per-tensor activation
scales, and per-group activation scales would break the dispatch-invariance
property. **Our current profile in `src/model/intmodel.cpp` quantizes
activations per group of 256 input channels; that must change.**

6. The market: what actually happened
--------------------------------------

All figures below are company-reported or secondary-blog, not independently
audited. The peer-reviewed literature on realized DePIN economics is
explicitly thin (Alshater, "DePIN tokenomics", *Frontiers in Blockchain* 8
(2025), DOI 10.3389/fbloc.2025.1644115 — a PRISMA-ScR scoping review over 46
sources).

**The sector's structural failure, in numbers.**

- **Render**: $18.2M annualized protocol revenue; token emissions **exceed
  that by 3.2×**; fees cover only about 31% of operator compensation; GPU
  utilization 35–42%. Operator economics fell from $400–800 per GPU-month in
  2024 to $120–280 in 2026; the bottom half of operators are at negative ROI.
  Fee revenue is *declining* (September fees about $232K, down 51.3% year on
  year). Burn has not reached the emission rate: cumulative all-time burns
  crossed 1,000,000 RENDER in December 2025, about two months of current
  emissions.
- **io.net**: the April 2024 attack let attackers spoof **about 1.8 million
  fake GPUs**. Independent data put verified-active GPUs at **about 2% of
  registered supply** in Q1 2025, and its own explorer showed 2,109 devices
  and 1,559 active against 30,000+ marketed. Root cause was not cryptography:
  **the worker API accepted a device-metadata update if you passed the owner's
  user ID in the header, with no user-level authentication at all.** The
  canonical lesson: *if the only thing standing between a provider and a
  fraudulent spec sheet is an editable field, the spec sheet is fiction.* The
  motive is one line: an A100 delivers about 312 dense FP16 TFLOPS and an H100
  about 989, so *bill the H100 rate, run an A100, and pocket the spread*.
  Token about 98% below ATH.
- **Akash**: GPU utilization near one third. **No inter-node networking** —
  public IPs, no private fabric — so **multi-node training is not feasible**;
  single-GPU fine-tuning and hyperparameter sweeps are the sweet spot.
  Thirty to forty percent of tenant deployments hit at least one interruption
  during a 24-hour training run. Top 20 providers own 65% of capacity.
- **Golem**: GPU provider programme still in beta since 2022, zero protocol
  revenue, no burn, no fee capture.
- **Bittensor**: about 128 subnets, most low-activity; only a few show real
  revenue (Chutes about $22K/day, Targon enterprise GPU compute).
- Sector-wide: emissions exceed revenue by 2–4× across Helium, Render and
  Akash. Hardware payback stretched from 6–12 months to 18–36 months.
  Electricity stayed at 40–60% of operating cost and did not deflate.

**The one that worked, and how.** **Prime Intellect**: $130M Series A at a
$1B valuation (July 2026), 6,000 customers, over $100M annualized revenue in
under a year — and it is **fiat-priced enterprise training services**, with
decentralized training as the delivery mechanism. **The decentralized-training
company that made money sold enterprise training, not token-priced GPU
hours.** That is the single most important business datum here, and it is the
one that cuts against our own plan.

**Salad** found the ordering: its founder's account is that the two-sided
market was unlocked by web3 protocols paying for the horsepower — the token
demand came first and the customer demand second.

**The pattern that works** — Render's Burn-and-Mint Equilibrium, and the
*fiat-denominated pricing rails* primitive in the peer-reviewed Frontiers
review: **users pay USD-pegged credits created by burning the native token;
providers receive the volatile token.** The buyer's price is stable, the
provider's price is volatile, the protocol's accounting is on-chain. The
token is never the unit of account for the buyer. We have this machinery
already: the native token layer and the batch auction.

**The verification economics, which is our actual opening.**

Semantic re-execution does not work. The best published scheme — three
independent nodes answering, two agreeing above a learned threshold — has a
measured accuracy ceiling of **76.5%** (66.9% precision, 81.8% recall) on a
1,000-question set (Boniardi, Bishop, Haire, arXiv:2501.05374). Roughly one in
four verdicts is wrong, and an adversary who knows the threshold can aim for
it.

Byte-equality verification does work, and it is cheap *if the computation is
deterministic*. Blokz's "The Bit-Exact Contract" makes the shape explicit:
*seeded inference plus optimistic re-execution inside a TEE collapses
verification to a byte-equality check*. They need the TEE **because of
floating-point nondeterminism**. With an integer-only training step we do not
need the TEE — the recomputation is exact and can happen on a commodity
laptop.

That is the differentiated position, and it is the one thing the incumbent
marketplaces do not have. Their best answer is TEE attestation with under 7%
overhead, or zkGPU-style ZK proofs, and zkML costs about 1000× more than a
TEE.

The remaining gap: **no deployed marketplace verifies *training* work on
untrusted GPUs.** The inference side has deployments; the training side is
open. That is our opening, and it is narrow.

**The fraud rate we must design against.** A spot check does not need to
catch every spoof; it needs to make spoofing unprofitable in expectation. Spot
check a random fraction of jobs, bond the provider, slash hard on a caught
lie, and the expected penalty must exceed the per-job spread from cheating.

**K0 for our own kernels.** Basu's K0 family is the attack code against our
own Assumption A1 and Fold. Vearl independently found and fixed the same
class of shortcut: a client-supplied matrix lets a miner choose low-rank
inputs. Vearl's fix is a genesis rule `fold_k ≤ 1.05 × noise rank` with a
measured attacker-versus-honest cost table.

7. Statistics: what "measured improvement" needs
------------------------------------------------

**Paired bootstrap** — Du, "When +1% Is Not Enough: A Paired Bootstrap
Protocol for Evaluating Small Improvements", arXiv:2511.19794 (preprint).
Train baseline and variant under identical conditions across k seeds, record
per-seed metric deltas, analyse with BCa bootstrap intervals plus a sign-flip
permutation test, and claim significance only if the interval lies entirely
above zero. **The finding that matters: with only 3 seeds the protocol never
declares significance for 0.6–2.0 point gains.** A chain that pays for
improvement must therefore fix the evaluation set, the number of repetitions
and the significance rule *in consensus*, or the reward signal is worthless
and gameable.

**Proof-of-Improvement (PoI)** — Madrigal-Cianci, Chordia, "Probabilistic
Audits for Verifiable Training and Outcome Improvement in Decentralized
Learning", OpenReview phXKOiXC4x (ICLR 2026 submission) and SSRN 6552219
(preprint, under review). The closest prior art to "pay only for measured
improvement", and its stated gap is our gap: *"prior Proof-of-Learning schemes
focus only on the process, failing to guarantee that the final model is
actually better."* PoI separates process verification (windowed
**Commit–Sample–Reveal**, Merkle roots over parameter shards and step
witnesses, committees replaying a random subset, detection probability
exactly `δ(1) = αq`) from outcome verification, using public randomness and a
pre-declared test over a committed evaluation root to certify milestone gains,
plus a staking condition.

**Reward hacking is common, not exceptional.** arXiv:2607.11022 (preprint,
pre-registered causal contrast) found about **48% of rewarded false positives**
in a natural verifier were genuinely wrong code, with a task-cluster bootstrap
confidence interval of [36.4%, 60.5%]. This is the reason the compliance gate
is a hard gate and the reason thresholded feedback matters: submitter-visible
per-example scores are a gaming surface.

8. What we could not verify
----------------------------

- Peer-review status for: Verde, OPEN-1B, ePrint 2025/1814, ePrint
  2026/1492, arXiv:2606.04819 (self-labelled under review), VFT, PoI.
- AMD MFMA int8 overflow and saturation semantics. No primary AMD document
  found. arXiv:2609.11356 targets FP GEMM reduction order and spans NVIDIA
  PTX and AMD GCN, but not int8 MFMA saturation.
- A paper literally titled "fixed-point Adafactor".
- Licenses for K2 Horizon 0.9B, SOD-0.6B, LFM3-1.7B, Nanbeige 4.2-3B, Spark
  X2.5.
- A published "what does MoE-to-dense distillation give you at 0.5B" number.
  It does not exist; treat any figure as an estimate.
- Reconciled revenue figures. Akash's Q1 2026 lease revenue is $253,250 per
  Messari against "$5 million compute spend" per Chainfir for the same
  quarter — 20× apart. Aethir's ARR is $147M in the FAQ, $47.7M on its own
  dashboard, $51.7M on a third-party read of the same dashboard. Render's
  token price is $8.15 in one August 2026 source and $1.66 in a June 2026
  one. Sector revenue is "$150M/month" in one report and "$72M in all of
  2025" in another. **Cite a figure only with its source and date, and prefer
  the primary.**
- No paper named "Verge" in zkML — the field's paper is **Verde**. No work
  titled "Staked Inference"; the closest is the restaking-based verifiable
  inference line (EigenAI arXiv:2602.00182, Sertn AVS, VeriLLM) and
  arXiv:2608.09055, which shows that one-round slashing analysis *overstates*
  security under repeated inference.
- Whether Nous Psyche is on Solana mainnet or devnet. One secondary source
  says devnet.
- Whether a 35B-total / 3B-active hybrid Gated-DeltaNet model exists. The
  closest matches are Qwen3-Next-80B-A3B (hybrid Gated DeltaNet, 80B total,
  3B active) and Qwen3-30B-A3B (classic MoE, no DeltaNet). Our own teacher,
  Qwen3.6-35B-A3B, is Apache-2.0 and does exist, but no external benchmark
  corpus was located for it.

9. Consequences for the three documents
----------------------------------------

1. **Drop the "mining is training" claim.** It is false as written. The
   activation panel is miner-supplied and unauthenticated at the consensus
   layer, so a miner can produce a ticket over a fabricated panel and never run
   the forward pass. The honest structure is a split: the **ticket is a
   lottery** whose security is proof of work, and the **usefulness is the
   committee-verified round**, whose payment comes from the research fund and
   whose gate is measured improvement on a continuous metric. We occupy
   Basu's tier (b), *enabled usefulness*, for the PoW, and we must say so.
   The chain's claim is then the one that is true: **the chain's model
   improves, measurably, and anyone can check the improvement.**
2. **Use continuous metrics for the pinned student.** Loss or bits per byte,
   not pass-rate. Fix the number of seeds and the significance rule in
   consensus.
3. **Change the profile:** per-tensor activation scales, not per-256-channel;
   power-of-two weight scales; wrapping accumulation only, no `.satfinite`,
   VNNI required; either an integer epilogue or a fixed-order one.
4. **Take NEB's share binding.** Shares bound to the parent of the round, so
   every pool's work counts.
5. **Separate the payment rail from the reward asset.** Renters pay
   USD-pegged credits minted by burning SCIENCE; providers receive SCIENCE.
   Never let SCIENCE be the unit of account for the buyer.
6. **Sell single-node jobs.** Multi-node training does not work on these
   networks; we should not try to be the first.
7. **Publish the VDR.** It is the one auditable number Pearl lacked, and it
   is the honest answer to "is this chain doing anything useful".
8. **Do not let market receipts carry the election.** Prop 4 and Cor 5.
