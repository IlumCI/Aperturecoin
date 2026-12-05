Revenue: the compute market, and what the token is for
=======================================================

Status: **specification draft.** Nothing in this document is implemented.

The purpose of this document is to answer one question: **why does anyone hold
SCIENCE?** A proof-of-work token whose only use is mining has a price set by
mining economics alone, and that is the position Pearl was in. The evidence
from the sector is unambiguous about how that ends.

The evidence
------------

All market figures below are company-reported or secondary-blog, not
independently audited. The peer-reviewed literature on realized DePIN
economics is thin (Alshater, "DePIN tokenomics", *Frontiers in Blockchain* 8
(2025), DOI 10.3389/fbloc.2025.1644115, a PRISMA-ScR scoping review over 46
sources). Full citations in `doc/research-findings.md` section 6.

**The sector's structural failure, in numbers.**

- Render: $18.2M annualized protocol revenue, with token emissions **3.2×
  larger**; fees cover only about 31% of operator compensation; GPU
  utilization 35-42%. Operator revenue per GPU-month fell from $400-800 in
  2024 to $120-280 in 2026, and the bottom half of operators are at negative
  ROI. Fee revenue is *declining*. Cumulative burns have covered about two
  months of emissions.
- io.net: an April 2024 flaw let attackers spoof **about 1.8 million fake
  GPUs**; verified-active GPUs fell to **about 2% of registered supply**. The
  root cause was not cryptography but an unauthenticated metadata endpoint.
- Akash: GPU utilization near one third. **No inter-node networking**, so
  multi-node training is not feasible. Thirty to forty percent of tenant
  deployments hit an interruption during a 24-hour training run.
- Bittensor: about 128 subnets, most low-activity; only a few show real
  revenue.
- Sector-wide: emissions exceed revenue by 2-4× across the major networks.
  Hardware payback stretched from 6-12 months to 18-36 months. Electricity
  stayed at 40-60% of operating cost and did not deflate.

**The one that worked, and how.** Prime Intellect: $130M Series A at a $1B
valuation, 6,000 customers, over $100M annualized revenue in under a year. It
is **fiat-priced enterprise training services**, with decentralized training
as the delivery mechanism. The decentralized-training company that made money
sold enterprise training, not token-priced GPU hours.

That is the central business fact, and it cuts against the plan in the previous
draft of this document. The draft proposed a GPU-hour market priced in SCIENCE.
The evidence says that market is the one that does not work.

What we can do that they cannot
--------------------------------

The opening is narrow, and it is real: **no deployed marketplace verifies
*training* work on untrusted GPUs.** The inference side has deployments; the
training side does not.

The reason is a specific technical property, and it is measurable. Semantic
re-execution does not work: the best published scheme - three independent
nodes answering, two agreeing above a learned threshold - has a **measured
accuracy ceiling of 76.5%** (66.9% precision, 81.8% recall). Roughly one in
four verdicts is wrong, and an adversary who knows the threshold can aim for
it.

Byte-equality verification does work, and it is cheap **if the computation is
deterministic**. The published shape for that is seeded inference plus
optimistic re-execution inside a TEE, which collapses verification to a
byte-equality check. But the TEE is needed **because of floating-point
nondeterminism**.

We do not need the TEE, because our training step is integer-only. The
recomputation is exact, and it can happen on a commodity laptop. A buyer who
wants to know that a training job was really run can re-execute the step
themselves and compare bytes.

That is the product: **verifiable compute, at a verification cost nobody else
can match.** Not cheaper compute - cheaper *trust*.

The design
----------

### What is sold

Not GPU-hours. **Jobs with a checkable result.**

A job is a pinned description of a computation: the corpus, the model, the
knobs, the seed, and the acceptance test. The provider returns the result and
a receipt. The buyer or a committee verifies the receipt by re-execution and
byte comparison.

The acceptance test is what makes this different from renting an hour of a
GPU. It is the difference between "here is a machine" and "here is a result
you can check".

### Two job classes

| Class | What the buyer gets | Verified by |
|---|---|---|
| **Training** | A model checkpoint, plus a receipt binding it to the job | Committee re-execution plus the held-out score |
| **Inference** | Outputs of the pinned model on the buyer's inputs | Byte-equality re-execution against the pinned weights |

The training class is the one that has no deployed competitor, and it is where
the chain's own lineage runs: **the chain's training rounds are jobs in this
market, funded from revenue rather than from inflation.** That closes the loop
the previous draft of this document left open - the market's demand funds the
model improvement, and the improved model raises what the market can charge.

### Payment: the rail is not the reward asset

The single most consistent lesson in the sector's failures is that **the
buyer's unit of account must not be the token.** Akash prices in AKT and the
buyer carries 30-60% quarterly volatility plus 2-5% buy-side friction; Render
decouples what customers pay (stable USD) from what operators earn (volatile
token).

We have the machinery for this already. The chain has native tokens with a
consensus-enforced category, and a uniform-price batch auction that clears
sealed orders.

- **Renters pay in a stable, USD-pegged credit.** A credit is minted against
  a category whose value is pegged to the dollar.
- **The credit is minted by locking SCIENCE.** Every credit in circulation is
  backed by SCIENCE locked in the reserve, at the protocol's pegged rate, so
  the lock is not a slogan but the mechanism that ties the two sides
  together.
- **Providers are paid in SCIENCE**, from the burned pool.
- **The buyer never holds SCIENCE to buy compute.** The token is the reward
  asset and the settlement unit between the protocol and the providers; it is
  not the thing the customer has to price its own job in.

This is the pattern that Render converged on and that the peer-reviewed
tokenomics review names as *fiat-denominated pricing rails*. We should adopt
it deliberately rather than rediscover it.

#### Who is on the hook for the credit

The chain is **semi-decentralised**: the market is open to anyone (anyone may
create a token category, anyone may post an order, anyone may mine), while
the model work and the chain's own treasury are operated by one party. The
credit is where that shows, and it decides the shape of the money.

The renter's dollars have to become credits somehow, and the answer is that
**the issuer does it**: the chain's treasury issues credits against a burn of
SCIENCE, and the burned SCIENCE is the reserve. So:

- **The on-chain floor.** A credit redeems for SCIENCE out of the reserve, at
  the protocol's rate - a constant, not a market price, which is what makes it
  a peg. The redeemer's floor is the reserve, not the issuer's promise, and
  the reserve grows with every mint.
- **The dollar peg is the issuer's promise.** The issuer holds the fiat and
  stands behind the credit's dollar value; that is a real credit risk, taken
  deliberately, by the party that is already trusted with the model.
- **Providers are paid in SCIENCE** out of the reserve, so the provider is the
  one who carries the token's volatility - which is the point: the buyer is
  insulated and the provider is the token's counterparty.

This is the one place where the design is *not* neutral, and it should be
stated rather than smoothed over: the credit's dollar peg is a promise by the
issuer, and the issuer is the party that also runs the model. The mitigations
are the same ones the rest of the design uses: the reserve is on chain and
redeemable, the burn is enforced by a covenant rather than by policy, and the
chain's own spending of the revenue is bounded by the research fund's
disbursement limits.

#### The circulation of a credit

A credit is minted against a burn and retired against a delivery, so the
reserve's backing does not drain as the market runs:

```
renters  --credits-->  the market  --SCIENCE-->  providers
   |                        |
   | dollars                | credits retired here
   v                        v
 the issuer            the reserve (the burned SCIENCE)
```

The market's revenue is the credits it retires, and it is spent on the
chain's own rounds - the collective's money buys the collective's compute.
That is the loop the whole design turns on, and it is why the peg is worth
anything: the credit is not a promise about the future, it is a claim on work
that has already been done.

### The receipt

A receipt is what makes the market a market rather than a marketplace of
promises. It binds a result to the job that produced it:

```
job_root      the pinned job description
result_root   the committed result
steps         the optimizer steps actually taken
seconds       the wall clock it cost
```

The buyer verifies by re-executing and comparing. A provider who returns a
result that does not re-execute has burned its bond.

### Slashing and the economics of honesty

No network verifies every job to cryptographic certainty, and it should not.
The requirement is not to catch every spoof but to make spoofing unprofitable
in expectation: spot-check a random fraction of jobs, bond the provider, slash
hard on a caught lie, and require that the probability of audit times the
slash exceeds the per-job spread from cheating.

The specific spread we are defending against is named in the literature: an
A100 delivers about 312 dense FP16 TFLOPS and an H100 about 989, so *bill the
H100 rate, run an A100, and pocket the spread*. In our market the buyer
commits to a specific hardware class per job, and the acceptance test is
defined in terms of the work, so a downgrade produces a result that fails to
re-execute.

We also need the io.net lesson directly: **the only thing standing between a
provider and a fraudulent spec sheet must not be an editable field.** A
provider's claimed hardware class has to be checkable, or the job's
acceptance test has to be insensitive to the difference - which is the better
answer, because a job that pins its data and its acceptance test does not
care what GPU ran it.

### What we will not sell

- **Multi-node training.** Akash's data is that the networks cannot do it,
  and doing it first would mean building a private fabric before there is
  demand for one.
- **Raw GPU rental.** That is the business that produced negative ROI for the
  bottom half of operators in every network measured. We sell a result with a
  check, not an hour of a machine.
- **Anything whose acceptance test cannot be re-executed by a third party.**
  If the buyer cannot check it, we cannot sell it, because then we are selling
  the thing that failed.

### Market structure, and what carries the election

The compute market's receipts must **not** carry leader election. The
demands-weighted-consensus literature is explicit: demand-derived receipt
weight cannot be a necessary election resource, and the caps are tight - an
uncapped boost is safe for no positive coalition share, and a stake-coupled
cap `g_i ≤ κ s_i` is safe only while the coalition's share stays below
`1/(2+κ)`.

So: **the election stays on proof of work. Market receipts pay providers out
of the market's own escrow.** The market pays for the work; it does not decide
who leads the chain.

This also gives the job-binding property that Pearl lacked, in the form the
literature actually uses. Job binding means the computation is bound to an
authorized, committed, fresh job, delivered under its acceptance contract. Our
market jobs are exactly that. The chain's own training rounds are authorized
by consensus, committed before the round, and fresh per epoch - the same
shape, which is why the same formality applies to both.

### Where the money comes from, and where it goes

The chain's revenue has to fund the compute and the research, and it has to be
worth something to the party that runs them. Those are the same money, and
the way they are connected is what makes the design honest rather than a
charity:

```
renters (dollars)
   |  the treasury issues credits against a burn of SCIENCE
   v
the market: jobs for credits
   |  the providers are paid in SCIENCE, redeemed from the reserve
   v
providers (SCIENCE)          the market's margin: the treasury's spread
   |                                    |
   v                                    v
the owners of SCIENCE            the research fund: the chain's own rounds
```

**The owner's money is the token's value.** The development fund, the mining
revenue and the treasury's holdings are all denominated in SCIENCE, so what
the owner earns is what the token is worth. And the token is worth what the
market's volume is worth, because the buyers are the ones who put real money
in and they only do that if the chain is useful. So the owner's revenue and
the chain's usefulness are the same quantity, measured from two ends: the
owner earns by the market being useful, and the VDR is the check on whether
it is.

**The market's margin is the collective's compute.** The spread between what
the renters pay and what the providers receive is the market's margin, and it
is spent on the chain's own training rounds - the collective's money buys the
collective's compute. That is what makes the credit worth something that is
not the token's price: the credit is a claim on work that has been done.

Two consequences worth naming:

- **The owner's incentive to make the chain useful is structural, not
  sentimental.** If the market has no external buyers, there is no margin, no
  research funding and no token demand; the owner is left with the subsidy.
  The design's job is then not to prevent the owner from taking the surplus
  - that is the plan's job - but to make the surplus's *size* visible and its
  *destination* a decision rather than a default.
- **The VDR is the check that the substance is real.** It measures the
  chain's own work against its cost, and it is computed from the rounds and
  the market, not from what the chain says about itself. Whether it is
  published is a separate question (`doc/cuts.md`: the number is kept, the
  disclosure is not owed); that it is *computed* is not optional.

### The research fund

The research pool that pays for the chain's own training rounds is funded
**revenue-first, subsidy as floor**:

- Market revenue from the compute market is the primary source.
- The subsidy share is a floor that shrinks as revenue grows.
- Payouts for a measured improvement are paid from revenue first, so the
  research programme is self-financing as soon as the market has any volume,
  and the subsidy is only the bootstrap.

The pool's disbursement limits, the committee, the dispute game and the
slashing ladder are in `doc/research-market.md`.

### The numbers to publish

One auditable number, not a dashboard. **Value Destruction Ratio**, from the
Pearl study:

```
VDR = (E_cost − V_useful) / E_cost
```

Bitcoin measures 1.0. Filecoin about 0.6. Pearl marketed about 0 and
measured 1.0 - and that gap between the marketed and the measured figure is
precisely the "usefulness premium" the token's valuation was carrying.

We publish VDR weekly from the first testnet week, and we publish it whether
it is good or not. A chain that publishes a rising number is either doing real
work or has found a way to fake the denominator; both are worth knowing.

Alongside it, and without ceremony:

- the share of emissions that revenue replaced, which is the same idea as the
  subsidy floor in reverse;
- the fraction of rounds whose candidate was promoted, and the score delta per
  promoted round.

### How the number is computed

The chain computes it from its own state, so nobody has to trust the
treasury's books. `getrevenueshare` (doc/compute-market.md, "The accounting")
walks a window of blocks and counts what the market did:

- **the cost** is the chain's emissions over the window: the subsidy the chain
  created, which is what the security budget was paid out of. The development
  fund is a share of that subsidy rather than an addition to it, so it is
  counted once and the fees are not counted at all - the fees are the users'
  own coins coming back, not new supply.
- **the revenue** is the credits the treasury took in: the credits the reserve
  redeemed. Each is worth the peg's rate in satoshis of SCIENCE, so the two
  sides are in the same unit before they are compared. The revenue is gross:
  when the treasury spends the credits it collected on the chain's own rounds,
  those credits return to it at the next redemption, so a treasury that
  recycles everything has a net position of zero and a revenue of the whole
  flow. Both are reported.
- **VDR** is `(cost - revenue) / cost`, and the revenue share is its
  complement.

The peg, the credit category and the treasury's script are the market's
configuration, and they are arguments to the call rather than chain
parameters. That is deliberate: the peg is pinned by the reserve's order script
and the category is a deployment choice, so neither is a consensus rule, and
putting either in the chain's consensus parameters would make changing a
market's configuration a hard fork.

### The honest version of the pitch

The pitch is not "our GPU cycles do AI work for free". It is:

> **A market for compute whose results are checkable by the buyer, at a
> verification cost that a laptop can meet. The chain's own training runs on
> that market, so the token's value comes from the model it improves, and the
> model is a public good that anyone can run.**

That is a smaller claim than the one the previous draft made. It is also
defensible, which the larger claim was not.

Open items
----------

- **Does anyone buy?** The evidence says the buyers who pay are enterprises
  with a problem to solve, not the sector's own participants. Finding them is
  a business task, not a protocol task, and no protocol fixes it.
- **The credit category's peg** has a mechanism: the issuer (the chain's
  treasury) stands behind the dollar value, and the reserve of locked SCIENCE
  is the on-chain floor at the protocol's rate (see "Who is on the hook for
  the credit"). What is left is the issuer's own credit risk and the dollar
  price it charges for a credit, which are commercial questions rather than
  design ones.
- **Verification cost for a training job** is a committee re-execution, which
  is GPU-hours. If a job costs less to run than to check, the market does not
  clear. Jobs need to be big enough that checking is worth it, or the
  verification has to be sampled rather than total.
- **Multi-node work is excluded** for now, which excludes the highest-value
  jobs. Revisit when there is demand to justify a fabric.
- **The flagship's serving cost** is a real expense against revenue, and it
  is the item most likely to make the revenue side negative. It is why the
  model API is later rather than now.
