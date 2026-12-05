The compute market: jobs with checkable results
=================================================

Status: **first slice implemented.** The credit rail, the job order, the
settlement and the escrow work and are tested
(`test/functional/feature_compute_market.py`). The pieces that need a design
decision - the peg's maintenance, the multi-provider clearing, the revenue
routing - are listed at the end and are not implemented.

This is the Phase A market of `doc/revenue.md`: an open market on the chain's
own uniform-price batch auction (`doc/batch-auctions.md`), where the
commodity is **a job** rather than a GPU-hour.

What is sold
------------

A job is a pinned description of a computation. The provider returns the
result and a receipt; the buyer verifies the receipt by re-execution and byte
comparison. The job is the unit of sale, and the acceptance test is what makes
it a market rather than a rental desk.

In this slice the job is pinned by three things:

| | |
|---|---|
| `job_root` | the job's description: the corpus, the model, the knobs, the seed |
| `result_root` | the root of the result the buyer asked for |

The result is an NFT whose commitment is the `result_root`. Because the
computation is deterministic, the result root is known before anyone runs the
job, so the buyer can put it in the order and the provider's result is
checked against it on chain.

**The result's identity is its commitment, not its category.** The category is
the issuer's own - a provider publishes under its own - which is what lets
several providers deliver the same job, and what makes the result checkable
by anyone: the commitment is the binding, and the buyer pins it.

The provider holds a *mutable* capability, which is what lets it issue the
result; that capability is the job's authorisation, and it is consumed by the
settlement.

The receipt
-----------

The receipt binds a result to the job that produced it:

```
job_root      the pinned job description
result_root   the committed result
steps         the optimizer steps actually taken
seconds       the wall clock it cost
```

In this slice the receipt's binding part - `result_root` - is on chain, as the
commitment of the result token. The rest (the steps and the seconds) is what
the provider reports and what the buyer checks by re-execution; it is not
consensus-enforced yet.

The credit: the unit the buyer pays in
---------------------------------------

The buyer pays in a credit: a fungible token category whose value is pegged to
the dollar. A credit is minted **only against a burn of SCIENCE**:

- the category holds a *minting* capability, in a covenant-locked output;
- the covenant requires the minting transaction to contain the **reserve's
  order** holding at least the pegged value of the credits it issues. The
  reserve's order is a *fixed* order - a fixed quantity and a fixed limit -
  so its script is a constant and the covenant can pin it;
- so every credit in circulation is backed by SCIENCE that is locked, not
  destroyed, and the lock is the mechanism rather than a slogan;
- the minting transaction re-creates the minting capability, so the supply can
  grow with demand and every new credit is a fresh lock.

The peg's rate - how much SCIENCE one credit redeems for - is a protocol
constant, not a market price. That is what makes it a peg: the reserve's
orders are all at that rate, so every credit has exactly that much SCIENCE
behind it, and the reserve's orders are what the redemption fills.

The *peg* - what keeps the credit worth a dollar - is a market question, not a
consensus one, and the mechanism for it is an open item (see the end).

The orders
----------

Both orders are sealed Taproot outputs: the price, the job and the result root
stay hidden in a tapleaf until settlement. Each order has a **fill** leaf and a
**cancel** leaf.

- The **buyer's order** holds the credits (the escrow). Its fill leaf requires
  that the clearing price is at or below its limit, that *its* output carries
  the result - the buyer's script, the job's category and the `result_root` -
  and that the provider's output carries exactly `quantity x price` credits of
  the credit category, and no more than the escrow.
- The **provider's order** holds the job's mutable capability. Its fill leaf
  requires that the clearing price is at least its minimum, that its output is
  its own, and that it is paid exactly `quantity x price` credits of the
  credit category.

Both leaves compute `quantity x price` from the same price, so the two sides
cannot disagree about it: that is what makes the price uniform without a
consensus rule, the same way `doc/batch-auctions.md` does it.

The settlement
--------------

One transaction clears the job:

```
inputs   the buyer's order (the escrow), the provider's order (the capability)
outputs  0: the result token, to the buyer
         1: the credits, to the provider
         2: the change
         3: the marker: OP_RETURN "APXM" || job category || price
```

The marker's price is what both fill leaves read, so the settlement has one
price. The outputs are in the order of the inputs: the buyer's result is at
the buyer's input index and the provider's payment at the provider's, and each
leaf checks its own.

The escrow
----------

The buyer's credits sit in the order until the settlement. The provider cannot
take them without delivering a result that matches the `result_root` the buyer
pinned, and the buyer does not sign the settlement until it has re-executed
the job and compared the bytes. An unfilled order can be cancelled, and the
cancel leaf returns the escrow to the buyer.

Two bounds on the provider's payment are enforced without any cooperation:

- the *script* requires the payment to be exactly `quantity x price`, so
  neither side can be paid a different price than the marker says;
- the *consensus* rule on fungible tokens requires the payment not to exceed
  the escrow, so a provider cannot take more than the buyer escrowed.

The redemption: providers are paid in SCIENCE
----------------------------------------------

The credit is the buyer's money and the token is the provider's money, so
somebody has to convert between them. The chain's treasury does, and it does
it with the machinery this document already uses.

A redemption is a batch auction whose commodity is the *credit category*:

- the **reserve** (the treasury) posts a buy order: it escrows SCIENCE and
  receives credits;
- the **provider** posts a sell order: it escrows the credits it earned and
  receives SCIENCE.

The settlement moves the two assets the other way round - the credits go to
the reserve, the SCIENCE goes to the provider - at one clearing price, which
is the exchange rate. Nothing new is needed for it: these are the ordinary
orders of `doc/batch-auctions.md` with the credit category instead of the
token category.

That makes the loop this:

```
renters  --credits-->  the market  --redemption-->  providers (in SCIENCE)
   |  dollars              |  credits retired at the reserve
   v                       v
 the treasury         the reserve: the burned SCIENCE
```

The market's margin is the spread between the job's price and the redemption's
rate, and it is spent on the chain's own rounds - the collective's money buys
the collective's compute.

Two things this raises, and they are the economics rather than the code:

- **The burn is a lock, not a destruction.** It was built as a destruction
  first - the minting covenant required the mint to burn SCIENCE to a
  provably unspendable output - and that turned out to contradict the rest of
  the design: a destroyed reserve has no SCIENCE to redeem against, so
  "providers are paid in SCIENCE, from the burned pool" could not be true.
  The lock fixes it: the mint leaves the SCIENCE in the reserve's order, the
  redemption fills that order, and the provider receives the SCIENCE. The
  cost is that the reserve's order must be a *fixed* script for the minting
  covenant to pin it, which means a fixed exchange rate rather than a
  discovered one - which is what a peg is.
- **Who stands behind the dollar?** The on-chain floor is the reserve, in
  SCIENCE, at the protocol's rate. The dollar value is the treasury's
  promise, which is a real credit risk taken by the party that also runs the
  model. That is the price of a semi-decentralised chain with a trusted core,
  and it should be stated rather than smoothed over (`doc/revenue.md`, "Who
  is on the hook for the credit").

The accounting
--------------

The chain can count the market's own activity. `getrevenueshare` walks a
window of blocks and reports what the market did in it:

```
getrevenueshare <category> <treasury> <rate> [nblocks] [blockhash]
```

- `category` is the credit category, as `tokengenesis` reports it.
- `treasury` is the treasury's script: the credits that arrive there are the
  ones the market retired.
- `rate` is the peg, in satoshis of SCIENCE per credit.

The accounting is in credits. A credit is worth `rate` satoshis of SCIENCE, so
the chain's emissions and the market's revenue are put in the same unit before
they are compared, and the two numbers that matter fall out:

| | |
|---|---|
| `credits_issued` | the window's net new supply of the category: what the mints issued, less what the settlements and the redemptions handed on |
| `credits_retired` | the credits the treasury took in: the market's revenue |
| `credits_spent` | the credits the treasury paid out again: the revenue it routed |
| `treasury_net` | the treasury's net credit position over the window |
| `emissions` | the satoshis of SCIENCE the window emitted |
| `cost_credits` | the emissions valued in credits, at the peg |
| `value_destruction_ratio` | `(cost - revenue) / cost` |
| `revenue_share` | `revenue / cost` |

The three inputs are the market's configuration, and they are passed in rather
than baked into the chain: the peg is pinned by the reserve's order script, and
the category is the treasury's deployment choice. A node that has never heard
of this market can still do the accounting, and the chain does not have to be
upgraded to change a market's parameters.

The window walks back from the tip and stops at the first block whose undo
data is gone, so a pruned node reports the window it could cover instead of
failing. The reported `from_height` and `to_height` say which window that was.

The revenue is gross and the routing is separate. When the treasury buys the
chain's own rounds with the credits it collected, those credits come back to
it at the next redemption, so a treasury that recycles everything has a net
position of zero and a revenue of the whole flow. Both numbers are reported,
because they answer different questions: `credits_retired` is the work the
market delivered, and `treasury_net` is what the treasury actually kept.

What this slice does not do
---------------------------

- **Several providers per job: the whole model.** A job's result is one
  artifact, so a job is filled by one provider. The providers post asks and
  the renter's bid is matched against them, and the cheapest ask the bid
  covers is the one that gets filled - the discovery runs where the parties
  agree, because both sides' prices are sealed. On chain there is still one
  price, one fill and no price discrimination, and the pairing is chosen by
  whoever builds the settlement, exactly as the batch auction leaves it to
  the miner. What this gives up is the auction's *batch-wide* single price:
  each job clears at its own price. What it keeps is the sealed bid, the
  bounded escrow and the checkable result.
- **The peg and the redemption.** Decided (`doc/revenue.md`, "Who is on the
  hook for the credit"): the treasury issues the credit, the reserve of
  locked SCIENCE is the on-chain floor at a protocol rate, and a redemption
  converts credits into SCIENCE. What is left is the treasury's own dollar
  price for a credit, which is the issuer's commercial decision and its
  commercial risk.
- **Revenue routing.** Market revenue to buyback-and-burn and to the training
  fund is a chain-level policy decision. The revenue is the credits the
  reserve retires, and the spending side is the chain's own rounds, which
  would pay their providers in credits.
- **Sampling and slashing.** The acceptance test is enforced by the buyer's own
  re-execution, which is enough for a market where the buyer is the verifier.
  A committee that re-executes a random fraction of jobs, and the slashing
  ladder that goes with it, are Phase B's business (`doc/research-market.md`).

A consensus change
------------------

The token layer did not allow a minting capability to create fungible tokens,
only NFTs (`doc/tokens.md`, rule 4). The CashTokens specification allows both,
and the credit needs a growing supply, so the rule now reads:

> For each non-genesis category that is not being minted, the fungible amount in
> the outputs must not exceed the amount in the inputs. A category whose
> minting capability is in the inputs may create fungible tokens of that
> category.

The chain is pre-launch, so this is a change to the rules rather than an
activation. `feature_tokens.py` covers it.

Code
----

| | |
|---|---|
| `contrib/aperture-sdk/aperture_sdk/market.py` | the credit mint, the two orders, the marker |
| `test/functional/feature_compute_market.py` | the end-to-end test |
| `src/consensus/tx_verify.cpp` | the fungible minting rule |
| `src/rpc/mining.cpp` | `getrevenueshare`, the market's accounting |
