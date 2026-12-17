Project tokens: the economics, and private students
===================================================

Status: **design, 2026-12-17.** The token layer, the taxes and the market
exist (doc/tokens.md, doc/token-tax.md, doc/compute-market.md); the project
market does not (doc/token-launch.md, phase 3). This document is the economic
reading of what a project token is on this chain, and the one question it
has to answer honestly: can a client's model be the student without making
the chain's verification a fiction?

The token's supply
------------------

The chain enforces conservation, not policy: a category's supply is whatever
its creator minted at genesis plus whatever its minting NFTs created minus
what was burned (doc/tokens.md, rules 4 and 5). Nothing on chain forces a
supply model, so every project chooses one, and the three that make sense
are:

- **Fixed.** Everything at genesis, and the minting NFT burned (or never
  created). The workers are paid from a pre-funded pool. Simple to audit,
  and the project's economics are a budget, not a currency.
- **Minting per work.** The minting NFT creates supply as compute is
  delivered, like a mining reward. It aligns the workers with the project's
  success, and it dilutes whoever holds the token - which is the point and
  the risk.
- **Uncapped.** Mint forever. It is the previous one without a rule; the
  chain will not stop it, and nobody should buy it.

What the chain adds on top, whichever the project chooses: the genesis toll
(0.05 SCIENCE per category, doc/token-tax.md A), the treasury's 10% of the
fees the project's transactions pay (G3), and - if enabled - a share of
issuance (B).

Where the value goes
--------------------

The flows of a project with a model:

```
buyers ──── credits (backed by locked SCIENCE) ────> compute market
                                                       │
                                                       ▼
                                            verified work on the model
                                                       │
        project token pool ──── rewards ────────────────┘
                 ▲
                 │ minted (or pre-funded)
                 │
        treasury of the L1: the genesis toll, the fee share, [the issuance tax]
```

Two things follow from the picture. The project's demand for the L1's
compute is paid in credits, and credits are minted only against locked
SCIENCE (doc/compute-market.md) - so a project that buys compute is a buyer
of SCIENCE, and that is the strongest value capture the chain has, stronger
than any tax. And the token tax in the project's own token is a claim on the
project's success, not on the L1's revenue: the treasury can hold it, but
there is no exchange on chain to sell it into (the swap and the batch
auction are the beginnings of one).

What the token is a claim on
----------------------------

- Today: the project's promise, and whatever its pool holds.
- With the project market: a right to the project's compute - the model's
  outputs and its improvements.
- Nothing: a token with no model behind it. The chain does not judge, and
  the tax does not care.

The token's risks are the project's: inflation that dilutes the workers, a
pool that is empty when the work is done, and the securities question - a
token sold to fund compute can be an investment contract, and counsel
decides that, not consensus.

Private students: can a client's model be the student?
-----------------------------------------------------

The question that decides it is what "private" means:

- **the weights** (the model is not published),
- **the corpus** (the training data is not published),
- **the outputs** (what it generates is not public),
- **the identity** (who trained it).

And the chain's verification has one requirement that cannot be argued
with: **the panel is cut from the forward pass, and every node re-executes
it** (doc/pouw-v3.md). A verifier that does not hold the weights cannot
check a block. The chain's own epoch model is therefore public by consensus
- it is a chain parameter, pinned by root - and a private model can never be
the chain's proof of work.

It can be a *project's*, and the options are these:

1. **Public.** The model and corpus are registered commitments and the files
   are published (the epoch's model is this, at the chain level). No privacy,
   full verification.
2. **Permissioned verification.** The project's committee holds the weights
   (under agreement) and re-executes the work; the chain checks the
   committee's signatures and the settlement, not the forward. This is the
   market's existing trust assumption (a sampled committee), made explicit
   for a model the public cannot check. The client gets privacy; the
   workers and the client trust the committee.
3. **A trusted execution environment.** The model runs in an enclave and
   the attestation is checked on chain. Privacy from the operator, trust in
   the vendor.
4. **Zero-knowledge proofs of the forward.** The right answer and not a
   feasible one today: proving a 3B-parameter, two-loop forward is orders
   of magnitude beyond current provers. It is the only option that gives
   privacy *and* public verification.

What the core could add, concretely, without breaking its own rules: a
project registers a **model commitment** (the weights' root), a **family**
and a **committee**; its settlements are checked like the research market's
(the committee's attestation), and its payouts are token-denominated. The
chain then knows a project exists, what it committed to, and who verified
it - and says nothing about the weights it never sees. That is option 2,
and it is the only one that is both private and buildable now.

The sharp line to keep: the chain's epoch model (the block's PoW) stays
public; a client's model is a project. Mixing them would let a private model
claim the block reward, which is the one thing the public verification
cannot allow.

What has to exist, in order
--------------------------

1. The project record in the registry: category, family, model root, pool
   script, committee (or the market's sampled one).
2. Token-denominated settlement payouts (the coinbase cannot carry tokens,
   so the pool pays as an ordinary transaction against the settlement).
3. The committee's access to a private model - an operational agreement, not
   a consensus rule.
4. The tax at settlement, and the genesis toll for the token.
5. An exchange for the treasury's tokens, if the tax is ever to be revenue:
   the batch auction and the swap are the pieces it would be built from.
