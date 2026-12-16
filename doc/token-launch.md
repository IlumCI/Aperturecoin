Launching a token, and making it worth it
=========================================

Status: **design, 2026-12-16.** Phase 1 of the path below is implemented - the
launch flow in `aperture_sdk.token` and `aperture_token.py`, tested end to end
by `test/functional/wallet_token_launch.py`; the compute-backed design is not.
What the chain already has is named from the code; what does not exist is
marked.

What the chain has
------------------

- **A native token layer** (`src/primitives/token.h`): an output can carry a
  fungible amount and/or an NFT under a *category*. The category is the txid
  of the outpoint the token's genesis spent, so a token's identity is its
  creation - no registry, no issuer contract. NFTs have capabilities
  (none, mutable, minting), and `token::GetLockingBytecode` gives an output's
  token payload.
- **A treasury**: the miner's accounting already separates credits paid *to*
  a treasury locking bytecode (`src/rpc/mining.cpp`), so a token-level
  treasury is a concept the code has.
- **The research market**: rounds are committed, judged by a sampled
  committee, settled, and paid from a pool; families are the tracks.
- **The proof of work**: one model per epoch, the pipeline stages and the
  panel check.

Launching a token today
-----------------------

1. Build a genesis transaction whose first input is a unique outpoint.
2. Issue the supply: an output carrying `{category, amount}` or a minting
   NFT, then hand out the minting rights.
3. Distribute, trade and burn by ordinary transactions; the token rides in
   the outputs.

That is a colored coin, and nothing about it is specific to this chain. The
differentiator has to come from what this chain uniquely does: proves
compute.

The launch flow
---------------

The wallet RPCs are `tokengenesis`, `sendtoken` and `listtokens`; the SDK
(`contrib/aperture-sdk/aperture_sdk/token.py`, driven by `aperture_token.py`)
adds the two steps they lack - minting new supply from the minting NFT, and
paying many recipients in one transaction - and the prefix codec. Against a
node with a wallet:

```
# 1. The category and its minting NFT (the NFT that can create more).
aperture_token.py --cookie <cookie> genesis --address <addr> --nft-capability minting

# 2. The supply. The minting NFT is the input and returns to the change
#    address unchanged, so this can run again; the amount can be any
#    fungible amount, and an NFT can be minted the same way.
aperture_token.py ... mint --category <cat> --address <addr> --amount 1000000

# 3. The holders. One transaction per batch: --to repeated, or --file with
#    "address amount [nft commitment]" per line (an airdrop list).
aperture_token.py ... distribute --category <cat> --to <addr>:1000 --file airdrop.txt

# 4. What the wallet holds.
aperture_token.py ... info --category <cat>
```

Whoever holds a minting NFT controls the supply: `sendtoken` hands it on,
minting can create more supply and more NFTs (even another minting NFT), and
spending it without returning it - or burning it - ends its line. The token
layer enforces that without any issuer contract: the NFT's capability is the
authority, and the category is the genesis outpoint's txid.

`test/functional/wallet_token_launch.py` runs this flow on a node: genesis,
two mints, a mixed fungible/NFT distribution, a multi-batch airdrop, the
refusals, and the same launch through the CLI.

The compute-backed token
------------------------

The proposal: **a token is a project, and a project is a model with a
budget.**

- A project registers: its token's category, its model (a corpus root, a
  student's weights root, the knobs - the same `PoWSpec` the chain uses,
  under the project's own roots), its family in the research market, and its
  pool (a token-denominated bounty).
- The community does the project's work: training rounds for the project's
  model, judged by the same committee machinery the market already has, or
  forward passes over its corpus that the committee re-executes.
- Settlements pay the workers from the project's token pool, in the project's
  token - and a fixed share, the **tax**, is paid to the ApertureCoin
  research pool. The tax is the value the L1 captures from every project
  that uses it, and it is a consensus split, not a policy.
- The token becomes *mineable* in the sense the owner means: holding it means
  having paid for the compute that trained its model, and the community that
  runs ApertureCoin hardware earns it by contributing.

What has to be built
--------------------

1. **Token-denominated settlements.** The market pays from the ApertureCoin
   pool today. A settlement would pay token credits in the coinbase's
   outputs (the token layer is in the outputs, so the coinbase can carry
   them), with the tax as a second output to the chain's treasury.
2. **A per-project record**: the project's model root, family, pool and tax
   in the registry, keyed by its category.
3. **Project families**: the market's families are chain parameters today.
   A project's family would be a registry entry - the family rules (metric,
   margin, weight) are the project's, within the chain's limits.
4. **The validation of a project's compute**: the block's PoW is the
   epoch's model. A project's work has to be validated separately - by the
   committee re-executing it (the market's path) or by sampled re-execution
   with slashing. The SAMPLING needs the project's model on the verifier's
   disk, which is the model store's problem again, multiplied by the number
   of projects.
5. **The tax's accounting**: a share of each project settlement to the
   chain's pool, checked by consensus like the research share is now (the
   design, and the alternatives, are in doc/token-tax.md).

Open questions, and the honest risks
------------------------------------

- **Whose model is verified how?** One block's PoW can only be one model.
  A project's work is a second class of job, and it must not let a project
  claim the chain's block reward. Keep the two separate: the block's PoW
  pays the miner, the project's settlement pays the project's workers.
- **Storage.** Every project's model is a file someone must hold. Without
  content-addressed fetching, a verifier can only validate the projects
  whose models it has. This caps how many projects a node can serve, and it
  is the same gap the flagship has.
- **Token inflation.** A mineable token issues continuously. Whether a
  project's token is fixed-supply (a bounty paid out) or inflating (mining)
  is the project's choice, and the chain should not force one - but the
  market's payout rule has to know which it is.
- **The securities question.** A token sold to fund compute can look like an
  investment contract. This design does not settle that; counsel does.
- **The committee's trust.** Until sampled re-execution exists, a project's
  compute is only as good as the committee, and a project that pays for
  compute it did not get is the project's loss, not the chain's - unless the
  chain guarantees it, which is why the slashing rules matter.

A phased path
--------------

1. **Token creation that is easy and standard** - done: the wallet's token
   RPCs and the SDK's launch flow (`aperture_sdk.token`, `aperture_token.py`)
   for the two steps they lack - minting from the minting NFT and batch
   distribution - with the prefix codec, unit tests and
   `test/functional/wallet_token_launch.py` end to end.
2. **The treasury tax on tokens** - designed, not decided: `doc/token-tax.md`
   finds that the token layer can carry it (`CheckTokenConservation` already
   holds every category's in/out amounts), recommends a small genesis toll now
   and the settlement tax later, and rejects the per-transfer tax. The
   mechanism, rate and destination are the owner's call.
3. **Project families in the registry**, with token-denominated pools and
   settlements - the market as a compute marketplace.
4. **Sampled re-execution** for project models, once the model store exists -
   the point where "renting the community's GPU" stops being a promise.
