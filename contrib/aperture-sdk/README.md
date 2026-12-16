aperture-sdk
============

The Python interface to ApertureCoin's market and tokens: the primitives the
chain's rules are written against, and the command lines that drive them. The
C++ is normative (`src/research`, `src/model`, `src/primitives/token.cpp`);
everything here is a second implementation, so the two disagree if either is
wrong.

The modules
-----------

| Module | What it is |
|---|---|
| `aperture_sdk.round` | A round: its inputs' canonical encoding, the commit, the attestation the committee signs, and every marker (commit `APSC`, settlement `APSS`, slash `APSL`, dispute `APSD`, resolution `APSR`) with their parsers. Also the committee draw (`sample_committee`). |
| `aperture_sdk.evaluator` | The bond's script (P2WSH over `OP_TRUE`) and the payout commitments. |
| `aperture_sdk.htlc` | The hash time-locked contract a GLaDOS <-> SCIENCE swap settles with: the tapscript, its parser, and both witnesses. |
| `aperture_sdk.swap` | The cross-chain swap's offer, its margin rule, the HTLC it settles with, and the token side's encoding (doc/swap.md). |
| `aperture_sdk.tx` | A minimal transaction codec, so a tool can patch a marker into a wallet-funded transaction. |
| `aperture_sdk.powv3` | The epoch's spec, the batch, the stage record and the panel - the proof of work's data, and the stage schedule the height walks. |
| `aperture_sdk.market` | The compute market: jobs, credits, orders and settlement (doc/compute-market.md). |
| `aperture_sdk.auction` | The sealed-order batch auction (doc/batch-auctions.md). |
| `aperture_sdk.payments` | Refundable escrow and atomic pay-for-result (doc/agent-payments.md). |
| `aperture_sdk.x402` | The HTTP 402 payment flow. |
| `aperture_sdk.mandate` | Agent mandates: a bounded spending budget (doc/agent-mandates.md). |
| `aperture_sdk.token` | Native tokens: the prefix codec (a second implementation of `src/primitives/token.cpp`), and the launch flow - genesis, minting from the minting NFT, batch distribution (doc/token-launch.md). |
| `aperture_sdk.keystore` | A passphrase keystore for the SDK's key files: scrypt, a SHA-256 keystream and an HMAC tag. |
| `aperture_sdk.scriptnum` | The script number encoding (CScriptNum). |

Every encoding here is fixed width or length-prefixed, so it has exactly one
reading, and every parser refuses a second one.

The market's command line
-------------------------

`aperture_market.py` runs a round's lifecycle against a node's RPC. It needs a
node with a wallet, and the markers are the ones the chain's rules parse.

```
# the registry at the tip
aperture_market.py --user ... --password ... state

# an evaluator bonds SCIENCE and declares its hardware classes
aperture_market.py register --key <x-only hex> --classes 5 --bond 100000000 --owner <address>

# a proposer commits a round's plan
aperture_market.py commit --round 7 --inputs <32-byte commitment>

# the committee's settlement
aperture_market.py settle --round 7 --result <hex> --score <q16> --heldout <hex> --seed <hex> \
    --submitter-script <hex> --committee-script <hex> --sig <hex> --sig <hex> ...

# a dispute, and the re-sampled committee's resolution
aperture_market.py dispute --round 7 --bond 100000000
aperture_market.py resolve --round 7 --result <hex> --score <q16> --heldout <hex> --seed <hex> \
    --submitter-script <hex> --committee-script <hex> --sig <hex> ...
```

Each command builds the marker transaction, has the wallet fund and sign it,
and broadcasts it. The signatures are the committee's, made off line: the tool
never holds an evaluator's key.

The token launch command line
-----------------------------

`aperture_token.py` runs a token's launch against a node's RPC
(doc/token-launch.md): the wallet's `tokengenesis` for a category, then the two
steps no wallet RPC has - minting new supply from the minting NFT, and paying
many recipients in one transaction.

```
# a category with a minting NFT
aperture_token.py --cookie <cookie> genesis --address <addr> --nft-capability minting

# supply from the minting NFT (it returns to the change address: mint again)
aperture_token.py ... mint --category <cat> --address <addr> --amount 1000000

# the holders: repeated --to, or an airdrop file ("address amount [nft commitment]" per line)
aperture_token.py ... distribute --category <cat> --to <addr>:1000 --to <addr>:2000 --file airdrop.txt

# balances and outputs
aperture_token.py ... info --category <cat>
```

The connection flags are the market CLI's (`--url`, `--user`, `--password`,
`--cookie`). `test/functional/wallet_token_launch.py` runs this flow end to
end.

The swap command line
---------------------

`aperture_swap.py` is the SCIENCE half of a cross-chain swap (doc/swap.md): it
writes and exchanges the offer, funds the HTLC from the wallet, and spends it
by either path.

```
# the initiator writes the terms; the other side accepts and signs;
# the initiator adopts (signs too); the other side finalizes
aperture_swap.py --cookie <cookie> init --role science --file alice.json \
    --amount 1 --token <erc20> --evm-address <addr> --receiver <addr> --token-amount 1000
aperture_swap.py ... accept --role token --offer draft.json --file bob.json
aperture_swap.py ... adopt --offer accepted.json --file alice.json
aperture_swap.py ... finalize --offer final.json --file bob.json

# the HTLC: fund it, then claim it (with the secret) or refund it (after the timeout)
aperture_swap.py ... lock --file alice.json
aperture_swap.py ... claim --file bob.json --to <address> --secret <S> --outpoint <txid:vout>
aperture_swap.py ... refund --file alice.json --to <address>

# the file can be encrypted with a passphrase
aperture_swap.py ... encrypt --file alice.json --passphrase-file <path>
```

The swap file holds the offer, this party's key and (for the initiator) the
secret: it is a key file. The token half is `aperture_evm.py`, over cast
(Foundry):

```
aperture_evm.py --from <addr> deploy --artifact <SwapERC20.json> --offer final.json
aperture_evm.py --from <addr> approve --token <erc20> --swap <swap> --amount 1000
aperture_evm.py --from <addr> deposit --swap <swap>
aperture_evm.py --from <addr> claim --swap <swap> --secret <S>
aperture_evm.py --from <addr> refund --swap <swap>
``` `test/functional/feature_swap_cli.py` runs it end to
end, and `test/functional/feature_swap_exchange.py` runs a complete exchange
against a local EVM node (needs Foundry).

Installing
----------

```
pip install -r requirements.txt   # numpy, tokenizers, blake3
```

Only the commitments need `blake3`; the markers and the transaction codec use
the standard library.
