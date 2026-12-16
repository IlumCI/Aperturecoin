The cross-chain swap
====================

Status: **implemented and tested on both sides** (2026-12-16). The SCIENCE
side is the SDK (`aperture_sdk/swap.py`, `aperture_sdk/htlc.py`) and the CLI
(`contrib/aperture-sdk/aperture_swap.py`); the token side is
`contrib/evm/SwapERC20.sol`, tested under Foundry. The chain tests are
`test/functional/feature_swap_cli.py` (the offer and both spends of the
HTLC) and `test/functional/feature_swap_exchange.py` - a complete exchange:
anvil runs GLaDOS and the swap contract, the regtest node holds the HTLC,
and one secret moves both. The protocol's cases are
`contrib/aperture-model/test/test_swap.py`.

What a swap is
--------------

Two hash time-locked contracts bound to one secret, one on each chain. There
is no bridge, no pool and no custodian: whoever locks first can always take
what is owed, or take back what it locked, and the margin rule is what makes
that true.

    H = sha256(S)

The SCIENCE side is a Taproot output whose script has two paths:

    claim:   OP_SHA256 <H> OP_EQUALVERIFY <claim key> OP_CHECKSIG
    refund:  <timeout> OP_CHECKLOCKTIMEVERIFY OP_DROP <refund key> OP_CHECKSIG

The claim key is the token side's; the refund key is the SCIENCE side's. The
token side is `SwapERC20`, one contract per swap: the depositor's tokens go to
a fixed receiver when S is revealed (`sha256` is the precompile, so both sides
read the same hash), or back to the depositor after a timestamp timeout.

The offer
---------

`aperture_sdk.swap.Offer` is the agreed terms, exchanged as canonical JSON
(sorted keys, no spaces, so two equal offers commit the same):

| field | meaning |
|---|---|
| `token`, `token_amount` | the ERC-20 and how much of it |
| `science_amount` | satoshis |
| `secret_hash` | sha256(S), 32 bytes |
| `science_timeout` | the HTLC's CLTV height |
| `evm_timeout` | the token side's timeout, unix seconds |
| `science_key` | the SCIENCE side's x-only key: the refund path |
| `claim_key` | the token side's x-only key: the claim path |
| `token_key` | the EVM side's address, 20 bytes (the depositor) |
| `receiver` | the SCIENCE side's EVM address, 20 bytes (where the token goes) |
| `science_is_initiator` | which side locks first |
| `expiry` | when the offer is void |

The offer is signed: each side signs the final offer with its HTLC key
(BIP340 over a tagged hash of the canonical encoding, `aperture_sdk.swap.
sign_offer` / `verify_offer`). Signing is agreeing - the signature covers every
field, both keys included - and the CLI refuses to lock or spend unless both
signatures verify. Without it a tampered offer could not steal, but it could
misdirect: a substituted key would make someone lock against a script they did
not intend.

The margin rule
---------------

The side that locks **second** must have the **shorter** timeout, so the side
that locked first cannot refund while the second is still waiting to be paid.
`check_offer` enforces it before either side locks, in both directions:

- the SCIENCE side locks first: `science_seconds >= evm_seconds + margin`
- the token side locks first: `evm_seconds >= science_seconds + margin`

The SCIENCE timeout is a height, so it is turned into seconds at the chain's
target spacing (120 s). The margin is six hours, and a conservative estimate
only ever refuses, never accepts.

The order of operations
-----------------------

With the SCIENCE side as the initiator (it holds S and locks first):

1. Agree the terms; the initiator runs `init` - it generates S and its key,
   and writes the draft offer. Send the JSON to the other side.
2. The token side runs `accept` - it adds its claim key, checks the margin
   rule, and signs.
3. The initiator runs `adopt` with the accepted offer - it checks the terms
   are unchanged, verifies the signature, and signs too. Send the result back.
4. The token side runs `finalize` with the fully signed offer.
5. The SCIENCE side runs `lock` - the wallet funds the HTLC.
6. The token side deploys `SwapERC20` from the offer's terms - the token, the
   receiver, the amount, the timeout, the secret hash (`evm_constructor_args`)
   - approves it, and deposits (`0x01`).
7. The SCIENCE side claims the token side with S (`0x02 || S`), revealing S.
8. The token side runs `claim`, with S, spending the SCIENCE HTLC.

If the token side is the initiator, steps 5 and 6 swap places, and the token
side claims the SCIENCE HTLC (it already holds S) before the SCIENCE side
claims the tokens with the revealed S.

If the swap stalls, each side refunds after its own timeout: `refund` on the
SCIENCE side, `refund()` on the EVM side.

The command line
----------------

```
# initiator: choose the terms, get a draft offer on stdout
aperture_swap.py --cookie <cookie> init --role science --file alice.json \
    --amount 1 --token <erc20> --evm-address <addr> --token-amount 1000 \
    --science-timeout-blocks 720 --evm-timeout-secs 21600

# the other side: agree (prints the accepted offer)
aperture_swap.py ... accept --role token --offer draft.json --file bob.json

# initiator: take it back, and sign it
aperture_swap.py ... adopt --offer accepted.json --file alice.json

# the other side: take the fully signed offer
aperture_swap.py ... finalize --offer final.json --file bob.json

# the SCIENCE side funds (the wallet pays the fee)
aperture_swap.py ... lock --file alice.json

# the token side takes it: the outpoint is looked up on chain and checked
aperture_swap.py ... claim --file bob.json --to <address> --secret <S> --outpoint <txid:vout>

# after the timeout, the SCIENCE side takes it back
aperture_swap.py ... refund --file alice.json --to <address>

# anything: the offer and the HTLC's state
aperture_swap.py ... status --file alice.json
```

The token half is `contrib/aperture-sdk/aperture_evm.py`, over cast:

```
aperture_evm.py --from <addr> deploy --artifact <SwapERC20.json> --offer final.json
aperture_evm.py --from <addr> approve --token <erc20> --swap <swap> --amount 1000
aperture_evm.py --from <addr> deposit --swap <swap>
aperture_evm.py --from <addr> claim --swap <swap> --secret <S>
aperture_evm.py --from <addr> refund --swap <swap>
```

The swap file holds the offer, this party's private key and (for the
initiator) the secret: it is a key file, keep it like a wallet. It can be
encrypted with a passphrase - `aperture_swap.py encrypt --file f
--passphrase-file p`, then every command takes `--passphrase-file`; the
keystore is scrypt + HMAC-SHA256 (`aperture_sdk/keystore.py`), which protects
a lost backup, not a lost machine: for real money the key belongs in a signer
that never touches the disk.

Limits, stated
--------------

- The token side of the CLI is the EVM contract, driven by `cast` or any EVM
  tooling; `aperture_swap.py` only does the SCIENCE half.
- `SwapERC20` is for ERC-20 tokens with a standard `transfer`/`transferFrom`;
  a token that takes a fee on transfer breaks the exact amount.
- The secret is only as private as the files and chat it travels through.
- The CLI signs with a pure-Python BIP340 implementation (the test
  framework's). That is slow and not constant-time: fine for regtest and
  small amounts, but a production signer should be libsecp256k1 or hardware.
