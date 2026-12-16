The token side of a swap
========================

`SwapERC20.sol` is one cross-chain swap's token side: a depositor locks an
ERC-20 against `sha256(secret)`, the receiver (fixed at deployment) claims it
by revealing the secret, or the depositor refunds after a timeout. The
SCIENCE side is the chain's HTLC (`contrib/aperture-sdk/aperture_sdk/htlc.py`)
and the offer protocol is `aperture_sdk/swap.py` - one secret, one sha256, two
locks.

The calls, after deployment (the contract is ours, so the fallback
dispatches on a one-byte opcode rather than a four-byte selector - no keccak
is needed anywhere in the tooling):

| calldata | does |
|---|---|
| `0x01` | deposit: `transferFrom(depositor, this, amount)`; the depositor approves this address first |
| `0x02 || secret (32)` | claim: pays `receiver` if `sha256(secret)` matches |
| `0x03` | refund: pays `depositor` after `timeout` |

The constructor is `SwapERC20(token, receiver, amount, timeout, secretHash)`;
`aperture_sdk.swap.evm_constructor_args` encodes those five words.

Build and test
--------------

Foundry is installed on this machine (`~/.foundry/bin`, `foundryup`), and
`forge test` passes all five tests of `test/SwapERC20.t.sol`:

```
export PATH="$PATH:$HOME/.foundry/bin"
cd contrib/evm
git clone --depth 1 https://github.com/foundry-rs/forge-std lib/forge-std   # once
forge test -vv
```

`lib/`, `out/` and `cache/` are gitignored: the toolchain is a local
dependency, not part of the tree.

`foundry.toml` sets the source directory to this one, so `SwapERC20.sol` is
where it is.

What has been checked
---------------------

- The SDK's offer format, the margin rule in both directions, the HTLC
  script and the calldata encodings: `contrib/aperture-model/test/test_swap.py`.
- The contract's logic: `forge test` - 5 of 5 (deposit, wrong secret, the
  claim paying the fixed receiver once, the refund waiting for the timeout,
  and a claimed swap not refunding).
