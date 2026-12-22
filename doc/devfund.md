The development fund
====================

What it is
----------

`GetDevFundAmount` pays `nDevFundBasisPoints / 10000` of each block subsidy
(1.5% on main and test) to `consensus.devFundScript` until
`nDevFundEndHeight` (the first halving). The script is a consensus
parameter.

The owner's choice: a **2-of-3 P2WSH multisig**.

The fund
--------

The 2-of-3 descriptor (the checksum makes it a descriptor a wallet reads;
the bracketed values are key-origin annotations):

```
wsh(multi(2,[d3f98b0f/0'/0'/0']03758b3b1b8afd07d0e8bce3c95108f745cba9d5762cceb6a4f308ca443c1da65f,[c014609b]024af268ac68fd999a3ed89ad98ce49a1a0b54bdfb53e0f702f0a1feae6b5c0074,[a69c9670]03d1584182c471bba97208f117a4ab4826d6506f6509cb4cc044bcaf85e276fc86))#2064jj6x
```

The witness script `multi(2,...)` builds (key order is preserved by `multi`):

```
OP_2 <03758b...a65f> <024af2...0074> <03d158...fc86> OP_3 OP_CHECKMULTISIG
```

Its SHA256 is `7b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6`,
so the scriptPubKey carried by `CMainParams` is:

```
consensus.devFundScript = 00207b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6
```

and the fund's address is
`sci1q0wwncxsvu8vk46y76urprsts6twxpdw3e3r6p54nlz5c4jjukrnq90gftr`.

`CMainParams` carries it. The private keys and their passphrases are backed up
outside this repository, and the descriptor is recorded here because recovery
needs it and it is public anyway. `contrib/devfund/devfund.py script` with the
three keys above reproduces the same witness script, scriptPubKey and address.

The ceremony
------------

Do it with the keys apart - three devices or offline machines, one of them
off site - and write everything down as you go. The mainnet script is already
fixed; this is the procedure that produced it and what to repeat for a
rotation.

1. Each holder produces a compressed public key (33-byte `02`/`03` key) on
   their own offline wallet/device. The seeds never leave the devices.
2. Build and inspect the script with the tool (works with any index):

```
contrib/devfund/devfund.py script <pub1> <pub2> <pub3>
aperture-cli getdescriptorinfo "wsh(multi(2,<pub1>,<pub2>,<pub3>))"
aperture-cli deriveaddresses "wsh(multi(2,<pub1>,<pub2>,<pub3>))#<checksum>"
aperture-cli getaddressinfo <address>
```

3. Put the resulting `script_pubkey` hex in `CMainParams` (and `CTestNetParams`
   if the testnet is kept):

```
consensus.devFundScript = ParseHex("<script_pubkey hex>");
```

   `-devfundscript=<hex>` overrides it at runtime for a test.
4. Test it on regtest before launch: mine blocks to the fund's address (the
   script), then spend from it with two of the three keys, and once with
   only one (which must fail). `test/functional/feature_devfund_multisig.py`
   runs exactly this flow with `contrib/devfund/devfund.py`.

What has to be written down, and where
--------------------------------------

Recovery needs the descriptor, not just the seeds:

- the descriptor `wsh(multi(2,pub1,pub2,pub3))` with its checksum (and any
  key-origin fingerprints you use to recognise the keys);
- the witness script hex, the fund's address and `scriptPubKey`;
- the chain's genesis hash and network name - a coin from this chain is
  meaningless without them;
- each holder's seed words.

Keep them in at least three independent places (for example steel for the
seeds, the descriptor in the repository (`doc/devfund.md`), and a copy off
site). A descriptor that exists in one place is one accident from gone.

Recovery, without this software
-------------------------------

The keys are secp256k1 and the signatures are ECDSA (witness v0, SIGHASH_ALL),
so any wallet that understands descriptors or legacy P2WSH multisig PSBTs can
spend the fund if this codebase is gone:

1. Restore a watch-only wallet from the descriptor on any Bitcoin Core-compatible
   descriptor wallet.
2. Fund the transaction with a PSBT, sign it on two of the three devices.
3. Combine the signatures and broadcast to this chain's network.

Testing that procedure once, on a wallet that never saw the original keys,
is the only way to know the backups are complete.

What lasts and what does not
----------------------------

- The keys and the descriptor: standard, recoverable without this software.
- The software: replaceable.
- The chain: the one thing that has to keep running; the fund's coins are
  only as durable as the chain is.
