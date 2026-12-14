The development fund
====================

What it is
----------

`GetDevFundAmount` pays `nDevFundBasisPoints / 10000` of each block subsidy
(1.5% on main and test) to `consensus.devFundScript` until
`nDevFundEndHeight` (the first halving). The script is a consensus
parameter: `CMainParams` currently holds an unspendable placeholder, so the
coins would be burned until it is replaced.

The owner's choice: a **2-of-3 P2WSH multisig**.

The fund
--------

The 2-of-3 descriptor (the checksum makes it a descriptor a wallet reads):

```
wsh(multi(2,[d3f98b0f/0'/0'/0']03758b3b1b8afd07d0e8bce3c95108f745cba9d5762cceb6a4f308ca443c1da65f,[c014609b]024af268ac68fd999a3ed89ad98ce49a1a0b54bdfb53e0f702f0a1feae6b5c0074,[a69c9670]03d1584182c471bba97208f117a4ab4826d6506f6509cb4cc044bcaf85e276fc86))#2064jj6x
```

and the chain's parameter, which is the script of that descriptor (its SHA256
witness script, checked by recomputing it):

```
consensus.devFundScript = 00207b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6
```

`CMainParams` carries it. The private keys and their passphrases are backed up
outside this repository, and the descriptor is recorded here because recovery
needs it and it is public anyway.

The ceremony
------------

Do it with the keys apart - three devices or offline machines, one of them
off site - and write everything down as you go.

1. Each holder produces an extended public key (`xpub...`) from their own
   wallet/device. The seeds never leave the devices.
2. On any node of this chain (or Bitcoin Core, the descriptor is standard):

```
aperture-cli getdescriptorinfo "wsh(multi(2,xpub1,xpub2,xpub3))"
aperture-cli deriveaddresses "wsh(multi(2,xpub1,xpub2,xpub3))#<checksum>"
aperture-cli getaddressinfo <address>
```

   The last one's `scriptPubKey` (hex) is the value.
3. Put it in `CMainParams` (and `CTestNetParams` if the testnet is kept):

```
consensus.devFundScript = ParseHex("<scriptPubKey hex>");
```

   `-devfundscript=<hex>` overrides it at runtime for a test.
4. Test it on regtest before launch: mine blocks to the fund's address (the
   script), then spend from it with two of the three keys, and once with
   only one (which must fail).

What has to be written down, and where
--------------------------------------

Recovery needs the descriptor, not just the seeds:

- the descriptor `wsh(multi(2,xpub1,xpub2,xpub3))` with its checksum;
- the fund's address and `scriptPubKey`;
- the chain's genesis hash and network name - a coin from this chain is
  meaningless without them;
- each holder's seed words.

Keep them in at least three independent places (for example steel for the
seeds, the descriptor in the repository (`doc/launch.md`), and a copy off
site). A descriptor that exists in one place is one accident from gone.

Recovery, without this software
-------------------------------

The keys are secp256k1 and the signatures are BIP340, so any wallet that
understands descriptors or multisig PSBTs can spend the fund if this
codebase is gone:

1. Restore a watch-only wallet from the descriptor on any Bitcoin Core.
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
