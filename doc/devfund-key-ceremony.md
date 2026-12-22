Development fund key ceremony
=============================

The development fund receives 1.5% of the block subsidy (0.75 SCIENCE per
block) until the first halving at height 1,051,200. Over that period it totals
788,400 SCIENCE. Consensus enforces the output: see `GetDevFundAmount()` in
`src/validation.cpp` and `devFundScript` in `src/chainparams.cpp`.

Current mainnet script
----------------------

Mainnet already carries the 2-of-3 P2WSH multisig; there is no placeholder
left. The descriptor is in `doc/devfund.md`:

```
wsh(multi(2,[d3f98b0f/0'/0'/0']03758b3b1b8afd07d0e8bce3c95108f745cba9d5762cceb6a4f308ca443c1da65f,[c014609b]024af268ac68fd999a3ed89ad98ce49a1a0b54bdfb53e0f702f0a1feae6b5c0074,[a69c9670]03d1584182c471bba97208f117a4ab4826d6506f6509cb4cc044bcaf85e276fc86))#2064jj6x
```

and `CMainParams` holds its scriptPubKey:

```
consensus.devFundScript = ParseHex("00207b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6");
```

Target script
-------------

A standard P2WSH 2-of-3 multisig:

```
OP_2 <K1> <K2> <K3> OP_3 OP_CHECKMULTISIG
```

- `K1`, `K2`, `K3` are the holders' compressed (33-byte) secp256k1 public keys
  in the order written in the descriptor. `multi` preserves that order; it is
  not `sortedmulti`. In the current mainnet descriptor K1 is `03758b...a65f`,
  K2 is `024af2...0074`, K3 is `03d158...fc86`.
- The witness script hashes to
  `7b9d3c1a0ce1d96ae89ed70611c170d2dc60b5d1cc47a0d2b3f8a98aca5cb0e6`, giving
  scriptPubKey `0020` + that hash.
- A spend needs two ECDSA signatures (SIGHASH_ALL, witness v0) in key order,
  plus the mandatory CHECKMULTISIG dummy element and the witness script.

`contrib/devfund/devfund.py` builds the script, the address, the descriptor
and the chainparams line, and runs the spend flow. Run
`devfund.py script K1 K2 K3` with the three mainnet public keys to print the
same scriptPubKey and address as above. A 3-of-5 variant is
`devfund.py script K1 K2 K3 K4 K5 --threshold=3`.

Key custody
-----------

The mainnet public keys and descriptor are public (above). The private keys
and their passphrases are backed up outside this repository; never put
private material in the repository, in a chat, or on an online machine.

- Hold each key on a separate device or offline storage medium, in at least
  two physical places.
- Prefer independent holders: different people and jurisdictions. While one
  person holds all three, 2-of-3 protects against losing one device or one
  backup, and against one stolen device, but not against that person.
- A key can be handed to an independent holder later only by moving the fund
  to a new script (a spend to the new 2-of-3 output for funds already
  received, and a release that changes `devFundScript` for future blocks).

Never generate holder keys on a shared or online machine, and never send a
private key to anyone, including this project's tooling or its assistants.

Procedure (for a key rotation or a new network)
-----------------------------------------------

1. **Choose holders.** Pick three independent keyholders. If possible, use
   different people, different jurisdictions and different hardware.
2. **Generate keys offline.** Each holder runs
   `contrib/devfund/devfund.py keygen -o key.json` on an air-gapped machine,
   backs the key up in two separate physical locations, and records the
   33-byte compressed public key (`pubkey` in the key file).
3. **Exchange public keys.** Each holder publishes their public key with a
   detached signature from a key already known publicly (PGP, or a signed
   message from a published address).
4. **Build the script.** Every holder independently runs
   `contrib/devfund/devfund.py script K1 K2 K3` and checks that all holders
   get the same `witness_script`, `script_pubkey` and `descriptor`.
5. **Test spend on regtest and testnet.**
   - Regtest: `apertured -regtest -devfundscript=<script_pubkey> -devfundendheight=1000`,
     mine, let the outputs mature, then spend two of them with
     `devfund.py create`, `sign` (two holders) and `finalize`.
     `test/functional/feature_devfund_multisig.py` runs exactly this.
   - Testnet: put the script in a testnet build and repeat one spend.
6. **Update chainparams.** Replace `consensus.devFundScript` for mainnet
   (and testnet, if it uses the same keys) with the `chainparams` line from
   step 4. Update `doc/devfund.md` and this document with the descriptor,
   without any private material.
7. **Publish.** Publish the descriptor, the three public keys and the
   holders' attestations in the release notes of the network release that
   carries the script.

Spending
--------

A spend is a JSON session file passed between holders, like a PSBT:

```
devfund.py create K1 K2 K3 --utxo=TXID:VOUT:SATS ... --pay=SCRIPTHEX:SATS ... --fee=SATS -o spend.json
devfund.py sign spend.json --privkey=<holder 1>     # on holder 1's offline machine
devfund.py sign spend.json --privkey=<holder 2>     # on holder 2's offline machine
devfund.py finalize spend.json                      # prints the transaction hex
aperture-cli sendrawtransaction <hex>
```

`devfund.py sign` derives the compressed public key from the private key and
refuses keys that are not in the session's fund. Fund outputs are coinbase
outputs and mature after 100 blocks. The Python secp256k1 code in the tool is
not constant-time: sign only on offline machines.

Spending policy
---------------

Spends need two of three signatures. Publish every spend with a short
justification. The fund's address is public, so anyone can audit it.
