This folder contains lint scripts.

check-doc.py
============
Check for missing documentation of command line options.

commit-script-check.sh
======================
Verification of [scripted diffs](/doc/developer-notes.md#scripted-diffs).
Scripted diffs are only assumed to run on the latest LTS release of Ubuntu. Running them on other operating systems
might require installing GNU tools, such as GNU sed.

git-subtree-check.sh
====================
Run this script from the root of the repository to verify that a subtree matches the contents of
the commit it claims to have been updated to.

To use, make sure that you have fetched the upstream repository branch in which the subtree is
maintained:
* for `src/secp256k1`: https://github.com/bitcoin-core/secp256k1.git (branch master)
* for `src/leveldb`: https://github.com/bitcoin-core/leveldb.git (branch bitcoin-fork)
* for `src/univalue`: https://github.com/bitcoin-core/univalue.git (branch master)
* for `src/crypto/ctaes`: https://github.com/bitcoin-core/ctaes.git (branch master)
* for `src/crc32c`: https://github.com/google/crc32c.git (branch master)

To do so, add the upstream repository as remote:

```
git remote add --fetch secp256k1 https://github.com/bitcoin-core/secp256k1.git
```

Usage: `git-subtree-check.sh DIR (COMMIT)`

`COMMIT` may be omitted, in which case `HEAD` is used.

lint-all.sh
===========
Calls other scripts with the `lint-` prefix.

lint-profile.sh
==============
Checks the consensus-critical integer profile for the mistakes the compiler
cannot catch on its own: a floating-point value in the arithmetic, and a shift
of 63 bits or more.

The profile is the arithmetic every node, miner and GPU kernel has to agree on
bit for bit, so a mistake in it is a consensus split rather than a wrong
answer on one machine. A float is the dangerous case, because the C++ and the
Python reference agree on their golden vectors today only because they happen
to use the same libm - a coincidence with an expiry date, and
`doc/pouw-v3.md` requires no floating point in the round. The diagnostic says
so, because a check that only says "error" makes the reader work out the
intent from scratch.
