Release signing
================

ApertureCoin release binaries are signed with the project's release key.
The signature covers `SHA256SUMS`, which covers every artifact, so one
signature is enough to check a whole release.

The key
-------

| | |
|---|---|
| Fingerprint | `D55B 36EA 18B5 8C04 70B1  134A 9F6C FEB8 99DB 391C` |
| User ID | IlumCI ApertureCoin release signing key `<ilumbackup@gmail.com>` |
| Algorithm | Ed25519, sign only |
| Created | 2026-12-21 |
| Expires | never |
| Public key | `contrib/keys/aperture-release-signing-key.asc` |

The key was **not protected by a passphrase** as generated. On 2026-12-22
it was set to a passphrase and the encrypted secret key backed up outside
the repository (see "Backup" below). Keep the secret key on removable media
rather than in this keyring.

Backup
------

The backup lives at `~/aperture-release-key-backup/` on the build machine,
mode 700, files mode 600:

- `aperture-release-signing-key.SECRET.asc` - passphrase-protected secret key
- `aperture-release-signing-key.pub.asc` - public key
- `aperture-release-signing-key.rev` - revocation certificate
- `PASSPHRASE.txt` - the key passphrase (move it to a password manager and
  delete this file once it is stored; never keep it with the backup)

Restore into a fresh keyring and sign:

    export GNUPGHOME=/path/to/scratch-keyring
    gpg --import aperture-release-signing-key.SECRET.asc
    gpg --list-secret-keys --keyid-format LONG   # must show D55B36EA...
    echo data | gpg --local-user D55B36EA18B58C0470B1134A9F6CFEB899DB391C \
        --armor --detach-sign > data.asc

If the key is compromised, publish the revocation certificate: `gpg
--import aperture-release-signing-key.rev`, then `gpg --export` the revoked
key and distribute it. Losing the revocation certificate means a compromised
key cannot be withdrawn.

The public key in `contrib/keys/aperture-release-signing-key.asc` is the
same key as the backup's `.pub.asc`.

The release tag
---------------

The first mainnet release is tagged `v1.0.0.0`, a GPG-signed annotated tag
on the release commit. Verify it with:

    git tag -v v1.0.0.0

The signature is from the same release key as above
(`D55B36EA18B58C0470B1134A9F6CFEB899DB391C`). The signed binary was rebuilt
from that tagged commit; `release-artifacts/BUILD-INFO.txt` records the tag
and commit.

Signing a release
-----------------

From the directory holding the artifacts:

    sha256sum *.tar.gz BUILD-INFO.txt > SHA256SUMS
    gpg --detach-sign --armor SHA256SUMS

This writes `SHA256SUMS.asc` beside the checksums. Publish the artifacts,
`SHA256SUMS` and `SHA256SUMS.asc` together.

Verifying a release
-------------------

    gpg --import aperture-release-signing-key.asc
    gpg --verify SHA256SUMS.asc SHA256SUMS
    sha256sum -c SHA256SUMS

The fingerprint printed by `gpg --verify` must match the one above. Check it
against a second source (this file, or the website) rather than against the
same download.

What was built for the first mainnet release
-------------------------------------------

`release-artifacts/` holds `aperturecoin-1.0.0.0-x86_64-linux-gnu.tar.gz`,
its `SHA256SUMS` (covering the tarball and `BUILD-INFO.txt`) and
`SHA256SUMS.asc`, plus `BUILD-INFO.txt` with the commit and build host. The
tarball was built from tag `v1.0.0.0` (commit `90c10bff0`) in a Debian 12
(bookworm) x86_64 container. `bin/*` are relocatable launchers; they invoke
the stripped binaries in `libexec/*` through the bundled ELF loader and
libraries in `lib/` (glibc 2.36, libstdc++, Boost 1.74, Berkeley DB 5.3,
libevent 2.1, SQLite, NSS modules), so it does not depend on the host's
Boost, OpenSSL or glibc versions. It was smoke-tested (including a regtest
daemon start and RPC call) on Debian 12 slim, Ubuntu 22.04, Ubuntu 24.04 and
Fedora 40.

Tarball SHA-256:
`c3ff4d1bd931bcfd2fe8cb42d9292215306fde3f166664e467fa63f0f93d3a1e`.

It is a single-builder build, not the Guix reproducible build that
`doc/release-process.md` describes: until at least two independent builders
publish matching checksums in `IlumCI/aperture-guix.sigs`, this signature
proves who built it, not that the binary matches the source.
