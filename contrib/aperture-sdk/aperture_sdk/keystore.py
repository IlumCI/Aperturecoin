# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""A passphrase keystore for the SDK's key files.

The swap file holds a private key and (sometimes) a secret, so a backup of
it is a wallet: encrypting it at rest means one lost file is not one lost
swap. The construction composes the standard library's good primitives
conservatively:

- scrypt derives a 64-byte master key from the passphrase and a random salt
  (N=2^15, r=8, p=1 - about 32 MiB, a fraction of a second);
- the first half keys a SHA-256 counter-mode keystream for the ciphertext;
- the second half keys an HMAC-SHA256 over the salt and the ciphertext
  (encrypt-then-MAC), checked in constant time.

The parameters are in the envelope and must be exactly the ones above: a
file asking for a weaker KDF is refused rather than honoured, so the cost
cannot be downgraded. This is not an audited keystore, and a passphrase is
not a hardware wallet - for real money the key belongs in a signer that never
touches the disk.
"""

import hashlib
import hmac
import os

#: scrypt's cost parameters, and the size of the master key they derive.
SCRYPT_N = 2**15
SCRYPT_R = 8
SCRYPT_P = 1
SALT_SIZE = 16
KEY_SIZE = 64


def _keys(passphrase, salt):
    # maxmem: OpenSSL's default limit is below what N=2^15, r=8 needs.
    master = hashlib.scrypt(bytes(passphrase, "utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                            p=SCRYPT_P, dklen=KEY_SIZE, maxmem=64 * 1024 * 1024)
    return master[:32], master[32:]


def _keystream(key, length):
    out = bytearray()
    counter = 0
    while len(out) < length:
        out += hashlib.sha256(key + counter.to_bytes(8, "little")).digest()
        counter += 1
    return bytes(out[:length])


def _xor(data, keystream):
    return bytes(a ^ b for a, b in zip(data, keystream))


def _mac(mac_key, salt, ciphertext):
    return hmac.new(mac_key, salt + ciphertext, hashlib.sha256).digest()


def encrypt(data, passphrase):
    """The envelope for data: a JSON object with the parameters, the ciphertext and the tag."""
    data = bytes(data)
    salt = os.urandom(SALT_SIZE)
    enc_key, mac_key = _keys(passphrase, salt)
    ciphertext = _xor(data, _keystream(enc_key, len(data)))
    return {"kdf": "scrypt", "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P,
            "salt": salt.hex(), "ciphertext": ciphertext.hex(),
            "mac": _mac(mac_key, salt, ciphertext).hex()}


def is_envelope(value):
    return isinstance(value, dict) and "kdf" in value


def decrypt(envelope, passphrase):
    """The plaintext. Raises ValueError if the passphrase is wrong or the envelope changed."""
    if not is_envelope(envelope):
        raise ValueError("not a keystore envelope")
    if envelope.get("kdf") != "scrypt":
        raise ValueError("unknown kdf: %r" % (envelope.get("kdf"),))
    if (envelope.get("n"), envelope.get("r"), envelope.get("p")) != (SCRYPT_N, SCRYPT_R, SCRYPT_P):
        raise ValueError("the keystore's kdf parameters are not the expected ones")
    salt = bytes.fromhex(envelope["salt"])
    ciphertext = bytes.fromhex(envelope["ciphertext"])
    enc_key, mac_key = _keys(passphrase, salt)
    if not hmac.compare_digest(_mac(mac_key, salt, ciphertext), bytes.fromhex(envelope["mac"])):
        raise ValueError("the passphrase is wrong, or the file was changed")
    return _xor(ciphertext, _keystream(enc_key, len(ciphertext)))
