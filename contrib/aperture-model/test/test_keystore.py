#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or http://www.opensource.org/licenses/mit-license.php.
"""The SDK's passphrase keystore (aperture_sdk.keystore).

Run: python3 test/test_keystore.py
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "aperture-sdk"))
from aperture_sdk import keystore  # noqa: E402

PASSPHRASE = "correct horse battery staple"


class KeystoreTest(unittest.TestCase):
    def test_round_trip(self):
        for data in (b"", b"a key", os.urandom(1000)):
            self.assertEqual(keystore.decrypt(keystore.encrypt(data, PASSPHRASE), PASSPHRASE), data)

    def test_the_envelope_is_json(self):
        envelope = keystore.encrypt(b"data", PASSPHRASE)
        self.assertEqual(json.loads(json.dumps(envelope)), envelope)
        self.assertTrue(keystore.is_envelope(envelope))
        self.assertFalse(keystore.is_envelope({"key": "00"}))

    def test_a_fresh_salt_each_time(self):
        self.assertNotEqual(keystore.encrypt(b"data", PASSPHRASE)["ciphertext"],
                            keystore.encrypt(b"data", PASSPHRASE)["ciphertext"])

    def test_a_wrong_passphrase_is_refused(self):
        envelope = keystore.encrypt(b"data", PASSPHRASE)
        with self.assertRaisesRegex(ValueError, "passphrase is wrong"):
            keystore.decrypt(envelope, "not the passphrase")

    def test_a_changed_envelope_is_refused(self):
        envelope = keystore.encrypt(b"data", PASSPHRASE)
        changed = dict(envelope, ciphertext=("00" if envelope["ciphertext"][:2] != "00" else "01") + envelope["ciphertext"][2:])
        with self.assertRaisesRegex(ValueError, "file was changed"):
            keystore.decrypt(changed, PASSPHRASE)
        changed = dict(envelope, mac="00" * 32)
        with self.assertRaisesRegex(ValueError, "file was changed"):
            keystore.decrypt(changed, PASSPHRASE)

    def test_a_weaker_kdf_is_not_honoured(self):
        envelope = keystore.encrypt(b"data", PASSPHRASE)
        with self.assertRaisesRegex(ValueError, "not the expected ones"):
            keystore.decrypt(dict(envelope, n=2), PASSPHRASE)


if __name__ == "__main__":
    unittest.main()
