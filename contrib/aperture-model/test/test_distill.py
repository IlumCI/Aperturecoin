#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or https://opensource.org/license/mit/.
"""The epoch builder, end to end, over the tiny models.

The real epoch is built from a real teacher and a real prompt set, which this
test does not have. What it checks is the machinery: that the corpus's root is
the one the C++ computes, that the teacher's continuation is deterministic,
that the round's loop moves the student's weights and writes a model the
loader reads back, and that the epoch's parameters name both files' roots.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from aperture_model import apm, round as R  # noqa: E402
from aperture_model.qwen3 import IntModel, tiny_decoder_model  # noqa: E402
from distill import sign_test_p, verdict_of  # noqa: E402


def run(*argv):
    """Run distill.py and return its output; fail with its stderr if it fails."""
    out = subprocess.run([sys.executable, os.path.join(HERE, "..", "distill.py")] + list(argv),
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise AssertionError("distill.py %s failed:\n%s" % (" ".join(argv), out.stderr))
    return out.stdout


class DistillTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = cls.dir.name
        cls.teacher = os.path.join(d, "teacher.apm")
        tiny_decoder_model(cls.teacher)
        cls.prompts = os.path.join(d, "prompts.txt")
        with open(cls.prompts, "w") as f:
            f.write("# a comment, which is skipped\n")
            f.write("The chain trains\n")
            f.write("\n")
            f.write("A round is\n")

    def test_corpus_root_matches_the_node(self):
        # The corpus's Merkle root is a consensus value: the node's built-in
        # fixture is a08e92ca..., and this implementation has to reach it.
        self.assertEqual(R.corpus_root(R.tiny_corpus()).hex(),
                         "a08e92ca61d8e87caa408572908a859e6afeed9593d6dd8ab3a3914a74b4336c")

    def test_corpus_roundtrip_and_proof(self):
        seqs = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
        enc = R.corpus_encode(seqs)
        self.assertEqual(R.corpus_decode(enc), seqs)
        root = R.corpus_root(seqs)
        # A proof of the right length reproduces the root, and the wrong
        # sequence does not.
        proof = R.corpus_proof(seqs, 2)
        # Rebuild the level by hand: the leaf, then each sibling.
        def leaf(seq):
            data = bytearray(R.CORPUS_LEAF_TAG)
            data += len(seq).to_bytes(4, "little")
            for tid in seq:
                data += tid.to_bytes(4, "little")
            return apm.blake3_bytes(bytes(data))
        node = lambda a, b: apm.blake3_bytes(R.CORPUS_NODE_TAG, a, b)  # noqa: E731
        h = leaf(seqs[2])
        pos = 2
        for sib in proof:
            h = node(h, sib) if pos % 2 == 0 else node(sib, h)
            pos //= 2
        self.assertEqual(h, root)
        h_bad = leaf(seqs[1])
        pos = 2
        for sib in proof:
            h_bad = node(h_bad, sib) if pos % 2 == 0 else node(sib, h_bad)
            pos //= 2
        self.assertNotEqual(h_bad, root)

    def test_greedy_is_deterministic(self):
        model = IntModel(self.teacher)
        ids = list(b"repeat")
        a = run("corpus", "--teacher", self.teacher, "--prompts", self.prompts,
                "--out", os.path.join(self.dir.name, "a.bin"), "--max-new", "8")
        b = run("corpus", "--teacher", self.teacher, "--prompts", self.prompts,
                "--out", os.path.join(self.dir.name, "b.bin"), "--max-new", "8")
        with open(os.path.join(self.dir.name, "a.bin"), "rb") as f:
            first = f.read()
        with open(os.path.join(self.dir.name, "b.bin"), "rb") as f:
            second = f.read()
        self.assertEqual(first, second)
        # The corpus the teacher produced is the prompt plus a continuation,
        # and each sequence starts with its prompt's bytes.
        seqs = R.corpus_decode(first)
        self.assertEqual(len(seqs), 2)
        self.assertEqual(seqs[0][:len(b"The chain trains")], list(b"The chain trains"))
        self.assertGreater(len(seqs[0]), len(b"The chain trains"))
        # And the printed root is the root of what was written.
        self.assertIn(R.corpus_root(seqs).hex(), a)

    def test_a_served_teacher(self):
        """The corpus from an OpenAI-compatible endpoint, not an .apm model."""
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append((self.path, body["model"], body["messages"][0]["content"]))
                text = "ls -la\n" + body["messages"][0]["content"][:4]
                answer = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            out = os.path.join(self.dir.name, "served.bin")
            run("corpus", "--teacher-url", "http://127.0.0.1:%d/v1" % server.server_address[1],
                "--teacher-model", "felixitas", "--prompts", self.prompts, "--out", out, "--max-new", "8")
            self.assertIn("/v1/chat/completions", seen[0][0])
            self.assertEqual(seen[0][1], "felixitas")
            with open(out, "rb") as f:
                seqs = R.corpus_decode(f.read())
            # Each sequence is its prompt followed by the teacher's text.
            self.assertEqual(seqs[0][:len(b"The chain trains")], list(b"The chain trains"))
            self.assertGreater(len(seqs[0]), len(b"The chain trains"))
        finally:
            server.shutdown()
            server.server_close()

    def test_sampled_is_seeded(self):
        runs = []
        for name in ("a", "b"):
            out = run("corpus", "--teacher", self.teacher, "--prompts", self.prompts,
                      "--out", os.path.join(self.dir.name, name + ".bin"),
                      "--max-new", "8", "--temperature", "65536", "--top-k", "8", "--seed", "7")
            with open(os.path.join(self.dir.name, name + ".bin"), "rb") as f:
                runs.append(f.read())
        self.assertEqual(runs[0], runs[1])

    def test_student_trains_and_reloads(self):
        d = self.dir.name
        corpus = os.path.join(d, "corpus.bin")
        run("corpus", "--teacher", self.teacher, "--prompts", self.prompts, "--out", corpus, "--max-new", "4")
        with open(corpus, "rb") as f:
            sequences = R.corpus_decode(f.read())

        incumbent = os.path.join(d, "incumbent.apm")
        tiny_decoder_model(incumbent)
        student = os.path.join(d, "student.apm")
        out = run("student", "--incumbent", incumbent, "--corpus", corpus, "--out", student)
        self.assertIn("weights root", out)

        # The student is a different set of weights from the incumbent: a
        # round that changed nothing would not be a round.
        self.assertNotEqual(apm.blake3_file(student), apm.blake3_file(incumbent))
        # And it loads, and runs.
        model = IntModel(student)
        self.assertGreater(len(model.logits(sequences[0][:4])), 0)
        # The printed root is the file's root.
        self.assertIn(apm.blake3_file(student), out)

    def test_epoch_names_both_roots(self):
        d = self.dir.name
        corpus = os.path.join(d, "corpus2.bin")
        run("corpus", "--teacher", self.teacher, "--prompts", self.prompts, "--out", corpus, "--max-new", "4")
        student = os.path.join(d, "student2.apm")
        tiny_decoder_model(student)
        out = run("epoch", "--corpus", corpus, "--student", student, "--batch-size", "2",
                  "--seed", "00" * 32)
        with open(corpus, "rb") as f:
            sequences = R.corpus_decode(f.read())
        self.assertIn('consensus.powV3CorpusRoot = "%s";' % R.corpus_root(sequences).hex(), out)
        self.assertIn("consensus.powV3CorpusLen = %d;" % len(sequences), out)
        self.assertIn('consensus.powV3WeightsRoot = "%s";' % apm.blake3_file(student), out)
        self.assertIn('consensus.powV3Seed = "%s";' % ("00" * 32), out)
        self.assertIn("consensus.powV3BatchSize = 2;", out)

    def test_the_sign_test(self):
        # Six wins out of six is decisive at the 5% margin; five is not.
        self.assertAlmostEqual(sign_test_p(6, 0), 2 / 64)
        self.assertAlmostEqual(sign_test_p(5, 0), 2 / 32)
        self.assertAlmostEqual(sign_test_p(4, 1), 2 * 6 / 32)
        self.assertEqual(sign_test_p(0, 0), 1.0)
        self.assertEqual(verdict_of(6, 0, sign_test_p(6, 0), 0.05), "KEEP")
        self.assertEqual(verdict_of(0, 6, sign_test_p(0, 6), 0.05), "DISCARD")
        self.assertEqual(verdict_of(5, 0, sign_test_p(5, 0), 0.05), "AMBIGUOUS")
        self.assertEqual(verdict_of(3, 3, sign_test_p(3, 3), 0.05), "AMBIGUOUS")

    def test_plan_writes_a_receipt_per_plan(self):
        d = self.dir.name
        train = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
        held = [[2, 3, 4], [5, 6, 7], [8, 9, 10], [11, 12, 13]]
        train_path = os.path.join(d, "train.bin")
        held_path = os.path.join(d, "held.bin")
        with open(train_path, "wb") as f:
            f.write(R.corpus_encode(train))
        with open(held_path, "wb") as f:
            f.write(R.corpus_encode(held))
        incumbent = os.path.join(d, "incumbent_plan.apm")
        tiny_decoder_model(incumbent)
        plans = os.path.join(d, "plans.json")
        with open(plans, "w") as f:
            json.dump([{"lr": 4096, "repetitions": 1}, {"lr": 1024, "repetitions": 1}], f)
        ledger = os.path.join(d, "ledger.jsonl")
        run("plan", "--incumbent", incumbent, "--corpus", train_path, "--heldout", held_path,
            "--plans", plans, "--ledger", ledger, "--outdir", os.path.join(d, "candidates"))

        with open(ledger) as f:
            receipts = [json.loads(line) for line in f]
        self.assertEqual(len(receipts), 2)
        for r in receipts:
            self.assertIn(r["verdict"], ("KEEP", "DISCARD", "AMBIGUOUS"))
            # The receipt binds the verdict to what it was computed from.
            self.assertEqual(r["corpus_root"], R.corpus_root(train).hex())
            self.assertEqual(r["heldout_root"], R.corpus_root(held).hex())
            self.assertEqual(r["heldout_n"], len(held))
            self.assertEqual(r["incumbent_root"], apm.blake3_file(incumbent))
            self.assertGreater(len(r["candidate_root"]), 0)
            self.assertEqual(r["wins"] + r["losses"] + r["ties"], len(held))


if __name__ == "__main__":
    unittest.main()
