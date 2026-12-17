#!/usr/bin/env python3
# Copyright (c) 2026 The ApertureCoin developers
# Distributed under the MIT software license, see the accompanying
# file COPYING or https://opensource.org/license/mit/.
"""Build an epoch's assets: the corpus, the student, and the chain's parameters.

The proof of work is the training, and the training needs an epoch: a corpus
to train on and a student to train (doc/pouw-v3.md). This tool produces all
three pieces from a teacher model and a prompt set, in the order
doc/distillation.md gives:

  1. corpus   the teacher's outputs on the prompts, as token sequences,
              encoded canonically and committed by their Merkle root;
  2. student  the incumbent trained over that corpus by the round's own loop,
              saved as an .apm file;
  3. epoch    the chain parameters that pin both: the corpus's root and
              length, the student's weights root, the batch size, the seed
              and the optimizer's constants.

A fourth command is the autoresearch loop itself:

    python3 distill.py plan --incumbent S0.apm --corpus corpus.bin \
        --heldout heldout.bin --plans plans.json --ledger ledger.jsonl

`plan` runs each candidate plan (a set of knobs) as a round, scores the result on
a held-out set it never trained on, and decides KEEP / DISCARD / AMBIGUOUS with
an exact paired sign test - the same discipline as the off-chain loop in
`micromax/tools/ar` (`program.schema.json`'s typed knobs, the metric-bound
receipt, `promote.py`'s sign test), applied to the chain's own metric. A KEEP
becomes the next incumbent, so the loop compounds; an AMBIGUOUS is never
promoted. The ledger is append-only and each line is a receipt binding the
verdict to the corpus, the held-out set and both models' roots.

The three are one command each, and each prints what the next one needs:

    python3 distill.py corpus  --teacher T.apm --prompts prompts.txt --out corpus.bin
    python3 distill.py student --incumbent S0.apm --corpus corpus.bin --out S1.apm
    python3 distill.py epoch   --corpus corpus.bin --student S1.apm --batch-size 8

The teacher is any model in the integer decoder profile, and the decoding is
either greedy (the default, fully deterministic) or seeded sampling. The
corpus is committed by hash rather than regenerated and compared, because a
teacher's own non-determinism (batching, kernels) is not in the chain's hands.

The student's training is the Python reference round, which is exact but
slow; the node's `replayround` RPC runs the same loop in C++ when speed
matters. Both reach the same weights, and that equality is a test.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aperture_model import apm  # noqa: E402
from aperture_model import round as roundmod  # noqa: E402
from aperture_model.qwen3 import IntModel  # noqa: E402

ONE = 1 << 16


def read_prompts(path):
    """One prompt per line. Blank lines and lines starting with '#' are skipped."""
    prompts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            prompts.append(line)
    return prompts


def generate(model, ids, max_new, temperature=0, top_k=0, rng=None):
    """Continue a token sequence deterministically.

    Greedy when temperature is 0: the token with the largest logit, ties
    broken by the smaller index (the profile's decode). Otherwise the logits
    are divided by the temperature and sampled, after a top-k cut, from the
    seeded generator - which is reproducible on one machine, and is why the
    corpus is committed by hash rather than regenerated.
    """
    ids = list(ids)
    eos = model.c.get("eos_token_id")
    max_positions = model.c["max_positions"]
    out = []
    for _ in range(max_new):
        if len(ids) >= max_positions:
            break
        logits = model.logits(ids)
        if temperature <= 0:
            nxt = int(np.argmax(logits))
        else:
            z = logits.astype(np.float64) / (temperature / ONE)
            if top_k > 0 and top_k < len(z):
                cut = np.sort(z)[-top_k]
                z = np.where(z >= cut, z, -np.inf)
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            nxt = int(rng.choice(len(p), p=p))
        ids.append(nxt)
        out.append(nxt)
        if eos is not None and nxt == eos:
            break
    return out


def http_chat(url, model, prompt, max_new, temperature, api_key=None):
    """The teacher's continuation from an OpenAI-compatible endpoint.

    The teacher does not have to be in the chain's profile - only its text
    does - and a served model (llama.cpp, vLLM, the Felixitas gateway) is
    reachable this way. The decoding parameters are the caller's, and the
    corpus is committed by hash rather than regenerated, so the server's own
    non-determinism is not a consensus concern.
    """
    import urllib.request
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_new, "temperature": temperature / 65536 if temperature else 0}
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", "Bearer " + api_key)
    with urllib.request.urlopen(request, timeout=600) as response:
        answer = json.loads(response.read())
    message = answer["choices"][0]["message"]
    # A reasoning teacher writes its trace before its answer: both are its
    # output, so both are the corpus's text, in the order it produced them.
    reasoning = message.get("reasoning_content") or ""
    content = message.get("content") or ""
    return (reasoning + "\n\n" if reasoning else "") + content


def cmd_corpus(args):
    prompts = read_prompts(args.prompts)
    if not prompts:
        sys.exit("the prompt file has no prompts")
    # The corpus's ids index the student's embedding, so they are the
    # student's tokenizer's. Without one it is UTF-8 bytes, which is the
    # byte-tokenizer model's space.
    tokenizer = None
    if args.tokenizer_json:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(args.tokenizer_json)

    def ids_of(text):
        if tokenizer is not None:
            return tokenizer.encode(text).ids
        return list(text.encode())

    sequences = []
    if args.teacher_url:
        # A served teacher: it only has to produce text, so it may be any
        # model behind an OpenAI-compatible endpoint.
        for prompt in prompts:
            text = http_chat(args.teacher_url, args.teacher_model, prompt, args.max_new, args.temperature, args.api_key)
            seq = ids_of(prompt + text)
            if len(seq) >= 2:
                sequences.append(seq)
    else:
        model = IntModel(args.teacher)
        rng = np.random.default_rng(args.seed)
        for prompt in prompts:
            ids = ids_of(prompt)
            if len(ids) >= model.c["max_positions"]:
                print("skipping a prompt of %d tokens: it does not fit" % len(ids), file=sys.stderr)
                continue
            cont = generate(model, ids, args.max_new, args.temperature, args.top_k, rng)
            seq = ids + cont
            if len(seq) < 2:
                continue
            sequences.append(seq)
    if not sequences:
        sys.exit("no prompt produced a trainable sequence")
    root = roundmod.corpus_root(sequences)
    with open(args.out, "wb") as f:
        f.write(roundmod.corpus_encode(sequences))
    lens = [len(s) for s in sequences]
    print("corpus: %d sequences, %d-%d tokens, root %s" % (len(sequences), min(lens), max(lens), root.hex()))
    print("written to %s" % args.out)


def cmd_student(args):
    with open(args.corpus, "rb") as f:
        sequences = roundmod.corpus_decode(f.read())
    model = IntModel(args.incumbent)
    roundmod.run_round(model, sequences, args.lr, args.beta1, args.beta2, args.eps, args.repetitions)
    tensors = [(name, arr) for name, arr in model.t.items()]
    root, mid = apm.write(args.out, model.c, tensors)
    print("student: %d matrices trained over %d sequences x %d repetitions"
          % (len(roundmod.matrices(model)), len(sequences), args.repetitions))
    print("weights root %s" % root)
    print("model id     %s" % mid)
    print("written to %s" % args.out)


def cmd_epoch(args):
    with open(args.corpus, "rb") as f:
        sequences = roundmod.corpus_decode(f.read())
    root = roundmod.corpus_root(sequences)
    weights = apm.blake3_file(args.student)
    seed = args.seed if args.seed else os.urandom(32).hex()
    if len(seed) != 64 or any(c not in "0123456789abcdef" for c in seed.lower()):
        sys.exit("the seed has to be 32 bytes of hex")
    if args.batch_size < 1 or args.batch_size > len(sequences):
        sys.exit("the batch size has to be between 1 and the corpus's %d sequences" % len(sequences))
    print("        // The epoch: corpus %s (%d sequences), student %s"
          % (root.hex(), len(sequences), weights))
    print("        consensus.nPowV3Height = 1;")
    print("        consensus.nPowV3Rank = %d;" % args.rank)
    print('        consensus.powV3CorpusRoot = "%s";' % root.hex())
    print("        consensus.powV3CorpusLen = %d;" % len(sequences))
    print('        consensus.powV3WeightsRoot = "%s";' % weights)
    print("        consensus.powV3BatchSize = %d;" % args.batch_size)
    print('        consensus.powV3Seed = "%s";' % seed)
    print("        consensus.powV3LrQ16 = %d;" % args.lr)
    print("        consensus.powV3Beta1Q16 = %d;" % args.beta1)
    print("        consensus.powV3Beta2Q16 = %d;" % args.beta2)
    print("        consensus.powV3EpsQ16 = %d;" % args.eps)
    print()
    print("# The epoch's corpus file for -powv3corpus: %s" % os.path.abspath(args.corpus))
    print("# The epoch's student file for -powv3model: %s" % os.path.abspath(args.student))


def sequence_nll(model, ids):
    """The sequence's negative log-likelihood, in nats.

    The profile's `logits(ids[:t+1])` is the model's distribution at position
    t - the causal mask means a prefix's logits do not depend on what follows -
    so the sum over the prefixes is the sequence's exact NLL under the model.
    It is O(n^2) forward passes, which is the price of not having a
    per-position head; the logits themselves are the profile's exact integers.
    """
    total = 0.0
    for t in range(len(ids) - 1):
        z = model.logits(ids[:t + 1]).astype(np.float64) / ONE
        mx = z.max()
        lse = mx + math.log(np.exp(z - mx).sum())
        total += lse - z[ids[t + 1]]
    return total


def bits_per_byte(model, ids):
    """The sequence's bits per byte: the NLL over the predicted bytes.

    The tokenizer is the byte tokenizer, so a token is a byte and the count of
    predicted tokens is the count of bytes. The metric is continuous, which is
    what lets the sign test have resolution.
    """
    if len(ids) < 2:
        return 0.0
    return sequence_nll(model, ids) / math.log(2) / (len(ids) - 1)


def sign_test_p(wins, losses):
    """The two-sided exact binomial p-value of `wins` against `losses`.

    Ties are dropped, as in the paired sign test: an experiment that changed
    nothing on a sequence carries no information about the change.
    """
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def verdict_of(wins, losses, p, margin):
    """KEEP, DISCARD, or AMBIGUOUS - and ambiguity is never a promotion.

    A candidate is kept only if it won more sequences than it lost, the sign
    test is decisive, and it won by at least one sequence. The last rule is
    the one that stops a coin flip with a small p-value from being promoted.
    """
    if p > margin or wins == losses:
        return "AMBIGUOUS"
    return "KEEP" if wins > losses else "DISCARD"


def cmd_plan(args):
    with open(args.corpus, "rb") as f:
        train = roundmod.corpus_decode(f.read())
    with open(args.heldout, "rb") as f:
        heldout = roundmod.corpus_decode(f.read())
    if not heldout:
        sys.exit("the held-out set is empty")
    with open(args.plans, encoding="utf-8") as f:
        plans = json.load(f)
    if not isinstance(plans, list) or not plans:
        sys.exit("the plans file has to be a non-empty JSON list of knob objects")

    incumbent_path = args.incumbent
    incumbent = IntModel(incumbent_path)
    # The held-out scores are the baseline the candidate is paired against:
    # the same sequences, scored by the same code, before and after.
    base = [bits_per_byte(incumbent, seq) for seq in heldout]
    base_mean = sum(base) / len(base)
    ledger = open(args.ledger, "a", encoding="utf-8") if args.ledger else None
    kept = 0
    for plan in plans:
        knobs = {"lr": args.lr, "beta1": args.beta1, "beta2": args.beta2, "eps": args.eps,
                 "repetitions": args.repetitions}
        knobs.update(plan)
        model = IntModel(incumbent_path)
        roundmod.run_round(model, train, knobs["lr"], knobs["beta1"], knobs["beta2"], knobs["eps"],
                           knobs["repetitions"])
        scores = [bits_per_byte(model, seq) for seq in heldout]
        wins = sum(1 for a, b in zip(scores, base) if a < b)
        losses = sum(1 for a, b in zip(scores, base) if a > b)
        p = sign_test_p(wins, losses)
        verdict = verdict_of(wins, losses, p, args.margin)
        mean = sum(scores) / len(scores)

        # The receipt: bind the verdict to the data and the weights it was
        # computed from, so a later reader can tell what would have had to
        # change for the number to be fake.
        candidate_path = os.path.join(args.outdir, "candidate-%d.apm" % kept) if args.outdir else ""
        if candidate_path:
            os.makedirs(args.outdir, exist_ok=True)
            root, mid = apm.write(candidate_path, model.c, [(n, a) for n, a in model.t.items()])
        else:
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".apm")
            os.close(fd)
            root, mid = apm.write(tmp, model.c, [(n, a) for n, a in model.t.items()])
            os.unlink(tmp)
        receipt = {
            "ts": time.time(),
            "plan": knobs,
            "corpus_root": roundmod.corpus_root(train).hex(),
            "heldout_root": roundmod.corpus_root(heldout).hex(),
            "heldout_n": len(heldout),
            "incumbent_root": apm.blake3_file(incumbent_path),
            "candidate_root": root,
            "candidate_model_id": mid,
            "bpb_incumbent": round(base_mean, 6),
            "bpb_candidate": round(mean, 6),
            "wins": wins, "losses": losses, "ties": len(base) - wins - losses,
            "sign_test_p": round(p, 6),
            "margin": args.margin,
            "verdict": verdict,
        }
        line = json.dumps(receipt, sort_keys=True)
        if ledger:
            ledger.write(line + "\n")
            ledger.flush()
        print("%s  bpb %.6f -> %.6f  (%d won, %d lost, p=%.4f)  %s"
              % (verdict, base_mean, mean, wins, losses, p, json.dumps(plan, sort_keys=True)))
        if verdict == "KEEP":
            kept += 1
            if candidate_path:
                incumbent_path = candidate_path
            incumbent = model
            base = scores
            base_mean = mean
    if ledger:
        ledger.close()
    print("%d plan(s) kept of %d" % (kept, len(plans)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("corpus", help="the teacher's outputs on the prompts, as a committed corpus")
    c.add_argument("--teacher", default="", help="the teacher model (.apm)")
    c.add_argument("--teacher-url", default="",
                   help="an OpenAI-compatible endpoint instead (e.g. http://127.0.0.1:8090/v1 for the Felixitas gateway)")
    c.add_argument("--teacher-model", default="felixitas", help="the served model's name")
    c.add_argument("--api-key", default="", help="the endpoint's bearer token, if it wants one")
    c.add_argument("--prompts", required=True, help="one prompt per line")
    c.add_argument("--tokenizer-json", default="", help="the student's tokenizer.json (default: UTF-8 bytes)")
    c.add_argument("--out", required=True, help="the corpus file, in its canonical encoding")
    c.add_argument("--max-new", type=int, default=32, help="the most tokens to generate per prompt")
    c.add_argument("--temperature", type=int, default=0, help="Q16 sampling temperature (0 = greedy)")
    c.add_argument("--top-k", type=int, default=0, help="keep the k most likely tokens (0 = all)")
    c.add_argument("--seed", type=int, default=1, help="the sampling generator's seed")
    c.set_defaults(fn=cmd_corpus)

    s = sub.add_parser("student", help="train the incumbent over the corpus by the round's loop")
    s.add_argument("--incumbent", required=True, help="the model a round starts from (.apm)")
    s.add_argument("--corpus", required=True, help="the corpus file")
    s.add_argument("--out", required=True, help="the trained student (.apm)")
    for name, default in (("lr", 4096), ("beta1", 58982), ("beta2", 58982), ("eps", 1)):
        s.add_argument("--" + name, type=int, default=default, help="Q16, the optimizer's constant")
    s.add_argument("--repetitions", type=int, default=1, help="passes over the corpus")
    s.set_defaults(fn=cmd_student)

    e = sub.add_parser("epoch", help="the chain parameters that pin the epoch")
    e.add_argument("--corpus", required=True, help="the corpus file")
    e.add_argument("--student", required=True, help="the student (.apm)")
    e.add_argument("--batch-size", type=int, required=True, help="sequences per block")
    e.add_argument("--rank", type=int, default=32, help="the ticket rank")
    e.add_argument("--seed", default="", help="32 bytes of hex (default: a fresh random one)")
    for name, default in (("lr", 4096), ("beta1", 58982), ("beta2", 58982), ("eps", 1)):
        e.add_argument("--" + name, type=int, default=default, help="Q16, the optimizer's constant")
    e.set_defaults(fn=cmd_epoch)

    p = sub.add_parser("plan", help="run candidate plans and keep what the sign test promotes")
    p.add_argument("--incumbent", required=True, help="the model the plans start from (.apm)")
    p.add_argument("--corpus", required=True, help="the corpus the plans train on")
    p.add_argument("--heldout", required=True, help="the held-out corpus the plans are scored on")
    p.add_argument("--plans", required=True, help="a JSON list of knob objects, e.g. [{\"lr\": 4096}]")
    p.add_argument("--ledger", default="", help="append the receipts here (JSONL)")
    p.add_argument("--outdir", default="", help="write each candidate .apm here (default: only its root is computed)")
    p.add_argument("--margin", type=float, default=0.05, help="the sign test's significance margin")
    for name, default in (("lr", 4096), ("beta1", 58982), ("beta2", 58982), ("eps", 1)):
        p.add_argument("--" + name, type=int, default=default, help="Q16, the optimizer's constant")
    p.add_argument("--repetitions", type=int, default=1, help="passes over the corpus")
    p.set_defaults(fn=cmd_plan)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
