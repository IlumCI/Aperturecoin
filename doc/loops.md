The student's loops
===================

Status: **implemented, 2026-12-17.** `num_loops` and `skip_loop_final_norm`
are `.apm` config fields; the forward (`IntModel::RunStack`), the trace (the
last pass's activation per op), the backward (the shared weights' gradients
summed), and the one-stage rule are in both implementations, with the looped
decoder's logits, trace and gradient hashes pinned in
`test_intprofile.py` and `src/test/modelprofile_tests.cpp`. The design below
is kept as written, because it is why each rule is what it is.

Nanbeige4.3-3B runs its stack twice over the same weights
(`num_loops: 2`), and the profile had no loop. This was the last architecture
gap for the student besides its tokenizer. It was written down before it was
built because it touches three things at once: the forward, the backward, and
the proof of work's op trace.

The model's semantics, from `modeling_nanbeige.py`
--------------------------------------------------

```
for loop in range(num_loops):
    for layer in layers:
        hidden = layer(hidden, position, loop)
    hidden = norm(hidden)          # the final norm, at the END of every loop
return hidden                      # the last loop's output
```

with `skip_loop_final_norm` moving that norm to after the last loop only
(false in this checkpoint). The layers share their weights between loops;
the KV cache is per (loop, layer), which matters for inference but not for
training.

Verified against `modeling_nanbeige.py` (2026-12-16, fetched from the
Nanbeige repository): the norm runs at the end of every loop when the flag is
false, and once after the last when it is true; the head then reads the last
loop's output with no further norm.

The profile mapping: the profile's decoder head normalizes the hidden state
before `lm_head` (`IntModel::Logits`), which is that final norm. So the
forward normalizes **between passes only, and only when
`skip_loop_final_norm` is false** - the head supplies the last one. For
`num_loops == 1` this is exactly today's model, norm included.

The profile field
-----------------

`num_loops` (u32, default 1) in the `.apm` config. The forward is the loop
above, with the chain's `norm` tensor between passes. `max_positions` and the
rope tables are unchanged: the position of a token is its position in the
sequence, not its loop.

The op trace, and why it still works
------------------------------------

The proof of work's trace is one entry per weight matmul, in op order, and
the panel is cut from an entry. A looped forward runs every op twice, so the
trace would have two entries per op - which the panel's reader refuses today,
and rightly, since it would be ambiguous which pass a ticket names.

The rule: **the trace keeps the last loop's activation for each op.** The
entry is overwritten as the loops run, so the trace stays one entry per op
and every ticket names one activation.

That is sound, not a shortcut: the activation of the second pass is computed
from the first pass's output, so an activation of the second pass being the
model's proves the first pass ran. A miner that skipped the first loop could
not produce the second loop's activations. The proof covers the whole
computation even though it names the last pass.

The backward
------------

The reverse of the loop is the loops in reverse, each with its layers in
reverse, and the norm's backward between passes. Nothing new: the profile
already has the layer backward and `RmsNormRowBwd`. The gradient of the
shared weights is the sum over the passes, which is the ordinary
accumulation of the raw gradients by name.

The stages
----------

A sharded model meets the loop badly: a stage is a layer range, and a looped
forward visits that range once per loop, so "the boundary after stage k"
happens twice per sequence. The boundary commitment would need a loop index
in the record, and the stage a height demands would have to say which pass.

The first release should therefore refuse to shard a looped model
(`nPowV3StageCount == 1` unless `num_loops == 1`), and the loop index in the
stage record is a follow-up. A 3B student runs on one worker anyway, and
saying so in the code beats a silent ambiguity.

Tests
-----

- A two-loop fixture with one layer: the looped forward equals the same layer
  applied twice with the norm between, and the trace has one entry per op.
- The backward: the weights' gradients equal the sum of the two passes'
  (checked against running the passes separately).
- A looped model with more than one stage is refused.
- The golden forward hash and the gradient hashes, in both implementations.
