# Development tools

Not part of the build. Kept because it found a real defect.

`leaf_sim.py` simulates the stack of the compute market's order leaves, with
this tree's `OP_SIZE` semantics. It is what found that the price was
consumed by the comparisons, so the leaves left the wrong number of elements
on the stack - which the node rejects as "Operation not valid with the current
stack size".

Run it from the repository root:

    python3 contrib/gpu-miner/dev/leaf_sim.py
