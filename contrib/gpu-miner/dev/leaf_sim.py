"""Simulate the stack of the market's order leaves (the ops they use)."""
import sys, os
sys.path.insert(0, os.path.join("contrib", "aperture-sdk"))
sys.path.insert(0, os.path.join("test", "functional"))
from aperture_sdk.market import BuyOrder, SellOrder, _marker_check
from aperture_sdk.mandate import xonly
from test_framework.key import generate_privkey

# A tiny interpreter for the ops the leaves use.
class Fail(Exception):
    pass

def run(script, stack, price, cat_bytes, root, spk, out_tokens=None, input_index=0):
    """out_tokens: {index: ('amount'|'category'|'commitment'|'bytecode', value)}"""
    for op in script:
        if isinstance(op, (bytes, bytearray)):
            stack.append(bytes(op))
            continue
        if op == "DUP":
            if not stack: raise Fail("DUP on empty")
            stack.append(stack[-1])
        elif op == "SIZE":
            stack.append(stack[-1].__len__().to_bytes(1, "little"))  # non-popping, like the tree
        elif op == "SWAP":
            if len(stack) < 2: raise Fail("SWAP needs 2")
            stack[-1], stack[-2] = stack[-2], stack[-1]
        elif op == "CAT":
            if len(stack) < 2: raise Fail("CAT needs 2")
            stack[-2] = stack[-2] + stack[-1]
            stack.pop()
        elif op == "MUL":
            if len(stack) < 2: raise Fail("MUL needs 2")
            a = int.from_bytes(stack[-2], "little", signed=True)
            b = int.from_bytes(stack[-1], "little", signed=True)
            stack.pop(); stack.pop(); stack.append((a * b).to_bytes(8, "little"))
        elif op == "NUMEQUAL":
            if len(stack) < 2: raise Fail("NUMEQUAL needs 2")
            a = int.from_bytes(stack[-2], "little", signed=True)
            b = int.from_bytes(stack[-1], "little", signed=True)
            stack.pop(); stack.pop(); stack.append(bytes([1 if a == b else 0]))
        elif op == "NUMEQUALVERIFY":
            if len(stack) < 2: raise Fail("NUMEQUALVERIFY needs 2")
            a = int.from_bytes(stack[-2], "little", signed=True)
            b = int.from_bytes(stack[-1], "little", signed=True)
            if a != b: raise Fail("NUMEQUALVERIFY failed")
            stack.pop(); stack.pop()
        elif op == "EQUALVERIFY":
            if len(stack) < 2: raise Fail("EQUALVERIFY needs 2")
            if stack[-2] != stack[-1]: raise Fail("EQUALVERIFY failed")
            stack.pop(); stack.pop()
        elif op in ("LESSTHANOREQUAL", "GREATERTHANOREQUAL"):
            if len(stack) < 2: raise Fail(op + " needs 2")
            a = int.from_bytes(stack[-2], "little", signed=True)
            b = int.from_bytes(stack[-1], "little", signed=True)
            stack.pop(); stack.pop()
            ok = (a <= b) if op == "LESSTHANOREQUAL" else (a >= b)
            stack.append(bytes([1 if ok else 0]))
        elif op == "VERIFY":
            if not stack: raise Fail("VERIFY on empty")
            if not stack.pop(): raise Fail("VERIFY failed")
        elif op == "ONE":
            stack.append(b"\x01")
        elif op == "INPUTINDEX":
            stack.append(input_index.to_bytes(1, "little"))
        elif op == "1ADD":
            if not stack: raise Fail("1ADD on empty")
            stack[-1] = (int.from_bytes(stack[-1], "little") + 1).to_bytes(1, "little")
        elif op == "1SUB":
            if not stack: raise Fail("1SUB on empty")
            stack[-1] = (int.from_bytes(stack[-1], "little") - 1).to_bytes(1, "little")
        elif op == "TXOUTPUTCOUNT":
            stack.append((4).to_bytes(1, "little"))
        elif op in ("OUTPUTVALUE", "OUTPUTBYTECODE", "OUTPUTTOKENCATEGORY", "OUTPUTTOKENAMOUNT",
                    "OUTPUTTOKENCOMMITMENT"):
            idx = int.from_bytes(stack.pop(), "little")
            stack.append(out_tokens(idx, op) if callable(out_tokens) else out_tokens[idx][1])
        elif op == "UTXOVALUE":
            idx = int.from_bytes(stack.pop(), "little")
            stack.append(out_tokens[("in", idx)][1])
        else:
            raise Fail("unknown op %r" % (op,))
    return stack

from test_framework.script import CScript
from test_framework.messages import ser_compact_size

# The leaf scripts are built from opcode constants; map them back to names.
NAMES = {
    0x7e: "CAT", 0x8b: "1ADD", 0x8c: "1SUB", 0x76: "DUP", 0x82: "SIZE", 0x7c: "SWAP", 0x88: "EQUALVERIFY",
    0x9d: "NUMEQUALVERIFY", 0x9c: "NUMEQUAL", 0x95: "MUL", 0xc0: "INPUTINDEX", 0xc4: "TXOUTPUTCOUNT",
    0xcc: "OUTPUTVALUE", 0xcd: "OUTPUTBYTECODE", 0xd1: "OUTPUTTOKENCATEGORY", 0xd2: "OUTPUTTOKENCOMMITMENT",
    0xd3: "OUTPUTTOKENAMOUNT", 0xc6: "UTXOVALUE", 0xa1: "LESSTHANOREQUAL", 0xa2: "GREATERTHANOREQUAL",
    0x69: "VERIFY", 0xac: "CHECKSIG", 0x6a: "RETURN", 0x51: "ONE",
}

def decode(script):
    """Turn a CScript into a list of ops/data for the simulator."""
    out = []
    i = 0
    raw = bytes(script)
    while i < len(raw):
        op = raw[i]
        i += 1
        if 0x01 <= op <= 0x4b:
            n = op
            out.append(raw[i:i+n]); i += n
        elif op == 0x4c:
            n = raw[i]; i += 1
            out.append(raw[i:i+n]); i += n
        elif op == 0x4d:
            n = int.from_bytes(raw[i:i+2], "little"); i += 2
            out.append(raw[i:i+n]); i += n
        elif op == 0x4e:
            n = int.from_bytes(raw[i:i+4], "little"); i += 4
            out.append(raw[i:i+n]); i += n
        elif op in NAMES:
            out.append(NAMES[op])
        else:
            out.append("OP_%d" % op)
    return out

priv = generate_privkey()
JOB = "11" * 32
CREDIT = "22" * 32
ROOT = bytes(range(32))
buy = BuyOrder(JOB, ROOT, CREDIT, 1, 5000, 5000, xonly(priv), b"\x00\x14" + bytes(20))
sell = SellOrder(JOB, CREDIT, 1, 5000, xonly(priv), b"\x00\x14" + bytes(20))

marker = b"\x6a\x24" + b"APXM" + bytes.fromhex(JOB)[::-1]
def out_tokens(idx, op):
    if op == "OUTPUTBYTECODE":
        return {0: b"\x00\x14" + bytes(20), 1: b"\x00\x14" + bytes(20), 2: b"\x53",
                3: marker + bytes([2]) + (5000).to_bytes(2, "little")}[idx]
    if op == "OUTPUTTOKENCATEGORY":
        return {0: bytes.fromhex(JOB)[::-1], 1: bytes.fromhex(CREDIT)[::-1]}[idx]
    if op == "OUTPUTTOKENCOMMITMENT":
        return {0: ROOT}[idx]
    if op == "OUTPUTTOKENAMOUNT":
        return {1: (5000).to_bytes(3, "little")}[idx]
    if op == "OUTPUTVALUE":
        return {0: (10000).to_bytes(3, "little"), 1: (10000).to_bytes(3, "little")}[idx]
    raise Fail("no value for %s %d" % (op, idx))
out_tokens_c = out_tokens

for name, order, input_index in (("buy", buy, 0), ("sell", sell, 1)):
    leaf = order.info.leaves["fill"]
    ops = decode(leaf.script)
    print(name, "ops:", ops)
    try:
        stack = run(ops, [(5000).to_bytes(2, "little")], 5000, None, None, None, out_tokens_c, input_index)
        print(name, "leaf: final stack size", len(stack), [s.hex() for s in stack])
    except Fail as e:
        print(name, "leaf FAILED:", e)
        # show the trace
        stack = [(5000).to_bytes(2, "little")]
        for op in ops:
            try:
                stack = run([op], stack, 5000, None, None, None, out_tokens_c, input_index)
                print("   ", op, "->", [s.hex() for s in stack])
            except Fail as e:
                print("   failed at", op, "stack:", [s.hex() for s in stack])
                break
