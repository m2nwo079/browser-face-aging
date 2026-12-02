"""Export the cGAN generator to ONNX (opset 17) and check every op against the
WebGPU operator table of the pinned onnxruntime-web 1.22.0.

The export fails (exit code 1) if any op is missing from that table, if the
graph contains ConstantOfShape, or if input/output names break the contract.

Usage: .venv/bin/python ml/export_onnx.py [--ckpt ml/outputs/cgan/smoke.pt] [--out ml/outputs/onnx/cgan.onnx]
"""

import argparse
import re
import sys
from pathlib import Path

import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgan import Generator  # noqa: E402

ML = Path(__file__).resolve().parent
# Copied from https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/docs/webgpu-operators.md
OP_TABLE = ML / "webgpu-operators-1.22.0.md"
OPSET = 17
FORBIDDEN = {"ConstantOfShape", "ConvInteger", "DynamicQuantizeLinear"}


def supported_ops(table_path):
    """Operator names whose ai.onnx opset ranges include OPSET."""
    ops = set()
    for line in table_path.read_text().splitlines():
        m = re.match(r"\|\s*(\w+)\s*\|\s*ai\.onnx\(([^)]*)\)", line)
        if not m:
            continue
        for part in m.group(2).split(","):
            lo, _, hi = part.strip().partition("-")
            if lo.endswith("+"):
                ok = OPSET >= int(lo[:-1])
            elif hi:
                ok = int(lo) <= OPSET <= int(hi)
            else:
                ok = OPSET == int(lo)
            if ok:
                ops.add(m.group(1))
                break
    return ops


def constants_to_initializers(model_path):
    """Move Constant nodes into graph initializers, so no Constant op is left to check."""
    model = onnx.load(str(model_path))
    graph = model.graph
    for node in [n for n in graph.node if n.op_type == "Constant"]:
        attr = node.attribute[0]
        if attr.name != "value":
            continue
        tensor = attr.t
        tensor.name = node.output[0]
        graph.initializer.append(tensor)
        graph.node.remove(node)
    onnx.save(model, str(model_path))


def cpu_only_ops(table_path):
    """Ops the table marks as 'no GPU kernel' (they run on CPU, may add GPU<->CPU copies)."""
    return {
        m.group(1)
        for line in table_path.read_text().splitlines()
        if "no GPU kernel" in line and (m := re.match(r"\|\s*(\w+)\s*\|", line))
    }


def check(model_path):
    """Return a list of problems; empty means the graph is OK for WebGPU."""
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    problems = []
    names = ([i.name for i in model.graph.input], [o.name for o in model.graph.output])
    if names != (["image", "age"], ["output"]):
        problems.append(f"io names {names}, expected (['image', 'age'], ['output'])")
    opset = {o.domain or "ai.onnx": o.version for o in model.opset_import}
    if opset.get("ai.onnx") != OPSET:
        problems.append(f"opset {opset}, expected ai.onnx {OPSET}")
    used = {n.op_type for n in model.graph.node}
    for op in sorted(used & FORBIDDEN):
        problems.append(f"forbidden op {op}")
    for op in sorted(used - supported_ops(OP_TABLE)):
        problems.append(f"op {op} not in WebGPU table for opset {OPSET}")
    print(f"ops used: {sorted(used)}")
    for op in sorted(used & cpu_only_ops(OP_TABLE)):
        print(f"warning: {op} has no GPU kernel in the table and runs on CPU")
    return problems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(ML / "outputs/cgan/smoke.pt"))
    parser.add_argument("--out", default=str(ML / "outputs/onnx/cgan.onnx"))
    args = parser.parse_args()

    G = Generator()
    G.load_state_dict(torch.load(args.ckpt, map_location="cpu")["G"])
    G.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        G,
        (torch.zeros(1, 3, 128, 128), torch.zeros(1)),
        str(out),
        input_names=["image", "age"],
        output_names=["output"],
        opset_version=OPSET,
        dynamo=False,
    )

    constants_to_initializers(out)
    problems = check(out)
    if problems:
        print("EXPORT FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"ok: {out}")


if __name__ == "__main__":
    assert {"Conv", "Tanh", "Mul"} <= supported_ops(OP_TABLE)
    assert "ConvTranspose" in supported_ops(OP_TABLE) and "Reshape" in supported_ops(OP_TABLE)
    main()
