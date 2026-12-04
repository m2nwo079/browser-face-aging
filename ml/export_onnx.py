"""Export a generator (cGAN or HRFAE-style) to ONNX (opset 17) and check every op against the
WebGPU operator table of the pinned onnxruntime-web 1.22.0.

The export fails (exit code 1) if any op is missing from that table, if the
graph contains ConstantOfShape, or if input/output names break the contract.

Usage: .venv/bin/python ml/export_onnx.py [--ckpt ml/outputs/cgan/smoke.pt] [--out ml/outputs/onnx/cgan.onnx]
       .venv/bin/python ml/export_onnx.py --arch hrfae --random --out ml/outputs/hrfae_speed/hrfae_random.onnx
         (random weights, seed 0, for the browser speed check in docs/model-plan.md 10-1)
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cgan  # noqa: E402
import hrfae  # noqa: E402

ML = Path(__file__).resolve().parent
# Copied from https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/docs/webgpu-operators.md
OP_TABLE = ML / "webgpu-operators-1.22.0.md"
OPSET = 17
# Max abs difference vs PyTorch, outputs are in [-1, 1].
FP32_TOL = 1e-4
FP16_TOL = 2e-2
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


def fold_constant_nodes(model_path):
    """Replace every node whose inputs are all initializers by its computed outputs.

    ReflectionPad2d exports its pads through a constant subgraph (ConstantOfShape, Slice,
    Transpose, Cast), and identical initializers come out as Identity nodes. Both are
    constant, so they are evaluated once here and stored as initializers.
    """
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(str(model_path))
    graph = model.graph
    known = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    folded = 0
    for node in list(graph.node):
        if not node.input or not all(i in known for i in node.input if i):
            continue
        inputs = [onnx.helper.make_tensor_value_info(i, onnx.TensorProto.UNDEFINED, None) for i in node.input if i]
        outputs = [onnx.helper.make_tensor_value_info(o, onnx.TensorProto.UNDEFINED, None) for o in node.output]
        tiny = onnx.helper.make_model(
            onnx.helper.make_graph([node], "fold", inputs, outputs), opset_imports=model.opset_import)
        values = ReferenceEvaluator(tiny).run(None, {i: known[i] for i in node.input if i})
        for name, value in zip(node.output, values):
            known[name] = value
            graph.initializer.append(numpy_helper.from_array(value, name))
        graph.node.remove(node)
        folded += 1
    used = {i for n in graph.node for i in n.input} | {o.name for o in graph.output}
    for t in [t for t in graph.initializer if t.name not in used]:
        graph.initializer.remove(t)
    onnx.save(model, str(model_path))
    print(f"folded {folded} constant nodes")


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


def max_diff(G, model_path, seed=0):
    """Max abs difference between PyTorch and ONNX Runtime (CPU) over random inputs and edge ages."""
    gen = torch.Generator().manual_seed(seed)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for a in (-1.0, 0.0, 1.0, 0.37):
        image = torch.rand(1, 3, 128, 128, generator=gen) * 2 - 1
        age = torch.tensor([a])
        with torch.no_grad():
            ref = G(image, age).numpy()
        got = sess.run(["output"], {"image": image.numpy(), "age": age.numpy()})[0]
        worst = max(worst, float(np.abs(ref - got.astype(np.float32)).max()))
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=str(ML / "outputs/cgan/smoke.pt"))
    parser.add_argument("--out", default=str(ML / "outputs/onnx/cgan.onnx"))
    parser.add_argument("--arch", choices=["cgan", "hrfae"], default="cgan")
    parser.add_argument("--random", action="store_true", help="random weights (seed 0) instead of --ckpt")
    parser.add_argument("--fp32-only", action="store_true",
                        help="skip the FP16 model (models whose browser output check ships FP32, docs 10-12)")
    args = parser.parse_args()

    torch.manual_seed(0)
    G = cgan.Generator() if args.arch == "cgan" else hrfae.Generator()
    if not args.random:
        G.load_state_dict(torch.load(args.ckpt, map_location="cpu")["G"])
    G.eval()
    if args.arch == "hrfae":
        hrfae.strip_spectral_norm(G)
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
    fold_constant_nodes(out)
    problems = check(out)

    d32 = max_diff(G, out)
    if args.fp32_only:
        print(f"max abs diff vs PyTorch: fp32 {d32:.2e} (tol {FP32_TOL}), fp16 not exported")
        if d32 > FP32_TOL:
            problems.append(f"fp32 diff {d32:.2e} > {FP32_TOL}")
        if problems:
            print("EXPORT FAILED:\n  " + "\n  ".join(problems))
            sys.exit(1)
        print(f"ok: {out} ({out.stat().st_size} B)")
        return

    fp16 = out.with_name(out.stem + "_fp16.onnx")
    # Inputs and outputs stay float32 to keep the model contract.
    # The converter appends input Casts at the end of the node list; re-sort so the checker passes.
    half = OnnxModel(convert_float_to_float16(onnx.load(str(out)), keep_io_types=True))
    half.topological_sort()
    onnx.save(half.model, str(fp16))
    problems += [f"fp16: {p}" for p in check(fp16)]

    d16 = max_diff(G, fp16)
    print(f"max abs diff vs PyTorch: fp32 {d32:.2e} (tol {FP32_TOL}), fp16 {d16:.2e} (tol {FP16_TOL})")
    if d32 > FP32_TOL:
        problems.append(f"fp32 diff {d32:.2e} > {FP32_TOL}")
    if d16 > FP16_TOL:
        problems.append(f"fp16 diff {d16:.2e} > {FP16_TOL}")
    if problems:
        print("EXPORT FAILED:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print(f"ok: {out} ({out.stat().st_size} B), {fp16} ({fp16.stat().st_size} B)")


if __name__ == "__main__":
    assert {"Conv", "Tanh", "Mul"} <= supported_ops(OP_TABLE)
    assert "ConvTranspose" in supported_ops(OP_TABLE) and "Reshape" in supported_ops(OP_TABLE)
    main()
