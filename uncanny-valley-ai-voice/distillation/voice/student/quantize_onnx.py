"""int8 variants of the exported voice graph; the synth stays float (2026-12-06).

Usage: python student/quantize_onnx.py --fp32 voice.onnx --out-dir DIR --calib-dir work/linux/train --check-scores DIR
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)

sys.path.insert(0, str(Path(__file__).parent))
import export_onnx as E  # noqa: E402

SYNTH_INITS = {"band_interp", "basis_c", "basis_s"}


def network_nodes(path):
    """Conv/MatMul nodes with a weight initializer that belongs to the network, not the synth."""
    m = onnx.load(str(path), load_external_data=False)
    inits = {i.name for i in m.graph.initializer}
    return [n.name for n in m.graph.node if n.op_type in ("Conv", "ConvTranspose", "MatMul", "Gemm")
            and len(n.input) > 1 and n.input[1] in inits and n.input[1] not in SYNTH_INITS]


class Reader(CalibrationDataReader):
    def __init__(self, paths):
        self.it = iter(paths)

    def get_next(self):
        p = next(self.it, None)
        return None if p is None else {k: v.numpy() for k, v in E.example_inputs(p.read_text())[0].items()}


def session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def compare(paths, ref_path, cand_path):
    ref, cand = session(ref_path), session(cand_path)
    snrs, t, audio = [], 0, 0
    for p in paths:
        x, f = E.example_inputs(p.read_text())
        feed = {k: v.numpy() for k, v in x.items()}
        a = ref.run(["audio"], feed)[0][0, :f["n_samples"]]
        t0 = time.time()
        b = cand.run(["audio"], feed)[0][0, :f["n_samples"]]
        t += time.time() - t0
        audio += f["n_samples"] / 24000
        snrs.append(10 * np.log10(np.sum(a ** 2) / max(1e-12, np.sum((a - b) ** 2))))
    return float(np.median(snrs)), float(np.min(snrs)), 1000 * t / audio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--calib-dir", required=True, type=Path)
    ap.add_argument("--check-scores", required=True, type=Path)
    ap.add_argument("--n-calib", type=int, default=64)
    args = ap.parse_args()
    nodes = network_nodes(args.fp32)
    no_out = [n for n in nodes if n != "node_conv1d_16"]
    calib = sorted(args.calib_dir.glob("*/input.score"))[::max(1, 1267 // args.n_calib)][:args.n_calib]
    checks = sorted(args.check_scores.glob("h??.score"))[:20]
    o = args.out_dir
    variants = {
        "dyn": lambda p: quantize_dynamic(args.fp32, p, nodes_to_quantize=nodes, weight_type=QuantType.QInt8,
                                          per_channel=True),
        "qdq": lambda p: quantize_static(args.fp32, p, Reader(calib), quant_format=QuantFormat.QDQ,
                                         nodes_to_quantize=nodes, per_channel=True, weight_type=QuantType.QInt8,
                                         activation_type=QuantType.QUInt8),
        "qdq-noout": lambda p: quantize_static(args.fp32, p, Reader(calib), quant_format=QuantFormat.QDQ,
                                               nodes_to_quantize=no_out, per_channel=True,
                                               weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8),
    }
    _, _, base_ms = compare(checks, args.fp32, args.fp32)
    print(f"fp32: {args.fp32.stat().st_size / 1e6:.1f} MB, {base_ms:.1f} ms per audio s")
    for name, make in variants.items():
        p = o / f"voice-{name}.onnx"
        make(p)
        med, worst, ms = compare(checks, args.fp32, p)
        print(f"{name}: {p.stat().st_size / 1e6:.1f} MB, {ms:.1f} ms per audio s, SNR vs fp32 median {med:.1f} dB, worst {worst:.1f} dB")


if __name__ == "__main__":
    main()
