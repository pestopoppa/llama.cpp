"""Check exl3np against the EXL3-1 frozen fixtures (independent oracle, research bc9ac47b).

usage: python test_exl3np.py [fixtures_dir]
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import exl3_import as imp  # noqa: E402
import exl3np as X  # noqa: E402

DEFAULT = "/workspace/repos/epyc-inference-research/scripts/kernel_rnd/exl3/fixtures"


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check(d: str) -> bool:
    man = json.load(open(os.path.join(d, "manifest.json")))
    fix = json.load(open(os.path.join(d, "fixture.json")))
    m = man["matrices"][0]
    if m["codebook"] != "mul1":
        return True
    K = m["K"]
    kp, npad = m["padded_shape"]
    k, n = m["shape"]
    tr = np.fromfile(os.path.join(d, m["tensors"]["trellis"]["path"]), dtype="<u2").reshape(kp // 16, npad // 16, 16 * K)
    suh = np.fromfile(os.path.join(d, "suh.bin"), dtype="<f2")
    svh = np.fromfile(os.path.join(d, "svh.bin"), dtype="<f2")
    ref = fix["reference"]
    ok = True
    st = X.tile_states(tr[0, 0], K)
    ok &= list(map(int, st)) == ref["packed_states"]
    raw = X.decode_raw(tr, K)
    ok_raw = sha(raw.astype("<f2").tobytes()) == ref["raw_fp16_sha256"]
    ok &= ok_raw
    ok &= np.array_equal(raw[:16, :16].astype(np.float64), np.array(ref["reconstructed_tile"]))
    W = X.materialize(tr, suh, svh, K)
    ok_w = sha(W.astype("<f2").tobytes()) == ref["transformed_fp16_sha256"]
    # operator outputs (ascending fp32, like the oracle)
    acts = np.array(fix["activations"], dtype=np.float32)
    bias = None
    if m["tensors"]["bias"] is not None:
        bias = np.fromfile(os.path.join(d, m["tensors"]["bias"]["path"]), dtype="<f2").astype(np.float32)
    Wc = W[:k, :n].astype(np.float32)
    y = acts[:, :k].astype(np.float64) @ Wc.astype(np.float64)
    if bias is not None:
        y = y + bias[:n]
    yref = np.array(ref["operator_outputs"], dtype=np.float64)
    rel = np.linalg.norm(y - yref) / np.linalg.norm(yref)
    ok &= rel < 1e-3
    print(f"{os.path.basename(d):14s} K={K} states+raw {'OK' if ok_raw else 'FAIL'} "
          f"materialized-hash {'exact' if ok_w else 'differs (BLAS order)'} op rel-L2 {rel:.2e} -> {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def test_indexer():
    rng = np.random.default_rng(42)
    hp = {"indexer_head_dim": 128, "indexer_n_heads": 4}
    st = {"qk.trellis": rng.integers(0, 65536, (8, 40, 48), dtype=np.uint16),
          "qk.suh": rng.normal(size=128).astype(np.float16),
          "qk.svh": rng.normal(size=640).astype(np.float16), "qk.mul1": X.MUL1_MULT}
    fused = imp.Exl3Matrix(st, "qk")
    parts = []
    for query, n in ((True, 512), (False, 128)):
        mx = imp.Exl3Matrix(st, "qk")
        mx.select_indexer(hp, query)
        assert mx.n == n and np.array_equal(mx.suh, fused.suh)
        assert imp.native_roundtrip_ok(mx, None)
        parts.append(mx)
    assert np.array_equal(np.concatenate([m.native(None)[0] for m in parts]), fused.native(None)[0])
    assert np.array_equal(np.hstack([m.materialized(None) for m in parts]), fused.materialized(None))


def test_merge_gate_up():
    plan = imp.Plan()
    prefix = "blk.0.ffn_"
    for idx, proj in enumerate(("gate", "up")):
        base = prefix + proj + "_exps."
        data = np.repeat(np.array([1, 2], dtype=np.uint8) + 10 * idx, 128 * 48)
        plan.add(base + "weight", [2, 128, 48], imp.QT.EXL3_3, data.nbytes, lambda d=data: d)
        for j, aux in enumerate(("exl3_suh", "exl3_svh")):
            v = np.repeat(np.array([1, 2], dtype=np.float16) + 10 * idx + 4 * j, 128).reshape(2, 128)
            plan.add(base + aux, [2, 256], imp.QT.F16, v.nbytes, lambda v=v: v)
    assert plan.merge_gate_up() == 1
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "merged.gguf")
        imp.write_gguf(path, lambda w: None, plan, 0, 1, 3)
        w, suh, svh = imp.gguf.GGUFReader(path).tensors
        assert w.name == prefix + "gate_up_exps.weight" and list(w.shape) == [128, 256, 2]
        assert list(suh.shape) == [128, 2, 2] and list(svh.shape) == [256, 2]
        for t, expected in ((w, [1, 11, 2, 12]), (suh, [1, 2, 11, 12]), (svh, [5, 15, 6, 16])):
            assert np.all(t.data.reshape(4, -1) == np.array(expected)[:, None])


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    test_indexer()
    test_merge_gate_up()
    print("K3 indexer split and merged gate/up GGUF roundtrip PASS")
    allok = True
    for name in sorted(os.listdir(root)):
        if "mul1" in name:
            allok &= check(os.path.join(root, name))
    print("ALL PASS" if allok else "FAILURES")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
