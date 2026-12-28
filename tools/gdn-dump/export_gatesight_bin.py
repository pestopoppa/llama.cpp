#!/usr/bin/env python3
"""Pack GateSight mlp_scorers_umax.npz + gate_heads.json into a little-endian GSKV0001 binary.
Also: --ref DUMP_DIR OUT.bin writes python-reference global gate-pooled scores (float32 [n_tok]) via the replay harness."""
import argparse, json, struct, sys
import numpy as np

GS = "/mnt/raid0/llm/tmp/s2_gatesight_prep/GateSight/configs/qwen38_27b"
HARNESS = "/mnt/raid0/llm/tmp/s1_kvc_gdn_v141_harness"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gs-dir", default=GS)
    ap.add_argument("--out", default=HARNESS + "/gatesight_qwen38_27b.bin")
    ap.add_argument("--ref", nargs=2, metavar=("DUMP_DIR", "OUT_BIN"))
    a = ap.parse_args()
    sys.path.insert(0, HARNESS)
    import run_kvc_gdn_mi210_replay as R
    meta, params = R.load_scorers(a.gs_dir + "/mlp_scorers_umax.npz")
    gate = R.kv_gate_scores(a.gs_dir + "/gate_heads.json")
    if a.ref:
        feats, *_ = R.load_dump(a.ref[0])
        gs = R.gatesight_scores(feats, meta, params)
        R.pool_scores(gs, gate, "gate").astype("<f4").tofile(a.ref[1])
        print("ref", a.ref[1], gs.shape[1]); return
    lin, full, win = meta["linear_layers"], meta["full_layers"], meta["window"]
    assert len(lin) == 48 and len(full) == 16
    g = np.clip(gate, 1e-12, None); g = g / g.sum()
    with open(a.out, "wb") as f:
        f.write(b"GSKV0001")
        f.write(struct.pack("<6i", 16, 4, 48, 48, win, 64))
        f.write(struct.pack("<48i", *lin)); f.write(struct.pack("<16i", *full))
        f.write(g.astype("<f4").tobytes())
        for fi in range(16):
            for h in range(4):
                p = params[(fi, h)]
                for k, v in (("sd", 1.0 / p["sd"]), ("mu", p["mu"]), ("W1", p["W1"]), ("b1", p["b1"]), ("W2", p["W2"][0]), ("b2", p["b2"])):
                    f.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
    print("wrote", a.out)

main()
