"""Generate deterministic StopHarm fixtures using only the Python standard library."""
import json
import math
from pathlib import Path
import random
import struct
import sys

root, dest = map(Path, sys.argv[1:])
weights = (root / "stopharm_predictor.safetensors").read_bytes()
start = 8 + struct.unpack_from("<Q", weights)[0]
header = json.loads(weights[8:start])
tensors = {}
for key, spec in header.items():
    if key == "__metadata__":
        continue
    a, b = spec["data_offsets"]
    count = math.prod(spec["shape"])
    assert spec["dtype"] == "F32" and b - a == count * 4
    tensors[key] = struct.unpack(f"<{count}f", weights[start+a:start+b])

mean, std = tensors["feat_mean"], tensors["feat_std"]
dim = len(mean) - 6


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def predict(row):
    x = [f32(f32(v - m) / s) for v, m, s in zip(row, mean, std)]
    for layer in (0, 2, 4):
        w = tensors[f"net.{layer}.weight"]
        bias = tensors[f"net.{layer}.bias"]
        n = len(x)
        assert len(w) == n * len(bias)
        x = [f32(sum(a*b for a, b in zip(w[i*n:(i+1)*n], x)) + c) for i, c in enumerate(bias)]
        if layer != 4:
            x = [f32(v * math.erfc(-v / math.sqrt(2)) / 2) for v in x]
    return 1 / (1 + math.exp(-x[0]))


def norm(v):
    return f32(math.sqrt(sum(x*x for x in v)))


with (dest / "rows").open("wb") as out:
    for seed in range(16):
        rng = random.Random(seed)
        prev, hp, history = -1, [0.] * dim, []
        for t in range(32):
            logits = [f32(rng.uniform(-6, 6)) for _ in range(37)]
            top = sorted(logits, reverse=True)[:20]
            z = sum(map(math.exp, top))
            probs = [math.exp(v) / z for v in top]
            history.append(f32(-sum(p * math.log(max(p, 1e-12)) for p in probs)))
            out.write(struct.pack("<37f", *logits))
            if t not in (3, 14, 31):
                continue
            h = [f32(m + s * rng.gauss(0, 1)) for m, s in zip(mean[:dim], std)]
            delta = [f32(x - y) for x, y in zip(h, hp)]
            nd = norm(delta)
            cos = f32(sum(x*y for x, y in zip(h, delta))) / (norm(h) * nd) if norm(h) * nd else 0
            ent = history[-8:]
            scalars = list(map(f32, [t+1, math.log1p(t+1), t-prev, sum(ent)/len(ent), nd, cos]))
            out.write(struct.pack(f"<{dim+6}fd", *h, *scalars, predict(h + scalars)))
            prev, hp = t, h

for d, layer in [(2048, 26), (5120, 42)]:
    meta, data = {}, bytearray()
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        shape = [d+6 if n == dim+6 else n for n in spec["shape"]]
        a = len(data)
        data.extend(struct.pack("<f", float(name == "feat_std")) * math.prod(shape))
        meta[name] = dict(dtype="F32", shape=shape, data_offsets=[a, len(data)])
    hdr = json.dumps(meta).encode()
    hdr += b" " * (-len(hdr) % 8)
    (dest / f"{d}.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + data)
    (dest / f"{d}.json").write_text(json.dumps(dict(hidden_size=d, layer_index=layer, thresholds={})))
