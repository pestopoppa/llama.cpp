"""CPU-only tests for the EXL3 HF -> GGUF converter (gguf-py/gguf/exl3.py + convert_hf_to_gguf.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402
from gguf import exl3 as X  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType as QT  # noqa: E402


def make_hf(base: str, k: int, n: int, bits: int, codebook: str = "mul1", svh: bool = True, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    t = {
        base + ".trellis": rng.integers(-32768, 32767, size=(k // 16, n // 16, 16 * bits), dtype=np.int16),
        base + ".suh": rng.choice([-1.0, 1.0], size=k).astype(np.float16) * np.float16(0.5),
        base + "." + codebook: np.array(0x83DCD12D - (1 << 32) if codebook == "mul1" else 1, dtype=np.int64),
    }
    if svh:
        t[base + ".svh"] = rng.standard_normal(n).astype(np.float16)
    return t


# ---------------------------------------------------------------- type metadata

@pytest.mark.parametrize("bits", range(1, 9))
def test_type_ids_and_sizes(bits):
    q, qm = QT[f"EXL3_{bits}"], QT[f"EXL3M_{bits}"]
    assert int(q) == 59 + bits and int(qm) == 67 + bits  # ids shared with ggml.h / buun-llama.cpp
    assert GGML_QUANT_SIZES[q] == (16, 2 * bits) == GGML_QUANT_SIZES[qm]
    assert X.exl3_qtype(bits, "mul1") is q and X.exl3_qtype(bits, "mcg") is qm
    assert X.exl3_type_info(q) == (bits, "mul1") and X.exl3_type_info(qm) == (bits, "mcg")


def test_type_rejects():
    assert not X.is_exl3_qtype(QT.Q8_0)
    for bad in ((0, "mul1"), (9, "mul1"), (4, "foo")):
        with pytest.raises(ValueError):
            X.exl3_qtype(*bad)


# ---------------------------------------------------------------- layout

def test_band8_layout_and_roundtrip():
    tr = np.arange(2 * 16 * 48, dtype=np.uint16).reshape(2, 16, 48)  # k=32, n=256, K=3
    b8 = X.native_to_band8(tr)
    assert b8.shape == (2, 2, 8, 48) and b8.flags.c_contiguous
    for nb in range(2):
        for kt in range(2):
            for j in range(8):
                assert np.array_equal(b8[nb, kt, j], tr[kt, nb * 8 + j])
    assert np.array_equal(X.band8_to_native(b8), tr)
    with pytest.raises(ValueError):
        X.native_to_band8(np.zeros((1, 4, 16), np.uint16))


@pytest.mark.parametrize("bits,cb", [(1, "mul1"), (3, "mcg"), (4, "mul1"), (8, "mcg")])
def test_pack_shapes_bytes(bits, cb):
    k, n = 256, 128
    hf = make_hf("m.l", k, n, bits, cb)
    p = X.pack_exl3("m.l", hf)
    assert (p.k, p.n, p.bits, p.codebook) == (k, n, bits, cb)
    assert p.qtype is X.exl3_qtype(bits, cb)
    assert p.data.dtype == np.uint8 and p.data.shape == (n, k * 2 * bits // 16)
    assert p.data.nbytes == hf["m.l.trellis"].nbytes
    assert gguf.quant_shape_from_byte_shape(p.data.shape, p.qtype) == (n, k)
    b8 = p.data.view(np.uint16).reshape(n // 128, k // 16, 8, 16 * bits)
    assert np.array_equal(X.band8_to_native(b8), hf["m.l.trellis"].view(np.uint16))
    assert np.array_equal(p.suh, hf["m.l.suh"]) and np.array_equal(p.svh, hf["m.l.svh"])


def test_pack_no_svh():
    p = X.pack_exl3("b", make_hf("b", 128, 128, 2, svh=False))
    assert p.svh is None and p.out_scales == "none"


@pytest.mark.parametrize("mutate,msg", [
    (lambda t: t.pop("b.mul1"), "codebook marker"),
    (lambda t: t.__setitem__("b.mcg", np.int64(1)), "both"),
    (lambda t: t.pop("b.suh"), "suh"),
    (lambda t: t.__setitem__("b.suh", t["b.suh"].astype(np.float32)), "f16"),
    (lambda t: t.__setitem__("b.svh", t["b.svh"][:64]), "f16"),
    (lambda t: t.__setitem__("b.svh", np.full(128, np.inf, np.float16)), "non-finite"),
    (lambda t: t.__setitem__("b.bias", np.zeros(128, np.float16)), "unsupported"),
    (lambda t: t.__setitem__("b.trellis", np.zeros((8, 8, 16), np.float32)), "int16"),
    (lambda t: t.__setitem__("b.trellis", np.zeros((8, 8, 24), np.int16)), "words"),
    (lambda t: t.__setitem__("b.trellis", np.zeros((4, 8, 16), np.int16)), "multiple of 128"),
])
def test_pack_rejects(mutate, msg):
    t = make_hf("b", 128, 128, 1)
    mutate(t)
    with pytest.raises(ValueError, match=msg):
        X.pack_exl3("b", t)


def test_file_kv():
    a = X.pack_exl3("a", make_hf("a", 128, 128, 2, "mul1"))
    b = X.pack_exl3("b", make_hf("b", 128, 128, 2, "mcg", svh=False))
    assert X.exl3_file_kv([]) == {"exl3.layout": "band8-v1"}
    assert X.exl3_file_kv([("x.weight", a)]) == {"exl3.layout": "band8-v1", "exl3.codebook": "mul1", "exl3.out_scales": "svh"}
    kv = X.exl3_file_kv([("x.weight", a), ("y.weight", b)])
    assert kv["y.exl3.codebook"] == "mcg" and kv["y.exl3.out_scales"] == "none"
    assert "x.exl3.codebook" not in kv and "x.exl3.out_scales" not in kv


# ---------------------------------------------------------------- GGUF round trip

def _read(path):
    r = gguf.GGUFReader(path)
    return r, {t.name: t for t in r.tensors}


def test_gguf_roundtrip(tmp_path):
    path = tmp_path / "exl3.gguf"
    hf = {**make_hf("q", 256, 128, 3, "mul1", seed=1), **make_hf("o", 128, 256, 5, "mcg", svh=False, seed=2)}
    w = gguf.GGUFWriter(path, "llama")
    packed = []
    for base, name in (("q", "blk.0.attn_q.weight"), ("o", "blk.0.attn_output.weight")):
        p = X.pack_exl3(base, hf)
        X.write_exl3(w, name, p)
        packed.append((name, p))
    for k, v in X.exl3_file_kv(packed).items():
        w.add_string(k, v)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    r, ts = _read(path)
    assert set(ts) == {"blk.0.attn_q.weight", "blk.0.attn_q.exl3_suh", "blk.0.attn_q.exl3_svh",
                       "blk.0.attn_output.weight", "blk.0.attn_output.exl3_suh"}
    q = ts["blk.0.attn_q.weight"]
    assert q.tensor_type == QT.EXL3_3 and [int(x) for x in q.shape] == [256, 128]
    assert np.array_equal(np.asarray(q.data).view(np.uint8).ravel(), packed[0][1].data.ravel())
    o = ts["blk.0.attn_output.weight"]
    assert o.tensor_type == QT.EXL3M_5 and [int(x) for x in o.shape] == [128, 256]
    suh = ts["blk.0.attn_q.exl3_suh"]
    assert suh.tensor_type == QT.F16 and [int(x) for x in suh.shape] == [256]
    assert np.array_equal(np.asarray(suh.data), hf["q.suh"])
    svh = ts["blk.0.attn_q.exl3_svh"]
    assert [int(x) for x in svh.shape] == [128] and np.array_equal(np.asarray(svh.data), hf["q.svh"])
    f = r.fields
    assert f["exl3.layout"].contents() == "band8-v1"
    assert f["exl3.codebook"].contents() == "mul1" and f["exl3.out_scales"].contents() == "svh"
    assert f["blk.0.attn_output.exl3.codebook"].contents() == "mcg"
    assert f["blk.0.attn_output.exl3.out_scales"].contents() == "none"


# ---------------------------------------------------------------- converter integration

@pytest.fixture(scope="module")
def conv():
    """Import the converter; without torch, stub torch/conversion (only the EXL3 wrapper is exercised)."""
    import importlib
    import types
    try:
        yield importlib.import_module("convert_hf_to_gguf")
        return
    except ImportError:
        pass
    saved = {k: sys.modules.get(k) for k in ("torch", "conversion", "convert_hf_to_gguf")}
    sys.modules["torch"] = types.ModuleType("torch")
    stub = types.ModuleType("conversion")
    for name in ("ModelBase", "ModelType", "get_model_architecture", "get_model_class",
                 "print_registered_models", "_mistral_common_installed", "_mistral_import_error_msg"):
        setattr(stub, name, object)
    import logging
    stub.logger = logging.getLogger("test-exl3")
    sys.modules["conversion"] = stub
    sys.modules.pop("convert_hf_to_gguf", None)
    try:
        yield importlib.import_module("convert_hf_to_gguf")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_detect_checkpoint(conv):
    assert conv.is_exl3_checkpoint({"quantization_config": {"quant_method": "exl3"}})
    assert not conv.is_exl3_checkpoint({"quantization_config": {"quant_method": "fp8"}})
    assert not conv.is_exl3_checkpoint({})


class _StubModel:
    """Minimal stand-in for ModelBase: records which tensors reach the regular path."""

    def __init__(self, path, tensors):
        self.hparams = {"quantization_config": {"quant_method": "exl3"}}
        self.model_tensors = {n: (lambda v=v: v) for n, v in tensors.items()}
        self.gguf_writer = gguf.GGUFWriter(path, "llama")
        self.seen_qc = "unset"
        self.regular = []

    def dequant_model(self):
        self.seen_qc = self.hparams.get("quantization_config")

    def prepare_tensors(self):
        self.dequant_model()
        for n, g in self.model_tensors.items():
            self.regular.append(n)
            self.gguf_writer.add_tensor(n, g())

    def map_tensor_name(self, name):
        return {"model.layers.0.self_attn.q_proj.weight": "blk.0.attn_q.weight"}[name]


def test_converter_class(conv, tmp_path):
    path = tmp_path / "conv.gguf"
    hf = make_hf("model.layers.0.self_attn.q_proj", 128, 256, 4, seed=3)
    hf["model.norm.weight"] = np.ones(128, np.float32)
    cls = conv.make_exl3_model_class(_StubModel)
    m = cls(path, hf)
    m.prepare_tensors()
    assert m.seen_qc is None  # base dequant never sees quant_method=exl3
    assert m.hparams["quantization_config"] == {"quant_method": "exl3"}
    assert m.regular == ["model.norm.weight"]
    m.gguf_writer.write_header_to_file()
    m.gguf_writer.write_kv_data_to_file()
    m.gguf_writer.write_tensors_to_file()
    m.gguf_writer.close()
    r, ts = _read(path)
    assert ts["blk.0.attn_q.weight"].tensor_type == QT.EXL3_4
    assert {"blk.0.attn_q.exl3_suh", "blk.0.attn_q.exl3_svh", "model.norm.weight"} <= set(ts)
    assert r.fields["exl3.layout"].contents() == "band8-v1"


def test_converter_rejects_experts(conv, tmp_path):
    cls = conv.make_exl3_model_class(_StubModel)
    m = cls(tmp_path / "x.gguf", make_hf("model.layers.0.mlp.experts.0.up_proj", 128, 128, 2))
    with pytest.raises(NotImplementedError, match="expert"):
        m.prepare_tensors()
