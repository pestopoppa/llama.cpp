"""EXL3 (exllamav3) HF checkpoint -> GGUF packing helpers.

An exllamav3 linear `<base>` is stored in HF safetensors as
  <base>.trellis  int16/uint16 [k/16, n/16, 16*K]   (16x16 tiles, K bits/weight)
  <base>.suh      f16 [k]                            (input Hadamard sign/scale)
  <base>.svh      f16 [n]                            (output Hadamard sign/scale, optional)
  <base>.mul1 | <base>.mcg                           (codebook marker)

llama-model-loader.cpp (create_exl3_aux) expects:
  <gguf>.weight      GGML_TYPE_EXL3{,M}_<K>, ne = [k, n], band8 byte layout
  <gguf>.exl3_suh    F16 ne = [k]
  <gguf>.exl3_svh    F16 ne = [n]   (absent iff out_scales == "none")
  KV exl3.layout = "band8-v1" (required), exl3.codebook, exl3.out_scales,
     and per-tensor overrides "<gguf base>.exl3.codebook" / ".exl3.out_scales".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .constants import GGML_QUANT_SIZES, GGMLQuantizationType

EXL3_LAYOUT = "band8-v1"
EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".mul1", ".mcg")
EXL3_CODEBOOKS = ("mul1", "mcg")
EXL3_UNSUPPORTED_SUFFIXES = (".bias", ".svh_bias")

KV_LAYOUT = "exl3.layout"
KV_CODEBOOK = "exl3.codebook"
KV_OUT_SCALES = "exl3.out_scales"


def exl3_qtype(bits: int, codebook: str) -> GGMLQuantizationType:
    if not 1 <= bits <= 8:
        raise ValueError(f"EXL3 bits {bits} out of range [1, 8]")
    if codebook not in EXL3_CODEBOOKS:
        raise ValueError(f"EXL3 codebook {codebook!r} unsupported")
    prefix = "EXL3" if codebook == "mul1" else "EXL3M"
    return GGMLQuantizationType[f"{prefix}_{bits}"]


def exl3_type_info(qtype: GGMLQuantizationType) -> tuple[int, str] | None:
    """(bits, codebook) for EXL3 types, else None."""
    name = qtype.name
    for prefix, cb in (("EXL3M_", "mcg"), ("EXL3_", "mul1")):
        if name.startswith(prefix):
            return int(name[len(prefix):]), cb
    return None


def is_exl3_qtype(qtype: GGMLQuantizationType) -> bool:
    return exl3_type_info(qtype) is not None


def native_to_band8(trellis: np.ndarray) -> np.ndarray:
    """[k/16, n/16, 16K] native tile order -> band8 [n/128, k/16, 8, 16K] (contiguous)."""
    tk, tn, words = trellis.shape
    if tn % 8:
        raise ValueError(f"EXL3 trellis n/16={tn} not a multiple of 8")
    return np.ascontiguousarray(trellis.reshape(tk, tn // 8, 8, words).transpose(1, 0, 2, 3))


def band8_to_native(b8: np.ndarray) -> np.ndarray:
    nb, tk, eight, words = b8.shape
    return np.ascontiguousarray(b8.transpose(1, 0, 2, 3)).reshape(tk, nb * 8, words)


def find_exl3_bases(names: Any) -> list[str]:
    """HF bases that carry an EXL3 trellis, in input order."""
    return [n[: -len(".trellis")] for n in names if n.endswith(".trellis")]


@dataclass
class Exl3Packed:
    base: str            # HF base name
    bits: int
    codebook: str
    k: int
    n: int
    data: np.ndarray     # uint8 byte shape [n, k*2K/16] (band8 order)
    suh: np.ndarray      # f16 [k]
    svh: np.ndarray | None  # f16 [n] or None

    @property
    def qtype(self) -> GGMLQuantizationType:
        return exl3_qtype(self.bits, self.codebook)

    @property
    def out_scales(self) -> str:
        return "svh" if self.svh is not None else "none"


def _as_np(x: Any) -> np.ndarray:
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        x = x.detach().cpu() if hasattr(x, "detach") else x
        x = x.numpy()
    return np.asarray(x)


def pack_exl3(base: str, tensors: Mapping[str, Any]) -> Exl3Packed:
    """Validate and pack one EXL3 linear from its HF tensors (name -> array-like)."""
    for extra in EXL3_UNSUPPORTED_SUFFIXES:
        if base + extra in tensors:
            raise ValueError(f"{base}: unsupported EXL3 extra tensor {extra}")
    has_mul1, has_mcg = base + ".mul1" in tensors, base + ".mcg" in tensors
    if has_mul1 and has_mcg:
        raise ValueError(f"{base}: both mul1 and mcg codebook markers present")
    if not (has_mul1 or has_mcg):
        raise ValueError(f"{base}: missing codebook marker (.mul1 / .mcg)")
    codebook = "mcg" if has_mcg else "mul1"

    trellis = _as_np(tensors[base + ".trellis"])
    if trellis.dtype not in (np.int16, np.uint16) or trellis.ndim != 3:
        raise ValueError(f"{base}: trellis must be 3-D int16/uint16, got {trellis.dtype} {trellis.shape}")
    trellis = trellis.view(np.uint16)
    tk, tn, words = trellis.shape
    if words % 16 or not 1 <= words // 16 <= 8:
        raise ValueError(f"{base}: trellis words/tile {words} invalid")
    bits = words // 16
    k, n = tk * 16, tn * 16
    if k % 128 or n % 128:
        raise ValueError(f"{base}: shape {k}x{n} not a multiple of 128")

    def vec(suffix: str, width: int) -> np.ndarray:
        v = _as_np(tensors[base + suffix])
        if v.dtype != np.float16 or v.shape != (width,):
            raise ValueError(f"{base}{suffix}: expected f16 [{width}], got {v.dtype} {v.shape}")
        if not np.isfinite(v).all():
            raise ValueError(f"{base}{suffix}: non-finite values")
        return np.ascontiguousarray(v)

    if base + ".suh" not in tensors:
        raise ValueError(f"{base}: missing .suh")
    suh = vec(".suh", k)
    svh = vec(".svh", n) if base + ".svh" in tensors else None

    b8 = native_to_band8(trellis)
    row_bytes = k * GGML_QUANT_SIZES[exl3_qtype(bits, codebook)][1] // 16
    data = b8.view(np.uint8).reshape(n, row_bytes)
    return Exl3Packed(base, bits, codebook, k, n, data, suh, svh)


def gguf_base(weight_name: str) -> str:
    return weight_name[: -len(".weight")] if weight_name.endswith(".weight") else weight_name


def write_exl3(writer: Any, weight_name: str, p: Exl3Packed) -> None:
    """Emit the packed weight + suh/svh sidecars with names llama-model-loader expects."""
    b = gguf_base(weight_name)
    writer.add_tensor(weight_name, p.data, raw_dtype=p.qtype)
    writer.add_tensor(b + ".exl3_suh", p.suh, raw_dtype=GGMLQuantizationType.F16)
    if p.svh is not None:
        writer.add_tensor(b + ".exl3_svh", p.svh, raw_dtype=GGMLQuantizationType.F16)


def exl3_file_kv(packed: list[tuple[str, Exl3Packed]]) -> dict[str, str]:
    """File-level KV plus per-tensor overrides where tensors disagree with the file default."""
    kv: dict[str, str] = {KV_LAYOUT: EXL3_LAYOUT}
    if not packed:
        return kv
    cbs = {p.codebook for _, p in packed}
    oss = {p.out_scales for _, p in packed}
    file_cb = packed[0][1].codebook
    file_os = "svh" if "svh" in oss else "none"
    kv[KV_CODEBOOK] = file_cb
    kv[KV_OUT_SCALES] = file_os
    for name, p in packed:
        b = gguf_base(name)
        if len(cbs) > 1 and p.codebook != file_cb:
            kv[b + ".exl3.codebook"] = p.codebook
        if len(oss) > 1 and p.out_scales != file_os:
            kv[b + ".exl3.out_scales"] = p.out_scales
    return kv
