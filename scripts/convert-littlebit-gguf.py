#!/usr/bin/env python3
"""Pack LittleBit / LittleBit-2 factorized checkpoints into GGUF using GGML_TYPE_Q1_0.

Reuses native GGML_TYPE_Q1_0 (QK1_0 = 128, 18 bytes/block) without introducing a
new ggml_type. Every linear layer factorized as:

    W_eff = diag(h) * U * diag(c) * V^T * diag(g)  (+ optional residual _r branch)

is emitted under the base weight prefix `<prefix>` as:
  - `<prefix>.lb_v` : Q1_0 [d_in, r_pad]    (V^T rows, zero-padded rank r -> r_pad)
  - `<prefix>.lb_u` : Q1_0 [r_pad, d_out]   (U rows, columns [r, r_pad) zeroed)
  - `<prefix>.lb_g` : F32  [d_in]           (optional input scale)
  - `<prefix>.lb_c` : F32  [r_pad]          (optional latent scale, omitted when folded into lb_v)
  - `<prefix>.lb_h` : F32  [d_out]          (optional output scale, omitted when folded into lb_u)
  - optional residual branch `<prefix>.lb_{v,u,g,c,h}_r`

Rank alignment invariant:
  ggml-sycl/mmvq.cpp asserts ncols % QK1_0 == 0 for Q1_0.
  Because lb_u has shape [r_pad, d_out] (ncols == r_pad), r is padded up to
  r_pad = ceil(r / 128) * 128, with block scales d = 0.0 on rows [r, r_pad) of lb_v
  so z[r..r_pad) == 0.0 identically.
"""

import argparse
import math
import re
import struct
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GGUF_PY = REPO_ROOT / "gguf-py"
if GGUF_PY.exists() and str(GGUF_PY) not in sys.path:
    sys.path.insert(0, str(GGUF_PY))

QK1_0 = 128
Q1_0_BLOCK_BYTES = 18  # 2-byte fp16 scale + 16-byte bitmask (128 bits)


def round_up_128(x: int) -> int:
    return ((x + QK1_0 - 1) // QK1_0) * QK1_0


def pack_q1_0(signs_pm1: np.ndarray, row_scales: Optional[np.ndarray] = None) -> bytes:
    """Pack a 2D array of signs in {-1, +1} with shape (nrows, ncols) into Q1_0 bytes.

    Args:
        signs_pm1: array of shape (nrows, ncols), values > 0 -> bit 1 (+d), <= 0 -> bit 0 (-d).
                   ncols must be a multiple of 128 (QK1_0).
        row_scales: optional float32 array of shape (nrows,) or (nrows, ncols // 128) block scales.
    Returns:
        Raw bytes laid out identically to GGML_TYPE_Q1_0.
    """
    arr = np.asarray(signs_pm1)
    if arr.ndim != 2:
        raise ValueError(f"pack_q1_0 expects 2D array, got shape {arr.shape}")
    nrows, ncols = arr.shape
    if ncols % QK1_0 != 0:
        raise ValueError(f"ncols ({ncols}) must be a multiple of {QK1_0}")

    nblocks_per_row = ncols // QK1_0
    if row_scales is None:
        d_blocks = np.ones((nrows, nblocks_per_row), dtype=np.float16)
    else:
        sc = np.asarray(row_scales, dtype=np.float32)
        if sc.shape == (nrows,):
            d_blocks = np.repeat(sc[:, None], nblocks_per_row, axis=1).astype(np.float16)
        elif sc.shape == (nrows, nblocks_per_row):
            d_blocks = sc.astype(np.float16)
        else:
            raise ValueError(
                f"row_scales shape {sc.shape} incompatible with ({nrows}, {nblocks_per_row})"
            )

    bits = (arr > 0).astype(np.uint8).reshape(nrows, nblocks_per_row, QK1_0)
    packed_bits = np.packbits(bits, axis=2, bitorder="little")  # (nrows, nblocks_per_row, 16)

    out = np.empty((nrows, nblocks_per_row, Q1_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, :2] = d_blocks.astype("<f2").view(np.uint8).reshape(nrows, nblocks_per_row, 2)
    out[:, :, 2:] = packed_bits
    return out.tobytes()


def unpack_q1_0(raw: bytes, nrows: int, ncols: int) -> np.ndarray:
    """Reference CPU unpack matching ggml/src/ggml-quants.c:dequantize_row_q1_0."""
    if ncols % QK1_0 != 0:
        raise ValueError(f"ncols ({ncols}) must be a multiple of {QK1_0}")
    nblocks_per_row = ncols // QK1_0
    expected = nrows * nblocks_per_row * Q1_0_BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes, got {len(raw)}")

    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, nblocks_per_row, Q1_0_BLOCK_BYTES)
    d = buf[:, :, :2].copy().view("<f2").astype(np.float32).reshape(nrows, nblocks_per_row, 1)
    bits = np.unpackbits(buf[:, :, 2:], axis=2, bitorder="little")
    vals = np.where(bits == 1, 1.0, -1.0).astype(np.float32)
    return (vals * d).reshape(nrows, ncols)


def pack_littlebit_branch(
    v_signs: np.ndarray,
    u_signs: np.ndarray,
    g: Optional[np.ndarray] = None,
    c: Optional[np.ndarray] = None,
    h: Optional[np.ndarray] = None,
    fold_scales: bool = True,
) -> Dict[str, Tuple[np.ndarray, Tuple[int, ...], str]]:
    """Pack one LittleBit branch (primary or residual) into GGML-shaped tensors.

    Math convention:
      v_signs: (r, d_in)   -> ggml lb_v shape [d_in, r_pad]  (nrows=r_pad, ncols=d_in)
      u_signs: (d_out, r)  -> ggml lb_u shape [r_pad, d_out] (nrows=d_out, ncols=r_pad)
      g:       (d_in,)
      c:       (r,)
      h:       (d_out,)
    """
    v_arr = np.asarray(v_signs)
    u_arr = np.asarray(u_signs)
    if v_arr.ndim != 2 or u_arr.ndim != 2:
        raise ValueError("v_signs and u_signs must be 2D")
    r_v, d_in = v_arr.shape
    d_out, r_u = u_arr.shape
    if r_v != r_u:
        raise ValueError(f"rank mismatch: v has r={r_v}, u has r={r_u}")
    if d_in % QK1_0 != 0:
        raise ValueError(f"d_in ({d_in}) must be a multiple of {QK1_0} for Q1_0")

    r = r_v
    r_pad = round_up_128(r)

    v_pad = np.ones((r_pad, d_in), dtype=np.int8)
    v_pad[:r, :] = np.where(v_arr > 0, 1, -1)

    u_pad = np.ones((d_out, r_pad), dtype=np.int8)
    u_pad[:, :r] = np.where(u_arr > 0, 1, -1)

    c_vec = np.ones((r_pad,), dtype=np.float32)
    if c is not None:
        c_arr = np.asarray(c, dtype=np.float32).reshape(-1)
        if c_arr.shape[0] != r:
            raise ValueError(f"c length {c_arr.shape[0]} != r {r}")
        c_vec[:r] = c_arr
    c_vec[r:] = 0.0

    h_vec = np.ones((d_out,), dtype=np.float32)
    if h is not None:
        h_arr = np.asarray(h, dtype=np.float32).reshape(-1)
        if h_arr.shape[0] != d_out:
            raise ValueError(f"h length {h_arr.shape[0]} != d_out {d_out}")
        h_vec[:] = h_arr

    can_fold_c = fold_scales and (
        c is None or (np.all(np.abs(c_vec[:r])[c_vec[:r] != 0] >= 1e-4) and np.max(np.abs(c_vec)) <= 65504.0)
    )
    can_fold_h = fold_scales and (
        h is None or (np.all(np.abs(h_vec)[h_vec != 0] >= 1e-4) and np.max(np.abs(h_vec)) <= 65504.0)
    )

    if can_fold_c:
        v_scales = c_vec
        emit_c = None
    else:
        v_scales = np.ones((r_pad,), dtype=np.float32)
        v_scales[r:] = 0.0
        emit_c = c_vec

    if can_fold_h:
        u_scales = h_vec
        emit_h = None
    else:
        u_scales = np.ones((d_out,), dtype=np.float32)
        emit_h = h_vec

    v_bytes = pack_q1_0(v_pad, v_scales)
    u_bytes = pack_q1_0(u_pad, u_scales)

    out: Dict[str, Tuple[np.ndarray, Tuple[int, ...], str]] = {
        "lb_v": (np.frombuffer(v_bytes, dtype=np.uint8), (r_pad, d_in), "Q1_0"),
        "lb_u": (np.frombuffer(u_bytes, dtype=np.uint8), (d_out, r_pad), "Q1_0"),
    }
    if g is not None:
        g_arr = np.asarray(g, dtype=np.float32).reshape(-1)
        if g_arr.shape[0] != d_in:
            raise ValueError(f"g length {g_arr.shape[0]} != d_in {d_in}")
        out["lb_g"] = (g_arr, (d_in,), "F32")
    if emit_c is not None:
        out["lb_c"] = (emit_c, (r_pad,), "F32")
    if emit_h is not None:
        out["lb_h"] = (emit_h, (d_out,), "F32")
    return out


def hf_name_to_gguf_prefix(hf_key: str) -> Optional[str]:
    """Map common HF Qwen/Llama linear projection prefixes to GGUF tensor base names."""
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", hf_key)
    if not m:
        return None
    bid, rest = m.group(1), m.group(2)
    mapping = {
        "self_attn.q_proj": f"blk.{bid}.attn_q",
        "self_attn.k_proj": f"blk.{bid}.attn_k",
        "self_attn.v_proj": f"blk.{bid}.attn_v",
        "self_attn.o_proj": f"blk.{bid}.attn_output",
        "mlp.gate_proj": f"blk.{bid}.ffn_gate",
        "mlp.up_proj": f"blk.{bid}.ffn_up",
        "mlp.down_proj": f"blk.{bid}.ffn_down",
    }
    return mapping.get(rest)


def load_littlebit_checkpoint(checkpoint_dir: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """Load LittleBit-2 factor tensors from safetensors shards in checkpoint_dir."""
    try:
        from safetensors.numpy import load_file as st_load_file
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required for checkpoint conversion (pip install safetensors)"
        ) from exc

    st_files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"no .safetensors files found in {checkpoint_dir}")

    raw_tensors: Dict[str, np.ndarray] = {}
    for st in st_files:
        raw_tensors.update(st_load_file(str(st)))

    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for key, val in raw_tensors.items():
        if "." not in key:
            grouped.setdefault(key, {})["raw"] = val
            continue
        prefix, leaf = key.rsplit(".", 1)
        grouped.setdefault(prefix, {})[leaf] = val
    return grouped


def convert_to_gguf(
    base_gguf: Path,
    checkpoint_dir: Path,
    output_gguf: Path,
    fold_scales: bool = True,
) -> None:
    """Merge LittleBit-2 factorized linear layers into a GGUF alongside base metadata/embeddings."""
    import gguf

    reader = gguf.GGUFReader(str(base_gguf))
    arch = None
    for field in reader.fields.values():
        if field.name == "general.architecture":
            arch = str(bytes(field.parts[field.data[0]]), "utf-8")
            break
    if not arch:
        raise RuntimeError(f"missing general.architecture in {base_gguf}")

    grouped = load_littlebit_checkpoint(checkpoint_dir)
    lb_by_gguf_prefix: Dict[str, Dict[str, np.ndarray]] = {}
    for hf_prefix, tensors in grouped.items():
        gprefix = hf_name_to_gguf_prefix(hf_prefix)
        if gprefix is not None and any(k in tensors for k in ("u", "U", "lb_u", "u_sign")):
            lb_by_gguf_prefix[gprefix] = tensors

    writer = gguf.GGUFWriter(str(output_gguf), arch)
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        val = field.contents()
        if isinstance(val, (int, float, bool, str, list)):
            writer.add_key_value(field.name, val, field.types[0])

    replaced = 0
    for tensor in reader.tensors:
        name = tensor.name
        if name.endswith(".weight"):
            base_prefix = name[:-len(".weight")]
            if base_prefix in lb_by_gguf_prefix:
                td = lb_by_gguf_prefix[base_prefix]
                v_mat = td.get("v", td.get("V", td.get("lb_v", td.get("v_sign"))))
                u_mat = td.get("u", td.get("U", td.get("lb_u", td.get("u_sign"))))
                g_vec = td.get("g", td.get("lb_g"))
                c_vec = td.get("c", td.get("l", td.get("lb_c")))
                h_vec = td.get("h", td.get("lb_h"))
                packed = pack_littlebit_branch(v_mat, u_mat, g_vec, c_vec, h_vec, fold_scales=fold_scales)
                for suffix, (arr, shape, dtype_name) in packed.items():
                    qtype = (
                        gguf.GGMLQuantizationType.Q1_0
                        if dtype_name == "Q1_0"
                        else gguf.GGMLQuantizationType.F32
                    )
                    writer.add_tensor(f"{base_prefix}.{suffix}", arr, raw_shape=shape, raw_dtype=qtype)

                v_r = td.get("v_r", td.get("V_r", td.get("lb_v_r")))
                u_r = td.get("u_r", td.get("U_r", td.get("lb_u_r")))
                if v_r is not None and u_r is not None:
                    packed_r = pack_littlebit_branch(
                        v_r,
                        u_r,
                        td.get("g_r", td.get("lb_g_r")),
                        td.get("c_r", td.get("l_r", td.get("lb_c_r"))),
                        td.get("h_r", td.get("lb_h_r")),
                        fold_scales=fold_scales,
                    )
                    for suffix, (arr, shape, dtype_name) in packed_r.items():
                        qtype = (
                            gguf.GGMLQuantizationType.Q1_0
                            if dtype_name == "Q1_0"
                            else gguf.GGMLQuantizationType.F32
                        )
                        writer.add_tensor(
                            f"{base_prefix}.{suffix}_r", arr, raw_shape=shape, raw_dtype=qtype
                        )
                replaced += 1
                continue

        writer.add_tensor(name, tensor.data, raw_dtype=tensor.tensor_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {output_gguf} (replaced {replaced} linear weight tensors with LittleBit Q1_0)")


def run_self_test() -> int:
    rng = np.random.default_rng(42)

    # 1. Exact Q1_0 pack/unpack round-trip
    for nrows, ncols in ((16, 128), (64, 256)):
        signs = rng.choice([-1.0, 1.0], size=(nrows, ncols)).astype(np.float32)
        scales = rng.uniform(0.25, 2.5, size=(nrows,)).astype(np.float16).astype(np.float32)
        packed = pack_q1_0(signs, scales)
        unpacked = unpack_q1_0(packed, nrows, ncols)
        expected = signs * scales[:, None]
        err = np.max(np.abs(unpacked - expected))
        assert err == 0.0, f"pack/unpack mismatch: max err {err}"

    # 2. LittleBit-2 projection parity (folded and unfolded, non-128 rank padded)
    for d_in, r, d_out in ((128, 128, 64), (256, 80, 128), (256, 160, 256)):
        v_s = rng.choice([-1.0, 1.0], size=(r, d_in)).astype(np.float32)
        u_s = rng.choice([-1.0, 1.0], size=(d_out, r)).astype(np.float32)
        g = rng.uniform(0.5, 1.5, size=(d_in,)).astype(np.float32)
        c = rng.uniform(0.25, 1.5, size=(r,)).astype(np.float32)
        h = rng.uniform(0.25, 1.5, size=(d_out,)).astype(np.float32)
        x = rng.normal(size=(7, d_in)).astype(np.float32)

        w_ref = (h[:, None] * u_s) @ (c[:, None] * v_s) * g[None, :]
        y_ref = x @ w_ref.T

        for fold in (True, False):
            packed = pack_littlebit_branch(v_s, u_s, g=g, c=c, h=h, fold_scales=fold)
            r_pad = round_up_128(r)
            v_dec = unpack_q1_0(packed["lb_v"][0].tobytes(), r_pad, d_in)
            u_dec = unpack_q1_0(packed["lb_u"][0].tobytes(), d_out, r_pad)
            z = (x * packed["lb_g"][0]) @ v_dec.T
            if "lb_c" in packed:
                z = z * packed["lb_c"][0]
            y = z @ u_dec.T
            if "lb_h" in packed:
                y = y * packed["lb_h"][0]

            rel_err = float(
                np.linalg.norm(y - y_ref) / (np.linalg.norm(y_ref) + 1e-12)
            )
            cos = float(
                np.dot(y.ravel(), y_ref.ravel())
                / (np.linalg.norm(y) * np.linalg.norm(y_ref) + 1e-12)
            )
            rel_bound = 2e-3 if fold else 1e-5
            assert cos >= 0.99999, f"cos too low ({cos}) for d_in={d_in} r={r} fold={fold}"
            assert rel_err < rel_bound, f"rel_err too high ({rel_err}) for d_in={d_in} r={r} fold={fold}"

    # 3. Verify rank padding zeros out rows [r, r_pad) of lb_v
    packed = pack_littlebit_branch(
        rng.choice([-1.0, 1.0], size=(80, 128)),
        rng.choice([-1.0, 1.0], size=(64, 80)),
        fold_scales=True,
    )
    v_dec = unpack_q1_0(packed["lb_v"][0].tobytes(), 128, 128)
    assert np.all(v_dec[80:, :] == 0.0), "padded rows in lb_v must dequantize to exact zero"

    print("OK: LittleBit-2 Q1_0 packing, rank-128 padding, folded/unfolded parity self-tests passed.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert LittleBit-2 checkpoints to Q1_0 GGUF.")
    parser.add_argument("--self-test", action="store_true", help="Run packing and rank-padding self-tests")
    parser.add_argument("--base-gguf", type=Path, help="Base GGUF providing metadata, vocab, and embeddings")
    parser.add_argument("--checkpoint", type=Path, help="Directory with LittleBit-2 .safetensors shards")
    parser.add_argument("--output", type=Path, help="Output GGUF path")
    parser.add_argument("--no-fold", action="store_true", help="Keep lb_c/lb_h separate instead of folding into Q1_0 scales")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if not (args.base_gguf and args.checkpoint and args.output):
        parser.error("--base-gguf, --checkpoint, and --output are required unless --self-test is set")

    convert_to_gguf(args.base_gguf, args.checkpoint, args.output, fold_scales=not args.no_fold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
