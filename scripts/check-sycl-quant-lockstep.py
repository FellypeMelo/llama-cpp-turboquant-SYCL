#!/usr/bin/env python3
"""Verify SYCL quant support tables stay in lockstep with implemented kernels.

Checks:
  1. Every GGML_TYPE_* advertised by ggml_sycl_supports_reorder_*() is handled
     in reorder_qw() (dense or MoE).
  2. Every quantized GGML_TYPE_* admitted by ggml_sycl_supports_mul_mat_src0_type()
     has cases in convert.cpp (ggml_get_to_fp16_sycl and ggml_get_to_fp32_sycl)
     and mmvq.cpp (except TQ3_1S / TQ4_1S which route via DMMV + convert).
  3. Explicitly unsupported types (GGML_TYPE_TQ1_0, GGML_TYPE_TQ2_0) are NOT
     admitted by ggml_sycl_supports_mul_mat_src0_type().
  4. Both GGML_TYPE_Q1_0 and GGML_TYPE_Q2_0 are wired end-to-end across
     src0-type support, convert, MMVQ, DMMV, GET_ROWS, SET_ROWS, CPY, and
     MMVQ preference in ggml_sycl_mul_mat().
  5. GGML_HINT_SRC0_IS_HADAMARD fast-path is wired to ggml_sycl_op_fwht() and
     fwht.cpp implements N in {64, 128, 256, 512}.

Exit 0 = consistent, 1 = drift found.
"""

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SYCL_DIR = REPO / "ggml" / "src" / "ggml-sycl"
SYCL_CPP = SYCL_DIR / "ggml-sycl.cpp"
CONVERT_CPP = SYCL_DIR / "convert.cpp"
MMVQ_CPP = SYCL_DIR / "mmvq.cpp"
DMMV_CPP = SYCL_DIR / "dmmv.cpp"
GETROWS_CPP = SYCL_DIR / "getrows.cpp"
SETROWS_CPP = SYCL_DIR / "set_rows.cpp"
CPY_CPP = SYCL_DIR / "cpy.cpp"
FWHT_CPP = SYCL_DIR / "fwht.cpp"

FLOAT_TYPES = {"GGML_TYPE_F32", "GGML_TYPE_F16", "GGML_TYPE_BF16"}
DMMV_ONLY_QUANTS = {"GGML_TYPE_TQ3_1S", "GGML_TYPE_TQ4_1S"}
MUST_REJECT_QUANTS = {"GGML_TYPE_TQ1_0", "GGML_TYPE_TQ2_0"}
LOWBIT_QUANTS = {"GGML_TYPE_Q1_0", "GGML_TYPE_Q2_0"}


def fail(msg):
    print("FAIL: " + msg)
    return False


def extract_function_body(src, signature_pattern):
    m = re.search(signature_pattern, src, re.S)
    if not m:
        raise SystemExit(f"FAIL: could not locate {signature_pattern}")
    start = src.find("{", m.end() - 1)
    if start < 0:
        raise SystemExit(f"FAIL: missing opening brace for {signature_pattern}")
    depth = 0
    for i in range(start, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise SystemExit(f"FAIL: unbalanced braces for {signature_pattern}")


def extract_cases(body):
    return set(re.findall(r"case\s+(GGML_TYPE_[A-Z0-9_]+)\s*:", body))


def main():
    sycl_src = SYCL_CPP.read_text(encoding="utf-8", errors="replace")
    convert_src = CONVERT_CPP.read_text(encoding="utf-8", errors="replace")
    mmvq_src = MMVQ_CPP.read_text(encoding="utf-8", errors="replace")
    dmmv_src = DMMV_CPP.read_text(encoding="utf-8", errors="replace")
    getrows_src = GETROWS_CPP.read_text(encoding="utf-8", errors="replace")
    setrows_src = SETROWS_CPP.read_text(encoding="utf-8", errors="replace")
    cpy_src = CPY_CPP.read_text(encoding="utf-8", errors="replace")
    fwht_src = FWHT_CPP.read_text(encoding="utf-8", errors="replace")

    ok = True

    reorder_qw_cases = extract_cases(
        extract_function_body(sycl_src, r"static bool reorder_qw\s*\([^)]*\)")
    )

    for fn in (
        "ggml_sycl_supports_reorder_mul_mat_sycl",
        "ggml_sycl_supports_reorder_dmmv",
        "ggml_sycl_supports_reorder_mmvq",
    ):
        fn_cases = extract_cases(extract_function_body(sycl_src, rf"inline bool {fn}\s*\([^)]*\)"))
        missing = sorted(fn_cases - reorder_qw_cases)
        if missing:
            ok = fail(
                f"{fn} advertises types missing from reorder_qw(): " + ", ".join(missing)
            )

    admitted = extract_cases(
        extract_function_body(sycl_src, r"static bool ggml_sycl_supports_mul_mat_src0_type\s*\([^)]*\)")
    )

    bad_admitted = sorted(admitted & MUST_REJECT_QUANTS)
    if bad_admitted:
        ok = fail(
            "ggml_sycl_supports_mul_mat_src0_type admits unimplemented types: "
            + ", ".join(bad_admitted)
        )

    to_fp16_cases = extract_cases(
        extract_function_body(convert_src, r"to_fp16_sycl_t ggml_get_to_fp16_sycl\s*\([^)]*\)")
    )
    to_fp32_cases = extract_cases(
        extract_function_body(convert_src, r"to_fp32_sycl_t ggml_get_to_fp32_sycl\s*\([^)]*\)")
    )
    mmvq_cases = extract_cases(
        extract_function_body(mmvq_src, r"void ggml_sycl_op_mul_mat_vec_q\s*\([^)]*\)")
    )
    dmmv_cases = extract_cases(
        extract_function_body(dmmv_src, r"void ggml_sycl_op_dequantize_mul_mat_vec\s*\([^)]*\)")
    )
    getrows_cases = extract_cases(getrows_src)
    setrows_cases = extract_cases(setrows_src)
    cpy_cases = extract_cases(cpy_src)

    quant_admitted = admitted - FLOAT_TYPES
    missing_fp16 = sorted(quant_admitted - to_fp16_cases)
    missing_fp32 = sorted(quant_admitted - to_fp32_cases)
    missing_mmvq = sorted((quant_admitted - DMMV_ONLY_QUANTS) - mmvq_cases)

    if missing_fp16:
        ok = fail("admitted quant types missing in ggml_get_to_fp16_sycl: " + ", ".join(missing_fp16))
    if missing_fp32:
        ok = fail("admitted quant types missing in ggml_get_to_fp32_sycl: " + ", ".join(missing_fp32))
    if missing_mmvq:
        ok = fail("admitted quant types missing in ggml_sycl_op_mul_mat_vec_q: " + ", ".join(missing_mmvq))

    for qt in sorted(LOWBIT_QUANTS):
        for label, table in (
            ("ggml_sycl_supports_mul_mat_src0_type", admitted),
            ("ggml_sycl_op_dequantize_mul_mat_vec", dmmv_cases),
            ("getrows.cpp", getrows_cases),
            ("set_rows.cpp", setrows_cases),
            ("cpy.cpp", cpy_cases),
        ):
            if qt not in table:
                ok = fail(f"{qt} missing in {label}")
        if qt not in sycl_src:
            ok = fail(f"{qt} missing in ggml-sycl.cpp")

    mul_mat_body = extract_function_body(sycl_src, r"static void ggml_sycl_mul_mat\s*\([^)]*\)")
    for qt in sorted(LOWBIT_QUANTS):
        if f"src0->type == {qt}" not in mul_mat_body:
            ok = fail(f"ggml_sycl_mul_mat missing MMVQ preference for {qt}")

    if "GGML_HINT_SRC0_IS_HADAMARD" not in mul_mat_body or "ggml_sycl_op_fwht" not in mul_mat_body:
        ok = fail("ggml_sycl_mul_mat missing GGML_HINT_SRC0_IS_HADAMARD -> ggml_sycl_op_fwht fast-path")

    fwht_cases = set(re.findall(r"case\s+(\d+)\s*:", extract_function_body(fwht_src, r"bool ggml_sycl_op_fwht\s*\([^)]*\)")))
    for n in ("64", "128", "256", "512"):
        if n not in fwht_cases:
            ok = fail(f"fwht.cpp missing case {n}")

    if ok:
        print(
            f"OK: {len(admitted)} MUL_MAT src0 types in lockstep "
            f"({len(reorder_qw_cases)} reorder types, Q1_0+Q2_0 -> MMVQ/DMMV/GET_ROWS/SET_ROWS/CPY, "
            f"FWHT 64/128/256/512 wired, {', '.join(sorted(MUST_REJECT_QUANTS))} blocked)."
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
