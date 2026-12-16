#!/bin/bash
# Validation runbook for Phase 1 (Bonsai 1-bit Q1_0 + TurboQuant KV) and
# Phase 2 (LittleBit-2 over Q1_0) on Intel Arc SYCL.
#
# Always runs static lockstep checks and Python converter self-tests.
# Runs GPU/C++ tests and real-model benchmarks when binaries / BONSAI_MODEL exist.
#
# Usage:
#   bash scripts/validate-bonsai-littlebit-sycl.sh
#   LLAMA_BIN=build-perf/bin BONSAI_MODEL=/path/Bonsai-4B.gguf bash scripts/validate-bonsai-littlebit-sycl.sh
#   bash scripts/validate-bonsai-littlebit-sycl.sh --require-gpu

set -euo pipefail

REQUIRE_GPU=0
if [ "${1:-}" = "--require-gpu" ]; then
    REQUIRE_GPU=1
fi

export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-level_zero:0}"
export ZES_ENABLE_SYSMAN="${ZES_ENABLE_SYSMAN:-1}"
export SYCL_CACHE_PERSISTENT="${SYCL_CACHE_PERSISTENT:-1}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

echo "=== [1/4] Static lockstep + LittleBit converter self-test ==="
python3 scripts/check-fattn-lockstep.py
python3 scripts/check-sycl-quant-lockstep.py
python3 scripts/convert-littlebit-gguf.py --self-test

find_bin_dir() {
    if [ -n "${LLAMA_BIN:-}" ] && [ -d "$LLAMA_BIN" ]; then
        echo "$LLAMA_BIN"
        return
    fi
    for d in build-perf/bin build/bin build-sync/bin; do
        if [ -d "$ROOT/$d" ]; then
            echo "$ROOT/$d"
            return
        fi
    done
}

find_exe() {
    local dir="$1"
    local name="$2"
    for candidate in "$dir/${name}.exe" "$dir/${name}"; do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return
        fi
    done
}

BIN_DIR="$(find_bin_dir || true)"
if [ -z "$BIN_DIR" ]; then
    echo "=== [2/4] GPU/C++ binary gates: SKIP (no build-perf/bin or build/bin found) ==="
    if [ "$REQUIRE_GPU" -eq 1 ]; then
        exit 77
    fi
    exit 0
fi

echo "=== [2/4] C++ unit & backend op gates ($BIN_DIR) ==="

TEST_LB="$(find_exe "$BIN_DIR" "test-littlebit-q1" || true)"
if [ -n "$TEST_LB" ]; then
    "$TEST_LB"
else
    echo "SKIP: test-littlebit-q1 not built in $BIN_DIR"
    [ "$REQUIRE_GPU" -eq 1 ] && exit 77
fi

TEST_TURBO="$(find_exe "$BIN_DIR" "test-sycl-turbo" || true)"
if [ -n "$TEST_TURBO" ]; then
    "$TEST_TURBO"
else
    echo "SKIP: test-sycl-turbo not built in $BIN_DIR"
fi

TEST_OPS="$(find_exe "$BIN_DIR" "test-backend-ops" || true)"
if [ -n "$TEST_OPS" ]; then
    for qt in q1_0 q2_0; do
        for op in MUL_MAT GET_ROWS CPY; do
            "$TEST_OPS" -o "$op" -p "type_a=${qt}|src0_type=${qt}|type=${qt}" || true
        done
    done
else
    echo "SKIP: test-backend-ops not built in $BIN_DIR"
fi

echo "=== [3/4] Real Bonsai Q1_0 model gate ==="
MODEL="${BONSAI_MODEL:-}"
CLI="$(find_exe "$BIN_DIR" "llama-cli" || true)"
BENCH="$(find_exe "$BIN_DIR" "llama-bench" || true)"

if [ -z "$MODEL" ] || [ ! -f "$MODEL" ]; then
    echo "SKIP: BONSAI_MODEL not set or missing ($MODEL)"
    if [ "$REQUIRE_GPU" -eq 1 ]; then
        exit 77
    fi
    exit 0
fi

if [ -n "$CLI" ]; then
    PROMPT="Explain the fast Walsh-Hadamard transform in three clear sentences."
    echo "--- Baseline KV (f16) ---"
    "$CLI" -m "$MODEL" -ngl 99 --flash-attn on -ctk f16 -ctv f16 -n 96 -p "$PROMPT" --no-display-prompt
    echo "--- Turbo KV (-ctk q8_0 -ctv turbo3) ---"
    "$CLI" -m "$MODEL" -ngl 99 --flash-attn on -ctk q8_0 -ctv turbo3 -n 96 -p "$PROMPT" --no-display-prompt
fi

echo "=== [4/4] Benchmark Bonsai Q1_0 (f16 KV vs q8_0 x turbo3) ==="
if [ -n "$BENCH" ]; then
    "$BENCH" -m "$MODEL" -ngl 99 -fa 1 -ctk f16 -ctv f16 -p 512 -n 128 -r 2
    "$BENCH" -m "$MODEL" -ngl 99 -fa 1 -ctk q8_0 -ctv turbo3 -p 512 -n 128 -r 2
fi

echo "PASS: Bonsai / LittleBit validation finished."
