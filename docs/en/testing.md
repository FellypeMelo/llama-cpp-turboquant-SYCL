# Testing & build recipe — TurboQuant SYCL fork

Single source of truth for building and validating the SYCL turbo backend on Windows + Intel Arc.

## Build environment (Windows, oneAPI 2026.0, Intel Arc B580)

icx links through MSVC and needs the MSVC LIB/INCLUDE env **and** the Windows SDK `rc.exe`/`mt.exe`.
A pure PATH-prepend of the oneAPI dirs is NOT enough (fails: `LNK1104`, then `LNK1158 cannot run rc.exe`).
The working recipe sources `setvars.bat` (with two agent-shell fixes) **plus** puts Ninja and the
Win10 SDK bin on PATH. All chained in ONE invocation (env does not persist between PowerShell calls):

```powershell
$env:PATH = "C:\Program Files (x86)\Microsoft Visual Studio\Installer;$env:PATH"   # vswhere for setvars
cmd /c 'set "NoDefaultCurrentDirectoryInExePath=" && ^
  "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" > nul 2>&1 && ^
  set "PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64;%PATH%" && ^
  <cmake configure / build here>'
```

The two agent-shell fixes for `setvars.bat`:
1. Prepend the VS **Installer** dir to PATH (in PowerShell, before `cmd`) so setvars' `vswhere` resolves.
2. `set "NoDefaultCurrentDirectoryInExePath="` so `cmd` can run the component `vars.bat` files.

Extra PATH entries added inside cmd (setvars does not add them here):
- Ninja: `...\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja` (ships with VS).
- Win10 SDK bin (rc.exe/mt.exe): `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64`.

### Configure (RECOMMENDED — official perf build for Arc B580 / Xe2)
Measured 2026-07-09: these flags roughly double prefill (pp512 +102.8%, 2.03x) and keep decode flat
(-3.3%, within noise), with the golden `test-sycl-turbo` gate GREEN (22/22) and coherent output. See
`docs/en/benchmarks.md`.
```
cmake -S . -B build-perf -G Ninja -DGGML_SYCL=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=ON -DGGML_SYCL_DEVICE_ARCH=bmg-g21
```
- `GGML_SYCL_F16=ON` — enables the FP16 matmul path on Xe2's XMX units (the source of the prefill gain).
- `GGML_SYCL_DEVICE_ARCH=bmg-g21` — AOT compilation via `spir64_gen`, eliminating the JIT warmup at
  runtime. **Careful: use the hyphen form `bmg-g21`** (what ocloc 2026.0 expects for this CMake path);
  the underscore form `bmg_g21` is the `-fsycl-targets=intel_gpu_bmg_g21` selector, a different
  mechanism, and does NOT work through this CMake path. Trade-off: the AOT link is very slow (~1h+)
  and `ggml-sycl.dll` ends up ~247 MB.
- `GGML_SYCL_DNN=ON` — enables oneDNN.

> **Xe2 caveat:** the F16/AOT flags enable more aggressive numeric paths. They are safe **on this
> GPU** (golden green + coherent output on the B580), but **re-running the golden gate is mandatory**
> on any other arch/toolchain before trusting them there. If the golden gate fails, or the slow AOT
> build is inconvenient, the fallback is F16-only without AOT (fast link, pays JIT cost on the first
> run) or the baseline configuration below.

### Configure (baseline / fallback — no perf flags)
```
cmake -S . -B build-sync -G Ninja -DGGML_SYCL=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icx \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON
```

### Build (ninja flags go AFTER `--`; cmake rejects `-k`)
```
cmake --build build-sync --config Release \
  --target test-sycl-turbo llama-cli llama-perplexity llama-bench llama-quantize -- -j 8 -k 0
```
Ninja is incremental — if the 10-min shell timeout kills it, just re-run; it resumes.
Kill any llama-*/test-sycl-* procs before relinking (they hold `ggml-sycl.dll`).

## Turbo gates

1. **Golden (primary, no model needed)** — numeric parity of every turbo primitive on the GPU:
   ```
   <setvars env> && set "SYCL_CACHE_PERSISTENT=1" && build-sync\bin\test-sycl-turbo.exe
   ```
   PASS = exit 0, all cases PASSED (quant cosine ~1.0, WHT fwd/inv round-trip, FA turbo parity,
   FA DECODE+GQA+padding-mask, FA with TURBO3_0 KV cache, plus ASYMMETRIC mixed-KV parity for
   `{q8_0,f16} x {turbo2,turbo3,turbo4}` K/V). **Last run: exit 0, 34/34 PASSED.**

2. **Turbo KV e2e COHERENCE gate (MANDATORY — needs the reference model + a GPU)** —
   `tests/test-e2e-turbo-kv.sh`, wired into ctest as `test-e2e-turbo-kv` (labels `e2e;gpu;turbo`).
   Drives **real `llama-cli` generation** with turbo KV ON and asserts the SYCL-safe configs -- the three
   symmetric (`turbo3/turbo3`, `turbo4/turbo4`, `turbo2/turbo2`) plus the six ASYMMETRIC precise-K + turbo-V
   (`{q8_0,f16} x {turbo2,turbo3,turbo4}`) -- produce **coherent** text (on-topic keyword + no degenerate
   repetition + no abort/NaN + no '?'-corruption). This is the direct proof that *"with turbo KV really on,
   generation is coherent"* — the golden (gate 1) only proves kernel parity, not end-to-end generation.
   Run it (oneAPI env sourced first):
   ```
   <setvars env> && ctest --test-dir build-perf -R test-e2e-turbo-kv --output-on-failure
   # or standalone:  TURBO_E2E_MODEL=G:/models/Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
   #                 bash tests/test-e2e-turbo-kv.sh
   ```
   PASS = exit 0, all configs COHERENT. **SKIPs (exit 77) when the model/llama-cli is absent**
   (e.g. on the model-less GitHub runners). CI checks that missing dependencies produce exit 77;
   actual coherence must be tested on the **local Arc machine**. **Last run: PASS on B580** (3 symmetric + 6 asymmetric all coherent).
   Full result matrix + samples in `docs/en/benchmarks.md` ("e2e COHERENCE matrix").

3. **PPL quality + speed gate (needs the reference model + wikitext)** — `scripts/turbo-quality-gate.sh`
   (turbo3 PPL < 1.05× q8_0 baseline; turbo3/q8_0 speed ratio > 0.95 @ 4K). Requires the validated
   pure-attention model (Qwen3-4B) + `wikitext-2-raw`. Not runnable when only a hybrid model is present.

4. **CI** - `.github/workflows/tqp-sycl.yml` is the only workflow. Relevant pushes/PRs
   run lightweight dispatch and shell checks (3-minute limit). Manual dispatch additionally
   compiles the Intel SYCL CLI, server and GPU test binaries on Linux (45-minute limit).
   No scheduled builds, artifacts or automatic releases. Hosted runners have no Intel GPU;
   run the golden, head-dim-64, e2e and quality gates locally. Actions remains disabled in
   repository settings until explicitly re-enabled. See [`ci/README.md`](../../ci/README.md).

### Recommended turbo KV config (quality measured 2026-07-28, Qwen3-4B, B580)
**`-ctk q8_0 -ctv turbo3`** - K protected at 8-bit, V compressed, 2.75x less KV VRAM and within
**0.4%** of f16 perplexity. Requires `-fa on`. Accepted type strings: `turbo2`/`turbo3`/`turbo4`.
`-ctk f16 -ctv turboN` is the max-precision-K variant (Q stays un-rotated). All six
`{q8_0,f16} x {turbo2,turbo3,turbo4}` combos dispatch and are gated coherent (head_dim 128).

Symmetric turbo is memory-first, not a default: `turbo2 x turbo2` is +41.6% perplexity and
`turbo3 x turbo3` +31.7%, against 5.65x and 5.12x memory saved. `turbo4 x turbo4` (+5.1%) is the
only symmetric config inside a 5% budget. Until 2026-07-28 this section recommended the symmetric
configs, because coherence was the only evidence available and coherence does not measure quality.
Avoid `TURBO_LAYER_ADAPTIVE=0` with turbo2 (degenerate repetition) and `TURBO_LAYER_ADAPTIVE=5/6/7`
(SYCL FA abort).

## First-run note
SYCL JIT-compiles all kernels on first launch (slow warmup). Set `SYCL_CACHE_PERSISTENT=1` so kernels
cache to disk and later starts are fast.
