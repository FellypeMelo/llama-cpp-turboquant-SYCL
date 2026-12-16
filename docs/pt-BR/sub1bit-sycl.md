# Bonsai 1-bit (`Q1_0`) + LittleBit-2 (`0.1-0.55 bpw`) + TurboQuant KV no SYCL

Guia tecnico e mapa de higiene do fork para pesos sub-1-bit/1-bit combinados com TurboQuant KV-cache na Intel Arc B580 (`bmg_g21`).

---

## 1. Resumo da arquitetura (o que existe vs. o que foi adicionado)

1. **Fase 1 - Bonsai 1-bit (`GGML_TYPE_Q1_0`, `QK1_0 = 128`, 18 B/bloco = 1.125 bpw):**
   - Os kernels SYCL de `Q1_0` ja existiam no fork (`vecdotq.hpp`, `mmvq.cpp`, `dmmv.cpp`, `convert.cpp`, `getrows.cpp`).
   - Correcoes aplicadas em `ggml/src/ggml-sycl/ggml-sycl.cpp`:
     - Removido `GGML_TYPE_Q1_0` dos helpers `ggml_sycl_supports_reorder_*`, pois `reorder_qw()` nao implementa layout SoA para `Q1_0`.
     - Preservada a preferencia de `Q1_0` por `MMVQ` (`vec_dot_q1_0_q8_1`) no decode em `ggml_sycl_mul_mat()` quando `!g_ggml_sycl_prioritize_dmmv`.
     - Adicionado `ggml_sycl_supports_mul_mat_src0_type()` em `do_ggml_backend_sycl_device_supports_op()` para bloquear tipos ainda sem suporte SYCL (`GGML_TYPE_Q2_0`, `GGML_TYPE_TQ1_0`, `GGML_TYPE_TQ2_0`) em `MUL_MAT`/`MUL_MAT_ID` e `CPY`, evitando `GGML_ABORT` tardio em runtime.
   - Lockstep estatico garantido por `scripts/check-sycl-quant-lockstep.py`.

2. **Fase 2 - LittleBit-2 (`0.1-0.55 bpw`) reaproveitando `GGML_TYPE_Q1_0`:**
   - **Sem novo `ggml_type` e sem novo kernel SYCL.** Cada camada linear fatorada `W = diag(h) * U * diag(c) * V^T * diag(g)` (mais ramo residual `_r` opcional) e carregada via `GGML_TYPE_Q1_0` e montada no grafo em `llm_graph_context::build_lora_mm`.
   - Esquema GGUF por projecao `<prefix>` (em substituicao a `<prefix>.weight`):
     - `<prefix>.lb_v` (`Q1_0 [d_in, r_pad]`): linhas de `V^T`, com rank `r` preenchido com escala `d = 0.0` ate `r_pad = ceil(r / 128) * 128`.
     - `<prefix>.lb_u` (`Q1_0 [r_pad, d_out]`): linhas de `U`.
     - `<prefix>.lb_g` (`F32 [d_in]`): escala de entrada opcional.
     - `<prefix>.lb_c` (`F32 [r_pad]`): escala latente opcional (quando nao dobrada nas escalas FP16 de `lb_v`).
     - `<prefix>.lb_h` (`F32 [d_out]`): escala de saida opcional (quando nao dobrada nas escalas FP16 de `lb_u`).
     - Ramo residual opcional: `<prefix>.lb_{v,u,g,c,h}_r`.
   - **Invariante de alinhamento `QK1_0 = 128`:** `mmvq.cpp` exige `ncols % 128 == 0` para `Q1_0`. Como `lb_u` tem `ne[0] = r_pad`, o conversor `scripts/convert-littlebit-gguf.py` faz zero-padding do rank (`d = 0.0` nas linhas `[r, r_pad)` de `lb_v`), e `llama_model_base::create_tensor()` rejeita `d_in` ou `r_pad` nao multiplos de 128 no carregamento.

3. **Fase 3 - Bonsai 2 / 2.5 (`Q2_0` + `FWHT` SYCL) [kernels SYCL implementados]:**
   - `GGML_TYPE_Q2_0` (`QK2_0 = 64`, 18 B/bloco = 2.25 bpw) implementado ponta a ponta no backend SYCL (`dequantize.hpp`, `vecdotq.hpp`, `mmvq.cpp`, `dmmv.cpp`, `convert.cpp`, `getrows.cpp`, `cpy.{hpp,cpp}`, `set_rows.cpp`, `ggml-sycl.cpp`).
   - Fast-path `FWHT` implementado em `ggml/src/ggml-sycl/fwht.{hpp,cpp}` para dimensoes `N in {64, 128, 256, 512}` com suporte a subgrupos 16 e 32 (`dpct::permute_sub_group_by_xor`), acionado em `ggml_sycl_mul_mat()` quando `GGML_HINT_SRC0_IS_HADAMARD` esta ativo.
   - Integrado ao CI (`.github/workflows/tqp-sycl.yml`) e coberto por lockstep (`scripts/check-sycl-quant-lockstep.py`) e simulacao host bit-exata (`tests/test-littlebit-q1.cpp`).
   - **Pendente para modelos Bonsai 2.5 (`Ternary-Bonsai-2.5-27B-GGUF:Q2_0`):** merge/cherry-pick futuro do `upstream` (`>= b11556`) para suporte de arquitetura `Qwen3.8` e flags Hadamard no grafo (PR `#29600`), alem de compilacao AOT `icpx` e validacao em silicio na Arc B580.

---

## 2. Mapa de higiene do fork (para futuros `git merge` com upstream)

| Arquivo | Tipo | Escopo da mudanca |
| :--- | :--- | :--- |
| `ggml/src/ggml-sycl/ggml-sycl.cpp` | Modificado | `supports_reorder`, preferencia `Q1_0`/`Q2_0` -> `MMVQ`, `ggml_sycl_supports_mul_mat_src0_type`, guarda `TQ1_0/TQ2_0` em `CPY`, dispatch `Q2_0` + `FWHT` (`GGML_HINT_SRC0_IS_HADAMARD`) |
| `ggml/src/ggml-sycl/dequantize.hpp` | Modificado | `dequantize_q2_0` |
| `ggml/src/ggml-sycl/vecdotq.hpp` | Modificado | `VDR_Q2_0_Q8_1_*` e `vec_dot_q2_0_q8_1` |
| `ggml/src/ggml-sycl/mmvq.cpp` | Modificado | Dispatch `Q2_0` em `ggml_sycl_op_mul_mat_vec_q` e `Q1_0`/`Q2_0` em `ggml_sycl_mul_mat_vec_q_id` |
| `ggml/src/ggml-sycl/dmmv.cpp` | Modificado | `dequantize_mul_mat_vec_q2_0_sycl` e `src1_convert_f16` |
| `ggml/src/ggml-sycl/convert.cpp` | Modificado | Conversores `Q2_0` para FP16/FP32 |
| `ggml/src/ggml-sycl/getrows.cpp` | Modificado | `case GGML_TYPE_Q2_0` em `get_rows_sycl` |
| `ggml/src/ggml-sycl/cpy.hpp`, `cpy.cpp` | Modificado | `cpy_blck_f32_q2_0`, `ggml_sycl_quantize_rows_sycl`, `ggml_cpy_q2_0_q2_0` |
| `ggml/src/ggml-sycl/set_rows.cpp` | Modificado | `case GGML_TYPE_Q2_0` em `set_rows_sycl` |
| `ggml/src/ggml-sycl/fwht.hpp`, `fwht.cpp` | Novo | Kernel `FWHT` SYCL para `N in {64, 128, 256, 512}` e `WARP_SIZE` 16/32 |
| `src/llama-graph.h` | Modificado | `// LITTLEBIT BEGIN/END`: `llama_littlebit_weight`, `llama_littlebit_map`, campo em `llm_graph_params` e `llm_graph_context` |
| `src/llama-model.h` | Modificado | `// LITTLEBIT BEGIN/END`: `littlebit_weights` em `llama_model` |
| `src/llama-model-loader.cpp` | Modificado | `// LITTLEBIT BEGIN/END`: sufixos `lb_{g,c,h}{,_r}` tratados como `GGML_OP_MUL` na selecao de buffer |
| `src/llama-model.cpp` | Modificado | `// LITTLEBIT BEGIN/END`: resolucao de `lb_v`/`lb_u` e validacao de shape/rank-128 em `llama_model_base::create_tensor()` |
| `src/llama-context.cpp` | Modificado | `// LITTLEBIT BEGIN/END`: repasse de `&model.littlebit_weights` em `graph_params()` |
| `src/llama-graph.cpp` | Modificado | `// LITTLEBIT BEGIN/END`: expansao do subgrafo LittleBit-2 dentro de `build_lora_mm()` |
| `.github/workflows/tqp-sycl.yml` | Modificado | Lockstep `check-sycl-quant-lockstep.py`, `--self-test` LittleBit (quando `numpy` presente) e target `test-littlebit-q1` |
| `tests/CMakeLists.txt` | Modificado | Registro de `test-littlebit-q1` |
| `tests/test-littlebit-q1.cpp` | Novo | Paridade `Q1_0`/`Q2_0`, LittleBit-2 (GGUF sintetico e2e), `GET_ROWS`/`SET_ROWS` e simulacao bit-exata dos kernels SYCL `vec_dot` + `FWHT` |
| `scripts/check-sycl-quant-lockstep.py` | Novo | Lockstep estatico entre `ggml-sycl.cpp`, `convert.cpp`, `mmvq.cpp` e `fwht.*` |
| `scripts/convert-littlebit-gguf.py` | Novo | Conversor LittleBit-2 -> GGUF `Q1_0` com padding de rank multiplo de 128 + `--self-test` |
| `scripts/validate-bonsai-littlebit-sycl.sh` | Novo | Runbook de validacao local + B580 (`Q1_0` e `Q2_0`) |

Politica de sync: usar sempre `git merge upstream/master` (ADR-0001), preservando todos os blocos `// TURBO BEGIN/END` e `// LITTLEBIT BEGIN/END`.

---

## 3. Comandos de build e validacao na Intel Arc B580 (Windows oneAPI)

### Build AOT (`bmg_g21`)

```bat
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64
cmake -B build-perf -G Ninja -DGGML_SYCL=ON -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=icx ^
      -DCMAKE_BUILD_TYPE=Release -DGGML_SYCL_DEVICE_ARCH=bmg-g21 -DLLAMA_BUILD_TESTS=ON
cmake --build build-perf --config Release -j 8 --target llama-cli llama-bench test-littlebit-q1 test-sycl-turbo test-backend-ops
```

### CI sem GPU local (`GitHub Actions`)

- Acionar `Actions -> Intel SYCL checks -> Run workflow` (`.github/workflows/tqp-sycl.yml`) para compilar `ggml-sycl` com Intel oneAPI `icpx` e validar `test-littlebit-q1`.

### Gates na B580

```bash
# 1. Portoes locais + testes C++ na B580 (`Q1_0`, `Q2_0`, LittleBit)
LLAMA_BIN=build-perf/bin bash scripts/validate-bonsai-littlebit-sycl.sh

# 2. Bonsai 1-bit (Q1_0) ou Bonsai 2.5 (Q2_0, apos merge Qwen3.8 >= b11556) + TurboQuant KV
LLAMA_BIN=build-perf/bin BONSAI_MODEL=G:/models/Bonsai-8B-Q1_0.gguf \
  bash scripts/validate-bonsai-littlebit-sycl.sh --require-gpu

# 3. Converter e rodar modelo LittleBit-2 (0.55 bpw ou 0.1 bpw)
python3 scripts/convert-littlebit-gguf.py \
  --base-gguf G:/models/Qwen3-4B-Q4_K_M.gguf \
  --checkpoint G:/models/littlebit-qwen3-4b-0.55bpw \
  --output G:/models/littlebit-qwen3-4b-q1.gguf

./build-perf/bin/llama-cli.exe -m G:/models/littlebit-qwen3-4b-q1.gguf \
  -ngl 99 --flash-attn on -ctk q8_0 -ctv turbo3 -n 128 -p "Explain matrix factorization."
```
