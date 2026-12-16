// Parity tests for Q1_0 (Bonsai 1-bit) and LittleBit-2 factorized projections over Q1_0.
//
// Part A tests ggml backend ops directly (GPU/SYCL when available, plus CPU) against a
// double-precision reference across n_tokens in {1, 4, 32} (covering single-col MMVQ,
// multi-col MMVQ, and GEMM prefill).
//
// Part B tests full llama_model_load_from_file + llama_decode with a synthetic 1-layer
// LittleBit-2 GGUF (folded, unfolded, rank-128 padded, and residual _r branch) against
// an equivalent dense F32 reference GGUF.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static constexpr int64_t TEST_QK1_0 = 128;

struct test_block_q1_0 {
    ggml_fp16_t d;
    uint8_t     qs[TEST_QK1_0 / 8];
};
static_assert(sizeof(test_block_q1_0) == 18, "unexpected block_q1_0 size");

static int64_t round_up_128(int64_t x) {
    return ((x + TEST_QK1_0 - 1) / TEST_QK1_0) * TEST_QK1_0;
}

static void pack_q1_0_matrix(
        const std::vector<float> & signs_pm1,
        const std::vector<float> & row_scales,
        int64_t                    nrows,
        int64_t                    ncols,
        std::vector<uint8_t> &     out_bytes) {
    const int64_t nb_row = ncols / TEST_QK1_0;
    out_bytes.assign((size_t) (nrows * nb_row) * sizeof(test_block_q1_0), 0);
    auto * blocks = reinterpret_cast<test_block_q1_0 *>(out_bytes.data());

    for (int64_t r = 0; r < nrows; ++r) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(row_scales[(size_t) r]);
        for (int64_t b = 0; b < nb_row; ++b) {
            test_block_q1_0 & blk = blocks[r * nb_row + b];
            blk.d = d;
            std::memset(blk.qs, 0, sizeof(blk.qs));
            for (int64_t j = 0; j < TEST_QK1_0; ++j) {
                const float s = signs_pm1[(size_t) (r * ncols + b * TEST_QK1_0 + j)];
                if (s > 0.0f) {
                    blk.qs[j / 8] |= (uint8_t) (1u << (j % 8));
                }
            }
        }
    }
}

static void unpack_q1_0_matrix(
        const std::vector<uint8_t> & bytes,
        int64_t                      nrows,
        int64_t                      ncols,
        std::vector<double> &        out_f64) {
    const int64_t nb_row = ncols / TEST_QK1_0;
    const auto * blocks = reinterpret_cast<const test_block_q1_0 *>(bytes.data());
    out_f64.resize((size_t) (nrows * ncols));

    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < nb_row; ++b) {
            const test_block_q1_0 & blk = blocks[r * nb_row + b];
            const double d = (double) ggml_fp16_to_fp32(blk.d);
            for (int64_t j = 0; j < TEST_QK1_0; ++j) {
                const uint8_t bit = (blk.qs[j / 8] >> (j % 8)) & 1u;
                out_f64[(size_t) (r * ncols + b * TEST_QK1_0 + j)] = bit ? d : -d;
            }
        }
    }
}

struct metrics {
    double cosine  = 0.0;
    double rel_mse = INFINITY;
};

static metrics compute_metrics(const std::vector<double> & ref, const std::vector<float> & got) {
    metrics m;
    if (ref.size() != got.size() || ref.empty()) {
        return m;
    }
    double dot = 0.0, nr = 0.0, ng = 0.0, err2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = (double) got[i];
        dot  += r * g;
        nr   += r * r;
        ng   += g * g;
        const double d = r - g;
        err2 += d * d;
    }
    m.cosine  = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-18);
    m.rel_mse = nr > 0.0 ? err2 / nr : err2;
    return m;
}

static bool test_backend_q1_0_mul_mat(ggml_backend_t backend, int64_t d_in, int64_t d_out, int64_t n_tokens) {
    std::mt19937 rng(100 + (uint32_t) (d_in + d_out + n_tokens));
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_real_distribution<float> scale_dist(0.25f, 1.75f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<float> signs((size_t) (d_out * d_in));
    std::vector<float> scales((size_t) d_out);
    for (auto & s : signs) {
        s = bit_dist(rng) ? 1.0f : -1.0f;
    }
    for (auto & d : scales) {
        d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale_dist(rng)));
    }
    std::vector<uint8_t> q1_bytes;
    pack_q1_0_matrix(signs, scales, d_out, d_in, q1_bytes);

    std::vector<double> w_ref;
    unpack_q1_0_matrix(q1_bytes, d_out, d_in, w_ref);

    std::vector<float> x_data((size_t) (n_tokens * d_in));
    for (auto & v : x_data) {
        v = x_dist(rng);
    }

    std::vector<double> y_ref((size_t) (n_tokens * d_out), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int64_t k = 0; k < d_in; ++k) {
                acc += w_ref[(size_t) (r * d_in + k)] * (double) x_data[(size_t) (t * d_in + k)];
            }
            y_ref[(size_t) (t * d_out + r)] = acc;
        }
    }

    ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, d_in, d_out);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  d_in, n_tokens);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(w, q1_bytes.data(), 0, q1_bytes.size());
    ggml_backend_tensor_set(x, x_data.data(),   0, x_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_status st = ggml_backend_graph_compute(backend, gf);

    std::vector<float> y_got((size_t) (n_tokens * d_out), 0.0f);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL [%s] Q1_0 mul_mat (%lldx%lld, n_tok=%lld): compute failed (%d)\n",
                ggml_backend_name(backend), (long long) d_in, (long long) d_out, (long long) n_tokens, (int) st);
        return false;
    }

    const metrics m = compute_metrics(y_ref, y_got);
    const bool pass = m.cosine >= 0.9999 && m.rel_mse <= 5e-4;
    printf("%s [%s] Q1_0 mul_mat (%lldx%lld, n_tok=%lld): cos=%.6f rel_mse=%.3e\n",
           pass ? "PASS" : "FAIL", ggml_backend_name(backend),
           (long long) d_in, (long long) d_out, (long long) n_tokens, m.cosine, m.rel_mse);
    return pass;
}

static bool test_backend_littlebit_graph(
        ggml_backend_t backend,
        int64_t        d_in,
        int64_t        r_raw,
        int64_t        d_out,
        int64_t        n_tokens,
        bool           fold_scales,
        bool           with_residual) {
    std::mt19937 rng(700 + (uint32_t) (d_in + r_raw + d_out + n_tokens + (fold_scales ? 1 : 0) + (with_residual ? 2 : 0)));
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_real_distribution<float> scale_dist(0.3f, 1.4f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    const int64_t r_pad = round_up_128(r_raw);

    auto make_branch = [&](int64_t r_cur,
                           std::vector<uint8_t> & v_bytes,
                           std::vector<uint8_t> & u_bytes,
                           std::vector<float> &   g_vec,
                           std::vector<float> &   c_vec,
                           std::vector<float> &   h_vec,
                           std::vector<double> &  w_dense) {
        const int64_t rp = round_up_128(r_cur);
        std::vector<float> v_signs((size_t) (rp * d_in), 1.0f);
        std::vector<float> u_signs((size_t) (d_out * rp), 1.0f);
        for (int64_t k = 0; k < r_cur; ++k) {
            for (int64_t i = 0; i < d_in; ++i) {
                v_signs[(size_t) (k * d_in + i)] = bit_dist(rng) ? 1.0f : -1.0f;
            }
        }
        for (int64_t j = 0; j < d_out; ++j) {
            for (int64_t k = 0; k < r_cur; ++k) {
                u_signs[(size_t) (j * rp + k)] = bit_dist(rng) ? 1.0f : -1.0f;
            }
        }

        g_vec.resize((size_t) d_in);
        c_vec.assign((size_t) rp, 0.0f);
        h_vec.resize((size_t) d_out);
        for (auto & v : g_vec) { v = scale_dist(rng); }
        for (int64_t k = 0; k < r_cur; ++k) { c_vec[(size_t) k] = scale_dist(rng); }
        for (auto & v : h_vec) { v = scale_dist(rng); }

        std::vector<float> v_row_scales((size_t) rp, 0.0f);
        std::vector<float> u_row_scales((size_t) d_out, 1.0f);
        if (fold_scales) {
            for (int64_t k = 0; k < r_cur; ++k) {
                c_vec[(size_t) k] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(c_vec[(size_t) k]));
                v_row_scales[(size_t) k] = c_vec[(size_t) k];
            }
            for (int64_t j = 0; j < d_out; ++j) {
                h_vec[(size_t) j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(h_vec[(size_t) j]));
                u_row_scales[(size_t) j] = h_vec[(size_t) j];
            }
        } else {
            for (int64_t k = 0; k < r_cur; ++k) {
                v_row_scales[(size_t) k] = 1.0f;
            }
        }

        pack_q1_0_matrix(v_signs, v_row_scales, rp, d_in, v_bytes);
        pack_q1_0_matrix(u_signs, u_row_scales, d_out, rp, u_bytes);

        std::vector<double> v_dec, u_dec;
        unpack_q1_0_matrix(v_bytes, rp, d_in, v_dec);
        unpack_q1_0_matrix(u_bytes, d_out, rp, u_dec);

        w_dense.assign((size_t) (d_out * d_in), 0.0);
        for (int64_t j = 0; j < d_out; ++j) {
            const double hj = fold_scales ? 1.0 : (double) h_vec[(size_t) j];
            for (int64_t i = 0; i < d_in; ++i) {
                double acc = 0.0;
                for (int64_t k = 0; k < rp; ++k) {
                    const double ck = fold_scales ? 1.0 : (double) c_vec[(size_t) k];
                    acc += u_dec[(size_t) (j * rp + k)] * ck * v_dec[(size_t) (k * d_in + i)];
                }
                w_dense[(size_t) (j * d_in + i)] = hj * acc * (double) g_vec[(size_t) i];
            }
        }
    };

    std::vector<uint8_t> v_bytes, u_bytes, vr_bytes, ur_bytes;
    std::vector<float> g_vec, c_vec, h_vec, gr_vec, cr_vec, hr_vec;
    std::vector<double> w_ref, wr_ref;
    make_branch(r_raw, v_bytes, u_bytes, g_vec, c_vec, h_vec, w_ref);
    if (with_residual) {
        make_branch(r_raw, vr_bytes, ur_bytes, gr_vec, cr_vec, hr_vec, wr_ref);
        for (size_t i = 0; i < w_ref.size(); ++i) {
            w_ref[i] += wr_ref[i];
        }
    }

    std::vector<float> x_data((size_t) (n_tokens * d_in));
    for (auto & v : x_data) {
        v = x_dist(rng);
    }

    std::vector<double> y_ref((size_t) (n_tokens * d_out), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t j = 0; j < d_out; ++j) {
            double acc = 0.0;
            for (int64_t i = 0; i < d_in; ++i) {
                acc += w_ref[(size_t) (j * d_in + i)] * (double) x_data[(size_t) (t * d_in + i)];
            }
            y_ref[(size_t) (t * d_out + j)] = acc;
        }
    }

    ggml_init_params params = { ggml_tensor_overhead() * 48 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tokens);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, d_in, r_pad);
    ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, r_pad, d_out);
    ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in);
    ggml_tensor * c = fold_scales ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, r_pad);
    ggml_tensor * h = fold_scales ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_out);

    ggml_tensor * vr = with_residual ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, d_in, r_pad) : nullptr;
    ggml_tensor * ur = with_residual ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q1_0, r_pad, d_out) : nullptr;
    ggml_tensor * gr = with_residual ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_in) : nullptr;
    ggml_tensor * cr = (with_residual && !fold_scales) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, r_pad) : nullptr;
    ggml_tensor * hr = (with_residual && !fold_scales) ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_out) : nullptr;

    auto eval_branch = [&](ggml_tensor * bx, ggml_tensor * bv, ggml_tensor * bu,
                           ggml_tensor * bg, ggml_tensor * bc, ggml_tensor * bh) -> ggml_tensor * {
        ggml_tensor * cur = ggml_mul(ctx, bx, bg);
        cur = ggml_mul_mat(ctx, bv, cur);
        if (bc) {
            cur = ggml_mul(ctx, cur, bc);
        }
        cur = ggml_mul_mat(ctx, bu, cur);
        if (bh) {
            cur = ggml_mul(ctx, cur, bh);
        }
        return cur;
    };

    ggml_tensor * y = eval_branch(x, v, u, g, c, h);
    if (with_residual) {
        ggml_tensor * yr = eval_branch(x, vr, ur, gr, cr, hr);
        y = ggml_add(ctx, y, yr);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(x, x_data.data(),  0, x_data.size() * sizeof(float));
    ggml_backend_tensor_set(v, v_bytes.data(), 0, v_bytes.size());
    ggml_backend_tensor_set(u, u_bytes.data(), 0, u_bytes.size());
    ggml_backend_tensor_set(g, g_vec.data(),   0, g_vec.size() * sizeof(float));
    if (c) { ggml_backend_tensor_set(c, c_vec.data(), 0, c_vec.size() * sizeof(float)); }
    if (h) { ggml_backend_tensor_set(h, h_vec.data(), 0, h_vec.size() * sizeof(float)); }
    if (with_residual) {
        ggml_backend_tensor_set(vr, vr_bytes.data(), 0, vr_bytes.size());
        ggml_backend_tensor_set(ur, ur_bytes.data(), 0, ur_bytes.size());
        ggml_backend_tensor_set(gr, gr_vec.data(),   0, gr_vec.size() * sizeof(float));
        if (cr) { ggml_backend_tensor_set(cr, cr_vec.data(), 0, cr_vec.size() * sizeof(float)); }
        if (hr) { ggml_backend_tensor_set(hr, hr_vec.data(), 0, hr_vec.size() * sizeof(float)); }
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_status st = ggml_backend_graph_compute(backend, gf);

    std::vector<float> y_got((size_t) (n_tokens * d_out), 0.0f);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL [%s] LittleBit (%lld, r=%lld->%lld, %lld, n_tok=%lld, fold=%d, res=%d): compute failed\n",
                ggml_backend_name(backend), (long long) d_in, (long long) r_raw, (long long) r_pad,
                (long long) d_out, (long long) n_tokens, (int) fold_scales, (int) with_residual);
        return false;
    }

    const metrics m = compute_metrics(y_ref, y_got);
    const bool pass = m.cosine >= 0.9999 && m.rel_mse <= 5e-4;
    printf("%s [%s] LittleBit (%lld, r=%lld->%lld, %lld, n_tok=%lld, fold=%d, res=%d): cos=%.6f rel_mse=%.3e\n",
           pass ? "PASS" : "FAIL", ggml_backend_name(backend),
           (long long) d_in, (long long) r_raw, (long long) r_pad, (long long) d_out,
           (long long) n_tokens, (int) fold_scales, (int) with_residual, m.cosine, m.rel_mse);
    return pass;
}

struct synthetic_gguf_helper {
    gguf_context * ctx = nullptr;
    ggml_context * tctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    synthetic_gguf_helper(uint32_t n_embd, uint32_t n_head, uint32_t n_ff, uint32_t n_vocab, uint32_t n_ctx) {
        ctx = gguf_init_empty();
        ggml_init_params gp = { ggml_tensor_overhead() * 128, nullptr, true };
        tctx = ggml_init(gp);

        gguf_set_val_str(ctx, "general.architecture", "llama");
        gguf_set_val_u32(ctx, "llama.vocab_size", n_vocab);
        gguf_set_val_u32(ctx, "llama.context_length", n_ctx);
        gguf_set_val_u32(ctx, "llama.embedding_length", n_embd);
        gguf_set_val_u32(ctx, "llama.block_count", 1);
        gguf_set_val_u32(ctx, "llama.feed_forward_length", n_ff);
        gguf_set_val_u32(ctx, "llama.attention.head_count", n_head);
        gguf_set_val_u32(ctx, "llama.attention.head_count_kv", n_head);
        gguf_set_val_f32(ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_str(ctx, "tokenizer.ggml.model", "no_vocab");
    }

    ~synthetic_gguf_helper() {
        if (ctx) { gguf_free(ctx); }
        if (tctx) { ggml_free(tctx); }
    }

    void add_f32(const char * name, int64_t ne0, int64_t ne1, const std::vector<float> & data) {
        ggml_tensor * t = ne1 > 0
            ? ggml_new_tensor_2d(tctx, GGML_TYPE_F32, ne0, ne1)
            : ggml_new_tensor_1d(tctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        storage.emplace_back(data.size() * sizeof(float));
        std::memcpy(storage.back().data(), data.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }

    void add_q1_0(const char * name, int64_t ne0, int64_t ne1, const std::vector<uint8_t> & bytes) {
        ggml_tensor * t = ggml_new_tensor_2d(tctx, GGML_TYPE_Q1_0, ne0, ne1);
        ggml_set_name(t, name);
        storage.push_back(bytes);
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
    }
};

static bool eval_model_logits(
        const std::string &        path,
        const std::vector<int32_t> & tokens,
        int32_t                    n_vocab,
        int32_t                    n_gpu_layers,
        std::vector<float> &       out_logits) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.use_mmap = false;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 64;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * lctx = llama_init_from_model(model, cp);
    if (!lctx) {
        llama_model_free(model);
        return false;
    }

    llama_batch batch = llama_batch_get_one(const_cast<int32_t *>(tokens.data()), (int32_t) tokens.size());
    const int rc = llama_decode(lctx, batch);
    if (rc == 0) {
        const float * logits = llama_get_logits_ith(lctx, (int32_t) tokens.size() - 1);
        out_logits.assign(logits, logits + n_vocab);
    }

    llama_free(lctx);
    llama_model_free(model);
    return rc == 0;
}

static bool test_e2e_littlebit_gguf(int32_t n_gpu_layers) {
    const uint32_t n_embd  = 128;
    const uint32_t n_head  = 2;
    const uint32_t n_ff    = 256;
    const uint32_t n_vocab = 64;
    const uint32_t n_ctx   = 128;
    const int64_t  r_raw   = 80;
    const int64_t  r_pad   = 128;

    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_real_distribution<float> scale_dist(0.25f, 1.0f);
    std::normal_distribution<float> w_dist(0.0f, 0.25f);

    auto rand_f32 = [&](size_t n, float bias = 0.0f) {
        std::vector<float> v(n);
        for (auto & x : v) { x = w_dist(rng) + bias; }
        return v;
    };

    const auto tok_embd    = rand_f32((size_t) n_embd * n_vocab);
    const auto output_w    = rand_f32((size_t) n_embd * n_vocab);
    const auto output_norm = rand_f32(n_embd, 1.0f);
    const auto attn_norm   = rand_f32(n_embd, 1.0f);
    const auto ffn_norm    = rand_f32(n_embd, 1.0f);

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::string ref_path = (tmp_dir / "littlebit_test_ref.gguf").string();
    const std::string lb_path  = (tmp_dir / "littlebit_test_lb.gguf").string();
    const std::string bad_path = (tmp_dir / "littlebit_test_bad.gguf").string();

    synthetic_gguf_helper ref_gguf(n_embd, n_head, n_ff, n_vocab, n_ctx);
    synthetic_gguf_helper lb_gguf(n_embd, n_head, n_ff, n_vocab, n_ctx);

    for (auto * g : {&ref_gguf, &lb_gguf}) {
        g->add_f32("token_embd.weight",     n_embd, n_vocab, tok_embd);
        g->add_f32("output_norm.weight",    n_embd, 0,       output_norm);
        g->add_f32("output.weight",         n_embd, n_vocab, output_w);
        g->add_f32("blk.0.attn_norm.weight", n_embd, 0,      attn_norm);
        g->add_f32("blk.0.ffn_norm.weight",  n_embd, 0,      ffn_norm);
    }

    auto add_factorized_layer = [&](const std::string & base, int64_t d_in, int64_t d_out,
                                    bool unfolded, bool with_residual) {
        auto gen_branch = [&](const std::string & suffix, std::vector<float> & w_dense_out) {
            std::vector<float> v_s((size_t) (r_pad * d_in), 1.0f);
            std::vector<float> u_s((size_t) (d_out * r_pad), 1.0f);
            for (int64_t k = 0; k < r_raw; ++k) {
                for (int64_t i = 0; i < d_in; ++i) {
                    v_s[(size_t) (k * d_in + i)] = bit_dist(rng) ? 1.0f : -1.0f;
                }
            }
            for (int64_t j = 0; j < d_out; ++j) {
                for (int64_t k = 0; k < r_raw; ++k) {
                    u_s[(size_t) (j * r_pad + k)] = bit_dist(rng) ? 1.0f : -1.0f;
                }
            }

            std::vector<float> g_vec((size_t) d_in), c_vec((size_t) r_pad, 0.0f), h_vec((size_t) d_out);
            for (auto & x : g_vec) { x = scale_dist(rng) * 0.25f; }
            for (int64_t k = 0; k < r_raw; ++k) { c_vec[(size_t) k] = scale_dist(rng) * 0.25f; }
            for (auto & x : h_vec) { x = scale_dist(rng) * 0.25f; }

            std::vector<float> v_sc((size_t) r_pad, 0.0f);
            std::vector<float> u_sc((size_t) d_out, 1.0f);
            if (!unfolded) {
                for (int64_t k = 0; k < r_raw; ++k) {
                    v_sc[(size_t) k] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(c_vec[(size_t) k]));
                }
                for (int64_t j = 0; j < d_out; ++j) {
                    u_sc[(size_t) j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(h_vec[(size_t) j]));
                }
            } else {
                for (int64_t k = 0; k < r_raw; ++k) {
                    v_sc[(size_t) k] = 1.0f;
                }
            }

            std::vector<uint8_t> vb, ub;
            pack_q1_0_matrix(v_s, v_sc, r_pad, d_in, vb);
            pack_q1_0_matrix(u_s, u_sc, d_out, r_pad, ub);

            lb_gguf.add_q1_0((base + ".lb_v" + suffix).c_str(), d_in, r_pad, vb);
            lb_gguf.add_q1_0((base + ".lb_u" + suffix).c_str(), r_pad, d_out, ub);
            lb_gguf.add_f32((base + ".lb_g" + suffix).c_str(), d_in, 0, g_vec);
            if (unfolded) {
                lb_gguf.add_f32((base + ".lb_c" + suffix).c_str(), r_pad, 0, c_vec);
                lb_gguf.add_f32((base + ".lb_h" + suffix).c_str(), d_out, 0, h_vec);
            }

            std::vector<double> vd, ud;
            unpack_q1_0_matrix(vb, r_pad, d_in, vd);
            unpack_q1_0_matrix(ub, d_out, r_pad, ud);
            w_dense_out.assign((size_t) (d_out * d_in), 0.0f);
            for (int64_t j = 0; j < d_out; ++j) {
                const double hj = unfolded ? (double) h_vec[(size_t) j] : 1.0;
                for (int64_t i = 0; i < d_in; ++i) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < r_pad; ++k) {
                        const double ck = unfolded ? (double) c_vec[(size_t) k] : 1.0;
                        acc += ud[(size_t) (j * r_pad + k)] * ck * vd[(size_t) (k * d_in + i)];
                    }
                    w_dense_out[(size_t) (j * d_in + i)] = (float) (hj * acc * (double) g_vec[(size_t) i]);
                }
            }
        };

        std::vector<float> w_total;
        gen_branch("", w_total);
        if (with_residual) {
            std::vector<float> w_res;
            gen_branch("_r", w_res);
            for (size_t i = 0; i < w_total.size(); ++i) {
                w_total[i] += w_res[i];
            }
        }
        ref_gguf.add_f32((base + ".weight").c_str(), d_in, d_out, w_total);
    };

    add_factorized_layer("blk.0.attn_q",      n_embd, n_embd, false, false);
    add_factorized_layer("blk.0.attn_k",      n_embd, n_embd, false, false);
    add_factorized_layer("blk.0.attn_v",      n_embd, n_embd, false, false);
    add_factorized_layer("blk.0.attn_output", n_embd, n_embd, false, false);
    add_factorized_layer("blk.0.ffn_gate",    n_embd, n_ff,   false, false);
    add_factorized_layer("blk.0.ffn_up",      n_embd, n_ff,   false, false);
    add_factorized_layer("blk.0.ffn_down",    n_ff,   n_embd, true,  true);

    if (!gguf_write_to_file(ref_gguf.ctx, ref_path.c_str(), false) ||
        !gguf_write_to_file(lb_gguf.ctx,  lb_path.c_str(),  false)) {
        fprintf(stderr, "FAIL: could not write synthetic GGUF files\n");
        return false;
    }

    bool ok = true;
    for (const auto & tokens : { std::vector<int32_t>{1}, std::vector<int32_t>{1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61} }) {
        std::vector<float> ref_logits, lb_logits;
        if (!eval_model_logits(ref_path, tokens, (int32_t) n_vocab, n_gpu_layers, ref_logits) ||
            !eval_model_logits(lb_path,  tokens, (int32_t) n_vocab, n_gpu_layers, lb_logits)) {
            fprintf(stderr, "FAIL e2e synthetic GGUF decode (n_tok=%zu)\n", tokens.size());
            ok = false;
            continue;
        }
        std::vector<double> ref_d(ref_logits.begin(), ref_logits.end());
        const metrics m = compute_metrics(ref_d, lb_logits);
        const bool pass = m.cosine >= 0.9999 && m.rel_mse <= 5e-4;
        printf("%s [e2e llama_decode ngl=%d] n_tok=%zu: cos=%.6f rel_mse=%.3e\n",
               pass ? "PASS" : "FAIL", n_gpu_layers, tokens.size(), m.cosine, m.rel_mse);
        ok &= pass;
    }

    // Negative test: mismatched lb_v/lb_u rank shape must fail model load cleanly without crashing.
    {
        synthetic_gguf_helper bad(n_embd, n_head, n_ff, n_vocab, n_ctx);
        bad.add_f32("token_embd.weight",      n_embd, n_vocab, tok_embd);
        bad.add_f32("output_norm.weight",     n_embd, 0,       output_norm);
        bad.add_f32("output.weight",          n_embd, n_vocab, output_w);
        bad.add_f32("blk.0.attn_norm.weight", n_embd, 0,       attn_norm);
        bad.add_f32("blk.0.ffn_norm.weight",  n_embd, 0,       ffn_norm);
        std::vector<uint8_t> vb_128, ub_256;
        pack_q1_0_matrix(std::vector<float>(128 * n_embd, 1.0f), std::vector<float>(128, 1.0f), 128, n_embd, vb_128);
        pack_q1_0_matrix(std::vector<float>(n_embd * 256, 1.0f), std::vector<float>(n_embd, 1.0f), n_embd, 256, ub_256);
        bad.add_q1_0("blk.0.attn_q.lb_v", n_embd, 128, vb_128);
        bad.add_q1_0("blk.0.attn_q.lb_u", 256, n_embd, ub_256);
        if (gguf_write_to_file(bad.ctx, bad_path.c_str(), false)) {
            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            mp.use_mmap = false;
            llama_model * m = llama_model_load_from_file(bad_path.c_str(), mp);
            const bool rejected = (m == nullptr);
            if (m) { llama_model_free(m); }
            printf("%s [negative shape check]: mismatched lb_v/lb_u rejected cleanly\n",
                   rejected ? "PASS" : "FAIL");
            ok &= rejected;
        }
    }

    std::error_code ec;
    std::filesystem::remove(ref_path, ec);
    std::filesystem::remove(lb_path, ec);
    std::filesystem::remove(bad_path, ec);
    return ok;
}

static constexpr int64_t TEST_QK2_0 = 64;

struct test_block_q2_0 {
    ggml_fp16_t d;
    uint8_t     qs[TEST_QK2_0 / 4];
};
static_assert(sizeof(test_block_q2_0) == 18, "unexpected block_q2_0 size");

static void pack_q2_0_matrix(
        const std::vector<int> &   quants_0_3,
        const std::vector<float> & block_scales,
        int64_t                    nrows,
        int64_t                    ncols,
        std::vector<uint8_t> &     out_bytes) {
    const int64_t nb_row = ncols / TEST_QK2_0;
    out_bytes.assign((size_t) (nrows * nb_row) * sizeof(test_block_q2_0), 0);
    auto * blocks = reinterpret_cast<test_block_q2_0 *>(out_bytes.data());

    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < nb_row; ++b) {
            test_block_q2_0 & blk = blocks[r * nb_row + b];
            blk.d = ggml_fp32_to_fp16(block_scales[(size_t) (r * nb_row + b)]);
            std::memset(blk.qs, 0, sizeof(blk.qs));
            for (int64_t j = 0; j < TEST_QK2_0; ++j) {
                const int q = quants_0_3[(size_t) (r * ncols + b * TEST_QK2_0 + j)] & 0x03;
                blk.qs[j / 4] |= (uint8_t) (q << ((j % 4) * 2));
            }
        }
    }
}

static void unpack_q2_0_matrix(
        const std::vector<uint8_t> & bytes,
        int64_t                      nrows,
        int64_t                      ncols,
        std::vector<double> &        out_f64) {
    const int64_t nb_row = ncols / TEST_QK2_0;
    const auto * blocks = reinterpret_cast<const test_block_q2_0 *>(bytes.data());
    out_f64.resize((size_t) (nrows * ncols));

    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t b = 0; b < nb_row; ++b) {
            const test_block_q2_0 & blk = blocks[r * nb_row + b];
            const double d = (double) ggml_fp16_to_fp32(blk.d);
            for (int64_t j = 0; j < TEST_QK2_0; ++j) {
                const int q = (blk.qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                out_f64[(size_t) (r * ncols + b * TEST_QK2_0 + j)] = (double) (q - 1) * d;
            }
        }
    }
}

static bool test_backend_q2_0_mul_mat(ggml_backend_t backend, int64_t d_in, int64_t d_out, int64_t n_tokens) {
    std::mt19937 rng(300 + (uint32_t) (d_in + d_out + n_tokens));
    std::uniform_int_distribution<int> q_dist(0, 3);
    std::uniform_real_distribution<float> scale_dist(-1.5f, 1.5f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    const int64_t nb_row = d_in / TEST_QK2_0;
    std::vector<int> quants((size_t) (d_out * d_in));
    std::vector<float> scales((size_t) (d_out * nb_row));
    for (auto & q : quants) { q = q_dist(rng); }
    for (size_t i = 0; i < scales.size(); ++i) {
        scales[i] = (i % 17 == 0) ? 0.0f : ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale_dist(rng)));
    }

    std::vector<uint8_t> q2_bytes;
    pack_q2_0_matrix(quants, scales, d_out, d_in, q2_bytes);

    std::vector<double> w_ref;
    unpack_q2_0_matrix(q2_bytes, d_out, d_in, w_ref);

    std::vector<float> x_data((size_t) (n_tokens * d_in));
    for (auto & v : x_data) { v = x_dist(rng); }

    std::vector<double> y_ref((size_t) (n_tokens * d_out), 0.0);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t r = 0; r < d_out; ++r) {
            double acc = 0.0;
            for (int64_t k = 0; k < d_in; ++k) {
                acc += w_ref[(size_t) (r * d_in + k)] * (double) x_data[(size_t) (t * d_in + k)];
            }
            y_ref[(size_t) (t * d_out + r)] = acc;
        }
    }

    ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, d_in, d_out);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  d_in, n_tokens);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(w, q2_bytes.data(), 0, q2_bytes.size());
    ggml_backend_tensor_set(x, x_data.data(),   0, x_data.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_status st = ggml_backend_graph_compute(backend, gf);

    std::vector<float> y_got((size_t) (n_tokens * d_out), 0.0f);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(y, y_got.data(), 0, y_got.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL [%s] Q2_0 mul_mat (%lldx%lld, n_tok=%lld): compute failed (%d)\n",
                ggml_backend_name(backend), (long long) d_in, (long long) d_out, (long long) n_tokens, (int) st);
        return false;
    }

    const metrics m = compute_metrics(y_ref, y_got);
    const bool pass = m.cosine >= 0.9999 && m.rel_mse <= 5e-4;
    printf("%s [%s] Q2_0 mul_mat (%lldx%lld, n_tok=%lld): cos=%.6f rel_mse=%.3e\n",
           pass ? "PASS" : "FAIL", ggml_backend_name(backend),
           (long long) d_in, (long long) d_out, (long long) n_tokens, m.cosine, m.rel_mse);
    return pass;
}

static bool test_backend_get_set_rows(ggml_backend_t backend, ggml_type qtype) {
    const int64_t ncols = 256;
    const int64_t nrows = 8;
    const int64_t n_sel = 4;

    std::mt19937 rng(4242 + (uint32_t) qtype);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> src_f32((size_t) (n_sel * ncols));
    for (auto & v : src_f32) { v = dist(rng); }
    std::vector<int32_t> set_idx = {5, 1, 7, 2};
    std::vector<int32_t> get_idx = {2, 5, 1, 7};

    ggml_init_params params = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * dst_q = ggml_new_tensor_2d(ctx, qtype, ncols, nrows);
    ggml_tensor * src_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, n_sel);
    ggml_tensor * idx_s = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_sel);
    ggml_tensor * idx_g = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_sel);

    ggml_tensor * snode = ggml_set_rows(ctx, dst_q, src_a, idx_s);
    ggml_tensor * gnode = ggml_get_rows(ctx, snode, idx_g);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<uint8_t> zero_q(ggml_nbytes(dst_q), 0);
    ggml_backend_tensor_set(dst_q, zero_q.data(), 0, zero_q.size());
    ggml_backend_tensor_set(src_a, src_f32.data(), 0, src_f32.size() * sizeof(float));
    ggml_backend_tensor_set(idx_s, set_idx.data(), 0, set_idx.size() * sizeof(int32_t));
    ggml_backend_tensor_set(idx_g, get_idx.data(), 0, get_idx.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, gnode);
    ggml_status st = ggml_backend_graph_compute(backend, gf);

    std::vector<float> out_f32((size_t) (n_sel * ncols), 0.0f);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(gnode, out_f32.data(), 0, out_f32.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL [%s] set_rows+get_rows %s: compute failed (%d)\n",
                ggml_backend_name(backend), ggml_type_name(qtype), (int) st);
        return false;
    }

    // Reference: quantize_row_q*_ref -> dequantize_row_q* mapped according to set_idx/get_idx
    std::vector<uint8_t> ref_q((size_t) n_sel * ggml_row_size(qtype, ncols));
    std::vector<float>   ref_deq((size_t) (n_sel * ncols));
    ggml_quantize_chunk(qtype, src_f32.data(), ref_q.data(), 0, n_sel, ncols, nullptr);
    const auto * traits = ggml_get_type_traits(qtype);
    traits->to_float(ref_q.data(), ref_deq.data(), n_sel * ncols);

    std::vector<double> expected((size_t) (n_sel * ncols));
    for (int64_t gi = 0; gi < n_sel; ++gi) {
        const int32_t row_id = get_idx[(size_t) gi];
        int32_t src_row = -1;
        for (int64_t si = 0; si < n_sel; ++si) {
            if (set_idx[(size_t) si] == row_id) {
                src_row = (int32_t) si;
                break;
            }
        }
        for (int64_t c = 0; c < ncols; ++c) {
            expected[(size_t) (gi * ncols + c)] = (double) ref_deq[(size_t) (src_row * ncols + c)];
        }
    }

    const metrics m = compute_metrics(expected, out_f32);
    const bool pass = m.cosine >= 0.99999 && m.rel_mse <= 1e-6;
    printf("%s [%s] set_rows+get_rows %s: cos=%.6f rel_mse=%.3e\n",
           pass ? "PASS" : "FAIL", ggml_backend_name(backend), ggml_type_name(qtype), m.cosine, m.rel_mse);
    return pass;
}

static int32_t sim_dp4a(int32_t a, int32_t b, int32_t c) {
    int32_t acc = c;
    for (int k = 0; k < 4; ++k) {
        const int8_t sa = (int8_t) ((a >> (8 * k)) & 0xFF);
        const int8_t sb = (int8_t) ((b >> (8 * k)) & 0xFF);
        acc += (int32_t) sa * (int32_t) sb;
    }
    return acc;
}

static bool test_host_sycl_vecdot_math() {
    struct sim_q8_1 {
        float  d;
        int8_t qs[32];
    };

    std::mt19937 rng(9001);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_int_distribution<int> bit_dist(0, 1);
    std::uniform_int_distribution<int> q2_dist(0, 3);
    std::uniform_real_distribution<float> scale_dist(-2.0f, 2.0f);

    // 1. Exact bit-unpack + dp4a verification for SYCL vec_dot_q1_0_q8_1 (QK1_0=128, QI1_0=4 chunks)
    double max_rel_q1 = 0.0, min_cos_q1 = 1.0;
    for (int trial = 0; trial < 32; ++trial) {
        test_block_q1_0 bq1{};
        const float raw_d = (trial == 0) ? 0.0f : (trial == 1 ? -1.25f : scale_dist(rng));
        bq1.d = ggml_fp32_to_fp16(raw_d);
        const double d1 = (double) ggml_fp16_to_fp32(bq1.d);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = 0;
            for (int b = 0; b < 8; ++b) {
                const int bit = (trial == 2) ? 0 : (trial == 3 ? 1 : bit_dist(rng));
                if (bit) { byte |= (uint8_t) (1u << b); }
            }
            bq1.qs[j] = byte;
        }

        sim_q8_1 y[4]{};
        for (int c = 0; c < 4; ++c) {
            y[c].d = scale_dist(rng);
            for (int j = 0; j < 32; ++j) { y[c].qs[j] = (int8_t) i8_dist(rng); }
        }

        // Exact mirror of ggml/src/ggml-sycl/vecdotq.hpp:vec_dot_q1_0_q8_1
        double sim_sum = 0.0;
        for (int iqs = 0; iqs < 4; ++iqs) {
            uint32_t v = 0;
            std::memcpy(&v, bq1.qs + iqs * 4, sizeof(uint32_t));
            int vi_bytes[8];
            for (int j = 0; j < 8; ++j) {
                const uint32_t bits4 = (v >> (j * 4)) & 0x0Fu;
                const int b0 = (bits4 & 0x01u) ? 1 : -1;
                const int b1 = (bits4 & 0x02u) ? 1 : -1;
                const int b2 = (bits4 & 0x04u) ? 1 : -1;
                const int b3 = (bits4 & 0x08u) ? 1 : -1;
                vi_bytes[j] = (b0 & 0xFF) | ((b1 & 0xFF) << 8) | ((b2 & 0xFF) << 16) | ((b3 & 0xFF) << 24);
            }
            int sumi = 0;
            for (int j = 0; j < 8; ++j) {
                int32_t u = 0;
                std::memcpy(&u, y[iqs].qs + j * 4, sizeof(int32_t));
                sumi = sim_dp4a(vi_bytes[j], u, sumi);
            }
            sim_sum += (double) ((float) d1 * y[iqs].d * (float) sumi);
        }

        double ref_sum = 0.0;
        for (int c = 0; c < 4; ++c) {
            for (int j = 0; j < 32; ++j) {
                const int idx = c * 32 + j;
                const int bit = (bq1.qs[idx / 8] >> (idx % 8)) & 1;
                const double w = bit ? d1 : -d1;
                ref_sum += w * ((double) y[c].d * (double) y[c].qs[j]);
            }
        }

        const double denom = std::fabs(ref_sum) + 1e-12;
        const double rel = std::fabs(sim_sum - ref_sum) / denom;
        if (std::fabs(ref_sum) > 1e-6) {
            max_rel_q1 = std::max(max_rel_q1, rel);
            if ((sim_sum >= 0.0) != (ref_sum >= 0.0)) { min_cos_q1 = -1.0; }
        }
    }

    // 2. Exact bit-unpack + dp4a verification for SYCL vec_dot_q2_0_q8_1 (QK2_0=64, QI2_0=2 chunks)
    double max_rel_q2 = 0.0, min_cos_q2 = 1.0;
    for (int trial = 0; trial < 32; ++trial) {
        test_block_q2_0 bq2{};
        const float raw_d = (trial == 0) ? 0.0f : (trial == 1 ? -1.25f : scale_dist(rng));
        bq2.d = ggml_fp32_to_fp16(raw_d);
        const double d2 = (double) ggml_fp16_to_fp32(bq2.d);
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = 0;
            for (int p = 0; p < 4; ++p) {
                const int q = (trial >= 2 && trial <= 5) ? (trial - 2) : q2_dist(rng);
                byte |= (uint8_t) ((q & 0x03) << (p * 2));
            }
            bq2.qs[j] = byte;
        }

        sim_q8_1 y[2]{};
        for (int c = 0; c < 2; ++c) {
            y[c].d = scale_dist(rng);
            for (int j = 0; j < 32; ++j) { y[c].qs[j] = (int8_t) i8_dist(rng); }
        }

        // Exact mirror of ggml/src/ggml-sycl/vecdotq.hpp:vec_dot_q2_0_q8_1
        double sim_sum = 0.0;
        for (int iqs = 0; iqs < 2; ++iqs) {
            const uint8_t * qs = bq2.qs + iqs * 8;
            int sumi = 0;
            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                const int v0 = ((int) ((byte >> 0) & 0x03)) - 1;
                const int v1 = ((int) ((byte >> 2) & 0x03)) - 1;
                const int v2 = ((int) ((byte >> 4) & 0x03)) - 1;
                const int v3 = ((int) ((byte >> 6) & 0x03)) - 1;
                const int vi = (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | ((v3 & 0xFF) << 24);
                int32_t u = 0;
                std::memcpy(&u, y[iqs].qs + b * 4, sizeof(int32_t));
                sumi = sim_dp4a(vi, u, sumi);
            }
            sim_sum += (double) ((float) d2 * y[iqs].d * (float) sumi);
        }

        double ref_sum = 0.0;
        for (int c = 0; c < 2; ++c) {
            for (int j = 0; j < 32; ++j) {
                const int idx = c * 32 + j;
                const int q = (bq2.qs[idx / 4] >> ((idx % 4) * 2)) & 0x03;
                const double w = (double) (q - 1) * d2;
                ref_sum += w * ((double) y[c].d * (double) y[c].qs[j]);
            }
        }

        const double denom = std::fabs(ref_sum) + 1e-12;
        const double rel = std::fabs(sim_sum - ref_sum) / denom;
        if (std::fabs(ref_sum) > 1e-6) {
            max_rel_q2 = std::max(max_rel_q2, rel);
            if ((sim_sum >= 0.0) != (ref_sum >= 0.0)) { min_cos_q2 = -1.0; }
        }
    }

    const bool pass = max_rel_q1 <= 1e-5 && max_rel_q2 <= 1e-5 && min_cos_q1 > 0.0 && min_cos_q2 > 0.0;
    printf("%s [SYCL vec_dot dp4a math] q1_0 max_rel=%.3e, q2_0 max_rel=%.3e\n",
           pass ? "PASS" : "FAIL", max_rel_q1, max_rel_q2);
    return pass;
}

static void ref_sylvester_fwht(const std::vector<double> & in, std::vector<double> & out) {
    out = in;
    const size_t n = out.size();
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += 2 * len) {
            for (size_t j = 0; j < len; ++j) {
                const double u = out[i + j];
                const double v = out[i + j + len];
                out[i + j]       = u + v;
                out[i + j + len] = u - v;
            }
        }
    }
    const double s = 1.0 / std::sqrt((double) n);
    for (auto & v : out) { v *= s; }
}

static bool test_host_sycl_fwht_math() {
    std::mt19937 rng(202607);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    bool ok = true;
    for (int warp_size : {16, 32}) {
        for (int N : {64, 128, 256, 512}) {
            std::vector<float> src((size_t) N);
            std::vector<double> src_d((size_t) N);
            for (int i = 0; i < N; ++i) {
                src[(size_t) i] = dist(rng);
                src_d[(size_t) i] = (double) src[(size_t) i];
            }

            // Exact simulation of ggml/src/ggml-sycl/fwht.cpp:k_fwht_sycl<N>
            auto run_sim = [&](const std::vector<float> & in_vec) -> std::vector<float> {
                const int el_w = N / warp_size;
                const float scale = 1.0f / std::sqrt((float) N);
                std::vector<std::vector<float>> reg((size_t) warp_size, std::vector<float>((size_t) el_w));
                for (int lane = 0; lane < warp_size; ++lane) {
                    for (int i = 0; i < el_w; ++i) {
                        reg[(size_t) lane][(size_t) i] = in_vec[(size_t) (i * warp_size + lane)] * scale;
                    }
                }
                for (int h = 1; h < warp_size; h *= 2) {
                    for (int j = 0; j < el_w; ++j) {
                        std::vector<float> prev((size_t) warp_size);
                        for (int lane = 0; lane < warp_size; ++lane) {
                            prev[(size_t) lane] = reg[(size_t) lane][(size_t) j];
                        }
                        for (int lane = 0; lane < warp_size; ++lane) {
                            const float val  = prev[(size_t) lane];
                            const float val2 = prev[(size_t) (lane ^ h)];
                            reg[(size_t) lane][(size_t) j] = (lane & h) == 0 ? val + val2 : val2 - val;
                        }
                    }
                }
                for (int h = warp_size; h < N; h *= 2) {
                    const int step = h / warp_size;
                    for (int lane = 0; lane < warp_size; ++lane) {
                        for (int j = 0; j < el_w; j += 2 * step) {
                            for (int k = 0; k < step; ++k) {
                                const float x = reg[(size_t) lane][(size_t) (j + k)];
                                const float y = reg[(size_t) lane][(size_t) (j + k + step)];
                                reg[(size_t) lane][(size_t) (j + k)]        = x + y;
                                reg[(size_t) lane][(size_t) (j + k + step)] = x - y;
                            }
                        }
                    }
                }
                std::vector<float> dst((size_t) N);
                for (int lane = 0; lane < warp_size; ++lane) {
                    for (int i = 0; i < el_w; ++i) {
                        dst[(size_t) (i * warp_size + lane)] = reg[(size_t) lane][(size_t) i];
                    }
                }
                return dst;
            };

            const std::vector<float> got1 = run_sim(src);
            const std::vector<float> got2 = run_sim(got1); // involution: H(H(x)) == x

            std::vector<double> ref_d;
            ref_sylvester_fwht(src_d, ref_d);

            double max_err = 0.0, max_inv_err = 0.0;
            for (int i = 0; i < N; ++i) {
                max_err     = std::max(max_err, std::fabs((double) got1[(size_t) i] - ref_d[(size_t) i]));
                max_inv_err = std::max(max_inv_err, std::fabs((double) got2[(size_t) i] - src_d[(size_t) i]));
            }
            const bool pass = max_err < 1e-5 && max_inv_err < 1e-5;
            printf("%s [SYCL FWHT math] WARP_SIZE=%d N=%d: max_err=%.3e inv_err=%.3e\n",
                   pass ? "PASS" : "FAIL", warp_size, N, max_err, max_inv_err);
            ok &= pass;
        }
    }
    return ok;
}

int main() {
    ggml_backend_load_all();

    std::vector<ggml_backend_t> backends;
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev) {
        if (ggml_backend_t b = ggml_backend_dev_init(gpu_dev, nullptr)) {
            backends.push_back(b);
        }
    }
    if (ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        if (ggml_backend_t b = ggml_backend_dev_init(cpu_dev, nullptr)) {
            backends.push_back(b);
        }
    }
    if (backends.empty()) {
        fprintf(stderr, "FAIL: no ggml backend available\n");
        return 1;
    }

    bool ok = true;
    for (ggml_backend_t backend : backends) {
        for (int64_t n_tok : {1, 4, 32}) {
            ok &= test_backend_q1_0_mul_mat(backend, 128, 64,  n_tok);
            ok &= test_backend_q1_0_mul_mat(backend, 256, 256, n_tok);
            ok &= test_backend_q2_0_mul_mat(backend, 64,  64,  n_tok);
            ok &= test_backend_q2_0_mul_mat(backend, 128, 64,  n_tok);
            ok &= test_backend_q2_0_mul_mat(backend, 256, 256, n_tok);
            ok &= test_backend_littlebit_graph(backend, 128, 128, 64,  n_tok, true,  false);
            ok &= test_backend_littlebit_graph(backend, 256, 80,  128, n_tok, true,  false);
            ok &= test_backend_littlebit_graph(backend, 256, 80,  128, n_tok, false, true);
        }
        ok &= test_backend_get_set_rows(backend, GGML_TYPE_Q1_0);
        ok &= test_backend_get_set_rows(backend, GGML_TYPE_Q2_0);
    }

    ok &= test_host_sycl_vecdot_math();
    ok &= test_host_sycl_fwht_math();

    const int32_t ngl = gpu_dev ? 99 : 0;
    ok &= test_e2e_littlebit_gguf(ngl);

    for (ggml_backend_t b : backends) {
        ggml_backend_free(b);
    }

    return ok ? 0 : 1;
}
