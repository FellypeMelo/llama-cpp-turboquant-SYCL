#include "fwht.hpp"
#include "dpct/helper.hpp"

#include <cmath>

template <int N>
static void k_fwht_sycl(
        const float * __restrict__ src,
        float * __restrict__ dst,
        const int64_t n_rows,
        const float scale,
        const sycl::nd_item<3> & item_ct1) {
    constexpr int warp_size = WARP_SIZE;
    static_assert(N % warp_size == 0, "FWHT size N must be divisible by WARP_SIZE");

    const int64_t r = (int64_t) item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (r >= n_rows) {
        return;
    }

    src += r * N;
    dst += r * N;

    constexpr int el_w = N / warp_size;
    float reg[el_w];
    const int lane = item_ct1.get_local_id(2);
    const auto sg = item_ct1.get_sub_group();

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        reg[i] = src[i * warp_size + lane] * scale;
    }

#pragma unroll
    for (int h = 1; h < warp_size; h *= 2) {
#pragma unroll
        for (int j = 0; j < el_w; ++j) {
            const float val  = reg[j];
            const float val2 = dpct::permute_sub_group_by_xor(sg, val, h);
            reg[j] = (lane & h) == 0 ? val + val2 : val2 - val;
        }
    }

#pragma unroll
    for (int h = warp_size; h < N; h *= 2) {
        const int step = h / warp_size;
#pragma unroll
        for (int j = 0; j < el_w; j += 2 * step) {
#pragma unroll
            for (int k = 0; k < step; ++k) {
                const float x = reg[j + k];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < el_w; ++i) {
        dst[i * warp_size + lane] = reg[i];
    }
}

template <int N>
static void launch_fwht_sycl(
        const float * src_d,
        float * dst_d,
        const int64_t rows,
        const float scale,
        dpct::queue_ptr stream) {
    constexpr int rows_per_block = 4;
    const int64_t num_blocks = (rows + rows_per_block - 1) / rows_per_block;
    const sycl::range<3> block_nums(1, (size_t) num_blocks, 1);
    const sycl::range<3> block_dims(1, rows_per_block, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                k_fwht_sycl<N>(src_d, dst_d, rows, scale, item_ct1);
            });
    });
}

bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_shape(src, dst));
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t n    = src->ne[0];
    const int64_t rows = ggml_nrows(src);
    if (rows == 0) {
        return true;
    }

    const float * src_d = (const float *) src->data;
    float *       dst_d = (float *) dst->data;
    const float   scale = 1.0f / std::sqrt((float) n);
    dpct::queue_ptr stream = ctx.stream();

    switch (n) {
        case 64:
            launch_fwht_sycl<64>(src_d, dst_d, rows, scale, stream);
            return true;
        case 128:
            launch_fwht_sycl<128>(src_d, dst_d, rows, scale, stream);
            return true;
        case 256:
            launch_fwht_sycl<256>(src_d, dst_d, rows, scale, stream);
            return true;
        case 512:
            launch_fwht_sycl<512>(src_d, dst_d, rows, scale, stream);
            return true;
        default:
            return false;
    }
}
