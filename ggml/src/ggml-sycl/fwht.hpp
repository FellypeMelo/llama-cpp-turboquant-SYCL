#pragma once

#include "common.hpp"

// Returns true if the Fast Walsh-Hadamard transform kernel handled dst = H * src.
bool ggml_sycl_op_fwht(ggml_backend_sycl_context & ctx, const ggml_tensor * src, ggml_tensor * dst);
