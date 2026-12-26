/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#include "xla/backends/gpu/hlo/transforms/decode_cost.h"

#include <algorithm>
#include <cstdint>

#include "absl/log/log.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

//   inside = packed bytes / bandwidth + cycles * (decode once + rows * fma)
//   before = decode into a temporary (written to memory only if it does not fit
//            in the L2 cache) + GEMM limited by its bytes or its flops
// The estimate of the first is pessimistic (no overlap of memory and compute)
// and that of the second optimistic (full overlap), so that an uncertain case
// keeps XLA's usual behaviour.
bool DecodeInsideProductIsFaster(
    const DecodedProduct& product,
    const stream_executor::DeviceDescription& device) {
  // Every thread block walks all activation rows once per matrix row. Once they
  // no longer fit in the core's L1 cache, the fused kernel slows down 2.1-3.4x
  // (measured, one change: same program with bf16 vs f32 activations). L1 and
  // shared memory are the same storage, of which CUDA keeps 28 KB that cannot
  // be configured as shared memory (100 of 128 KB on consumer Ampere, Ada and
  // Blackwell, 228 of 256 KB on H100). Past that size the estimate of the fused
  // kernel is doubled, the low end of the measured slowdown: a slower fused
  // kernel can still beat writing the decoded matrix to memory.
  constexpr int64_t kL1NotShareable = 28 * 1024;
  constexpr double kL1MissSlowdown = 2.0;
  const bool misses_l1 =
      product.rows > 1 && product.activation_bytes >=
                              device.shared_memory_per_core() + kL1NotShareable;
  const double bandwidth = device.memory_bandwidth();
  const double cycles_per_s = 2.0 * device.core_count() *
                              device.fpus_per_core() *
                              device.clock_rate_ghz() * 1e9;
  if (bandwidth <= 0 || cycles_per_s <= 0) return false;
  const double fma_cycles = 2 * kFloatAddMulCycles + kDefaultOpCycles;
  const double inside_cycles =
      product.decode_cycles + product.rows * fma_cycles * product.elements;
  const double inside =
      (misses_l1 ? kL1MissSlowdown : 1.0) *
      (product.packed_bytes / bandwidth + inside_cycles / cycles_per_s);
  const double gemm_compute =
      2.0 * product.rows * product.elements / cycles_per_s;
  double before;
  if (product.only_converts) {
    // The GEMM emitters read such weights directly.
    before = std::max(product.packed_bytes / bandwidth, gemm_compute);
  } else {
    const double spill = product.decoded_bytes > device.l2_cache_size()
                             ? product.decoded_bytes / bandwidth
                             : 0;
    before = std::max(product.packed_bytes / bandwidth + spill,
                      product.decode_cycles / cycles_per_s) +
             std::max(product.decoded_bytes / bandwidth, gemm_compute);
  }
  VLOG(2) << "decode: rows=" << product.rows
          << " elements=" << product.elements
          << " packed_bytes=" << product.packed_bytes
          << " inside_us=" << inside * 1e6 << " before_us=" << before * 1e6;
  return inside < before;
}

}  // namespace xla::gpu
