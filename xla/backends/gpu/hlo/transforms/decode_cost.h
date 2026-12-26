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
#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_COST_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_COST_H_

#include <cstdint>

#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Cycles per element. XLA's op profiles have no float add/multiply entry for
// compute capability 8.6, 8.9 or 12.0 (GetProfile falls back to sm_86), so the
// sm_100 entry is used: 7 for float add/multiply, 3 (XLA's default for ops
// without a profile) for everything else. Not fitted to measurements.
inline constexpr double kFloatAddMulCycles = 7;
inline constexpr double kDefaultOpCycles = 3;

// Activations times a matrix that is decoded from fewer bytes, for example a
// weight in the lossless layout.
struct DecodedProduct {
  int64_t rows = 1;              // of the activations, e.g. prompt tokens
  int64_t elements = 0;          // of the matrix
  int64_t packed_bytes = 0;      // read from memory to decode the matrix
  int64_t decoded_bytes = 0;     // of the decoded matrix
  int64_t activation_bytes = 0;  // of all rows
  double decode_cycles = 0;      // arithmetic to decode the matrix once
  bool only_converts = false;    // a GEMM can read such a matrix by itself
};

// There are two ways to compute it:
// - decode each element inside the product, right where it is multiplied. The
//   decoded matrix never exists in memory. One kernel handles all rows.
// - decode the whole matrix into a temporary, then run the usual GEMM.
// Returns whether the first is estimated to be faster. Results can differ by
// rounding.
bool DecodeInsideProductIsFaster(
    const DecodedProduct& product,
    const stream_executor::DeviceDescription& device);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_COST_H_
