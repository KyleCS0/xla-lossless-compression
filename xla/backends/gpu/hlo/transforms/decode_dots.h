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
#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_DOTS_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_DOTS_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

// Matrix products whose matrix is computed elementwise from smaller packed
// weights (dequantization, lossless decompression). Shared by
// DotStrengthReduction, which decides and rewrites them, GpuAlgebraicSimplifier
// and DecodeReductionFusion.

namespace xla::gpu {

// xla_gpu_experimental_strength_reduce_decode_dots, or XLA_FORK_DECODE_DOTS=1.
// Through the PJRT C API, JAX sends DebugOptions built by its own older XLA,
// which drops the field, hence the environment variable.
bool DecodeDotsEnabled(const HloModule& module);

// True for reduce(multiply(broadcast(x), w), ...) if every reduced value is
// such a product and w is computed elementwise from other arrays. Casts and
// reshapes are looked through.
bool IsReductionOverDecodedMatrix(const HloInstruction* reduce);

// Fuses the decode into multi-output reductions over a decoded matrix, as
// created by DotStrengthReduction for a few activation rows. That pass already
// estimated that fusing is faster; PriorityFusion counts the shared decode once
// per row and can decide the opposite. Must run right before PriorityFusion.
class DecodeReductionFusion : public HloModulePass {
 public:
  absl::string_view name() const override { return "decode-reduction-fusion"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_DECODE_DOTS_H_
