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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_LOSSLESS_LAYOUT_EXPANDER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_LOSSLESS_LAYOUT_EXPANDER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla::gpu {

// Views a BF16 array in the lossless layout as its bytes, or the reverse. Same
// address, no work. A custom call and not a bitcast until fusion is done,
// because layout assignment rejects bitcasts and no fusion may contain it.
inline constexpr absl::string_view kLosslessStorageTarget =
    "__gpu$losslessStorage";

// `backend_config` is a byte offset into the operand, the bytes of an array in the
// lossless layout: reads the elements that start there. Until fusion is done
// this is an array of its own and not a slice of the whole buffer, for which the
// fusion cost model counts the whole buffer.
inline constexpr absl::string_view kLosslessPlaneTarget =
    "__gpu$losslessPlane";

// Error of a program whose result cannot be stored in the lossless layout.
inline constexpr absl::string_view kLosslessDoesNotFitMessage =
    "Array does not fit the lossless layout";

// Makes entry parameters and results with the lossless layout (see
// xla/lossless_layout.h) explicit: a parameter is read through the elementwise
// computation that restores its elements, a result is written through the one
// that compresses it. All later passes see ordinary HLO, so each use of a
// parameter gets the fusion decision that suits it.
//
// The elements are restored where they are used: inside a while body, not in
// front of the loop.
//
// Must run after calls are inlined and before layout assignment.
class LosslessLayoutExpander : public HloModulePass {
 public:
  absl::string_view name() const override { return "lossless-layout-expander"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

// Turns the storage views into bitcasts and the planes into slices inside the
// fusions that read them. Must run after fusion and before copy insertion.
class LosslessStorageLowering : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "lossless-storage-lowering";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_LOSSLESS_LAYOUT_EXPANDER_H_
