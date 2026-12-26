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
#include "xla/backends/gpu/hlo/transforms/decode_dots.h"

#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/lossless_layout.h"
#include "xla/shape_util.h"

namespace xla::gpu {
namespace {

const HloInstruction* SkipCasts(const HloInstruction* i) {
  while (HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kBitcast,
                          HloOpcode::kConvert, HloOpcode::kBitcastConvert>(i)) {
    i = i->operand(0);
  }
  return i;
}

// Ops that only compute or rearrange values and belong into the reduction
// kernel. Everything else (parameters, slices, ...) is read from memory.
bool IsPartOfDecode(const HloInstruction* i) {
  if (HloPredicateIsOp<HloOpcode::kBroadcast, HloOpcode::kBitcast,
                       HloOpcode::kReshape>(i)) {
    return true;
  }
  if (i->opcode() == HloOpcode::kConstant) {
    return ShapeUtil::IsEffectiveScalar(i->shape());
  }
  return i->IsElementwise() && i->operand_count() > 0;
}

}  // namespace

bool DecodeDotsEnabled(const HloModule& module) {
  if (module.config()
          .debug_options()
          .xla_gpu_experimental_strength_reduce_decode_dots()) {
    return true;
  }
  if (module.has_entry_computation()) {
    // Compressed parameters are only worth having if products read them
    // directly.
    const ComputationLayout& layout = module.entry_computation_layout();
    for (int64_t i = 0; i < layout.parameter_count(); ++i) {
      if (lossless::HasLosslessLayout(layout.parameter_shape(i))) return true;
    }
  }
  const char* env = std::getenv("XLA_FORK_DECODE_DOTS");
  return env != nullptr && env[0] == '1';
}

bool IsReductionOverDecodedMatrix(const HloInstruction* reduce) {
  if (reduce->opcode() != HloOpcode::kReduce ||
      reduce->HasControlDependencies()) {
    return false;
  }
  const HloInstruction* sums = reduce->to_apply()->root_instruction();
  if (!absl::c_all_of(sums->opcode() == HloOpcode::kTuple
                          ? sums->operands()
                          : HloInstruction::InstructionVector{
                                const_cast<HloInstruction*>(sums)},
                      HloPredicateIsOp<HloOpcode::kAdd>)) {
    return false;
  }
  for (int i = 0; i < reduce->operand_count() / 2; ++i) {
    const HloInstruction* product = SkipCasts(reduce->operand(i));
    if (product->opcode() != HloOpcode::kMultiply) return false;
    const HloInstruction* x = SkipCasts(product->operand(0));
    const HloInstruction* w = SkipCasts(product->operand(1));
    if (x->opcode() != HloOpcode::kBroadcast) std::swap(x, w);
    if (x->opcode() != HloOpcode::kBroadcast ||
        ShapeUtil::IsEffectiveScalar(x->operand(0)->shape()) ||
        !w->IsElementwise() || w->operand_count() < 2) {
      return false;
    }
  }
  return true;
}

absl::StatusOr<bool> DecodeReductionFusion::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  if (!DecodeDotsEnabled(*module)) return false;
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> order =
        computation->MakeInstructionPostOrder();
    std::vector<HloInstruction*> reductions;
    absl::c_copy_if(order, std::back_inserter(reductions),
                    [](const HloInstruction* i) {
                      return i->shape().IsTuple() &&
                             IsReductionOverDecodedMatrix(i);
                    });
    for (HloInstruction* reduce : reductions) {
      HloInstruction* fusion =
          computation->AddInstruction(HloInstruction::CreateFusion(
              reduce->shape(), HloInstruction::FusionKind::kInput, reduce));
      ABSL_RETURN_IF_ERROR(computation->ReplaceInstruction(reduce, fusion));
      fusion->set_called_computations_execution_thread(
          computation->execution_thread());
      // Users before operands, so that each producer is fused exactly once.
      for (auto it = order.rbegin(); it != order.rend(); ++it) {
        HloInstruction* producer = *it;
        if (producer == nullptr || producer == reduce ||
            !absl::c_linear_search(fusion->operands(), producer) ||
            !IsPartOfDecode(producer) || producer->HasControlDependencies()) {
          if (producer == reduce) *it = nullptr;  // removed above
          continue;
        }
        fusion->FuseInstruction(producer);
        if (producer->user_count() == 0) {
          ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(producer));
          *it = nullptr;
        }
      }
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla::gpu
