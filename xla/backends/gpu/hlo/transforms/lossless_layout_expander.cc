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

#include "xla/backends/gpu/hlo/transforms/lossless_layout_expander.h"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/runtime_intrinsics.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/while_loop_simplifier.h"
#include "xla/layout_util.h"
#include "xla/literal_util.h"
#include "xla/lossless_layout.h"
#include "xla/permutation_util.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/while_util.h"
#include "xla/shape.h"
#include "xla/shape_layout.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using lossless::kBlockElements;
using lossless::kOthers;
using lossless::kWindow;

// An array whose elements are stored in `bytes`, a U8 array.
struct CompressedArray {
  HloInstruction* array;
  HloInstruction* bytes;
  Shape shape;  // with the lossless layout
};

// Adds instructions to one computation. Shapes are inferred, so the only
// failures are bugs in this file, hence the CHECKs in value().
class Builder {
 public:
  explicit Builder(HloComputation* computation) : computation_(computation) {}

  HloInstruction* Scalar(PrimitiveType type, int64_t value) {
    return computation_->AddInstruction(HloInstruction::CreateConstant(
        LiteralUtil::CreateR0<int64_t>(value).Convert(type).value()));
  }
  HloInstruction* Like(HloInstruction* like, int64_t value) {
    return MakeBroadcastHlo(Scalar(like->shape().element_type(), value), {},
                            like->shape().dimensions());
  }
  HloInstruction* Binary(HloOpcode opcode, HloInstruction* a,
                         HloInstruction* b) {
    return MakeBinaryHlo(opcode, a, b).value();
  }
  HloInstruction* Binary(HloOpcode opcode, HloInstruction* a, int64_t b) {
    return Binary(opcode, a, Like(a, b));
  }
  HloInstruction* Compare(Comparison::Direction direction, HloInstruction* a,
                          HloInstruction* b) {
    return MakeCompareHlo(direction, a, b).value();
  }
  HloInstruction* Select(HloInstruction* pred, HloInstruction* on_true,
                         HloInstruction* on_false) {
    return computation_->AddInstruction(HloInstruction::CreateTernary(
        on_true->shape(), HloOpcode::kSelect, pred, on_true, on_false));
  }
  // `size` elements of type `type`, which start at byte `offset` of `bytes`.
  HloInstruction* Plane(HloInstruction* bytes, PrimitiveType type,
                        int64_t offset, int64_t size) {
    return computation_->AddInstruction(HloInstruction::CreateCustomCall(
        ShapeUtil::MakeShapeWithDescendingLayout(type, {size}), {bytes},
        kLosslessPlaneTarget, absl::StrCat(offset)));
  }
  HloInstruction* Reshape(HloInstruction* a, absl::Span<const int64_t> dims) {
    return MakeReshapeHlo(dims, a).value();
  }
  // Repeats every element `times` times: [n] -> [n * times].
  HloInstruction* Repeat(HloInstruction* a, int64_t times) {
    const int64_t n = a->shape().dimensions(0);
    return Reshape(MakeBroadcastHlo(a, {0}, {n, times}), {n * times});
  }
  HloComputation* computation() { return computation_; }

 private:
  HloComputation* computation_;
};

std::vector<int64_t> MajorToMinor(const Layout& layout) {
  return {layout.minor_to_major().rbegin(), layout.minor_to_major().rend()};
}

// The elements of the array stored in `bytes`, elementwise in the stored order
// and then rearranged to the logical dimensions of `shape`.
HloInstruction* Restore(HloInstruction* bytes, const Shape& shape) {
  Builder b(bytes->parent());
  const int64_t n = ShapeUtil::ElementsIn(shape);
  const int64_t blocks = n / kBlockElements;
  HloInstruction* low = b.Plane(bytes, U8, 0, n);
  HloInstruction* pairs = b.Plane(bytes, U8, lossless::CodesOffset(n), n / 2);
  HloInstruction* others =
      b.Plane(bytes, U32, lossless::OthersOffset(n), blocks);
  HloInstruction* base = b.Plane(bytes, U8, lossless::BaseOffset(n), blocks);

  // Element 2i is in the low half of byte i, element 2i + 1 in the high half.
  // The shift is computed for every element, not read from a table {0, 4}:
  // multi-output fusion merges kernels that share an operand, and all arrays of
  // the program would share the table.
  HloInstruction* shifts = b.Binary(
      HloOpcode::kMultiply,
      b.computation()->AddInstruction(HloInstruction::CreateIota(
          ShapeUtil::MakeShapeWithDescendingLayout(U8, {n / 2, 2}),
          /*iota_dimension=*/1)),
      4);
  HloInstruction* code = b.Reshape(
      b.Binary(HloOpcode::kAnd,
               b.Binary(HloOpcode::kShiftRightLogical,
                        MakeBroadcastHlo(pairs, {0}, {n / 2, 2}), shifts),
               0xF),
      {n});

  HloInstruction* in_window =
      b.Binary(HloOpcode::kAdd, b.Repeat(base, kBlockElements), code);
  // Codes 12..15 select byte 0..3 of the block's word: code & 3 is the byte.
  static_assert(kWindow % kOthers == 0 && kOthers == sizeof(uint32_t));
  HloInstruction* byte_shift =
      b.Binary(HloOpcode::kMultiply,
               MakeConvertToHlo(b.Binary(HloOpcode::kAnd, code, kOthers - 1),
                                U32),
               8);
  HloInstruction* outside_window =
      MakeConvertToHlo(b.Binary(HloOpcode::kAnd,
                                b.Binary(HloOpcode::kShiftRightLogical,
                                         b.Repeat(others, kBlockElements),
                                         byte_shift),
                                0xFF),
                       U8);
  HloInstruction* exponent = MakeConvertToHlo(
      b.Select(b.Compare(Comparison::Direction::kLt, code,
                         b.Like(code, kWindow)),
               in_window, outside_window),
      U16);

  HloInstruction* low16 = MakeConvertToHlo(low, U16);
  HloInstruction* sign = b.Binary(
      HloOpcode::kShiftLeft, b.Binary(HloOpcode::kAnd, low16, 0x80), 8);
  HloInstruction* bits =
      b.Binary(HloOpcode::kOr,
               b.Binary(HloOpcode::kOr, sign,
                        b.Binary(HloOpcode::kShiftLeft, exponent, 7)),
               b.Binary(HloOpcode::kAnd, low16, 0x7F));
  HloInstruction* elements = MakeBitcastConvertToHlo(bits, BF16);

  const std::vector<int64_t> order = MajorToMinor(shape.layout());
  std::vector<int64_t> stored_dims;
  for (int64_t dim : order) stored_dims.push_back(shape.dimensions(dim));
  HloInstruction* stored = b.Reshape(elements, stored_dims);
  if (absl::c_is_sorted(order)) return stored;
  return MakeTransposeHlo(stored, InversePermutation(order)).value();
}

// The bytes of `array` in the lossless layout `layout`. The program fails at run
// time if some block cannot be stored, so no element ever changes silently.
// Makes the same choices as lossless::Compress.
absl::StatusOr<HloInstruction*> CompressToBytes(HloInstruction* array,
                                                const Layout& layout) {
  Builder b(array->parent());
  const int64_t n = ShapeUtil::ElementsIn(array->shape());
  const int64_t blocks = n / kBlockElements;
  const std::vector<int64_t> order = MajorToMinor(layout);
  if (!absl::c_is_sorted(order)) {
    ABSL_ASSIGN_OR_RETURN(array, MakeTransposeHlo(array, order));
  }
  HloInstruction* bits =
      MakeBitcastConvertToHlo(b.Reshape(array, {blocks, kBlockElements}), U16);
  HloInstruction* low = MakeConvertToHlo(
      b.Binary(HloOpcode::kOr,
               b.Binary(HloOpcode::kAnd,
                        b.Binary(HloOpcode::kShiftRightLogical, bits, 8), 0x80),
               b.Binary(HloOpcode::kAnd, bits, 0x7F)),
      U8);
  HloInstruction* exponent = MakeConvertToHlo(
      b.Binary(HloOpcode::kShiftRightLogical, bits, 7), U8);  // drops the sign

  HloInstruction* zero = b.Scalar(U8, 0);
  auto block_max = [&](HloInstruction* values) {
    return MakeReduceHlo(values, zero, {1}, HloOpcode::kMaximum);
  };
  auto block_min = [&](HloInstruction* values) {
    return MakeReduceHlo(values, b.Scalar(U8, 255), {1}, HloOpcode::kMinimum);
  };
  auto per_element = [&](HloInstruction* per_block) {
    return MakeBroadcastHlo(per_block, {0}, {blocks, kBlockElements});
  };
  auto less = [&](HloInstruction* x, HloInstruction* y) {
    return b.Compare(Comparison::Direction::kLt, x, y);
  };

  // The largest and the smallest distinct exponents of each block. If a block
  // has fewer, the rest are 0 and 255.
  std::vector<HloInstruction*> largest, smallest;
  for (int64_t i = 0; i <= kOthers; ++i) {
    HloInstruction* below = exponent;
    HloInstruction* above = exponent;
    if (i > 0) {
      below = b.Select(less(exponent, per_element(largest.back())), exponent,
                       b.Like(exponent, 0));
      above = b.Select(less(per_element(smallest.back()), exponent), exponent,
                       b.Like(exponent, 255));
    }
    ABSL_ASSIGN_OR_RETURN(HloInstruction * max, block_max(below));
    ABSL_ASSIGN_OR_RETURN(HloInstruction * min, block_min(above));
    largest.push_back(max);
    smallest.push_back(min);
  }
  // A window ending at largest[i] leaves i exponents above it. It fits if at
  // most kOthers - i are below, that is if it reaches smallest[kOthers - i].
  // Takes the first i that fits.
  HloInstruction* base = nullptr;
  for (int64_t i = kOthers; i >= 0; --i) {
    HloInstruction* start =
        b.Binary(HloOpcode::kSubtract, largest[i],
                 b.Binary(HloOpcode::kMinimum, largest[i], kWindow - 1));
    base = base == nullptr
               ? start
               : b.Select(less(smallest[kOthers - i], start), base, start);
  }

  // Distance from the start of the window, modulo 256: exponents above the
  // window and, after the wrap, those below it are all at kWindow or more. One
  // value per element for all rounds: the program runs while the array and its
  // copy are both in memory.
  HloInstruction* distance =
      b.Binary(HloOpcode::kSubtract, exponent, per_element(base));
  HloInstruction* outside_code = b.Like(distance, kWindow);
  std::vector<HloInstruction*> others;
  HloInstruction* left = distance;
  for (int64_t i = 0; i < kOthers; ++i) {
    ABSL_ASSIGN_OR_RETURN(HloInstruction * other, block_max(left));
    left = b.Select(less(distance, per_element(other)), distance,
                    b.Like(distance, 0));
    if (i + 1 < kOthers) {
      // The code of an exponent counts the others before it.
      outside_code = b.Binary(
          HloOpcode::kAdd, outside_code,
          MakeConvertToHlo(less(distance, per_element(other)), U8));
    }
    others.push_back(b.Reshape(
        b.Select(less(other, b.Like(other, kWindow)), b.Like(other, 0),
                 b.Binary(HloOpcode::kAdd, other, base)),
        {blocks, 1}));
  }
  HloInstruction* code = b.Select(less(distance, b.Like(distance, kWindow)),
                                  distance, outside_code);
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * fits,
      MakeReduceHlo(less(left, b.Like(left, kWindow)), b.Scalar(PRED, 1),
                    {0, 1}, HloOpcode::kAnd));
  auto* check = Cast<HloCustomCallInstruction>(
      b.computation()->AddInstruction(HloInstruction::CreateCustomCall(
          ShapeUtil::MakeTokenShape(), {fits}, kXlaGpuAssertCustomCallTag,
          absl::StrFormat("{error_msg = \"%s\"}", kLosslessDoesNotFitMessage),
          API_VERSION_TYPED_FFI)));
  check->set_custom_call_has_side_effect(true);

  code = b.Reshape(code, {n / 2, 2});
  auto half = [&](int64_t i) {
    return b.Reshape(
        MakeSliceHlo(code, {0, i}, {n / 2, i + 1}, {1, 1}).value(), {n / 2});
  };
  HloInstruction* pairs =
      b.Binary(HloOpcode::kOr, half(0),
               b.Binary(HloOpcode::kShiftLeft, half(1), 4));
  ABSL_ASSIGN_OR_RETURN(HloInstruction * other_bytes, MakeConcatHlo(others, 1));
  std::vector<HloInstruction*> planes = {
      b.Reshape(low, {n}), pairs, b.Reshape(other_bytes, {blocks * kOthers}),
      base};
  const int64_t padding =
      lossless::ByteSize(n) - (lossless::BaseOffset(n) + blocks);
  if (padding > 0) planes.push_back(MakeBroadcastHlo(zero, {}, {padding}));
  return MakeConcatHlo(planes, 0);
}

HloInstruction* AddStorageView(HloInstruction* operand,
                               const Shape& operand_shape, const Shape& shape) {
  return operand->parent()->AddInstruction(HloInstruction::CreateCustomCall(
      shape, {operand}, kLosslessStorageTarget, {operand_shape}));
}

// Whether element `index` of the loop state is only read by the body, which
// returns it unchanged. Then the body can read it from somewhere else.
bool IsReadOnlyInBody(const HloInstruction* loop, int64_t index) {
  auto is_element = [](const HloInstruction* user) {
    return user->opcode() == HloOpcode::kGetTupleElement &&
           !user->HasControlDependencies();
  };
  const HloInstruction* root = loop->while_body()->root_instruction();
  const HloInstruction* condition_state =
      loop->while_condition()->parameter_instruction(0);
  if (root->opcode() != HloOpcode::kTuple ||
      loop == loop->parent()->root_instruction() ||
      !absl::c_all_of(loop->users(), is_element) ||
      !absl::c_all_of(loop->while_body()->parameter_instruction(0)->users(),
                      is_element) ||
      !absl::c_all_of(condition_state->users(),
                      [&](const HloInstruction* user) {
                        return is_element(user) && user->tuple_index() != index;
                      })) {
    return false;
  }
  const HloInstruction* element = root->operand(index);
  return element->opcode() == HloOpcode::kGetTupleElement &&
         element->tuple_index() == index &&
         element->operand(0) == loop->while_body()->parameter_instruction(0);
}

// Replaces every get-tuple-element of a tuple by the element. Widening a loop
// leaves these pairs behind, and they would hide the uses of an element.
absl::Status ForwardTupleElements(HloComputation* computation) {
  for (HloInstruction* user : computation->MakeInstructionPostOrder()) {
    if (user->opcode() != HloOpcode::kGetTupleElement ||
        user->operand(0)->opcode() != HloOpcode::kTuple ||
        user->HasControlDependencies() ||
        user->operand(0)->HasControlDependencies()) {
      continue;
    }
    ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(
        user->mutable_operand(0)->mutable_operand(user->tuple_index())));
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(user));
  }
  return absl::OkStatus();
}

// Replaces the uses of `arrays`, which are in one computation, by restored
// elements. For a loop that carries an array unchanged, its bytes become part of
// the loop state instead and the body is handled the same way.
absl::Status ReplaceUses(absl::Span<const CompressedArray> arrays);

// Moves the bytes of `arrays` into `loop`. `indices` are their positions in the
// loop state. All at once: widening a loop copies its body.
absl::Status MoveIntoLoop(HloInstruction* loop,
                          absl::Span<const CompressedArray> arrays,
                          absl::Span<const int64_t> indices) {
  HloComputation* computation = loop->parent();
  // The loop returns the arrays unchanged: read them from before the loop.
  const std::vector<HloInstruction*> loop_users(loop->users().begin(),
                                                loop->users().end());
  for (HloInstruction* user : loop_users) {
    for (int64_t i = 0; i < arrays.size(); ++i) {
      if (user->tuple_index() == indices[i]) {
        ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(arrays[i].array));
      }
    }
  }
  // Cut the arrays off, so that the old state does not count as a use of them.
  std::vector<HloInstruction*> init(loop->operand(0)->operands().begin(),
                                    loop->operand(0)->operands().end());
  std::vector<HloInstruction*> bytes;
  Builder b(computation);
  for (int64_t i = 0; i < arrays.size(); ++i) {
    init[indices[i]] = MakeBroadcastHlo(b.Scalar(BF16, 0), {},
                                        arrays[i].shape.dimensions());
    bytes.push_back(arrays[i].bytes);
  }
  ABSL_RETURN_IF_ERROR(loop->ReplaceOperandWithDifferentShape(
      0, computation->AddInstruction(HloInstruction::CreateTuple(init))));

  ABSL_ASSIGN_OR_RETURN(WhileUtil::MakeInstructionsLiveInResult live_in,
                        WhileUtil::MakeInstructionsLiveIn(loop, bytes));
  loop = live_in.new_while_instr;
  // Widening leaves tuples around the old state, inside and after the loop.
  // They would count as uses of every element.
  for (HloComputation* called : {loop->while_body(), loop->while_condition()}) {
    ABSL_RETURN_IF_ERROR(ForwardTupleElements(called));
    ABSL_RETURN_IF_ERROR(HloDCE::RunOnComputation(called).status());
  }
  ABSL_RETURN_IF_ERROR(ForwardTupleElements(computation));
  if (live_in.replacement_instr->IsDead()) {
    ABSL_RETURN_IF_ERROR(
        computation->RemoveInstruction(live_in.replacement_instr));
    const std::vector<HloInstruction*> users(loop->users().begin(),
                                             loop->users().end());
    for (HloInstruction* user : users) {
      if (user->IsDead()) {  // the root has no users either
        ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(user));
      }
    }
  }

  std::vector<HloInstruction*> elements(loop->shape().tuple_shapes().size());
  const std::vector<HloInstruction*> state_users(
      loop->while_body()->parameter_instruction(0)->users().begin(),
      loop->while_body()->parameter_instruction(0)->users().end());
  for (HloInstruction* user : state_users) {
    HloInstruction*& element = elements[user->tuple_index()];
    if (element == nullptr) {
      element = user;
    } else {
      ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(element));
    }
  }
  std::vector<CompressedArray> inner;
  const int64_t old_size = init.size();
  for (int64_t i = 0; i < arrays.size(); ++i) {
    TF_RET_CHECK(elements[old_size + i] != nullptr);
    if (elements[indices[i]] == nullptr) continue;
    inner.push_back(
        {elements[indices[i]], elements[old_size + i], arrays[i].shape});
  }
  ABSL_RETURN_IF_ERROR(ReplaceUses(inner));
  // Drops the elements that carried the arrays: nothing reads them any more.
  return TryRemoveDeadWhileParams(loop).status();
}

absl::Status ReplaceUses(absl::Span<const CompressedArray> arrays) {
  if (arrays.empty()) return absl::OkStatus();
  HloComputation* computation = arrays[0].array->parent();
  absl::flat_hash_map<const HloInstruction*, const CompressedArray*> by_array;
  for (const CompressedArray& array : arrays) by_array[array.array] = &array;

  std::vector<HloInstruction*> loops;
  for (HloInstruction* instruction : computation->MakeInstructionPostOrder()) {
    // Both are replaced, which would lose their control dependencies.
    if (instruction->opcode() == HloOpcode::kWhile &&
        instruction->operand(0)->opcode() == HloOpcode::kTuple &&
        !instruction->HasControlDependencies() &&
        !instruction->operand(0)->HasControlDependencies()) {
      loops.push_back(instruction);
    }
  }
  for (HloInstruction* loop : loops) {
    std::vector<CompressedArray> carried;
    std::vector<int64_t> indices;
    for (int64_t i = 0; i < loop->operand(0)->operand_count(); ++i) {
      auto it = by_array.find(loop->operand(0)->operand(i));
      if (it == by_array.end() || !IsReadOnlyInBody(loop, i)) continue;
      carried.push_back(*it->second);
      indices.push_back(i);
    }
    if (carried.empty()) continue;
    ABSL_RETURN_IF_ERROR(MoveIntoLoop(loop, carried, indices));
  }

  for (const auto& [array, bytes, shape] : arrays) {
    std::vector<HloInstruction*> users;
    for (HloInstruction* user : array->users()) {
      if (user->IsCustomCall(kLosslessStorageTarget)) continue;
      // A loop body that passes the array on.
      if (user == computation->root_instruction() &&
          user->opcode() == HloOpcode::kTuple &&
          !computation->IsEntryComputation() &&
          array->opcode() == HloOpcode::kGetTupleElement &&
          user->OperandIndices(array).size() == 1 &&
          user->OperandIndices(array)[0] == array->tuple_index()) {
        continue;
      }
      users.push_back(user);
    }
    // The result of the program, if a loop returned the array unchanged.
    const bool is_result = array == computation->root_instruction();
    if (users.empty() && !is_result) continue;
    HloInstruction* restored = Restore(bytes, shape);
    if (is_result) computation->set_root_instruction(restored);
    for (HloInstruction* user : users) {
      ABSL_RETURN_IF_ERROR(array->ReplaceUseWith(user, restored));
    }
  }
  return absl::OkStatus();
}

// Reads a plane as a slice of the whole buffer, inside each fusion that uses it.
absl::Status LowerPlane(HloInstruction* plane) {
  HloComputation* computation = plane->parent();
  HloInstruction* buffer = plane->mutable_operand(0);
  int64_t offset;
  TF_RET_CHECK(absl::SimpleAtoi(plane->raw_backend_config_string(), &offset));
  const PrimitiveType type = plane->shape().element_type();
  const int64_t width = ShapeUtil::ByteSizeOfPrimitiveType(type);
  if (type != U8) {
    buffer = computation->AddInstruction(HloInstruction::CreateBitcast(
        ShapeUtil::MakeShapeWithDescendingLayout(
            type, {buffer->shape().dimensions(0) / width}),
        buffer));
  }
  const int64_t start = offset / width;
  HloInstruction* slice =
      computation->AddInstruction(HloInstruction::CreateSlice(
          plane->shape(), buffer, {start}, {start + plane->shape().dimensions(0)},
          /*strides=*/{1}));
  const std::vector<HloInstruction*> users(plane->users().begin(),
                                           plane->users().end());
  ABSL_RETURN_IF_ERROR(plane->ReplaceAllUsesWith(slice));
  for (HloInstruction* user : users) {
    if (user->IsLoopFusion() || user->IsInputFusion()) {
      user->FuseInstruction(slice);
    }
  }
  if (slice->IsDead()) {
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(slice));
  }
  return computation->RemoveInstruction(plane);
}

}  // namespace

absl::StatusOr<bool> LosslessLayoutExpander::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  HloComputation* entry = module->entry_computation();
  const ComputationLayout& layout = module->entry_computation_layout();

  std::vector<std::pair<HloInstruction*, Shape>> parameters;
  for (int64_t i = 0; i < layout.parameter_count(); ++i) {
    const Shape& shape = layout.parameter_shape(i);
    if (lossless::HasLosslessLayout(shape)) {
      parameters.push_back({entry->parameter_instruction(i), shape});
    }
  }
  const Shape& result = layout.result_shape();
  std::vector<int64_t> outputs;  // tuple indices, or {-1} for an array result
  if (lossless::HasLosslessLayout(result)) {
    outputs.push_back(-1);
  } else if (result.IsTuple()) {
    for (int64_t i = 0; i < result.tuple_shapes().size(); ++i) {
      if (lossless::HasLosslessLayout(result.tuple_shapes(i))) {
        outputs.push_back(i);
      }
    }
  }
  auto is_nested = [](const Shape& shape) {
    return shape.IsTuple() && lossless::ContainsLosslessLayout(shape);
  };
  if (absl::c_any_of(layout.parameter_layouts(),
                     [&](const auto& l) { return is_nested(l.shape()); }) ||
      (result.IsTuple() && absl::c_any_of(result.tuple_shapes(), is_nested))) {
    return Unimplemented(
        "The lossless layout is not implemented inside nested tuples.");
  }
  if (parameters.empty() && outputs.empty()) return false;
  if (module->config().num_partitions() > 1) {
    return Unimplemented(
        "The lossless layout is not implemented for partitioned programs.");
  }

  // Parameters before results, so that a result that is a parameter with
  // another layout is compressed from its restored elements.
  std::vector<CompressedArray> arrays;
  for (const auto& [parameter, shape] : parameters) {
    if (parameter->IsDead()) continue;  // the root is not dead
    HloInstruction* bytes = AddStorageView(
        parameter, shape,
        ShapeUtil::MakeShapeWithDescendingLayout(
            U8, {ShapeUtil::ByteSizeOf(shape)}));
    arrays.push_back({parameter, bytes, shape});
  }
  ABSL_RETURN_IF_ERROR(ReplaceUses(arrays));
  for (int64_t output : outputs) {
    HloInstruction* root = entry->root_instruction();
    if (output >= 0 && root->opcode() != HloOpcode::kTuple) {
      std::vector<HloInstruction*> elements;
      for (int64_t i = 0; i < root->shape().tuple_shapes().size(); ++i) {
        ABSL_ASSIGN_OR_RETURN(HloInstruction * element,
                              MakeGetTupleElementHlo(root, i));
        elements.push_back(element);
      }
      root = entry->AddInstruction(HloInstruction::CreateTuple(elements));
      entry->set_root_instruction(root);
    }
    HloInstruction* array = output < 0 ? root : root->mutable_operand(output);
    const Shape& shape = output < 0 ? result : result.tuple_shapes(output);
    ABSL_ASSIGN_OR_RETURN(HloInstruction * bytes,
                          CompressToBytes(array, shape.layout()));
    HloInstruction* compressed = AddStorageView(
        bytes, ShapeUtil::MakeShapeWithDescendingLayout(
                   U8, bytes->shape().dimensions()),
        shape);
    if (output < 0) {
      entry->set_root_instruction(compressed);
    } else {
      ABSL_RETURN_IF_ERROR(root->ReplaceOperandWith(output, compressed));
    }
  }
  return true;
}

absl::StatusOr<bool> LosslessStorageLowering::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    for (HloInstruction* call : computation->MakeInstructionPostOrder()) {
      if (call->IsCustomCall(kLosslessStorageTarget)) {
        ABSL_RETURN_IF_ERROR(computation->ReplaceWithNewInstruction(
            call, HloInstruction::CreateBitcast(call->shape(),
                                                call->mutable_operand(0))));
        changed = true;
      } else if (call->IsCustomCall(kLosslessPlaneTarget)) {
        ABSL_RETURN_IF_ERROR(LowerPlane(call));
        changed = true;
      }
    }
  }
  return changed;
}

}  // namespace xla::gpu
