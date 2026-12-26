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
#include <cstring>
#include <iterator>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/runtime_intrinsics.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/lossless_layout.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// The elements of a BF16 literal in the order in which `layout` stores them.
std::vector<uint16_t> StoredOrder(const Literal& literal, const Layout& layout) {
  Layout plain = LayoutUtil::MakeLayout(layout.minor_to_major());
  Literal ordered = literal.Relayout(plain);
  std::vector<uint16_t> bits(ShapeUtil::ElementsIn(literal.shape()));
  std::memcpy(bits.data(), ordered.untyped_data(), bits.size() * 2);
  return bits;
}

// Stands for the memory of a buffer: views it as bytes, or bytes as an array,
// with the reference implementation on the host.
absl::StatusOr<Literal> StorageView(const HloInstruction* call,
                                    absl::Span<const Literal* const> operands) {
  if (call->IsCustomCall(kXlaGpuAssertCustomCallTag)) {
    EXPECT_TRUE(operands[0]->Get<bool>({}));
    return LiteralUtil::CreateToken();
  }
  if (call->IsCustomCall(kLosslessPlaneTarget)) {
    int64_t offset;
    EXPECT_TRUE(absl::SimpleAtoi(call->raw_backend_config_string(), &offset));
    Literal result(call->shape());
    EXPECT_LE(offset + result.size_bytes(), operands[0]->size_bytes());
    std::memcpy(result.untyped_data(),
                static_cast<const char*>(operands[0]->untyped_data()) + offset,
                result.size_bytes());
    return result;
  }
  EXPECT_TRUE(call->IsCustomCall(kLosslessStorageTarget));
  const auto* view = Cast<HloCustomCallInstruction>(call);
  const Shape& from = view->operand_shapes_with_layout()[0];
  const Shape& to = call->shape();
  if (lossless::HasLosslessLayout(from)) {
    Literal result(ShapeUtil::MakeShapeWithDescendingLayout(
        to.element_type(), to.dimensions()));
    EXPECT_EQ(result.size_bytes(), ShapeUtil::ByteSizeOf(from));
    EXPECT_TRUE(lossless::Compress(
        StoredOrder(*operands[0], from.layout()),
        absl::MakeSpan(static_cast<uint8_t*>(result.untyped_data()),
                       result.size_bytes())));
    return result;
  }
  EXPECT_TRUE(lossless::HasLosslessLayout(to));
  EXPECT_EQ(operands[0]->size_bytes(), ShapeUtil::ByteSizeOf(to));
  Literal stored(ShapeUtil::MakeShapeWithDenseLayout(
      BF16, to.dimensions(), to.layout().minor_to_major()));
  lossless::Decompress(
      absl::MakeConstSpan(
          static_cast<const uint8_t*>(operands[0]->untyped_data()),
          operands[0]->size_bytes()),
      absl::MakeSpan(static_cast<uint16_t*>(stored.untyped_data()),
                     ShapeUtil::ElementsIn(to)));
  return stored.Relayout(LayoutUtil::GetDefaultLayoutForShape(to));
}

Literal Weights(absl::Span<const int64_t> dims, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0, 0.02);
  Literal literal(ShapeUtil::MakeShapeWithDescendingLayout(BF16, dims));
  for (bfloat16& x : literal.data<bfloat16>()) x = bfloat16(normal(rng));
  literal.data<bfloat16>()[7] = bfloat16(0.0f);
  literal.data<bfloat16>()[23] = bfloat16(-0.0f);
  literal.data<bfloat16>()[42] = bfloat16(1e-38f);
  return literal;
}

class LosslessLayoutExpanderTest : public HloHardwareIndependentTestBase {
 protected:
  // Expands `hlo` and checks that it computes the same as before, bit by bit.
  // Returns the expanded module.
  std::unique_ptr<VerifiedHloModule> ExpandAndCompare(
      absl::string_view hlo, std::vector<Literal> arguments) {
    auto module = ParseAndReturnVerifiedModule(hlo).value();
    std::vector<const Literal*> pointers;
    for (const Literal& argument : arguments) pointers.push_back(&argument);
    Literal expected =
        HloEvaluator().Evaluate(*module, pointers).value();
    EXPECT_TRUE(LosslessLayoutExpander().Run(module.get()).value());
    EXPECT_TRUE(verifier().Run(module.get()).status().ok());
    HloEvaluator evaluator;
    evaluator.set_custom_call_handler(StorageView);
    Literal actual = evaluator.Evaluate(*module, pointers).value();
    EXPECT_TRUE(LiteralTestUtil::Equal(expected, actual));
    return module;
  }
};

TEST_F(LosslessLayoutExpanderTest, IgnoresOtherModules) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule m, entry_computation_layout={(bf16[4,64]{0,1})->bf16[4,64]{1,0}}
ENTRY main { ROOT p = bf16[4,64] parameter(0) })")
                    .value();
  EXPECT_FALSE(LosslessLayoutExpander().Run(module.get()).value());
}

TEST_F(LosslessLayoutExpanderTest, RestoresAndCompressesEveryOrder) {
  for (absl::string_view hlo : {
           R"(
HloModule m, entry_computation_layout={(bf16[6,64,8]{2,1,0:T(64)(12,4)})->bf16[6,64,8]{2,1,0}}
ENTRY main { ROOT p = bf16[6,64,8] parameter(0) })",
           R"(
HloModule m, entry_computation_layout={(bf16[6,64,8]{0,2,1:T(64)(12,4)})->bf16[6,64,8]{2,1,0}}
ENTRY main { ROOT p = bf16[6,64,8] parameter(0) })",
           R"(
HloModule m, entry_computation_layout={(bf16[6,64,8]{2,1,0})->bf16[6,64,8]{2,1,0:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[6,64,8] parameter(0) })",
           R"(
HloModule m, entry_computation_layout={(bf16[6,64,8]{2,1,0})->bf16[6,64,8]{1,0,2:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[6,64,8] parameter(0) })",
           R"(
HloModule m, entry_computation_layout={(bf16[6,64,8]{0,1,2:T(64)(12,4)})->bf16[6,64,8]{1,0,2:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[6,64,8] parameter(0) })"}) {
    std::vector<Literal> arguments;
    arguments.push_back(Weights({6, 64, 8}, 1));
    ExpandAndCompare(hlo, std::move(arguments));
  }
}

TEST_F(LosslessLayoutExpanderTest, CompressesOneElementOfATuple) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({4, 64}, 2));
  auto module = ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[4,64]{1,0})->(bf16[4,64]{1,0}, bf16[4,64]{0,1:T(64)(12,4)})}
ENTRY main {
  p = bf16[4,64] parameter(0)
  n = bf16[4,64] negate(p)
  ROOT t = (bf16[4,64], bf16[4,64]) tuple(n, n)
})",
                                 std::move(arguments));
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kNegate);
  EXPECT_TRUE(root->operand(1)->IsCustomCall(kLosslessStorageTarget));
}

// The loop must carry the compressed bytes and restore the elements inside.
TEST_F(LosslessLayoutExpanderTest, RestoresInsideLoops) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64, 64}, 3));
  arguments.push_back(Weights({64}, 4).Reshape({64}).value());
  auto module = ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[64,64]{0,1:T(64)(12,4)}, bf16[64]{0})->(bf16[64]{0}, bf16[64,64]{1,0})}
inner_body {
  s = (s32[], bf16[64], bf16[64,64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  x = bf16[64] get-tuple-element(s), index=1
  w = bf16[64,64] get-tuple-element(s), index=2
  one = s32[] constant(1)
  next = s32[] add(i, one)
  y = bf16[64] dot(w, x), lhs_contracting_dims={0}, rhs_contracting_dims={0}
  ROOT t = (s32[], bf16[64], bf16[64,64]) tuple(next, y, w)
}
inner_cond {
  s = (s32[], bf16[64], bf16[64,64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(2)
  ROOT c = pred[] compare(i, limit), direction=LT
}
body {
  s = (s32[], bf16[64,64], bf16[64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  w = bf16[64,64] get-tuple-element(s), index=1
  x = bf16[64] get-tuple-element(s), index=2
  one = s32[] constant(1)
  zero = s32[] constant(0)
  next = s32[] add(i, one)
  init = (s32[], bf16[64], bf16[64,64]) tuple(zero, x, w)
  loop = (s32[], bf16[64], bf16[64,64]) while(init), condition=inner_cond, body=inner_body
  y = bf16[64] get-tuple-element(loop), index=1
  z = bf16[64] dot(w, y), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT t = (s32[], bf16[64,64], bf16[64]) tuple(next, w, z)
}
cond {
  s = (s32[], bf16[64,64], bf16[64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(3)
  ROOT c = pred[] compare(i, limit), direction=LT
}
ENTRY main {
  w = bf16[64,64] parameter(0)
  x = bf16[64] parameter(1)
  zero = s32[] constant(0)
  init = (s32[], bf16[64,64], bf16[64]) tuple(zero, w, x)
  loop = (s32[], bf16[64,64], bf16[64]) while(init), condition=cond, body=body
  y = bf16[64] get-tuple-element(loop), index=2
  after = bf16[64,64] get-tuple-element(loop), index=1
  ROOT t = (bf16[64], bf16[64,64]) tuple(y, after)
})",
                                 std::move(arguments));
  ASSERT_TRUE(module->RemoveUnusedComputations().ok());
  int loops = 0;
  for (const HloComputation* computation : module->computations()) {
    for (const HloInstruction* loop : computation->instructions()) {
      if (loop->opcode() != HloOpcode::kWhile) continue;
      ++loops;
      EXPECT_TRUE(absl::c_none_of(
          loop->shape().tuple_shapes(),
          [](const Shape& s) { return s.dimensions().size() == 2; }))
          << loop->ToString();
    }
  }
  EXPECT_EQ(loops, 2);
}

// The program returns an element of the loop state directly, not in a tuple.
TEST_F(LosslessLayoutExpanderTest, RestoresInsideALoopThatIsTheResult) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64, 64}, 7));
  arguments.push_back(Weights({64}, 8).Reshape({64}).value());
  auto module = ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[64,64]{1,0:T(64)(12,4)}, bf16[64]{0})->bf16[64]{0}}
body {
  s = (s32[], bf16[64], bf16[64,64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  x = bf16[64] get-tuple-element(s), index=1
  w = bf16[64,64] get-tuple-element(s), index=2
  one = s32[] constant(1)
  next = s32[] add(i, one)
  y = bf16[64] dot(w, x), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT t = (s32[], bf16[64], bf16[64,64]) tuple(next, y, w)
}
cond {
  s = (s32[], bf16[64], bf16[64,64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(3)
  ROOT c = pred[] compare(i, limit), direction=LT
}
ENTRY main {
  w = bf16[64,64] parameter(0)
  x = bf16[64] parameter(1)
  zero = s32[] constant(0)
  init = (s32[], bf16[64], bf16[64,64]) tuple(zero, x, w)
  loop = (s32[], bf16[64], bf16[64,64]) while(init), condition=cond, body=body
  ROOT y = bf16[64] get-tuple-element(loop), index=1
})",
                                 std::move(arguments));
  for (const HloInstruction* instruction :
       module->entry_computation()->instructions()) {
    if (instruction->opcode() != HloOpcode::kWhile) continue;
    EXPECT_TRUE(absl::c_none_of(
        instruction->shape().tuple_shapes(),
        [](const Shape& s) { return s.dimensions().size() == 2; }))
        << instruction->ToString();
  }
}

// The condition reads the array and the loop changes it: no rewrite, same
// result.
TEST_F(LosslessLayoutExpanderTest, KeepsLoopsThatNeedTheArray) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64}, 5));
  ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[64]{0:T(64)(12,4)})->bf16[64]{0}}
body {
  s = (bf16[64], s32[]) parameter(0)
  w = bf16[64] get-tuple-element(s), index=0
  i = s32[] get-tuple-element(s), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  d = bf16[64] add(w, w)
  ROOT t = (bf16[64], s32[]) tuple(d, next)
}
cond {
  s = (bf16[64], s32[]) parameter(0)
  w = bf16[64] get-tuple-element(s), index=0
  first = bf16[1] slice(w), slice={[0:1]}
  f = bf16[] reshape(first)
  big = bf16[] constant(100)
  small = pred[] compare(f, big), direction=LT
  i = s32[] get-tuple-element(s), index=1
  limit = s32[] constant(4)
  more = pred[] compare(i, limit), direction=LT
  ROOT c = pred[] and(small, more)
}
ENTRY main {
  w = bf16[64] parameter(0)
  zero = s32[] constant(0)
  init = (bf16[64], s32[]) tuple(w, zero)
  loop = (bf16[64], s32[]) while(init), condition=cond, body=body
  ROOT y = bf16[64] get-tuple-element(loop), index=0
})",
                   std::move(arguments));
}

// The loop returns the array unchanged and the program returns that.
TEST_F(LosslessLayoutExpanderTest, RestoresAResultThatWentThroughALoop) {
  constexpr absl::string_view kHlo = R"(
HloModule m, entry_computation_layout={(bf16[64]{0:T(64)(12,4)}, f32[])->bf16[64]{0}}
body {
  s = (s32[], bf16[64], f32[]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  w = bf16[64] get-tuple-element(s), index=1
  f = f32[] get-tuple-element(s), index=2
  one = s32[] constant(1)
  next = s32[] add(i, one)
  first = bf16[1] slice(w), slice={[5:6]}
  e = bf16[] reshape(first)
  ef = f32[] convert(e)
  g = f32[] add(f, ef)
  ROOT t = (s32[], bf16[64], f32[]) tuple(next, w, g)
}
cond {
  s = (s32[], bf16[64], f32[]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(3)
  ROOT c = pred[] compare(i, limit), direction=LT
}
ENTRY main {
  w = bf16[64] parameter(0)
  f = f32[] parameter(1)
  zero = s32[] constant(0)
  init = (s32[], bf16[64], f32[]) tuple(zero, w, f)
  loop = (s32[], bf16[64], f32[]) while(init), condition=cond, body=body
  ROOT y = bf16[64] get-tuple-element(loop), index=1
})";
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64}, 9));
  arguments.push_back(LiteralUtil::CreateR0<float>(1));
  auto module = ExpandAndCompare(kHlo, std::move(arguments));
  EXPECT_NE(module->entry_computation()->root_instruction()->opcode(),
            HloOpcode::kParameter);
}

// A loop whose state has to wait for something else keeps doing so.
TEST_F(LosslessLayoutExpanderTest, KeepsControlDependencies) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64}, 10));
  arguments.push_back(LiteralUtil::CreateR0<float>(1));
  auto module = ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[64]{0:T(64)(12,4)}, f32[])->(bf16[64]{0}, f32[])}
body {
  s = (s32[], bf16[64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  w = bf16[64] get-tuple-element(s), index=1
  one = s32[] constant(1)
  next = s32[] add(i, one)
  ROOT t = (s32[], bf16[64]) tuple(next, w)
}
cond {
  s = (s32[], bf16[64]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(3)
  ROOT c = pred[] compare(i, limit), direction=LT
}
ENTRY main {
  w = bf16[64] parameter(0)
  f = f32[] parameter(1)
  first = f32[] negate(f)
  pair = (f32[], f32[]) tuple(f, first)
  second = f32[] get-tuple-element(pair), index=0, control-predecessors={first}
  zero = s32[] constant(0)
  init = (s32[], bf16[64]) tuple(zero, w), control-predecessors={first}
  loop = (s32[], bf16[64]) while(init), condition=cond, body=body
  y = bf16[64] get-tuple-element(loop), index=1
  ROOT r = (bf16[64], f32[]) tuple(y, second)
})",
                                 std::move(arguments));
  int controlled = 0;
  for (const HloInstruction* i : module->entry_computation()->instructions()) {
    controlled += !i->control_predecessors().empty();
  }
  EXPECT_EQ(controlled, 2);
}

// The loop is rewritten, but not the unrelated tuple that has to wait.
TEST_F(LosslessLayoutExpanderTest, KeepsControlDependenciesOutsideTheLoop) {
  std::vector<Literal> arguments;
  arguments.push_back(Weights({64}, 12));
  arguments.push_back(LiteralUtil::CreateR0<float>(1));
  auto module = ExpandAndCompare(R"(
HloModule m, entry_computation_layout={(bf16[64]{0:T(64)(12,4)}, f32[])->(f32[], f32[])}
body {
  s = (s32[], bf16[64], f32[]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  w = bf16[64] get-tuple-element(s), index=1
  f = f32[] get-tuple-element(s), index=2
  one = s32[] constant(1)
  next = s32[] add(i, one)
  first = bf16[1] slice(w), slice={[5:6]}
  e = bf16[] reshape(first)
  ef = f32[] convert(e)
  g = f32[] add(f, ef)
  ROOT t = (s32[], bf16[64], f32[]) tuple(next, w, g)
}
cond {
  s = (s32[], bf16[64], f32[]) parameter(0)
  i = s32[] get-tuple-element(s), index=0
  limit = s32[] constant(3)
  ROOT c = pred[] compare(i, limit), direction=LT
}
ENTRY main {
  w = bf16[64] parameter(0)
  f = f32[] parameter(1)
  n = f32[] negate(f)
  pair = (f32[], f32[]) tuple(f, n), control-predecessors={n}
  second = f32[] get-tuple-element(pair), index=0
  zero = s32[] constant(0)
  init = (s32[], bf16[64], f32[]) tuple(zero, w, f)
  loop = (s32[], bf16[64], f32[]) while(init), condition=cond, body=body
  y = f32[] get-tuple-element(loop), index=2
  ROOT r = (f32[], f32[]) tuple(y, second)
})",
                                 std::move(arguments));
  const HloInstruction* second =
      module->entry_computation()->GetInstructionWithName("second");
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->operand(0)->control_predecessors().size(), 1);
}

TEST_F(LosslessLayoutExpanderTest, RejectsNestedTuples) {
  for (absl::string_view hlo : {R"(
HloModule m, entry_computation_layout={((bf16[64]{0:T(64)(12,4)}))->bf16[64]{0}}
ENTRY main {
  p = (bf16[64]) parameter(0)
  ROOT w = bf16[64] get-tuple-element(p), index=0
})",
                                R"(
HloModule m, entry_computation_layout={(bf16[64]{0})->((bf16[64]{0:T(64)(12,4)}))}
ENTRY main {
  p = bf16[64] parameter(0)
  t = (bf16[64]) tuple(p)
  ROOT r = ((bf16[64])) tuple(t)
})"}) {
    auto module = ParseAndReturnVerifiedModule(hlo).value();
    EXPECT_EQ(LosslessLayoutExpander().Run(module.get()).status().code(),
              absl::StatusCode::kUnimplemented);
  }
}

// Four exponents below the window fit, a fifth has no code.
TEST_F(LosslessLayoutExpanderTest, FailsIfABlockDoesNotFit) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule m, entry_computation_layout={(bf16[4,64]{1,0})->bf16[4,64]{1,0:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[4,64] parameter(0) })")
                    .value();
  ASSERT_TRUE(LosslessLayoutExpander().Run(module.get()).value());
  const HloInstruction* check = nullptr;
  for (const HloInstruction* i : module->entry_computation()->instructions()) {
    if (i->IsCustomCall(kXlaGpuAssertCustomCallTag)) check = i;
  }
  ASSERT_NE(check, nullptr);
  EXPECT_TRUE(check->HasSideEffect());
  for (int others : {4, 5}) {
    Literal argument = Weights({4, 64}, 6);
    // One block with the exponents 200..189, and `others` smaller ones.
    for (int i = 0; i < 64; ++i) {
      const int exponent = i < others ? 10 * i : 200 - i % 12;
      argument.data<bfloat16>()[64 + i] =
          absl::bit_cast<bfloat16>(static_cast<uint16_t>(exponent << 7));
    }
    Literal fits =
        HloEvaluator()
            .Evaluate(check->operand(0), /*precomputed_analyses=*/{},
                      /*recursively_evaluate_nonconstant_operands=*/true,
                      {{module->entry_computation()->parameter_instruction(0),
                        &argument}})
            .value();
    EXPECT_EQ(fits.Get<bool>({}), others == 4);
  }
}

// The program and the reference implementation agree on which blocks fit and on
// every byte, for blocks with any number of exponents at any distance.
TEST_F(LosslessLayoutExpanderTest, CompressesLikeTheReference) {
  std::mt19937 rng(11);
  auto random_block = [&]() {
    const int count = 1 + rng() % 18;
    const int range = count + rng() % 24;
    const int lowest = rng() % 8 == 0 ? 0 : rng() % (256 - range);
    std::vector<int> exponents(count);
    for (int& e : exponents) e = lowest + rng() % range;
    std::vector<uint16_t> block(64);
    for (uint16_t& bits : block) {
      bits = exponents[rng() % count] << 7 | (rng() & 0x807F);
    }
    return block;
  };
  std::vector<uint16_t> fitting;
  std::vector<std::vector<uint16_t>> others;
  std::vector<uint8_t> buffer(lossless::ByteSize(64));
  while (fitting.size() < 2000 * 64 || others.size() < 100) {
    std::vector<uint16_t> block = random_block();
    if (lossless::Compress(block, absl::MakeSpan(buffer))) {
      if (fitting.size() < 2000 * 64) absl::c_copy(block, std::back_inserter(fitting));
    } else if (others.size() < 100) {
      others.push_back(block);
    }
  }

  // Evaluates `operand` of the assertion or of the final storage view.
  auto evaluate = [&](absl::Span<const uint16_t> elements, bool bytes) {
    const int64_t n = elements.size();
    auto module =
        ParseAndReturnVerifiedModule(
            absl::StrFormat(R"(
HloModule m, entry_computation_layout={(bf16[%d]{0})->bf16[%d]{0:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[%d] parameter(0) })",
                            n, n, n))
            .value();
    EXPECT_TRUE(LosslessLayoutExpander().Run(module.get()).value());
    const HloInstruction* target = nullptr;
    for (const HloInstruction* i :
         module->entry_computation()->instructions()) {
      if (i->IsCustomCall(bytes ? kLosslessStorageTarget
                                : kXlaGpuAssertCustomCallTag)) {
        target = i->operand(0);
      }
    }
    Literal argument(ShapeUtil::MakeShape(BF16, {n}));
    std::memcpy(argument.untyped_data(), elements.data(), n * 2);
    return HloEvaluator()
        .Evaluate(target, /*precomputed_analyses=*/{},
                  /*recursively_evaluate_nonconstant_operands=*/true,
                  {{module->entry_computation()->parameter_instruction(0),
                    &argument}})
        .value();
  };
  EXPECT_TRUE(evaluate(fitting, /*bytes=*/false).Get<bool>({}));
  std::vector<uint8_t> expected(lossless::ByteSize(fitting.size()));
  ASSERT_TRUE(lossless::Compress(fitting, absl::MakeSpan(expected)));
  Literal actual = evaluate(fitting, /*bytes=*/true);
  EXPECT_TRUE(absl::c_equal(actual.data<uint8_t>(), expected));
  for (const std::vector<uint16_t>& block : others) {
    EXPECT_FALSE(evaluate(block, /*bytes=*/false).Get<bool>({}));
  }
}

TEST_F(LosslessLayoutExpanderTest, StorageViewsBecomeBitcasts) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule m, entry_computation_layout={(bf16[4,64]{1,0:T(64)(12,4)})->bf16[4,64]{0,1:T(64)(12,4)}}
ENTRY main { ROOT p = bf16[4,64] parameter(0) })")
                    .value();
  ASSERT_TRUE(LosslessLayoutExpander().Run(module.get()).value());
  ASSERT_TRUE(LosslessStorageLowering().Run(module.get()).value());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->opcode(), HloOpcode::kBitcast);
  EXPECT_TRUE(lossless::HasLosslessLayout(root->shape()));
}

// After fusion the planes are read in place, wherever that is possible.
TEST_F(LosslessLayoutExpanderTest, PlanesBecomeSlicesInsideFusions) {
  auto module = ParseAndReturnVerifiedModule(R"(
HloModule m, entry_computation_layout={(bf16[128]{0:T(64)(12,4)})->(u8[128]{0}, u32[2]{0})}
fused {
  p = u8[128] parameter(0)
  q = u32[2] parameter(1)
  a = u8[128] add(p, p)
  b = u32[2] add(q, q)
  ROOT t = (u8[128], u32[2]) tuple(a, b)
}
ENTRY main {
  p = bf16[128]{0:T(64)(12,4)} parameter(0)
  bytes = u8[204]{0} custom-call(p), custom_call_target="__gpu$losslessStorage", operand_layout_constraints={bf16[128]{0:T(64)(12,4)}}
  low = u8[128]{0} custom-call(bytes), custom_call_target="__gpu$losslessPlane", backend_config="0"
  others = u32[2]{0} custom-call(bytes), custom_call_target="__gpu$losslessPlane", backend_config="192"
  ROOT f = (u8[128]{0}, u32[2]{0}) fusion(low, others), kind=kLoop, calls=fused
})")
                    .value();
  ASSERT_TRUE(LosslessStorageLowering().Run(module.get()).value());
  ASSERT_TRUE(verifier().Run(module.get()).status().ok());
  const HloInstruction* fusion = module->entry_computation()->root_instruction();
  for (const HloInstruction* operand : fusion->operands()) {
    EXPECT_EQ(operand->opcode(), HloOpcode::kBitcast);
  }
  std::vector<int64_t> starts;
  for (const HloInstruction* i : fusion->fused_instructions()) {
    if (i->opcode() == HloOpcode::kSlice) starts.push_back(i->slice_starts(0));
  }
  absl::c_sort(starts);
  EXPECT_EQ(starts, (std::vector<int64_t>{0, 192 / 4}));
}

}  // namespace
}  // namespace xla::gpu
