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

#include <string>

#include <gtest/gtest.h>

#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/xla.pb.h"

namespace xla::gpu {
namespace {

using DecodeReductionFusionTest = HloHardwareIndependentTestBase;

constexpr absl::string_view kTwoRows = R"(
HloModule m
add2 {
  a0 = f32[] parameter(0)
  a1 = f32[] parameter(1)
  b0 = f32[] parameter(2)
  b1 = f32[] parameter(3)
  c0 = f32[] add(a0, b0)
  c1 = f32[] add(a1, b1)
  ROOT t = (f32[], f32[]) tuple(c0, c1)
}
ENTRY main {
  x0 = bf16[8192] parameter(0)
  x1 = bf16[8192] parameter(1)
  q = s8[2048,8192] parameter(2)
  s = bf16[2048] parameter(3)
  qf = bf16[2048,8192] convert(q)
  sb = bf16[2048,8192] broadcast(s), dimensions={0}
  w = bf16[2048,8192] multiply(qf, sb)
  wf = f32[2048,8192] convert(w)
  f0 = f32[8192] convert(x0)
  f1 = f32[8192] convert(x1)
  x0b = f32[2048,8192] broadcast(f0), dimensions={1}
  x1b = f32[2048,8192] broadcast(f1), dimensions={1}
  m0 = f32[2048,8192] multiply(x0b, wf)
  m1 = f32[2048,8192] multiply(x1b, wf)
  zero = f32[] constant(0)
  ROOT r = (f32[2048], f32[2048]) reduce(m0, m1, zero, zero), dimensions={1}, to_apply=add2
}
)";

TEST_F(DecodeReductionFusionTest, FusesTheWholeDecodeOnce) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kTwoRows));
  DebugOptions debug = module->config().debug_options();
  debug.set_xla_gpu_experimental_strength_reduce_decode_dots(true);
  module->mutable_config().set_debug_options(debug);
  ASSERT_OK_AND_ASSIGN(bool changed,
                       DecodeReductionFusion().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_OK(module->Verify());
  const HloInstruction* root = module->entry_computation()->root_instruction();
  ASSERT_EQ(root->opcode(), HloOpcode::kFusion);
  // Reads only the packed weights, the scales and the two activation rows.
  EXPECT_EQ(root->operand_count(), 4);
  for (const HloInstruction* operand : root->operands()) {
    EXPECT_EQ(operand->opcode(), HloOpcode::kParameter);
  }
  // The decode appears once: convert(q) is not duplicated per row.
  int decodes = 0;
  for (const HloInstruction* i : root->fused_instructions()) {
    decodes += i->opcode() == HloOpcode::kConvert &&
               i->operand(0)->shape().element_type() == S8;
  }
  EXPECT_EQ(decodes, 1);
}

TEST_F(DecodeReductionFusionTest, DoesNothingWithoutFlag) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kTwoRows));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       DecodeReductionFusion().Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DecodeReductionFusionTest, OnlyFusesSums) {
  std::string hlo = absl::StrReplaceAll(
      kTwoRows, {{"add(a0, b0)", "maximum(a0, b0)"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_strength_reduce_decode_dots(true);
  ASSERT_OK_AND_ASSIGN(bool changed, DecodeReductionFusion().Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DecodeReductionFusionTest, LeavesProducersWithControlDependencies) {
  std::string hlo = absl::StrReplaceAll(
      kTwoRows, {{"multiply(qf, sb)", "multiply(qf, sb), "
                                      "control-predecessors={x0}"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_strength_reduce_decode_dots(true);
  ASSERT_OK_AND_ASSIGN(bool changed, DecodeReductionFusion().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_OK(module->Verify());
  EXPECT_NE(module->entry_computation()->GetInstructionWithName("w"), nullptr);
}

}  // namespace
}  // namespace xla::gpu
