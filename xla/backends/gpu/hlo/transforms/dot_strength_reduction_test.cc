/* Copyright 2025 The OpenXLA Authors.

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

#include "xla/backends/gpu/hlo/transforms/dot_strength_reduction.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "xla/array2d.h"
#include "xla/types.h"
#include "xla/xla.pb.h"
#include "xla/hlo/evaluator/hlo_evaluator.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/verified_hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"
#include "xla/stream_executor/rocm/rocm_compute_capability.h"
#include "xla/stream_executor/sycl/oneapi_compute_capability.h"

namespace xla {
namespace gpu {
namespace {

using DotStrengthReductionTest = HloHardwareIndependentTestBase;

TEST_F(DotStrengthReductionTest, MultipleContractingDimensions) {
  const char* hlo_text = R"(
HloModule test

ENTRY test {
  p0 = f32[4,256]{1,0} parameter(0)
  p1 = f32[4096,4,256]{2,1,0} parameter(1)
  ROOT dot = f32[4096]{0} dot(p0, p1), lhs_contracting_dims={1,0}, rhs_contracting_dims={2,1}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: f32[256,4]{0,1} transpose
// CHECK: f32[4096,256,4]{1,0,2} broadcast
// CHECK: f32[4096,256,4]{1,2,0} transpose
// CHECK: f32[4096,256,4]{1,0,2} multiply
// CHECK: f32[4096]{0} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, UpcastInReduction) {
  const char* hlo_text = R"(
HloModule test

ENTRY test {
  p0 = bf16[6144]{0} parameter(0)
  p1 = bf16[6144,256]{1,0} parameter(1)
  ROOT dot = bf16[256]{0} dot(p0, p1), lhs_contracting_dims={0}, rhs_contracting_dims={0}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: bf16[256,6144]{1,0} multiply
// CHECK: f32[256,6144]{1,0} convert
// CHECK: f32[] constant(0)
// CHECK: f32[256]{0} reduce
// CHECK: bf16[256]{0} convert
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
  CHECK_OK(module->Verify());
}

TEST_F(DotStrengthReductionTest, MaintainsMetadata) {
  const char* hlo_text = R"(
HloModule test

ENTRY test {
  p0 = bf16[6144]{0} parameter(0)
  p1 = bf16[6144,256]{1,0} parameter(1)
  ROOT dot = bf16[256]{0} dot(p0, p1), lhs_contracting_dims={0}, rhs_contracting_dims={0}, metadata={op_name="test"}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: bf16[256,6144]{1,0} multiply{{.*}}, metadata={op_name="test"}
// CHECK: f32[256,6144]{1,0} convert{{.*}}, metadata={op_name="test"}
// CHECK: f32[256]{0} reduce{{.*}}, metadata={op_name="test"}
// CHECK: bf16[256]{0} convert{{.*}}, metadata={op_name="test"}
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
  CHECK_OK(module->Verify());
}

TEST_F(DotStrengthReductionTest, UpcastInReductionF8E4M3FN) {
  const char* hlo_text = R"(
HloModule test

ENTRY test {
  %x = f8e4m3fn[8,16]{1,0} parameter(0)
  %y = f8e4m3fn[8,16,32]{2,1,0} parameter(1)
  ROOT %dot = f8e4m3fn[8,32]{1,0} dot(%x, %y), lhs_batch_dims={0}, lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
}
)";

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo_text));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: f8e4m3fn[8,32,16]{2,1,0} multiply
// CHECK: f32[8,32,16]{2,1,0} convert
// CHECK: f32[] constant(0)
// CHECK: f32[8,32]{1,0} reduce
// CHECK: f8e4m3fn[8,32]{1,0} convert
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
  CHECK_OK(module->Verify());
}

TEST_F(DotStrengthReductionTest, VectorVectorDotShouldBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[32, 500] parameter(0)
  p1 = f32[32, 500] parameter(1)
  ROOT dot = f32[32] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: f32[32,500]{1,0} multiply
// CHECK: f32[32]{0} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, MatrixVectorDotShouldNotBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[32, 5000, 7000] parameter(0)
  p1 = f32[32, 5000] parameter(1)
  ROOT dot = f32[32,7000] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1},
    algorithm=dot_bf16_bf16_f32_x6
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest,
       DotWithTypeUnsupportedByGemmFusionShouldBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = c64[32, 5000, 7000] parameter(0)
  p1 = c64[32, 5000] parameter(1)
  ROOT dot = c64[32,7000] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: c64[32,7000,5000]{{[^ ]*}} multiply
// CHECK: c64[32,7000]{{[^ ]*}} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, SmallDotShouldBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[32, 50, 70] parameter(0)
  p1 = f32[32, 50] parameter(1)
  ROOT dot = f32[32,70] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1},
    algorithm=dot_bf16_bf16_f32_x6
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: f32[32,70]{{[^ ]*}} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, SmallDotShouldBeStrengthReduced2) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[2000, 3000] parameter(0)
  p1 = f32[2000] parameter(1)
  ROOT dot = f32[3000] dot(p0, p1), lhs_contracting_dims={0},
    rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_f32_x6
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: bf16{{[^ ]*}} multiply
// CHECK: f32[3000]{0} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest,
       DotStrengthReductionWith_F32_F32_F32_Algorithm) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
      a = f32[128,2]{1,0} parameter(0)
      b = f32[2]{0} parameter(1)
      ROOT dot = f32[128]{0} dot(a, b),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0},
        algorithm=dot_f32_f32_f32
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, m.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(m->Verify());

  const char* filecheck_pattern = R"(
// CHECK: f32[128,2]{{[^ ]*}} multiply
// CHECK: f32[128]{0} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(m->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, DotStrengthReductionMixedOperandTypes) {
  constexpr char kModuleStr[] = R"(
    HloModule test
    ENTRY dot {
      a = s32[128,2]{1,0} parameter(0)
      b = s64[2]{0} parameter(1)
      ROOT dot = s32[128]{0} dot(a, b),
        lhs_contracting_dims={1},
        rhs_contracting_dims={0}
    }
  )";
  ASSERT_OK_AND_ASSIGN(auto m, ParseAndReturnVerifiedModule(kModuleStr));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, m.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(m->Verify());

  const char* filecheck_pattern = R"(
// CHECK: s32[2]{0} convert
// CHECK: s32[128,2]{{[^ ]*}} multiply
// CHECK: s32[128]{0} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(m->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, S32MatrixMatrixDotShouldBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = s32[32, 50] parameter(0)
  p1 = s32[70, 50] parameter(1)
  ROOT dot = s32[32, 70] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  const char* filecheck_pattern = R"(
// CHECK: s32[32,70,50]{{[^ ]*}} multiply
// CHECK: s32[32,70]{{[^ ]*}} reduce
)";

  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), filecheck_pattern));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, F32MatrixMatrixDotShouldNotBeStrengthReduced) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[32, 500] parameter(0)
  p1 = f32[700, 500] parameter(1)
  ROOT dot = f32[32, 700] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest,
       MatrixVectorDotShouldBeStrengthReducedOnOneApi) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f32[32, 5000, 7000] parameter(0)
  p1 = f32[32, 5000] parameter(1)
  ROOT dot = f32[32,7000] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::OneAPIComputeCapability::BMG())};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
}

TEST_F(DotStrengthReductionTest,
       DotWithAlgorithmUnsupportedByStrengthReductionIsNotRewritten) {
  const std::string& hlo_string = R"(
HloModule m

ENTRY entry {
  p0 = f16[10,1000]{1,0} parameter(0)
  p1 = f16[10,1000,2000]{2,1,0} parameter(1)
  ROOT dot = f32[2000]{0} dot(p0, p1),
    lhs_contracting_dims={0,1}, rhs_contracting_dims={0,1},
    algorithm=dot_f16_f16_f32
})";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(hlo_string));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::RocmComputeCapability("gfx942"))};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

struct OneHotDotTestCase {
  std::string test_name;
  absl::string_view hlo;
  bool expected_changed;
  absl::string_view filecheck_pattern = "";
};

class OneHotDotStrengthReductionTest
    : public DotStrengthReductionTest,
      public ::testing::WithParamInterface<OneHotDotTestCase> {};

TEST_P(OneHotDotStrengthReductionTest, PatternMatchAndRewrite) {
  const OneHotDotTestCase& tc = GetParam();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(tc.hlo));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper()),
      /*enable_one_hot_dot_to_gather=*/true};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_EQ(changed, tc.expected_changed);
  CHECK_OK(module->Verify());

  if (!tc.filecheck_pattern.empty()) {
    ASSERT_OK_AND_ASSIGN(
        bool filecheck_result,
        RunFileCheck(module->ToString(), tc.filecheck_pattern));
    EXPECT_TRUE(filecheck_result);
  }
}

INSTANTIATE_TEST_SUITE_P(
    OneHotDotTests, OneHotDotStrengthReductionTest,
    ::testing::Values(
        OneHotDotTestCase{"LhsOneHotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[GE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=GE
              // CHECK-DAG: [[LE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=LE
              // CHECK-DAG: [[IN_BOUNDS:%[^ ]+]] = pred[128]{0} and([[GE]], [[LE]])
              // CHECK-DAG: [[IN_BOUNDS_BCAST:%[^ ]+]] = pred[128,512]{1,0} broadcast([[IN_BOUNDS]]), dimensions={0}
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape(%indices)
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, [[START_INDICES]]), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,512}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select([[IN_BOUNDS_BCAST]], [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"SunkBroadcastOnRhs",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[8,16] parameter(0)
                bcast_indices = s32[8,16,256] broadcast(indices), dimensions={0,1}
                iota = s32[8,16,256] iota(), iota_dimension=2
                cmp = pred[8,16,256] compare(bcast_indices, iota), direction=EQ
                lhs_reshape = pred[128,256] reshape(cmp)
                lhs = bf16[128,256] convert(lhs_reshape)
                param = bf16[256,16,512] parameter(1)
                rhs_bcast = bf16[1,256,1,16,8,512] broadcast(param), dimensions={1,3,5}
                rhs = bf16[256,65536] reshape(rhs_bcast)
                ROOT dot = bf16[128,65536] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[RESHAPED_INDICES:%[^ ]+]] = s32[128]{0} reshape(%indices)
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape([[RESHAPED_INDICES]])
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1,16,512]{3,2,1,0} gather(%param, [[START_INDICES]]), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,16,512}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,16,512]{2,1,0} reshape([[GATHER]])
              // CHECK: [[SELECT:%[^ ]+]] = bf16[128,16,512]{2,1,0} select({{.*}}, [[RESHAPE]], {{.*}})
              // CHECK: [[SUNK_BCAST:%[^ ]+]] = bf16[128,1,16,8,512]{4,3,2,1,0} broadcast([[SELECT]]), dimensions={0,2,4}
              // CHECK: ROOT {{.*}} = bf16[128,65536]{1,0} reshape([[SUNK_BCAST]])
            )"},
        OneHotDotTestCase{"RhsOneHotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                lhs = bf16[512,256] parameter(0)
                indices = s32[128] parameter(1)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                rhs = bf16[128,256] convert(cmp)
                ROOT dot = bf16[512,128] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={1}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[GE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=GE
              // CHECK-DAG: [[LE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=LE
              // CHECK-DAG: [[IN_BOUNDS:%[^ ]+]] = pred[128]{0} and([[GE]], [[LE]])
              // CHECK-DAG: [[IN_BOUNDS_BCAST:%[^ ]+]] = pred[512,128]{1,0} broadcast([[IN_BOUNDS]]), dimensions={1}
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape(%indices)
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,512,1]{2,1,0} gather(%lhs, [[START_INDICES]]), offset_dims={1,2}, collapsed_slice_dims={}, start_index_map={1}, index_vector_dim=1, slice_sizes={512,1}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: [[TRANSPOSE:%[^ ]+]] = bf16[512,128]{1,0} transpose([[RESHAPE]]), dimensions={1,0}
              // CHECK: ROOT {{.*}} = bf16[512,128]{1,0} select([[IN_BOUNDS_BCAST]], [[TRANSPOSE]], {{.*}})
            )"},
        OneHotDotTestCase{"SunkBroadcastOnLhs",
                          R"(
              HloModule m
              ENTRY entry {
                param = bf16[256,16,512] parameter(0)
                lhs_bcast = bf16[1,256,1,16,8,512] broadcast(param), dimensions={1,3,5}
                lhs = bf16[256,65536] reshape(lhs_bcast)
                indices = s32[8,16] parameter(1)
                bcast_indices = s32[8,16,256] broadcast(indices), dimensions={0,1}
                iota = s32[8,16,256] iota(), iota_dimension=2
                cmp = pred[8,16,256] compare(bcast_indices, iota), direction=EQ
                rhs_reshape = pred[128,256] reshape(cmp)
                rhs = bf16[128,256] convert(rhs_reshape)
                ROOT dot = bf16[65536,128] dot(lhs, rhs), lhs_contracting_dims={0}, rhs_contracting_dims={1}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[RESHAPED_INDICES:%[^ ]+]] = s32[128]{0} reshape(%indices)
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape([[RESHAPED_INDICES]])
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1,16,512]{3,2,1,0} gather(%param, [[START_INDICES]]), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1,16,512}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,16,512]{2,1,0} reshape([[GATHER]])
              // CHECK: [[TRANSPOSE:%[^ ]+]] = bf16[16,512,128]{2,1,0} transpose([[RESHAPE]]), dimensions={1,2,0}
              // CHECK: [[SELECT:%[^ ]+]] = bf16[16,512,128]{2,1,0} select({{.*}}, [[TRANSPOSE]], {{.*}})
              // CHECK: [[SUNK_BCAST:%[^ ]+]] = bf16[1,16,8,512,128]{4,3,2,1,0} broadcast([[SELECT]]), dimensions={1,3,4}
              // CHECK: ROOT {{.*}} = bf16[65536,128]{1,0} reshape([[SUNK_BCAST]])
            )"},
        OneHotDotTestCase{"Rank1WeightsSkipsMaskBroadcast",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256] parameter(1)
                ROOT dot = bf16[128] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[GE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=GE
              // CHECK-DAG: [[LE:%[^ ]+]] = pred[128]{0} compare(%indices, {{.*}}), direction=LE
              // CHECK-DAG: [[IN_BOUNDS:%[^ ]+]] = pred[128]{0} and([[GE]], [[LE]])
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1]{1,0} gather(%rhs, {{.*}}), offset_dims={1}, collapsed_slice_dims={}, start_index_map={0}, index_vector_dim=1, slice_sizes={1}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128]{0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128]{0} select([[IN_BOUNDS]], [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"MixedTypeConvertsAfterGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = f32[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape(%indices)
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, [[START_INDICES]])
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: [[CONVERT:%[^ ]+]] = f32[128,512]{1,0} convert([[RESHAPE]])
              // CHECK: ROOT {{.*}} = f32[128,512]{1,0} select({{.*}}, [[CONVERT]], {{.*}})
            )"},
        OneHotDotTestCase{"U8With256ClassesDoesNotOverflowUpperBound",
                          R"(
              HloModule m
              ENTRY entry {
                indices = u8[128] parameter(0)
                bcast_indices = u8[128,256] broadcast(indices), dimensions={0}
                iota = u8[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[MAX_CLASS:%[^ ]+]] = u8[] constant(255)
              // CHECK-DAG: [[MAX_BCAST:%[^ ]+]] = u8[128]{0} broadcast([[MAX_CLASS]]), dimensions={}
              // CHECK-DAG: [[IN_BOUNDS:%[^ ]+]] = pred[128]{0} compare(%indices, [[MAX_BCAST]]), direction=LE
              // CHECK-DAG: [[IN_BOUNDS_BCAST:%[^ ]+]] = pred[128,512]{1,0} broadcast([[IN_BOUNDS]]), dimensions={0}
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select([[IN_BOUNDS_BCAST]],
            )"},
        OneHotDotTestCase{"ReversedCompareAndBroadcasted1DIota",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota_1d = s32[256] iota(), iota_dimension=0
                iota = s32[128,256] broadcast(iota_1d), dimensions={1}
                cmp = pred[128,256] compare(iota, bcast_indices), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[128,1]{1,0} reshape(%indices)
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, [[START_INDICES]])
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"NonTrivialLeadingBroadcastDimFallsBackToFullWeights",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                param = bf16[256,64] parameter(1)
                rhs_bcast = bf16[8,256,64] broadcast(param), dimensions={1,2}
                rhs = bf16[256,512] reshape(rhs_bcast)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, {{.*}})
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"Fp8x3Bf16OneHotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_fp8x3
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, {{.*}})
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"Fp8x4Bf16OneHotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128] parameter(0)
                bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
                iota = s32[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_bf16_bf16_fp8x4
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK: [[GATHER:%[^ ]+]] = bf16[128,1,512]{2,1,0} gather(%rhs, {{.*}})
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[128,512]{1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[128,512]{1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"Negative_S8With256Classes",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s8[128] parameter(0)
                bcast_indices = s8[128,256] broadcast(indices), dimensions={0}
                iota = s8[128,256] iota(), iota_dimension=1
                cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[128,256] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/false},
        OneHotDotTestCase{"BatchedOneHotDotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[4,128] parameter(0)
                bcast_indices = s32[4,128,256] broadcast(indices), dimensions={0,1}
                iota = s32[4,128,256] iota(), iota_dimension=2
                cmp = pred[4,128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[4,128,256] convert(cmp)
                rhs = bf16[4,256,512] parameter(1)
                ROOT dot = bf16[4,128,512] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[BATCH_IOTA:%[^ ]+]] = s32[4,128,1]{2,1,0} iota(), iota_dimension=0
              // CHECK-DAG: [[IDX_RESHAPE:%[^ ]+]] = s32[4,128,1]{2,1,0} reshape(%indices)
              // CHECK-DAG: [[CONCAT:%[^ ]+]] = s32[4,128,2]{2,1,0} concatenate([[BATCH_IOTA]], [[IDX_RESHAPE]]), dimensions={2}
              // CHECK-DAG: [[START_INDICES:%[^ ]+]] = s32[512,2]{1,0} reshape([[CONCAT]])
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[512,1,1,512]{3,2,1,0} gather(%rhs, [[START_INDICES]]), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0,1}, index_vector_dim=1, slice_sizes={1,1,512}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[4,128,512]{2,1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[4,128,512]{2,1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"BatchedRhsOneHotDotToGather",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[4,128] parameter(0)
                lhs = bf16[4,512,256] parameter(1)
                bcast_indices = s32[4,128,256] broadcast(indices), dimensions={0,1}
                iota = s32[4,128,256] iota(), iota_dimension=2
                cmp = pred[4,128,256] compare(bcast_indices, iota), direction=EQ
                rhs = bf16[4,128,256] convert(cmp)
                ROOT dot = bf16[4,512,128] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[512,1,512,1]{3,2,1,0} gather(%lhs, {{.*}}), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0,2}, index_vector_dim=1, slice_sizes={1,512,1}
              // CHECK-DAG: [[MASK:%[^ ]+]] = pred[4,512,128]{2,1,0} broadcast({{.*}}), dimensions={0,2}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[4,128,512]{2,1,0} reshape([[GATHER]])
              // CHECK: [[TRANSPOSE:%[^ ]+]] = bf16[4,512,128]{2,1,0} transpose([[RESHAPE]]), dimensions={0,2,1}
              // CHECK: ROOT {{.*}} = bf16[4,512,128]{2,1,0} select([[MASK]], [[TRANSPOSE]], {{.*}})
            )"},
        OneHotDotTestCase{"BatchedBroadcastedWeightsPeelsBatchBroadcast",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[4,8,128] parameter(0)
                bcast_indices = s32[4,8,128,256] broadcast(indices), dimensions={0,1,2}
                iota = s32[4,8,128,256] iota(), iota_dimension=3
                cmp = pred[4,8,128,256] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[4,8,128,256] convert(cmp)
                table = bf16[8,256,512] parameter(1)
                rhs = bf16[4,8,256,512] broadcast(table), dimensions={1,2,3}
                ROOT dot = bf16[4,8,128,512] dot(lhs, rhs), lhs_batch_dims={0,1}, lhs_contracting_dims={3}, rhs_batch_dims={0,1}, rhs_contracting_dims={2}
              }
            )",
                          /*expected_changed=*/true,
                          R"(
              // CHECK-DAG: [[GATHER:%[^ ]+]] = bf16[4096,1,1,512]{3,2,1,0} gather(%table, {{.*}}), offset_dims={1,2,3}, collapsed_slice_dims={}, start_index_map={0,1}, index_vector_dim=1, slice_sizes={1,1,512}
              // CHECK: [[RESHAPE:%[^ ]+]] = bf16[4,8,128,512]{3,2,1,0} reshape([[GATHER]])
              // CHECK: ROOT {{.*}} = bf16[4,8,128,512]{3,2,1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )"},
        OneHotDotTestCase{"Negative_BatchedSubByteIndices",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s4[4,128] parameter(0)
                bcast_indices = s4[4,128,4] broadcast(indices), dimensions={0,1}
                iota = s4[4,128,4] iota(), iota_dimension=2
                cmp = pred[4,128,4] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[4,128,4] convert(cmp)
                rhs = bf16[4,4,512] parameter(1)
                ROOT dot = bf16[4,128,512] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
              }
            )",
                          /*expected_changed=*/false},
        OneHotDotTestCase{"Negative_NonLastContractingDim",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[256] parameter(0)
                bcast_indices = s32[256,128] broadcast(indices), dimensions={0}
                iota = s32[256,128] iota(), iota_dimension=1
                cmp = pred[256,128] compare(bcast_indices, iota), direction=EQ
                lhs = bf16[256,128] convert(cmp)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={0}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/false},
        OneHotDotTestCase{"Negative_MergedContractingReshape",
                          R"(
              HloModule m
              ENTRY entry {
                indices = s32[128,2] parameter(0)
                bcast_indices = s32[128,2,128] broadcast(indices), dimensions={0,1}
                iota = s32[128,2,128] iota(), iota_dimension=2
                cmp = pred[128,2,128] compare(bcast_indices, iota), direction=EQ
                lhs_reshape = pred[128,256] reshape(cmp)
                lhs = bf16[128,256] convert(lhs_reshape)
                rhs = bf16[256,512] parameter(1)
                ROOT dot = bf16[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}
              }
            )",
                          /*expected_changed=*/false}),
    [](const ::testing::TestParamInfo<OneHotDotTestCase>& info) {
      return info.param.test_name;
    });

struct OneHotF32PrecisionTestCase {
  std::string test_name;
  absl::string_view dot_attrs;
  std::optional<int> expected_mantissa_bits;
  bool default_to_bf16 = false;
  se::GpuComputeCapability cc =
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper());
  bool expected_changed = true;
};

class OneHotDotF32PrecisionTest
    : public DotStrengthReductionTest,
      public ::testing::WithParamInterface<OneHotF32PrecisionTestCase> {};

TEST_P(OneHotDotF32PrecisionTest, RewritesF32WeightsPrecision) {
  const OneHotF32PrecisionTestCase& tc = GetParam();
  const std::string hlo = absl::Substitute(
      R"(
        HloModule m
        ENTRY entry {
          indices = s32[128] parameter(0)
          bcast_indices = s32[128,256] broadcast(indices), dimensions={0}
          iota = s32[128,256] iota(), iota_dimension=1
          cmp = pred[128,256] compare(bcast_indices, iota), direction=EQ
          lhs = f32[128,256] convert(cmp)
          rhs = f32[256,512] parameter(1)
          ROOT dot = f32[128,512] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}$0
        }
      )",
      tc.dot_attrs);
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(hlo));
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_default_to_alg_dot_bf16_bf16_f32(tc.default_to_bf16);
  DotStrengthReduction pass{tc.cc, /*enable_one_hot_dot_to_gather=*/true};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  ASSERT_EQ(changed, tc.expected_changed);
  CHECK_OK(module->Verify());
  if (!tc.expected_changed) {
    return;
  }
  const std::string pattern = tc.expected_mantissa_bits.has_value()
                                  ? absl::Substitute(
                                        R"(
                  // CHECK: [[GATHER:%[^ ]+]] = f32[128,1,512]{2,1,0} gather(%rhs, {{.*}})
                  // CHECK: [[RESHAPE:%[^ ]+]] = f32[128,512]{1,0} reshape([[GATHER]])
                  // CHECK: [[REDUCED:%[^ ]+]] = f32[128,512]{1,0} reduce-precision([[RESHAPE]]), exponent_bits=8, mantissa_bits=$0
                  // CHECK: ROOT {{.*}} = f32[128,512]{1,0} select({{.*}}, [[REDUCED]], {{.*}})
                )",
                                        *tc.expected_mantissa_bits)
                                  : R"(
              // CHECK: [[GATHER:%[^ ]+]] = f32[128,1,512]{2,1,0} gather(%rhs, {{.*}})
              // CHECK: [[RESHAPE:%[^ ]+]] = f32[128,512]{1,0} reshape([[GATHER]])
              // CHECK-NOT: reduce-precision
              // CHECK: ROOT {{.*}} = f32[128,512]{1,0} select({{.*}}, [[RESHAPE]], {{.*}})
            )";
  ASSERT_OK_AND_ASSIGN(bool filecheck_result,
                       RunFileCheck(module->ToString(), pattern));
  EXPECT_TRUE(filecheck_result);
}

INSTANTIATE_TEST_SUITE_P(
    OneHotF32PrecisionTests, OneHotDotF32PrecisionTest,
    ::testing::Values(
        OneHotF32PrecisionTestCase{"DefaultTf32", "", 10},
        OneHotF32PrecisionTestCase{"DefaultBf16", "", 7,
                                   /*default_to_bf16=*/true},
        OneHotF32PrecisionTestCase{"HighPrecisionTf32",
                                   ", operand_precision={high,default}", 10,
                                   /*default_to_bf16=*/true},
        OneHotF32PrecisionTestCase{"HighestPrecisionFullF32",
                                   ", operand_precision={highest,default}",
                                   std::nullopt},
        OneHotF32PrecisionTestCase{
            "PreAmpereFullF32", "", std::nullopt, /*default_to_bf16=*/false,
            se::GpuComputeCapability(se::CudaComputeCapability::Volta())},
        OneHotF32PrecisionTestCase{
            "RocmDefaultFullF32", "", std::nullopt, /*default_to_bf16=*/false,
            se::GpuComputeCapability(se::RocmComputeCapability("gfx942"))},
        OneHotF32PrecisionTestCase{
            "RocmDefaultBf16", "", 7, /*default_to_bf16=*/true,
            se::GpuComputeCapability(se::RocmComputeCapability("gfx942"))},
        OneHotF32PrecisionTestCase{"ExplicitF32Alg",
                                   ", algorithm=dot_f32_f32_f32", std::nullopt},
        OneHotF32PrecisionTestCase{"ExplicitTf32Alg",
                                   ", algorithm=dot_tf32_tf32_f32", 10},
        OneHotF32PrecisionTestCase{"ExplicitBf16AlgOverridesHighest",
                                   ", operand_precision={highest,highest}, "
                                   "algorithm=dot_bf16_bf16_f32",
                                   7},
        OneHotF32PrecisionTestCase{"ExplicitFp8x3Alg",
                                   ", algorithm=dot_bf16_bf16_fp8x3", 7},
        OneHotF32PrecisionTestCase{"ExplicitFp8x4Alg",
                                   ", algorithm=dot_bf16_bf16_fp8x4", 7},
        OneHotF32PrecisionTestCase{
            "UnsupportedAlgSkipped", ", algorithm=dot_bf16_bf16_f32_x3",
            std::nullopt, /*default_to_bf16=*/false,
            se::GpuComputeCapability(se::CudaComputeCapability::Hopper()),
            /*expected_changed=*/false}),
    [](const ::testing::TestParamInfo<OneHotF32PrecisionTestCase>& info) {
      return info.param.test_name;
    });

struct OneHotExecutionTestCase {
  std::string test_name;
  absl::string_view hlo;
};

class OneHotDotExecutionTest
    : public DotStrengthReductionTest,
      public ::testing::WithParamInterface<OneHotExecutionTestCase> {};

TEST_P(OneHotDotExecutionTest, EvaluatesIdenticallyWithOutOfBoundsIndices) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<VerifiedHloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo));
  Literal indices_lit = LiteralUtil::CreateR2<int32_t>({{-5, 0, 2}, {3, 4, 9}});
  Literal weights_lit = LiteralUtil::CreateR2<float>(
      {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}});

  ASSERT_OK_AND_ASSIGN(
      Literal expected,
      HloEvaluator().Evaluate(*module, {&indices_lit, &weights_lit}));

  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper()),
      /*enable_one_hot_dot_to_gather=*/true};
  ASSERT_OK_AND_ASSIGN(bool changed, this->RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());

  ASSERT_OK_AND_ASSIGN(
      Literal actual,
      HloEvaluator().Evaluate(*module, {&indices_lit, &weights_lit}));
  EXPECT_EQ(expected, actual);
}

INSTANTIATE_TEST_SUITE_P(
    OneHotDotExecutionTests, OneHotDotExecutionTest,
    ::testing::Values(OneHotExecutionTestCase{"LhsOneHot",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                lhs = f32[2,3,4] convert(cmp)
                rhs = f32[4,2] parameter(1)
                ROOT dot = f32[2,3,2] dot(lhs, rhs), lhs_contracting_dims={2}, rhs_contracting_dims={0}, algorithm=dot_f32_f32_f32
              }
            )"},
                      OneHotExecutionTestCase{"SunkBroadcastRhs",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                lhs_reshape = pred[6,4] reshape(cmp)
                lhs = f32[6,4] convert(lhs_reshape)
                param = f32[4,2] parameter(1)
                rhs_bcast = f32[1,4,3,2] broadcast(param), dimensions={1,3}
                rhs = f32[4,6] reshape(rhs_bcast)
                ROOT dot = f32[6,6] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={0}, algorithm=dot_tf32_tf32_f32
              }
            )"},
                      OneHotExecutionTestCase{"SunkBroadcastLhs",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                param = f32[4,2] parameter(1)
                lhs_bcast = f32[1,4,3,2] broadcast(param), dimensions={1,3}
                lhs = f32[4,6] reshape(lhs_bcast)
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                rhs_reshape = pred[6,4] reshape(cmp)
                rhs = f32[6,4] convert(rhs_reshape)
                ROOT dot = f32[6,6] dot(lhs, rhs), lhs_contracting_dims={0}, rhs_contracting_dims={1}, algorithm=dot_bf16_bf16_f32
              }
            )"},
                      OneHotExecutionTestCase{"RhsOneHot",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                param = f32[4,2] parameter(1)
                lhs = f32[2,4] transpose(param), dimensions={1,0}
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                rhs = f32[2,3,4] convert(cmp)
                ROOT dot = f32[2,2,3] dot(lhs, rhs), lhs_contracting_dims={1}, rhs_contracting_dims={2}, algorithm=dot_f32_f32_f32
              }
            )"},
                      OneHotExecutionTestCase{"BatchedLhsOneHot",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                param = f32[4,2] parameter(1)
                neg_param = f32[4,2] negate(param)
                b0 = f32[1,4,2] reshape(param)
                b1 = f32[1,4,2] reshape(neg_param)
                rhs = f32[2,4,2] concatenate(b0, b1), dimensions={0}
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                lhs = f32[2,3,4] convert(cmp)
                ROOT dot = f32[2,3,2] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}, algorithm=dot_f32_f32_f32
              }
            )"},
                      OneHotExecutionTestCase{"BatchedRhsOneHot",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                param = f32[4,2] parameter(1)
                neg_param = f32[4,2] negate(param)
                b0 = f32[1,4,2] reshape(param)
                b1 = f32[1,4,2] reshape(neg_param)
                cat = f32[2,4,2] concatenate(b0, b1), dimensions={0}
                lhs = f32[2,2,4] transpose(cat), dimensions={0,2,1}
                bcast_indices = s32[2,3,4] broadcast(indices), dimensions={0,1}
                iota = s32[2,3,4] iota(), iota_dimension=2
                cmp = pred[2,3,4] compare(bcast_indices, iota), direction=EQ
                rhs = f32[2,3,4] convert(cmp)
                ROOT dot = f32[2,2,3] dot(lhs, rhs), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}, algorithm=dot_f32_f32_f32
              }
            )"},
                      OneHotExecutionTestCase{"BatchedNonLeadingOneHotBatchDim",
                                              R"(
              HloModule m
              ENTRY entry {
                indices = s32[2,3] parameter(0)
                indices_t = s32[3,2] transpose(indices), dimensions={1,0}
                param = f32[4,2] parameter(1)
                neg_param = f32[4,2] negate(param)
                b0 = f32[1,4,2] reshape(param)
                b1 = f32[1,4,2] reshape(neg_param)
                rhs = f32[2,4,2] concatenate(b0, b1), dimensions={0}
                bcast_indices = s32[3,2,4] broadcast(indices_t), dimensions={0,1}
                iota = s32[3,2,4] iota(), iota_dimension=2
                cmp = pred[3,2,4] compare(bcast_indices, iota), direction=EQ
                lhs = f32[3,2,4] convert(cmp)
                ROOT dot = f32[2,3,2] dot(lhs, rhs), lhs_batch_dims={1}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}, algorithm=dot_f32_f32_f32
              }
            )"}),
    [](const ::testing::TestParamInfo<OneHotExecutionTestCase>& info) {
      return info.param.test_name;
    });

TEST_F(DotStrengthReductionTest, Fp8xNDotShouldNotBeStrengthReduced) {
  // Without an algorithm this dot of two vectors is strength reduced. FP8xN
  // dots must survive until DotAlgorithmRewriter decomposes them.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY entry {
  p0 = bf16[32,500] parameter(0)
  p1 = bf16[32,500] parameter(1)
  ROOT dot = f32[32] dot(p0, p1), lhs_batch_dims={0},
    lhs_contracting_dims={1}, rhs_batch_dims={0}, rhs_contracting_dims={1}$0
})";
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Hopper())};
  for (absl::string_view algorithm : {"", ", algorithm=dot_bf16_bf16_fp8x3",
                                      ", algorithm=dot_bf16_bf16_fp8x4"}) {
    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<VerifiedHloModule> module,
        ParseAndReturnVerifiedModule(absl::Substitute(kHlo, algorithm)));
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_EQ(changed, algorithm.empty()) << algorithm;
  }
}


// ---- Decode-chain dots (flag xla_gpu_experimental_strength_reduce_decode_dots).

// A 12-bit packed bf16 weight [N, K] (K minor): lo = sign + 7 mantissa bits (u8),
// hi = exponent - base (s4), code 7 = use the block's alternate exponent
// (alt: u8 [N, K/64]). Decoded and used by a vector x matrix dot that is far
// above the size threshold of IsMatrixMultiplicationTooSmallForRewriting.
constexpr absl::string_view kDecodeDotHlo = R"(
HloModule m

ENTRY entry {
  x = bf16[4096] parameter(0)
  lo = u8[2560,4096] parameter(1)
  hi = s4[2560,4096] parameter(2)
  alt = u8[2560,64] parameter(3)
  l16 = u16[2560,4096] convert(lo)
  c80 = u16[] constant(128)
  b80 = u16[2560,4096] broadcast(c80), dimensions={}
  sg = u16[2560,4096] and(l16, b80)
  c8 = u16[] constant(8)
  b8 = u16[2560,4096] broadcast(c8), dimensions={}
  sg8 = u16[2560,4096] shift-left(sg, b8)
  h8 = s8[2560,4096] convert(hi)
  cb = s8[] constant(118)
  bb = s8[2560,4096] broadcast(cb), dimensions={}
  he = s8[2560,4096] add(h8, bb)
  e16 = u16[2560,4096] convert(he)
  ab = u8[2560,64,64] broadcast(alt), dimensions={0,1}
  a2 = u8[2560,4096] reshape(ab)
  a16 = u16[2560,4096] convert(a2)
  c7 = s8[] constant(7)
  b7 = s8[2560,4096] broadcast(c7), dimensions={}
  isesc = pred[2560,4096] compare(h8, b7), direction=EQ
  ex = u16[2560,4096] select(isesc, a16, e16)
  s7 = u16[] constant(7)
  bs7 = u16[2560,4096] broadcast(s7), dimensions={}
  ex7 = u16[2560,4096] shift-left(ex, bs7)
  c7f = u16[] constant(127)
  b7f = u16[2560,4096] broadcast(c7f), dimensions={}
  mt = u16[2560,4096] and(l16, b7f)
  o1 = u16[2560,4096] or(sg8, ex7)
  bits = u16[2560,4096] or(o1, mt)
  w = bf16[2560,4096] bitcast-convert(bits)
  ROOT dot = f32[2560] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})";

std::unique_ptr<VerifiedHloModule> WithDecodeFlag(
    std::unique_ptr<VerifiedHloModule> module, bool on) {
  module->mutable_config()
      .mutable_debug_options()
      .set_xla_gpu_experimental_strength_reduce_decode_dots(on);
  return module;
}

TEST_F(DotStrengthReductionTest, DecodeChainDotIsRewrittenWithFlag) {
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(kDecodeDotHlo));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());
  // The dot became multiply + reduce; the products are in the dot's result
  // type (f32), so no bf16 rounding of products.
  ASSERT_OK_AND_ASSIGN(bool filecheck_result, RunFileCheck(module->ToString(), R"(
// CHECK-NOT: dot(
// CHECK: f32[2560,4096]{{.*}} multiply(
// CHECK: f32[2560]{{.*}} reduce(
)"));
  EXPECT_TRUE(filecheck_result);
}

TEST_F(DotStrengthReductionTest, DecodeChainDotIsNotRewrittenWithoutFlag) {
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(kDecodeDotHlo));
  auto module = WithDecodeFlag(std::move(parsed), false);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, PlainWeightDotIsNotRewrittenWithFlag) {
  // Same shapes, weights are a plain bf16 parameter: nothing to fuse, keep the
  // GEMM path (cuBLAS / Triton) as today.
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = bf16[4096] parameter(0)
  w = bf16[2560,4096] parameter(1)
  ROOT dot = f32[2560] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, ByteIncreasingChainIsNotRewrittenWithFlag) {
  // An elementwise chain that reads MORE bytes than it produces (sum of two
  // bf16 weights) is not a decode: rewriting would not save traffic.
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = bf16[4096] parameter(0)
  w0 = bf16[2560,4096] parameter(1)
  w1 = bf16[2560,4096] parameter(2)
  w = bf16[2560,4096] add(w0, w1)
  ROOT dot = f32[2560] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, DecodeChainMatrixMatrixDotIsNotRewritten) {
  // 16 tokens (prefill-like): both operands are matrices; GEMMs stay GEMMs.
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = bf16[16,4096] parameter(0)
  lo = u8[2560,4096] parameter(1)
  hi = s8[2560,4096] parameter(2)
  l16 = u16[2560,4096] convert(lo)
  h16 = u16[2560,4096] convert(hi)
  c8 = u16[] constant(8)
  b8 = u16[2560,4096] broadcast(c8), dimensions={}
  hs = u16[2560,4096] shift-left(h16, b8)
  bits = u16[2560,4096] or(hs, l16)
  w = bf16[2560,4096] bitcast-convert(bits)
  ROOT dot = f32[16,2560] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={1}
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, DecodeChainDotRewriteKeepsValues) {
  // hi is s4 (the 12-bit format: u8 + s4 per weight), so the chain is byte-reducing.
  // Evaluate before and after the rewrite on the same small-integer inputs
  // (all products and partial sums exact in f32): results must be identical.
  constexpr absl::string_view kHlo = R"(
HloModule m
ENTRY entry {
  x = bf16[8192] parameter(0)
  lo = u8[1280,8192] parameter(1)
  hi4 = s4[1280,8192] parameter(2)
  hi = s8[1280,8192] convert(hi4)
  l16 = u16[1280,8192] convert(lo)
  c80 = u16[] constant(128)
  b80 = u16[1280,8192] broadcast(c80), dimensions={}
  sg = u16[1280,8192] and(l16, b80)
  c8 = u16[] constant(8)
  b8 = u16[1280,8192] broadcast(c8), dimensions={}
  sg8 = u16[1280,8192] shift-left(sg, b8)
  cb = s8[] constant(127)
  bb = s8[1280,8192] broadcast(cb), dimensions={}
  he = s8[1280,8192] add(hi, bb)
  e16 = u16[1280,8192] convert(he)
  s7 = u16[] constant(7)
  bs7 = u16[1280,8192] broadcast(s7), dimensions={}
  ex7 = u16[1280,8192] shift-left(e16, bs7)
  bits = u16[1280,8192] or(sg8, ex7)
  w = bf16[1280,8192] bitcast-convert(bits)
  ROOT dot = f32[1280] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})";
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(kHlo));
  auto module = WithDecodeFlag(std::move(parsed), true);
  // weights = +-2^hi with hi in [-2, 2] (mantissa 0), x in {-2..2}: exact.
  std::vector<bfloat16> xv(8192);
  for (int k = 0; k < 8192; ++k) xv[k] = static_cast<bfloat16>((k % 5) - 2);
  Literal x = LiteralUtil::CreateR1<bfloat16>(xv);
  Array2D<uint8_t> loa(1280, 8192);
  Array2D<int8_t> hia(1280, 8192);
  for (int n = 0; n < 1280; ++n) {
    for (int k = 0; k < 8192; ++k) {
      loa(n, k) = ((n * 7 + k * 13) % 3 == 0) ? 0x80 : 0;
      hia(n, k) = static_cast<int8_t>(((n + 3 * k) % 5) - 2);
    }
  }
  Literal lo = LiteralUtil::CreateR2FromArray2D(loa);
  ASSERT_OK_AND_ASSIGN(Literal hi,
                       LiteralUtil::CreateR2FromArray2D(hia).Convert(S4));
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*module, {&x, &lo, &hi}));
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  ASSERT_TRUE(changed);
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, {&x, &lo, &hi}));
  EXPECT_EQ(expected, actual);
}


constexpr absl::string_view kSmallRowsDecodeDotHlo = R"(
HloModule m
ENTRY entry {
  x = bf16[3,512] parameter(0)
  lo = u8[256,512] parameter(1)
  hi4 = s4[256,512] parameter(2)
  hi = s8[256,512] convert(hi4)
  l16 = u16[256,512] convert(lo)
  c80 = u16[] constant(128)
  b80 = u16[256,512] broadcast(c80), dimensions={}
  sg = u16[256,512] and(l16, b80)
  c8 = u16[] constant(8)
  b8 = u16[256,512] broadcast(c8), dimensions={}
  sg8 = u16[256,512] shift-left(sg, b8)
  cb = s8[] constant(127)
  bb = s8[256,512] broadcast(cb), dimensions={}
  he = s8[256,512] add(hi, bb)
  e16 = u16[256,512] convert(he)
  s7 = u16[] constant(7)
  bs7 = u16[256,512] broadcast(s7), dimensions={}
  ex7 = u16[256,512] shift-left(e16, bs7)
  bits = u16[256,512] or(sg8, ex7)
  w = bf16[256,512] bitcast-convert(bits)
  ROOT dot = f32[3,256] dot(x, w), lhs_contracting_dims={1}, rhs_contracting_dims={1}
})";

TEST_F(DotStrengthReductionTest, SmallRowsDecodeDotBecomesOneReductionWithFlag) {
  // 3 activation rows: one reduction with 3 outputs (the matrix is decoded
  // once), then the rows are put back together.
  ASSERT_OK_AND_ASSIGN(auto parsed,
                       ParseAndReturnVerifiedModule(kSmallRowsDecodeDotHlo));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  CHECK_OK(module->Verify());
  int reductions = 0, dots = 0;
  for (const HloInstruction* i : module->entry_computation()->instructions()) {
    dots += i->opcode() == HloOpcode::kDot;
    if (i->opcode() != HloOpcode::kReduce) continue;
    ++reductions;
    EXPECT_EQ(i->shape().tuple_shapes().size(), 3);
  }
  EXPECT_EQ(reductions, 1);
  EXPECT_EQ(dots, 0);
}

TEST_F(DotStrengthReductionTest, SmallRowsDecodeDotIsNotSplitWithoutFlag) {
  ASSERT_OK_AND_ASSIGN(auto parsed,
                       ParseAndReturnVerifiedModule(kSmallRowsDecodeDotHlo));
  auto module = WithDecodeFlag(std::move(parsed), false);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, OuterProductWithADecodeIsNotSplit) {
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = f32[2] parameter(0)
  q = s8[4096] parameter(1)
  scale = f32[] parameter(2)
  qf = f32[4096] convert(q)
  sb = f32[4096] broadcast(scale), dimensions={}
  w = f32[4096] add(qf, sb)
  ROOT dot = f32[2,4096] dot(x, w)
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  EXPECT_OK(RunHloPass(&pass, module.get()).status());
}

TEST_F(DotStrengthReductionTest, SmallRowsDecodeDotSplitKeepsValues) {
  ASSERT_OK_AND_ASSIGN(auto parsed,
                       ParseAndReturnVerifiedModule(kSmallRowsDecodeDotHlo));
  auto module = WithDecodeFlag(std::move(parsed), true);
  // weights = +-2^hi with hi in [-2, 2], x in {-2..2}: all exact in f32.
  Array2D<bfloat16> xa(3, 512);
  for (int t = 0; t < 3; ++t) {
    for (int k = 0; k < 512; ++k) {
      xa(t, k) = static_cast<bfloat16>(((k + 2 * t) % 5) - 2);
    }
  }
  Literal x = LiteralUtil::CreateR2FromArray2D(xa);
  Array2D<uint8_t> loa(256, 512);
  Array2D<int8_t> hia(256, 512);
  for (int n = 0; n < 256; ++n) {
    for (int k = 0; k < 512; ++k) {
      loa(n, k) = ((n * 7 + k * 13) % 3 == 0) ? 0x80 : 0;
      hia(n, k) = static_cast<int8_t>(((n + 3 * k) % 5) - 2);
    }
  }
  Literal lo = LiteralUtil::CreateR2FromArray2D(loa);
  ASSERT_OK_AND_ASSIGN(Literal hi,
                       LiteralUtil::CreateR2FromArray2D(hia).Convert(S4));
  ASSERT_OK_AND_ASSIGN(Literal expected,
                       HloEvaluator().Evaluate(*module, {&x, &lo, &hi}));
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  ASSERT_TRUE(changed);
  ASSERT_OK_AND_ASSIGN(changed, RunHloPass(&pass, module.get()));
  ASSERT_OK_AND_ASSIGN(Literal actual,
                       HloEvaluator().Evaluate(*module, {&x, &lo, &hi}));
  EXPECT_EQ(expected, actual);
}

TEST_F(DotStrengthReductionTest, DecodeChainDotInWhileBodyIsRewritten) {
  // Autoregressive decode runs the step in a while loop; the packed weights
  // are loop-carried tuple elements, not entry parameters.
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
body {
  t = (bf16[4096], u8[2560,4096], s4[2560,4096]) parameter(0)
  x = bf16[4096] get-tuple-element(t), index=0
  lo = u8[2560,4096] get-tuple-element(t), index=1
  hi = s4[2560,4096] get-tuple-element(t), index=2
  l16 = u16[2560,4096] convert(lo)
  h16 = u16[2560,4096] convert(hi)
  c8 = u16[] constant(8)
  b8 = u16[2560,4096] broadcast(c8), dimensions={}
  hs = u16[2560,4096] shift-left(h16, b8)
  bits = u16[2560,4096] or(hs, l16)
  w = bf16[2560,4096] bitcast-convert(bits)
  y = f32[2560] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
  y16 = bf16[2560] convert(y)
  s = bf16[1536] slice(y16), slice={[0:1536]}
  xn = bf16[4608] concatenate(s, s, s), dimensions={0}
  x2 = bf16[4096] slice(xn), slice={[0:4096]}
  ROOT r = (bf16[4096], u8[2560,4096], s4[2560,4096]) tuple(x2, lo, hi)
}
cond {
  t = (bf16[4096], u8[2560,4096], s4[2560,4096]) parameter(0)
  ROOT p = pred[] constant(false)
}
ENTRY entry {
  x = bf16[4096] parameter(0)
  lo = u8[2560,4096] parameter(1)
  hi = s4[2560,4096] parameter(2)
  t = (bf16[4096], u8[2560,4096], s4[2560,4096]) tuple(x, lo, hi)
  ROOT w = (bf16[4096], u8[2560,4096], s4[2560,4096]) while(t), condition=cond, body=body
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{
      se::GpuComputeCapability(se::CudaComputeCapability::Ampere())};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK_AND_ASSIGN(bool filecheck_result, RunFileCheck(module->ToString(), R"(
// CHECK: body
// CHECK-NOT: dot(
// CHECK: reduce(
)"));
  EXPECT_TRUE(filecheck_result);
}

// ---- Cost model: fuse the decode only when it is estimated to be faster.
// Weights: int4 in groups of 32 with a bf16
// scale per group, dequantized and then used by an ordinary dot.
// One row is a rank-1 vector: in the compiler, size-1 dimensions are removed by
// the simplifiers that run to a fixed point together with this pass.
std::string QuantizedDotHlo(int64_t rows, int64_t n, int64_t k) {
  const bool one = rows == 1;
  return absl::Substitute(R"(
HloModule m
ENTRY entry {
  x = bf16[$0$2] parameter(0)
  q = s4[$1,$3,32] parameter(1)
  s = bf16[$1,$3] parameter(2)
  qf = bf16[$1,$3,32] convert(q)
  sb = bf16[$1,$3,32] broadcast(s), dimensions={0,1}
  wg = bf16[$1,$3,32] multiply(qf, sb)
  w = bf16[$1,$2] reshape(wg)
  ROOT dot = f32[$0$1] dot(x, w), lhs_contracting_dims={$4}, rhs_contracting_dims={1}
})",
                          one ? "" : absl::StrCat(rows, ","), n, k, k / 32,
                          one ? 0 : 1);
}

TEST_F(DotStrengthReductionTest, CostModelFusesQuantizedDecodeForFewRows) {
  for (int64_t rows : {1, 2, 4}) {
    ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(
                                          QuantizedDotHlo(rows, 20480, 2560)));
    auto module = WithDecodeFlag(std::move(parsed), true);
    DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_TRUE(changed) << rows;
    EXPECT_OK(module->Verify());
  }
}

TEST_F(DotStrengthReductionTest, CostModelKeepsGemmForManyRows) {
  for (int64_t rows : {16, 32, 256}) {
    ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(
                                          QuantizedDotHlo(rows, 20480, 2560)));
    auto module = WithDecodeFlag(std::move(parsed), true);
    DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_FALSE(changed) << rows;
  }
}

TEST_F(DotStrengthReductionTest, CostModelDependsOnTheDevice) {
  // 8 rows, 52M weights: worth fusing on the A6000. With 100x the memory
  // bandwidth, writing the decoded matrix out is cheap and the GEMM stays.
  for (bool fast_memory : {false, true}) {
    ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(
                                          QuantizedDotHlo(8, 20480, 2560)));
    auto module = WithDecodeFlag(std::move(parsed), true);
    se::DeviceDescription device = TestGpuDeviceInfo::RTXA6000DeviceInfo();
    if (fast_memory) {
      device.set_memory_bandwidth(100 * device.memory_bandwidth());
    }
    DotStrengthReduction pass{device};
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_EQ(changed, !fast_memory);
  }
}

TEST_F(DotStrengthReductionTest, CostModelKeepsActivationsInL1) {
  // Same number of weights. 4 rows of 2560 bf16 values are 20 KB and fit in
  // the A6000's L1; 4 rows of 20480 are 160 KB and do not.
  for (auto [n, k, fuses] : {std::tuple<int64_t, int64_t, bool>{20480, 2560, true},
                             {2560, 20480, false}}) {
    ASSERT_OK_AND_ASSIGN(
        auto parsed, ParseAndReturnVerifiedModule(QuantizedDotHlo(4, n, k)));
    auto module = WithDecodeFlag(std::move(parsed), true);
    DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
    ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
    EXPECT_EQ(changed, fuses) << k;
  }
}

TEST_F(DotStrengthReductionTest, CostModelLeavesPlainUpcastAlone) {
  // bf16 -> f32 is "byte reducing" but not a decode a GEMM cannot fuse.
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = f32[2560] parameter(0)
  w = bf16[20480,2560] parameter(1)
  wf = f32[20480,2560] convert(w)
  ROOT dot = f32[20480] dot(x, wf), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(DotStrengthReductionTest, CostModelIsOffWithoutFlag) {
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(
                                        QuantizedDotHlo(1, 20480, 2560)));
  auto module = WithDecodeFlag(std::move(parsed), false);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_FALSE(changed);
}

// A BF16-result dot must not round every product to BF16 (the GEMM it replaces
// rounds once).
TEST_F(DotStrengthReductionTest, DecodeDotWithBf16ResultMultipliesInF32) {
  ASSERT_OK_AND_ASSIGN(auto parsed, ParseAndReturnVerifiedModule(R"(
HloModule m
ENTRY entry {
  x = bf16[2560] parameter(0)
  q = s8[20480,2560] parameter(1)
  s = bf16[20480] parameter(2)
  qf = bf16[20480,2560] convert(q)
  sb = bf16[20480,2560] broadcast(s), dimensions={0}
  w = bf16[20480,2560] multiply(qf, sb)
  ROOT dot = bf16[20480] dot(x, w), lhs_contracting_dims={0}, rhs_contracting_dims={1}
})"));
  auto module = WithDecodeFlag(std::move(parsed), true);
  DotStrengthReduction pass{TestGpuDeviceInfo::RTXA6000DeviceInfo()};
  ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&pass, module.get()));
  EXPECT_TRUE(changed);
  ASSERT_OK_AND_ASSIGN(bool matched, RunFileCheck(module->ToString(), R"(
    CHECK: f32[20480,2560]{{.*}} multiply(
    CHECK: f32[20480]{{.*}} reduce(
    CHECK: ROOT {{.*}} bf16[20480]{{.*}} convert(
  )"));
  EXPECT_TRUE(matched);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
