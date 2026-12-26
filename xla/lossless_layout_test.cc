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

#include "xla/lossless_layout.h"

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::lossless {
namespace {

Shape Lossless(PrimitiveType type, absl::Span<const int64_t> dims) {
  Shape shape = ShapeUtil::MakeShapeWithDescendingLayout(type, dims);
  *shape.mutable_layout() = MakeLosslessLayout(shape.layout().minor_to_major());
  return shape;
}

// Compresses and restores; expects the input back.
void ExpectExact(absl::Span<const uint16_t> elements) {
  std::vector<uint8_t> buffer(ByteSize(elements.size()));
  ASSERT_TRUE(Compress(elements, absl::MakeSpan(buffer)));
  std::vector<uint16_t> restored(elements.size());
  Decompress(buffer, absl::MakeSpan(restored));
  EXPECT_EQ(restored, std::vector<uint16_t>(elements.begin(), elements.end()));
}

TEST(LosslessLayoutTest, SizeCountsAllPlanes) {
  const Shape shape = Lossless(BF16, {2560, 10240});
  EXPECT_EQ(ShapeUtil::ByteSizeOf(shape), 2560 * 10240 / 64 * 101);
  EXPECT_EQ(ShapeUtil::ArrayDataSize(shape), ShapeUtil::ByteSizeOf(shape));
  EXPECT_EQ(ShapeUtil::ByteSizeOfElements(shape), ShapeUtil::ByteSizeOf(shape));
}

TEST(LosslessLayoutTest, SizeIsExactAbove4GiB) {
  const Shape shape = Lossless(BF16, {262144, 10752});
  EXPECT_EQ(ShapeUtil::ByteSizeOf(shape), int64_t{262144} * 10752 / 64 * 101);
}

TEST(LosslessLayoutTest, SizeIsAMultipleOf4) {
  EXPECT_EQ(ShapeUtil::ByteSizeOf(Lossless(BF16, {64})), 104);
  EXPECT_EQ(ShapeUtil::ByteSizeOf(Lossless(BF16, {4, 64})), 404);
}

TEST(LosslessLayoutTest, LiteralsHoldPlainElements) {
  const Literal literal(Lossless(BF16, {8, 64}));
  EXPECT_FALSE(HasLosslessLayout(literal.shape()));
  EXPECT_EQ(literal.size_bytes(), 8 * 64 * 2);
}

TEST(LosslessLayoutTest, OtherTiledLayoutsKeepTheirSize) {
  Shape shape = ShapeUtil::MakeShapeWithDescendingLayout(BF16, {64, 64});
  *shape.mutable_layout()->add_tiles() = Tile({64});
  EXPECT_FALSE(HasLosslessLayout(shape));
  EXPECT_EQ(ShapeUtil::ByteSizeOf(shape), 64 * 64 * 2);
}

TEST(LosslessLayoutTest, SurvivesProtoAndText) {
  const Layout layout = MakeLosslessLayout({0, 1});
  auto from_proto = Layout::FromProto(layout.ToProto());
  ASSERT_TRUE(from_proto.ok());
  EXPECT_TRUE(IsLosslessLayout(*from_proto));
  EXPECT_EQ(layout.ToString(), "{0,1:T(64)(12,4)}");
}

TEST(LosslessLayoutTest, OnlyValidForSupportedShapes) {
  EXPECT_TRUE(
      LayoutUtil::ValidateLayoutInShape(Lossless(BF16, {8, 64})).ok());
  EXPECT_FALSE(LayoutUtil::ValidateLayoutInShape(Lossless(F32, {8, 64})).ok());
  EXPECT_FALSE(LayoutUtil::ValidateLayoutInShape(Lossless(BF16, {3, 5})).ok());
}

TEST(LosslessLayoutTest, RestoresWeightLikeValues) {
  std::mt19937 rng(0);
  std::normal_distribution<float> normal(0, 0.02);
  std::vector<uint16_t> elements(64 * 1000);
  for (uint16_t& bits : elements) {
    const float value = normal(rng);
    bits = *reinterpret_cast<const uint32_t*>(&value) >> 16;
  }
  ExpectExact(elements);
}

// Every one of the 65536 bit patterns (zeros, subnormals, infinities, NaNs with
// payload), each alone in a block of zeros and next to its neighbours.
TEST(LosslessLayoutTest, RestoresEveryBitPattern) {
  std::vector<uint16_t> elements(65536 * 64, 0);
  for (int i = 0; i < 65536; ++i) elements[i * 64 + i % 64] = i;
  ExpectExact(elements);
  elements.resize(65536);
  // Consecutive patterns: 64 values share at most one exponent step.
  for (int i = 0; i < 65536; ++i) elements[i] = i;
  ExpectExact(elements);
}

// 12 exponents in the window and 4 below it fit; a fifth does not.
TEST(LosslessLayoutTest, ReportsBlocksThatDoNotFit) {
  std::vector<uint16_t> elements(64, 200 << 7);
  for (int i = 0; i < 12; ++i) elements[i] = (200 - i) << 7;
  const int below[] = {188, 100, 3, 0, 50};
  for (int i = 0; i < 4; ++i) elements[12 + i] = below[i] << 7;
  ExpectExact(elements);
  elements[16] = below[4] << 7;
  std::vector<uint8_t> buffer(ByteSize(64));
  EXPECT_FALSE(Compress(elements, absl::MakeSpan(buffer)));
}

// The exponents of a block of Gemma 4 12B: fits only if the window leaves out
// the two largest.
TEST(LosslessLayoutTest, WindowMovesBelowOutliers) {
  const int exponents[] = {105, 109, 110, 111, 112, 114, 115, 116,
                           117, 118, 119, 120, 121, 123, 125};
  std::vector<uint16_t> elements(64);
  for (int i = 0; i < 64; ++i) elements[i] = exponents[i % 15] << 7 | i;
  ExpectExact(elements);
}

TEST(LosslessLayoutTest, SameStorageComparesMoreThanTheSize) {
  auto shape = [](absl::Span<const int64_t> dims,
                  absl::Span<const int64_t> minor_to_major) {
    Shape shape = ShapeUtil::MakeShape(BF16, dims);
    *shape.mutable_layout() = MakeLosslessLayout(minor_to_major);
    return shape;
  };
  const Shape a = shape({8, 8}, {1, 0});
  const Shape plain = ShapeUtil::MakeShape(BF16, {52});
  EXPECT_EQ(ShapeUtil::ByteSizeOf(a), ShapeUtil::ByteSizeOf(plain));
  EXPECT_TRUE(SameStorage(a, a));
  EXPECT_FALSE(SameStorage(a, shape({8, 8}, {0, 1})));
  EXPECT_FALSE(SameStorage(a, shape({4, 16}, {1, 0})));
  EXPECT_FALSE(SameStorage(a, plain));
  EXPECT_FALSE(SameStorage(plain, a));
  EXPECT_TRUE(SameStorage(plain, ShapeUtil::MakeShape(F32, {26})));
  EXPECT_TRUE(ContainsLosslessLayout(ShapeUtil::MakeTupleShape({plain, a})));
  EXPECT_FALSE(ContainsLosslessLayout(ShapeUtil::MakeTupleShape({plain})));
}

}  // namespace
}  // namespace xla::lossless
