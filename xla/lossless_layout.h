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

#ifndef XLA_LOSSLESS_LAYOUT_H_
#define XLA_LOSSLESS_LAYOUT_H_

#include <cstdint>

#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/shape.h"

// The lossless layout stores a BF16 array in 101 instead of 128 bytes per 64
// elements. Like every layout it changes only how the elements are stored: the
// shape stays bf16[...] and reading an element returns its exact bits.
//
// Elements are taken in minor_to_major order and cut into blocks of 64. The
// buffer holds four planes, n = number of elements, b = n / 64:
//   low    u8[n]     sign bit and the 7 mantissa bits of each element
//   codes  u4[n]     one code per element, element 2i in the low half of byte i
//   others u8[b][4]  per block, up to 4 exponents outside the window: first those
//                    below it, then those above it, each descending; else 0
//   base   u8[b]     per block, the lowest exponent of the window
// and zeros up to a multiple of 4 bytes, so that it can be read as u32.
// Codes 0..11 mean exponent base + code. Codes 12..15 mean others[code - 12].
// The window ends at the largest exponent of the block that leaves at most 4
// distinct exponents outside. If there is none the block cannot be stored;
// Compress reports it.
//
// In a Layout it is written as the tiles (64)(12,4).
namespace xla::lossless {

inline constexpr int64_t kBlockElements = 64;
inline constexpr int64_t kWindow = 12;
inline constexpr int64_t kOthers = 4;
inline constexpr int64_t kBlockBytes =
    kBlockElements + kBlockElements / 2 + kOthers + 1;

// Offsets of the planes in a buffer of `elements` elements, and its size.
inline constexpr int64_t CodesOffset(int64_t elements) { return elements; }
inline constexpr int64_t OthersOffset(int64_t elements) {
  return elements + elements / 2;
}
inline constexpr int64_t BaseOffset(int64_t elements) {
  return OthersOffset(elements) + elements / kBlockElements * kOthers;
}
inline constexpr int64_t ByteSize(int64_t elements) {
  return (elements / kBlockElements * kBlockBytes + 3) / 4 * 4;
}

bool IsLosslessLayout(const Layout& layout);
// True for an array shape that has the lossless layout.
bool HasLosslessLayout(const Shape& shape);
// The same for any array inside a tuple.
bool ContainsLosslessLayout(const Shape& shape);
// Whether a buffer of one shape can be read as the other. The size does not
// tell: two orders of the same array, or an unrelated array, can have the same.
bool SameStorage(const Shape& a, const Shape& b);
Layout MakeLosslessLayout(absl::Span<const int64_t> minor_to_major);

// Whether arrays of this shape can have the layout: static BF16 with a positive
// multiple of 64 elements.
bool SupportsLosslessLayout(const Shape& shape);

// Reference implementation on the host. `elements` are BF16 bit patterns in
// minor_to_major order. Returns false, with `buffer` unspecified, if some block
// cannot be stored.
bool Compress(absl::Span<const uint16_t> elements, absl::Span<uint8_t> buffer);
void Decompress(absl::Span<const uint8_t> buffer, absl::Span<uint16_t> elements);

}  // namespace xla::lossless

#endif  // XLA_LOSSLESS_LAYOUT_H_
