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

#include <algorithm>
#include <cstdint>

#include "absl/algorithm/container.h"
#include "absl/log/check.h"
#include "absl/types/span.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace xla::lossless {

bool IsLosslessLayout(const Layout& layout) {
  if (layout.tiles().size() != 2) return false;
  absl::Span<const int64_t> block = layout.tiles()[0].dimensions();
  absl::Span<const int64_t> codes = layout.tiles()[1].dimensions();
  return block.size() == 1 && block[0] == kBlockElements && codes.size() == 2 &&
         codes[0] == kWindow && codes[1] == kOthers;
}

bool HasLosslessLayout(const Shape& shape) {
  return shape.IsArray() && shape.has_layout() &&
         IsLosslessLayout(shape.layout());
}

bool ContainsLosslessLayout(const Shape& shape) {
  if (shape.IsTuple()) {
    return absl::c_any_of(shape.tuple_shapes(), ContainsLosslessLayout);
  }
  return HasLosslessLayout(shape);
}

bool SameStorage(const Shape& a, const Shape& b) {
  if (!HasLosslessLayout(a) && !HasLosslessLayout(b)) return true;
  return HasLosslessLayout(a) && HasLosslessLayout(b) &&
         a.element_type() == b.element_type() &&
         a.dimensions() == b.dimensions() &&
         a.layout().minor_to_major() == b.layout().minor_to_major();
}

Layout MakeLosslessLayout(absl::Span<const int64_t> minor_to_major) {
  Layout layout(minor_to_major);
  *layout.add_tiles() = Tile({kBlockElements});
  *layout.add_tiles() = Tile({kWindow, kOthers});
  return layout;
}

bool SupportsLosslessLayout(const Shape& shape) {
  if (!shape.IsArray() || shape.element_type() != BF16 || !shape.is_static()) {
    return false;
  }
  int64_t elements = 1;
  for (int64_t dim : shape.dimensions()) elements *= dim;
  return elements > 0 && elements % kBlockElements == 0;
}

bool Compress(absl::Span<const uint16_t> elements, absl::Span<uint8_t> buffer) {
  const int64_t n = elements.size();
  CHECK_EQ(n % kBlockElements, 0);
  CHECK_EQ(buffer.size(), ByteSize(n));
  const int64_t used_bytes = BaseOffset(n) + n / kBlockElements;
  std::fill(buffer.begin() + used_bytes, buffer.end(), 0);
  for (int64_t b = 0; b < n / kBlockElements; ++b) {
    absl::Span<const uint16_t> block =
        elements.subspan(b * kBlockElements, kBlockElements);
    bool present[256] = {};
    for (uint16_t bits : block) present[(bits >> 7) & 0xFF] = true;
    int base = -1;
    for (int top = 255; top >= 0 && base < 0; --top) {
      if (!present[top]) continue;
      const int first = std::max<int>(top - (kWindow - 1), 0);
      int outside = 0;
      for (int e = 0; e < 256; ++e) {
        outside += present[e] && (e < first || e > top);
      }
      if (outside <= kOthers) base = first;
    }
    if (base < 0) return false;
    uint8_t* others = &buffer[OthersOffset(n) + b * kOthers];
    std::fill_n(others, kOthers, 0);
    int code_of[256];
    int used = 0;
    for (int distance = 255; distance >= 0; --distance) {
      const int e = (base + distance) % 256;
      if (!present[e]) continue;
      if (distance < kWindow) {
        code_of[e] = distance;
        continue;
      }
      others[used] = e;
      code_of[e] = kWindow + used++;
    }
    buffer[BaseOffset(n) + b] = base;
    for (int64_t i = 0; i < kBlockElements; ++i) {
      const int64_t k = b * kBlockElements + i;
      buffer[k] = ((block[i] >> 8) & 0x80) | (block[i] & 0x7F);
      uint8_t& pair = buffer[CodesOffset(n) + k / 2];
      const int code = code_of[(block[i] >> 7) & 0xFF];
      pair = k % 2 == 0 ? code : pair | (code << 4);
    }
  }
  return true;
}

void Decompress(absl::Span<const uint8_t> buffer,
                absl::Span<uint16_t> elements) {
  const int64_t n = elements.size();
  CHECK_EQ(n % kBlockElements, 0);
  CHECK_EQ(buffer.size(), ByteSize(n));
  for (int64_t k = 0; k < n; ++k) {
    const int64_t b = k / kBlockElements;
    const int code = (buffer[CodesOffset(n) + k / 2] >> (k % 2 * 4)) & 0xF;
    const int exponent =
        code < kWindow ? buffer[BaseOffset(n) + b] + code
                       : buffer[OthersOffset(n) + b * kOthers + code - kWindow];
    elements[k] =
        ((buffer[k] & 0x80) << 8) | (exponent << 7) | (buffer[k] & 0x7F);
  }
}

}  // namespace xla::lossless
