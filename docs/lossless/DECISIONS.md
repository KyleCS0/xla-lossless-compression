# Lossless layout: design decisions

Each entry: what was decided, why, what was rejected. Newest last.

## 1. Compression is a layout, not a new type or a custom op
An array's type says what it is; its layout says how it is stored. Lossless
storage changes only the second, so programs do not see it.
- Rejected: a new element type. Every op and every library would have to accept it.
- Rejected: compressing inside the program. It would repeat on every run, and
  the uncompressed weights would still be in GPU memory.

## 2. The layout is written as the tiles `(64)(12,4)`
JAX and PJRT already carry tiles on a bf16 array through `jit` and `device_put`.
Tested on an unmodified jaxlib before writing any code.
- Rejected: `element_size_in_bits = 12`. The GPU verifier forbids it for bf16,
  and the real size is not 12 bits.
- Cost: a tiled layout with exactly these numbers now has a meaning of its own.

## 3. Format: a window of 12 exponents plus 4 others per 64 weights
Sign and mantissa stay as they are (8 bits). Weights of one matrix use few
exponents, so 4 bits can name them, with a 5-byte table per 64 weights.
Total 101 bytes per 64 weights, 12.625 bits each.
- Every block has the same size, so the size of an array follows from its shape,
  and one formula restores any element. A separate list of exceptions could take
  less space, but its length depends on the weights.
- Rejected: 14 + 2 (12.375 bits), the format of the earlier prototype. Of 4,680
  large matrices in 11 bf16 models, 4,651 fit it; 4,675 fit 12 + 4.
- 13 + 3 is a close call: 4,673 fit, and all models together take 1% less space.
  12 + 4 covers more matrices, and its 4 others are one 32-bit word, from which a
  shift picks the right one.
- Blocks of 128 or 256 would take up to 2.3% less space, but fewer matrices fit.
  Their speed was not measured.
- Rejected: variable-length codes (about 10.8 bits in other work). An element's
  position would depend on the ones before it, which ordinary elementwise fusion
  cannot express.

## 4. Compression fails loudly if a block does not fit
The compiled conversion checks that every weight got a code, and the program
stops with an error otherwise. A weight never changes silently.
- `lossless_weights.compress` catches that error and keeps the array as it was.
  It also compares the two copies bit by bit before it frees the original.
- Rejected: only the comparison in Python. A program that asks for the layout
  directly would then get a wrong weight without an error.

## 5. The storage boundary is a custom call that becomes a bitcast after fusion
Layout assignment rejects bitcasts, and a fusion that contains this one would be
emitted wrongly. A layout-constrained custom call has neither problem.

## 6. The pass runs right before the "simplification" pipeline
After calls are inlined, so that loops are visible; before DotStrengthReduction,
which decides whether a product reads the compressed matrix directly.

## 7. Elements are restored inside loops, not in front of them
A token loop would otherwise hold every restored matrix for its whole run.
The pass carries the bytes into the loop and drops the array from its state.
The loop keeps the array if its condition reads it or its body changes it.

## 8. Host literals always hold plain elements
Same rule as for int4. Found by a test: literals kept the tiles, so their buffer
was too small and the evaluator wrote past its end.

## 9. Each part of the compressed data is an array of its own until fusion is done
The four parts (planes) of a compressed matrix live in one buffer. Reading them
as slices made XLA copy three of the four to memory first. Cause: when the fusion
cost model fuses a slice into a kernel that already reads the same buffer, it
counts the whole buffer again.
Now a custom call stands for each plane during fusion, and a pass after fusion
turns it into a slice inside the kernel that reads it.
- Rejected: changing the cost model. It decides fusions for every program.

## 10. A loop is widened once, for all its arrays
Widening copies the loop body. One matrix at a time would copy it once per
matrix, 214 times for Gemma 4 E4B, and compile time grows with it.

## 11. The storage order comes from the program
The fused products are fastest when the dimension they sum over is contiguous in
memory. `infer_orders` traces one step and reads the order from the first product
it recognizes for each matrix. It follows common operations only; a matrix it
loses track of is stored row-major, which is correct but can be slower.
- Rejected: a table per model. The first one, written by hand, had one matrix
  type wrong, and it would need work for every model.

## 12. Arrays are compressed by address and freed in groups
JAX's allocator splits a free chunk only if it is at least twice as large as the
request or would leave a large remainder. So compressing one array at a time in
place leaves holes that cannot be used. Now neighbors are freed together, and
small arrays in between wait on the host. Qwen3.5-4B: 6.68 GB in use for 6.64 GB
of weights.

## 13. Restores of different matrices share no operand
Multi-output fusion merges kernels that share an operand. All restores read one
two-element table of shifts, so XLA restored matrices of different layers in one
kernel, and all of them were in memory at once. The prompt step of Gemma 4 12B
then ran out of memory on a 24 GB card. The shift is now computed from the
position.
- Rejected: a change to multi-output fusion. It affects every program.

## 14. The window may end below the largest exponents
It used to end at the largest exponent of the block. A block in Gemma 4 12B's
embedding has two exponents above a window that fits all but four, and that kept
the whole matrix, 2 GB, uncompressed. The format and the restoring code are the
same; only the compressor searches more. It tries at most 5 windows: with i others above the window, 4 - i are left for below it.
- In 11 popular bf16 models with 4,680 large matrices (147 GB), all but 5 now
  fit in at least one order: 4 in Qwen3-8B and 1 in the vision part of
  Qwen3.5-4B do not.

## 15. Compressing keeps one temporary value per element
The program runs while the array and its copy are both in memory. A second value
per element would add 2.8 GB for the largest matrix of Gemma 4 E4B. With exponents
taken as distances to the start of the window, modulo 256, "outside the window" is
one comparison and needs no mask.

## 16. Buffers with another storage order are refused
By default PJRT compares only sizes when it runs a program. Two orders of one
matrix have the same size, so a program would have read wrong numbers without an
error.

## 17. The CPU compiler and the generic transfer manager reject the layout
The size of a shape is computed in one place for all backends. Without the check
a CPU program would use the compressed size for plain elements.

## 18. The cost rule has a file of its own
Whether to restore inside the product or before it is an estimate, and the
weakest part of the design. The test holds 50 products measured on one RTX 4090.
Over these, the chosen way takes on average 1.55 times as long as the faster one.
Most of the large errors are at 2 to 16 rows.

## 19. Why not a JAX library
Tried: a tool that traces a JAX function and rewrites the uses of compressed
weights, on unmodified XLA. For one token at a time it is as fast (Qwen3.5-4B,
Qwen3.5-9B) or 3% slower (Gemma 4 E4B). So speed alone does not justify the layout.
- For the layout: arrays stay ordinary JAX arrays, functions need no wrapping,
  and new ways of using a weight need no new rule. A matrix that is scaled before
  the product needed one in the tool.
- For the tool: it needs no change to XLA. It ran on an unmodified JAX nightly.
- Gemma 4 12B ran out of memory with the tool. The fix of entry 13 did not help
  there, and the cause was not followed further.
