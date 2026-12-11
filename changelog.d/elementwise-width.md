kind: elementwise workgroup width chosen by the caller
---
- Adds `Slang::lower_spirv_with_width`: `lower_spirv` with `[numthreads(width, 1, 1)]` in place of 256 (ROADMAP row 22,
  slice 2). The default of every other entry point is unchanged.
- Measured on two cards: widths 32 and 64 ran a math-heavy body 3 to 4% faster than 256 on a Radeon 610M; a plain add
  and an RTX 4070 showed no gain of that size. Numbers in `docs/design-device-profile.md`.
- Verified by `tests/elementwise_width.rs`, which shows that only the `[numthreads]` line changes. The new entry point's
  output has not been run on a device.
