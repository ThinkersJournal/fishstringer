kind: design note for the device profile (docs)
---
`docs/design-device-profile.md` (ROADMAP row 22): what a device profile can and cannot tune in the Slang emitter, a
three-slice proposal starting with a fit check, limits read from two Vulkan devices, and the finding that
`flash_attention.slang` declares 33920 bytes of shared memory, over the Radeon 610M's 32768. The note is documentation only.

Also takes `unpopped` 0.91.2 (with `unpopped-vocab`, `unpopped-convert` and `unpopped-cpu-c`). No source or shipped
`.spv` changes; the declared minimum Rust versions are unchanged.
