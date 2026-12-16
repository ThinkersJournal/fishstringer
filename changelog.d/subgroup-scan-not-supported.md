kind: **BREAKING**: subgroup and block `Scan` of Sum/Prod is not supported
---
`Slang::lower_kernel_hlsl` and `lower_module_hlsl` no longer lower a `Scan` collective at subgroup or block scope: it now declines by name ("Scan collective: not supported on the Slang target"; at block scope, "block-scope collective other than Reduce"). Subgroup `Reduce`, `Shuffle`, `Broadcast`, `Vote` All/Any and block `Reduce` are unchanged. The text of 0.32.0 stays as published. Verified by the collectives tests.
