// SPDX-License-Identifier: MIT OR Apache-2.0
//! `Backend::lower_kernel` for Slang (ROADMAP row 17, doc rows E1, E2, E4, E5, E7 and E12 in part).
//!
//! **Covered:** a *launched* kernel whose parameters are buffers of `F32`/`I32`/`U32` (any known rank) and scalars of
//! those types, with the statements `Let`, `Load`, `Assign`, `Store` and the expressions `Local`, `Const`, `ConstInt`,
//! `Exec` (`ThreadIdx`, `BlockIdx`, `BlockDim`, `GridDim`), `Add`, `Sub`, `Mul`, and `Abs` of an `F32`.
//!
//! **Control flow and masks (E4).** `If`, `While`, `For`, `Break`, `Continue`, `Return`, `MaskedLoad`, `MaskedStore`, with
//! the comparisons `CmpEq/Ne/Lt/Le/Gt/Ge` as conditions. A condition or mask that is not a comparison is tested `!= 0`. A
//! masked access sits inside the branch, so memory is untouched when the mask is false. A `For` is emitted only when its
//! step is a nonzero constant at compile time (a literal, or `BlockDim`/fixed `GridDim` products, as a grid-stride loop uses) (the oracle traps on a zero step and a GPU cannot): otherwise it declines
//! `For: step not a nonzero constant`. Its bounds are evaluated once. No loop hint is emitted (the IR has none). Locals are
//! declared once at the top of the entry, because the IR scopes a local by its declaring statement.
//!
//! **Views (E2).** `Place::Logical` means "through the view": the element offset is
//! `base + sum(coord_d * stride_d)`, computed in `int64_t`. Each buffer's strides and base, and every scalar parameter,
//! live in one `ConstantBuffer` bound after the buffers, and the interface's `ParamsBlock` gives the byte offset of each
//! field. Field order is parameter order: a scalar is `p<i>`; a buffer is `b<i>_stride0 .. b<i>_stride<rank-1>`, then
//! `b<i>_base`. There is no shape field: **no bounds check is emitted** (the oracle's out-of-range access is an error and a
//! GPU cannot trap, so the launcher must pass views that keep every access in range). The block holds `int64_t` fields,
//! so the device needs `shaderInt64` (the capability vocabulary for that is row E19; the interface carries it as a
//! fidelity note until then).
//!
//! **Allocations (E5).** A static `Shared` allocation is a module-scope `groupshared T a<k>[N]`, a static `Private` one a
//! function-local array; `Place::Alloc` indexes it by its flat element index. `Constant`/`Global` allocations and
//! `Extent::Param` decline. Without barriers (E7) a shared array can only be used per-thread.
//!
//! **Barriers and fences (E7).** `Barrier{Block}` is `GroupMemoryBarrierWithGroupSync()`, `Barrier{Subgroup}`
//! `AllMemoryBarrierWithWaveSync()`; a `Fence` is `GroupMemoryBarrier()` (block), `AllMemoryBarrier()` (subgroup) or
//! `DeviceMemoryBarrier()` (device). Slang's barriers take no memory order, so every `MemoryOrder` maps to the same full
//! barrier: stronger and so correct, the order distinction is lost. Device and cluster barriers are target gaps (`gaps.rs`).
//!
//! **Execution ids (E12).** `LaneId` is `WaveGetLaneIndex()`, `SubgroupSize` `WaveGetLaneCount()`, `SubgroupId` the derived
//! `SV_GroupIndex / WaveGetLaneCount()`, `DeviceRank`/`DeviceCount` the constants `0`/`1` (a multi-device launch is a gap). The subgroup ids read the device's own subgroup size; the sizes the kernel is valid for are
//! `LaunchShape::subgroup`, which the core-derived half of the interface already carries for the launcher to enforce.
//! Vulkan's workgroup-size and dispatch limits are device properties this emitter does not see: a launch over them is
//! the launcher's error until the capability vocabulary of row E19 gives the emitter the limits to decline on.
//!
//! **Atomics (E10).** `AtomicRmw` is `InterlockedAdd/Max/Min/And/Or/Xor/Exchange(dest, value[, old])` and `AtomicCas`
//! `InterlockedCompareExchange(dest, expected, desired[, old])`, on an `I32`/`U32` buffer or shared element. Slang takes
//! neither scope nor memory order (Vulkan fixes the scope by the storage), so both are dropped: the result is at least as
//! strong as asked. Float and 64-bit atomics decline by name until the capability vocabulary (row E19) can say the device
//! has them; a cluster scope or a peer place is a target gap (`gaps.rs`).
//!
//! **16-bit floats (E11).** `F16` is `half`. `Bf16` has no Slang scalar: a buffer element is `uint16_t` (widened by
//! `bf16_to_f32_`, narrowed by `f32_to_bf16_`, round-to-nearest-even), a local or allocation is a `float` holding a
//! bf16-representable value, and each `Add`/`Sub`/`Mul` is rounded back (`bf16r_`). Needs `shaderFloat16` and 16-bit
//! storage (a fidelity note until row E19). 16-bit scalar parameters and fp8 decline; a packed local is a lane array that only `Pack` writes and `Extract` reads (B4). Not yet compared
//! against the oracle exhaustively: that needs a device.
//!
//! **Paged gather (E13).** `I64` is `int64_t` (needs `shaderInt64`) and `Cast` lowers for int to int (`Wrap`) and to
//! `F32`/`F16` (`NearestEven`, `Wrap`); float to int, other modes and `Bf16` decline. A buffer index is 32-bit in Slang, so
//! a cache past 2^32 elements is the launcher's to keep out. Integer `Div`/`Rem` are not in the IR: loop over pages.
//!
//! **Required capabilities (E19).** The interface's `requires` lists the `vulkan:` `<arith>` tokens the source needs (`i64`,
//! `f16`, `st16`, `i16`); the consumer gates on them against its target. The emitter sees no target.
//!
//! **Everything else is refused** with `UnsupportedKernel` and a reason saying what is not lowered yet; nothing is
//! approximated. The gap scan in `gaps.rs` runs first, so a construct outside the target gets its own reason.

use std::collections::BTreeSet;
use unpopped::backend::{GeneratedKernel, LowerError};
use unpopped::exec::{ExecId, Extent, MemorySpace, Scope};

use unpopped::ir::{BinaryOp, QualOp, ReduceOp, RoundMode, Saturation, ScalarExpr, UnaryOp};
use unpopped::kernel::{
    AtomicOp, Block, BodyText, BufferRole, CallArg, CollectiveKind, KernelFn, Module, ParamKind,
    Place, ShuffleMode, Stmt, VoteKind, check_kernel, check_module,
};
use unpopped::kernel_interface::{Binding, KernelInterface, ParamsBlock, ParamsBlockField};
use unpopped_vocab::ElementKind;

fn no(kernel: &KernelFn, what: &str) -> LowerError {
    LowerError::UnsupportedKernel {
        detail: format!(
            "slang: {what} is not lowered yet (kernel `{}`)",
            kernel.name
        ),
    }
}

fn ctype(kernel: &KernelFn, dt: ElementKind) -> Result<&'static str, LowerError> {
    match dt {
        ElementKind::F32 => Ok("float"),
        // `half` is native. `Bf16` has no Slang scalar: a value is a `float` that always holds a bf16-representable number,
        // rounded after every operation, and is only 16 bits wide in a buffer (see `storage_ty`).
        ElementKind::F16 => Ok("half"),
        ElementKind::Bf16 => Ok("float"),
        ElementKind::I32 => Ok("int"),
        ElementKind::U32 => Ok("uint"),
        // 64-bit indices and offsets (E13); needs shaderInt64, as the params block already does.
        ElementKind::I64 => Ok("int64_t"),
        _ => Err(no(kernel, &format!("element type {dt:?}"))),
    }
}

/// What a buffer element is stored as: `Bf16` is its 16 raw bits, everything else is its compute type.
fn storage_ty(kernel: &KernelFn, dt: ElementKind) -> Result<&'static str, LowerError> {
    if sub_byte(dt) {
        return Ok("uint");
    }
    if dt == ElementKind::Bf16 {
        return Ok("uint16_t");
    }
    ctype(kernel, dt)
}

/// The element type of a place.
fn place_elem(kernel: &KernelFn, p: &Place) -> Option<ElementKind> {
    match p {
        Place::Alloc { alloc, .. } => kernel.allocs.get(*alloc as usize).map(|a| a.elem),
        Place::Logical { buffer, .. } => match kernel.params.get(*buffer as usize).map(|q| &q.kind)
        {
            Some(ParamKind::Buffer { elem, .. }) => Some(*elem),
            _ => None,
        },
        _ => None,
    }
}

/// A `Bf16` buffer element (not an allocation: those hold the compute `float` directly) needs a conversion on every access.
fn is_bf16_buffer(kernel: &KernelFn, p: &Place) -> bool {
    matches!(p, Place::Logical { .. }) && place_elem(kernel, p) == Some(ElementKind::Bf16)
}

/// The element type of an expression, where the lowering needs it (a `Cast` is checked against its source).
fn expr_ty(kernel: &KernelFn, e: &ScalarExpr) -> Option<ElementKind> {
    match e {
        ScalarExpr::Local(i) => kernel.locals.get(*i as usize).map(|d| d.elem),
        ScalarExpr::Const(_) => Some(kernel.compute),
        ScalarExpr::ConstInt(_, ek) => Some(*ek),
        ScalarExpr::Exec(_) => Some(ElementKind::U32),
        ScalarExpr::Cast(_, spec) => Some(spec.to),
        ScalarExpr::Add(a, _)
        | ScalarExpr::Sub(a, _)
        | ScalarExpr::Mul(a, _)
        | ScalarExpr::Div(a, _) => expr_ty(kernel, a),
        ScalarExpr::Unary(UnaryOp::Abs, a) => expr_ty(kernel, a),
        ScalarExpr::Binary(BinaryOp::Min | BinaryOp::Max, a, _) => expr_ty(kernel, a),
        _ => None,
    }
}

fn is_int_ty(t: ElementKind) -> bool {
    matches!(t, ElementKind::I32 | ElementKind::U32 | ElementKind::I64)
}

fn is_float_ty(t: ElementKind) -> bool {
    matches!(t, ElementKind::F32 | ElementKind::F16)
}

/// A 4-bit integer element. A buffer of them is packed two to a byte, the first (even) element in the low nibble, and is read as
/// `uint` words; a local holds the value already widened (`I4` sign-extended, `U4` zero-extended), and only a widening `Cast`
/// to an integer consumes it.
fn sub_byte(t: ElementKind) -> bool {
    matches!(t, ElementKind::U4 | ElementKind::I4)
}

/// Whether an expression is a `Bf16` value (so an arithmetic result must be rounded back to bf16).
fn is_bf16(kernel: &KernelFn, e: &ScalarExpr) -> bool {
    match e {
        ScalarExpr::Local(i) => kernel
            .locals
            .get(*i as usize)
            .is_some_and(|d| d.elem == ElementKind::Bf16),
        ScalarExpr::Const(_) => kernel.compute == ElementKind::Bf16,
        ScalarExpr::Add(a, b) | ScalarExpr::Sub(a, b) | ScalarExpr::Mul(a, b) => {
            is_bf16(kernel, a) || is_bf16(kernel, b)
        }
        _ => false,
    }
}

/// Round `v` to the nearest bf16 (ties to even), as the `f32_to_bf16_` helper does at run time.
pub(crate) fn round_bf16(v: f64) -> f64 {
    let f = v as f32;
    if f.is_nan() || f.is_infinite() {
        return f64::from(f);
    }
    let b = f.to_bits();
    let r = (b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16;
    f64::from(f32::from_bits(r << 16))
}

pub(crate) const BF16_HELPERS: &str = "float bf16_to_f32_(uint16_t v) { return asfloat(((uint)v) << 16); }
uint16_t f32_to_bf16_(float f)
{
    uint b = asuint(f);
    if ((b & 0x7fffffffu) > 0x7f800000u) { return (uint16_t)((b >> 16) | 0x40u); } // NaN stays a (quiet) NaN
    return (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
float bf16r_(float f) { return bf16_to_f32_(f32_to_bf16_(f)); }
";

/// Round `v` to the nearest f16 (ties to even), as the `f32_to_f16_` helper does at run time.
pub(crate) fn round_f16(v: f64) -> f64 {
    let f = v as f32;
    if f.is_nan() || f.is_infinite() {
        return f64::from(f);
    }
    if f.abs() >= 65520.0 {
        return f64::from(f32::INFINITY.copysign(f));
    }
    // The spacing of f16 at `f`: 2^-24 up to 2^-14 (subnormals), then 2^(exponent - 10).
    let e = ((f.to_bits() >> 23) & 0xff).max(113) - 10;
    let step = f32::from_bits(e << 23);
    f64::from((f / step).round_ties_even() * step)
}

/// The elementwise path's f16: a buffer element is its 16 raw bits and arithmetic is `float`. Both conversions are integer
/// bit work, so no device conversion, rounding mode or denorm mode is involved. A NaN keeps its sign and upper payload bits
/// and is made quiet (the `half` crate's rule).
pub(crate) const F16_HELPERS: &str = "float f16_to_f32_(uint16_t v)
{
    uint s = ((uint)v & 0x8000u) << 16;
    uint e = ((uint)v >> 10) & 0x1fu;
    uint m = (uint)v & 0x3ffu;
    if (e == 31u) { return asfloat(s | 0x7f800000u | (m != 0u ? 0x400000u | (m << 13) : 0u)); }
    if (e != 0u) { return asfloat(s | ((e + 112u) << 23) | (m << 13)); }
    if (m == 0u) { return asfloat(s); }
    uint h = firstbithigh(m);
    return asfloat(s | ((h + 103u) << 23) | ((m << (23u - h)) & 0x7fffffu));
}
uint16_t f32_to_f16_(float f)
{
    uint b = asuint(f);
    uint s = (b >> 16) & 0x8000u;
    uint a = b & 0x7fffffffu;
    if (a > 0x7f800000u) { return (uint16_t)(s | 0x7e00u | ((a >> 13) & 0x3ffu)); }
    if (a >= 0x477ff000u) { return (uint16_t)(s | 0x7c00u); }
    if (a >= 0x38800000u)
    {
        uint r = a - 0x38000000u;
        return (uint16_t)(s | ((r + 0xfffu + ((r >> 13) & 1u)) >> 13));
    }
    if (a <= 0x33000000u) { return (uint16_t)s; }
    uint man = (a & 0x7fffffu) | 0x800000u;
    uint shift = 126u - (a >> 23);
    uint q = man >> shift;
    uint rem = man & ((1u << shift) - 1u);
    uint mid = 1u << (shift - 1u);
    if (rem > mid || (rem == mid && (q & 1u) != 0u)) { q += 1u; }
    return (uint16_t)(s | q);
}
float f16r_(float f) { return f16_to_f32_(f32_to_f16_(f)); }
";

/// A correctly rounded `float` divide from floating-point operations only: a reciprocal seed, one fused Newton step,
/// the quotient, then two fused residual corrections. Where both operands and the quotient are finite and between 2^-100
/// and 2^100 in magnitude (so the reciprocal, the quotient and the residual stay normal) it matches IEEE
/// round-to-nearest-even; NaN, zero and infinity operands are spelled out by hand (a plain `/` gave NaN for infinity over the largest finite
/// float on an RTX 4070 Laptop); every other finite operand pair outside that range is the plain `/`, whose rounding Vulkan
/// leaves 2.5 ULP wide and whose subnormal results a device may flush. Emitted only into a
/// kernel that divides.
const DIV_F32_HELPER: &str = "float div_f32_(float a, float b)
{
    uint sg = (asuint(a) ^ asuint(b)) & 0x80000000u;
    if (isnan(a) || isnan(b) || (isinf(a) && isinf(b)) || (a == 0.0f && b == 0.0f)) { return asfloat(0x7fc00000u); }
    if (isinf(a) || b == 0.0f) { return asfloat(sg | 0x7f800000u); }
    if (isinf(b) || a == 0.0f) { return asfloat(sg); }
    float aa = abs(a);
    float ab = abs(b);
    if (!(aa >= 7.888609e-31f && aa <= 1.2676506e30f && ab >= 7.888609e-31f && ab <= 1.2676506e30f)) { return a / b; }
    float y = 1.0f / b;
    float q = a * y;
    if (!(abs(q) >= 7.888609e-31f && abs(q) <= 1.2676506e30f)) { return a / b; }
    float e = fma(-b, y, 1.0f);
    y = fma(y, e, y);
    q = a * y;
    float r = fma(-b, q, a);
    q = fma(r, y, q);
    r = fma(-b, q, a);
    return fma(r, y, q);
}
";

fn axis(a: u8) -> Option<&'static str> {
    ["x", "y", "z"].get(usize::from(a)).copied()
}

/// The value of a `For` step known when the kernel is compiled: integer constants, `BlockDim`, a fixed `GridDim`, their
/// products and sums, and integer casts of those. Every value on the way must fit `int`, so no emitted type would wrap it.
fn const_step(kernel: &KernelFn, e: &ScalarExpr) -> Option<i64> {
    let fits = |v: i64| i32::try_from(v).is_ok().then_some(v);
    let go = |x: &ScalarExpr| const_step(kernel, x);
    match e {
        ScalarExpr::ConstInt(v, ek) if is_int_ty(*ek) => i64::try_from(*v).ok().and_then(fits),
        ScalarExpr::Exec(ExecId::BlockDim(a)) => {
            let n = kernel.launch.as_ref()?.block.get(usize::from(*a))?;
            fits(i64::from(*n))
        }
        ScalarExpr::Exec(ExecId::GridDim(a)) => {
            let l = kernel.launch.as_ref().filter(|l| l.grid_dims.is_none())?;
            fits(i64::from(*l.grid.get(usize::from(*a))?))
        }
        ScalarExpr::Add(a, b) => fits(go(a)?.checked_add(go(b)?)?),
        ScalarExpr::Mul(a, b) => fits(go(a)?.checked_mul(go(b)?)?),
        ScalarExpr::Cast(x, spec) if is_int_ty(spec.to) && spec.sat == Saturation::Wrap => {
            go(x).filter(|v| spec.to != ElementKind::U32 || *v >= 0)
        }
        _ => None,
    }
}

fn spell(kernel: &KernelFn, e: &ScalarExpr) -> Result<String, LowerError> {
    // A callee has no launch: BlockDim/GridDim in it are declined by name; the entry always has one.
    let launch = kernel.launch.as_ref();
    let bin = |a: &ScalarExpr, op: &str, b: &ScalarExpr| -> Result<String, LowerError> {
        if [a, b]
            .iter()
            .any(|x| expr_ty(kernel, x).is_some_and(sub_byte))
        {
            return Err(no(
                kernel,
                "arithmetic or a comparison on a 4-bit integer (only a widening Cast lowers)",
            ));
        }
        Ok(format!(
            "({} {op} {})",
            spell(kernel, a)?,
            spell(kernel, b)?
        ))
    };
    // A bf16 result is rounded after each operation, as the oracle does.
    let arith = |a: &ScalarExpr, op: &str, b: &ScalarExpr| -> Result<String, LowerError> {
        let t = bin(a, op, b)?;
        Ok(if is_bf16(kernel, a) || is_bf16(kernel, b) {
            format!("bf16r_{t}")
        } else {
            t
        })
    };
    match e {
        ScalarExpr::Local(i) if packed_lanes(kernel, *i).is_some() => Err(no(
            kernel,
            "a packed local used as a whole value (only `Pack` writes one and `Extract` reads one)",
        )),
        ScalarExpr::Extract(inner, lane) => match &**inner {
            ScalarExpr::Local(i) if packed_lanes(kernel, *i).is_some_and(|n| *lane < n) => {
                Ok(format!("l{i}[{lane}]"))
            }
            _ => Err(no(kernel, "an `Extract` of anything but a packed local")),
        },
        ScalarExpr::Local(i) => Ok(format!("l{i}")),
        ScalarExpr::Const(v) if kernel.compute == ElementKind::F32 => Ok(crate::slang_const(*v)),
        ScalarExpr::Const(v) if kernel.compute == ElementKind::F16 => {
            Ok(format!("((half){})", crate::slang_const(*v)))
        }
        ScalarExpr::Const(v) if kernel.compute == ElementKind::Bf16 => {
            Ok(crate::slang_const(round_bf16(*v)))
        }
        ScalarExpr::ConstInt(v, ek) => Ok(format!("(({}){v})", ctype(kernel, *ek)?)),
        ScalarExpr::Exec(ExecId::ThreadIdx(a)) => axis(*a)
            .map(|c| format!("tid_.{c}"))
            .ok_or_else(|| no(kernel, "ThreadIdx axis")),
        ScalarExpr::Exec(ExecId::BlockIdx(a)) => axis(*a)
            .map(|c| format!("bid_.{c}"))
            .ok_or_else(|| no(kernel, "BlockIdx axis")),
        ScalarExpr::Exec(ExecId::BlockDim(a)) => launch
            .ok_or_else(|| no(kernel, "a launch id in a callee"))?
            .block
            .get(usize::from(*a))
            .map(|n| format!("{n}u"))
            .ok_or_else(|| no(kernel, "BlockDim axis")),
        ScalarExpr::Exec(ExecId::GridDim(a)) => launch
            .ok_or_else(|| no(kernel, "a launch id in a callee"))
            // With `grid_dims` the grid comes from the launch's arguments and `grid` is a placeholder `[1, 1, 1]`.
            .and_then(|l| match l.grid_dims {
                None => Ok(l),
                Some(_) => Err(no(kernel, "GridDim of a grid derived from parameters")),
            })?
            .grid
            .get(usize::from(*a))
            .map(|n| format!("{n}u"))
            .ok_or_else(|| no(kernel, "GridDim axis")),
        // Subgroup ids are WaveGet* intrinsics; the subgroup id is derived (linear thread index / subgroup size). One device
        // only: a multi-device launch is a target gap before this runs.
        ScalarExpr::Exec(ExecId::LaneId) => Ok("WaveGetLaneIndex()".into()),
        ScalarExpr::Exec(ExecId::SubgroupSize) => Ok("WaveGetLaneCount()".into()),
        ScalarExpr::Exec(ExecId::SubgroupId) => Ok("(gi_ / WaveGetLaneCount())".into()),
        ScalarExpr::Exec(ExecId::DeviceRank) => Ok("0u".into()),
        ScalarExpr::Exec(ExecId::DeviceCount) => Ok("1u".into()),
        // Conversions the C cast does exactly: integer to integer (wrapping) and integer or float to a float
        // (round to nearest even). Float to integer, other rounding or saturation, and `Bf16` decline.
        ScalarExpr::Cast(x, spec) => {
            let to = spec.to;
            let from = expr_ty(kernel, x).ok_or_else(|| no(kernel, "a Cast of this operand"))?;
            let ok = ((is_int_ty(from) || sub_byte(from))
                && is_int_ty(to)
                && spec.sat == Saturation::Wrap)
                || ((is_int_ty(from) || is_float_ty(from))
                    && is_float_ty(to)
                    && spec.round == RoundMode::NearestEven
                    && spec.sat == Saturation::Wrap);
            if !ok {
                return Err(no(
                    kernel,
                    "this Cast (only int-to-int Wrap and to-float NearestEven lower)",
                ));
            }
            Ok(format!("(({})({}))", ctype(kernel, to)?, spell(kernel, x)?))
        }
        ScalarExpr::IntOp3(..) => Err(no(
            kernel,
            "the IntOp3 expression (unpopped 0.128): declined by name",
        )),
        ScalarExpr::Add(a, b) => arith(a, "+", b),
        ScalarExpr::Sub(a, b) => arith(a, "-", b),
        ScalarExpr::Mul(a, b) => arith(a, "*", b),
        // F32 only: a correctly rounded divide built from floating-point operations (`DIV_F32_HELPER`), because a plain `/`
        // is SPIR-V OpFDiv, which Vulkan lets be 2.5 ULP off (measured 1 ULP on an RTX 4070 Laptop). Other types decline.
        ScalarExpr::Div(a, b)
            if expr_ty(kernel, a) == Some(ElementKind::F32)
                && expr_ty(kernel, b) == Some(ElementKind::F32) =>
        {
            Ok(format!(
                "div_f32_({}, {})",
                spell(kernel, a)?,
                spell(kernel, b)?
            ))
        }
        // Integer Min/Max are exact (`min`/`max` of two I32 or two U32); a float one declines by name: the NaN rule of the
        // HLSL intrinsic is unmeasured (the same reason as a float Reduce Max/Min).
        ScalarExpr::Binary(op @ (BinaryOp::Min | BinaryOp::Max), a, b) => {
            let int32 = |t| matches!(t, Some(ElementKind::I32 | ElementKind::U32));
            let (ta, tb) = (expr_ty(kernel, a), expr_ty(kernel, b));
            if !(int32(ta) && ta == tb) {
                return Err(no(
                    kernel,
                    &format!("a {op:?} of these operands (only I32/U32 of one type lowers)"),
                ));
            }
            let f = if *op == BinaryOp::Min { "min" } else { "max" };
            Ok(format!("{f}({}, {})", spell(kernel, a)?, spell(kernel, b)?))
        }
        ScalarExpr::Binary(op, a, b) => match cmp_op(*op) {
            Some(c) => bin(a, c, b),
            None => Err(no(kernel, "this expression")),
        },
        // `|x|` clears the sign bit and nothing else, so a NaN keeps its payload. A `Bf16` value is a `float` that holds a
        // bf16-representable number, so clearing its sign bit is exact and needs no rounding.
        ScalarExpr::Unary(UnaryOp::Abs, a)
            if matches!(
                expr_ty(kernel, a),
                Some(ElementKind::F32 | ElementKind::Bf16)
            ) =>
        {
            Ok(format!(
                "asfloat(asuint({}) & 0x7fffffffu)",
                spell(kernel, a)?
            ))
        }
        // An `F16` is a `half`: clear bit 15 of its 16 raw bits.
        ScalarExpr::Unary(UnaryOp::Abs, a) if expr_ty(kernel, a) == Some(ElementKind::F16) => {
            Ok(format!(
                "asfloat16((uint16_t)(asuint16({}) & (uint16_t)0x7fffu))",
                spell(kernel, a)?
            ))
        }
        // Named, so a decline says which op: the unpopped 0.61 integer bit ops (Popc/Clz/Brev) are not lowered yet
        // (HLSL `countbits`/`firstbithigh`/`reversebits` exist; `firstbithigh(0)` is -1, not the IR's `Clz(0) == w`).
        ScalarExpr::Unary(op, _) => Err(no(kernel, &format!("the unary op {op:?}"))),
        // Select is float-only in unpopped; its cond promotion (f16/bf16 cond to f32, arms picked as raw bits) and the cond's
        // truthiness for NaN are not measured on a device, so it declines by name rather than lowering to `?:`.
        ScalarExpr::Select(..) => Err(no(
            kernel,
            "Select (cond promotion and NaN cond unmeasured on a device)",
        )),
        // No `Qualified` operation is lowered (unpopped 0.68.0 added `QualOp::Cos`); a decline never lowers the bare op.
        ScalarExpr::Qualified(x, _) => Err(no(
            kernel,
            &QualOp::of(x).map_or_else(
                || "a qualified expression".into(),
                |(op, _)| format!("the qualified op {op:?}"),
            ),
        )),
        // unpopped 0.77.0: the checker hoists it into an `ExternCall` for itself only; this lowering does not.
        ScalarExpr::ExternPure { .. } => Err(no(
            kernel,
            "ExternPure (a pure extern call used as a value) is not lowered yet",
        )),
        ScalarExpr::Aggregate(_) | ScalarExpr::Field(..) => {
            Err(no(kernel, "an aggregate expression (Aggregate/Field)"))
        }
        _ => Err(no(kernel, "this expression")),
    }
}

fn cmp_op(op: BinaryOp) -> Option<&'static str> {
    Some(match op {
        BinaryOp::CmpEq => "==",
        BinaryOp::CmpNe => "!=",
        BinaryOp::CmpLt => "<",
        BinaryOp::CmpLe => "<=",
        BinaryOp::CmpGt => ">",
        BinaryOp::CmpGe => ">=",
        _ => return None,
    })
}

/// What an expression is, as far as the conditions need to know: a comparison is a `bool`, everything else a number.
fn is_bool(e: &ScalarExpr) -> bool {
    matches!(e, ScalarExpr::Binary(op, ..) if cmp_op(*op).is_some())
}

/// `e != 0` spelled so that a comparison (already a `bool`) is not compared again.
fn truth(kernel: &KernelFn, e: &ScalarExpr) -> Result<String, LowerError> {
    let s = spell(kernel, e)?;
    Ok(if is_bool(e) { s } else { format!("({s} != 0)") })
}

/// What the lowering writes for a subgroup collective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Mode {
    /// Every collective declines (the default entry points).
    #[default]
    Slang,
    /// HLSL wave intrinsics inside a `__target_switch { case hlsl: }` (valid Slang only; fails for every other target).
    Hlsl,
    /// The same intrinsics, called directly, with no guard: plain HLSL for a consumer that adds its own guards. Safe only
    /// where nothing but an HLSL compiler reads it.
    HlslPlain,
}

impl Mode {
    pub(crate) fn is_hlsl(self) -> bool {
        self != Self::Slang
    }
}

#[derive(Default)]
struct Cx {
    /// Locals a `Let`, `Load`, `MaskedLoad` or `For` declares, in first-seen order.
    declared: BTreeSet<u32>,
    /// Counter for the temporaries a loop's bound needs.
    tmp: u32,
    /// The module a `Call` or `ExternCall` resolves against (E16); `None` for a lone kernel.
    module: Option<std::rc::Rc<ModInfo>>,
    /// What a `Return` returns in a callee with a result (`l<r>`); `None` in an entry and a void callee.
    ret: Option<String>,
    /// True on the explicit HLSL entry points (`Slang::lower_kernel_hlsl`): a subgroup `Collective` lowers, inside a
    /// `__target_switch` that has only `case hlsl`, so a non-HLSL compile of the text fails. Everywhere else a collective declines.
    hlsl: Mode,
    /// The subgroup size `n` the launch states (`min == max`), set on an HLSL entry that has a collective: the emitted
    /// `[WaveSize(n)]` makes the device run waves of exactly `n` lanes, so `n` is spelled as a literal in the shuffles.
    wave: Option<u32>,
    /// Threads in the block (`block` product): a block collective needs it to size its `groupshared` combine array.
    block_threads: u32,
    /// Module-scope `groupshared` declarations the statements need (block collectives), inserted ahead of the entry.
    shared_decl: String,
}

/// What a call site needs to know about the module: each function's Slang name and whether it returns a value, and each
/// extern's name and reference function.
struct ModInfo {
    fns: Vec<(String, bool)>,
    /// Per function, how many values a `CallTuple` receives after the first (the callee's `results`).
    extra: Vec<usize>,
    externs: Vec<(String, Option<u32>)>,
    /// Per extern, whether it has a `"slang"` `Asm` body and no reference: a function `e<decl>` carries it.
    asm: Vec<bool>,
    /// `(callee, parameter)` pairs that some call passes an allocation to: the callee takes that buffer as a generic
    /// `IRWArray<T>` (a `groupshared` or local array is not a `RWStructuredBuffer`).
    generic: BTreeSet<(u32, usize)>,
}

/// Whether `b` holds a `Collective` statement (nested blocks included).
fn has_collective(b: &Block) -> bool {
    b.0.iter().any(|st| match st {
        Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => true,
        Stmt::If { then, els, .. } => has_collective(then) || has_collective(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_collective(body),
        _ => false,
    })
}

/// The subgroup size an HLSL kernel with a collective must state: `launch.subgroup` with `min == max`, a power of two from 4
/// to 128 (the sizes of HLSL's `[WaveSize]` attribute; shader model 6.6, which dxc and the driver must accept: UNVERIFIED on a
/// device). HLSL waves are 32 or 64 lanes and not fixed, the oracle's `n` is the launch's, so a kernel that does not say
/// exactly one size is declined rather than guessed.
fn hlsl_wave_size(kernel: &KernelFn) -> Result<u32, LowerError> {
    let sg = kernel.launch.as_ref().and_then(|l| l.subgroup);
    match sg {
        Some(r) if r.min == r.max && r.min.is_power_of_two() && (4..=128).contains(&r.min) => {
            Ok(r.min)
        }
        Some(_) => Err(no(
            kernel,
            "a collective whose launch states a subgroup size that is not one power of two in 4..=128 (HLSL [WaveSize])",
        )),
        None => Err(no(
            kernel,
            "a collective in a launch that states no subgroup size (HLSL waves are 32 or 64; the oracle's n is the launch's: use LaunchShape::with_subgroup(n, n))",
        )),
    }
}

/// A subgroup collective as HLSL wave intrinsics (board 506), wrapped in a `__target_switch` with `case hlsl` and **no default**:
/// slangc then refuses the text for every other target (SPIR-V, GLSL, Metal, WGSL, CUDA), so this does not lift the SPIR-V and
/// GLSL declines by the back door. `wave` is the launch's subgroup size `n`, a literal here and enforced by the entry's
/// `[WaveSize(n)]`. The semantics follow the unpopped oracle (`oracle/kernel_collective.rs`): `Idx`/`Broadcast` read lane
/// `operand mod n` (a non-negative remainder, also for a negative `I32` operand); `Up` reads lane `i - operand`, `Down`
/// `i + operand`, `Xor` `i ^ operand`, and a lane whose source is outside `0..n` keeps its own value. An unsigned operand is
/// compared in `uint` so a huge value cannot wrap into range.
/// Lowered: `Reduce` of Sum/Prod/Max/Min/And/Or/Xor over `I32`/`U32`/`F32` (a float Max/Min declines: HLSL's NaN rule is
/// UNMEASURED here, and the IR's is NaN-propagating), `Shuffle`, `Vote` All/Any (a `U32` 0/1), `Broadcast`.
fn hlsl_collective(
    kernel: &KernelFn,
    kind: &CollectiveKind,
    value: &ScalarExpr,
    result: u32,
    scope: Scope,
    wave: Option<u32>,
    plain: bool,
    p: &str,
) -> Result<String, LowerError> {
    if scope != Scope::Subgroup {
        return Err(no(kernel, "a collective that is not at subgroup scope"));
    }
    let Some(n) = wave else {
        return Err(no(
            kernel,
            "a collective with no launch-stated subgroup size (HLSL lowering)",
        ));
    };
    let rty = local_ty(kernel, result)?;
    let rel = kernel.locals[result as usize].elem;
    let v = spell(kernel, value)?;
    let lane = "WaveGetLaneIndex()";
    // `Idx`/`Broadcast`: lane `operand mod n`; `(src_valid, src)` for Up/Down/Xor.
    let operand_ty = |e: &ScalarExpr| match expr_ty(kernel, e) {
        Some(t @ (ElementKind::I32 | ElementKind::U32)) => Ok(t),
        _ => Err(no(
            kernel,
            "a shuffle or broadcast lane operand that is not an I32/U32 expression of known type (HLSL lowering)",
        )),
    };
    let modn = |e: &ScalarExpr| -> Result<String, LowerError> {
        let o = spell(kernel, e)?;
        Ok(match operand_ty(e)? {
            ElementKind::U32 => format!("((uint)({o}) % {n}u)"),
            _ => format!("(uint)((((int)({o}) % {n}) + {n}) % {n})"),
        })
    };
    let rhs = match kind {
        CollectiveKind::Vote(VoteKind::All) => {
            format!("WaveActiveAllTrue({}) ? 1u : 0u", truth(kernel, value)?)
        }
        CollectiveKind::Vote(VoteKind::Any) => {
            format!("WaveActiveAnyTrue({}) ? 1u : 0u", truth(kernel, value)?)
        }
        _ if !matches!(rel, ElementKind::I32 | ElementKind::U32 | ElementKind::F32) => {
            return Err(no(
                kernel,
                "a collective over a value type other than I32/U32/F32 (HLSL lowering)",
            ));
        }
        CollectiveKind::Reduce(op) => {
            let f = match (op, is_float_ty(rel)) {
                (ReduceOp::Sum, _) => "WaveActiveSum",
                (ReduceOp::Prod, _) => "WaveActiveProduct",
                (ReduceOp::Max, false) => "WaveActiveMax",
                (ReduceOp::Min, false) => "WaveActiveMin",
                (ReduceOp::And, false) => "WaveActiveBitAnd",
                (ReduceOp::Or, false) => "WaveActiveBitOr",
                (ReduceOp::Xor, false) => "WaveActiveBitXor",
                (ReduceOp::Max | ReduceOp::Min, true) => {
                    return Err(no(
                        kernel,
                        "a float Reduce Max/Min collective (NaN rule of the HLSL intrinsic is unmeasured; the IR's is NaN-propagating)",
                    ));
                }
                _ => return Err(no(kernel, "this collective Reduce op")),
            };
            // HLSL's `WaveActiveBit*` take `uint` only (dxc refuses an `int` argument at every shader model 6_0..6_9:
            // measured by vulkane), so a signed value goes through `uint` and back; the bit pattern is unchanged.
            if rel == ElementKind::I32 && f.starts_with("WaveActiveBit") {
                format!("(int){f}((uint)({v}))")
            } else {
                format!("{f}({v})")
            }
        }
        CollectiveKind::Broadcast { lane: l } => format!("WaveReadLaneAt({v}, {})", modn(l)?),
        CollectiveKind::Shuffle { mode, operand } => {
            if *mode == ShuffleMode::Idx {
                format!("WaveReadLaneAt({v}, {})", modn(operand)?)
            } else {
                let o = spell(kernel, operand)?;
                let (valid, src) = match (operand_ty(operand)?, mode) {
                    (ElementKind::U32, ShuffleMode::Up) => (
                        format!("(uint)({o}) <= {lane}"),
                        format!("{lane} - (uint)({o})"),
                    ),
                    (ElementKind::U32, ShuffleMode::Down) => (
                        format!("(uint)({o}) < {n}u - {lane}"),
                        format!("{lane} + (uint)({o})"),
                    ),
                    (ElementKind::U32, ShuffleMode::Xor) => (
                        format!("({lane} ^ (uint)({o})) < {n}u"),
                        format!("{lane} ^ (uint)({o})"),
                    ),
                    (_, m) => {
                        let src = match m {
                            ShuffleMode::Up => format!("(int){lane} - (int)({o})"),
                            ShuffleMode::Down => format!("(int){lane} + (int)({o})"),
                            ShuffleMode::Xor => format!("(int){lane} ^ (int)({o})"),
                            _ => return Err(no(kernel, "this shuffle mode")),
                        };
                        (format!("({src}) >= 0 && ({src}) < {n}"), src)
                    }
                };
                format!("({valid}) ? WaveReadLaneAt({v}, (uint)({src})) : {v}")
            }
        }
        _ => return Err(no(kernel, "this collective kind (HLSL lowering)")),
    };
    if plain {
        return Ok(format!(
            "{p}l{result} = ({rty})({rhs});
"
        ));
    }
    Ok(format!(
        "{p}__target_switch\n{p}{{\n{p}case hlsl:\n{p}    l{result} = ({rty})({rhs});\n{p}    break;\n{p}}}\n"
    ))
}

/// The HLSL wave intrinsic of a `Reduce` op over `rel` (`I32`/`U32`/`F32`); a float Max/Min declines (the NaN rule is unmeasured).
fn wave_reduce_fn(
    kernel: &KernelFn,
    op: &ReduceOp,
    rel: ElementKind,
) -> Result<&'static str, LowerError> {
    Ok(match (op, is_float_ty(rel)) {
        (ReduceOp::Sum, _) => "WaveActiveSum",
        (ReduceOp::Prod, _) => "WaveActiveProduct",
        (ReduceOp::Max, false) => "WaveActiveMax",
        (ReduceOp::Min, false) => "WaveActiveMin",
        (ReduceOp::And, false) => "WaveActiveBitAnd",
        (ReduceOp::Or, false) => "WaveActiveBitOr",
        (ReduceOp::Xor, false) => "WaveActiveBitXor",
        (ReduceOp::Max | ReduceOp::Min, true) => {
            return Err(no(
                kernel,
                "a float Reduce Max/Min collective (NaN rule of the HLSL intrinsic is unmeasured; the IR's is NaN-propagating)",
            ));
        }
        _ => return Err(no(kernel, "this collective Reduce op")),
    })
}

/// Block-scope `Reduce` (every op the subgroup form lowers), derived from the subgroup intrinsics
/// (E9): each subgroup folds with the wave intrinsic, one lane per subgroup writes its subgroup's total to a `groupshared`
/// array, a plain barrier, every thread folds the totals in subgroup order (left to right), and a second plain barrier lets
/// the array be reused. Block scope only, two plain barriers, no padding or sizing derived from a bank count. A float
/// result differs from a device-native tree in rounding (compare within a band). The block must be a whole number of
/// subgroups of the launch-stated size, and every thread must reach the statement.
fn hlsl_block_collective(
    kernel: &KernelFn,
    kind: &CollectiveKind,
    value: &ScalarExpr,
    result: u32,
    cx: &mut Cx,
    p: &str,
) -> Result<String, LowerError> {
    let Some(n) = cx.wave else {
        return Err(no(
            kernel,
            "a collective with no launch-stated subgroup size (HLSL lowering)",
        ));
    };
    if cx.block_threads == 0 || cx.block_threads % n != 0 {
        return Err(no(
            kernel,
            "a block collective in a block that is not a whole number of subgroups",
        ));
    }
    let nsub = cx.block_threads / n;
    let rty = local_ty(kernel, result)?;
    let rel = kernel.locals[result as usize].elem;
    if !matches!(rel, ElementKind::I32 | ElementKind::U32 | ElementKind::F32) {
        return Err(no(
            kernel,
            "a collective over a value type other than I32/U32/F32 (HLSL lowering)",
        ));
    }
    let v = spell(kernel, value)?;
    let k = cx.tmp;
    cx.tmp += 1;
    let arr = format!("cb{k}_");
    let join = |op: &ReduceOp, a: &str, b: &str| -> Result<String, LowerError> {
        Ok(match op {
            ReduceOp::Sum => format!("({a} + {b})"),
            ReduceOp::Prod => format!("({a} * {b})"),
            ReduceOp::Max => format!("max({a}, {b})"),
            ReduceOp::Min => format!("min({a}, {b})"),
            ReduceOp::And => format!("({a} & {b})"),
            ReduceOp::Or => format!("({a} | {b})"),
            ReduceOp::Xor => format!("({a} ^ {b})"),
            _ => return Err(no(kernel, "this collective Reduce op")),
        })
    };
    let q = format!("{p}    ");
    let mut t = String::new();
    t.push_str(&format!("{q}{rty} x_ = ({rty})({v});\n"));
    match kind {
        CollectiveKind::Reduce(op) => {
            let f = wave_reduce_fn(kernel, op, rel)?;
            let wave = if rel == ElementKind::I32 && f.starts_with("WaveActiveBit") {
                format!("(int){f}((uint)(x_))")
            } else {
                format!("{f}(x_)")
            };
            t.push_str(&format!("{q}{rty} r_ = {wave};\n"));
            t.push_str(&format!(
                "{q}if (WaveIsFirstLane()) {{ {arr}[gi_ / {n}u] = r_; }}\n{q}GroupMemoryBarrierWithGroupSync();\n"
            ));
            t.push_str(&format!("{q}{rty} c_ = {arr}[0];\n"));
            t.push_str(&format!(
                "{q}for (uint i_ = 1; i_ < {nsub}u; i_++) {{ c_ = {}; }}\n",
                join(op, "c_", &format!("{arr}[i_]"))?
            ));
            t.push_str(&format!("{q}l{result} = ({rty})(c_);\n"));
        }
        _ => return Err(no(kernel, "this block collective kind (HLSL lowering)")),
    }
    t.push_str(&format!("{q}GroupMemoryBarrierWithGroupSync();\n"));
    cx.shared_decl.push_str(&format!(
        "groupshared {rty} {arr}[{nsub}]; // block collective\n"
    ));
    Ok(if cx.hlsl == Mode::HlslPlain {
        format!("{p}{{\n{t}{p}}}\n")
    } else {
        format!("{p}__target_switch\n{p}{{\n{p}case hlsl:\n{p}{{\n{t}{p}}}\n{p}    break;\n{p}}}\n")
    })
}

fn pad(ind: usize) -> String {
    "    ".repeat(ind)
}

fn stmts(
    kernel: &KernelFn,
    b: &Block,
    ind: usize,
    cx: &mut Cx,
    out: &mut String,
) -> Result<(), LowerError> {
    let p = pad(ind);
    for st in &b.0 {
        match st {
            Stmt::Let { local, init } | Stmt::Assign { local, value: init }
                if packed_lanes(kernel, *local).is_some() =>
            {
                cx.declared.insert(*local);
                out.push_str(&pack_assign(kernel, *local, init, &p)?);
            }
            Stmt::Let { local, init } => {
                cx.declared.insert(*local);
                out.push_str(&format!("{p}l{local} = {};\n", spell(kernel, init)?));
            }
            Stmt::Load { local, place: pl } => {
                scalar_only(kernel, *local)?;
                cx.declared.insert(*local);
                out.push_str(&format!("{p}l{local} = {};\n", read(kernel, pl)?));
            }
            Stmt::Assign { local, value } => {
                out.push_str(&format!("{p}l{local} = {};\n", spell(kernel, value)?));
            }
            Stmt::Store { place: pl, value } => {
                out.push_str(&format!(
                    "{p}{};\n",
                    write(kernel, pl, &spell(kernel, value)?)?
                ));
            }
            // Memory is untouched when the mask is false, so the access sits inside the branch.
            Stmt::MaskedLoad {
                local,
                place: pl,
                mask,
                fill,
            } => {
                scalar_only(kernel, *local)?;
                cx.declared.insert(*local);
                out.push_str(&format!(
                    "{p}if ({}) {{ l{local} = {}; }} else {{ l{local} = {}; }}\n",
                    truth(kernel, mask)?,
                    read(kernel, pl)?,
                    spell(kernel, fill)?
                ));
            }
            Stmt::MaskedStore {
                place: pl,
                value,
                mask,
            } => {
                out.push_str(&format!(
                    "{p}if ({}) {{ {}; }}\n",
                    truth(kernel, mask)?,
                    write(kernel, pl, &spell(kernel, value)?)?
                ));
            }
            Stmt::If { cond, then, els } => {
                out.push_str(&format!("{p}if ({}) {{\n", truth(kernel, cond)?));
                stmts(kernel, then, ind + 1, cx, out)?;
                if els.0.is_empty() {
                    out.push_str(&format!("{p}}}\n"));
                } else {
                    out.push_str(&format!("{p}}} else {{\n"));
                    stmts(kernel, els, ind + 1, cx, out)?;
                    out.push_str(&format!("{p}}}\n"));
                }
            }
            Stmt::While { cond, body } => {
                out.push_str(&format!("{p}while ({}) {{\n", truth(kernel, cond)?));
                stmts(kernel, body, ind + 1, cx, out)?;
                out.push_str(&format!("{p}}}\n"));
            }
            Stmt::For {
                local,
                start,
                end,
                step,
                body,
                ..
            } => {
                // The oracle traps on a zero step and a GPU cannot, so only a constant, nonzero step is emitted.
                let Some(k) = const_step(kernel, step).filter(|k| *k != 0) else {
                    return Err(no(kernel, "For: step not a nonzero constant"));
                };
                let ty = local_ty(kernel, *local)?;
                cx.declared.insert(*local);
                let t = cx.tmp;
                cx.tmp += 1;
                let cmp = if k > 0 { "<" } else { ">" };
                // The bounds are evaluated once, before the first pass.
                out.push_str(&format!(
                    "{p}{{ {ty} e{t}_ = {}; for (l{local} = {}; l{local} {cmp} e{t}_; l{local} += (({ty}){k})) {{\n",
                    spell(kernel, end)?,
                    spell(kernel, start)?
                ));
                stmts(kernel, body, ind + 1, cx, out)?;
                out.push_str(&format!("{p}}} }}\n"));
            }
            // Slang's barriers take no memory order, so every `MemoryOrder` of a fence maps to the same full barrier of its
            // scope: stronger, hence correct, and the order distinction is lost (recorded in the module docs).
            Stmt::Barrier { scope, .. } => match scope {
                Scope::Block => out.push_str(&format!(
                    "{p}GroupMemoryBarrierWithGroupSync();
"
                )),
                Scope::Subgroup => out.push_str(&format!(
                    "{p}AllMemoryBarrierWithWaveSync();
"
                )),
                _ => return Err(no(kernel, "a barrier of this scope")),
            },
            // unpopped 0.64.0 U50: a pure value fact (reads and writes nothing, orders nothing). Omitted, as `unpopped-cpu-c` does;
            // an optimiser-hint lowering is a later row (cluster ruling 2026-11-28). Pinned by `tests/lower_kernel_assume.rs`.
            Stmt::Assume { .. } => {}
            // An async copy lowered as an ordinary synchronous one: each thread copies its `elems` elements with plain loads and
            // stores, in order. There is no commit group, completion flag or counter to emit, so `AsyncCommit` and `AsyncWait`
            // emit nothing (the issuing thread's data has already landed) and the IR's own `Barrier` publishes the tile to the
            // block. Slang has no async copy, so the overlap of copy and compute is lost: correct, not fast. Elements from `valid`
            // on are zero-filled. The cache and prefetch hints mean nothing here. Never a runtime choice between two paths.
            Stmt::CopyAsync {
                dst,
                src,
                elems,
                valid,
                ..
            } => {
                let step = format!("cp{}_", cx.tmp);
                cx.tmp += 1;
                let (d, s) = (
                    place_at(kernel, dst, Some(&step))?,
                    place_at(kernel, src, Some(&step))?,
                );
                let wide = if is_bf16_buffer(kernel, src) {
                    format!("bf16_to_f32_({s})")
                } else {
                    s
                };
                let store = |v: &str| {
                    if is_bf16_buffer(kernel, dst) {
                        format!("{d} = f32_to_bf16_({v});")
                    } else {
                        format!("{d} = {v};")
                    }
                };
                let body = match valid {
                    None => store(&wide),
                    Some(v) => format!(
                        "if ({step} < ({})) {{ {} }} else {{ {d} = 0; }}",
                        spell(kernel, v)?,
                        store(&wide)
                    ),
                };
                out.push_str(&format!(
                    "{p}for (int {step} = 0; {step} < {elems}; {step}++) {{ {body} }}\n"
                ));
            }
            Stmt::AsyncCommit | Stmt::AsyncWait { .. } => {}
            // unpopped 0.66.0 U55: a scheduling hint means nothing (never a fence or barrier); ignoring it is always correct, and
            // omitted, not lowered. Pinned by `tests/libm_decline.rs`.
            Stmt::ScheduleHint { .. } => {}
            Stmt::Fence { scope, .. } => match scope {
                Scope::Block => out.push_str(&format!(
                    "{p}GroupMemoryBarrier();
"
                )),
                Scope::Subgroup => out.push_str(&format!(
                    "{p}AllMemoryBarrier();
"
                )),
                Scope::Device => out.push_str(&format!(
                    "{p}DeviceMemoryBarrier();
"
                )),
                _ => return Err(no(kernel, "a fence of this scope")),
            },
            // Atomics (E10). `InterlockedX(dest, value[, out original])` on a buffer or `groupshared` element. Vulkan fixes the
            // scope by the storage (device for a buffer, workgroup for shared) and Slang takes no memory order, so `scope` and
            // `order` are not spelled; the atomic is at least as strong as asked. Float atomics need a device feature
            // (`VK_EXT_shader_atomic_float`) the emitter cannot see yet (row E19), so they decline by name.
            Stmt::AtomicRmw {
                op,
                place: pl,
                value,
                old,
                ..
            } => {
                atomic_elem(kernel, pl)?;
                let f = match op {
                    AtomicOp::Add => "InterlockedAdd",
                    AtomicOp::Max => "InterlockedMax",
                    AtomicOp::Min => "InterlockedMin",
                    AtomicOp::And => "InterlockedAnd",
                    AtomicOp::Or => "InterlockedOr",
                    AtomicOp::Xor => "InterlockedXor",
                    AtomicOp::Exchange => "InterlockedExchange",
                    // Flush to zero is part of the operation: never spelled as the plain `Add`.
                    AtomicOp::AddFtz => {
                        return Err(no(
                            kernel,
                            "an AddFtz atomic (unpopped 0.128): declined by name",
                        ));
                    }
                    _ => return Err(no(kernel, "this atomic operation")),
                };
                let tail = match old {
                    Some(l) => {
                        cx.declared.insert(*l);
                        format!(", l{l}")
                    }
                    None => String::new(),
                };
                out.push_str(&format!(
                    "{p}{f}({}, {}{tail});\n",
                    place(kernel, pl)?,
                    spell(kernel, value)?
                ));
            }
            Stmt::AtomicCas {
                place: pl,
                expected,
                desired,
                old,
                ..
            } => {
                atomic_elem(kernel, pl)?;
                let tail = match old {
                    Some(l) => {
                        cx.declared.insert(*l);
                        format!(", l{l}")
                    }
                    None => String::new(),
                };
                out.push_str(&format!(
                    "{p}InterlockedCompareExchange({}, {}, {}{tail});\n",
                    place(kernel, pl)?,
                    spell(kernel, expected)?,
                    spell(kernel, desired)?
                ));
            }
            // `AtomicCasWeak` (unpopped 0.133) may fail spuriously; a plain `InterlockedCompareExchange` never does, which a
            // weak contract allows. `stored` is whether the value found was the expected one. Like `AtomicCas`, no memory
            // order, scope, coherent mark or barrier is spelled (Slang's intrinsic takes none).
            Stmt::AtomicCasWeak {
                place: pl,
                expected,
                desired,
                old,
                stored,
                ..
            } => {
                atomic_elem(kernel, pl)?;
                let t = ctype(
                    kernel,
                    place_elem(kernel, pl).ok_or_else(|| no(kernel, "an atomic on this place"))?,
                )?;
                cx.declared.insert(*stored);
                let keep_old = match old {
                    Some(l) => {
                        cx.declared.insert(*l);
                        format!(" l{l} = cw_o_;")
                    }
                    None => String::new(),
                };
                out.push_str(&format!(
                    "{p}{{ {t} cw_e_ = {}; {t} cw_o_; InterlockedCompareExchange({}, cw_e_, {}, cw_o_); l{stored} = (cw_o_ == cw_e_);{keep_old} }}\n",
                    spell(kernel, expected)?,
                    place(kernel, pl)?,
                    spell(kernel, desired)?
                ));
            }
            // E15. A dense f16-in, f32-accumulate `m16n8k16` atom on a 32-thread block lowers through a 16x16x16 subgroup
            // cooperative matrix: the fragments go through `groupshared` tiles by the atom's own id maps, B is padded with zero
            // columns to 16 x 16, and the padding half of D is never read. Every other atom declines by name (sparse and
            // block-scaled atoms are target gaps and never get here).
            Stmt::Mma {
                atom, a, b, c, d, ..
            } => {
                let (ta, tb, tacc) = atom.dtypes();
                let dense_f16 = ta == ElementKind::F16
                    && tb == ElementKind::F16
                    && tacc == ElementKind::F32
                    && atom.dims(0) == (16, 16)
                    && atom.dims(1) == (16, 8)
                    && atom.dims(2) == (16, 8)
                    && atom.lanes() == 32
                    && cx.block_threads == 32;
                if !dense_f16 {
                    return Err(LowerError::UnsupportedKernel {
                        detail: format!(
                            "slang: Mma: no cooperative-matrix shape for this atom `{}` (kernel `{}`)",
                            atom.name(),
                            kernel.name
                        ),
                    });
                }
                let n = cx.tmp;
                cx.tmp += 1;
                let (ids_a, ids_b, ids_c) = (
                    format!("mma{n}_ida"),
                    format!("mma{n}_idb"),
                    format!("mma{n}_idc"),
                );
                let mut decl = String::from("using linalg;\n");
                for (name, which) in [(&ids_a, 0), (&ids_b, 1), (&ids_c, 2)] {
                    decl.push_str(
                        &crate::mma_fragments::mma_fragment_table(name, atom, which)
                            .ok_or_else(|| no(kernel, "an Mma operand without a fragment map"))?,
                    );
                }
                decl.push_str(&format!(
                    "groupshared half mma{n}_a[256];\ngroupshared half mma{n}_b[256];\ngroupshared float mma{n}_c[256];\ngroupshared float mma{n}_d[256]; // Mma (E15): 16 x 16 column-major tiles\n"
                ));
                if !cx.shared_decl.contains("using linalg;") {
                    cx.shared_decl.push_str(&decl);
                } else {
                    cx.shared_decl
                        .push_str(&decl.replacen("using linalg;\n", "", 1));
                }
                let (fa, fb, fc, fd) = (
                    format!("a{a}"),
                    format!("a{b}"),
                    format!("a{c}"),
                    format!("a{d}"),
                );
                out.push_str(&format!("{p}{{ // Mma: 16x16x16 cooperative matrix, B zero-padded, D columns 8..15 dropped\n"));
                out.push_str(&format!(
                    "{p}    for (uint j_ = 0u; j_ < 4u; j_++) {{ uint i_ = 128u + gi_ + 32u * j_; mma{n}_b[i_] = (half)0; mma{n}_c[i_] = 0.0; }}\n"
                ));
                out.push_str(&format!(
                    "{p}    for (uint v_ = 0u; v_ < 8u; v_++) {{ mma{n}_a[{ids_a}[gi_ * 8u + v_]] = {fa}[v_]; }}\n"
                ));
                out.push_str(&format!(
                    "{p}    for (uint v_ = 0u; v_ < 4u; v_++) {{ mma{n}_b[{ids_b}[gi_ * 4u + v_]] = {fb}[v_]; mma{n}_c[{ids_c}[gi_ * 4u + v_]] = {fc}[v_]; }}\n"
                ));
                out.push_str(&format!("{p}    GroupMemoryBarrierWithGroupSync();\n"));
                out.push_str(&format!(
                    "{p}    let ma_ = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>.Load<CoopMatMatrixLayout.ColumnMajor>(mma{n}_a, 0, 16);\n\
{p}    let mb_ = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>.Load<CoopMatMatrixLayout.ColumnMajor>(mma{n}_b, 0, 16);\n\
{p}    let mc_ = CoopMat<float, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>.Load<CoopMatMatrixLayout.ColumnMajor>(mma{n}_c, 0, 16);\n\
{p}    let md_ = coopMatMulAdd<float, false>(ma_, mb_, mc_);\n\
{p}    md_.Store<CoopMatMatrixLayout.ColumnMajor>(mma{n}_d, 0, 16);\n"
                ));
                out.push_str(&format!("{p}    GroupMemoryBarrierWithGroupSync();\n"));
                out.push_str(&format!(
                    "{p}    for (uint v_ = 0u; v_ < 4u; v_++) {{ {fd}[v_] = mma{n}_d[{ids_c}[gi_ * 4u + v_]]; }}\n"
                ));
                out.push_str(&format!(
                    "{p}    GroupMemoryBarrierWithGroupSync();\n{p}}}\n"
                ));
            }
            Stmt::Break => out.push_str(&format!("{p}break;\n")),
            Stmt::Continue => out.push_str(&format!("{p}continue;\n")),
            Stmt::Return => match &cx.ret {
                Some(r) => out.push_str(&format!("{p}return {r};\n")),
                None => out.push_str(&format!("{p}return;\n")),
            },
            // Calls (E16). Scalar arguments by value only; a callee is a Slang function `f<index>`. An `ExternCall` with a
            // `reference` kernel emits a call of the reference body (its semantics are the declaration's by construction).
            Stmt::Call { .. } | Stmt::CallTuple { .. } => {
                let (callee, args, results): (&u32, &Vec<CallArg>, Vec<u32>) = match st {
                    Stmt::Call {
                        callee,
                        args,
                        result,
                    } => (callee, args, result.iter().copied().collect()),
                    Stmt::CallTuple {
                        callee,
                        args,
                        results,
                    } => (callee, args, results.clone()),
                    _ => unreachable!(),
                };
                let mi = cx
                    .module
                    .clone()
                    .ok_or_else(|| no(kernel, "Call outside a module"))?;
                let mut a = Vec::new();
                for x in args.iter() {
                    match x {
                        CallArg::Scalar(e) => a.push(spell(kernel, e)?),
                        // A buffer is passed by alias: the binding, then its strides and base (the callee's parameters).
                        CallArg::Buffer(b) => {
                            let Some(ParamKind::Buffer {
                                rank: Some(rank), ..
                            }) = kernel.params.get(*b as usize).map(|p| &p.kind)
                            else {
                                return Err(no(
                                    kernel,
                                    "Call: a buffer argument whose rank is not declared",
                                ));
                            };
                            let pre = if kernel.launch.is_some() { "pb_." } else { "" };
                            a.push(format!("b{b}"));
                            for d in 0..*rank {
                                a.push(format!("{pre}b{b}_stride{d}"));
                            }
                            a.push(format!("{pre}b{b}_base"));
                        }
                        // An allocation is one-dimensional (the checker holds the parameter to rank 1): the array, stride 1, base 0.
                        CallArg::Alloc(al) => {
                            let Some(d) = kernel.allocs.get(*al as usize) else {
                                return Err(no(kernel, "Call: an unknown allocation"));
                            };
                            if ctype(kernel, d.elem)? != storage_ty(kernel, d.elem)? {
                                return Err(no(
                                    kernel,
                                    "Call: an allocation whose storage type differs from its value type",
                                ));
                            }
                            a.push(format!("a{al}"));
                            a.push("1".to_string());
                            a.push("0".to_string());
                        }
                        _ => return Err(no(kernel, "Call: this kind of argument")),
                    }
                }
                let (name, _) = mi
                    .fns
                    .get(*callee as usize)
                    .ok_or_else(|| no(kernel, "Call: an unknown callee"))?;
                let call = format!("{name}({})", a.join(", "));
                let extra = mi.extra[*callee as usize];
                if results.len() > 1 && results.len() != extra + 1 {
                    return Err(no(kernel, "CallTuple: results do not match the callee"));
                }
                match results.as_slice() {
                    [] => out.push_str(&format!("{p}{call};\n")),
                    [r] if extra == 0 => {
                        cx.declared.insert(*r);
                        out.push_str(&format!("{p}l{r} = {call};\n"));
                    }
                    [r] => {
                        cx.declared.insert(*r);
                        out.push_str(&format!("{p}l{r} = {call}.v0;\n"));
                    }
                    rs => {
                        let t = format!("t{}", out.len());
                        out.push_str(&format!("{p}R{callee} {t} = {call};\n"));
                        for (i, r) in rs.iter().enumerate() {
                            cx.declared.insert(*r);
                            out.push_str(&format!("{p}l{r} = {t}.v{i};\n"));
                        }
                    }
                }
            }
            Stmt::ExternCall {
                decl,
                args,
                results,
                places,
            } => {
                if !places.is_empty() {
                    return Err(no(
                        kernel,
                        "ExternCall with memory operands (unpopped 0.115.0)",
                    ));
                }
                let mi = cx
                    .module
                    .clone()
                    .ok_or_else(|| no(kernel, "ExternCall outside a module"))?;
                let (ename, reference) = mi
                    .externs
                    .get(*decl as usize)
                    .ok_or_else(|| no(kernel, "ExternCall: an unknown declaration"))?;
                if reference.is_none() && mi.asm[*decl as usize] {
                    if results.len() > 1 {
                        return Err(no(kernel, "ExternCall with several results"));
                    }
                    let mut a = Vec::new();
                    for x in args {
                        a.push(spell(kernel, x)?);
                    }
                    let call = format!("e{decl}({})", a.join(", "));
                    match results.first() {
                        Some(r) => {
                            cx.declared.insert(*r);
                            out.push_str(&format!("{p}l{r} = {call};\n"));
                        }
                        None => out.push_str(&format!("{p}{call};\n")),
                    }
                    continue;
                };
                let Some(fi) = reference else {
                    return Err(LowerError::UnsupportedKernel {
                        detail: format!(
                            "slang: ExternCall: no Slang body for extern `{ename}` (kernel `{}`)",
                            kernel.name
                        ),
                    });
                };
                if results.len() > 1 {
                    return Err(no(kernel, "ExternCall with several results"));
                }
                let (name, _) = &mi.fns[*fi as usize];
                let mut a = Vec::new();
                for x in args {
                    a.push(spell(kernel, x)?);
                }
                let call = format!("{name}({})", a.join(", "));
                match results.first() {
                    Some(r) => {
                        cx.declared.insert(*r);
                        out.push_str(&format!("{p}l{r} = {call};\n"));
                    }
                    None => out.push_str(&format!("{p}{call};\n")),
                }
            }
            // Every remaining `Stmt` variant is named, so a variant added by a later Unpopped release breaks this
            // match at compile time instead of falling into a wildcard (unpopped 0.57 made `Stmt` exhaustive on
            // purpose). Only THIS match is exhaustive: `callees`, `alloc_args` and `extern_uses` still end in `_ => {}`
            // and recurse only into If/For/While, which is right while those are the only `Stmt` variants that carry a
            // `Block` (checked against the 0.57.0 source); a new block-carrying variant needs those three updated.
            // The held and U8c ones are declined earlier, by name, in `gaps.rs`, whose wording differs from the
            // text here (the two sites are defence in depth for each other; edit both together).
            Stmt::MulticastLoadReduce { .. } => {
                return Err(no(
                    kernel,
                    "the MulticastLoadReduce statement (Vulkan compute has no multimem)",
                ));
            }
            Stmt::GridDepWait | Stmt::GridDepLaunchDependents => {
                return Err(no(
                    kernel,
                    "a grid-dependency statement (GridDepWait/GridDepLaunchDependents)",
                ));
            }
            Stmt::Collective {
                kind,
                value,
                result,
                scope: Scope::Block,
            } if cx.hlsl.is_hlsl() => {
                cx.declared.insert(*result);
                let text = hlsl_block_collective(kernel, kind, value, *result, cx, &p)?;
                out.push_str(&text);
            }
            Stmt::Collective {
                kind,
                value,
                result,
                scope,
            } if cx.hlsl.is_hlsl() => {
                cx.declared.insert(*result);
                out.push_str(&hlsl_collective(
                    kernel,
                    kind,
                    value,
                    *result,
                    *scope,
                    cx.wave,
                    cx.hlsl == Mode::HlslPlain,
                    &p,
                )?);
            }
            Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => {
                return Err(no(
                    kernel,
                    "a collective statement (held, declined by name on the Slang target)",
                ));
            }
            Stmt::MatrixLoad { .. } | Stmt::MatrixStore { .. } => {
                return Err(no(
                    kernel,
                    "a matrix load/store statement (MatrixLoad/MatrixStore)",
                ));
            }
            Stmt::MbarInit { .. }
            | Stmt::MbarArrive { .. }
            | Stmt::MbarArriveDrop { .. }
            | Stmt::PrefetchBulk { .. }
            | Stmt::MbarCompleteTx { .. }
            | Stmt::MbarWait { .. }
            | Stmt::CopyBulk { .. }
            | Stmt::CopyUnpack { .. }
            | Stmt::MbarInval { .. } => {
                return Err(no(
                    kernel,
                    "an mbarrier statement (held, declined by name on the Slang target)",
                ));
            }
            // Defence in depth, as below: `gaps.rs` declines these first.
            Stmt::LaneShuffle { .. } => {
                return Err(no(
                    kernel,
                    "the LaneShuffle statement (unpopped 0.128): declined by name",
                ));
            }
            Stmt::LoadLanes { .. } | Stmt::StoreLanes { .. } => {
                return Err(no(
                    kernel,
                    "the LoadLanes/StoreLanes statement (unpopped 0.133): declined by name",
                ));
            }
            Stmt::MarkedMaskedLoad { .. }
            | Stmt::AtomicRmwL2 { .. }
            | Stmt::LaneFact { .. }
            | Stmt::SurfaceStore { .. }
            | Stmt::ImageQuery { .. } => {
                return Err(no(
                    kernel,
                    "the MarkedMaskedLoad, AtomicRmwL2, LaneFact, SurfaceStore and ImageQuery statements (unpopped 0.157): declined by name",
                ));
            }
            Stmt::ReleaseAsyncGlobal { .. } | Stmt::CopyTensorMulticast { .. } => {
                return Err(no(
                    kernel,
                    "the ReleaseAsyncGlobal and CopyTensorMulticast statements (unpopped 0.166): declined by name",
                ));
            }
            Stmt::Prefetch { .. } => {
                return Err(no(
                    kernel,
                    "the Prefetch statement (unpopped 0.168): NVIDIA only, declined by name",
                ));
            }
            Stmt::ClusterProxyFence { .. } => {
                return Err(no(
                    kernel,
                    "the ClusterProxyFence statement: Vulkan compute has no thread-block clusters",
                ));
            }
            Stmt::ProxyFence { .. } => {
                return Err(no(
                    kernel,
                    "the ProxyFence statement (U8c, unpopped 0.57.0): Vulkan compute has a single memory proxy and no async-proxy operation to order",
                ));
            }
            Stmt::Wgmma { .. } | Stmt::WgmmaCommit | Stmt::WgmmaFence => {
                return Err(no(
                    kernel,
                    "a Wgmma statement (U8c, unpopped 0.57.0): NVIDIA warpgroup matrix multiply, no Vulkan spelling",
                ));
            }
            // Defence in depth, NOT reachable today: a Tcgen05 statement needs a `Tensor` allocation (the unpopped
            // checker enforces it), and `gaps.rs` and the allocation match decline `Tensor` first. The same holds for
            // Wgmma/WgmmaCommit/ProxyFence (declined in `gaps.rs`), so those arms are kept only so that a new variant
            // still breaks this match at compile time. `u8c_decline_sites_are_reached` pins which site fires.
            Stmt::Tcgen05Mma { .. }
            | Stmt::Tcgen05MmaPair { .. }
            | Stmt::Tcgen05Cp { .. }
            | Stmt::Tcgen05Ld { .. }
            | Stmt::Tcgen05St { .. }
            | Stmt::Tcgen05WaitLd
            | Stmt::Tcgen05WaitSt
            | Stmt::Tcgen05Fence { .. }
            | Stmt::Tcgen05Alloc { .. }
            | Stmt::Tcgen05Dealloc { .. }
            | Stmt::Tcgen05RelinquishPermit => {
                return Err(no(
                    kernel,
                    "a Tcgen05 statement (U8c, unpopped 0.58.0): NVIDIA tensor-memory matrix multiply, no Vulkan spelling",
                ));
            }
            // Defence in depth: `gaps.rs` declines these first; the arm keeps a new variant a compile error here.
            Stmt::TileLoad { .. }
            | Stmt::TileMma { .. }
            | Stmt::TileFill { .. }
            | Stmt::TileStore { .. }
            | Stmt::TileConvert { .. }
            | Stmt::TileAxpby { .. }
            | Stmt::TileShape { .. } => {
                return Err(no(
                    kernel,
                    "a tile statement (TileLoad/TileMma/TileFill/TileStore/TileConvert, unpopped 0.62.0 and 0.116.0): declined by name",
                ));
            }
            Stmt::WgmmaWait { .. } | Stmt::Tcgen05Commit { .. } => {
                return Err(no(
                    kernel,
                    "a pending-matrix-multiply wait (held, declined by name on the Slang target)",
                ));
            }
            // Defence in depth, as above: `gaps.rs` declines it first.
            Stmt::SetPtr { .. } => {
                return Err(no(
                    kernel,
                    "a SetPtr statement (unpopped 0.70.0): declined by name",
                ));
            }
            // Defence in depth, as above: `gaps.rs` declines it first.
            Stmt::StorePtr { .. } | Stmt::PtrToInt { .. } | Stmt::PtrCompare { .. } => {
                return Err(no(
                    kernel,
                    "a pointer statement (StorePtr/PtrToInt/PtrCompare, unpopped 0.139.0): declined by name",
                ));
            }
            // Defence in depth, as above: `gaps.rs` declines it first.
            Stmt::LaunchGrid { .. } => {
                return Err(no(
                    kernel,
                    "a LaunchGrid statement (unpopped 0.67.0): declined by name",
                ));
            }
            Stmt::LetGroup { .. }
            | Stmt::AssignGroup { .. }
            | Stmt::StoreAggregate { .. }
            | Stmt::LoadGroup { .. } => {
                return Err(no(
                    kernel,
                    "an aggregate statement (LetGroup/AssignGroup/StoreAggregate/LoadGroup, unpopped 0.90.0 and 0.115.0)",
                ));
            }
            Stmt::Trap => {
                return Err(no(kernel, "the Trap statement (unpopped 0.81.0)"));
            }
            Stmt::Print { .. } => {
                return Err(no(kernel, "the Print statement (unpopped 0.81.0)"));
            }
            Stmt::Sleep { .. } => {
                return Err(no(kernel, "the Sleep statement (unpopped 0.84.0)"));
            }
            Stmt::Sample { .. } => {
                return Err(no(kernel, "the Sample statement"));
            }
            Stmt::MatVec { .. } | Stmt::OuterAccumulate { .. } => {
                return Err(no(
                    kernel,
                    "a matrix-vector statement (MatVec/OuterAccumulate, unpopped 0.82.0)",
                ));
            }
            // New in unpopped 0.104.0. Defence in depth: `gaps.rs` declines these first.
            Stmt::MarkedLoad { .. } | Stmt::MarkedStore { .. } => {
                return Err(no(
                    kernel,
                    "a marked memory access (MarkedLoad/MarkedStore, volatile or coherent): declined by name, held on the Slang target, see docs/hlsl-subgroup-consumer-note.md row S4",
                ));
            }
            Stmt::AtomicLoad { .. } | Stmt::AtomicStore { .. } => {
                return Err(no(
                    kernel,
                    "a ordered atomic load/store (AtomicLoad/AtomicStore): declined by name; unpopped marks it NVIDIA only",
                ));
            }
            Stmt::ReadCounter { .. } | Stmt::RegisterBudget { .. } => {
                return Err(no(
                    kernel,
                    "a register statement (ReadCounter/RegisterBudget): declined by name; NVIDIA hardware registers",
                ));
            }
            Stmt::StreamKShare { .. } | Stmt::WorkRequest { .. } | Stmt::GridRegisters { .. } => {
                return Err(no(
                    kernel,
                    "a grid scheduling statement (StreamKShare/WorkRequest/GridRegisters): held, declined by name on the Slang target; unpopped marks it NVIDIA only",
                ));
            }
            Stmt::MaskedSync { .. } | Stmt::MaskedCollective { .. } => {
                return Err(no(
                    kernel,
                    "a masked subgroup statement (MaskedSync/MaskedCollective): declined by name; unpopped marks it NVIDIA only",
                ));
            }
            Stmt::MbarExpectTx { .. }
            | Stmt::MbarTestWait { .. }
            | Stmt::MbarInitFence
            | Stmt::MbarCluster { .. }
            | Stmt::CopyBulkMulticast { .. }
            | Stmt::Tcgen05CommitMulticast { .. } => {
                return Err(no(
                    kernel,
                    "a mbarrier statement (MbarExpectTx/MbarTestWait/MbarInitFence/MbarCluster/CopyBulkMulticast/Tcgen05CommitMulticast): held, declined by name on the Slang target",
                ));
            }
            Stmt::CopyBulkStore { .. }
            | Stmt::CopyBulkReduce { .. }
            | Stmt::CopyBulkCluster { .. }
            | Stmt::StoreAsyncCluster { .. }
            | Stmt::BulkCommit
            | Stmt::BulkWait { .. } => {
                return Err(no(
                    kernel,
                    "a bulk store statement (CopyBulkStore/CopyBulkReduce/CopyBulkCluster/StoreAsyncCluster/BulkCommit/BulkWait): declined by name; an asynchronous bulk copy with no Vulkan spelling",
                ));
            }
            Stmt::BindlessLoad { .. } | Stmt::BindlessStore { .. } => {
                return Err(no(
                    kernel,
                    "a bindless statement (BindlessLoad/BindlessStore, unpopped 0.104.0)",
                ));
            }
            Stmt::MmaRawDescriptor { .. } | Stmt::Tcgen05Shift { .. } => {
                return Err(no(
                    kernel,
                    "a raw-descriptor or tcgen05 shift statement (MmaRawDescriptor/Tcgen05Shift, unpopped 0.112.0): declined by name; NVIDIA only, no Vulkan spelling",
                ));
            }
            Stmt::CopyTensor { .. }
            | Stmt::PrefetchTensor { .. }
            | Stmt::CopyTensorStore { .. }
            | Stmt::GatherTensor { .. }
            | Stmt::ScatterTensor { .. }
            | Stmt::TensorMapReplace { .. }
            | Stmt::TensorMapFence { .. }
            | Stmt::TensorMapCopyFence { .. } => {
                return Err(no(
                    kernel,
                    "a tensor-map statement (CopyTensor/PrefetchTensor/CopyTensorStore/GatherTensor/ScatterTensor/TensorMapReplace/TensorMapFence/TensorMapCopyFence, unpopped 0.112.0): declined by name; NVIDIA only, no Vulkan spelling",
                ));
            }
            Stmt::AsyncCopyArrive { .. } => {
                return Err(no(
                    kernel,
                    "an async-copy arrive statement (AsyncCopyArrive: needs an mbarrier, held, declined by name on the Slang target)",
                ));
            }
        }
    }
    Ok(())
}

/// The element type an atomic acts on; only the 32-bit integers have an atomic in core Vulkan compute.
fn atomic_elem(kernel: &KernelFn, p: &Place) -> Result<(), LowerError> {
    let elem = match p {
        Place::Alloc { alloc, .. } => kernel.allocs.get(*alloc as usize).map(|a| a.elem),
        Place::Logical { buffer, .. } => match kernel.params.get(*buffer as usize).map(|q| &q.kind)
        {
            Some(ParamKind::Buffer { elem, .. }) => Some(*elem),
            _ => None,
        },
        _ => None,
    };
    match elem {
        Some(ElementKind::I32 | ElementKind::U32) => Ok(()),
        Some(ElementKind::F32) => Err(no(
            kernel,
            "a float atomic (needs VK_EXT_shader_atomic_float, a capability the emitter does not model yet)",
        )),
        Some(ElementKind::F16 | ElementKind::Bf16) => Err(no(
            kernel,
            "a half-precision atomic (F16/Bf16: Vulkan's float16 atomic add is a device feature the emitter does not model yet)",
        )),
        _ => Err(no(kernel, "an atomic on this element type")),
    }
}

/// A place read as a value (a `Bf16` buffer element is widened to its `float`).
fn read(kernel: &KernelFn, p: &Place) -> Result<String, LowerError> {
    if let Some(e) = place_elem(kernel, p).filter(|e| sub_byte(*e)) {
        // Element `i` of a packed buffer is the nibble `(i & 7)` of word `i >> 3` (the bytes are little-endian words).
        let raw = place_at_inner(kernel, p, None, true)?;
        let (name, off) = raw
            .split_once('[')
            .and_then(|(n, r)| r.strip_suffix(']').map(|o| (n, o)))
            .ok_or_else(|| no(kernel, "this 4-bit buffer place"))?;
        let nib = format!("(({name}[({off}) >> 3] >> ((uint)(({off}) & 7) * 4u)) & 0xfu)");
        return Ok(if e == ElementKind::I4 {
            format!("(((int)({nib} << 28u)) >> 28)")
        } else {
            nib
        });
    }
    let pl = place(kernel, p)?;
    Ok(if is_bf16_buffer(kernel, p) {
        format!("bf16_to_f32_({pl})")
    } else {
        pl
    })
}

/// The statement text storing `value` to a place (a `Bf16` buffer element is rounded and narrowed).
fn write(kernel: &KernelFn, p: &Place, value: &str) -> Result<String, LowerError> {
    let pl = place(kernel, p)?;
    Ok(if is_bf16_buffer(kernel, p) {
        format!("{pl} = f32_to_bf16_({value})")
    } else {
        format!("{pl} = {value}")
    })
}

fn place(kernel: &KernelFn, p: &Place) -> Result<String, LowerError> {
    place_at(kernel, p, None)
}

/// `place`, `step` elements further on in the flat element order (the `i`th element of a copy).
fn place_at(kernel: &KernelFn, p: &Place, step: Option<&str>) -> Result<String, LowerError> {
    place_at_inner(kernel, p, step, false)
}

/// `place_at`; a 4-bit buffer is addressed only by `read`, so any other access to one declines.
fn place_at_inner(
    kernel: &KernelFn,
    p: &Place,
    step: Option<&str>,
    allow_sub_byte: bool,
) -> Result<String, LowerError> {
    if !allow_sub_byte && place_elem(kernel, p).is_some_and(sub_byte) {
        return Err(no(
            kernel,
            "a 4-bit buffer access other than a load widened by a Cast",
        ));
    }
    let plus = step.map(|t| format!(" + {t}")).unwrap_or_default();
    if let Place::Alloc { alloc, index } = p {
        return Ok(format!("a{alloc}[{}{plus}]", spell(kernel, index)?));
    }
    let Place::Logical { buffer, coords } = p else {
        // `Place` is `#[non_exhaustive]`, so a residual arm must stay; the byte-addressed places of unpopped 0.57 are
        // named so a decline says which one and why.
        return Err(match p {
            Place::Raw { .. } => no(
                kernel,
                "a Place::Raw (byte-addressed buffer access; Slang's StructuredBuffer is element-indexed)",
            ),
            Place::AllocRaw { .. } => no(
                kernel,
                "a Place::AllocRaw (byte-addressed allocation access)",
            ),
            _ => no(kernel, "this place"),
        });
    };
    // The entry reads strides/base from the params block; a callee (no launch) takes them as function parameters.
    let pre = if kernel.launch.is_some() { "pb_." } else { "" };
    let mut off = format!("{pre}b{buffer}_base");
    for (d, c) in coords.iter().enumerate() {
        off.push_str(&format!(
            " + (int64_t)({}) * {pre}b{buffer}_stride{d}",
            spell(kernel, c)?
        ));
    }
    Ok(format!("b{buffer}[{off}{plus}]"))
}

/// Lower `kernel`, or say why not. Callers run the gap scan first.
pub(crate) fn lower(kernel: &KernelFn, hlsl: Mode) -> Result<GeneratedKernel, LowerError> {
    check_kernel(kernel).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!(
            "slang: the kernel-layer checker refuses kernel `{}`: {e:?}",
            kernel.name
        ),
    })?;
    // A masked or strided lane access (`LoadLanes`/`StoreLanes`) is lowered as unpopped rewrites it: one scalar access per lane,
    // in lane order, a masked one an `if` on that lane's mask (no wider access, no shuffle). The rewrite also resolves aggregate
    // groups and views, which this target does not lower, so a kernel that has either keeps the old decline.
    if has_lane_access(&kernel.body) && kernel.groups.is_empty() && kernel.views.is_empty() {
        let resolved = kernel.resolve_aggregates();
        return lower_entry(&resolved, None, "", hlsl);
    }
    lower_entry(kernel, None, "", hlsl)
}

/// Whether `b` holds a `LoadLanes` or `StoreLanes` (nested blocks included).
fn has_lane_access(b: &Block) -> bool {
    b.0.iter().any(|st| match st {
        Stmt::LoadLanes { .. } | Stmt::StoreLanes { .. } => true,
        Stmt::If { then, els, .. } => has_lane_access(then) || has_lane_access(els),
        Stmt::For { body, .. } | Stmt::While { body, .. } => has_lane_access(body),
        _ => false,
    })
}

/// The lane count of a packed local (2 or more lanes); `None` for a scalar or an undeclared one.
fn packed_lanes(kernel: &KernelFn, local: u32) -> Option<u8> {
    kernel
        .locals
        .get(local as usize)
        .map(|d| d.lanes)
        .filter(|n| *n > 1)
}

/// The element type of a packed local. A packed `Bf16` lane declines: its rounding after each operation needs the lane's type.
fn packed_ty(kernel: &KernelFn, local: u32) -> Result<&'static str, LowerError> {
    let elem = kernel.locals[local as usize].elem;
    if elem == ElementKind::Bf16 {
        return Err(no(kernel, "a packed local of Bf16 lanes"));
    }
    ctype(kernel, elem)
}

/// A statement that reads into a local needs a scalar one: a packed local is written only by `Pack`.
fn scalar_only(kernel: &KernelFn, local: u32) -> Result<(), LowerError> {
    if packed_lanes(kernel, local).is_some() {
        return Err(no(
            kernel,
            "a load into a packed local (only `Pack` writes one)",
        ));
    }
    Ok(())
}

/// `local = Pack([..])` as a lane-array write: every lane value is computed first, then stored, so a lane may read the local.
fn pack_assign(
    kernel: &KernelFn,
    local: u32,
    init: &ScalarExpr,
    p: &str,
) -> Result<String, LowerError> {
    let n = packed_lanes(kernel, local).unwrap_or(0);
    let ty = packed_ty(kernel, local)?;
    let ScalarExpr::Pack(lanes) = init else {
        return Err(no(
            kernel,
            "a packed local set from anything but `Pack` (HLSL/Slang lane arrays here are written lane by lane)",
        ));
    };
    if lanes.len() != usize::from(n) {
        return Err(no(
            kernel,
            "a `Pack` whose lane count differs from its local",
        ));
    }
    let vals = lanes
        .iter()
        .map(|e| spell(kernel, e).map(|t| format!("({ty})({t})")))
        .collect::<Result<Vec<_>, _>>()?
        .join(", ");
    Ok(format!(
        "{p}{{ {ty} pk_[{n}] = {{ {vals} }}; for (int j_ = 0; j_ < {n}; j_++) {{ l{local}[j_] = pk_[j_]; }} }}\n"
    ))
}

/// The entry kernel, with `prelude` (the callee functions) ahead of the entry point and `mcx` to resolve calls.
fn lower_entry(
    kernel: &KernelFn,
    mcx: Option<std::rc::Rc<ModInfo>>,
    prelude: &str,
    hlsl: Mode,
) -> Result<GeneratedKernel, LowerError> {
    let Some(launch) = kernel.launch.as_ref() else {
        return Err(no(kernel, "a kernel with no launch"));
    };
    ctype(kernel, kernel.compute)?;

    let entry: String = kernel
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let mut s = String::new();
    s.push_str("// Generated by fishstringer-slang-emit (lower_kernel) — do not edit.\n");
    let mut iface = KernelInterface::of(kernel).with_entry_symbol(entry.clone());
    // 16-bit floats: `half` needs the 16-bit arithmetic and storage features; `Bf16` is `uint16_t` storage plus helpers.
    let mut elems = vec![kernel.compute];
    elems.extend(kernel.locals.iter().map(|d| d.elem));
    elems.extend(kernel.allocs.iter().map(|a| a.elem));
    for q in &kernel.params {
        if let ParamKind::Buffer { elem, .. } = &q.kind {
            elems.push(*elem);
        }
    }
    let uses_bf16 = elems.contains(&ElementKind::Bf16);
    let uses_f16 = elems.contains(&ElementKind::F16);
    if uses_bf16 {
        s.push_str(BF16_HELPERS);
    }
    if uses_bf16 || uses_f16 {
        iface = iface.with_fidelity_note(
            "16-bit floats: needs shaderFloat16 and 16-bit storage (bf16 is uint16_t storage with float arithmetic rounded to bf16 after each operation, round-to-nearest-even)",
        );
    }
    // Pass 1: bindings (buffers get dense slots in order) and the params block fields.
    let mut decls = String::new();
    let mut members = String::new();
    let mut prologue = String::new();
    let mut block = Vec::<(String, ElementKind)>::new();
    let mut slot = 0u32;
    for (i, p) in kernel.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Buffer { elem, role, rank } => {
                let Some(rank) = rank else {
                    return Err(no(kernel, "a buffer whose rank is not declared"));
                };
                let ty = storage_ty(kernel, *elem)?;
                let qual = match role {
                    BufferRole::Read => "StructuredBuffer",
                    _ => "RWStructuredBuffer",
                };
                decls.push_str(&format!(
                    "[[vk::binding({slot}, 0)]] {qual}<{ty}> b{i}; // {}\n",
                    p.name
                ));
                iface = iface.with_binding(Binding::new(i, 0, slot));
                slot += 1;
                for d in 0..*rank {
                    members.push_str(&format!("    int64_t b{i}_stride{d};\n"));
                    block.push((format!("b{i}_stride{d}"), ElementKind::I64));
                }
                members.push_str(&format!("    int64_t b{i}_base;\n"));
                block.push((format!("b{i}_base"), ElementKind::I64));
            }
            ParamKind::Scalar { ty, local } => {
                if matches!(ty, ElementKind::F16 | ElementKind::Bf16) {
                    return Err(no(kernel, "a 16-bit float scalar parameter"));
                }
                let t = ctype(kernel, *ty)?;
                members.push_str(&format!("    {t} p{i};\n"));
                block.push((format!("p{i}"), *ty));
                prologue.push_str(&format!("    {t} l{local} = pb_.p{i};\n"));
            }
            ParamKind::Struct { .. } => {
                return Err(no(
                    kernel,
                    "a struct parameter (ParamKind::Struct, unpopped 0.139): declined by name",
                ));
            }
            _ => return Err(no(kernel, "this kind of parameter")),
        }
    }
    if !block.is_empty() {
        s.push_str(&decls);
        s.push_str(&format!(
            "struct Params_\n{{\n{members}}};\n[[vk::binding({slot}, 0)]] ConstantBuffer<Params_> pb_;\n"
        ));
        let mut pb = ParamsBlock::new(0, 1);
        let (mut off, mut align) = (0u32, 1u32);
        for (name, ty) in &block {
            let sz = if *ty == ElementKind::I64 { 8 } else { 4 };
            off = off.next_multiple_of(sz);
            pb = pb.with_field(ParamsBlockField::new(name.clone(), off, *ty));
            off += sz;
            align = align.max(sz);
        }
        pb.size = off.next_multiple_of(align);
        pb.align = align;
        iface = iface.with_params_block(pb).with_fidelity_note(
            "params block holds int64_t strides/bases: needs shaderInt64; no bounds check is emitted",
        );
    } else {
        s.push_str(&decls);
    }
    // Static allocations (E5). `Shared` is a module-scope `groupshared` (an entry-local one is not allowed), `Private` a
    // function-local array. `Constant` has no initializer in the IR, so there is nothing to put in it: declined.
    let mut private = String::new();
    for (k, a) in kernel.allocs.iter().enumerate() {
        let Extent::Static(n) = a.extent else {
            return Err(no(
                kernel,
                "an allocation whose extent is a launch parameter",
            ));
        };
        let ty = ctype(kernel, a.elem)?;
        match a.space {
            MemorySpace::Shared => {
                s.push_str(&format!(
                    "groupshared {ty} a{k}[{n}]; // {}
",
                    a.name
                ));
            }
            MemorySpace::Private => {
                private.push_str(&format!(
                    "    {ty} a{k}[{n}]; // {}
",
                    a.name
                ));
            }
            MemorySpace::Tile => {
                return Err(no(
                    kernel,
                    "a Tile allocation (MemorySpace::Tile, unpopped 0.62.0): declined by name on the Slang target",
                ));
            }
            MemorySpace::Tensor => {
                return Err(no(
                    kernel,
                    "a Tensor-memory allocation (tcgen05 tensor memory, no Vulkan spelling)",
                ));
            }
            _ => return Err(no(kernel, "a Constant or Global allocation")),
        }
    }
    let [bx, by, bz] = launch.block;
    let wave = if hlsl.is_hlsl() && has_collective(&kernel.body) {
        Some(hlsl_wave_size(kernel)?)
    } else {
        None
    };
    let wave_attr = wave.map_or_else(String::new, |n| format!("[WaveSize({n})]\n"));
    let shared_decl_at = s.len();
    s.push_str(prelude);
    s.push_str(&format!(
        "[shader(\"compute\")]\n{wave_attr}[numthreads({bx}, {by}, {bz})]\nvoid {entry}(uint3 tid_ : SV_GroupThreadID, uint3 bid_ : SV_GroupID, uint gi_ : SV_GroupIndex)\n{{\n"
    ));
    s.push_str(&prologue);
    s.push_str(&private);
    // Statements first (collecting every local they declare), then the declarations, hoisted to the top of the entry:
    // the IR scopes a local by its declaring statement, the source declares it once where every use can see it.
    let mut cx = Cx {
        module: mcx,
        hlsl,
        wave,
        block_threads: bx.saturating_mul(by).saturating_mul(bz),
        ..Cx::default()
    };
    let mut body = String::new();
    stmts(kernel, &kernel.body, 1, &mut cx, &mut body)?;
    s.insert_str(shared_decl_at, &cx.shared_decl);
    for l in &cx.declared {
        if let Some(n) = packed_lanes(kernel, *l) {
            let ty = packed_ty(kernel, *l)?;
            let zeros = vec![format!("({ty})0"); usize::from(n)].join(", ");
            s.push_str(&format!("    {ty} l{l}[{n}] = {{ {zeros} }};\n"));
            continue;
        }
        let ty = local_ty(kernel, *l)?;
        s.push_str(&format!("    {ty} l{l} = ({ty})0;\n"));
    }
    s.push_str(&body);
    s.push_str("}\n");
    // bf16 arithmetic runs in `float`, so it takes the float denorm argument.
    let arg_dt = if uses_bf16 {
        ElementKind::F32
    } else {
        kernel.compute
    };
    for a in crate::required_slangc_args(arg_dt) {
        iface = iface.with_compiler_arg(*a);
    }
    // Capabilities the source needs, as `vulkan:` `<arith>` tokens (doc row E19). `with_requires` only records the name; the
    // consumer that holds the target gates on it (`crate::unmet_requirements`). Sorted, so the list is stable.
    let mut needs = BTreeSet::new();
    if s.contains("int64_t") {
        needs.insert("i64");
    }
    if uses_f16 {
        needs.insert("f16");
        needs.insert("st16");
    }
    if uses_bf16 {
        // `uint16_t` buffer elements: 16-bit integer type plus 16-bit storage access.
        needs.insert("i16");
        needs.insert("st16");
    }
    for n in needs {
        iface = iface.with_requires(n);
    }
    if s.contains("CoopMat<") {
        iface = iface.with_fidelity_note(
            "Mma lowers through a 16x16x16 subgroup cooperative matrix (VK_KHR_cooperative_matrix: f16 A and B, f32 accumulator, subgroup scope); the device must list that shape",
        );
    }
    // The divide helper goes ahead of the entry, after the header comment, and only where a divide is spelled.
    if s.contains("div_f32_(") {
        let at = s.find('\n').map_or(0, |i| i + 1);
        s.insert_str(at, DIV_F32_HELPER);
    }
    Ok(GeneratedKernel::new(entry, s).with_interface(iface))
}

fn local_ty(kernel: &KernelFn, local: u32) -> Result<&'static str, LowerError> {
    let d = kernel
        .locals
        .get(local as usize)
        .ok_or_else(|| no(kernel, "an undeclared local"))?;
    // A `Bool` local exists only as the `stored` flag of an `AtomicCasWeak`; no expression reads one yet.
    if d.elem == ElementKind::Bool && d.lanes == 1 {
        return Ok("bool");
    }
    if d.lanes != 1 {
        return Err(no(kernel, "a packed (multi-lane) local"));
    }
    match d.elem {
        ElementKind::U4 => Ok("uint"),
        ElementKind::I4 => Ok("int"),
        e => ctype(kernel, e),
    }
}

/// Every function `b` calls, directly: a `Call`'s callee and an `ExternCall`'s reference kernel.
fn callees(m: &Module, b: &Block, out: &mut Vec<u32>) {
    for st in &b.0 {
        match st {
            Stmt::Call { callee, .. } | Stmt::CallTuple { callee, .. } => out.push(*callee),
            Stmt::ExternCall { decl, .. } => {
                if let Some(r) = m.externs.get(*decl as usize).and_then(|d| d.reference) {
                    out.push(r);
                }
            }
            Stmt::If { then, els, .. } => {
                callees(m, then, out);
                callees(m, els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => callees(m, body, out),
            _ => {}
        }
    }
}

/// Every `(callee, parameter position)` that a call in `b` passes an allocation to.
fn alloc_args(b: &Block, out: &mut Vec<(u32, usize)>) {
    for st in &b.0 {
        match st {
            Stmt::Call { callee, args, .. } | Stmt::CallTuple { callee, args, .. } => {
                for (j, x) in args.iter().enumerate() {
                    if matches!(x, CallArg::Alloc(_)) {
                        out.push((*callee, j));
                    }
                }
            }
            Stmt::If { then, els, .. } => {
                alloc_args(then, out);
                alloc_args(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => alloc_args(body, out),
            _ => {}
        }
    }
}

/// Every extern `b` calls directly.
fn extern_uses(b: &Block, out: &mut Vec<u32>) {
    for st in &b.0 {
        match st {
            Stmt::ExternCall { decl, .. } => out.push(*decl),
            Stmt::If { then, els, .. } => {
                extern_uses(then, out);
                extern_uses(els, out);
            }
            Stmt::For { body, .. } | Stmt::While { body, .. } => extern_uses(body, out),
            _ => {}
        }
    }
}

/// The template of an extern's `"slang"`-keyed `Asm` body, when it has no `reference` (a reference is emitted instead).
fn slang_asm(d: &unpopped::kernel::ExternDecl) -> Option<&str> {
    if d.reference.is_some() || d.results.len() > 1 {
        return None;
    }
    d.bodies.iter().find_map(|b| match (&*b.target, &b.body) {
        ("slang", BodyText::Asm { template, .. }) => Some(template.as_str()),
        _ => None,
    })
}

/// An extern's `spirv_asm` body as a Slang function `e<decl>`. The template's operands `{i}` are the parameters, then the
/// result (`$p<i>`, and `result`); the template is otherwise the author's SPIR-V assembly, passed through.
fn lower_extern_asm(
    k: &KernelFn,
    d: &unpopped::kernel::ExternDecl,
    decl: u32,
    template: &str,
) -> Result<String, LowerError> {
    if !d.mem.is_empty() {
        return Err(no(k, "ExternCall with memory operands (unpopped 0.115.0)"));
    }
    let np = d.params.len();
    let mut body = String::new();
    let mut rest = template;
    while let Some(i) = rest.find('{') {
        body.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        let Some(j) = tail.find('}') else {
            return Err(no(k, "an extern asm template with an unclosed operand"));
        };
        let Ok(n) = tail[..j].trim().parse::<usize>() else {
            return Err(no(k, "an extern asm template with a non-numeric operand"));
        };
        if n < np {
            body.push_str(&format!("$p{n}"));
        } else if n == np && d.results.len() == 1 {
            body.push_str("result");
        } else {
            return Err(no(k, "an extern asm template operand out of range"));
        }
        rest = &tail[j + 1..];
    }
    body.push_str(rest);
    let mut ps = Vec::new();
    for (i, t) in d.params.iter().enumerate() {
        ps.push(format!("{} p{i}", ctype(k, *t)?));
    }
    let sig_ret = match d.results.first() {
        Some(t) => ctype(k, *t)?,
        None => "void",
    };
    let asm = format!("spirv_asm {{ {} }}", body.trim());
    let stmt = if d.results.is_empty() {
        format!("    {asm};\n")
    } else {
        format!("    return {asm};\n")
    };
    Ok(format!(
        "{sig_ret} e{decl}({})\n{{\n{stmt}}}\n",
        ps.join(", ")
    ))
}

/// Lower the module's `entry` kernel with every function it reaches as a Slang function ahead of it (E16). The checker
/// resolves the calls (no cycle, valid callees) first; the callees come out callee-first.
pub(crate) fn lower_module(
    m: &Module,
    entry: u32,
    hlsl: Mode,
) -> Result<GeneratedKernel, LowerError> {
    let Some(ek) = m.fns.get(entry as usize) else {
        return Err(LowerError::UnsupportedKernel {
            detail: format!("slang: the module has no entry function {entry}"),
        });
    };
    check_module(m, entry).map_err(|e| LowerError::UnsupportedKernel {
        detail: format!(
            "slang: the kernel-layer checker refuses module entry `{}`: {e:?}",
            ek.name
        ),
    })?;
    // Reachable functions, callee-first (the call graph is acyclic: the checker said so).
    fn visit(m: &Module, f: u32, seen: &mut Vec<u32>, order: &mut Vec<u32>) {
        if seen.contains(&f) {
            return;
        }
        seen.push(f);
        let mut cs = Vec::new();
        callees(m, &m.fns[f as usize].body, &mut cs);
        for c in cs {
            visit(m, c, seen, order);
        }
        order.push(f);
    }
    let (mut seen, mut order) = (Vec::new(), Vec::new());
    visit(m, entry, &mut seen, &mut order);
    let mi = std::rc::Rc::new(ModInfo {
        fns: m
            .fns
            .iter()
            .enumerate()
            .map(|(i, f)| (format!("f{i}"), f.result.is_some()))
            .collect(),
        extra: m.fns.iter().map(|f| f.results.len()).collect(),
        externs: m
            .externs
            .iter()
            .map(|d| (d.name.clone(), d.reference))
            .collect(),
        asm: m.externs.iter().map(|d| slang_asm(d).is_some()).collect(),
        generic: {
            let mut v = Vec::new();
            for f in &order {
                alloc_args(&m.fns[*f as usize].body, &mut v);
            }
            v.into_iter().collect()
        },
    });
    let mut prelude = String::new();
    let mut uses = Vec::new();
    for f in &order {
        extern_uses(&m.fns[*f as usize].body, &mut uses);
    }
    uses.sort_unstable();
    uses.dedup();
    for u in uses {
        let d = &m.externs[u as usize];
        if let Some(t) = slang_asm(d) {
            prelude.push_str(&lower_extern_asm(&m.fns[entry as usize], d, u, t)?);
        }
    }
    for f in order {
        let k = &m.fns[f as usize];
        if let Some(gap) = crate::gaps::first_gap(k, hlsl.is_hlsl()) {
            return Err(LowerError::UnsupportedKernel {
                detail: format!("{}{gap} (kernel `{}`)", crate::gaps::GAP_PREFIX, k.name),
            });
        }
        if f == entry {
            continue;
        }
        prelude.push_str(&lower_callee(k, f, &mi, hlsl)?);
    }
    if let Some(gap) = crate::gaps::first_gap(ek, hlsl.is_hlsl()) {
        return Err(LowerError::UnsupportedKernel {
            detail: format!("{}{gap} (kernel `{}`)", crate::gaps::GAP_PREFIX, ek.name),
        });
    }
    lower_entry(ek, Some(mi), &prelude, hlsl)
}

/// One callee as a Slang function `f<index>`: scalar parameters by value, the result local returned, no launch, no
/// allocations, no 16-bit floats, no launch ids (a callee takes no hidden state).
fn lower_callee(
    k: &KernelFn,
    f: u32,
    mi: &std::rc::Rc<ModInfo>,
    hlsl: Mode,
) -> Result<String, LowerError> {
    if k.launch.is_some() || !k.allocs.is_empty() {
        return Err(no(k, "a callee with a launch or an allocation"));
    }
    if !k.results.is_empty() && k.result.is_none() {
        return Err(no(k, "a callee with tuple results but no first result"));
    }
    let mut params = Vec::new();
    let mut generics = Vec::new();
    let mut prologue = String::new();
    for (i, p) in k.params.iter().enumerate() {
        match &p.kind {
            ParamKind::Scalar { ty, local } => {
                if matches!(ty, ElementKind::F16 | ElementKind::Bf16) {
                    return Err(no(k, "a callee with a 16-bit float parameter"));
                }
                let t = ctype(k, *ty)?;
                params.push(format!("{t} p{i}"));
                prologue.push_str(&format!("    {t} l{local} = p{i};\n"));
            }
            ParamKind::Buffer { elem, role, rank } => {
                let Some(rank) = rank else {
                    return Err(no(k, "a callee with a buffer whose rank is not declared"));
                };
                if matches!(elem, ElementKind::F16 | ElementKind::Bf16) {
                    return Err(no(k, "a callee with a 16-bit float buffer"));
                }
                let ty = storage_ty(k, *elem)?;
                let qual = match role {
                    BufferRole::Read => "StructuredBuffer",
                    _ => "RWStructuredBuffer",
                };
                if mi.generic.contains(&(f, i)) {
                    generics.push(format!("B{i} : IRWArray<{ty}>"));
                    params.push(format!("B{i} b{i}"));
                } else {
                    params.push(format!("{qual}<{ty}> b{i}"));
                }
                for d in 0..*rank {
                    params.push(format!("int64_t b{i}_stride{d}"));
                }
                params.push(format!("int64_t b{i}_base"));
            }
            _ => return Err(no(k, "a callee with this kind of parameter")),
        }
    }
    if k.locals
        .iter()
        .any(|d| matches!(d.elem, ElementKind::F16 | ElementKind::Bf16))
    {
        return Err(no(k, "a callee with a 16-bit float local"));
    }
    // A function returning several values returns a struct `R<f>` of fields `v0, v1, ...` (the first is `result`).
    let mut tuple_def = String::new();
    let mut ret_expr = k.result.map(|r| format!("l{r}"));
    let ret_ty = match k.result {
        Some(r) if !k.results.is_empty() => {
            let all: Vec<u32> = std::iter::once(r)
                .chain(k.results.iter().copied())
                .collect();
            tuple_def.push_str(&format!("struct R{f}\n{{\n"));
            for (i, l) in all.iter().enumerate() {
                tuple_def.push_str(&format!("    {} v{i};\n", local_ty(k, *l)?));
            }
            tuple_def.push_str("};\n");
            let vals: Vec<String> = all.iter().map(|l| format!("l{l}")).collect();
            ret_expr = Some(format!("R{f}({})", vals.join(", ")));
            format!("R{f}")
        }
        Some(r) => local_ty(k, r)?.to_string(),
        None => "void".to_string(),
    };
    let mut cx = Cx {
        module: Some(mi.clone()),
        ret: ret_expr,
        hlsl,
        ..Cx::default()
    };
    let mut body = String::new();
    stmts(k, &k.body, 1, &mut cx, &mut body)?;
    if ["tid_", "bid_", "gi_"].iter().any(|n| body.contains(n)) {
        return Err(no(k, "a callee that reads a launch id"));
    }
    let mut s = tuple_def;
    let gen_list = if generics.is_empty() {
        String::new()
    } else {
        format!("<{}>", generics.join(", "))
    };
    s.push_str(&format!(
        "{ret_ty} f{f}{gen_list}({})\n{{\n",
        params.join(", ")
    ));
    s.push_str(&prologue);
    for l in &cx.declared {
        let ty = local_ty(k, *l)?;
        s.push_str(&format!("    {ty} l{l} = ({ty})0;\n"));
    }
    s.push_str(&body);
    if let Some(r) = &cx.ret {
        s.push_str(&format!("    return {r};\n"));
    }
    s.push_str("}\n");
    Ok(s)
}
