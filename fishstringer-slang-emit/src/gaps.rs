// SPDX-License-Identifier: MIT OR Apache-2.0
//! The recorded gaps of the Slang target (doc row E18): constructs Vulkan compute cannot express, each a typed
//! `UnsupportedKernel` decline whose reason starts with [`GAP_PREFIX`] and names the construct.
//! Peer/cluster *places* and `devices > 1` are not scanned yet: they need Unpopped variants crates.io lacks.

use unpopped::exec::{Extent, MemorySpace, Scope};
use unpopped::ir::ReduceOp;
use unpopped::kernel::{Block, CollectiveKind, KernelFn, ParamKind, Place, Stmt, VoteKind};

/// Every gap decline's reason starts with this, so a consumer can tell "outside the target" from "not taught yet".
pub const GAP_PREFIX: &str = "slang target gap: ";

/// The first gap `kernel` uses, as a reason (without the prefix), or `None`. `hlsl` is true only on the explicit HLSL entry
/// points (`Slang::lower_kernel_hlsl`/`lower_module_hlsl`): there a subgroup `Collective` of a kind the HLSL lowering
/// spells is not a gap (board 506); every other call declines every collective by name, as before.
pub(crate) fn first_gap(kernel: &KernelFn, hlsl: bool) -> Option<String> {
    for a in &kernel.allocs {
        if a.space == MemorySpace::Tensor {
            return Some(format!(
                "tensor-memory allocation (`{}`, tcgen05): NVIDIA tensor memory has no Vulkan spelling",
                a.name
            ));
        }
        if a.space == MemorySpace::Tile {
            return Some(format!(
                "tile allocation (`{}`, MemorySpace::Tile, unpopped 0.62.0): declined by name on the Slang target",
                a.name
            ));
        }
        if matches!(a.extent, Extent::Param(_)) {
            return Some(format!(
                "run-time dynamic shared extent (`{}`): the extent must be a compile-time constant",
                a.name
            ));
        }
    }
    if let Some(p) = kernel
        .params
        .iter()
        .find(|p| matches!(p.kind, ParamKind::PtrArray { .. }))
    {
        return Some(format!(
            "pointer array parameter `{}` (`ParamKind::PtrArray`, unpopped 0.116.0): declined by name",
            p.name
        ));
    }
    if let Some((i, d)) = (kernel.locals.iter().enumerate()).find(|(_, d)| d.pointer.is_some()) {
        return Some(match d.array {
            Some(_) => format!("pointer array local `l{i}` (unpopped 0.119.0): declined by name"),
            None => format!("pointer local `l{i}` (unpopped 0.70.0): declined by name"),
        });
    }
    if let Some(l) = &kernel.launch {
        if l.devices > 1 {
            return Some(format!(
                "multi-device launch ({} devices): Vulkan compute launches on one device",
                l.devices
            ));
        }
        if l.cluster.is_some() {
            return Some("cluster launch: Vulkan compute has no thread-block clusters".into());
        }
    }
    if let Some(depth) = kernel.max_depth {
        return Some(format!(
            "bounded recursion (`KernelFn::max_depth` = {depth}, unpopped 0.67.0): declined by name; only a CUDA target spells it"
        ));
    }
    if kernel.fast_math {
        return Some(
            "fast-math kernel (`KernelFn::fast_math`, unpopped 0.128): declined by name".into(),
        );
    }
    block_gap(&kernel.body, hlsl)
}

fn place_gap(p: &Place) -> Option<String> {
    match p {
        Place::ClusterPeer { .. } => {
            Some("cluster-peer place (distributed shared memory): Vulkan compute has none".into())
        }
        Place::Peer { .. } => {
            Some("peer-device place: Vulkan compute has no peer-device addressing".into())
        }
        Place::Ptr { .. } => {
            Some("pointer place (`Place::Ptr`, unpopped 0.70.0): declined by name".into())
        }
        Place::Multicast { .. } => Some("multicast place: Vulkan compute has no multimem".into()),
        _ => None,
    }
}

fn scope_gap(what: &str, scope: Scope) -> Option<String> {
    match scope {
        Scope::Cluster => Some(format!(
            "{what} at cluster scope: Vulkan compute has no thread-block clusters"
        )),
        _ => None,
    }
}

fn block_gap(b: &Block, hlsl: bool) -> Option<String> {
    b.0.iter().find_map(|s| stmt_gap(s, hlsl))
}

/// What the HLSL entry points decline about a collective, by name: `None` when `kind` at `scope` is one the HLSL lowering
/// spells (subgroup `Reduce` of Sum/Prod/Max/Min/And/Or/Xor, `Shuffle`, `Vote` All/Any, `Broadcast`).
fn hlsl_collective_gap(kind: &CollectiveKind, scope: Scope) -> Option<String> {
    if scope == Scope::Block {
        // E9: only Reduce and a Sum/Prod Scan, derived from the subgroup intrinsics.
        return match kind {
            CollectiveKind::Reduce(_)
            | CollectiveKind::Scan {
                op: ReduceOp::Sum | ReduceOp::Prod,
                ..
            } => None,
            _ => Some(
                "block-scope collective other than Reduce or a Sum/Prod Scan (ReduceWith/ScanWith/tuples, Shuffle, Vote, Broadcast): declined by name on the Slang target".into(),
            ),
        };
    }
    if scope != Scope::Subgroup {
        return Some(format!(
            "collective at {scope:?} scope: only subgroup and block collectives are lowered, and only for HLSL (board 506)"
        ));
    }
    match kind {
        CollectiveKind::TransposeM8N8 => Some(
            "TransposeM8N8 collective (unpopped 0.128): declined by name; unpopped marks it NVIDIA only".into(),
        ),
        CollectiveKind::Reduce(_) | CollectiveKind::Shuffle { .. } | CollectiveKind::Broadcast { .. } => None,
        CollectiveKind::Vote(VoteKind::All | VoteKind::Any) => None,
        CollectiveKind::Vote(_) => Some(
            "Vote Ballot: HLSL `WaveActiveBallot` returns a `uint4`, the IR's Ballot is one 32-bit mask; not lowered (board 506)".into(),
        ),
        // HLSL has `WavePrefixSum` and `WavePrefixProduct` only; any other scan op would be built by hand, which this target does not do.
        CollectiveKind::Scan { op: ReduceOp::Sum | ReduceOp::Prod, .. } => None,
        CollectiveKind::Scan { .. } => Some(
            "Scan collective of an op other than Sum/Prod: HLSL has no prefix intrinsic for it; declined by name on the Slang target".into(),
        ),
        CollectiveKind::ReduceWith { .. } | CollectiveKind::ScanWith { .. } => Some(
            "ReduceWith/ScanWith collective: held, declined by name on the Slang target".into(),
        ),
        _ => Some("collective kind not known to this emitter: declined by name".into()),
    }
}

fn stmt_gap(s: &Stmt, hlsl: bool) -> Option<String> {
    match s {
        Stmt::SetPtr { .. } => Some("SetPtr statement (unpopped 0.70.0): declined by name".into()),
        Stmt::StorePtr { .. } | Stmt::PtrToInt { .. } | Stmt::PtrCompare { .. } => {
            Some("pointer statement (StorePtr/PtrToInt/PtrCompare, unpopped 0.139.0): declined by name".into())
        }
        // Held: never lowered to a hardware operation on this non-NVIDIA target.
        Stmt::MbarInit { .. }
        | Stmt::MbarArrive { .. }
        | Stmt::MbarArriveDrop { .. }
        | Stmt::MbarCompleteTx { .. }
        | Stmt::MbarWait { .. }
        | Stmt::CopyBulk { .. } => Some(
            "mbarrier statement (MbarInit/MbarArrive/MbarArriveDrop/MbarCompleteTx/MbarWait/CopyBulk): held, declined by name on the Slang target".into(),
        ),
        // PrefetchBulk (unpopped 0.143): an NVIDIA-only L2 prefetch hint; no Slang spelling.
        Stmt::PrefetchBulk { .. } => Some(
            "PrefetchBulk statement (unpopped 0.143): NVIDIA-only bulk prefetch, declined by name on the Slang target".into(),
        ),
        // CopyUnpack (unpopped 0.58.0): held. It completes on an mbarrier.
        Stmt::CopyUnpack { .. } => Some(
            "CopyUnpack statement: FP4 unpack copy completing on an mbarrier; held, declined by name on the Slang target".into(),
        ),
        Stmt::WgmmaWait { .. } | Stmt::Tcgen05Commit { .. } => Some(
            "pending-matrix-multiply wait (WgmmaWait/Tcgen05Commit): held, declined by name on the Slang target".into(),
        ),
        // U8c (unpopped 0.57.0): NVIDIA-only constructs with no Vulkan spelling, outside the target for good.
        Stmt::ProxyFence { .. } => Some(
            "ProxyFence statement: Vulkan compute has a single memory proxy and no async-proxy operation to order".into(),
        ),
        Stmt::Wgmma { .. } | Stmt::WgmmaCommit | Stmt::WgmmaFence => Some(
            "Wgmma statement (Wgmma/WgmmaCommit/WgmmaFence): NVIDIA warpgroup matrix multiply, no Vulkan spelling".into(),
        ),
        Stmt::Tcgen05MmaPair { .. } | Stmt::Tcgen05Cp { .. } => Some(
            "Tcgen05 statement (Tcgen05MmaPair/Tcgen05Cp): NVIDIA tensor memory, no Vulkan spelling".into(),
        ),
        Stmt::Tcgen05Mma { .. }
        | Stmt::Tcgen05Ld { .. }
        | Stmt::Tcgen05Alloc { .. }
        | Stmt::Tcgen05Dealloc { .. }
        | Stmt::Tcgen05RelinquishPermit => Some(
            "Tcgen05 statement (Tcgen05Mma/Tcgen05Ld/Tcgen05Alloc/Tcgen05Dealloc/Tcgen05RelinquishPermit): NVIDIA tensor-memory matrix multiply, no Vulkan spelling".into(),
        ),
        // unpopped 0.62.0 tile statements: declined by name. No transpose and no saturating variant.
        Stmt::TileAxpby { .. } | Stmt::TileShape { .. } => Some(
            "tile statement (TileAxpby/TileShape, unpopped 0.128): declined by name on the Slang target".into(),
        ),
        Stmt::LaneShuffle { .. } => Some(
            "LaneShuffle statement (unpopped 0.128): declined by name on the Slang target".into(),
        ),
        Stmt::AtomicCasWeak { .. } => Some(
            "AtomicCasWeak statement (unpopped 0.133): declined by name on the Slang target".into(),
        ),
        Stmt::ClusterProxyFence { .. } => Some(
            "ClusterProxyFence statement: Vulkan compute has no thread-block clusters".into(),
        ),
        Stmt::Tcgen05WaitLd | Stmt::Tcgen05WaitSt | Stmt::Tcgen05Fence { .. } => Some(
            "Tcgen05WaitLd/Tcgen05WaitSt/Tcgen05Fence statement (unpopped 0.139): NVIDIA tensor memory, no Vulkan spelling".into(),
        ),
        Stmt::Tcgen05St { .. } => Some(
            "Tcgen05St statement (unpopped 0.128): NVIDIA tensor memory, no Vulkan spelling".into(),
        ),
        Stmt::MbarInval { .. } => Some(
            "mbarrier statement (MbarInval): held, declined by name on the Slang target".into(),
        ),
        Stmt::TileLoad { .. } | Stmt::TileMma { .. } | Stmt::TileFill { .. } | Stmt::TileStore { .. } | Stmt::TileConvert { .. } => Some(
            "tile statement (TileLoad/TileMma/TileFill/TileStore, unpopped 0.62.0; TileConvert, 0.116.0): declined by name on the Slang target".into(),
        ),
        // unpopped 0.67.0: declined by name on every non-CUDA target (see the note on the statement in unpopped).
        Stmt::LaunchGrid { .. } => Some(
            "LaunchGrid statement (unpopped 0.67.0, a new grid started by a running kernel): declined by name; only a CUDA target spells it".into(),
        ),
        Stmt::Collective { kind, scope, .. } if hlsl => hlsl_collective_gap(kind, *scope),
        Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => Some(
            "collective statement (Reduce/Scan/Shuffle/Vote/Broadcast, tuple forms): held, declined by name on the Slang target".into(),
        ),
        Stmt::Barrier { scope, .. } => {
            if *scope == Scope::Device {
                return Some(
                    "device-scope barrier (grid sync): Vulkan compute has no grid-wide barrier"
                        .into(),
                );
            }
            scope_gap("barrier", *scope)
        }
        Stmt::Load { place, .. }
        | Stmt::Store { place, .. }
        | Stmt::MaskedLoad { place, .. }
        | Stmt::MaskedStore { place, .. }
        | Stmt::AtomicRmw { place, .. }
        | Stmt::AtomicCas { place, .. }
            if place_gap(place).is_some() =>
        {
            place_gap(place)
        }
        // E14 lowers an async copy between local places; a peer, cluster-peer or multicast end stays a named gap (E18).
        Stmt::CopyAsync { dst, src, .. } => place_gap(dst).or_else(|| place_gap(src)),
        Stmt::MulticastLoadReduce { .. } => Some("multicast load-reduce: Vulkan compute has no multimem".into()),
        Stmt::Fence { scope, .. } => scope_gap("fence", *scope),
        Stmt::AtomicRmw { scope, .. } | Stmt::AtomicCas { scope, .. } => {
            scope_gap("atomic", *scope)
        }
        Stmt::Mma { atom, .. } => {
            if atom.is_sparse() {
                Some(format!(
                    "sparse (2:4) Mma atom `{}`: no Slang spelling",
                    atom.name()
                ))
            } else if atom.block().is_some() {
                Some(format!(
                    "block-scaled Mma atom `{}`: no Slang spelling",
                    atom.name()
                ))
            } else {
                None
            }
        }
        // New in unpopped 0.104.0.
        Stmt::MarkedLoad { .. }
        | Stmt::MarkedStore { .. } => Some(
            "marked memory access (MarkedLoad/MarkedStore, volatile or coherent): declined by name, held on the Slang target, see docs/hlsl-subgroup-consumer-note.md row S4".into(),
        ),
        Stmt::AtomicLoad { .. }
        | Stmt::AtomicStore { .. } => Some(
            "ordered atomic load/store (AtomicLoad/AtomicStore): declined by name; unpopped marks it NVIDIA only".into(),
        ),
        Stmt::ReadCounter { .. }
        | Stmt::RegisterBudget { .. } => Some(
            "register statement (ReadCounter/RegisterBudget): declined by name; NVIDIA hardware registers".into(),
        ),
        Stmt::StreamKShare { .. }
        | Stmt::WorkRequest { .. }
        | Stmt::GridRegisters { .. } => Some(
            "grid scheduling statement (StreamKShare/WorkRequest/GridRegisters): held, declined by name on the Slang target; unpopped marks it NVIDIA only".into(),
        ),
        Stmt::MaskedSync { .. }
        | Stmt::MaskedCollective { .. } => Some(
            "masked subgroup statement (MaskedSync/MaskedCollective): declined by name; unpopped marks it NVIDIA only".into(),
        ),
        Stmt::MbarExpectTx { .. }
        | Stmt::MbarTestWait { .. }
        | Stmt::MbarInitFence
        | Stmt::MbarCluster { .. }
        | Stmt::CopyBulkMulticast { .. }
        | Stmt::Tcgen05CommitMulticast { .. } => Some(
            "mbarrier statement (MbarExpectTx/MbarTestWait/MbarInitFence/MbarCluster/CopyBulkMulticast/Tcgen05CommitMulticast): held, declined by name on the Slang target".into(),
        ),
        Stmt::CopyBulkStore { .. }
        | Stmt::BulkCommit
        | Stmt::BulkWait { .. } => Some(
            "bulk store statement (CopyBulkStore/BulkCommit/BulkWait): declined by name; an asynchronous bulk copy with no Vulkan spelling".into(),
        ),
        Stmt::If { then, els, .. } => block_gap(then, hlsl).or_else(|| block_gap(els, hlsl)),
        Stmt::For { body, .. } | Stmt::While { body, .. } => block_gap(body, hlsl),
        _ => None,
    }
}
