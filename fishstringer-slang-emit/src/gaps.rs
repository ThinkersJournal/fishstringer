// SPDX-License-Identifier: MIT OR Apache-2.0
//! The recorded gaps of the Slang target (doc row E18): constructs Vulkan compute cannot express, each a typed
//! `UnsupportedKernel` decline whose reason starts with [`GAP_PREFIX`] and names the construct.
//! Peer/cluster *places* and `devices > 1` are not scanned yet: they need Unpopped variants crates.io lacks.

use unpopped::exec::{Extent, MemorySpace, Scope};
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
                "tile allocation (`{}`, MemorySpace::Tile, unpopped 0.62.0): declined by name; lifted by CireSnave 2026-11-26 (board 519 B) as his risk call; not a clearance; no attorney; the Intel/NVIDIA tile-instruction method and medium claims remain NEEDS MORE as read",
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
    if scope != Scope::Subgroup {
        return Some(format!(
            "collective at {scope:?} scope: only subgroup collectives are lowered, and only for HLSL (board 506); block-scope collectives stay declined (board 434 C)"
        ));
    }
    match kind {
        CollectiveKind::Reduce(_) | CollectiveKind::Shuffle { .. } | CollectiveKind::Broadcast { .. } => None,
        CollectiveKind::Vote(VoteKind::All | VoteKind::Any) => None,
        CollectiveKind::Vote(_) => Some(
            "Vote Ballot: HLSL `WaveActiveBallot` returns a `uint4`, the IR's Ballot is one 32-bit mask; not lowered (board 506)".into(),
        ),
        CollectiveKind::Scan { .. } | CollectiveKind::ReduceWith { .. } | CollectiveKind::ScanWith { .. } => Some(
            "Scan/ReduceWith/ScanWith collective: declined by name, patent risk, board 434 C, see docs/PATENT_SWEEP.md".into(),
        ),
        _ => Some("collective kind not known to this emitter: declined by name".into()),
    }
}

fn stmt_gap(s: &Stmt, hlsl: bool) -> Option<String> {
    match s {
        Stmt::SetPtr { .. } => Some("SetPtr statement (unpopped 0.70.0): declined by name".into()),
        Stmt::StorePtr { .. } | Stmt::PtrToInt { .. } => {
            Some("pointer statement (StorePtr/PtrToInt, unpopped 0.119.0): declined by name".into())
        }
        // Held on board 434 = C (CireSnave 2026-11-13): Slang to SPIR-V is non-NVIDIA, so these four are declined by
        // name. See docs/PATENT_SWEEP.md. A rule for what this target may ever emit, not a missing feature.
        Stmt::CopyAsync { .. } | Stmt::AsyncCommit | Stmt::AsyncWait { .. } => Some(
            "async copy statement (CopyAsync/AsyncCommit/AsyncWait): declined by name, patent risk, see docs/PATENT_SWEEP.md".into(),
        ),
        // Board 434 C extended (CireSnave 2026-11-16): NVIDIA US11803380B2 (mbarrier) and US12204897B2 / US12710961B2
        // (a wait on a count of pending matrix-multiply operations). Possible exposure: never lowered to a hardware
        // operation on this non-NVIDIA target. See docs/PATENT_SWEEP.md.
        Stmt::MbarInit { .. }
        | Stmt::MbarArrive { .. }
        | Stmt::MbarCompleteTx { .. }
        | Stmt::MbarWait { .. }
        | Stmt::CopyBulk { .. } => Some(
            "mbarrier statement (MbarInit/MbarArrive/MbarCompleteTx/MbarWait/CopyBulk): declined by name, possible exposure, board 434 C extended, see docs/PATENT_SWEEP.md".into(),
        ),
        // CopyUnpack (unpopped 0.58.0): patent-class decline, board 434 C. It completes on an mbarrier, and unpopped
        // v0.58.0 kernel.rs:1095 says "the patent note on Stmt::CopyBulk applies; emitters for other manufacturers
        // decline it". Not a PATENT_SWEEP row by name; the basis is that doc line. Slang to SPIR-V is non-NVIDIA.
        Stmt::CopyUnpack { .. } => Some(
            "CopyUnpack statement: FP4 unpack copy completing on an mbarrier; declined by name, possible exposure, board 434 C (unpopped 0.58.0 kernel.rs: the CopyBulk patent note applies), see docs/PATENT_SWEEP.md".into(),
        ),
        Stmt::WgmmaWait { .. } | Stmt::Tcgen05Commit { .. } => Some(
            "pending-matrix-multiply wait (WgmmaWait/Tcgen05Commit): declined by name, possible exposure, board 434 C extended, see docs/PATENT_SWEEP.md".into(),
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
        // unpopped 0.62.0 tile statements: declined by name. Board 519 B text, verbatim: "lifted by CireSnave 2026-11-26
        // (board 519 B) as his risk call; not a clearance; no attorney; the Intel/NVIDIA tile-instruction method and
        // medium claims remain NEEDS MORE as read". No transpose and no saturating variant (US12405770B2 hold).
        Stmt::TileLoad { .. } | Stmt::TileMma { .. } | Stmt::TileFill { .. } | Stmt::TileStore { .. } | Stmt::TileConvert { .. } => Some(
            "tile statement (TileLoad/TileMma/TileFill/TileStore, unpopped 0.62.0; TileConvert, 0.116.0): declined by name; lifted by CireSnave 2026-11-26 (board 519 B) as his risk call; not a clearance; no attorney; the Intel/NVIDIA tile-instruction method and medium claims remain NEEDS MORE as read".into(),
        ),
        // unpopped 0.67.0: declined by name on every non-CUDA target (see the note on the statement in unpopped).
        Stmt::LaunchGrid { .. } => Some(
            "LaunchGrid statement (unpopped 0.67.0, a new grid started by a running kernel): declined by name; only a CUDA target spells it".into(),
        ),
        Stmt::Collective { kind, scope, .. } if hlsl => hlsl_collective_gap(kind, *scope),
        Stmt::Collective { .. } | Stmt::CollectiveTuple { .. } => Some(
            "collective statement (Reduce/Scan/Shuffle/Vote/Broadcast, tuple forms): declined by name, patent risk, see docs/PATENT_SWEEP.md".into(),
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
            "marked memory access (MarkedLoad/MarkedStore, volatile or coherent): declined by name, held: US9324175B2, see docs/hlsl-subgroup-consumer-note.md row S4".into(),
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
            "grid scheduling statement (StreamKShare/WorkRequest/GridRegisters): held, declined by name; unpopped marks it NVIDIA only".into(),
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
            "mbarrier statement (MbarExpectTx/MbarTestWait/MbarInitFence/MbarCluster/CopyBulkMulticast/Tcgen05CommitMulticast): declined by name, possible exposure, board 434 C extended, see docs/PATENT_SWEEP.md".into(),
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
