//! Fragment addressing for a dense `Mma` atom (doc row E15, the part that needs no cooperative-matrix shape).
//!
//! An `MmaAtom` fixes which element of the logical column-major matrix each lane's fragment value holds
//! (`MmaAtom::id`). A cooperative-matrix lowering has to move the 32 lanes' `Private` fragments into a `groupshared`
//! tile and back, so it needs that map as a table. This module builds the table from the atom, never from a layout of
//! its own: the atom's layout is the only one used.
//!
//! No `Mma` lowers yet; a dense `Mma` still declines by name (`kernel_lower.rs`).

use unpopped::mma::MmaAtom;

/// The logical column-major id of every fragment value of operand `which` (0 = A, 1 = B, 2 = C/D), lane-major:
/// entry `lane * values + value`. `None` when `which` is not an operand of the atom.
#[must_use]
pub fn mma_fragment_ids(atom: &MmaAtom, which: usize) -> Option<Vec<u32>> {
    if which > 2 {
        return None;
    }
    let values = atom.values(which);
    let mut ids = Vec::with_capacity((atom.lanes() * values) as usize);
    for lane in 0..atom.lanes() {
        for value in 0..values {
            ids.push(atom.id(which, lane, value)?);
        }
    }
    Some(ids)
}

/// A Slang `static const uint name[N] = { ... };` holding [`mma_fragment_ids`], for a scatter
/// (`tile[name[lane * V + v]] = frag[v]`) or a gather (`frag[v] = tile[name[lane * V + v]]`).
#[must_use]
pub fn mma_fragment_table(name: &str, atom: &MmaAtom, which: usize) -> Option<String> {
    let ids = mma_fragment_ids(atom, which)?;
    let body: Vec<String> = ids.iter().map(|i| format!("{i}u")).collect();
    Some(format!(
        "static const uint {name}[{}] = {{ {} }};\n",
        ids.len(),
        body.join(", ")
    ))
}
