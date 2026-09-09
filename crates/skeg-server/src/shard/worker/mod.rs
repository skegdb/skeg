//! The shard worker: the context a request handler may touch. The loop and
//! the handlers arrive here in later cuts of the process split.

pub(super) mod kv;
pub(super) mod vindex;

use std::path::Path;
use std::sync::Arc;

use parking_lot::RwLock;
use skeg_core::VLog;
use skeg_vector::QuantKind;

use super::{VindexSet, VsearchPool};

/// Everything a request handler may touch, by reference. `Copy` so a
/// handler passes it on by value. `read_only` is not here: it is consumed
/// by the guard in `process` and by no handler.
#[derive(Clone, Copy)]
pub(super) struct WorkerCx<'a> {
    pub(super) vlog: &'a VLog,
    pub(super) vindexes: &'a RwLock<VindexSet>,
    pub(super) dir: &'a Path,
    pub(super) vsearch_pool: Option<&'a VsearchPool>,
    pub(super) quota: &'a Arc<crate::quota::TenantVectorQuota>,
    pub(super) memory: &'a Arc<crate::memory::MemoryGovernor>,
    pub(super) tier: QuantKind,
    pub(super) mmap_tier: bool,
    pub(super) mmap_graph: bool,
}
