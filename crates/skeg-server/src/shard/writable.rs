// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Authority for the coordinator's persistent writes outside shard workers.

use std::io;
use std::path::Path;

use super::{ShardError, ShardSet};

/// Obtained only from a writable shard set, before preparing a root mutation.
pub(crate) struct WritableRoot<'a>(&'a Path);

impl ShardSet {
    pub(crate) fn writable(&self) -> Result<WritableRoot<'_>, ShardError> {
        if self.inner.read_only {
            Err(ShardError::Storage(
                "server is in serve mode (read-only)".to_owned(),
            ))
        } else {
            Ok(WritableRoot(&self.inner.root))
        }
    }
}

impl WritableRoot<'_> {
    pub(crate) fn path(&self) -> &Path {
        self.0
    }

    pub(super) fn record_intent(
        &self,
        op: crate::catalog_intent::Op,
        name: &str,
    ) -> io::Result<()> {
        crate::catalog_intent::record_held(self, op, name)
    }

    pub(super) fn clear_intent(&self, name: &str) -> io::Result<()> {
        crate::catalog_intent::clear_held(self, name)
    }

    pub(super) fn save_router(&self, name: &str, router: &crate::router::Router) -> io::Result<()> {
        router.save(&crate::router::router_path(self.0, name))
    }

    pub(super) fn remove_router_file(&self, name: &str) -> Result<(), ShardError> {
        let path = crate::router::router_path(self.0, name);
        // Persist the unlink just as save_router persists its rename. Without
        // the directory barrier a crash could restore a stale router sidecar.
        match std::fs::remove_file(&path) {
            Ok(()) => skeg_platform::sync_dir(self.0).map_err(|e| {
                ShardError::Storage(format!(
                    "router sidecar {} removed but the directory was not synced: {e}",
                    path.display()
                ))
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(ShardError::Storage(format!(
                "router sidecar {} not removed: {e}",
                path.display()
            ))),
        }
    }
}
