// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Platform-optimised file I/O.
//!
//! On macOS: `F_NOCACHE` disables the OS page cache; `F_FULLFSYNC` ensures data
//! reaches hardware storage (stronger than `fsync`) - used unconditionally,
//! since it is a device-wide write barrier regardless of whether the file's
//! size is stable.
//! On Linux (and other non-macOS Unix): `sync_durable` defaults to `fsync`
//! (via `sync_all`, which also commits inode metadata such as file length).
//! A handle whose size has been fixed with [`PlatformFile::preallocate`]
//! never changes length again, so there is no metadata to re-commit on
//! later flushes; for such a handle `sync_durable` downgrades to
//! `fdatasync` (`sync_data`) on Linux - as durable for the bytes actually
//! written, without the journal commit.
//!
//! Async methods offload blocking syscalls to `tokio::task::spawn_blocking`.
//! Sync methods are thin wrappers for use inside `spawn_blocking` closures or
//! recovery code that already runs on a blocking thread.
//!
//! unsafe here is intentional for fcntl/fallocate syscalls - see SAFETY comments.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(target_os = "macos")]
use std::os::unix::io::AsRawFd;

/// Buffer alignment recommended for this platform's DMA requirements.
#[cfg(target_os = "macos")]
pub const BUFFER_ALIGNMENT: usize = 16_384; // 16 KB Apple Silicon DMA
#[cfg(not(target_os = "macos"))]
pub const BUFFER_ALIGNMENT: usize = 4_096;

/// Hands out [`PlatformFile::id`]s. Never reused, unlike an address.
static NEXT_FILE_ID: AtomicU64 = AtomicU64::new(1);

/// Platform-optimised file handle.
///
/// Wraps `Arc<File>` so the handle can be cloned cheaply and passed into
/// `spawn_blocking` closures without lifetime constraints.
#[derive(Clone)]
pub struct PlatformFile {
    inner: Arc<File>,
    /// Identity shared by clones of this opening; a fresh opening gets a new id.
    id: u64,
    /// Number of `sync_durable` calls - useful for testing batch behaviour.
    sync_count: Arc<AtomicU64>,
    /// Number of `pread` calls - useful for testing cache behaviour.
    read_count: Arc<AtomicU64>,
    /// Number of blocking `pread` calls, counted apart from `read_count`:
    /// those answer a caller's key, these walk a file end to end.
    sync_read_count: Arc<AtomicU64>,
    /// Set once [`preallocate`](Self::preallocate) has fixed this file's
    /// length. `sync_durable` reads this to pick `fdatasync` over `fsync`
    /// on Linux.
    size_fixed: Arc<AtomicBool>,
    /// Set by a committer once a sync of this file has failed, whatever came
    /// after: the file's history holds a write that may not be on disk.
    sync_failed: Arc<AtomicBool>,
}

thread_local! {
    /// Blocking reads issued on this thread.
    ///
    /// A blocking read on the thread that answers requests is a request that
    /// waits for someone else's disk. Maintenance is supposed to read on a
    /// blocking pool; this is how a test says so without a stopwatch.
    static SYNC_READS_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Blocking reads issued so far on the calling thread.
#[must_use]
pub fn sync_reads_on_this_thread() -> u64 {
    SYNC_READS_HERE.with(std::cell::Cell::get)
}

impl PlatformFile {
    /// This opening's process-unique id, shared by its cloned handles.
    ///
    /// Opening the same path again assigns a new id. Test machinery uses this
    /// identity rather than a handle address, which an allocator can reuse.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The open file's device and inode: which file this is, whatever its
    /// name now names.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be stat'ed.
    pub fn identity(&self) -> io::Result<(u64, u64)> {
        use std::os::unix::fs::MetadataExt;
        let m = self.inner.metadata()?;
        Ok((m.dev(), m.ino()))
    }

    /// Create a new file (fails if it already exists) and apply `F_NOCACHE`.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be created or `F_NOCACHE` fails.
    pub fn create(path: &Path) -> io::Result<Self> {
        let mut opts = OpenOptions::new();
        opts.create_new(true).read(true).write(true);
        // Data/WAL segments hold every tenant's KV and vector values. Without an
        // explicit mode they inherit the umask (typically 0644), leaving them
        // world-readable on a shared host. Owner-only, matching the auth store.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(path)?;
        let pf = Self {
            inner: Arc::new(file),
            id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
            sync_count: Arc::new(AtomicU64::new(0)),
            read_count: Arc::new(AtomicU64::new(0)),
            sync_read_count: Arc::new(AtomicU64::new(0)),
            size_fixed: Arc::new(AtomicBool::new(false)),
            sync_failed: Arc::new(AtomicBool::new(false)),
        };
        pf.apply_nocache()?;
        Ok(pf)
    }

    /// Open an existing file for read+write and apply `F_NOCACHE`.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file does not exist or `F_NOCACHE` fails.
    pub fn open(path: &Path) -> io::Result<Self> {
        let mut opts = OpenOptions::new();
        opts.read(true).write(true);
        // Segment/WAL files in the data dir are never symlinks in normal
        // operation. Refusing to follow one closes a local symlink-swap attack
        // where an attacker with write access to the data dir points a segment
        // at a victim file we then truncate/extend with the process's rights.
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        let file = opts.open(path)?;
        let pf = Self {
            inner: Arc::new(file),
            id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
            sync_count: Arc::new(AtomicU64::new(0)),
            read_count: Arc::new(AtomicU64::new(0)),
            sync_read_count: Arc::new(AtomicU64::new(0)),
            size_fixed: Arc::new(AtomicBool::new(false)),
            sync_failed: Arc::new(AtomicBool::new(false)),
        };
        pf.apply_nocache()?;
        Ok(pf)
    }

    /// Open an existing file for reads only and apply `F_NOCACHE`.
    ///
    /// This is distinct from [`open`](Self::open): a replica can safely scan
    /// an immutable store mounted without write permission. It retains the
    /// same no-symlink rule as the read-write path.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if the file does not exist, is a symlink, or
    /// `F_NOCACHE` fails.
    pub fn open_read_only(path: &Path) -> io::Result<Self> {
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.custom_flags(libc::O_NOFOLLOW);
        }
        let file = opts.open(path)?;
        let pf = Self {
            inner: Arc::new(file),
            id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
            sync_count: Arc::new(AtomicU64::new(0)),
            read_count: Arc::new(AtomicU64::new(0)),
            sync_read_count: Arc::new(AtomicU64::new(0)),
            size_fixed: Arc::new(AtomicBool::new(false)),
            sync_failed: Arc::new(AtomicBool::new(false)),
        };
        pf.apply_nocache()?;
        Ok(pf)
    }

    /// [`open_read_only`](Self::open_read_only) of a file a caller has
    /// already opened - beneath a directory it holds, so that the file is
    /// the one under that directory whatever its path names now.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `F_NOCACHE` fails.
    pub fn from_read_only(file: std::fs::File) -> io::Result<Self> {
        let pf = Self {
            inner: Arc::new(file),
            id: NEXT_FILE_ID.fetch_add(1, Ordering::Relaxed),
            sync_count: Arc::new(AtomicU64::new(0)),
            read_count: Arc::new(AtomicU64::new(0)),
            sync_read_count: Arc::new(AtomicU64::new(0)),
            size_fixed: Arc::new(AtomicBool::new(false)),
            sync_failed: Arc::new(AtomicBool::new(false)),
        };
        pf.apply_nocache()?;
        Ok(pf)
    }

    /// Current file size in bytes.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the metadata cannot be read.
    pub fn size(&self) -> io::Result<u64> {
        self.inner.metadata().map(|m| m.len())
    }

    /// Number of times `sync_durable` has been called on this handle.
    #[must_use]
    pub fn sync_count(&self) -> u64 {
        self.sync_count.load(Ordering::Relaxed)
    }

    /// Number of `pread` calls issued on this handle.
    #[must_use]
    pub fn read_count(&self) -> u64 {
        self.read_count.load(Ordering::Relaxed)
    }

    /// Number of blocking `pread` calls issued on this handle, as a scan of
    /// the whole file makes.
    #[must_use]
    pub fn sync_read_count(&self) -> u64 {
        self.sync_read_count.load(Ordering::Relaxed)
    }

    /// Record that a sync of this file failed. Never cleared.
    pub fn note_sync_failed(&self) {
        self.sync_failed.store(true, Ordering::Release);
    }

    /// Whether a sync of this file has ever failed, through any handle.
    #[must_use]
    pub fn sync_failed(&self) -> bool {
        self.sync_failed.load(Ordering::Acquire)
    }

    /// True once [`preallocate`](Self::preallocate) has fixed this handle's
    /// file length.
    #[must_use]
    pub fn is_size_fixed(&self) -> bool {
        self.size_fixed.load(Ordering::Relaxed)
    }

    // ── Async API ─────────────────────────────────────────────────────────────

    /// Read up to `size` bytes at `offset`. Returns fewer bytes at EOF.
    ///
    /// # Errors
    ///
    /// Returns an IO error on read failure or if `spawn_blocking` is not available.
    pub async fn pread(&self, offset: u64, size: usize) -> io::Result<Vec<u8>> {
        self.pread_holding(offset, size, None).await
    }

    /// [`pread`](Self::pread) carrying something until the read is over.
    ///
    /// Dropping the future does not drop the work: the job is queued on the
    /// blocking pool and runs, and allocates its buffer, whether or not
    /// anyone is still waiting for it. Anything that accounts for that buffer
    /// has to live as long as the JOB, so it travels with it and is dropped
    /// where the read ends rather than where the await did.
    ///
    /// # Errors
    ///
    /// Returns an IO error on read failure.
    pub async fn pread_holding(
        &self,
        offset: u64,
        size: usize,
        hold: Option<Box<dyn Send>>,
    ) -> io::Result<Vec<u8>> {
        self.read_count.fetch_add(1, Ordering::Relaxed);
        let file = self.inner.clone();
        // Handed back beside the buffer, not dropped in the job: a read
        // nobody awaits any more is dropped there as one value, the buffer
        // first and only then what accounted for it.
        let (read, hold) =
            tokio::task::spawn_blocking(move || (pread_sync(&file, offset, size), hold)).await?;
        drop(hold);
        read
    }

    /// Write all of `data` at `offset` using `pwrite` (seekless).
    ///
    /// # Errors
    ///
    /// Returns an IO error on write failure.
    pub async fn write_at(&self, offset: u64, data: Vec<u8>) -> io::Result<()> {
        let file = self.inner.clone();
        tokio::task::spawn_blocking(move || write_at_sync(&file, offset, &data)).await?
    }

    /// Write every buffer in `chunks` back-to-back starting at `offset`,
    /// without first copying them into one contiguous buffer.
    ///
    /// Linux: a single `pwritev` call per retry (retried only on `EINTR` or
    /// a short write, both rare for a regular file). Other platforms:
    /// sequential `pwrite` calls, one per buffer - still no combined-buffer
    /// copy, just more syscalls than the Linux path.
    ///
    /// # Errors
    ///
    /// Returns an IO error on write failure.
    pub async fn write_vectored_at(&self, offset: u64, chunks: Vec<Vec<u8>>) -> io::Result<()> {
        let file = self.inner.clone();
        tokio::task::spawn_blocking(move || write_vectored_at_sync(&file, offset, &chunks)).await?
    }

    /// Ask the kernel to start writeback for `[offset, offset + len)`
    /// without waiting for it to finish; `len == 0` means "through the
    /// current end of file". Linux only (`sync_file_range` with
    /// `SYNC_FILE_RANGE_WRITE`); a no-op elsewhere.
    ///
    /// This is *not* a durability primitive - it gives no guarantee the
    /// data has reached storage, only that the kernel has started pushing
    /// the dirty pages toward it. Use it to pace writeback ahead of a real
    /// durability call ([`sync_durable`](Self::sync_durable) /
    /// [`sync_data`](Self::sync_data)) on a large run of low-durability-tier
    /// writes (e.g. compaction relocating many records at
    /// `Durability::Relaxed`), so dirty pages do not pile up unbounded
    /// until the eventual flush is forced to push them all out at once.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the underlying syscall fails. Callers that
    /// only want the pacing effect (not correctness) may choose to ignore
    /// the result - the real durability call that should follow still
    /// gives the actual guarantee either way.
    pub async fn hint_writeback(&self, offset: u64, len: u64) -> io::Result<()> {
        let file = self.inner.clone();
        tokio::task::spawn_blocking(move || hint_writeback_sync(&file, offset, len)).await?
    }

    /// Flush to hardware storage - power-loss durable.
    ///
    /// Uses `F_FULLFSYNC` on macOS. Elsewhere: `sync_all` (`fsync`), or
    /// `sync_data` (`fdatasync`) on Linux once [`preallocate`](Self::preallocate)
    /// has fixed this handle's length - see the module docs.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the flush fails.
    pub async fn sync_durable(&self) -> io::Result<()> {
        let file = self.inner.clone();
        let counter = self.sync_count.clone();
        let size_fixed = self.is_size_fixed();
        tokio::task::spawn_blocking(move || {
            let result = sync_durable_sync_inner(&file, size_fixed);
            if result.is_ok() {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            result
        })
        .await?
    }

    /// Preallocate the file to `len` bytes so later writes within that range
    /// never change the file's length - the durability call for a file whose
    /// length is fixed only needs to flush data, not inode metadata.
    ///
    /// Linux: `fallocate` (mode 0), which reserves the blocks *and* extends
    /// the reported length to `len` immediately (unlike `FALLOC_FL_KEEP_SIZE`).
    /// Other platforms, macOS included: `set_len` alone (a sparse file, no
    /// block reservation).
    ///
    /// After this call succeeds, [`sync_durable`](Self::sync_durable) uses
    /// `fdatasync` instead of `fsync` on Linux. The caller must never write
    /// past `len` on this handle for that to stay sound - skeg-core's vLog
    /// enforces this by rotating to a fresh segment before a write would
    /// exceed the preallocated size.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the underlying syscall fails.
    pub async fn preallocate(&self, len: u64) -> io::Result<()> {
        let file = self.inner.clone();
        let flag = self.size_fixed.clone();
        tokio::task::spawn_blocking(move || {
            preallocate_file(&file, len)?;
            flag.store(true, Ordering::Relaxed);
            Ok(())
        })
        .await?
    }

    /// Flush file data. Kernel-crash durable everywhere, and power-loss
    /// durable on Apple, where it is the same primitive as
    /// [`sync_durable`](Self::sync_durable).
    ///
    /// `fdatasync` on Linux, where it is genuinely cheaper: it does not force
    /// the drive's write cache out to the storage media. **On Apple it is
    /// `F_FULLFSYNC`** - `std::fs::File::sync_data`'s `os_datasync` is
    /// `fcntl(fd, F_FULLFSYNC)` under `#[cfg(target_vendor = "apple")]` - so
    /// there it costs and buys exactly what `sync_durable` does (measured on
    /// APFS / M-series, 60 iterations, 2026-09-04: median 4941 µs against
    /// 4437 µs). Do not reason about a cheap tier on macOS; there is not one.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the flush fails.
    pub async fn sync_data(&self) -> io::Result<()> {
        let file = self.inner.clone();
        let counter = self.sync_count.clone();
        tokio::task::spawn_blocking(move || {
            let result = file.sync_data();
            if result.is_ok() {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            result
        })
        .await?
    }

    /// Truncate file to `len` bytes.
    ///
    /// # Errors
    ///
    /// Returns an IO error on failure.
    pub async fn truncate(&self, len: u64) -> io::Result<()> {
        let file = self.inner.clone();
        tokio::task::spawn_blocking(move || file.set_len(len)).await?
    }

    // ── Sync API (for use inside spawn_blocking or recovery) ──────────────────

    /// Sync read at `offset` into `buf`. Returns bytes actually read.
    ///
    /// # Errors
    ///
    /// Returns an IO error on read failure.
    /// [`next_data`] on this file: the first region at or after `from` that
    /// may hold data, everything before it reading as zeros.
    ///
    /// # Errors
    ///
    /// As [`next_data`].
    pub fn next_data(&self, from: u64) -> io::Result<Option<(u64, u64)>> {
        next_data(&self.inner, from)
    }

    pub fn pread_sync(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.sync_read_count.fetch_add(1, Ordering::Relaxed);
        SYNC_READS_HERE.with(|reads| reads.set(reads.get() + 1));
        pread_sync_into(&self.inner, offset, buf)
    }

    /// Sync pwrite at `offset`.
    ///
    /// # Errors
    ///
    /// Returns an IO error on write failure.
    pub fn write_at_sync(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        write_at_sync(&self.inner, offset, data)
    }

    /// Sync vectored write. See [`write_vectored_at`](Self::write_vectored_at).
    ///
    /// # Errors
    ///
    /// Returns an IO error on write failure.
    pub fn write_vectored_at_sync(&self, offset: u64, chunks: &[Vec<u8>]) -> io::Result<()> {
        write_vectored_at_sync(&self.inner, offset, chunks)
    }

    /// Sync truncate.
    ///
    /// # Errors
    ///
    /// Returns an IO error on failure.
    pub fn truncate_sync(&self, len: u64) -> io::Result<()> {
        self.inner.set_len(len)
    }

    /// Sync preallocate, for use inside `spawn_blocking` or single-threaded
    /// recovery code. See [`preallocate`](Self::preallocate).
    ///
    /// # Errors
    ///
    /// Returns an IO error if the underlying syscall fails.
    pub fn preallocate_sync(&self, len: u64) -> io::Result<()> {
        preallocate_file(&self.inner, len)?;
        self.size_fixed.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn apply_nocache(&self) -> io::Result<()> {
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `F_NOCACHE` is a valid macOS fcntl command.
            // `self.inner` is open and the fd is valid. Return value is checked.
            let ret = unsafe { libc::fcntl(self.inner.as_raw_fd(), libc::F_NOCACHE, 1) };
            if ret < 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

// ── Read-only memory map ──────────────────────────────────────────────────────

/// A read-only memory map of an existing file. Dereferences to the file's
/// bytes. The offline index build maps a large vector dataset through this so
/// it never copies the whole dataset into the heap.
pub struct MappedFile {
    mmap: memmap2::Mmap,
}

impl std::fmt::Debug for MappedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedFile")
            .field("len", &self.mmap.len())
            .finish()
    }
}

impl MappedFile {
    /// Memory-map `path` read-only.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be opened or mapped.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: `Mmap::map` is unsafe because a concurrent writer or
        // truncation of the file would change the mapped bytes under us. skeg
        // maps a stable, already-written input dataset that is not modified
        // while a build runs, so the mapping stays valid for its lifetime.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    /// Memory-map an open file read-only, whatever its path names by now.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be mapped.
    pub fn from_file(file: &File) -> io::Result<Self> {
        // SAFETY: same envelope as `open`: the file is already written and is
        // not modified while mapped.
        let mmap = unsafe { memmap2::Mmap::map(file)? };
        Ok(Self { mmap })
    }

    /// Memory-map `path` read-only, prefaulting page tables up front
    /// (`MAP_POPULATE` on Linux; a no-op elsewhere, same mapping as
    /// [`open`](Self::open)).
    ///
    /// Use at cold start for a mapping the very first query will touch: the
    /// read-ahead this triggers happens once, during startup, instead of as
    /// scattered page faults during the first requests served.
    ///
    /// # Errors
    ///
    /// Returns an IO error if the file cannot be opened or mapped.
    pub fn open_populated(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: same envelope as `open` - a stable, already-written input
        // dataset not modified while mapped. `populate()` only changes when
        // the kernel prefaults pages, not the safety contract of the mapping.
        let mmap = unsafe { memmap2::MmapOptions::new().populate().map(&file)? };
        Ok(Self { mmap })
    }

    /// The mapped bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Length of the mapped region in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    /// True if the mapped file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Hint the kernel that the mapping will be accessed in random order
    /// (`MADV_RANDOM`). Disables read-ahead so a greedy walk does not waste
    /// L1/L2 bandwidth on speculative neighbour pages it will not visit.
    ///
    /// No-op on platforms where `madvise` is unavailable.
    ///
    /// # Errors
    ///
    /// Propagates the underlying `madvise` failure (rare; mainly EINVAL on
    /// platforms that do not implement the hint).
    pub fn advise_random(&self) -> io::Result<()> {
        self.mmap.advise(memmap2::Advice::Random)
    }

    /// Hint the kernel to back this mapping with transparent huge pages
    /// (`MADV_HUGEPAGE`) where the OS supports opting in. The Vamana walk's
    /// random access over quantized codes and graph adjacency is TLB-bound;
    /// 2 MiB pages cut TLB misses by roughly the ratio to the 4 KiB base
    /// page size for the same footprint.
    ///
    /// Linux only - `Advice::HugePage` does not exist on other platforms,
    /// so this is a no-op there (`Ok(())`).
    ///
    /// # Errors
    ///
    /// Propagates the underlying `madvise` failure (e.g. the kernel was
    /// built without `CONFIG_TRANSPARENT_HUGEPAGE`).
    pub fn advise_huge(&self) -> io::Result<()> {
        #[cfg(target_os = "linux")]
        {
            self.mmap.advise(memmap2::Advice::HugePage)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Ok(())
        }
    }
}

impl std::ops::Deref for MappedFile {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.mmap
    }
}

/// Hint that a bounded range of `file` will be read sequentially.
///
/// Linux uses `POSIX_FADV_SEQUENTIAL` so the kernel may increase readahead for
/// maintenance scans. macOS already applies its file-cache policy at open and
/// continues to use mmap advice where a mapping is available, so this is a
/// no-op there and on other platforms.
///
/// # Errors
///
/// Returns an error when Linux rejects the range or the byte offsets cannot fit
/// its signed file-offset type.
pub fn advise_sequential_file(file: &File, offset: u64, len: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let offset = libc::off_t::try_from(offset).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "file advice offset is too large",
            )
        })?;
        let len = libc::off_t::try_from(len).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "file advice range is too large",
            )
        })?;
        // SAFETY: `file` owns a valid file descriptor for the duration of the
        // call. `posix_fadvise` only records a kernel hint and does not access
        // user memory. The converted offset and length are non-negative.
        let result = unsafe {
            libc::posix_fadvise(file.as_raw_fd(), offset, len, libc::POSIX_FADV_SEQUENTIAL)
        };
        if result != 0 {
            return Err(io::Error::from_raw_os_error(result));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
    Ok(())
}

// ── Free functions used in spawn_blocking closures ────────────────────────────

fn pread_sync(file: &File, offset: u64, size: usize) -> io::Result<Vec<u8>> {
    let mut buf = vec![0u8; size];
    let n = pread_sync_into(file, offset, &mut buf)?;
    buf.truncate(n);
    Ok(buf)
}

pub(crate) fn pread_sync_into(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    let mut pos = 0usize;
    while pos < buf.len() {
        #[cfg(unix)]
        let n = file.read_at(&mut buf[pos..], offset + pos as u64)?;
        #[cfg(not(unix))]
        let n = {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(offset + pos as u64))?;
            f.read(&mut buf[pos..])?
        };
        if n == 0 {
            break;
        }
        pos += n;
    }
    Ok(pos)
}

fn write_at_sync(file: &File, offset: u64, data: &[u8]) -> io::Result<()> {
    let mut pos = 0usize;
    while pos < data.len() {
        #[cfg(unix)]
        let n = file.write_at(&data[pos..], offset + pos as u64)?;
        #[cfg(not(unix))]
        let n = {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(offset + pos as u64))?;
            f.write(&data[pos..])?
        };
        if n == 0 {
            // A short write for a non-empty remaining buffer would spin
            // this loop forever without this guard, matching the same
            // defensive check `write_pwritev_linux` already has.
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "write_at wrote 0 bytes",
            ));
        }
        pos += n;
    }
    Ok(())
}

/// Write every buffer in `chunks` back-to-back starting at `offset`. See
/// [`PlatformFile::write_vectored_at`].
fn write_vectored_at_sync(file: &File, offset: u64, chunks: &[Vec<u8>]) -> io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        write_pwritev(file, offset, chunks)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let mut pos = offset;
        for chunk in chunks {
            write_at_sync(file, pos, chunk)?;
            pos += chunk.len() as u64;
        }
        Ok(())
    }
}

/// `pwritev`-based vectored write with the standard partial-write retry
/// loop: `pwritev` on a regular file almost always writes everything in one
/// call, but must still be retried on `EINTR` or a short write.
///
/// Used on macOS as well as Linux. Writing the chunks one `pwrite` at a time
/// there was one trip to the device per chunk - segments carry `F_NOCACHE` -
/// which turned a batch of small records into a batch of small writes and cost
/// the group commit its whole point.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn write_pwritev(file: &File, mut offset: u64, chunks: &[Vec<u8>]) -> io::Result<()> {
    // One call takes at most this many buffers, whatever the caller brought.
    const IOV_MAX: usize = 1024;
    let mut chunk_idx = 0usize;
    let mut byte_in_chunk = 0usize;
    while chunk_idx < chunks.len() {
        let end = chunks.len().min(chunk_idx + IOV_MAX);
        // Empty buffers are dropped before the call, not passed to it: a page
        // made only of them would ask `pwritev` to write nothing, and a
        // syscall that writes zero bytes is indistinguishable from a disk that
        // refused - so it was reported as one.
        let iovecs: Vec<libc::iovec> = chunks[chunk_idx..end]
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let bytes = if i == 0 { &c[byte_in_chunk..] } else { &c[..] };
                libc::iovec {
                    // `iovec.iov_base` is `*mut c_void` because the type is
                    // shared with `readv`/`preadv`; `pwritev` only ever
                    // reads through it. `cast_mut` here does not grant real
                    // mutable access, it satisfies the C signature.
                    iov_base: bytes.as_ptr().cast_mut().cast(),
                    iov_len: bytes.len(),
                }
            })
            .filter(|iov| iov.iov_len > 0)
            .collect();
        if iovecs.is_empty() {
            chunk_idx = end;
            byte_in_chunk = 0;
            continue;
        }
        let off = libc::off_t::try_from(offset)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pwritev offset too large"))?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let iovcnt = iovecs.len() as libc::c_int;
        // SAFETY: `file` owns a valid fd for the call's duration. Every
        // `iovec` points into a live slice of `chunks`, which outlives this
        // call (it is a `&[Vec<u8>]` borrowed from the caller); `iovcnt`
        // matches `iovecs.len()` exactly.
        let n = unsafe { libc::pwritev(file.as_raw_fd(), iovecs.as_ptr(), iovcnt, off) };
        if n < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "pwritev wrote 0 bytes",
            ));
        }
        #[allow(clippy::cast_sign_loss)]
        let mut written = n as usize;
        offset += written as u64;
        while written > 0 {
            let remaining_in_chunk = chunks[chunk_idx].len() - byte_in_chunk;
            if written < remaining_in_chunk {
                byte_in_chunk += written;
                written = 0;
            } else {
                written -= remaining_in_chunk;
                chunk_idx += 1;
                byte_in_chunk = 0;
            }
        }
    }
    Ok(())
}

/// Nudge writeback for a byte range. See [`PlatformFile::hint_writeback`].
fn hint_writeback_sync(file: &File, offset: u64, len: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let off = libc::off64_t::try_from(offset).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "writeback offset too large")
        })?;
        let nbytes = libc::off64_t::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "writeback length too large")
        })?;
        // SAFETY: `file` owns a valid fd for the call's duration.
        // `SYNC_FILE_RANGE_WRITE` only requests that the kernel start
        // writeback for the range; it does not touch user memory and
        // gives no durability guarantee (unlike `fsync`/`fdatasync`).
        let ret = unsafe {
            libc::sync_file_range(file.as_raw_fd(), off, nbytes, libc::SYNC_FILE_RANGE_WRITE)
        };
        if ret != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
        Ok(())
    }
}

fn sync_durable_sync_inner(file: &File, size_fixed: bool) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        let _ = size_fixed; // F_FULLFSYNC is a device-wide barrier either way.
        use std::os::unix::io::AsRawFd;
        // SAFETY: `F_FULLFSYNC` is a valid macOS fcntl command that flushes
        // the write buffer all the way to the storage hardware.
        // The file is open and the fd remains valid throughout this call.
        let ret = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_FULLFSYNC) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(target_os = "linux")]
    {
        // A size-fixed file (preallocated, never grows again) never needs
        // its inode metadata re-committed on a later flush - `fdatasync`
        // covers the data with the same power-loss guarantee at lower cost.
        if size_fixed {
            file.sync_data()
        } else {
            file.sync_all()
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = size_fixed;
        file.sync_all()
    }
}

/// The most a small fixed-format sidecar is ever allowed to be. Private: the
/// bound is this module's business, callers get the readers below.
///
/// `CURRENT` is one byte, `LAYOUT` is 44, the tier marker is a short word. A
/// page is generous for all of them and small enough that a corrupt file
/// cannot matter.
const SMALL_FILE_MAX: u64 = 4096;

/// Read a small sidecar file, reading at most `SMALL_FILE_MAX` bytes.
///
/// `std::fs::read` and `read_to_string` allocate the WHOLE file before the
/// caller can look at its size, which makes the size of an allocation a
/// property of a file on disk. That is fine for a graph or a WAL, whose size
/// is the point; it is not fine for a pointer, a marker or a manifest, which
/// have a fixed shape and whose callers all run at startup.
///
/// A file LONGER than the bound is an error, not a silent prefix. Handing the
/// parser the first 4 KiB of a bigger file gives it something that may parse
/// perfectly while being a fragment, and it makes the diagnostics lie too: a
/// caller reporting "the file is 4096 bytes" about a 512 MiB file sends the
/// next person looking in the wrong place.
///
/// # Errors
///
/// Returns an IO error if the file cannot be opened or read. `NotFound` is
/// passed through, since an absent sidecar is usually a legitimate state.
pub fn read_small_file(path: &Path) -> io::Result<String> {
    let bytes = read_small_bytes(path)?;
    String::from_utf8(bytes).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not UTF-8: {e}", path.display()),
        )
    })
}

/// [`read_small_file`] for a binary record: the same bound, no UTF-8.
///
/// # Errors
///
/// Returns an IO error if the file cannot be opened or read.
pub fn read_small_bytes(path: &Path) -> io::Result<Vec<u8>> {
    read_bounded(path, SMALL_FILE_MAX)
}

/// Read a file of a KNOWN maximum size, refusing anything larger.
///
/// The bound belongs to the caller, because it belongs to the format: a
/// generation pointer is one byte and a catalogue grows with the number of
/// entries it holds. Handing the catalogue the pointer's bound is how a
/// perfectly valid write becomes unreadable on the next open, and that is not
/// hypothetical - this is here because it happened.
///
/// # Errors
///
/// `InvalidData` if the file exceeds `max` or is not a regular file;
/// otherwise any IO error from opening or reading it. `NotFound` is passed
/// through, since an absent file is often a legitimate state.
pub fn read_bounded(path: &Path, max: u64) -> io::Result<Vec<u8>> {
    use std::io::Read;
    use std::os::unix::fs::OpenOptionsExt;
    // Non-blocking, then a regular file or nothing: a plain open of a FIFO
    // waits for a writer, before the bound has anything to refuse. On a
    // regular file the flag changes nothing.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is not a regular file", path.display()),
        ));
    }
    let mut buf = Vec::with_capacity(64);
    // max + 1: reading one byte past the bound is what distinguishes a file
    // that sits exactly at it from one that runs beyond it.
    file.take(max + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > max {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "{} is larger than the {max} bytes its format allows",
                path.display()
            ),
        ));
    }
    Ok(buf)
}

/// Open `path` for reading as a plain regular file: never through a link at
/// its last component, never waiting on a FIFO, and nothing else accepted.
///
/// # Errors
///
/// `InvalidInput` for anything but a regular file, or the open's error
/// (`ELOOP` for a link).
pub fn open_regular_nofollow(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", path.display()),
        ));
    }
    Ok(file)
}

/// The first region of `file` at or after `from` that may hold data, as
/// `(start, end)` with `end` exclusive; `None` when nothing but a hole is
/// left. Whatever lies between `from` and `start` reads as zeros.
///
/// A filesystem that cannot tell holes from data answers with the whole
/// rest, `(from, u64::MAX)`: every byte is then data, read as before. The
/// file's offset moves; positioned reads are not affected.
///
/// # Errors
///
/// Any error `lseek` reports but "no data past here" and "not supported".
pub fn next_data(file: &File, from: u64) -> io::Result<Option<(u64, u64)>> {
    let fd = file.as_raw_fd();
    let at = libc::off_t::try_from(from)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "offset past off_t"))?;
    // SAFETY: `fd` is open for the life of `file`; lseek reads no memory.
    let start = unsafe { libc::lseek(fd, at, libc::SEEK_DATA) };
    if start < 0 {
        let e = io::Error::last_os_error();
        return match e.raw_os_error() {
            Some(libc::ENXIO) => Ok(None),
            Some(libc::EINVAL | libc::ENOTSUP) => Ok(Some((from, u64::MAX))),
            _ => Err(e),
        };
    }
    // SAFETY: as above.
    let end = unsafe { libc::lseek(fd, start, libc::SEEK_HOLE) };
    if end < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(Some((start as u64, end as u64)))
}

/// fsync a directory so a newly created or renamed entry within it survives
/// power loss. Syncing a *file* does not persist its directory entry on ext4
/// (data=ordered) or APFS, so a segment created during rotation - or a
/// snapshot just renamed into place - can vanish on reboot even after the file
/// itself was fsynced, silently dropping a write acked as `Durability::Power`.
/// Call this once after creating/renaming, before the write is acked durable.
///
/// # Errors
///
/// Returns an IO error if the directory cannot be opened or synced.
pub fn sync_dir(dir: &Path) -> io::Result<()> {
    sync_dir_fd(&File::open(dir)?)
}

/// [`sync_dir`] on a directory already open: the one way this crate makes a
/// directory's entries durable, so two callers cannot drift apart.
///
/// # Errors
///
/// Returns the sync's error.
pub fn sync_dir_fd(d: &File) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `d` owns a valid fd for the call; F_FULLFSYNC on a directory
        // fd flushes its metadata (the new dirent) to hardware.
        let ret = unsafe { libc::fcntl(d.as_raw_fd(), libc::F_FULLFSYNC) };
        if ret < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    #[cfg(not(target_os = "macos"))]
    d.sync_all()?;
    #[cfg(any(test, feature = "testing"))]
    crate::beneath::sync_log::record(d);
    Ok(())
}

/// Ask the kernel to drop `path`'s clean pages from the page cache.
///
/// Call this only AFTER the write is durable - data fsynced, renamed into
/// place, the writing handle closed. Dirty pages are not droppable, so
/// calling it earlier silently does nothing; calling it after costs the
/// next reader a re-read from disk and gives back the cache those bytes
/// were holding.
///
/// # Why a payload index asks for this
///
/// A cgroup's `memory.current` counts page cache and anonymous memory
/// alike, because both can drive it into reclaim or OOM, so the memory
/// governor sized against it does too - deliberately, since nothing
/// guarantees the kernel will reclaim a given page before the allocation
/// that needs it. The consequence is that a snapshot which has just
/// written tens of megabytes leaves the governor seeing that much less
/// room, exactly when the fold that follows asks to admit its candidate.
/// Returning those bytes to the kernel is the honest way out: the governor
/// stays conservative, the pages stop being charged to the workload.
///
/// # Not a guarantee
///
/// `POSIX_FADV_DONTNEED` is advice. The kernel may keep pages (another
/// mapping holds them, writeback has not finished, the implementation
/// declines) and says nothing when it does, and platforms other than Linux
/// have no equivalent this uses - there this is a no-op and reports
/// success. So a caller may use it to give memory back, never to conclude
/// that memory WAS given back: measure `memory.current`, do not assume it.
///
/// # Errors
///
/// Returns an IO error if `path` cannot be opened.
pub fn release_page_cache(path: &Path) -> io::Result<()> {
    let file = File::open(path)?;
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: `file` owns a valid fd for the call's duration. Offset 0
        // with length 0 means "the whole file" for posix_fadvise.
        let ret = unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        // posix_fadvise reports errors by return value, not errno, and a
        // refusal to drop pages is not one of them - advice the kernel
        // declines still returns 0.
        if ret != 0 {
            return Err(io::Error::from_raw_os_error(ret));
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = &file;
    }
    Ok(())
}

/// Preallocate `file` to `len` bytes. See [`PlatformFile::preallocate`].
fn preallocate_file(file: &File, len: u64) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let len = libc::off_t::try_from(len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "preallocate length too large")
        })?;
        // SAFETY: `file` owns a valid fd for the call's duration. Mode 0
        // (no `FALLOC_FL_KEEP_SIZE`) both reserves the blocks and extends
        // the file's apparent size to `len` - the property that makes later
        // in-range writes size-stable.
        let ret = unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len) };
        if ret != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    // Elsewhere, macOS included, a sparse file: `F_PREALLOCATE` would buy
    // macOS no cheaper sync (every durable sync is `F_FULLFSYNC` there), and
    // on volumes where it materialises the blocks, every open's check that a
    // segment's tail holds only zeros reads the whole cap instead of
    // skipping a hole. A full disk then surfaces at the write that needs
    // the space, as `StorageFull`.
    #[cfg(not(target_os = "linux"))]
    {
        file.set_len(len)
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn audit_dropped_pread_keeps_its_queued_worker_resources() {
        use std::future::Future;
        use std::sync::mpsc;
        use std::task::{Context, Waker};
        use std::time::Duration;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = TempDir::new().unwrap();
            let file = PlatformFile::create(&dir.path().join("queued-read")).unwrap();
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let blocker = tokio::task::spawn_blocking(move || {
                entered_tx.send(()).unwrap();
                // Bound the gate even if the test panics before cleanup.
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let initial = Arc::strong_count(&file.inner);
            let mut read = Box::pin(file.pread(0, 4096));
            let pending = read
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending();
            let dispatched = file.read_count();
            drop(read);
            let after_drop = Arc::strong_count(&file.inner);
            release_tx.send(()).unwrap();
            blocker.await.unwrap();
            tokio::time::timeout(Duration::from_secs(2), async {
                while Arc::strong_count(&file.inner) != initial {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("queued read did not release its file after the pool unblocked");
            assert!(pending);
            assert_eq!(dispatched, 1, "the actual pread path was not submitted");
            assert_eq!(
                after_drop,
                initial + 1,
                "diagnostic changed: revisit the worker-lifetime assessment"
            );
        });
    }

    /// A read awaited to its end hands its buffer back and has let go of its
    /// hold by the time it returns.
    #[tokio::test]
    async fn a_delivered_read_returns_its_buffer_and_drops_its_hold() {
        let dir = TempDir::new().unwrap();
        let file = PlatformFile::create(&dir.path().join("delivered")).unwrap();
        file.write_at(0, b"held bytes".to_vec()).await.unwrap();
        let hold = Arc::new(());
        let read = file
            .pread_holding(0, 10, Some(Box::new(Arc::clone(&hold))))
            .await
            .unwrap();
        assert_eq!(read, b"held bytes");
        assert_eq!(
            Arc::strong_count(&hold),
            1,
            "the hold outlived a delivered read"
        );
    }

    /// A read whose caller went away keeps its hold for as long as the job
    /// runs, not the await: dropped only once the queued job has ended.
    #[test]
    fn a_read_nobody_awaits_keeps_its_hold_until_the_job_ends() {
        use std::future::Future;
        use std::sync::mpsc;
        use std::task::{Context, Waker};
        use std::time::Duration;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        rt.block_on(async {
            let dir = TempDir::new().unwrap();
            let file = PlatformFile::create(&dir.path().join("abandoned")).unwrap();
            file.write_at(0, vec![7u8; 4096]).await.unwrap();
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            // The pool's one thread, held so the read stays queued.
            let blocker = tokio::task::spawn_blocking(move || {
                entered_tx.send(()).unwrap();
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
            });
            entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            let hold = Arc::new(());
            let mut read = Box::pin(file.pread_holding(0, 4096, Some(Box::new(Arc::clone(&hold)))));
            assert!(
                read.as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
            drop(read);
            assert_eq!(
                Arc::strong_count(&hold),
                2,
                "the hold went with the await, not with the job"
            );
            release_tx.send(()).unwrap();
            blocker.await.unwrap();
            tokio::time::timeout(Duration::from_secs(2), async {
                while Arc::strong_count(&hold) != 1 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("the abandoned read never let go of its hold");
        });
    }

    /// A read that fails drops its hold and returns the error.
    #[tokio::test]
    async fn a_failed_read_returns_its_error_and_drops_its_hold() {
        let dir = TempDir::new().unwrap();
        // A directory opens for reading and refuses `pread`.
        let file = PlatformFile::open_read_only(dir.path()).unwrap();
        let hold = Arc::new(());
        let read = file
            .pread_holding(0, 16, Some(Box::new(Arc::clone(&hold))))
            .await;
        assert!(read.is_err(), "a read of a directory succeeded: {read:?}");
        assert_eq!(
            Arc::strong_count(&hold),
            1,
            "the hold outlived a failed read"
        );
    }

    #[test]
    fn sequential_file_advice_accepts_a_regular_file_range() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("advice.bin");
        std::fs::write(&path, vec![0u8; 8192]).unwrap();
        let file = File::open(path).unwrap();

        advise_sequential_file(&file, 0, 8192).unwrap();
    }

    #[tokio::test]
    async fn test_f_nocache_set() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("nocache.bin");
        let file = PlatformFile::create(&path).unwrap();

        let data = b"hello, nocache!";
        file.write_at(0, data.to_vec()).await.unwrap();
        let read = file.pread(0, data.len()).await.unwrap();
        assert_eq!(read, data);
    }

    #[tokio::test]
    async fn test_f_fullfsync() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("fullfsync.bin");
        let file = PlatformFile::create(&path).unwrap();

        let data = b"durable data";
        file.write_at(0, data.to_vec()).await.unwrap();
        file.sync_durable().await.unwrap();
        assert_eq!(file.sync_count(), 1);

        let read = file.pread(0, data.len()).await.unwrap();
        assert_eq!(read, data);
    }

    #[tokio::test]
    async fn test_async_file_pread_correctness() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("pread.bin");
        let file = PlatformFile::create(&path).unwrap();

        // Write a known pattern
        let pattern: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        file.write_at(0, pattern.clone()).await.unwrap();

        // Read a sub-range and verify byte-for-byte
        let slice = file.pread(128, 256).await.unwrap();
        assert_eq!(slice, &pattern[128..384]);
    }

    #[tokio::test]
    async fn test_write_read_large() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("large.bin");
        let file = PlatformFile::create(&path).unwrap();

        let data: Vec<u8> = (0u8..=255).cycle().take(128 * 1024).collect();
        file.write_at(0, data.clone()).await.unwrap();
        let read = file.pread(0, data.len()).await.unwrap();
        assert_eq!(read, data);
    }

    #[tokio::test]
    async fn test_truncate() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("trunc.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.write_at(0, vec![0xFFu8; 1024]).await.unwrap();
        assert_eq!(file.size().unwrap(), 1024);
        file.truncate(512).await.unwrap();
        assert_eq!(file.size().unwrap(), 512);
    }

    #[tokio::test]
    async fn test_pread_at_eof_returns_short() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("short.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.write_at(0, vec![0u8; 64]).await.unwrap();
        let read = file.pread(32, 64).await.unwrap(); // only 32 bytes available
        assert_eq!(read.len(), 32);
    }

    #[tokio::test]
    async fn test_preallocate_extends_reported_size() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prealloc.bin");
        let file = PlatformFile::create(&path).unwrap();

        assert_eq!(file.size().unwrap(), 0);
        file.preallocate(64 * 1024).await.unwrap();
        assert_eq!(file.size().unwrap(), 64 * 1024);
    }

    #[test]
    fn test_preallocate_sync_extends_reported_size() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prealloc_sync.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.preallocate_sync(32 * 1024).unwrap();
        assert_eq!(file.size().unwrap(), 32 * 1024);
    }

    #[tokio::test]
    async fn test_preallocate_marks_size_fixed() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prealloc_flag.bin");
        let file = PlatformFile::create(&path).unwrap();

        assert!(!file.is_size_fixed());
        file.preallocate(4096).await.unwrap();
        assert!(file.is_size_fixed());
    }

    #[tokio::test]
    async fn test_preallocate_is_idempotent_and_extendable() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prealloc_repeat.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.preallocate(4096).await.unwrap();
        file.preallocate(4096).await.unwrap(); // repeat at the same length
        assert_eq!(file.size().unwrap(), 4096);
        file.preallocate(8192).await.unwrap(); // grow further
        assert_eq!(file.size().unwrap(), 8192);
    }

    /// The unwritten tail of a preallocated file is a hole: an open's check
    /// that the tail holds only zeros skips it unread, whatever the length.
    #[test]
    fn a_preallocated_tail_is_a_hole() {
        const MB: u64 = 1 << 20;
        let dir = TempDir::new().unwrap();
        let file = PlatformFile::create(&dir.path().join("tail.bin")).unwrap();
        file.preallocate_sync(64 * MB).unwrap();
        file.write_at_sync(0, &[0xa5; 4096]).unwrap();
        let mut data = 0;
        let mut at = 4096;
        while let Some((start, end)) = file.next_data(at).unwrap() {
            let end = end.min(64 * MB);
            data += end - start;
            if end >= 64 * MB {
                break;
            }
            at = end;
        }
        assert!(data <= 8 * MB, "{} MB of the tail read as data", data / MB);
    }

    #[tokio::test]
    async fn test_write_vectored_at_matches_combined_write() {
        let dir = TempDir::new().unwrap();
        let path_a = dir.path().join("vectored.bin");
        let path_b = dir.path().join("combined.bin");
        let file_a = PlatformFile::create(&path_a).unwrap();
        let file_b = PlatformFile::create(&path_b).unwrap();

        let chunks: Vec<Vec<u8>> = vec![
            vec![0xAAu8; 37],
            vec![], // an empty entry must be a true no-op, not an error
            vec![0xBBu8; 4096],
            vec![0xCCu8; 1],
            (0u8..=255).collect(),
        ];
        let combined: Vec<u8> = chunks.iter().flatten().copied().collect();

        file_a.write_vectored_at(0, chunks).await.unwrap();
        file_b.write_at(0, combined.clone()).await.unwrap();

        let read_a = file_a.pread(0, combined.len()).await.unwrap();
        let read_b = file_b.pread(0, combined.len()).await.unwrap();
        assert_eq!(read_a, combined, "vectored write must match a plain pwrite");
        assert_eq!(read_a, read_b);
    }

    #[tokio::test]
    async fn test_write_vectored_at_empty_chunk_list_is_noop() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("empty_vectored.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.write_vectored_at(0, Vec::new()).await.unwrap();
        assert_eq!(file.size().unwrap(), 0);
    }

    #[test]
    fn test_write_vectored_at_sync_matches_manual_combine() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("vectored_sync.bin");
        let file = PlatformFile::create(&path).unwrap();
        let chunks: Vec<Vec<u8>> = vec![vec![1u8; 10], vec![2u8; 20], vec![3u8; 3]];
        let combined: Vec<u8> = chunks.iter().flatten().copied().collect();

        file.write_vectored_at_sync(0, &chunks).unwrap();
        let mut buf = vec![0u8; combined.len()];
        let n = file.pread_sync(0, &mut buf).unwrap();
        assert_eq!(n, combined.len());
        assert_eq!(buf, combined);
    }

    #[tokio::test]
    async fn test_write_vectored_at_nonzero_offset() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("vectored_offset.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.write_at(0, vec![0u8; 16]).await.unwrap();
        let chunks = vec![vec![9u8; 8], vec![7u8; 8]];
        file.write_vectored_at(16, chunks).await.unwrap();

        let read = file.pread(16, 16).await.unwrap();
        assert_eq!(read, [vec![9u8; 8], vec![7u8; 8]].concat());
    }

    #[test]
    fn test_mapped_file_open_populated_matches_plain_open() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("populated.bin");
        let data: Vec<u8> = (0u8..=255).cycle().take(8192).collect();
        std::fs::write(&path, &data).unwrap();

        let plain = MappedFile::open(&path).unwrap();
        let populated = MappedFile::open_populated(&path).unwrap();
        assert_eq!(plain.as_bytes(), &data[..]);
        assert_eq!(populated.as_bytes(), &data[..]);
        assert_eq!(populated.len(), data.len());
    }

    #[test]
    fn test_mapped_file_advise_huge_does_not_disturb_data() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("huge_advice.bin");
        let data: Vec<u8> = (0u8..=255).cycle().take(4096).collect();
        std::fs::write(&path, &data).unwrap();

        let mapped = MappedFile::open(&path).unwrap();
        mapped.advise_huge().unwrap();
        assert_eq!(mapped.as_bytes(), &data[..]);
    }

    #[tokio::test]
    async fn test_hint_writeback_does_not_disturb_data() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("writeback.bin");
        let file = PlatformFile::create(&path).unwrap();

        let data = b"data survives a writeback hint";
        file.write_at(0, data.to_vec()).await.unwrap();
        file.hint_writeback(0, 0).await.unwrap(); // 0 length = "through EOF"
        file.hint_writeback(0, data.len() as u64).await.unwrap();

        let read = file.pread(0, data.len()).await.unwrap();
        assert_eq!(read, data);
    }

    #[tokio::test]
    async fn test_sync_durable_correct_after_preallocate() {
        // Regression guard for the fdatasync fast path on Linux: data
        // written into a preallocated (size-fixed) file must still read
        // back correctly after `sync_durable`.
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("prealloc_durable.bin");
        let file = PlatformFile::create(&path).unwrap();

        file.preallocate(64 * 1024).await.unwrap();
        let data = b"durable data in a preallocated file";
        file.write_at(0, data.to_vec()).await.unwrap();
        file.sync_durable().await.unwrap();
        assert_eq!(file.sync_count(), 1);

        let read = file.pread(0, data.len()).await.unwrap();
        assert_eq!(read, data);
        // The preallocated tail is still there - length must not have
        // shrunk back down to the written range.
        assert_eq!(file.size().unwrap(), 64 * 1024);
    }

    /// A batch can carry a buffer with nothing in it - a record that encoded
    /// to nothing, an entry already moved out. The write has to skip it, not
    /// hand it to the kernel: a call that writes zero bytes looks exactly like
    /// a disk that refused to write.
    #[test]
    fn empty_buffers_in_a_batch_are_skipped_not_reported_as_a_refusal() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("vectored.bin");
        let file = PlatformFile::create(&path).unwrap();

        // Empties at the front, between, and at the end.
        let chunks: Vec<Vec<u8>> = vec![
            Vec::new(),
            b"alpha".to_vec(),
            Vec::new(),
            b"omega".to_vec(),
            Vec::new(),
            Vec::new(),
        ];
        file.write_vectored_at_sync(0, &chunks).unwrap();
        let mut got = vec![0u8; 10];
        assert_eq!(file.pread_sync(0, &mut got).unwrap(), 10);
        assert_eq!(&got, b"alphaomega");

        // A whole page of them, then something real: the page must not be
        // mistaken for a refusal, and what follows must still land.
        let mut page: Vec<Vec<u8>> = (0..1_024).map(|_| Vec::new()).collect();
        page.push(b"after".to_vec());
        file.write_vectored_at_sync(10, &page).unwrap();
        let mut tail = vec![0u8; 5];
        assert_eq!(file.pread_sync(10, &mut tail).unwrap(), 5);
        assert_eq!(&tail, b"after");
    }
    /// A FIFO where a small file is expected is refused, not waited on: a
    /// plain open blocks until something writes to it, and the size bound
    /// only applies once there is something to read.
    #[test]
    fn a_bounded_read_of_a_fifo_is_refused_without_blocking() {
        let d = tempfile::TempDir::new().unwrap();
        let p = d.path().join("fifo");
        let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || tx.send(read_bounded(&p, 64).map_err(|e| e.kind())).unwrap());
        let got = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(
            got,
            Ok(Err(io::ErrorKind::InvalidData)),
            "blocked, or read a FIFO as a file"
        );
    }

    /// The data regions of a sparse file, holes skipped: every byte written
    /// lies in one, and the space between is reported as none.
    #[test]
    fn next_data_skips_the_holes_of_a_sparse_file() {
        use std::os::unix::fs::FileExt;
        const MB: u64 = 1 << 20;
        let d = TempDir::new().unwrap();
        let f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(d.path().join("s"))
            .unwrap();
        f.set_len(8 * MB).unwrap();
        f.write_all_at(b"x", 2 * MB).unwrap();
        f.write_all_at(b"y", 6 * MB).unwrap();
        let mut regions = Vec::new();
        let mut at = 0;
        while let Some((start, end)) = next_data(&f, at).unwrap() {
            let end = end.min(8 * MB);
            regions.push((start, end));
            if end >= 8 * MB {
                break;
            }
            at = end;
        }
        for written in [2 * MB, 6 * MB] {
            assert!(
                regions.iter().any(|&(s, e)| s <= written && written < e),
                "{written} not in {regions:?}"
            );
        }
        let covered: u64 = regions.iter().map(|(s, e)| e - s).sum();
        assert!(covered < 8 * MB, "no hole reported: {regions:?}");
    }
}

/// Measured, not assumed: does `release_page_cache` actually give the pages
/// back, and is the file still exactly as durable and readable afterwards?
///
/// The probe is `mincore`, which reports per page whether it is resident in
/// the page cache - the same question `memory.current`'s file component
/// answers in aggregate, but per file and without needing a cgroup, so the
/// mechanism can be proved here and the cgroup effect measured separately
/// where it matters. Linux only: that is where the advice exists and where
/// the gate runs.
#[cfg(all(test, target_os = "linux"))]
mod page_cache_release_tests {
    use super::*;
    use std::io::Write;

    /// `(resident, total)` pages of `path`, via a read-only mapping and
    /// `mincore`. A page counts as resident when its low bit is set.
    fn resident_pages(path: &Path) -> (usize, usize) {
        use std::os::unix::io::AsRawFd;
        let file = File::open(path).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let pages = len.div_ceil(page);
        // SAFETY: a read-only shared mapping of the whole file; unmapped below.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        assert_ne!(addr, libc::MAP_FAILED, "mmap failed");
        let mut vec = vec![0u8; pages];
        // SAFETY: `addr`/`len` name the mapping just made, `vec` has one
        // byte per page of it, which is what mincore writes.
        let ret = unsafe { libc::mincore(addr, len, vec.as_mut_ptr()) };
        let resident = vec.iter().filter(|b| *b & 1 == 1).count();
        // SAFETY: unmapping exactly what was mapped above.
        unsafe { libc::munmap(addr, len) };
        assert_eq!(ret, 0, "mincore failed: {}", io::Error::last_os_error());
        (resident, pages)
    }

    fn write_durably(path: &Path, bytes: &[u8]) {
        let mut f = File::create(path).unwrap();
        f.write_all(bytes).unwrap();
        f.sync_all().unwrap();
        drop(f);
    }

    #[test]
    fn release_page_cache_drops_resident_pages_of_a_durable_file() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("payload.idx");
        // Large enough that the drop cannot be noise, and patterned so the
        // content check below would catch a truncation or a stale page.
        let bytes: Vec<u8> = (0..8 * 1024 * 1024u32).map(|i| (i % 251) as u8).collect();
        write_durably(&path, &bytes);

        let (before, total) = resident_pages(&path);
        assert!(
            before * 4 > total * 3,
            "the fixture must start mostly resident: {before}/{total}"
        );

        release_page_cache(&path).unwrap();

        let (after, _) = resident_pages(&path);
        assert!(
            after * 4 < before,
            "release_page_cache did not drop the file's pages: {after}/{total} \
             resident, was {before}/{total}"
        );

        // Still recoverable, byte for byte: dropping cache must cost a
        // re-read and nothing else.
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "the file did not survive having its cache dropped"
        );
    }

    /// Advice given before the data is durable must not be mistaken for a
    /// durability step: dirty pages stay, and the file is still whole.
    #[test]
    fn releasing_before_a_sync_neither_drops_dirty_pages_nor_loses_them() {
        let tmp = tempfile::TempDir::new().unwrap();
        let path = tmp.path().join("dirty.idx");
        let bytes: Vec<u8> = (0..4 * 1024 * 1024u32).map(|i| (i % 241) as u8).collect();
        let mut f = File::create(&path).unwrap();
        f.write_all(&bytes).unwrap();
        // Deliberately no sync yet.
        release_page_cache(&path).unwrap();
        f.sync_all().unwrap();
        drop(f);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "advice on a dirty file must not cost data"
        );
    }
}
