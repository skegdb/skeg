//! Password verification must not occupy an async worker or escape memory admission.
use crate::{TenantBackend, TenantId, memory::MemoryGovernor};
use std::sync::{Arc, LazyLock};

// Process-wide, including multiple listeners. No unbounded blocking-pool queue.
static PASSWORD_JOBS: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(2)));

/// The pre-auth deadline of one connection, fixed at its accept: read by the
/// listener's timer and by the login that would end it.
#[derive(Debug)]
pub(crate) struct PreAuth {
    deadline: tokio::time::Instant,
    signed_in: std::sync::atomic::AtomicBool,
}

impl PreAuth {
    pub(crate) fn new(deadline: tokio::time::Instant) -> Arc<Self> {
        Arc::new(Self { deadline, signed_in: std::sync::atomic::AtomicBool::new(false) })
    }

    pub(crate) fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }

    /// Whether a login ending at `at` ends the pre-auth state: strictly before
    /// the deadline. A login that ends on it or later is refused.
    pub(crate) fn in_time(&self, at: tokio::time::Instant) -> bool {
        at < self.deadline
    }

    pub(crate) fn sign_in(&self) {
        self.signed_in.store(true, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn signed_in(&self) -> bool {
        self.signed_in.load(std::sync::atomic::Ordering::Acquire)
    }
}

tokio::task_local! {
    static PRE_AUTH: Arc<PreAuth>;
}

/// `conn` run with `pre_auth` as its connection's deadline, which the login
/// path reads through [`current_pre_auth`].
pub(crate) async fn under_pre_auth<F: std::future::Future>(pre_auth: Arc<PreAuth>, conn: F) -> F::Output {
    PRE_AUTH.scope(pre_auth, conn).await
}

/// The pre-auth deadline of the connection this task serves, if it has one.
pub(crate) fn current_pre_auth() -> Option<Arc<PreAuth>> {
    PRE_AUTH.try_with(Arc::clone).ok()
}

/// A login's verification, and the instant it ended: on the blocking thread
/// that ran it, not when its caller came back to it.
pub(crate) async fn verify(
    backend: Arc<dyn TenantBackend>,
    memory: Arc<MemoryGovernor>,
    user: String,
    password: Vec<u8>,
) -> Result<(Option<TenantId>, tokio::time::Instant), &'static str> {
    verify_with(Arc::clone(&PASSWORD_JOBS), backend, memory, user, password).await
}

async fn verify_with(
    workers: Arc<tokio::sync::Semaphore>,
    backend: Arc<dyn TenantBackend>,
    memory: Arc<MemoryGovernor>,
    user: String,
    password: Vec<u8>,
) -> Result<(Option<TenantId>, tokio::time::Instant), &'static str> {
    let bytes = backend.login_memory_bytes(&user);
    if bytes == u64::MAX {
        return Err("ERR invalid authentication memory cost");
    }
    let permit = workers
        .try_acquire_owned()
        .map_err(|_| "BACKPRESSURE authentication workers busy")?;
    // Busy only when the budget is momentarily full: a budget that cannot be
    // known, or a cost that overflows it, will refuse the next login too.
    let reservation = memory.try_reserve(bytes).map_err(|e| {
        match crate::admission::AdmissionError::MemoryAtWrite(e).retryability() {
            crate::admission::Retryability::Retryable => "BACKPRESSURE authentication memory busy",
            crate::admission::Retryability::Permanent => "ERR authentication memory budget unavailable",
        }
    })?;
    tokio::task::spawn_blocking(move || {
        // Cancelling the connection cannot release either permit while Argon2 runs.
        let (_permit, _reservation) = (permit, reservation);
        let tenant = backend.verify_login(&user, &password);
        (tenant, tokio::time::Instant::now())
    })
    .await
    .map_err(|_| "ERR authentication worker failed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Headroom, MemorySource};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    // Separate fixture gate: parallel unit tests cannot consume each other's
    // capacity. They execute exactly the implementation used by the listener.
    async fn verify(
        backend: Arc<dyn TenantBackend>,
        memory: Arc<MemoryGovernor>,
        user: String,
        password: Vec<u8>,
    ) -> Result<Option<TenantId>, &'static str> {
        verify_with(
            Arc::new(tokio::sync::Semaphore::new(2)),
            backend,
            memory,
            user,
            password,
        )
        .await
        .map(|(tenant, _)| tenant)
    }

    #[derive(Debug)]
    struct Unlimited;
    impl MemorySource for Unlimited {
        fn headroom(&self) -> Headroom {
            Headroom::Unlimited
        }
    }
    struct Slow {
        entered: AtomicBool,
        released: AtomicBool,
    }
    impl TenantBackend for Slow {
        fn has_tenant(&self, _: TenantId) -> bool {
            true
        }
        fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
            self.entered.store(true, Ordering::Release);
            while !self.released.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            Some(TenantId::ZERO)
        }
    }
    fn memory(limit: u64) -> Arc<MemoryGovernor> {
        Arc::new(MemoryGovernor::new(Arc::new(Unlimited), Some(limit), Some(0)).unwrap())
    }
    fn slow() -> Arc<Slow> {
        Arc::new(Slow {
            entered: AtomicBool::new(false),
            released: AtomicBool::new(false),
        })
    }

    #[tokio::test]
    async fn invalid_password_cost_is_rejected_even_without_a_memory_limit() {
        struct InvalidCost;
        impl TenantBackend for InvalidCost {
            fn has_tenant(&self, _: TenantId) -> bool {
                true
            }
            fn login_memory_bytes(&self, _: &str) -> u64 {
                u64::MAX
            }
            fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
                Some(TenantId::ZERO)
            }
        }
        let governor = Arc::new(MemoryGovernor::new(Arc::new(Unlimited), None, Some(0)).unwrap());
        let result = verify(Arc::new(InvalidCost), governor.clone(), "u".into(), vec![]).await;
        assert_eq!(result, Err("ERR invalid authentication memory cost"));
        assert_eq!(governor.reserved_bytes(), 0);
    }

    /// A memory budget that cannot be established is not "busy": a client
    /// told BACKPRESSURE retries an answer that will not change.
    #[tokio::test]
    async fn a_memory_budget_that_cannot_be_known_is_not_answered_as_busy() {
        #[derive(Debug)]
        struct Unknowable;
        impl MemorySource for Unknowable {
            fn headroom(&self) -> Headroom {
                Headroom::Unknown
            }
        }
        struct Quick;
        impl TenantBackend for Quick {
            fn has_tenant(&self, _: TenantId) -> bool {
                true
            }
            fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
                Some(TenantId::ZERO)
            }
        }
        let governor = Arc::new(MemoryGovernor::new(Arc::new(Unknowable), None, Some(0)).unwrap());
        let result = verify(Arc::new(Quick), governor.clone(), "u".into(), vec![]).await;
        assert!(
            !matches!(result, Err(line) if line.starts_with("BACKPRESSURE")),
            "a refusal that cannot clear was answered as retryable: {result:?}"
        );
        assert_eq!(governor.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn full_worker_pool_refuses_without_starting_or_reserving() {
        let workers = Arc::new(tokio::sync::Semaphore::new(2));
        let one = workers.clone().acquire_owned().await.unwrap();
        let two = workers.clone().acquire_owned().await.unwrap();
        let backend = slow();
        backend.released.store(true, Ordering::Release);
        let governor = memory(256 << 20);
        let result = verify_with(
            workers.clone(),
            backend.clone(),
            governor.clone(),
            "u".into(),
            vec![],
        )
        .await;
        assert_eq!(result, Err("BACKPRESSURE authentication workers busy"));
        assert!(!backend.entered.load(Ordering::Acquire));
        assert_eq!(governor.reserved_bytes(), 0);
        drop((one, two));
        assert!(
            verify_with(workers, backend, governor, "u".into(), vec![])
                .await
                .unwrap()
                .0
                .is_some()
        );
    }
    #[tokio::test]
    async fn password_work_does_not_stall_the_async_worker() {
        let backend = slow();
        let release = backend.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            release.released.store(true, Ordering::Release);
        });
        let start = Instant::now();
        let job = tokio::spawn(verify(backend, memory(256 << 20), "u".into(), vec![]));
        tokio::time::sleep(Duration::from_millis(20)).await;
        let elapsed = start.elapsed();
        job.await.unwrap().unwrap();
        releaser.join().unwrap();
        assert!(
            elapsed < Duration::from_millis(200),
            "async worker stalled for {elapsed:?}"
        );
    }
    #[tokio::test]
    async fn insufficient_memory_refuses_before_password_work() {
        let backend = slow();
        backend.released.store(true, Ordering::Release);
        let governor = memory(1);
        let result = verify(backend.clone(), governor.clone(), "u".into(), vec![]).await;
        // Momentarily full: a retry can be admitted once room is back.
        assert_eq!(result, Err("BACKPRESSURE authentication memory busy"));
        assert!(!backend.entered.load(Ordering::Acquire));
        assert_eq!(governor.reserved_bytes(), 0);
    }

    /// A cost the budget cannot add up is not busy either.
    #[tokio::test]
    async fn a_login_cost_past_what_the_budget_can_count_is_not_answered_as_busy() {
        struct Huge;
        impl TenantBackend for Huge {
            fn has_tenant(&self, _: TenantId) -> bool {
                true
            }
            fn login_memory_bytes(&self, _: &str) -> u64 {
                u64::MAX - 1
            }
            fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
                Some(TenantId::ZERO)
            }
        }
        let governor = Arc::new(MemoryGovernor::new(Arc::new(Unlimited), None, Some(0)).unwrap());
        let held = governor.try_reserve(16).unwrap();
        let result = verify(Arc::new(Huge), governor.clone(), "u".into(), vec![]).await;
        assert!(
            !matches!(result, Err(line) if line.starts_with("BACKPRESSURE")),
            "an overflowing cost was answered as retryable: {result:?}"
        );
        drop(held);
        assert_eq!(governor.reserved_bytes(), 0);
    }

    /// A password worker that fails gives back its memory and its permit.
    #[tokio::test]
    async fn a_failed_password_worker_releases_its_memory_and_permit() {
        struct Failing;
        impl TenantBackend for Failing {
            fn has_tenant(&self, _: TenantId) -> bool {
                true
            }
            fn verify_login(&self, _: &str, _: &[u8]) -> Option<TenantId> {
                panic!("the backend failed");
            }
        }
        let workers = Arc::new(tokio::sync::Semaphore::new(1));
        let governor = memory(256 << 20);
        let result = verify_with(workers.clone(), Arc::new(Failing), governor.clone(), "u".into(), vec![]).await;
        assert_eq!(result, Err("ERR authentication worker failed"));
        assert_eq!(governor.reserved_bytes(), 0, "the failed worker kept its memory");
        assert_eq!(workers.available_permits(), 1, "the failed worker kept its permit");
    }

    /// Password work holds its worker slot until it ends, even once its
    /// caller has gone: a second login meanwhile is refused as busy.
    #[tokio::test]
    async fn a_running_password_job_holds_its_worker_until_it_ends() {
        let workers = Arc::new(tokio::sync::Semaphore::new(1));
        let backend = slow();
        let governor = memory(256 << 20);
        let job = tokio::spawn(verify_with(workers.clone(), backend.clone(), governor.clone(), "u".into(), vec![]));
        tokio::time::timeout(Duration::from_secs(2), async {
            while !backend.entered.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        job.abort();
        let _ = job.await;
        // A second login let in would wait on the parked one's work: bounded,
        // so a released slot fails here instead of hanging.
        let second = tokio::time::timeout(
            Duration::from_secs(2),
            verify_with(workers.clone(), backend.clone(), governor.clone(), "u".into(), vec![]),
        )
        .await;
        backend.released.store(true, Ordering::Release);
        assert_eq!(second, Ok(Err("BACKPRESSURE authentication workers busy")), "a second login took the running job's slot");
        tokio::time::timeout(Duration::from_secs(2), async {
            while workers.available_permits() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn cancelled_waiter_retains_memory_until_password_work_finishes() {
        let backend = slow();
        let release = backend.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            release.released.store(true, Ordering::Release);
        });
        let governor = memory(256 << 20);
        let job = tokio::spawn(verify(
            backend.clone(),
            governor.clone(),
            "u".into(),
            vec![],
        ));
        tokio::time::timeout(Duration::from_secs(2), async {
            while !backend.entered.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        job.abort();
        let _ = job.await;
        assert!(governor.reserved_bytes() > 0);
        releaser.join().unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while governor.reserved_bytes() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }
}
