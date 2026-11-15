// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! Password verification must not occupy an async worker or escape memory admission.
use crate::password_queue::{Admit, Caps, Entry, Queue};
use crate::{TenantBackend, TenantId, memory::MemoryGovernor};
use skeg_telemetry::{Counter, Gauge};
use std::net::IpAddr;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

/// Password jobs the whole process runs at once, whatever its listeners ask.
const PASSWORD_SLOTS: usize = 2;

/// The password queue a listener asks for: its waiters, its waiters per
/// source, and how long a login waits for a slot, never past its
/// connection's pre-auth deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PasswordSettings {
    pub(crate) waiters: usize,
    pub(crate) per_source: usize,
    pub(crate) wait: Duration,
}

impl Default for PasswordSettings {
    /// The contract's defaults, under the default pre-auth deadline.
    fn default() -> Self {
        let waiters = crate::DEFAULT_PASSWORD_WAITERS;
        Self {
            waiters,
            per_source: crate::derived_password_waiters_per_source(waiters),
            wait: crate::derived_password_wait(crate::DEFAULT_PRE_AUTH_DEADLINE),
        }
    }
}

type PasswordQueue = Queue<Option<IpAddr>>;

/// The process's one password queue and the settings it was built with,
/// alive as long as anything uses it: a listener serving, a waiter, a grant
/// or a job holding a slot (each holds the `Arc`). Two queues never run side
/// by side, so the process never runs more than [`PASSWORD_SLOTS`] jobs.
static AUTHORITY: Mutex<Option<(PasswordSettings, Weak<PasswordQueue>)>> = Mutex::new(None);

/// A listener's handle on the process's password queue.
#[derive(Clone)]
pub(crate) struct Passwords {
    queue: Arc<PasswordQueue>,
    wait: Duration,
}

/// The process's password queue with `settings`: the one in use when its
/// caps (waiters, waiters per source) are these, a new one when none is in
/// use. Refused while one with other caps still has a listener, a waiter or
/// a job. The wait is the listener's own: it bounds its logins' waits, each
/// under its own pre-auth deadline, and shares no capacity.
pub(crate) fn passwords(settings: PasswordSettings) -> Result<Passwords, String> {
    let caps = |s: &PasswordSettings| (s.waiters, s.per_source);
    let mut authority = AUTHORITY.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((current, queue)) = authority
        .as_ref()
        .and_then(|(c, w)| Some((*c, w.upgrade()?)))
    {
        if caps(&current) != caps(&settings) {
            return Err(format!(
                "the process's password queue is in use with {} waiters, {} per source, still serving a listener, \
                 a waiter or a job; this listener asks for {} waiters, {} per source",
                current.waiters, current.per_source, settings.waiters, settings.per_source
            ));
        }
        return Ok(Passwords {
            queue,
            wait: settings.wait,
        });
    }
    let queue = Arc::new(Queue::new(Caps {
        slots: PASSWORD_SLOTS,
        waiters: settings.waiters,
        per_source: settings.per_source,
    }));
    *authority = Some((settings, Arc::downgrade(&queue)));
    Ok(Passwords {
        queue,
        wait: settings.wait,
    })
}

/// A gauge raised for as long as this lives.
struct Raised(Gauge);

impl Raised {
    fn new(g: Gauge) -> Self {
        skeg_telemetry::incr_gauge(g);
        Self(g)
    }
}

impl Drop for Raised {
    fn drop(&mut self) {
        skeg_telemetry::decr_gauge(self.0);
    }
}

/// The longest user name and password together that a login may present: what
/// a waiter holds while it waits is bounded by this, its Argon2 cost and
/// [`WAITER_NODE_BYTES`].
pub(crate) const MAX_CREDENTIAL_BYTES: usize = 4096;

/// A waiter's queue node, waker and source, charged as one fixed amount.
const WAITER_NODE_BYTES: u64 = 256;

/// What a waiting login holds: its credentials and its queue node.
fn waiter_bytes(user: &str, password: &[u8]) -> u64 {
    (user.len() + password.len()) as u64 + WAITER_NODE_BYTES
}

pub(crate) const PRE_AUTH_EXPIRED: &str = "NOAUTH authentication deadline expired";
const BUSY: &str = "BACKPRESSURE authentication workers busy";
const SHUTTING_DOWN: &str = "ERR server shutting down";

/// The pre-auth state of one connection, fixed at its accept: its deadline,
/// read by the listener's timer and by the login that would end it, and its
/// unauthenticated place, given back at its first sign-in or with it.
pub(crate) struct PreAuth {
    deadline: tokio::time::Instant,
    signed_in: std::sync::atomic::AtomicBool,
    place: crate::preauth_gate::Held<IpAddr>,
}

impl PreAuth {
    pub(crate) fn new(
        deadline: tokio::time::Instant,
        place: crate::preauth_gate::Place<IpAddr>,
    ) -> Arc<Self> {
        skeg_telemetry::incr_gauge(Gauge::PreAuthConnections);
        Arc::new(Self {
            deadline,
            signed_in: std::sync::atomic::AtomicBool::new(false),
            place: crate::preauth_gate::Held::new(place),
        })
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
        self.signed_in
            .store(true, std::sync::atomic::Ordering::Release);
        if self.place.sign_in() {
            skeg_telemetry::decr_gauge(Gauge::PreAuthConnections);
        }
    }

    pub(crate) fn signed_in(&self) -> bool {
        self.signed_in.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Drop for PreAuth {
    /// The place, unless a sign-in gave it back already.
    fn drop(&mut self) {
        if self.place.sign_in() {
            skeg_telemetry::decr_gauge(Gauge::PreAuthConnections);
        }
    }
}

/// What a connection's logins read from their server.
#[derive(Clone)]
struct ServerSide {
    closing: tokio::sync::watch::Receiver<bool>,
    passwords: Option<Passwords>,
}

tokio::task_local! {
    static PRE_AUTH: Arc<PreAuth>;
    static SERVER: ServerSide;
}

/// `conn` run with `pre_auth` as its connection's deadline, which the login
/// path reads through [`current_pre_auth`].
pub(crate) async fn under_pre_auth<F: std::future::Future>(
    pre_auth: Arc<PreAuth>,
    conn: F,
) -> F::Output {
    PRE_AUTH.scope(pre_auth, conn).await
}

/// The pre-auth deadline of the connection this task serves, if it has one.
pub(crate) fn current_pre_auth() -> Option<Arc<PreAuth>> {
    PRE_AUTH.try_with(Arc::clone).ok()
}

/// `conn` run under its server's shutdown signal and password queue: once
/// the signal turns true, or its sender is gone, this connection's logins
/// admit nothing new and its waiting login gives up its place. The queue is
/// the process's and stays open.
pub(crate) async fn under_server<F: std::future::Future>(
    closing: tokio::sync::watch::Receiver<bool>,
    passwords: Option<Passwords>,
    conn: F,
) -> F::Output {
    SERVER.scope(ServerSide { closing, passwords }, conn).await
}

/// The shutdown signal of the server this task's connection belongs to; none
/// outside a listener.
pub(crate) fn server_closing() -> Option<tokio::sync::watch::Receiver<bool>> {
    SERVER.try_with(|s| s.closing.clone()).ok()
}

/// Resolves once `closing` turns true or its sender is gone; never when there
/// is no signal.
pub(crate) async fn until_closed(closing: &mut Option<tokio::sync::watch::Receiver<bool>>) {
    match closing {
        Some(c) => {
            let _ = c.wait_for(|&closed| closed).await;
        }
        None => std::future::pending().await,
    }
}

/// A login's verification, and the instant it ended: on the blocking thread
/// that ran it, not when its caller came back to it. `source` is the peer's
/// address; `deadline` the connection's pre-auth deadline, if it has one.
pub(crate) async fn verify(
    backend: Arc<dyn TenantBackend>,
    memory: Arc<MemoryGovernor>,
    user: String,
    password: Vec<u8>,
    source: Option<IpAddr>,
    deadline: Option<tokio::time::Instant>,
) -> Result<(Option<TenantId>, tokio::time::Instant), &'static str> {
    let (closing, given) = SERVER
        .try_with(|s| (Some(s.closing.clone()), s.passwords.clone()))
        .unwrap_or((None, None));
    // Outside a listener (the library's own callers): the default queue.
    let passwords = match given {
        Some(p) => p,
        None => passwords(PasswordSettings::default())
            .map_err(|_| "ERR authentication workers unavailable")?,
    };
    let wait = tokio::time::Instant::now() + passwords.wait;
    let wait_until = deadline.map_or(wait, |d| d.min(wait));
    let source = source.map(|ip| ip.to_canonical());
    queued(
        passwords.queue,
        backend,
        memory,
        user,
        password,
        source,
        wait_until,
        deadline,
        closing,
    )
    .await
}

pub(crate) fn closed(closing: Option<&tokio::sync::watch::Receiver<bool>>) -> bool {
    closing.is_some_and(|c| *c.borrow() || c.has_changed().is_err())
}

#[allow(clippy::too_many_arguments)]
async fn queued(
    queue: Arc<Queue<Option<IpAddr>>>,
    backend: Arc<dyn TenantBackend>,
    memory: Arc<MemoryGovernor>,
    user: String,
    password: Vec<u8>,
    source: Option<IpAddr>,
    wait_until: tokio::time::Instant,
    deadline: Option<tokio::time::Instant>,
    closing: Option<tokio::sync::watch::Receiver<bool>>,
) -> Result<(Option<TenantId>, tokio::time::Instant), &'static str> {
    if user.len().saturating_add(password.len()) > MAX_CREDENTIAL_BYTES {
        return Err("ERR credentials too long");
    }
    let bytes = backend.login_memory_bytes(&user);
    if bytes == u64::MAX {
        return Err("ERR invalid authentication memory cost");
    }
    if closed(closing.as_ref()) {
        return Err(SHUTTING_DOWN);
    }
    // Busy only when the budget is momentarily full: a budget that cannot be
    // known, or a cost that overflows it, will refuse the next login too.
    let refused = |e| match crate::admission::AdmissionError::MemoryAtWrite(e).retryability() {
        crate::admission::Retryability::Retryable => "BACKPRESSURE authentication memory busy",
        crate::admission::Retryability::Permanent => "ERR authentication memory budget unavailable",
    };
    // The waiter's own bytes before it is queued; they stay held into its
    // job. The Argon2 cost is taken only at its turn, so waiting logins never
    // hold more than their credentials and nodes.
    let waiting = memory
        .try_reserve(waiter_bytes(&user, &password))
        .map_err(refused)?;
    let slot = match Queue::admit(&queue, source, tokio::time::Instant::now() < wait_until) {
        Admit::Run(slot) => slot,
        // Dropping the wait, by any of these exits, cancels it: a slot
        // already granted to it passes to the next waiter.
        Admit::Wait(wait) => {
            let _waiting = Raised::new(Gauge::PasswordWaiters);
            let expired = || {
                skeg_telemetry::tick_counter(Counter::PasswordWaitExpired);
                if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    PRE_AUTH_EXPIRED
                } else {
                    BUSY
                }
            };
            let mut closing = closing.clone();
            let shutdown = async {
                match closing.as_mut() {
                    Some(c) => drop(c.wait_for(|closed| *closed).await),
                    None => std::future::pending().await,
                }
            };
            tokio::select! {
                biased;
                () = shutdown => return Err(SHUTTING_DOWN),
                // The timer polls the turn first: a turn seen at or after the
                // limit is a timeout too, and its slot passes on.
                turn = tokio::time::timeout_at(wait_until, wait) => match turn {
                    Ok(Some(slot)) if tokio::time::Instant::now() < wait_until => slot,
                    Ok(None) => return Err(SHUTTING_DOWN),
                    _ => return Err(expired()),
                },
            }
        }
        Admit::Refused(Entry::Closed) => return Err(SHUTTING_DOWN),
        Admit::Refused(refused) => {
            skeg_telemetry::tick_counter(match refused {
                Entry::FullGlobal => Counter::PasswordWaitRefusedGlobal,
                Entry::FullSource => Counter::PasswordWaitRefusedSource,
                _ => Counter::PasswordWaitRefusedNoWait,
            });
            return Err(BUSY);
        }
    };
    let holding = Raised::new(Gauge::PasswordJobsHolding);
    // Also checked here, so a slot taken past the deadline or after shutdown
    // reserves no Argon2 memory; a queued turn already met its wait limit.
    may_start(deadline, closing.as_ref())?;
    let working = memory.try_reserve(bytes).map_err(refused)?;
    tokio::task::spawn_blocking(move || {
        // Cancelling the connection cannot release the slot or the memory
        // while Argon2 runs. Locals drop in reverse order, on unwind too: the
        // memory comes back before the slot passes on, so the next turn finds it.
        let (_slot, _waiting, _working, _holding) = (slot, waiting, working, holding);
        // The job may start long after it was queued, behind a full blocking
        // pool: past the deadline or after shutdown it runs nothing.
        may_start(deadline, closing.as_ref())?;
        let running = Raised::new(Gauge::PasswordVerificationsRunning);
        let tenant = backend.verify_login(&user, &password);
        drop(running);
        Ok((tenant, tokio::time::Instant::now()))
    })
    .await
    .map_err(|_| "ERR authentication worker failed")?
}

/// Whether password work may still start now: before the deadline, on a
/// server that is not stopping.
fn may_start(
    deadline: Option<tokio::time::Instant>,
    closing: Option<&tokio::sync::watch::Receiver<bool>>,
) -> Result<(), &'static str> {
    if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
        return Err(PRE_AUTH_EXPIRED);
    }
    if closed(closing) {
        return Err(SHUTTING_DOWN);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{Headroom, MemorySource};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    // A queue of the fixture's own: parallel unit tests cannot consume each
    // other's capacity. They run exactly the code the listener's `verify` runs.
    async fn check(
        backend: Arc<dyn TenantBackend>,
        memory: Arc<MemoryGovernor>,
        user: String,
        password: Vec<u8>,
    ) -> Result<Option<TenantId>, &'static str> {
        queued(
            room(2, 4, 4),
            backend,
            memory,
            user,
            password,
            None,
            tokio::time::Instant::now() + Duration::from_secs(5),
            None,
            None,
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
        order: std::sync::Mutex<Vec<String>>,
    }
    impl TenantBackend for Slow {
        fn has_tenant(&self, _: TenantId) -> bool {
            true
        }
        fn verify_login(&self, user: &str, _: &[u8]) -> Option<TenantId> {
            self.order.lock().unwrap().push(user.to_owned());
            self.entered.store(true, Ordering::Release);
            // Bounded: a test that fails before releasing must not hang the
            // runtime's shutdown, which waits for blocking jobs.
            let give_up = Instant::now() + Duration::from_secs(10);
            while !self.released.load(Ordering::Acquire) && Instant::now() < give_up {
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
            order: std::sync::Mutex::new(Vec::new()),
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
        let result = check(Arc::new(InvalidCost), governor.clone(), "u".into(), vec![]).await;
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
        let result = check(Arc::new(Quick), governor.clone(), "u".into(), vec![]).await;
        assert!(
            !matches!(result, Err(line) if line.starts_with("BACKPRESSURE")),
            "a refusal that cannot clear was answered as retryable: {result:?}"
        );
        assert_eq!(governor.reserved_bytes(), 0);
    }

    #[tokio::test]
    async fn full_worker_pool_refuses_without_starting_or_reserving() {
        let r = room(2, 4, 4);
        let (one, two) = (running(&r), running(&r));
        let backend = slow();
        backend.released.store(true, Ordering::Release);
        let governor = memory(256 << 20);
        let result = login(&r, backend.clone(), &governor, ip(1), Duration::ZERO, None).await;
        assert_eq!(result, Err("BACKPRESSURE authentication workers busy"));
        assert!(!backend.entered.load(Ordering::Acquire));
        assert_eq!(governor.reserved_bytes(), 0);
        drop((one, two));
        assert!(
            login(&r, backend, &governor, ip(1), Duration::ZERO, None)
                .await
                .unwrap()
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
        let job = tokio::spawn(check(backend, memory(256 << 20), "u".into(), vec![]));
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
        let result = check(backend.clone(), governor.clone(), "u".into(), vec![]).await;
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
        let result = check(Arc::new(Huge), governor.clone(), "u".into(), vec![]).await;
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
        let r = room(1, 4, 4);
        let governor = memory(256 << 20);
        let result = login(
            &r,
            Arc::new(Failing),
            &governor,
            ip(1),
            Duration::from_secs(1),
            None,
        )
        .await;
        assert_eq!(result, Err("ERR authentication worker failed"));
        assert_eq!(
            governor.reserved_bytes(),
            0,
            "the failed worker kept its memory"
        );
        assert_eq!(r.counts().free, 1, "the failed worker kept its slot");
    }

    /// Password work holds its worker slot until it ends, even once its
    /// caller has gone: a second login meanwhile is refused as busy.
    #[tokio::test]
    async fn a_running_password_job_holds_its_worker_until_it_ends() {
        let r = room(1, 4, 4);
        let backend = slow();
        let governor = memory(256 << 20);
        let job = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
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
            login(&r, backend.clone(), &governor, ip(2), Duration::ZERO, None),
        )
        .await;
        backend.released.store(true, Ordering::Release);
        assert_eq!(
            second,
            Ok(Err("BACKPRESSURE authentication workers busy")),
            "a second login took the running job's slot"
        );
        tokio::time::timeout(Duration::from_secs(2), async {
            while r.counts().free != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    // ---- the waiting room in front of the jobs ----

    use crate::password_queue::{Caps, Queue};
    use std::net::IpAddr;

    type Room = Arc<Queue<Option<IpAddr>>>;

    fn room(slots: usize, waiters: usize, per_source: usize) -> Room {
        Arc::new(Queue::new(Caps {
            slots,
            waiters,
            per_source,
        }))
    }

    fn ip(last: u8) -> Option<IpAddr> {
        Some(IpAddr::from([10, 0, 0, last]))
    }

    async fn login(
        room: &Room,
        backend: Arc<dyn TenantBackend>,
        governor: &Arc<MemoryGovernor>,
        source: Option<IpAddr>,
        wait: Duration,
        deadline: Option<tokio::time::Instant>,
    ) -> Result<Option<TenantId>, &'static str> {
        login_closing(room, backend, governor, source, wait, deadline, None).await
    }

    async fn login_closing(
        room: &Room,
        backend: Arc<dyn TenantBackend>,
        governor: &Arc<MemoryGovernor>,
        source: Option<IpAddr>,
        wait: Duration,
        deadline: Option<tokio::time::Instant>,
        closing: Option<tokio::sync::watch::Receiver<bool>>,
    ) -> Result<Option<TenantId>, &'static str> {
        let wait_until = deadline.map_or(tokio::time::Instant::now() + wait, |d| {
            d.min(tokio::time::Instant::now() + wait)
        });
        let user = source.map_or_else(|| "none".to_owned(), |s| s.to_string());
        queued(
            Arc::clone(room),
            backend,
            Arc::clone(governor),
            user,
            vec![],
            source,
            wait_until,
            deadline,
            closing,
        )
        .await
        .map(|(t, _)| t)
    }

    /// A slot taken directly: a check already running.
    fn running(r: &Room) -> crate::password_queue::Slot<Option<IpAddr>> {
        match Queue::admit(r, ip(99), true) {
            crate::password_queue::Admit::Run(s) => s,
            _ => panic!("setup: no free slot"),
        }
    }

    async fn until(what: &str, f: impl Fn() -> bool) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !f() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("never: {what}"));
    }

    /// A waiter holds its own bytes while it waits, reserved before it is
    /// queued, and nothing of the Argon2 cost: waiting logins cannot take the
    /// budget the data path writes into.
    #[tokio::test]
    async fn a_waiter_holds_its_own_bytes_while_it_waits() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let first = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("the first job runs", || {
            backend.entered.load(Ordering::Acquire)
        })
        .await;
        let one = governor.reserved_bytes();
        let second = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(2), Duration::from_secs(5), None).await }
        });
        until("the second waits", || r.counts().waiters == 1).await;
        assert_eq!(
            governor.reserved_bytes(),
            one + waiter_bytes("10.0.0.2", &[]),
            "a waiter's charge is not its own bytes"
        );
        backend.released.store(true, Ordering::Release);
        assert!(first.await.unwrap().unwrap().is_some());
        assert!(second.await.unwrap().unwrap().is_some());
        until("all memory back", || governor.reserved_bytes() == 0).await;
    }

    /// Memory refused: nothing queued, the answer as today.
    #[tokio::test]
    async fn memory_refused_queues_nothing() {
        let (r, backend) = (room(1, 4, 4), slow());
        backend.released.store(true, Ordering::Release);
        let result = login(
            &r,
            backend.clone(),
            &memory(1),
            ip(1),
            Duration::from_secs(1),
            None,
        )
        .await;
        assert_eq!(result, Err("BACKPRESSURE authentication memory busy"));
        let c = r.counts();
        assert_eq!((c.waiters, c.free), (0, 1));
        assert!(!backend.entered.load(Ordering::Acquire));
    }

    /// A wait past its limit gives up: busy, its place and memory released.
    #[tokio::test]
    async fn a_wait_past_its_limit_is_busy_and_leaves_nothing() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let result = login(
            &r,
            backend.clone(),
            &governor,
            ip(1),
            Duration::from_millis(100),
            None,
        )
        .await;
        assert_eq!(result, Err("BACKPRESSURE authentication workers busy"));
        assert_eq!((r.counts().waiters, governor.reserved_bytes()), (0, 0));
        assert!(!backend.entered.load(Ordering::Acquire));
        drop(held);
    }

    /// A turn that comes at or after the connection's pre-auth deadline starts
    /// no password work: the slot passes on, the memory comes back.
    #[tokio::test]
    async fn a_turn_after_the_pre_auth_deadline_starts_nothing() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        backend.released.store(true, Ordering::Release);
        let held = running(&r);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let waiting = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_millis(50), Some(deadline)).await }
        });
        until("it waits", || r.counts().waiters == 1).await;
        // The test's runtime has one thread: blocking it keeps the waiter from
        // running until the deadline has passed, then the turn comes.
        std::thread::sleep(Duration::from_millis(80));
        drop(held);
        let result = waiting.await.unwrap();
        assert_eq!(result, Err(PRE_AUTH_EXPIRED));
        assert!(
            !backend.entered.load(Ordering::Acquire),
            "password work started after the deadline"
        );
        assert_eq!((r.counts().free, governor.reserved_bytes()), (1, 0));
    }

    /// A slot taken at once past the deadline is refused before its Argon2
    /// memory is asked for: with no room for the job, the answer is still the
    /// deadline. (A queued turn is refused earlier, by its wait limit.)
    #[tokio::test]
    async fn a_slot_past_the_deadline_reserves_no_argon2_memory() {
        let (r, backend) = (room(1, 4, 4), slow());
        backend.released.store(true, Ordering::Release);
        let governor = memory(waiter_bytes("10.0.0.1", &[]) + 1024);
        let deadline = tokio::time::Instant::now();
        let result = login(
            &r,
            backend.clone(),
            &governor,
            ip(1),
            Duration::from_secs(5),
            Some(deadline),
        )
        .await;
        assert_eq!(
            result,
            Err(PRE_AUTH_EXPIRED),
            "a slot past the deadline asked for its Argon2 memory"
        );
        assert!(!backend.entered.load(Ordering::Acquire));
        assert_eq!((r.counts().free, governor.reserved_bytes()), (1, 0));
    }

    /// The deadline caps the wait itself: a turn granted after it is not taken.
    #[tokio::test]
    async fn the_pre_auth_deadline_caps_the_wait() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(20);
        // A wait of its own of 5 s: ending within 2 s means the deadline ended it.
        let result = tokio::time::timeout(
            Duration::from_secs(2),
            login(
                &r,
                backend.clone(),
                &governor,
                ip(1),
                Duration::from_secs(5),
                Some(deadline),
            ),
        )
        .await;
        assert_eq!(
            result,
            Ok(Err(PRE_AUTH_EXPIRED)),
            "the wait outlived the pre-auth deadline"
        );
        assert_eq!((r.counts().waiters, governor.reserved_bytes()), (0, 0));
        drop(held);
    }

    /// The connection gone while waiting: its place and memory go with it.
    #[tokio::test]
    async fn a_waiter_whose_connection_goes_leaves_nothing() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let waiting = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("it waits", || r.counts().waiters == 1).await;
        waiting.abort();
        let _ = waiting.await;
        assert_eq!((r.counts().waiters, governor.reserved_bytes()), (0, 0));
        drop(held);
        assert_eq!(r.counts().free, 1);
    }

    /// A full queue, or a source at its cap, is busy at once, keeping nothing.
    #[tokio::test]
    async fn a_full_queue_is_busy_at_once() {
        let (r, backend, governor) = (room(1, 1, 1), slow(), memory(256 << 20));
        let held = running(&r);
        let parked = match Queue::admit(&r, ip(8), true) {
            crate::password_queue::Admit::Wait(w) => w,
            _ => panic!("setup"),
        };
        let result = login(
            &r,
            backend.clone(),
            &governor,
            ip(1),
            Duration::from_secs(5),
            None,
        )
        .await;
        assert_eq!(result, Err("BACKPRESSURE authentication workers busy"));
        assert_eq!(governor.reserved_bytes(), 0);
        drop((parked, held));
    }

    /// Wait time zero: no queue, today's immediate answer.
    #[tokio::test]
    async fn no_wait_allowed_is_today_s_immediate_busy() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let result = login(&r, backend.clone(), &governor, ip(1), Duration::ZERO, None).await;
        assert_eq!(result, Err("BACKPRESSURE authentication workers busy"));
        assert_eq!((r.counts().waiters, governor.reserved_bytes()), (0, 0));
        drop(held);
    }

    /// One source saturating while another waits: the other runs next.
    #[tokio::test]
    async fn a_saturating_source_does_not_starve_another() {
        let (r, backend, governor) = (room(1, 16, 8), slow(), memory(1 << 30));
        let mut jobs = Vec::new();
        for _ in 0..4 {
            let (r2, b, g) = (r.clone(), backend.clone(), governor.clone());
            jobs.push(tokio::spawn(async move {
                login(&r2, b, &g, ip(1), Duration::from_secs(5), None).await
            }));
        }
        until("A fills the slot and queues", || r.counts().waiters == 3).await;
        let (r2, b, g) = (r.clone(), backend.clone(), governor.clone());
        let other =
            tokio::spawn(
                async move { login(&r2, b, &g, ip(2), Duration::from_secs(5), None).await },
            );
        until("B queues", || r.counts().sources == 2).await;
        backend.released.store(true, Ordering::Release);
        assert!(other.await.unwrap().unwrap().is_some());
        for j in jobs {
            assert!(j.await.unwrap().unwrap().is_some());
        }
        // A's first ran at once; then turns alternate: A, B, A, A.
        let (a, b) = ("10.0.0.1".to_owned(), "10.0.0.2".to_owned());
        assert_eq!(
            *backend.order.lock().unwrap(),
            vec![a.clone(), a.clone(), b, a.clone(), a],
            "B waited behind A's whole line"
        );
    }

    /// Shutdown: a waiter is refused, a running job ends on its own.
    #[tokio::test]
    async fn shutdown_refuses_the_waiters() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let waiting = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("it waits", || r.counts().waiters == 1).await;
        r.close();
        assert_eq!(waiting.await.unwrap(), Err("ERR server shutting down"));
        assert_eq!(governor.reserved_bytes(), 0);
        drop(held);
    }

    /// Granted before the deadline, seen after it: no Argon2 for that login,
    /// and the slot goes to the next waiter, who runs.
    #[tokio::test]
    async fn a_grant_seen_after_the_deadline_passes_the_slot_on() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        backend.released.store(true, Ordering::Release);
        let held = running(&r);
        let deadline = tokio::time::Instant::now() + Duration::from_millis(50);
        let late = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), Some(deadline)).await }
        });
        until("the first waits", || r.counts().waiters == 1).await;
        let next = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(2), Duration::from_secs(5), None).await }
        });
        until("the second waits", || r.counts().waiters == 2).await;
        // The grant goes to the first waiter now, before its deadline; the
        // test's single runtime thread is then blocked past the deadline, so
        // the waiter sees its turn only after it.
        drop(held);
        assert_eq!(r.counts().granted, 1);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(late.await.unwrap(), Err(PRE_AUTH_EXPIRED));
        assert!(
            next.await.unwrap().unwrap().is_some(),
            "the slot did not pass on"
        );
        assert_eq!(
            *backend.order.lock().unwrap(),
            vec!["10.0.0.2".to_owned()],
            "Argon2 ran for the late login"
        );
        until("all back", || {
            r.counts().free == 1 && governor.reserved_bytes() == 0
        })
        .await;
    }

    /// Granted before its wait limit, seen after it, well before the pre-auth
    /// deadline: the timer polls the turn first, so the turn itself is checked
    /// against the limit. No Argon2, the slot goes to the next waiter.
    #[tokio::test]
    async fn a_turn_seen_after_the_wait_limit_starts_nothing() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        backend.released.store(true, Ordering::Release);
        let held = running(&r);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let late = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_millis(50), Some(deadline)).await }
        });
        until("the first waits", || r.counts().waiters == 1).await;
        let next = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(2), Duration::from_secs(5), None).await }
        });
        until("the second waits", || r.counts().waiters == 2).await;
        // The grant comes before the limit; the single runtime thread is then
        // blocked past it, so the waiter sees turn and timer together.
        drop(held);
        assert_eq!(r.counts().granted, 1);
        std::thread::sleep(Duration::from_millis(80));
        assert_eq!(
            late.await.unwrap(),
            Err(BUSY),
            "a turn seen after the wait limit was taken"
        );
        assert!(
            next.await.unwrap().unwrap().is_some(),
            "the slot did not pass on"
        );
        assert_eq!(
            *backend.order.lock().unwrap(),
            vec!["10.0.0.2".to_owned()],
            "Argon2 ran for the late turn"
        );
        until("all back", || {
            r.counts().free == 1 && governor.reserved_bytes() == 0
        })
        .await;
    }

    /// A job queued behind a full blocking pool that starts past its deadline,
    /// or after its server's shutdown, runs no Argon2 and gives back its slot
    /// and memory: the checks sit where the blocking work starts.
    #[test]
    fn a_job_that_starts_late_in_the_blocking_pool_runs_nothing() {
        for how in ["deadline", "shutdown"] {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .max_blocking_threads(1)
                .build()
                .unwrap();
            let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
            backend.released.store(true, Ordering::Release);
            let (tx, rx) = tokio::sync::watch::channel(false);
            let pool_free = Arc::new(AtomicBool::new(false));
            rt.block_on(async {
                // Bounded, as the Slow fixture: the runtime's drop waits for it.
                let occupier = tokio::task::spawn_blocking({
                    let pool_free = pool_free.clone();
                    move || {
                        let give_up = Instant::now() + Duration::from_secs(10);
                        while !pool_free.load(Ordering::Acquire) && Instant::now() < give_up {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                });
                let deadline = (how == "deadline")
                    .then(|| tokio::time::Instant::now() + Duration::from_millis(50));
                let job = tokio::spawn({
                    let (r, b, g, c) = (r.clone(), backend.clone(), governor.clone(), rx.clone());
                    async move {
                        login_closing(&r, b, &g, ip(1), Duration::from_secs(5), deadline, Some(c))
                            .await
                    }
                });
                // The slot is taken in the same poll that queues the job.
                until("its job is queued", || r.counts().running == 1).await;
                if how == "deadline" {
                    tokio::time::sleep(Duration::from_millis(80)).await;
                } else {
                    tx.send(true).unwrap();
                }
                pool_free.store(true, Ordering::Release);
                let result = job.await.unwrap();
                occupier.await.unwrap();
                assert_eq!(
                    result,
                    Err(if how == "deadline" {
                        PRE_AUTH_EXPIRED
                    } else {
                        SHUTTING_DOWN
                    }),
                    "{how}"
                );
                assert!(
                    !backend.entered.load(Ordering::Acquire),
                    "{how}: Argon2 started late"
                );
                assert_eq!(
                    (r.counts().free, governor.reserved_bytes()),
                    (1, 0),
                    "{how}: the late job kept its slot or memory"
                );
            });
        }
    }

    /// A login given up once its job runs, by a disconnect or a timeout: the
    /// job keeps its slot and its memory until Argon2 ends.
    #[tokio::test]
    async fn a_login_given_up_after_its_job_started_keeps_slot_and_memory() {
        for how in ["disconnect", "timeout"] {
            let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
            let fut = {
                let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
                async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
            };
            if how == "disconnect" {
                let job = tokio::spawn(fut);
                until("the job runs", || backend.entered.load(Ordering::Acquire)).await;
                job.abort();
                let _ = job.await;
            } else {
                let watched = tokio::spawn(tokio::time::timeout(Duration::from_millis(100), fut));
                until("the job runs", || backend.entered.load(Ordering::Acquire)).await;
                assert!(
                    watched.await.unwrap().is_err(),
                    "{how}: the timeout did not fire"
                );
            }
            let c = r.counts();
            assert_eq!(
                (c.running, c.free),
                (1, 0),
                "{how}: the slot left before Argon2 ended"
            );
            assert!(
                governor.reserved_bytes() > 0,
                "{how}: the memory left before Argon2 ended"
            );
            backend.released.store(true, Ordering::Release);
            until("all back", || {
                r.counts().free == 1 && governor.reserved_bytes() == 0
            })
            .await;
        }
    }

    /// What a waiter holds stays held into its job, which adds the Argon2
    /// cost: no gap while the slot is handed over, nothing given back twice.
    #[tokio::test]
    async fn the_waiter_s_memory_moves_into_its_job() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let held = running(&r);
        let job = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("it waits", || r.counts().waiters == 1).await;
        let waiting = governor.reserved_bytes();
        assert_eq!(
            waiting,
            waiter_bytes("10.0.0.1", &[]),
            "the waiter holds other than its own bytes"
        );
        drop(held);
        until("its job runs", || backend.entered.load(Ordering::Acquire)).await;
        assert_eq!(
            governor.reserved_bytes(),
            waiting + backend.login_memory_bytes("10.0.0.1"),
            "the job holds other than the waiter's bytes and its cost"
        );
        backend.released.store(true, Ordering::Release);
        assert!(job.await.unwrap().unwrap().is_some());
        until("all back", || governor.reserved_bytes() == 0).await;
    }

    /// A budget with room for one running job still lets a second login wait;
    /// its Argon2 cost is taken at its turn, once the first job gave it back.
    #[tokio::test]
    async fn a_budget_for_one_job_still_lets_a_login_wait() {
        let backend = slow();
        let cost = backend.login_memory_bytes("");
        let (r, governor) = (room(1, 4, 4), memory(cost + (64 << 10)));
        let first = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("the first job runs", || {
            backend.entered.load(Ordering::Acquire)
        })
        .await;
        let second = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(2), Duration::from_secs(5), None).await }
        });
        until("the second waits", || r.counts().waiters == 1).await;
        backend.released.store(true, Ordering::Release);
        assert!(first.await.unwrap().unwrap().is_some());
        assert!(
            second.await.unwrap().unwrap().is_some(),
            "the second found no room for its job"
        );
        until("all back", || {
            r.counts().free == 1 && governor.reserved_bytes() == 0
        })
        .await;
    }

    /// A turn whose Argon2 cost does not fit is memory busy: the slot passes
    /// on, the waiter's bytes come back, no password work starts.
    #[tokio::test]
    async fn a_turn_without_room_for_its_job_passes_the_slot_on() {
        let backend = slow();
        let cost = backend.login_memory_bytes("");
        let (r, governor) = (room(1, 4, 4), memory(cost + (64 << 10)));
        let held = running(&r);
        let waiting = tokio::spawn({
            let (r, b, g) = (r.clone(), backend.clone(), governor.clone());
            async move { login(&r, b, &g, ip(1), Duration::from_secs(5), None).await }
        });
        until("it waits", || r.counts().waiters == 1).await;
        let hog = governor.try_reserve(cost).unwrap();
        drop(held);
        assert_eq!(
            waiting.await.unwrap(),
            Err("BACKPRESSURE authentication memory busy")
        );
        assert!(
            !backend.entered.load(Ordering::Acquire),
            "password work started without its memory"
        );
        assert_eq!((r.counts().free, governor.reserved_bytes()), (1, cost));
        drop(hog);
    }

    /// Credentials past the declared bound are refused before anything is
    /// reserved or queued.
    #[tokio::test]
    async fn credentials_past_the_bound_are_refused_first() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        backend.released.store(true, Ordering::Release);
        let user = "u".repeat(MAX_CREDENTIAL_BYTES);
        let wait_until = tokio::time::Instant::now() + Duration::from_secs(1);
        let result = queued(
            r.clone(),
            backend.clone(),
            governor.clone(),
            user,
            vec![b'p'],
            ip(1),
            wait_until,
            None,
            None,
        )
        .await;
        assert_eq!(result.map(|(t, _)| t), Err("ERR credentials too long"));
        assert_eq!(
            (
                r.counts().waiters,
                r.counts().free,
                governor.reserved_bytes()
            ),
            (0, 1, 0)
        );
        let at_bound = "u".repeat(MAX_CREDENTIAL_BYTES - 1);
        assert!(
            queued(
                r.clone(),
                backend,
                governor,
                at_bound,
                vec![b'p'],
                ip(1),
                wait_until,
                None,
                None
            )
            .await
            .unwrap()
            .0
            .is_some()
        );
    }

    /// A server's shutdown: its waiting login gives up its place, nothing new
    /// is admitted, a job already running keeps its slot and memory to the end.
    #[tokio::test]
    async fn a_server_s_shutdown_admits_nothing_new_and_frees_its_waiters() {
        let (r, backend, governor) = (room(1, 4, 4), slow(), memory(256 << 20));
        let (tx, rx) = tokio::sync::watch::channel(false);
        let started = tokio::spawn({
            let (r, b, g, c) = (r.clone(), backend.clone(), governor.clone(), rx.clone());
            async move { login_closing(&r, b, &g, ip(1), Duration::from_secs(5), None, Some(c)).await }
        });
        until("the first job runs", || {
            backend.entered.load(Ordering::Acquire)
        })
        .await;
        let one = governor.reserved_bytes();
        let waiting = tokio::spawn({
            let (r, b, g, c) = (r.clone(), backend.clone(), governor.clone(), rx.clone());
            async move { login_closing(&r, b, &g, ip(2), Duration::from_secs(5), None, Some(c)).await }
        });
        until("the second waits", || r.counts().waiters == 1).await;
        tx.send(true).unwrap();
        assert_eq!(waiting.await.unwrap(), Err(SHUTTING_DOWN));
        let fresh = login_closing(
            &r,
            backend.clone(),
            &governor,
            ip(3),
            Duration::from_secs(5),
            None,
            Some(rx.clone()),
        )
        .await;
        assert_eq!(fresh, Err(SHUTTING_DOWN));
        let c = r.counts();
        assert_eq!((c.waiters, c.running), (0, 1));
        assert_eq!(
            governor.reserved_bytes(),
            one,
            "the running job lost its memory, or a refused login kept some"
        );
        backend.released.store(true, Ordering::Release);
        assert!(
            started.await.unwrap().unwrap().is_some(),
            "the running job did not finish"
        );
        until("all back", || {
            r.counts().free == 1 && governor.reserved_bytes() == 0
        })
        .await;
    }

    /// The listener's entry point runs through the process's queue, and reads
    /// its server's shutdown signal: no second admission path.
    #[tokio::test]
    async fn the_listener_s_login_runs_through_the_process_queue() {
        let (backend, governor) = (slow(), memory(256 << 20));
        let job = tokio::spawn(super::verify(
            backend.clone(),
            governor.clone(),
            "u".into(),
            vec![],
            ip(1),
            None,
        ));
        until("the job runs", || backend.entered.load(Ordering::Acquire)).await;
        // Other tests' logins can only add to these, never hide this one.
        let process = passwords(PasswordSettings::default()).unwrap().queue;
        assert!(
            process.counts().running >= 1,
            "the login did not take a slot of the process queue"
        );
        backend.released.store(true, Ordering::Release);
        assert!(job.await.unwrap().unwrap().0.is_some());
        let (_tx, closed) = tokio::sync::watch::channel(true);
        let refused = under_server(
            closed,
            None,
            super::verify(slow(), governor.clone(), "u".into(), vec![], ip(1), None),
        )
        .await;
        assert_eq!(refused.map(|(t, _)| t), Err(SHUTTING_DOWN));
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
        let job = tokio::spawn(check(backend.clone(), governor.clone(), "u".into(), vec![]));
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
