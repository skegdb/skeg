// Copyright 2026 skeg contributors
// SPDX-License-Identifier: Apache-2.0

//! A child process run to its end within one deadline: the run and the
//! collection of its output both, its whole process group killed, the
//! child reaped and the group confirmed gone however the caller ends. The same runner as
//! `config_listeners.rs`'s, for test files that cannot reach that one.

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// The child leads a process group of its own, so it and whatever it
/// started can be ended together.
pub fn in_own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

/// Kill the process group `pid` leads.
pub fn kill_group(pid: u32) {
    // SAFETY: killpg sends a signal to a group id; no memory is touched.
    #[allow(unsafe_code)]
    unsafe {
        libc::killpg(pid as libc::pid_t, libc::SIGKILL);
    }
}

/// Whether any process of the group `pid` led is still alive. Only ESRCH
/// counts as gone: a member signal 0 may not reach (EPERM) is still a member.
#[must_use]
pub fn group_alive(pid: u32) -> bool {
    // SAFETY: signal 0 only checks that the group exists.
    #[allow(unsafe_code)]
    let r = unsafe { libc::killpg(pid as libc::pid_t, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

/// How long a killed group has to be gone: orphaned members are reaped by
/// init, not by the test.
pub const DRAIN: Duration = Duration::from_secs(5);

/// Whether the group `pid` led is gone within `limit`.
#[must_use]
pub fn group_gone_within(pid: u32, limit: Duration) -> bool {
    let deadline = Instant::now() + limit;
    loop {
        if !group_alive(pid) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Stop the whole test process unless the group `pid` led is `gone`. A
/// panic would not do: the test harness catches it and runs the next test
/// beside whatever is still alive.
pub fn gone_or_abort(pid: u32, gone: bool) {
    if !gone {
        eprintln!(
            "process group {pid} still alive {DRAIN:?} after SIGKILL: stopping the test process"
        );
        std::process::abort();
    }
}

/// A child killed with its group and reaped however the test ends.
struct Guard(Option<Child>);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let pid = c.id();
            kill_group(pid);
            let _ = c.kill();
            let _ = c.wait();
            gone_or_abort(pid, group_gone_within(pid, DRAIN));
        }
    }
}

fn drain(
    r: impl Read + Send + 'static,
    which: usize,
    tx: std::sync::mpsc::Sender<(usize, String)>,
) {
    std::thread::spawn(move || {
        let mut out = String::new();
        let _ = std::io::BufReader::new(r).read_to_string(&mut out);
        let _ = tx.send((which, out));
    });
}

/// `command`, in a group of its own, to its end and both its pipes to
/// theirs within `limit` in all: its exit code, stdout, stderr and the
/// group id. However it ends, the group is killed, the child reaped and the
/// group confirmed gone within [`DRAIN`], or the test process aborts. Past the limit
/// this panics with `group <id>:` first.
pub fn run_within(mut command: Command, limit: Duration) -> (i32, String, String, u32) {
    in_own_group(&mut command);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let deadline = Instant::now() + limit;
    let mut guard = Guard(Some(command.spawn().expect("spawn the child")));
    let child = guard.0.as_mut().expect("a live guard");
    let pid = child.id();
    let (tx, rx) = std::sync::mpsc::channel();
    drain(child.stdout.take().expect("piped stdout"), 0, tx.clone());
    drain(child.stderr.take().expect("piped stderr"), 1, tx);
    let status = loop {
        if let Some(status) = guard
            .0
            .as_mut()
            .expect("a live guard")
            .try_wait()
            .expect("try_wait")
        {
            break status;
        }
        assert!(
            Instant::now() < deadline,
            "group {pid}: the child still running after {limit:?}"
        );
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut outputs = [String::new(), String::new()];
    for _ in 0..2 {
        let (which, text) = rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap_or_else(|_| panic!("group {pid}: the child's output still open after {limit:?}: something it started holds the pipe"));
        outputs[which] = text;
    }
    // What the child started and left behind goes with it.
    drop(guard);
    let [out, err] = outputs;
    (status.code().unwrap_or(-1), out, err, pid)
}
