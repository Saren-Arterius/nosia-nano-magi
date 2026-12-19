//! Process signals only set an atomic flag. The listener owns the deadline,
//! and weak socket references let it interrupt stalled readers and writers.
use anyhow::{Context, Result, ensure};
use std::{
    io,
    net::{Shutdown, TcpListener, TcpStream},
    os::fd::AsRawFd,
    sync::{
        Arc, Weak,
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc::{SyncSender, TrySendError},
    },
    time::{Duration, Instant},
};

static REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn request(_: libc::c_int) {
    REQUESTED.store(true, Ordering::Release);
}

fn deadline(setting: Option<&str>) -> Result<Duration> {
    let seconds = setting
        .unwrap_or("30")
        .parse::<u64>()
        .context("invalid NANO_DRAIN_SECONDS")?;
    ensure!(
        seconds <= 600,
        "NANO_DRAIN_SECONDS must be between 0 and 600"
    );
    Ok(Duration::from_secs(seconds))
}

pub fn install() -> Result<Duration> {
    let setting = std::env::var("NANO_DRAIN_SECONDS");
    let grace = match setting {
        Ok(ref s) => deadline(Some(s))?,
        Err(std::env::VarError::NotPresent) => deadline(None)?,
        Err(e) => return Err(e.into()),
    };
    // Linux/ARM64: no allocation, locks or C library calls in the handler.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = request as *const () as libc::sighandler_t;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        for signal in [libc::SIGINT, libc::SIGTERM] {
            if libc::sigaction(signal, &action, std::ptr::null_mut()) != 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
    }
    Ok(grace)
}

#[derive(Default, Clone)]
pub struct Drain(Arc<AtomicU8>);

impl Drain {
    pub fn active(&self) -> bool {
        self.0.load(Ordering::Acquire) > 0
    }
    pub fn expired(&self) -> bool {
        self.0.load(Ordering::Acquire) == 2
    }
    pub fn begin(&self) {
        self.0.fetch_max(1, Ordering::Release);
    }
    pub fn listen(
        &self,
        listener: TcpListener,
        connections: SyncSender<Arc<TcpStream>>,
        grace: Duration,
    ) -> Result<()> {
        accept(listener, connections, self, &REQUESTED, grace)
    }
}

fn accept(
    listener: TcpListener,
    connections: SyncSender<Arc<TcpStream>>,
    drain: &Drain,
    requested: &AtomicBool,
    grace: Duration,
) -> Result<()> {
    listener.set_nonblocking(true)?;
    let mut sockets: Vec<Weak<TcpStream>> = Vec::new();
    let mut end = None;
    let mut waiting = None;
    let mut fd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        sockets.retain(|s| s.strong_count() != 0);
        if requested.load(Ordering::Acquire) && end.is_none() {
            drain.begin();
            end = Some(Instant::now() + grace);
        }
        if let Some(deadline) = end {
            if sockets.is_empty() {
                return Ok(());
            }
            if Instant::now() >= deadline {
                drain.0.store(2, Ordering::Release);
                for socket in sockets.iter().filter_map(Weak::upgrade) {
                    let _ = socket.shutdown(Shutdown::Both);
                }
                return Ok(());
            }
        }
        if let Some(socket) = waiting.take() {
            match connections.try_send(socket) {
                Ok(()) => {}
                Err(TrySendError::Full(socket)) => {
                    waiting = Some(socket);
                    std::thread::park_timeout(Duration::from_millis(5));
                }
                Err(TrySendError::Disconnected(_)) => anyhow::bail!("HTTP workers stopped"),
            }
            continue;
        }
        // The listener remains open for readiness and authenticated metrics
        // during drain. Waking periodically also handles a completely idle API.
        // SAFETY: fd is live for this call and contains one initialized pollfd.
        match unsafe { libc::poll(&mut fd, 1, 50) } {
            0 => continue,
            -1 => {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err.into());
            }
            _ => {}
        }
        match listener.accept() {
            Ok((socket, _)) => {
                let socket = Arc::new(socket);
                sockets.push(Arc::downgrade(&socket));
                waiting = Some(socket);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::ConnectionAborted
                ) => {}
            Err(e) => return Err(e.into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Read, net::Ipv4Addr, sync::mpsc::sync_channel};

    #[test]
    fn shutdown_rejects_bad_deadlines() {
        assert_eq!(deadline(None).unwrap(), Duration::from_secs(30));
        for invalid in ["-1", "601", "1.5", ""] {
            assert!(deadline(Some(invalid)).is_err());
        }
    }

    #[test]
    fn slow_readers_are_closed_at_deadline() -> Result<()> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let address = listener.local_addr()?;
        let (tx, rx) = sync_channel(2);
        let drain = Drain::default();
        let marker = AtomicBool::new(false);
        std::thread::scope(|s| -> Result<()> {
            let worker =
                s.spawn(|| accept(listener, tx, &drain, &marker, Duration::from_millis(100)));
            let mut socket = TcpStream::connect(address)?;
            socket.set_read_timeout(Some(Duration::from_secs(2)))?;
            let pending = rx.recv_timeout(Duration::from_secs(2))?;
            assert!(!drain.active());
            marker.store(true, Ordering::Release);
            assert_eq!(socket.read(&mut [0])?, 0);
            worker.join().unwrap()?;
            assert!(drain.active() && drain.expired());
            drop(pending);
            assert!(TcpStream::connect(address).is_err());
            Ok(())
        })
    }

    #[test]
    fn drain_finishes_an_accepted_stream_without_waiting_for_timeout() -> Result<()> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let address = listener.local_addr()?;
        let (tx, rx) = sync_channel(1);
        let drain = Drain::default();
        let marker = AtomicBool::new(false);
        std::thread::scope(|s| -> Result<()> {
            let worker = s.spawn(|| accept(listener, tx, &drain, &marker, Duration::from_secs(10)));
            let mut socket = TcpStream::connect(address)?;
            let active = rx.recv_timeout(Duration::from_secs(2))?;
            marker.store(true, Ordering::Release);
            let start = Instant::now();
            let probe = TcpStream::connect(address)?;
            let accepted = rx.recv_timeout(Duration::from_secs(2))?;
            assert!(drain.active());
            drop(accepted);
            drop(probe);
            use std::io::Write;
            (&*active).write_all(b"done")?;
            drop(active);
            let mut bytes = Vec::new();
            socket.read_to_end(&mut bytes)?;
            assert_eq!(bytes, b"done");
            worker.join().unwrap()?;
            assert!(!drain.expired() && start.elapsed() < Duration::from_secs(3));
            Ok(())
        })
    }
}
