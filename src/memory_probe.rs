//! Sample the isolated context test on a GB10, keeping host and GPU measurements separate.

use anyhow::{Context, Result, ensure};
use std::{
    fs, process,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

struct Sample {
    process_mib: Option<u64>,
    available_kib: u64,
    swap_free_kib: u64,
}

impl Sample {
    fn parse(host: &str, gpu: &str, pid: u32) -> Result<Self> {
        let kib = |key| -> Result<u64> {
            let value = host
                .lines()
                .find_map(|line| line.strip_prefix(key))
                .context("missing memory reading")?;
            Ok(value
                .trim()
                .strip_suffix(" kB")
                .context("unexpected memory unit")?
                .parse()?)
        };
        let mut process_mib = None;
        for line in gpu.lines().filter(|l| !l.is_empty()) {
            let (id, used) = line.split_once(',').context("invalid GPU process row")?;
            if id.trim().parse::<u32>()? == pid {
                ensure!(
                    process_mib.is_none(),
                    "multiple GPU entries for benchmark PID"
                );
                let mib = used.trim().parse::<u64>()?;
                ensure!(mib > 0, "missing process memory");
                process_mib = Some(mib);
            }
        }
        Ok(Self {
            process_mib,
            available_kib: kib("MemAvailable:")?,
            swap_free_kib: kib("SwapFree:")?,
        })
    }

    fn read() -> Result<Self> {
        let result = process::Command::new("timeout")
            .args([
                "5",
                "nvidia-smi",
                "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ])
            .output()?;
        ensure!(result.status.success(), "GPU memory sample failed");
        Self::parse(
            &fs::read_to_string("/proc/meminfo")?,
            std::str::from_utf8(&result.stdout)?,
            process::id(),
        )
    }
}

#[derive(Default)]
struct Peak {
    samples: u64,
    gpu_samples: u64,
    process_mib: u64,
    available_kib: u64,
    swap_free_kib: u64,
}

impl Peak {
    fn add(&mut self, sample: Sample) {
        if self.samples == 0 {
            self.available_kib = sample.available_kib;
            self.swap_free_kib = sample.swap_free_kib;
        }
        self.samples += 1;
        self.available_kib = self.available_kib.min(sample.available_kib);
        self.swap_free_kib = self.swap_free_kib.min(sample.swap_free_kib);
        if let Some(mib) = sample.process_mib {
            self.gpu_samples += 1;
            self.process_mib = self.process_mib.max(mib);
        }
    }

    fn validate(&self, phase: &str) -> Result<()> {
        ensure!(self.gpu_samples > 0, "no GPU evidence in {phase}");
        ensure!(
            phase == "load" || self.samples == self.gpu_samples,
            "missing GPU process in {phase}"
        );
        Ok(())
    }
}

// Keep CUDA work on the calling thread: the engine uses per-thread streams.
// The final sample observes live allocations even for a short prefix copy.
pub fn measure<T>(phase: &str, work: impl FnOnce() -> Result<T>) -> Result<T> {
    thread::scope(|scope| {
        let (stop, done) = mpsc::channel::<()>();
        let reader = scope.spawn(move || -> Result<Peak> {
            let mut peak = Peak::default();
            loop {
                peak.add(Sample::read()?);
                if !matches!(
                    done.recv_timeout(Duration::from_millis(250)),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    peak.add(Sample::read()?);
                    return Ok(peak);
                }
            }
        });
        let start = Instant::now();
        let result = work();
        let elapsed = start.elapsed().as_secs_f64();
        drop(stop);
        let peak = reader.join().expect("memory probe panicked");
        let value = result?;
        let peak = peak?;
        peak.validate(phase)?;
        eprintln!(
            "memory {}",
            serde_json::json!({
                "phase":phase, "elapsed_s":elapsed, "context":crate::CONTEXT, "pid":process::id(),
                "peak_process_mib":peak.process_mib, "min_available_kib":peak.available_kib,
                "min_swap_free_kib":peak.swap_free_kib, "samples":peak.samples, "gpu_samples":peak.gpu_samples
            })
        );
        Ok(value)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attribute_only_the_test_process() {
        let host = "MemTotal: 128000000 kB\nMemAvailable: 60000000 kB\nSwapFree: 5000000 kB\n";
        let sample = Sample::parse(host, "11, 90000\n23, 65432\n", 23).unwrap();
        assert_eq!(sample.process_mib, Some(65432));
        assert_eq!(sample.available_kib, 60000000);
        assert_eq!(sample.swap_free_kib, 5000000);
        assert_eq!(
            Sample::parse(host, "11, 90000\n", 23).unwrap().process_mib,
            None
        );
        assert!(Sample::parse(host, "23, N/A\n", 23).is_err());
        assert!(Sample::parse(host, "23, 500\n23, 500\n", 23).is_err());
        assert!(Sample::parse("MemAvailable: 1 kB\n", "23, 120\n", 23).is_err());
    }

    #[test]
    fn keep_transient_peak_and_require_gpu_evidence() {
        let mut stats = Peak::default();
        for (mib, available, swap) in [(None, 100, 8), (Some(80), 21, 7), (Some(70), 30, 5)] {
            stats.add(Sample {
                process_mib: mib,
                available_kib: available,
                swap_free_kib: swap,
            });
        }
        assert_eq!(stats.samples, 3);
        assert_eq!(stats.gpu_samples, 2);
        assert_eq!(stats.process_mib, 80);
        assert_eq!(stats.available_kib, 21);
        assert_eq!(stats.swap_free_kib, 5);
        assert!(stats.validate("load").is_ok());
        assert!(stats.validate("decode").is_err());
        assert!(Peak::default().validate("load").is_err());
    }
}
