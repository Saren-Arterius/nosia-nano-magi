//! All slot transitions and engine calls happen on the thread that loaded the GPU.
use crate::{
    chat::EOS,
    engine::{Engine, SLOTS, VERIFY},
};
use anyhow::{Result, anyhow, ensure};
use std::{
    cmp::Reverse,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, SyncSender, sync_channel},
    },
};

const BLOCK: usize = 2048;
// Mirrors prefill_span in cuda/prefill.cuh. Preserve the final aligned
// checkpoint even when a short suffix follows a pair of full windows.
pub(crate) fn prefill_end(start: usize, length: usize) -> usize {
    if start > 0 && length - start >= 2 * BLOCK {
        start + 2 * BLOCK
    } else {
        (start + BLOCK).min(length)
    }
}
// Paired verification can emit two tokens per slot. Admit waiting prompts
// sooner while allowing every running stream to make progress between blocks.
const DECODE_STEPS: usize = 2;
const OUTPUT_CAPACITY: usize = 64;

pub struct Prompt {
    pub ids: Arc<[u32]>,
    pub cache_salt: Option<String>,
}

impl Prompt {
    fn hit(&self, next: &Request) -> usize {
        if next.score || self.cache_salt != next.prompt.cache_salt {
            return 0;
        }
        if self.ids == next.prompt.ids {
            return self.ids.len();
        }
        // Only the *last* complete block has a snapshot, even if an earlier
        // block would have matched. A partial final block cannot be extended.
        let boundary = self.ids.len() / BLOCK * BLOCK;
        if next.prompt.ids.starts_with(&self.ids[..boundary]) {
            boundary
        } else {
            0
        }
    }
}

pub struct Request {
    pub prompt: Prompt,
    pub min_tokens: usize,
    pub limit: usize,
    pub score: bool,
}

pub struct Chunk {
    pub ids: Vec<u32>,
    pub cached_tokens: usize,
    pub scores: Vec<f32>,
    pub finished: bool,
}

pub struct Output {
    pub rx: Receiver<Result<Chunk>>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for Output {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

pub struct Job {
    request: Request,
    tx: SyncSender<Result<Chunk>>,
    cancelled: Arc<AtomicBool>,
}

impl Job {
    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

#[derive(Clone)]
pub struct Queue(SyncSender<Job>);

pub fn queue() -> (Queue, Receiver<Job>) {
    let (tx, rx) = sync_channel(SLOTS);
    (Queue(tx), rx)
}

impl Queue {
    pub fn submit(&self, request: Request) -> Result<Output> {
        let (tx, rx) = sync_channel(OUTPUT_CAPACITY);
        let cancelled = Arc::new(AtomicBool::new(false));
        let job = Job {
            request,
            tx,
            cancelled: cancelled.clone(),
        };
        self.0
            .try_send(job)
            .map_err(|_| anyhow!("generation queue unavailable"))?;
        Ok(Output { rx, cancelled })
    }
}

struct Active {
    job: Job,
    cached: usize,
    start: usize,
    scores: Vec<f32>,
    generated: usize,
    last: Option<u32>,
}

impl Active {
    fn resume(&self) -> bool {
        self.cached > 0 && self.start == self.cached
    }

    fn remaining(&self) -> usize {
        self.job.request.limit - self.generated
    }

    // Never block the GPU behind a slow or disconnected HTTP writer.
    fn emit(&mut self, mut ids: Vec<u32>) -> bool {
        let mut finished = false;
        for (i, &id) in ids.iter().enumerate() {
            self.generated += 1;
            self.last = Some(id);
            if self.remaining() == 0 || (id == EOS && self.generated >= self.job.request.min_tokens)
            {
                ids.truncate(i + 1);
                finished = true;
                break;
            }
        }
        let chunk = Chunk {
            ids,
            cached_tokens: self.cached,
            scores: std::mem::take(&mut self.scores),
            finished,
        };
        self.job.tx.try_send(Ok(chunk)).is_err() || finished
    }
}

trait Model {
    fn prefill(&mut self, slot: usize, active: &mut Active) -> Result<Option<u32>>;
    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<Vec<Vec<u32>>>;
}

impl Model for Engine {
    fn prefill(&mut self, slot: usize, active: &mut Active) -> Result<Option<u32>> {
        let req = &active.job.request;
        self.prefill_part(
            slot,
            &req.prompt.ids,
            req.min_tokens,
            active.start,
            active.resume(),
            &mut active.scores,
        )
    }

    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        self.decode_batch(slots, tokens, remaining)
    }
}

#[derive(Default)]
struct Slot {
    cache: Option<Prompt>,
    last_used: u64,
    active: Option<Active>,
}

#[derive(Default)]
struct Scheduler {
    slots: [Slot; SLOTS],
    clock: u64,
    pending: Vec<Job>,
    short_burst: usize,
    decode_due: usize,
}

pub fn run(engine: &mut Engine, incoming: Receiver<Job>) {
    let mut scheduler = Scheduler::default();
    while scheduler.step(engine, &incoming) {}
}

impl Scheduler {
    fn choose(&self, request: &Request) -> Option<(usize, usize)> {
        self.slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .map(|(i, s)| (i, s.cache.as_ref().map_or(0, |p| p.hit(request))))
            .min_by_key(|&(i, hit)| (Reverse(hit), self.slots[i].last_used))
    }

    fn admit_shortest(&mut self) -> Option<usize> {
        let mut shortest = None;
        let mut best = BLOCK + 1;
        for (index, job) in self.pending.iter().enumerate() {
            let (slot, hit) = self.choose(&job.request)?;
            let cost = job.request.prompt.ids.len() - hit;
            if cost < best {
                best = cost;
                shortest = Some((index, slot, hit));
                if cost == 0 {
                    break;
                }
            }
        }
        let (index, slot, hit) = shortest?;
        self.admit(index, slot, hit);
        Some(slot)
    }

    fn admit(&mut self, index: usize, slot: usize, cached: usize) {
        let job = self.pending.remove(index);
        let scores = if job.request.score {
            vec![0.0; job.request.prompt.ids.len()]
        } else {
            Vec::new()
        };
        self.slots[slot].cache = None;
        self.slots[slot].active = Some(Active {
            job,
            cached,
            start: cached,
            scores,
            generated: 0,
            last: None,
        });
    }

    fn release(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        let a = s.active.take().unwrap();
        // The first generated token proves prefill has completed. Do not
        // publish a partial snapshot, even when resuming an existing prompt.
        s.cache = a.last.map(|_| a.job.request.prompt);
        self.clock += 1;
        s.last_used = self.clock;
    }

    fn fail(&mut self, slot: usize, error: &anyhow::Error) {
        let a = self.slots[slot].active.as_ref().unwrap();
        let _ = a.job.tx.try_send(Err(anyhow!("{error:#}")));
        self.release(slot);
    }

    fn prefill(&mut self, model: &mut impl Model, slot: usize) {
        let a = self.slots[slot].active.as_mut().unwrap();
        let end = prefill_end(a.start, a.job.request.prompt.ids.len());
        let result = model.prefill(slot, a).and_then(|first| {
            ensure!(
                first.is_some() == (end == a.job.request.prompt.ids.len()),
                "inconsistent prefill progress"
            );
            if first.is_some() {
                ensure!(
                    a.scores.iter().all(|s| s.is_finite() && *s <= 0.00001),
                    "invalid prompt log probability"
                );
            }
            Ok(first)
        });
        match result {
            Ok(None) => a.start = end,
            Ok(Some(id)) => {
                if a.job.cancelled() || a.emit(vec![id]) {
                    self.release(slot);
                }
            }
            Err(error) => self.fail(slot, &error),
        }
    }

    fn decode(&mut self, model: &mut impl Model) {
        let mut slots = Vec::with_capacity(SLOTS);
        let mut tokens = Vec::with_capacity(SLOTS);
        let mut remaining = Vec::with_capacity(SLOTS);
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(a) = &s.active
                && let Some(id) = a.last
            {
                slots.push(i);
                tokens.push(id);
                remaining.push(a.remaining());
            }
        }
        let result = model.decode(&slots, &tokens, &remaining).and_then(|batch| {
            ensure!(batch.len() == slots.len(), "wrong decode batch size");
            Ok(batch)
        });
        match result {
            Err(error) => {
                for slot in slots {
                    self.fail(slot, &error);
                }
            }
            Ok(batch) => {
                for (slot, ids) in slots.into_iter().zip(batch) {
                    let a = self.slots[slot].active.as_mut().unwrap();
                    if ids.is_empty() || ids.len() > a.remaining().min(VERIFY) {
                        self.fail(slot, &anyhow!("wrong decode token count"));
                    } else if a.job.cancelled() || a.emit(ids) {
                        self.release(slot);
                    }
                }
            }
        }
    }

    // One engine call per step. Only one long prefill is in progress, so a
    // backlog of long prompts cannot reserve all idle slots ahead of arrivals.
    fn step(&mut self, model: &mut impl Model, incoming: &Receiver<Job>) -> bool {
        let mut partial = None;
        let mut decoding = false;
        for i in 0..SLOTS {
            if let Some(a) = &self.slots[i].active {
                if a.job.cancelled() {
                    self.release(i);
                } else if a.last.is_some() {
                    decoding = true;
                } else {
                    partial = Some(i);
                }
            }
        }
        self.pending.retain(|job| !job.cancelled());
        if !decoding && partial.is_none() && self.pending.is_empty() {
            let Ok(job) = incoming.recv() else {
                return false;
            };
            self.pending.push(job);
            self.short_burst = 0;
            self.decode_due = 0;
        }
        self.pending
            .extend(incoming.try_iter().take(SLOTS - self.pending.len()));
        self.pending.retain(|job| !job.cancelled());

        // Short prompts (including cache hits) can join the next decode batch
        // immediately. Cap overtaking to give the oldest long prompt a turn.
        if self.short_burst < SLOTS
            && let Some(slot) = self.admit_shortest()
        {
            self.short_burst += 1;
            self.decode_due = self.decode_due.max(1);
            self.prefill(model, slot);
            return true;
        }
        if !decoding || self.decode_due == 0 {
            if partial.is_none()
                && let Some(job) = self.pending.first()
                && let Some((slot, hit)) = self.choose(&job.request)
            {
                self.admit(0, slot, hit);
                partial = Some(slot);
            }
            if let Some(slot) = partial {
                self.short_burst = 0;
                self.decode_due = DECODE_STEPS;
                self.prefill(model, slot);
                return true;
            }
        }
        if decoding {
            self.decode_due = self.decode_due.saturating_sub(1);
            self.decode(model);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt(ids: Vec<u32>, salt: Option<&str>) -> Prompt {
        Prompt {
            ids: ids.into(),
            cache_salt: salt.map(str::to_owned),
        }
    }

    fn request(id: u32, len: usize, limit: usize) -> Request {
        Request {
            prompt: prompt(vec![id; len], None),
            min_tokens: 0,
            limit,
            score: false,
        }
    }

    #[derive(Default)]
    struct Mock {
        prefills: Vec<(usize, usize, bool, usize)>,
        batches: Vec<Vec<usize>>,
        fail_prefill: bool,
        fail_decode: bool,
    }

    impl Model for Mock {
        fn prefill(&mut self, slot: usize, a: &mut Active) -> Result<Option<u32>> {
            self.prefills
                .push((slot, a.start, a.resume(), a.scores.len()));
            ensure!(!self.fail_prefill, "prefill failed");
            let ids = &a.job.request.prompt.ids;
            Ok((prefill_end(a.start, ids.len()) == ids.len()).then_some(ids[0]))
        }

        fn decode(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            remaining: &[usize],
        ) -> Result<Vec<Vec<u32>>> {
            self.batches.push(slots.to_vec());
            ensure!(!self.fail_decode, "decode failed");
            Ok(tokens
                .iter()
                .zip(remaining)
                .map(|(&id, &n)| vec![id; n.min(VERIFY)])
                .collect())
        }
    }

    #[test]
    fn group_adjacent_windows_without_losing_the_last_checkpoint() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(17, BLOCK * 6 + 43, 1)).unwrap();
        for _ in 0..5 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(
            model
                .prefills
                .iter()
                .map(|p| p.1 / BLOCK)
                .collect::<Vec<_>>(),
            [0, 1, 3, 5, 6]
        );
        assert!(output.rx.try_recv().unwrap().unwrap().finished);
        let again = queue.submit(request(17, BLOCK * 6, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(
            again.rx.try_recv().unwrap().unwrap().cached_tokens,
            BLOCK * 6
        );
    }

    #[test]
    fn singleton_accepts_a_full_verification_step() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(7, 8, 1 + VERIFY)).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert_eq!(output.rx.try_recv().unwrap().unwrap().ids, vec![7]);
        let chunk = output.rx.try_recv().unwrap().unwrap();
        assert!(chunk.finished);
        assert_eq!(chunk.ids, vec![7; VERIFY]);
    }

    #[test]
    fn only_exact_or_last_complete_block_with_identical_salt() {
        let old = prompt(vec![7; BLOCK * 2 + 5], Some(""));
        let mut next = request(7, BLOCK * 2 + 5, 1);
        assert_eq!(old.hit(&next), 0);
        next.prompt.cache_salt = Some(" ".into());
        assert_eq!(old.hit(&next), 0);
        next.prompt.cache_salt = Some("".into());
        next.min_tokens = 1;
        assert_eq!(old.hit(&next), next.prompt.ids.len());
        next.score = true;
        assert_eq!(old.hit(&next), 0);
        next.score = false;
        for (len, expected) in [
            (BLOCK * 3, BLOCK * 2),
            (BLOCK * 2, BLOCK * 2),
            (BLOCK * 2 - 1, 0),
            (BLOCK, 0),
        ] {
            next.prompt = prompt(vec![7; len], Some(""));
            assert_eq!(old.hit(&next), expected);
        }
        let mut ids = old.ids.to_vec();
        ids[BLOCK * 2] = 8;
        next.prompt = prompt(ids.clone(), Some(""));
        assert_eq!(old.hit(&next), BLOCK * 2);
        ids[BLOCK * 2 - 1] = 8;
        next.prompt = prompt(ids, Some(""));
        assert_eq!(old.hit(&next), 0);
        assert_eq!(prompt(vec![7; 15], None).hit(&request(7, 16, 1)), 0);
    }

    #[test]
    fn longest_idle_hit_then_lru_and_no_sharing_with_active_slots() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        for i in 0..SLOTS {
            let len = if i < 2 { BLOCK * (i + 1) } else { 1 };
            let id = if i < 2 { 7 } else { 20 + i as u32 };
            let output = queue.submit(request(id, len, 1)).unwrap();
            scheduler.step(&mut model, &rx);
            assert!(output.rx.try_recv().unwrap().unwrap().finished);
        }
        // The second prompt extended the first in place. Fill the remaining
        // slot with a shorter matching prefix.
        let short = queue.submit(request(7, BLOCK, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(short.rx.try_recv().unwrap().unwrap().cached_tokens, 0);
        let longer = queue.submit(request(7, BLOCK * 2 + 1, 32)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(
            longer.rx.try_recv().unwrap().unwrap().cached_tokens,
            BLOCK * 2
        );
        assert_eq!(
            scheduler.choose(&request(7, BLOCK * 2 + 1, 1)),
            Some((SLOTS - 1, BLOCK))
        );
        assert_eq!(scheduler.choose(&request(90, 2, 1)), Some((1, 0)));
        drop(longer);
        let miss = queue.submit(request(90, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert!(miss.rx.try_recv().unwrap().is_ok());
        assert_eq!(model.prefills.last().unwrap().0, 1);
        assert_eq!(scheduler.choose(&request(22, 1, 1)).unwrap().1, 0);
    }

    #[test]
    fn resumes_once_reports_actual_hit_and_never_resumes_scores() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        for (len, score, cached, calls) in [
            (BLOCK + 2, false, 0, 2),
            (BLOCK * 3, false, BLOCK, 1),
            (BLOCK * 3, false, BLOCK * 3, 1),
            (BLOCK * 3, true, 0, 2),
        ] {
            let mut req = request(9, len, 1);
            req.score = score;
            let output = queue.submit(req).unwrap();
            for _ in 0..calls {
                scheduler.step(&mut model, &rx);
            }
            let chunk = output.rx.try_recv().unwrap().unwrap();
            assert!(chunk.finished);
            assert_eq!(chunk.cached_tokens, cached);
            assert_eq!(chunk.scores.len(), if score { len } else { 0 });
        }
        assert_eq!(
            &model.prefills[..4],
            &[
                (0, 0, false, 0),
                (0, BLOCK, false, 0),
                (0, BLOCK, true, 0),
                (0, BLOCK * 3, true, 0)
            ]
        );
        assert_eq!(model.prefills[4], (1, 0, false, BLOCK * 3));
    }

    #[test]
    fn all_ready_slots_decode_together_and_refill_before_next_decode() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let outputs: Vec<_> = (0..SLOTS)
            .map(|i| {
                queue
                    .submit(request(10 + i as u32, 1, if i == 0 { 3 } else { 9 }))
                    .unwrap()
            })
            .collect();
        for _ in 0..=SLOTS {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.batches, vec![(0..SLOTS).collect::<Vec<_>>()]);
        let extra = queue.submit(request(50, 2, 5)).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert_eq!(model.batches[1], model.batches[0]);
        for (i, output) in outputs.iter().enumerate() {
            let ids: Vec<_> = output.rx.try_iter().flat_map(|x| x.unwrap().ids).collect();
            assert_eq!(ids, vec![10 + i as u32; if i == 0 { 3 } else { 9 }]);
        }
        assert_eq!(
            extra
                .rx
                .try_iter()
                .map(|x| x.unwrap().ids.len())
                .sum::<usize>(),
            5
        );
    }

    #[test]
    fn admit_the_next_long_block_after_two_speculative_steps() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _short = queue.submit(request(8, 3, 64)).unwrap();
        let _long = queue.submit(request(7, BLOCK * 3, 1)).unwrap();
        // First prompt, initial decode, first block of the second prompt.
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.prefills.len(), 2);
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.prefills.len(), 3);
        assert_eq!(model.batches.len(), 3);
    }

    #[test]
    fn short_arrival_overtakes_long_prefill_while_decodes_progress() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let long = queue.submit(request(7, BLOCK * 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        let short = queue.submit(request(8, 3, 64)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(short.rx.try_recv().unwrap().unwrap().ids, [8]);
        for _ in 0..DECODE_STEPS {
            scheduler.step(&mut model, &rx);
        }
        assert!(model.batches.len() >= 2 && model.batches.iter().all(|b| b == &[1]));
        assert!(long.rx.try_recv().is_err());
        scheduler.step(&mut model, &rx);
        assert_eq!(long.rx.try_recv().unwrap().unwrap().ids, [7]);
    }

    #[test]
    fn cancellations_drop_queued_and_partial_work_but_keep_completed_prompts() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        drop(queue.submit(request(8, 1, 1)).unwrap());
        let partial = queue.submit(request(7, BLOCK + 1, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        drop(partial);
        let ready = queue.submit(request(9, 2, 32)).unwrap();
        scheduler.step(&mut model, &rx);
        drop(ready);
        let after = queue.submit(request(9, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(after.rx.try_recv().unwrap().unwrap().cached_tokens, 2);
        assert_eq!(scheduler.choose(&request(7, BLOCK + 1, 1)).unwrap().1, 0);
        assert_eq!(model.prefills.len(), 3);
        assert!(model.batches.is_empty());
    }

    #[test]
    fn engine_errors_release_slots_and_reach_each_affected_client() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let bad = queue.submit(request(7, 1, 1)).unwrap();
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        assert!(bad.rx.try_recv().unwrap().is_err());
        assert_eq!(scheduler.choose(&request(7, 1, 1)).unwrap().1, 0);
        model.fail_prefill = false;
        let a = queue.submit(request(8, 2, 32)).unwrap();
        let b = queue.submit(request(9, 2, 32)).unwrap();
        model.fail_decode = true;
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        for output in [a, b] {
            assert!(output.rx.try_recv().unwrap().is_ok());
            assert!(output.rx.try_recv().unwrap().is_err());
        }
        assert!(scheduler.slots.iter().all(|slot| slot.active.is_none()));
    }

    #[test]
    fn one_block_prompts_can_form_a_batch_before_singleton_decode_finishes() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _a = queue.submit(request(17, BLOCK, 5)).unwrap();
        let _b = queue.submit(request(18, BLOCK - 1, 5)).unwrap();
        for _ in 0..3 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.batches, [vec![0, 1]]);
    }

    #[test]
    fn favors_short_remaining_work_without_starving_a_long_prompt() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _long = queue.submit(request(7, BLOCK * 3, 1)).unwrap();
        let _medium = queue.submit(request(8, BLOCK, 1)).unwrap();
        let first = queue.submit(request(9, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(first.rx.try_recv().unwrap().unwrap().ids, [9]);
        let mut arrivals = Vec::new();
        for _ in 0..SLOTS {
            arrivals.push(queue.submit(request(10, 1, 1)).unwrap());
            scheduler.step(&mut model, &rx);
        }
        assert!(
            scheduler
                .slots
                .iter()
                .any(|slot| { slot.active.as_ref().is_some_and(|a| a.start == BLOCK) })
        );
    }

    #[test]
    fn full_input_or_output_channels_do_not_stall_the_scheduler() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let slow = queue.submit(request(7, 1, 1024)).unwrap();
        let other: Vec<_> = (1..SLOTS)
            .map(|_| queue.submit(request(8, 1, 1)).unwrap())
            .collect();
        assert!(queue.submit(request(9, 1, 1)).is_err());
        for _ in 0..SLOTS + OUTPUT_CAPACITY {
            scheduler.step(&mut model, &rx);
        }
        assert!(scheduler.slots.iter().all(|slot| slot.active.is_none()));
        assert_eq!(slow.rx.try_iter().count(), OUTPUT_CAPACITY);
        for output in other {
            assert!(output.rx.try_recv().unwrap().unwrap().finished);
        }
    }

    #[test]
    fn eos_is_counted_and_ends_the_chunk_only_after_the_minimum() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let mut req = request(EOS, 1, 6);
        req.min_tokens = 3;
        let output = queue.submit(req).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert!(!output.rx.try_recv().unwrap().unwrap().finished);
        let last = output.rx.try_recv().unwrap().unwrap();
        assert_eq!(last.ids, [EOS, EOS]);
        assert!(last.finished);
    }
}
