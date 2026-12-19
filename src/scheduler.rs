//! All slot transitions and engine calls happen on the thread that loaded the GPU.
use crate::{
    chat::EOS,
    engine::{Checkpoints, Decoding, Engine, SLOTS, Staged, VERIFY},
    generation::{Generation, Selection, SparseDraft},
    metrics::{Metrics, Outcome, Ticket},
};
use anyhow::{Result, anyhow, ensure};
use std::{
    cmp::Reverse,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
        mpsc::{Receiver, SyncSender, TrySendError, sync_channel},
    },
    time::Instant,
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
// Joining the dense first window saves one pass over expert weights when
// the aligned part has an even number of windows. Keep scored prompts on
// their original GEMM shapes, and leave the final partial window alone.
pub(crate) fn prefill_boundary(start: usize, length: usize, join: bool, scores: bool) -> usize {
    if start == 0 && join && !scores && length >= 2 * BLOCK && (length / BLOCK).is_multiple_of(2) {
        2 * BLOCK
    } else {
        prefill_end(start, length)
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
    fn hit(&self, next: &Request, checkpoints: &Checkpoints) -> usize {
        if next.score || self.cache_salt != next.prompt.cache_salt {
            return 0;
        }
        // Check each token at most once. A partial final window is usable
        // only for an exact replay, never for a continuation.
        let mut matched = 0;
        for &end in checkpoints {
            if (end % BLOCK != 0 && end != next.prompt.ids.len())
                || next.prompt.ids.get(matched..end) != Some(&self.ids[matched..end])
            {
                break;
            }
            matched = end;
        }
        matched
    }
}

pub struct Request {
    pub prompt: Prompt,
    pub decoding: Decoding,
    pub generation: Option<Box<Generation>>,
    pub limit: usize,
    pub score: bool,
}

pub struct Chunk {
    pub ids: Vec<u32>,
    pub selection: Option<Selection>,
    pub cached_tokens: usize,
    pub scores: Vec<f32>,
    pub finished: bool,
}

const OPEN: u8 = 0;
const CANCELLED: u8 = 1;
const STOP_STRING: u8 = 2;

pub struct Output {
    pub rx: Receiver<Result<Chunk>>,
    state: Arc<AtomicU8>,
}

impl Output {
    pub fn stop(&self) {
        self.state.store(STOP_STRING, Ordering::Relaxed);
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self
            .state
            .compare_exchange(OPEN, CANCELLED, Ordering::Relaxed, Ordering::Relaxed);
    }
}

pub struct Job {
    request: Request,
    ticket: Ticket,
    tx: SyncSender<Result<Chunk>>,
    state: Arc<AtomicU8>,
}

impl Job {
    #[cfg(test)]
    pub fn replay(self, engine: &mut Engine, ids: &[u32]) -> Result<()> {
        let mut scheduler = Scheduler::new(1);
        let choice = scheduler.choose(&self.request).unwrap();
        scheduler.pending.push(self);
        scheduler.admit(0, choice);
        for &id in ids {
            engine.prefer_token(id)?;
            scheduler.deliver(engine, 0, 1, vec![EOS]);
            if scheduler.slots[0].active.is_none() {
                break;
            }
        }
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.state.load(Ordering::Relaxed) != OPEN
    }
}

#[derive(Clone)]
pub struct Queue {
    tx: SyncSender<Job>,
    pub metrics: Metrics,
}

#[cfg(test)]
pub fn queue() -> (Queue, Receiver<Job>) {
    queue_for(SLOTS)
}

pub fn queue_for(sessions: usize) -> (Queue, Receiver<Job>) {
    let (tx, rx) = sync_channel(SLOTS);
    (
        Queue {
            tx,
            metrics: Metrics::new(sessions),
        },
        rx,
    )
}

impl Queue {
    pub fn submit(&self, request: Request) -> Result<Output> {
        let (tx, rx) = sync_channel(OUTPUT_CAPACITY);
        let state = Arc::new(AtomicU8::new(OPEN));
        let job = Job {
            request,
            ticket: self.metrics.enqueue(),
            tx,
            state: state.clone(),
        };
        if let Err(error) = self.tx.try_send(job) {
            let (TrySendError::Full(mut job) | TrySendError::Disconnected(mut job)) = error;
            job.ticket.outcome = Outcome::Rejected;
            return Err(anyhow!("generation queue unavailable"));
        }
        Ok(Output { rx, state })
    }
}

struct Active {
    job: Job,
    source: usize,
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

    // On the reference path a constrained row has one target. Its mask is advanced only
    // after CUDA selects a legal token from that row.
    fn select(&mut self, model: &mut impl Model, row: usize, mut ids: Vec<u32>) -> Result<bool> {
        let selection = if let Some(state) = &mut self.job.request.generation {
            ensure!(ids.len() == 1, "unexpected speculative selection");
            let (id, info) = model.select(state, row, ids[0])?;
            ids[0] = id;
            info
        } else {
            None
        };
        Ok(self.emit(ids, selection))
    }

    // Never block the GPU behind a slow or disconnected HTTP writer.
    fn emit(&mut self, mut ids: Vec<u32>, selection: Option<Selection>) -> bool {
        let mut finished = false;
        for (i, &id) in ids.iter().enumerate() {
            self.generated += 1;
            self.last = Some(id);
            if self.remaining() == 0
                || (id == EOS && self.generated >= self.job.request.decoding.min_tokens)
            {
                ids.truncate(i + 1);
                finished = true;
                break;
            }
        }
        self.job
            .ticket
            .emit(ids.len(), self.job.request.prompt.ids.len(), self.cached);
        let chunk = Chunk {
            ids,
            selection,
            cached_tokens: self.cached,
            scores: std::mem::take(&mut self.scores),
            finished,
        };
        if self.job.tx.try_send(Ok(chunk)).is_err() {
            return true;
        }
        if finished {
            self.job.ticket.outcome = Outcome::Completed;
        }
        finished
    }
}

impl Staged {
    // The correction is a real target token. The next row was evaluated on
    // the proposed input, so it is usable only if the masked target agreed.
    fn resolve(self, mut select: impl FnMut(usize, u32) -> Result<u32>) -> Result<Vec<u32>> {
        let valid = |id: i32| -> Result<u32> {
            ensure!((0..262144).contains(&id), "invalid verifier target");
            Ok(id as u32)
        };
        let first = select(0, valid(self.first)?)?;
        let mut tokens = vec![first];
        if first != EOS && first == self.proposal {
            tokens.push(select(1, valid(self.second)?)?);
        }
        Ok(tokens)
    }
}

trait Model {
    fn stage(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        drafts: &[SparseDraft],
    ) -> Result<Vec<Staged>>;
    fn commit(&mut self, slots: &[usize], counts: &[i32]) -> Result<()>;
    fn prefill(&mut self, slot: usize, active: &mut Active, end: usize) -> Result<Option<u32>>;
    fn select(
        &mut self,
        state: &mut Generation,
        row: usize,
        original: u32,
    ) -> Result<(u32, Option<Selection>)>;
    fn checkpoints(&self, slot: usize) -> Result<Checkpoints>;
    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<(Vec<Vec<u32>>, usize)>;
}

impl Model for Engine {
    fn stage(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        drafts: &[SparseDraft],
    ) -> Result<Vec<Staged>> {
        self.stage(slots, tokens, drafts)
    }

    fn commit(&mut self, slots: &[usize], counts: &[i32]) -> Result<()> {
        self.commit_pairs(slots, counts)
    }

    fn select(
        &mut self,
        state: &mut Generation,
        row: usize,
        original: u32,
    ) -> Result<(u32, Option<Selection>)> {
        state.select(self, row, original)
    }

    fn prefill(&mut self, slot: usize, active: &mut Active, end: usize) -> Result<Option<u32>> {
        let req = &active.job.request;
        if active.resume() && active.source != slot {
            self.clone_prefix(active.source, slot, active.cached, req.prompt.ids.len())?;
        }
        self.prefill_segment(
            slot,
            &req.prompt.ids,
            req.generation
                .as_deref()
                .map_or(req.decoding, |g| g.target(req.decoding)),
            active.start..end,
            active.resume(),
            &mut active.scores,
        )
    }

    fn checkpoints(&self, slot: usize) -> Result<Checkpoints> {
        self.checkpoints(slot)
    }

    fn decode(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        remaining: &[usize],
    ) -> Result<(Vec<Vec<u32>>, usize)> {
        self.decode_measured(slots, tokens, remaining)
    }
}

#[derive(Default)]
struct Slot {
    cache: Option<Prompt>,
    checkpoints: Checkpoints,
    last_used: u64,
    active: Option<Active>,
}

impl Slot {
    fn hit(&self, request: &Request) -> usize {
        // Once the first token was emitted the prompt banks are immutable,
        // even while decode is appending K/V and updating the live state.
        self.cache
            .as_ref()
            .or_else(|| {
                let active = self.active.as_ref()?;
                active.last.map(|_| &active.job.request.prompt)
            })
            .map_or(0, |prompt| prompt.hit(request, &self.checkpoints))
    }

    fn eviction_key(&self) -> (bool, u64, u64) {
        // Give expensive prompts one extra admission of protection per
        // window. Old entries still age out, with LRU breaking ties.
        let cost = self
            .cache
            .as_ref()
            .map_or(0, |p| p.ids.len().div_ceil(BLOCK));
        (
            self.cache.is_some(),
            self.last_used + cost as u64,
            self.last_used,
        )
    }
}

struct Choice {
    slot: usize,
    source: usize,
    cached: usize,
}

struct Scheduler {
    tuning: crate::Tuning,
    #[cfg(test)]
    mixed_pair: bool,
    #[cfg(test)]
    continued_correction: bool,
    #[cfg(test)]
    corrections: [bool; SLOTS],
    slots: Vec<Slot>,
    clock: u64,
    pending: Vec<Job>,
    short_burst: usize,
    decode_due: usize,
}

pub fn run(engine: &mut Engine, incoming: Receiver<Job>, sessions: usize) {
    let mut scheduler = Scheduler::new(sessions);
    while scheduler.step(engine, &incoming) {}
}

#[cfg(test)]
impl Default for Scheduler {
    fn default() -> Self {
        Self::new(SLOTS)
    }
}

impl Scheduler {
    fn new(sessions: usize) -> Self {
        assert!((1..=SLOTS).contains(&sessions));
        Self {
            tuning: crate::tuning(),
            #[cfg(test)]
            mixed_pair: false,
            #[cfg(test)]
            continued_correction: false,
            #[cfg(test)]
            corrections: [false; SLOTS],
            slots: (0..sessions).map(|_| Slot::default()).collect(),
            clock: 0,
            pending: Vec::new(),
            short_burst: 0,
            decode_due: 0,
        }
    }

    fn choose(&self, request: &Request) -> Option<Choice> {
        let (idle, _) = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.active.is_none())
            .min_by_key(|(_, s)| s.eviction_key())?;
        let (source, cached) = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.hit(request)))
            .min_by_key(|&(i, hit)| {
                let s = &self.slots[i];
                (Reverse(hit), s.active.is_some(), s.eviction_key())
            })?;
        let slot = if self.slots[source].active.is_some() {
            idle
        } else {
            source
        };
        Some(Choice {
            slot,
            source,
            cached,
        })
    }

    fn admit_shortest(&mut self) -> Option<usize> {
        let mut shortest = None;
        let mut best = BLOCK + 1;
        for (index, job) in self.pending.iter().enumerate() {
            let choice = self.choose(&job.request)?;
            let cost = job.request.prompt.ids.len() - choice.cached;
            if cost < best {
                best = cost;
                shortest = Some((index, choice));
                if cost == 0 {
                    break;
                }
            }
        }
        let (index, choice) = shortest?;
        Some(self.admit(index, choice))
    }

    fn admit(&mut self, index: usize, choice: Choice) -> usize {
        let Choice {
            slot,
            source,
            cached,
        } = choice;
        let mut job = self.pending.remove(index);
        job.ticket.admit(slot, cached);
        let scores = if job.request.score {
            vec![0.0; job.request.prompt.ids.len()]
        } else {
            Vec::new()
        };
        self.slots[slot].cache = None;
        self.slots[slot].active = Some(Active {
            job,
            source,
            cached,
            start: cached,
            scores,
            generated: 0,
            last: None,
        });
        slot
    }

    fn release(&mut self, slot: usize) {
        #[cfg(test)]
        {
            self.corrections[slot] = false;
        }
        let s = &mut self.slots[slot];
        let mut a = s.active.take().unwrap();
        if a.job.state.load(Ordering::Relaxed) == STOP_STRING
            && matches!(a.job.ticket.outcome, Outcome::Cancelled)
        {
            a.job.ticket.outcome = Outcome::Completed;
        }
        // The first generated token proves prefill has completed. Do not
        // publish a partial snapshot, even when resuming an existing prompt.
        if a.last.is_some() && !matches!(a.job.ticket.outcome, Outcome::Error) {
            s.cache = Some(a.job.request.prompt);
        }
        self.clock += 1;
        s.last_used = self.clock;
    }

    fn fail(&mut self, slot: usize, error: &anyhow::Error) {
        let a = self.slots[slot].active.as_mut().unwrap();
        a.job.ticket.outcome = Outcome::Error;
        let _ = a.job.tx.try_send(Err(anyhow!("{error:#}")));
        self.release(slot);
    }

    fn prefill(&mut self, model: &mut impl Model, slot: usize) {
        // A joined block cannot yield halfway to serve a competing client.
        // Keep the earlier scheduling point for work already visible here.
        let join = self.tuning.gb10_first_pair
            && self.pending.is_empty()
            && self
                .slots
                .iter()
                .enumerate()
                .all(|(i, s)| i == slot || s.active.is_none());
        let s = &mut self.slots[slot];
        let a = s.active.as_mut().unwrap();
        let end = prefill_boundary(
            a.start,
            a.job.request.prompt.ids.len(),
            join,
            !a.scores.is_empty(),
        );
        let started = Instant::now();
        let result = model.prefill(slot, a, end).and_then(|first| {
            a.job.ticket.block(end - a.start, started.elapsed());
            ensure!(
                first.is_some() == (end == a.job.request.prompt.ids.len()),
                "inconsistent prefill progress"
            );
            if first.is_some() {
                ensure!(
                    a.scores.iter().all(|s| s.is_finite() && *s <= 0.00001),
                    "invalid prompt log probability"
                );
                // Use the actual banks: a resume may have skipped earlier
                // boundaries that a fresh prefill would have checkpointed.
                let mut saved = model.checkpoints(slot)?;
                saved.sort_unstable();
                ensure!(
                    saved.last() == Some(&end) && saved.iter().all(|&n| n == end || n % BLOCK == 0),
                    "invalid prefix checkpoints"
                );
                s.checkpoints = saved;
            }
            Ok(first)
        });
        match result {
            Ok(None) => a.start = end,
            Ok(Some(id)) => self.deliver(model, slot, 0, vec![id]),
            Err(error) => self.fail(slot, &error),
        }
    }

    fn deliver(&mut self, model: &mut impl Model, slot: usize, row: usize, ids: Vec<u32>) {
        let a = self.slots[slot].active.as_mut().unwrap();
        if a.job.cancelled() {
            self.release(slot);
            return;
        }
        match a.select(model, row, ids) {
            Ok(true) => self.release(slot),
            Ok(false) => {}
            Err(error) => self.fail(slot, &error),
        }
    }

    fn can_pair(&self, slots: &[usize]) -> bool {
        if !self.tuning.pairs || slots.len() > SLOTS / 2 {
            return false;
        }
        let mut grammar = false;
        for &slot in slots {
            let a = self.slots[slot].active.as_ref().unwrap();
            if a.remaining() < 2 {
                return false;
            }
            if let Some(state) = &a.job.request.generation {
                if !state.can_pair() {
                    return false;
                }
                grammar = true;
            }
        }
        grammar
    }

    fn prepare_masks(&mut self) {
        if !self.tuning.parallel {
            return;
        }
        let states: Vec<_> = self
            .slots
            .iter_mut()
            .enumerate()
            .filter_map(|(i, s)| {
                let a = s.active.as_mut()?;
                a.last?;
                Some((i, a.job.request.generation.as_mut()?.grammar_mut()?))
            })
            .collect();
        if states.len() < 2 {
            return;
        }
        // The GPU stays on this thread. An unavailable worker leaves the
        // request on the normal lazy mask path.
        let failures = std::thread::scope(|scope| {
            let workers: Vec<_> = states
                .into_iter()
                .filter_map(|(i, g)| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || g.prepare_mask())
                        .ok()
                        .map(|worker| (i, worker))
                })
                .collect();
            workers
                .into_iter()
                .filter_map(|(i, worker)| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(anyhow!("mask worker failed")))
                        .err()
                        .map(|e| (i, e))
                })
                .collect::<Vec<_>>()
        });
        for (i, e) in failures {
            self.fail(i, &e);
        }
    }

    fn pairs(&mut self, model: &mut impl Model, slots: &[usize], tokens: &[u32]) -> Result<()> {
        let mut drafts = Vec::new();
        if self.tuning.sparse_draft {
            drafts.reserve_exact(slots.len());
            for &slot in slots {
                let active = self.slots[slot].active.as_mut().unwrap();
                let draft = match active.job.request.generation.as_mut() {
                    None => SparseDraft::EMPTY,
                    Some(state) => match state.sparse_draft() {
                        Ok(draft) => draft,
                        Err(error) => {
                            // No verifier has run yet. Other clients can retry
                            // the same step without moving their grammar or RNG.
                            self.fail(slot, &error);
                            return Ok(());
                        }
                    },
                };
                drafts.push(draft);
            }
        }
        let rows = model.stage(slots, tokens, &drafts)?;
        ensure!(rows.len() == slots.len(), "wrong verifier batch size");
        let mut outcomes = Vec::with_capacity(rows.len());
        let mut counts = Vec::with_capacity(rows.len());
        for (index, (&row, &slot)) in rows.iter().zip(slots).enumerate() {
            let active = self.slots[slot].active.as_mut().unwrap();
            // Move the private parser and RNG cursor into the transaction.
            // Never consume an unverified proposal; failed rows discard the
            // temporary state, and rejections advance by the correction only.
            let mut pending = active.job.request.generation.take();
            let result = row.resolve(|j, id| match &mut pending {
                None => Ok(id),
                Some(state) => model
                    .select(state, 2 * index + j, id)
                    .map(|(token, _)| token),
            });
            counts.push(result.as_ref().map_or(1, |ids| ids.len() as i32));
            outcomes.push((pending, result));
        }
        model.commit(slots, &counts)?;
        #[cfg(test)]
        {
            self.mixed_pair |= outcomes.iter().any(|(state, _)| state.is_none())
                && outcomes.iter().any(|(state, _)| state.is_some());
            for ((&slot, (state, result)), row) in slots.iter().zip(&outcomes).zip(&rows) {
                self.corrections[slot] = state.is_some()
                    && (!self.tuning.sparse_draft || row.sparse == 1)
                    && result
                        .as_ref()
                        .is_ok_and(|ids| ids.len() == 1 && ids[0] != EOS);
            }
        }
        let accepted = counts.iter().filter(|&&n| n == 2).count();
        self.slots[slots[0]]
            .active
            .as_ref()
            .unwrap()
            .job
            .ticket
            .speculation(
                slots.len(),
                accepted,
                rows.iter().filter(|r| r.sparse == 1).count(),
            );
        for (&slot, (pending, result)) in slots.iter().zip(outcomes) {
            let active = self.slots[slot].active.as_mut().unwrap();
            if active.job.cancelled() {
                self.release(slot);
            } else {
                match result {
                    Ok(ids) => {
                        active.job.request.generation = pending;
                        if active.emit(ids, None) {
                            self.release(slot);
                        }
                    }
                    Err(e) => self.fail(slot, &e),
                }
            }
        }
        Ok(())
    }

    fn decode(&mut self, model: &mut impl Model) {
        self.prepare_masks();
        let mut slots = Vec::with_capacity(SLOTS);
        let mut tokens = Vec::with_capacity(SLOTS);
        let mut remaining = Vec::with_capacity(SLOTS);
        for (i, s) in self.slots.iter().enumerate() {
            if let Some(a) = &s.active
                && let Some(id) = a.last
            {
                slots.push(i);
                tokens.push(id);
                // nc_decode only verifies pairs when every row can advance
                // twice. A dynamic row needs a fresh mask after each token.
                remaining.push(if a.job.request.generation.is_some() {
                    1
                } else {
                    a.remaining()
                });
            }
        }
        if slots.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.continued_correction |= slots.iter().any(|&i| self.corrections[i]);
        }
        if self.can_pair(&slots) {
            if let Err(e) = self.pairs(model, &slots, &tokens) {
                for slot in slots {
                    self.fail(slot, &e);
                }
            }
            return;
        }
        if remaining.contains(&1) {
            remaining.fill(1);
        }
        let result = model
            .decode(&slots, &tokens, &remaining)
            .and_then(|(batch, proposed)| {
                ensure!(batch.len() == slots.len(), "wrong decode batch size");
                let accepted = batch.iter().map(|ids| ids.len().saturating_sub(1)).sum();
                let first = self.slots[slots[0]].active.as_ref().unwrap();
                first.job.ticket.speculation(proposed, accepted, 0);
                Ok(batch)
            });
        match result {
            Err(error) => {
                for slot in slots {
                    self.fail(slot, &error);
                }
            }
            Ok(batch) => {
                for (row, (slot, ids)) in slots.into_iter().zip(batch).enumerate() {
                    let a = self.slots[slot].active.as_mut().unwrap();
                    if ids.is_empty() || ids.len() > a.remaining().min(VERIFY) {
                        self.fail(slot, &anyhow!("wrong decode token count"));
                    } else {
                        self.deliver(model, slot, row, ids);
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
        for i in 0..self.slots.len() {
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
                && let Some(choice) = self.choose(&job.request)
            {
                partial = Some(self.admit(0, choice));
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
mod gpu_tests {
    use super::*;
    use crate::{
        chat::Chat, generation::Controls, grammar::Grammar, tokenizer::Tekken, weights::Plan,
    };
    use serde_json::json;
    use std::{env, path::PathBuf};

    pub(super) fn case(tok: &Tekken, i: usize, temp: f64) -> Result<Request> {
        let schema = json!({"type":"object","properties":{
            "city":{"type":"string","enum":["Paris","Oslo","Berlin"]},
            "numbers":{"type":"array","items":{"type":"integer","enum":[1,2,3]},"minItems":12,"maxItems":12}},
            "required":["city","numbers"],"additionalProperties":false});
        let mut body = json!({"messages":[{"role":"user","content":format!("Task {i}. Return Paris and 12 numbers, alternating 1, 2 and 3.")}],
                            "chat_template_kwargs":{"enable_thinking":false}});
        let fmt = json!({"type":"json_schema","json_schema":{"name":"visit","schema":schema,"strict":true}});
        if i == 1 {
            body["tools"] = json!([{"type":"function","function":{"name":"save_visit","strict":true,"parameters":schema}}]);
            body["tool_choice"] = json!({"type":"function","function":{"name":"save_visit"}});
        }
        let chat: Chat = serde_json::from_value(body)?;
        let mut ids = chat.encode(tok)?;
        if i == 3 {
            ids.splice(4..4, std::iter::repeat_n(1200, 2050));
        }
        let mut decoding = Decoding::new(Some(temp), Some(-71 + i as i64), Some(40), Some(0.9))?;
        let limit = if i == 2 { 64 } else { 160 };
        if i == 2 {
            decoding.min_tokens = limit;
        }
        let grammar = Grammar::compile(tok, matches!(i, 0 | 3).then_some(&fmt), Some(&chat))?;
        let generation = Controls::default().prepare(&ids, decoding, grammar, None)?;
        Ok(Request {
            prompt: Prompt {
                ids: ids.into(),
                cache_salt: Some(format!("test{i}")),
            },
            decoding,
            generation,
            limit,
            score: false,
        })
    }

    fn run_cases(
        s: &mut Scheduler,
        engine: &mut Engine,
        tok: &Tekken,
        n: usize,
        temp: f64,
        cache: bool,
    ) -> Result<(Vec<Vec<u32>>, usize, usize)> {
        let (q, rx) = queue_for(s.slots.len());
        let mut outputs = Vec::new();
        for i in 0..n {
            let req = case(tok, i, temp)?;
            let len = req.prompt.ids.len();
            outputs.push((q.submit(req)?, len));
        }
        let metrics = q.metrics.clone();
        drop(q);
        let mut ids = vec![vec![]; n];
        let mut done = vec![false; n];
        while s.step(engine, &rx) {
            for (i, (output, len)) in outputs.iter().enumerate() {
                for chunk in output.rx.try_iter() {
                    let chunk = chunk?;
                    if cache {
                        assert_eq!(chunk.cached_tokens, *len);
                    }
                    ids[i].extend(chunk.ids);
                    done[i] = chunk.finished;
                }
            }
        }
        assert!(done.iter().all(|v| *v));
        for (i, row) in ids.iter().enumerate() {
            if i != 2 {
                assert_eq!(row.last(), Some(&EOS), "truncated request {i}: {row:?}");
            }
            if i == 1 {
                assert_eq!(row[0], crate::chat::TOOL_CALL);
            }
        }
        let counters = metrics.render();
        let value = |k: &str| {
            counters
                .lines()
                .find_map(|l| l.strip_prefix(k))
                .unwrap()
                .parse::<usize>()
                .unwrap()
        };
        let sparse = value("nosia_sparse_draft_tokens_total ");
        assert_eq!(sparse > 0, s.tuning.sparse_draft);
        Ok((
            ids,
            value("vllm:spec_decode_num_draft_tokens_total "),
            value("vllm:spec_decode_num_accepted_tokens_total "),
        ))
    }

    #[test]
    #[ignore = "requires exclusive GB10 access; loads the entire model"]
    fn constrained_ids_match_single_step() -> Result<()> {
        ensure!(
            env::var("NANO_ISOLATED_GPU").as_deref() == Ok("1"),
            "require isolated GPU"
        );
        let dir = PathBuf::from(env::var_os("NANO_TEST_DIR").unwrap());
        let tok = Tekken::load(&dir.join("tekken.json"))?;
        let mut cached = Tekken::load(&dir.join("tekken.json"))?;
        cached.grammar_cache = crate::grammar::GrammarCache::new(32 << 20);
        let width = crate::server_sessions(None)?.min(4);
        let evidence = env::var_os("NANO_GB10_REFERENCE")
            .map(|path| -> Result<serde_json::Value> {
                let data: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
                ensure!(
                    data["version"] == "Nosia Nano 7.3.0"
                        && data["settings"]["context"] == crate::CONTEXT
                        && data["settings"]["sessions"] == width,
                    "wrong GB10 reference"
                );
                Ok(data)
            })
            .transpose()?;
        let mut engine = Engine::load_reserved(&Plan::load(&dir)?, width)?;
        if let Some(reference) = evidence {
            crate::gpu_tests::compare_gb10(&mut engine, &tok, &reference)?;
        }
        let mut corrected = false;
        let mut sparse_corrected = false;
        for n in [1, 2, 4].into_iter().filter(|&n| n <= width) {
            for temp in [0., 0.7] {
                let mut s = Scheduler::new(width);
                engine.set_trials(Default::default())?;
                let (reference, _, _) = run_cases(&mut s, &mut engine, &tok, n, temp, false)?;
                if n == width && temp > 0. {
                    for (fast, fused, native) in [
                        (true, false, false),
                        (false, true, false),
                        (false, false, true),
                        (true, true, true),
                    ] {
                        engine.set_trials(crate::Tuning {
                            fast_top_k: fast,
                            fused_prefill: fused,
                            native_expert: native,
                            ..Default::default()
                        })?;
                        let (ids, _, _) = run_cases(
                            &mut Scheduler::new(width),
                            &mut engine,
                            &tok,
                            n,
                            temp,
                            false,
                        )?;
                        assert_eq!(
                            ids, reference,
                            "ordinary top-k={fast}, fused prefill={fused}, native expert={native}"
                        );
                    }
                    engine.set_trials(Default::default())?;
                    // The preceding runs replaced the physical prefix banks.
                    s = Scheduler::new(width);
                    assert_eq!(
                        run_cases(&mut s, &mut engine, &tok, n, temp, false)?.0,
                        reference
                    );
                }
                s.tuning.pairs = true;
                let (actual, proposed, accepted) =
                    run_cases(&mut s, &mut engine, &tok, n, temp, true)?;
                assert_eq!(actual, reference, "cached batch {n} temperature {temp}");
                if n == 4 {
                    assert!(s.mixed_pair);
                }
                corrected |= s.continued_correction;
                let mut cold = Scheduler::new(width);
                cold.tuning.pairs = true;
                cold.tuning.parallel = true;
                engine.set_partial(true);
                let (again, _, _) = run_cases(&mut cold, &mut engine, &tok, n, temp, false)?;
                engine.set_partial(false);
                assert_eq!(again, reference, "cold batch {n} temperature {temp}");
                if n == 4 {
                    assert!(cold.mixed_pair);
                }
                corrected |= cold.continued_correction;
                assert!(proposed > 0);
                if n == 1 {
                    assert!(accepted > 0);
                }
                let mut sparse = Scheduler::new(width);
                sparse.tuning.pairs = true;
                sparse.tuning.sparse_draft = true;
                let mut sparse_counts = [None; 2];
                for hit in [false, true] {
                    let (ids, draft, kept) =
                        run_cases(&mut sparse, &mut engine, &tok, n, temp, hit)?;
                    assert_eq!(ids, reference, "sparse width {n} T={temp} cached={hit}");
                    assert!(draft > 0 && kept <= draft);
                    sparse_counts[usize::from(hit)] = Some((draft, kept));
                    if n == 4 {
                        assert!(sparse.mixed_pair);
                    }
                    eprintln!("sparse width {n}, T={temp}, cached={hit}: {kept}/{draft} accepted");
                }
                sparse_corrected |= sparse.continued_correction;
                // Compare proposal counts only within the same cache state:
                // the fourth cold prompt spans two prefill calls.
                let mut control = [None; 2];
                for (
                    name,
                    shared_int4,
                    gb10_pipeline,
                    gb10_fusion,
                    gb10_projections,
                    sparse_draft,
                ) in [
                    ("gb10", false, false, false, false, false),
                    ("gb10-int4", true, false, false, false, false),
                    ("throughput", true, true, false, false, false),
                    ("throughput-sparse", true, true, false, false, true),
                    ("throughput-fused", true, true, true, false, false),
                    ("throughput-fused-sparse", true, true, true, false, true),
                    ("throughput-projected", true, true, true, true, false),
                    ("throughput-projected-sparse", true, true, true, true, true),
                    ("throughput-attention", true, true, true, true, false),
                    ("throughput-attention-sparse", true, true, true, true, true),
                ] {
                    engine.set_trials(crate::Tuning {
                        fast_top_k: true,
                        fused_prefill: true,
                        native_expert: true,
                        gb10_kernels: true,
                        shared_int4,
                        gb10_pipeline,
                        gb10_fusion,
                        gb10_projections,
                        gb10_decode_attention: name.starts_with("throughput-attention"),
                        ..Default::default()
                    })?;
                    engine.set_partial(true);
                    let mut trial = Scheduler::new(width);
                    trial.tuning.pairs = true;
                    trial.tuning.gb10_first_pair = name.starts_with("throughput-attention");
                    trial.tuning.sparse_draft = sparse_draft;
                    for hit in [false, true] {
                        let (ids, draft, good) =
                            run_cases(&mut trial, &mut engine, &cached, n, temp, hit)?;
                        assert_eq!(ids, reference, "{name} width {n} T={temp} cached={hit}");
                        assert!(draft > 0 && good <= draft);
                        let at = usize::from(hit);
                        if !shared_int4 {
                            control[at] = Some((draft, good));
                        } else {
                            let expected = if sparse_draft {
                                sparse_counts[at]
                            } else {
                                control[at]
                            };
                            assert_eq!(
                                expected,
                                Some((draft, good)),
                                "{name} width {n} T={temp} cached={hit}"
                            );
                        }
                        eprintln!(
                            "{name} width {n}, T={temp}, cached={hit}: {good}/{draft} accepted"
                        );
                    }
                }
                engine.set_partial(false);
                eprintln!(
                    "width {n}, T={temp}: {} identical IDs, {accepted}/{proposed} accepted",
                    actual.iter().map(Vec::len).sum::<usize>()
                );
            }
        }
        assert!(
            sparse_corrected,
            "missing non-EOS sparse rejection followed by another step"
        );
        assert!(
            corrected,
            "no non-EOS correction followed by further decoding"
        );
        Ok(())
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
            decoding: Decoding::default(),
            generation: None,
            limit,
            score: false,
        }
    }

    #[derive(Default)]
    struct Mock {
        validate_grammar: bool,
        draft_counts: Vec<usize>,
        staged: Vec<Staged>,
        committed: Vec<i32>,
        prefills: Vec<(usize, usize, bool, usize)>,
        saved: [Checkpoints; SLOTS],
        copies: Vec<(usize, usize, usize)>,
        batches: Vec<Vec<usize>>,
        fail_prefill: bool,
        fail_decode: bool,
    }

    impl Model for Mock {
        fn stage(
            &mut self,
            slots: &[usize],
            _: &[u32],
            drafts: &[SparseDraft],
        ) -> Result<Vec<Staged>> {
            self.draft_counts = drafts.iter().map(|d| d.count).collect();
            assert_eq!(self.staged.len(), slots.len());
            Ok(std::mem::take(&mut self.staged))
        }
        fn commit(&mut self, _: &[usize], counts: &[i32]) -> Result<()> {
            self.committed = counts.to_vec();
            ensure!(!self.fail_decode, "commit failed");
            Ok(())
        }
        fn select(
            &mut self,
            state: &mut Generation,
            row: usize,
            original: u32,
        ) -> Result<(u32, Option<Selection>)> {
            if self.validate_grammar {
                state.grammar_mut().unwrap().advance(original)?;
                return Ok((original, None));
            }
            Ok((original + 1 + row as u32, None))
        }

        fn prefill(&mut self, slot: usize, a: &mut Active, end: usize) -> Result<Option<u32>> {
            self.prefills
                .push((slot, a.start, a.resume(), a.scores.len()));
            let ids = &a.job.request.prompt.ids;
            if a.start == 0 || a.resume() {
                if a.resume() {
                    assert!(self.saved[a.source].contains(&a.start));
                    if a.source != slot {
                        self.copies.push((a.source, slot, a.start));
                        self.saved[slot] = self.saved[a.source];
                    }
                }
                crate::engine::plan_checkpoints(&mut self.saved[slot], a.start, ids.len());
            }
            ensure!(!self.fail_prefill, "prefill failed");
            Ok((end == ids.len()).then_some(ids[0]))
        }

        fn checkpoints(&self, slot: usize) -> Result<Checkpoints> {
            Ok(self.saved[slot])
        }

        fn decode(
            &mut self,
            slots: &[usize],
            tokens: &[u32],
            remaining: &[usize],
        ) -> Result<(Vec<Vec<u32>>, usize)> {
            self.batches.push(slots.to_vec());
            ensure!(!self.fail_decode, "decode failed");
            let proposed = remaining.iter().map(|&n| n.min(VERIFY) - 1).sum();
            Ok((
                tokens
                    .iter()
                    .zip(remaining)
                    .map(|(&id, &n)| vec![id; n.min(VERIFY)])
                    .collect(),
                proposed,
            ))
        }
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn raw_comparison_prompts_are_valid() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        for i in 0..4 {
            let mut req = super::gpu_tests::case(&tok, i, 0.7)?;
            assert_eq!(req.generation.is_none(), i == 2);
            if let Some(g) = req.generation.as_mut() {
                assert!(g.can_pair());
                g.grammar_mut().unwrap().mask()?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn sparse_drafts_preserve_slot_order_and_target_checks() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let (q, rx) = queue();
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        s.tuning.sparse_draft = true;
        let mut model = Mock::default();
        let plain = q.submit(request(1300, 1, 4))?;
        s.step(&mut model, &rx);
        let mut req = super::gpu_tests::case(&tok, 1, 0.7)?;
        req.prompt = prompt(vec![crate::chat::TOOL_CALL], None);
        model.validate_grammar = true;
        let named = q.submit(req)?;
        s.step(&mut model, &rx);
        assert!(plain.rx.try_recv()?.is_ok() && named.rx.try_recv()?.is_ok());
        model.staged = vec![
            Staged {
                first: 1301,
                proposal: 1301,
                second: 1302,
                sparse: 0,
            },
            Staged {
                first: -1,
                proposal: crate::chat::TOOL_CALL,
                second: 1100,
                sparse: 1,
            },
        ];
        s.step(&mut model, &rx);
        assert_eq!(model.draft_counts, [0, 1]);
        assert!(
            q.metrics
                .render()
                .contains("nosia_sparse_draft_tokens_total 1\n")
        );
        assert_eq!(model.committed, [2, 1]);
        assert_eq!(plain.rx.try_recv()??.ids, [1301, 1302]);
        assert!(named.rx.try_recv()?.is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn staged_errors_never_publish_the_invalid_prefix() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        for fail in [false, true] {
            let (q, rx) = queue();
            let mut s = Scheduler::default();
            s.tuning.pairs = true;
            s.tuning.parallel = true;
            let mut model = Mock::default();
            let mut out = Vec::new();
            for i in 0..3 {
                let mut req = request(1200 + i, 1, 3);
                if i != 1 {
                    let g = crate::grammar::Grammar::compile(
                        &tok,
                        Some(&serde_json::json!({"type":"json_object"})),
                        None,
                    )?;
                    req.generation = crate::generation::Controls::default().prepare(
                        &req.prompt.ids,
                        req.decoding,
                        g,
                        None,
                    )?;
                }
                out.push(q.submit(req)?);
                s.step(&mut model, &rx);
                assert!(out[i as usize].rx.try_recv()?.is_ok());
            }
            model.staged = vec![
                Staged {
                    first: 1000,
                    proposal: 1001,
                    second: 2000,
                    sparse: 0,
                },
                Staged {
                    first: 1001,
                    proposal: 1001,
                    second: EOS as i32,
                    sparse: 0,
                },
                Staged {
                    first: 1002,
                    proposal: 1007,
                    second: -1,
                    sparse: 0,
                },
            ];
            model.fail_decode = fail;
            s.step(&mut model, &rx);
            assert_eq!(model.committed, [2, 2, 1]);
            assert!(out[2].rx.try_recv()?.is_err());
            assert!(s.slots[2].cache.is_none());
            if fail {
                assert!(out[0].rx.try_recv()?.is_err());
                assert!(out[1].rx.try_recv()?.is_err());
                assert!(s.slots.iter().all(|slot| slot.cache.is_none()));
            } else {
                assert_eq!(out[0].rx.try_recv()??.ids, [1001, 2002]);
                assert_eq!(out[1].rx.try_recv()??.ids, [1001, EOS]);
            }
        }
        Ok(())
    }

    #[test]
    fn pair_rejects_bad_targets_and_skips_unaccepted_rows() {
        let row = Staged {
            proposal: 1200,
            first: 1200,
            second: 1199,
            sparse: 0,
        };
        assert_eq!(row.resolve(|_, t| Ok(t)).unwrap(), [1200, 1199]);
        let broken = Staged { second: -2, ..row };
        assert!(broken.resolve(|_, t| Ok(t)).is_err());
        for token in [EOS, 1234] {
            assert_eq!(
                broken
                    .resolve(|i, _| {
                        assert_eq!(i, 0);
                        Ok(token)
                    })
                    .unwrap(),
                [token]
            );
        }
        assert!(Staged { first: -1, ..row }.resolve(|_, t| Ok(t)).is_err());
        assert_eq!(row.resolve(|i, t| Ok(t + i as u32)).unwrap(), [1200, 1200]);
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn invalid_second_grammar_token_publishes_neither_token() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let piece = |text: &str| -> Result<u32> {
            let mut ids = Vec::new();
            tok.encode(text, &mut ids)?;
            assert_eq!(ids.len(), 1);
            Ok(ids[0])
        };
        let mut req = request(piece("{")?, 1, 4);
        let grammar = crate::grammar::Grammar::compile(
            &tok,
            Some(&serde_json::json!({"type":"json_object"})),
            None,
        )?;
        req.generation = crate::generation::Controls::default().prepare(
            &req.prompt.ids,
            req.decoding,
            grammar,
            None,
        )?;
        let name = piece("\"")?;
        let (q, rx) = queue();
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        let mut model = Mock {
            validate_grammar: true,
            staged: vec![Staged {
                first: name as i32,
                proposal: name,
                second: EOS as i32,
                sparse: 0,
            }],
            ..Mock::default()
        };
        let answer = q.submit(req)?;
        s.step(&mut model, &rx);
        assert_eq!(answer.rx.try_recv()??.ids, [piece("{")?]);
        s.step(&mut model, &rx);
        assert_eq!(model.committed, [1]);
        let Err(error) = answer.rx.try_recv()? else {
            panic!("invalid pair published")
        };
        assert!(error.to_string().contains("outside grammar"));
        assert!(s.slots[0].cache.is_none());
        assert!(answer.rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "set TEKKEN_JSON"]
    fn constrained_pair_eligibility() -> Result<()> {
        let tok = crate::tokenizer::Tekken::load(std::path::Path::new(
            &std::env::var_os("TEKKEN_JSON").unwrap(),
        ))?;
        let format = serde_json::json!({"type":"json_object"});
        let eligible =
            |width: usize, limit: usize, penalty: f64, top: Option<usize>| -> Result<bool> {
                let mut s = Scheduler::default();
                s.tuning.pairs = true;
                let (q, rx) = queue();
                let mut pending = Vec::new();
                let mut model = Mock::default();
                for i in 0..width {
                    let mut req = request(1200 + i as u32, 1, limit);
                    if i == 0 {
                        let c: crate::generation::Controls = serde_json::from_value(
                            serde_json::json!({"frequency_penalty":penalty}),
                        )?;
                        let g = crate::grammar::Grammar::compile(&tok, Some(&format), None)?;
                        req.generation = c.prepare(&req.prompt.ids, req.decoding, g, top)?;
                    }
                    pending.push(q.submit(req)?);
                    s.step(&mut model, &rx);
                }
                Ok(s.can_pair(&(0..width).collect::<Vec<_>>()))
            };
        assert!(eligible(1, 3, 0., None)?);
        assert!(eligible(4, 3, 0., None)?);
        assert!(!eligible(5, 3, 0., None)?);
        assert!(!eligible(2, 2, 0., None)?);
        assert!(!eligible(2, 4, 0., Some(0))?);
        assert!(!eligible(2, 4, 0.5, None)?);
        let mut s = Scheduler::default();
        s.tuning.pairs = true;
        let (q, rx) = queue();
        let mut model = Mock::default();
        let _plain = q.submit(request(1201, 1, 6))?;
        s.step(&mut model, &rx);
        assert!(!s.can_pair(&[0]));
        // The mock increments the first ID; a real chat BOS would become EOS.
        let mut structured = request(1203, 1, 6);
        let grammar = crate::grammar::Grammar::compile(&tok, Some(&format), None)?;
        structured.generation = crate::generation::Controls::default().prepare(
            &structured.prompt.ids,
            structured.decoding,
            grammar,
            None,
        )?;
        let _grammar = q.submit(structured)?;
        s.step(&mut model, &rx);
        assert!(s.can_pair(&[0, 1]));
        let mut req = request(1202, 1, 6);
        let controls: crate::generation::Controls =
            serde_json::from_value(serde_json::json!({"logit_bias":{"2":2}}))?;
        req.generation = controls.prepare(&req.prompt.ids, req.decoding, None, None)?;
        let _biased = q.submit(req)?;
        s.step(&mut model, &rx);
        assert!(!s.can_pair(&[0, 1, 2]));
        Ok(())
    }

    #[test]
    fn constrained_requests_select_their_own_row_and_skip_speculation() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let mut req = request(17, 7, 3);
        let controls = crate::generation::Controls::default();
        req.generation = controls
            .prepare(&req.prompt.ids, req.decoding, None, Some(1))
            .unwrap();
        let a = queue.submit(request(77, 3, 3)).unwrap();
        let b = queue.submit(req).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(
            a.rx.try_iter()
                .flat_map(|x| x.unwrap().ids)
                .collect::<Vec<_>>(),
            [77, 77, 77]
        );
        assert_eq!(
            b.rx.try_iter()
                .flat_map(|x| x.unwrap().ids)
                .collect::<Vec<_>>(),
            [18, 20, 22]
        );
    }

    #[test]
    fn metrics_track_prefill_replay_and_speculative_generation() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let first = queue.submit(request(17, BLOCK + 1, 4)).unwrap();
        assert!(
            queue
                .metrics
                .render()
                .contains("vllm:num_requests_waiting 1\n")
        );
        scheduler.step(&mut model, &rx);
        let during = queue.metrics.render();
        assert!(during.contains("vllm:num_requests_running 1\n"));
        assert!(during.contains("nosia_prefill_computed_tokens_total 2048\n"));
        assert!(during.contains("vllm:generation_tokens_total 0\n"));
        scheduler.step(&mut model, &rx);
        assert!(
            queue
                .metrics
                .render()
                .contains("vllm:generation_tokens_total 1\n")
        );
        scheduler.step(&mut model, &rx);
        assert_eq!(first.rx.try_iter().count(), 2);
        let _again = queue.submit(request(17, BLOCK + 1, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        let after = queue.metrics.render();
        for line in [
            "vllm:num_requests_waiting 0",
            "vllm:num_requests_running 0",
            "vllm:prompt_tokens_total 4098",
            "vllm:prompt_tokens_cached_total 2049",
            "vllm:prefix_cache_queries_total 4098",
            "vllm:prefix_cache_hits_total 2049",
            "vllm:generation_tokens_total 5",
            "vllm:spec_decode_num_draft_tokens_total 2",
            "vllm:spec_decode_num_accepted_tokens_total 2",
            "vllm:time_to_first_token_seconds_count 2",
            "vllm:inter_token_latency_seconds_count 3",
            "vllm:e2e_request_latency_seconds_count 2",
            "vllm:request_decode_time_seconds_count 1",
            "vllm:request_time_per_output_token_seconds_count 1",
            "vllm:request_prefill_kv_computed_tokens_sum 2049",
            "nosia_kv_cache_used_tokens 2049",
        ] {
            assert!(after.lines().any(|l| l == line), "missing {line}");
        }
        assert_eq!(after, queue.metrics.render());
    }

    #[test]
    fn metrics_stop_string_is_a_completion() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let output = queue.submit(request(17, 4, 100)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(output.rx.try_recv().unwrap().unwrap().ids, [17]);
        output.stop();
        drop(output);
        drop(queue.submit(request(19, 3, 10)).unwrap());
        scheduler.step(&mut model, &rx);
        let text = queue.metrics.render();
        assert!(text.contains("nosia_requests_total{outcome=\"completed\"} 1\n"));
        assert!(text.contains("nosia_requests_total{outcome=\"cancelled\"} 1\n"));
        assert!(text.contains("vllm:e2e_request_latency_seconds_count 1\n"));
    }

    #[test]
    fn metrics_release_cancelled_failed_and_rejected_work() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::default(), Mock::default());
        let _failed = queue.submit(request(7, 1, 1)).unwrap();
        for _ in 1..SLOTS {
            drop(queue.submit(request(8, 2, 1)).unwrap());
        }
        assert!(queue.submit(request(9, 1, 1)).is_err());
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        let text = queue.metrics.render();
        for line in [
            "vllm:num_requests_waiting 0",
            "vllm:num_requests_running 0",
            "nosia_requests_total{outcome=\"error\"} 1",
            "nosia_requests_total{outcome=\"rejected\"} 1",
            "nosia_requests_total{outcome=\"cancelled\"} 7",
            "nosia_kv_cache_used_tokens 0",
        ] {
            assert!(text.lines().any(|l| l == line), "missing {line}");
        }
    }

    #[test]
    fn limited_server_queues_work_beyond_its_reserved_caches() {
        for limit in 2..=4 {
            let (queue, rx) = queue();
            let mut scheduler = Scheduler::new(limit);
            let mut model = Mock::default();
            let outputs: Vec<_> = (0..=limit)
                .map(|i| queue.submit(request(10 + i as u32, 1, 3)).unwrap())
                .collect();
            for _ in 0..=limit {
                scheduler.step(&mut model, &rx);
            }
            assert_eq!(model.batches, [(0..limit).collect::<Vec<_>>()]);
            assert!(outputs[limit].rx.try_recv().is_err());
            scheduler.step(&mut model, &rx);
            assert_eq!(
                outputs[limit].rx.try_recv().unwrap().unwrap().cached_tokens,
                0
            );
            assert_eq!(model.prefills.last().unwrap().0, 0);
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
    fn only_saved_boundaries_with_identical_salt() {
        let old = prompt(vec![7; BLOCK * 2 + 5], Some(""));
        let saved = [0, 0, 0, 0, BLOCK * 2, old.ids.len()];
        let mut next = request(7, BLOCK * 2 + 5, 1);
        assert_eq!(old.hit(&next, &saved), 0);
        next.prompt.cache_salt = Some(" ".into());
        assert_eq!(old.hit(&next, &saved), 0);
        next.prompt.cache_salt = Some("".into());
        next.decoding = Decoding::new(Some(0.7), Some(42), Some(40), Some(0.9)).unwrap();
        next.decoding.min_tokens = 1;
        assert_eq!(old.hit(&next, &saved), next.prompt.ids.len());
        next.score = true;
        assert_eq!(old.hit(&next, &saved), 0);
        next.score = false;
        for (len, expected) in [
            (BLOCK * 3, BLOCK * 2),
            (BLOCK * 2, BLOCK * 2),
            (BLOCK * 2 - 1, 0),
            (BLOCK, 0),
        ] {
            next.prompt = prompt(vec![7; len], Some(""));
            assert_eq!(old.hit(&next, &saved), expected);
        }
        let mut ids = old.ids.to_vec();
        ids[BLOCK * 2] = 8;
        next.prompt = prompt(ids.clone(), Some(""));
        assert_eq!(old.hit(&next, &saved), BLOCK * 2);
        ids[BLOCK * 2 - 1] = 8;
        next.prompt = prompt(ids, Some(""));
        assert_eq!(old.hit(&next, &saved), 0);
        assert_eq!(
            prompt(vec![7; 15], None).hit(&request(7, 16, 1), &[0, 0, 0, 0, 0, 15]),
            0
        );
    }

    #[test]
    fn edited_long_prompt_reuses_the_longest_saved_window() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(1), Mock::default());
        let run = |scheduler: &mut Scheduler, model: &mut Mock, req: Request| {
            let output = queue.submit(req).unwrap();
            for _ in 0..250 {
                scheduler.step(model, &rx);
                if let Ok(chunk) = output.rx.try_recv() {
                    return chunk.unwrap().cached_tokens;
                }
            }
            panic!("prefill did not finish")
        };
        let original = || request(7, 500_000, 1);
        assert_eq!(run(&mut scheduler, &mut model, original()), 0);
        let mut edited = original();
        Arc::make_mut(&mut edited.prompt.ids)[350_000] = 8;
        // The third quintile falls in the pair ending at window 147.
        let hit = 147 * BLOCK;
        assert_eq!(run(&mut scheduler, &mut model, edited), hit);
        assert_eq!(run(&mut scheduler, &mut model, original()), hit);
        assert_eq!(run(&mut scheduler, &mut model, original()), 500_000);
        assert_eq!(
            run(&mut scheduler, &mut model, request(7, 499_712, 1)),
            499_712
        );
        assert_eq!(run(&mut scheduler, &mut model, request(7, hit, 1)), hit);
        assert_eq!(
            run(&mut scheduler, &mut model, request(7, hit - 1, 1)),
            99 * BLOCK
        );
    }

    #[test]
    fn first_pair_yields_early_when_other_work_is_known() -> Result<()> {
        for decoding in [true, false] {
            let (q, rx) = queue();
            let mut s = Scheduler::new(2);
            s.tuning.gb10_first_pair = true;
            let mut model = Mock::default();
            let first = q.submit(request(7, 2 * BLOCK, 1))?;
            let other = q.submit(if decoding {
                request(8, 46, 64)
            } else {
                request(8, 4 * BLOCK, 1)
            })?;
            if decoding {
                assert!(s.step(&mut model, &rx));
                assert_eq!(other.rx.try_recv()??.ids, [8]);
                assert!(s.step(&mut model, &rx));
                assert_eq!(model.batches.len(), 1);
            }
            assert!(s.step(&mut model, &rx));
            assert!(
                first.rx.try_recv().is_err(),
                "joined despite competing work"
            );
            let slot = usize::from(decoding);
            assert_eq!(s.slots[slot].active.as_ref().unwrap().start, BLOCK);
            drop(other);
            assert!(s.step(&mut model, &rx));
            assert!(first.rx.try_recv()??.finished);
        }
        Ok(())
    }

    #[test]
    fn scheduler_passes_the_same_prefill_boundary_to_the_model() -> Result<()> {
        let (queue, rx) = queue();
        let mut scheduler = Scheduler::new(1);
        scheduler.tuning.gb10_first_pair = true;
        let mut model = Mock::default();
        for (len, score, starts, cached) in [
            (4096, false, &[0][..], 0),
            (4096, false, &[2048], 2048),
            (4096, true, &[0, 2048], 0),
            (8193, false, &[0, 4096, 8192], 0),
            (6145, false, &[0, 2048, 6144], 0),
        ] {
            let mut req = request(if len == 4096 { 7 } else { len as u32 }, len, 1);
            req.score = score;
            if cached != 0 {
                Arc::make_mut(&mut req.prompt.ids)[cached] = 8;
            }
            model.prefills.clear();
            let output = queue.submit(req)?;
            for _ in starts {
                scheduler.step(&mut model, &rx);
            }
            let chunk = output.rx.try_recv()??;
            assert!(chunk.finished);
            assert_eq!(chunk.cached_tokens, cached);
            assert_eq!(chunk.scores.len(), if score { len } else { 0 });
            assert_eq!(
                model.prefills.iter().map(|p| p.1).collect::<Vec<_>>(),
                starts
            );
        }
        for (len, expected) in [(4096, 2048), (32768, 26624)] {
            let mut saved = Checkpoints::default();
            crate::engine::plan_checkpoints(&mut saved, 0, len);
            assert_eq!(saved.into_iter().filter(|x| *x < len).max(), Some(expected));
        }
        Ok(())
    }

    #[test]
    fn first_pair_preserves_all_planned_checkpoints_and_tails() {
        for blocks in 0..crate::CONTEXT / BLOCK {
            for tail in [0, 1, BLOCK - 1] {
                let len = blocks * BLOCK + tail;
                if len == 0 {
                    continue;
                }
                let regular = prefill_end(0, len);
                assert_eq!(prefill_boundary(0, len, false, false), regular);
                assert_eq!(prefill_boundary(0, len, true, true), regular);
                let paired = blocks > 0 && blocks.is_multiple_of(2);
                let first = prefill_boundary(0, len, true, false);
                assert_eq!(first, if paired { 2 * BLOCK } else { regular });
                let mut saved = Checkpoints::default();
                crate::engine::plan_checkpoints(&mut saved, 0, len);
                let mut calls = 0;
                let mut pos = 0;
                while pos < len {
                    let end = prefill_boundary(pos, len, true, false);
                    assert!(end > pos && end <= len && end - pos <= 2 * BLOCK);
                    if pos > 0 {
                        assert_eq!(end, prefill_end(pos, len));
                    }
                    for at in saved.iter().filter(|&&at| pos < at && at < end) {
                        assert!(paired && *at == pos + BLOCK && end == pos + 2 * BLOCK);
                    }
                    calls += 1;
                    pos = end;
                }
                assert_eq!(calls, blocks.div_ceil(2) + usize::from(tail != 0));
                assert_eq!(prefill_boundary(len, len, true, false), len);
            }
        }
    }

    #[test]
    fn short_prompts_keep_every_window_that_fits() {
        for blocks in 1..=9 {
            let len = blocks * BLOCK + 7;
            let mut saved = Checkpoints::default();
            crate::engine::plan_checkpoints(&mut saved, 0, len);
            let mut end = 0;
            while end < len {
                end = prefill_end(end, len);
                assert!(saved.contains(&end), "{len} missed window {end}");
            }
        }
    }

    #[test]
    fn a_resume_only_keeps_banks_that_were_saved_or_visited() {
        let mut saved = Checkpoints::default();
        let mut start = 0;
        // Extending an even aligned prompt visits different pairs from a
        // fresh run. Several extensions also force the bank limit.
        for n in [
            2 * BLOCK,
            6 * BLOCK + 17,
            9 * BLOCK,
            10 * BLOCK + 1,
            270_335,
            524_287,
        ] {
            let mut available: Vec<_> = saved.into_iter().filter(|&p| p <= start).collect();
            let mut pos = start;
            while pos < n {
                pos = prefill_end(pos, n);
                available.push(pos);
            }
            crate::engine::plan_checkpoints(&mut saved, start, n);
            for (i, &length) in saved.iter().enumerate() {
                if length != 0 {
                    assert!(
                        available.contains(&length),
                        "{length} missing at {start}..{n}"
                    );
                    assert!(!saved[..i].contains(&length));
                }
            }
            start = n / BLOCK * BLOCK;
            assert!(saved.contains(&start) && saved.contains(&n));
        }
    }

    #[test]
    fn cancelling_a_resumed_fork_preserves_only_the_completed_source() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
        let len = 5 * BLOCK + 3;
        let live = queue.submit(request(7, len, 64)).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        let mut changed = request(7, len, 1);
        Arc::make_mut(&mut changed.prompt.ids)[3 * BLOCK] = 9;
        let fork = queue.submit(changed).unwrap();
        for _ in 0..=DECODE_STEPS {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(model.copies, [(0, 1, BLOCK * 3)]);
        assert!(fork.rx.try_recv().is_err());
        drop(fork);
        let again = queue.submit(request(7, len, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(again.rx.try_recv().unwrap().unwrap().cached_tokens, len);
        assert_eq!(model.copies, [(0, 1, BLOCK * 3), (0, 1, len)]);
        assert_eq!(live.rx.try_iter().count(), 1 + DECODE_STEPS);
    }

    #[test]
    fn partial_cancel_and_failed_resume_never_publish_stale_boundaries() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(2), Mock::default());
        let req = || request(7, 5 * BLOCK + 2, 1);
        let partial = queue.submit(req()).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(scheduler.choose(&request(7, BLOCK, 1)).unwrap().cached, 0);
        drop(partial);
        let ready = queue.submit(req()).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(ready.rx.try_recv().unwrap().unwrap().cached_tokens, 0);
        let mut edited = req();
        Arc::make_mut(&mut edited.prompt.ids)[3 * BLOCK] = 9;
        let failed = queue.submit(edited).unwrap();
        model.fail_prefill = true;
        scheduler.step(&mut model, &rx);
        assert!(failed.rx.try_recv().unwrap().is_err());
        assert_eq!(model.prefills.last().unwrap().1, 3 * BLOCK);
        assert_eq!(scheduler.choose(&req()).unwrap().cached, 0);
    }

    #[test]
    fn active_prompts_share_only_complete_verified_prefixes() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(3), Mock::default());
        let req = |len, limit| {
            let mut r = request(7, len, limit);
            r.prompt.cache_salt = Some("group".into());
            r
        };
        let len = BLOCK * 5 + 13;
        let live = queue.submit(req(len, 40)).unwrap();
        for _ in 0..4 {
            scheduler.step(&mut model, &rx);
        }
        assert_eq!(live.rx.try_recv().unwrap().unwrap().cached_tokens, 0);
        assert_eq!(scheduler.choose(&request(7, len, 1)).unwrap().cached, 0);
        let mut score = req(len, 1);
        score.score = true;
        assert_eq!(scheduler.choose(&score).unwrap().cached, 0);
        let exact = queue.submit(req(len, 5)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(exact.rx.try_recv().unwrap().unwrap().cached_tokens, len);
        assert_eq!(model.prefills.last().unwrap().0, 1);
        let mut fork = req(3 * BLOCK + 1, 1);
        Arc::make_mut(&mut fork.prompt.ids)[3 * BLOCK] = 10;
        let shorter = queue.submit(fork).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(
            shorter.rx.try_recv().unwrap().unwrap().cached_tokens,
            3 * BLOCK
        );
        assert_eq!(model.prefills.last().unwrap().0, 2);
        // A shorter idle hit must not win over a longer active one.
        assert_eq!(scheduler.choose(&req(len, 1)).unwrap().cached, len);
        assert_eq!(model.copies, [(0, 1, len), (0, 2, BLOCK * 3)]);
        drop(live);
        drop(exact);
        let again = queue.submit(req(len, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert_eq!(again.rx.try_recv().unwrap().unwrap().cached_tokens, len);
    }

    #[test]
    fn eviction_considers_recomputation_cost_then_age() {
        let (queue, rx) = queue();
        let (mut scheduler, mut model) = (Scheduler::new(3), Mock::default());
        let long = queue.submit(request(7, BLOCK * 9, 1)).unwrap();
        for _ in 0..5 {
            scheduler.step(&mut model, &rx);
        }
        assert!(long.rx.try_recv().unwrap().unwrap().finished);
        for id in [21, 22] {
            let short = queue.submit(request(id, 1, 1)).unwrap();
            scheduler.step(&mut model, &rx);
            assert!(short.rx.try_recv().unwrap().unwrap().finished);
        }
        let miss = queue.submit(request(90, 2, 1)).unwrap();
        scheduler.step(&mut model, &rx);
        assert!(miss.rx.try_recv().unwrap().is_ok());
        assert_eq!(model.prefills.last().unwrap().0, 1);
        assert_eq!(scheduler.choose(&request(21, 1, 1)).unwrap().cached, 0);
        assert_eq!(
            scheduler.choose(&request(7, BLOCK * 9, 1)).unwrap().cached,
            BLOCK * 9
        );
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
        assert_eq!(
            scheduler.choose(&request(7, BLOCK + 1, 1)).unwrap().cached,
            0
        );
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
        assert_eq!(scheduler.choose(&request(7, 1, 1)).unwrap().cached, 0);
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
        assert_eq!(scheduler.choose(&request(8, 2, 1)).unwrap().cached, 0);
        assert_eq!(scheduler.choose(&request(9, 2, 1)).unwrap().cached, 0);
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
        req.decoding.min_tokens = 3;
        let output = queue.submit(req).unwrap();
        scheduler.step(&mut model, &rx);
        scheduler.step(&mut model, &rx);
        assert!(!output.rx.try_recv().unwrap().unwrap().finished);
        let last = output.rx.try_recv().unwrap().unwrap();
        assert_eq!(last.ids, [EOS, EOS]);
        assert!(last.finished);
    }
}
