/* SPDX-License-Identifier: MIT */

use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use super::{
    Grid, Memory, SerialStop, StorePublication, WorkSlice, INSTRUCTION_BYTES, WARP_THREADS,
};

// Start with 16 warps per claim to amortize the shared counter while keeping
// expensive instructions from holding up a whole service slice.
const CLAIM_SLOTS: usize = 16 * WARP_THREADS;

impl Grid {
    pub(super) fn start_parallel_workers(&mut self) -> io::Result<()> {
        let cluster_size = self.ctas.len();
        let clusters = self.blocks as usize / cluster_size;
        // Amortize dispatch and instruction caches over at least 16 clusters
        // per worker. A larger Rayon pool must not serialize the same grid.
        let workers = (clusters / 16).min(rayon::current_num_threads());
        if workers < 2 {
            return Ok(());
        }
        let next = Arc::new(AtomicU32::new((workers * cluster_size) as u32));
        let program = self.entry as u64 * INSTRUCTION_BYTES;
        let mut states = Vec::with_capacity(workers);
        for worker_index in 0..workers {
            let mut state = Self::new(
                program,
                self.constants.clone(),
                self.grid_dimensions,
                self.block_dimensions,
                self.ctas[0].shared.len(),
                self.cluster_dimensions,
            )?
            .with_texture_headers(self.texture_headers, self.texture_header_version);
            state.thread_local_memory = self.thread_local_memory;
            state.parallel_worker = true;
            // The coordinator alone grants windows and charges every worker's
            // consumption. A busy worker may spend more than the first window.
            state.remaining = super::GRID_INSTRUCTION_WINDOW * super::GRID_WINDOWS as usize;
            state.next_parallel_cluster = Some(Arc::clone(&next));
            state.writes = self.writes.share();
            state.activate_cluster((worker_index * cluster_size) as u32);
            states.push(state);
        }
        self.parallel_workers = Some(states);
        Ok(())
    }

    pub(super) fn step_parallel(
        &mut self,
        memory: &Memory,
        slice: &mut WorkSlice<'_>,
    ) -> io::Result<bool> {
        let budget = &mut slice.remaining;
        if let Some(stage) = &self.parallel_publication {
            if matches!(stage, StorePublication::Validate) {
                if !self.writes.validate(memory, budget)? {
                    return Ok(false);
                }
                self.parallel_publication = Some(StorePublication::Publish);
            }
            if !self.writes.publish(memory, budget)? {
                return Ok(false);
            }
            self.parallel_publication = None;
            for worker in self.parallel_workers.as_mut().unwrap() {
                worker.store_publication = None;
            }
            if *budget == 0 {
                return Ok(false);
            }
        }

        let active = self
            .parallel_workers
            .as_ref()
            .unwrap()
            .iter()
            .filter(|worker| worker.block < worker.blocks)
            .count();
        if active == 0 {
            self.block = self.blocks;
            return Ok(true);
        }
        if self.remaining == 0 {
            self.extend_grid_budget()?;
        }
        let workers = self.parallel_workers.as_mut().unwrap();
        // A lone channel can spend one slice per active worker
        // in one Rayon dispatch. With competing channels, split one slice
        // across all workers to preserve round-robin scheduling.
        let pending = slice.parallel_until_request;
        let total = if pending.is_some() {
            budget.saturating_mul(active)
        } else {
            *budget
        }
        .min(self.remaining);
        if total == 0 {
            return Ok(false);
        }
        // Reserve progress for each worker. Only a lone channel can distribute
        // the rest on demand. Peers retain their fixed share of a single slice.
        let reserved = if pending.is_some() && active > 1 {
            total.min(active * CLAIM_SLOTS)
        } else {
            total
        };
        let next = AtomicUsize::new(reserved);
        // With about four full claims left per active worker, smaller claims
        // shorten the wait for the last worker while limiting counter traffic.
        let tail_threshold = 4 * active * CLAIM_SLOTS;
        let mut quotas = vec![0; workers.len()];
        let mut rank = 0;
        for (quota, worker) in quotas.iter_mut().zip(workers.iter()) {
            if worker.block < worker.blocks {
                *quota = reserved / active + usize::from(rank < reserved % active);
                rank += 1;
            }
        }
        // With one unfinished worker, splitting the slice wakes other
        // threads just to visit retired workers with zero quotas.
        let min_len = if active == 1 { workers.len() } else { 1 };
        let outcomes: Vec<_> = workers
            .par_iter_mut()
            .zip(quotas)
            .with_min_len(min_len)
            .map(|(worker, mut quota)| {
                let mut consumed = 0;
                let mut claim = CLAIM_SLOTS;
                loop {
                    let mut left = quota;
                    let result = worker.step_serial(memory, &mut left, pending);
                    consumed += quota - left;
                    if reserved == total || !matches!(result, Ok(SerialStop::QuotaExhausted)) {
                        break (result, consumed);
                    }
                    // Only the slot ranges need to be disjoint. Worker state
                    // stays local and Rayon joins all workers before publication.
                    let start = next.fetch_add(claim, Ordering::Relaxed);
                    let available = total.saturating_sub(start);
                    quota = available.min(claim);
                    if quota == 0 {
                        break (result, consumed);
                    }
                    // This range is already reserved. Shrink only the next claim
                    // so workers switching at different times leave no gaps.
                    if available <= tail_threshold {
                        claim = 4 * WARP_THREADS;
                    }
                }
            })
            .collect();
        let consumed: usize = outcomes.iter().map(|(_, consumed)| consumed).sum();
        // Charge every operation to the grid. The extra parallel work
        // cannot extend the slice for FIFO commands or store publication.
        *budget = budget.saturating_sub(consumed);
        self.remaining -= consumed;

        let mut blocked = false;
        for (result, _) in outcomes {
            if let Err(error) = result {
                if error.kind() == ErrorKind::WouldBlock {
                    blocked = true;
                } else {
                    return Err(error);
                }
            }
        }
        if workers
            .iter()
            .any(|worker| worker.store_publication.is_some())
        {
            self.parallel_publication = Some(StorePublication::Validate);
            return Ok(false);
        }
        if blocked {
            return Err(ErrorKind::WouldBlock.into());
        }
        if workers.iter().all(|worker| worker.block == worker.blocks) {
            self.block = self.blocks;
            return Ok(true);
        }
        Ok(false)
    }
}
