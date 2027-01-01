/* SPDX-License-Identifier: MIT */

use std::io::{self, ErrorKind};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use super::{
    invalid, Grid, Memory, SerialStop, StorePublication, WorkSlice, INSTRUCTION_BYTES, WARP_THREADS,
};

// Claim 16 warps at a time to amortize the shared counter while keeping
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

        let workers = self.parallel_workers.as_mut().unwrap();
        let active = workers
            .iter()
            .filter(|worker| worker.block < worker.blocks)
            .count();
        if active == 0 {
            self.block = self.blocks;
            return Ok(true);
        }
        if self.remaining == 0 {
            return Err(invalid("shader exceeds the per-grid execution budget"));
        }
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
        let mut quotas = vec![0; workers.len()];
        let mut rank = 0;
        for (quota, worker) in quotas.iter_mut().zip(workers.iter()) {
            if worker.block < worker.blocks {
                *quota = reserved / active + usize::from(rank < reserved % active);
                rank += 1;
            }
        }
        let outcomes: Vec<_> = workers
            .par_iter_mut()
            .zip(quotas)
            .map(|(worker, mut quota)| {
                let mut consumed = 0;
                loop {
                    let mut left = quota;
                    let result = worker.step_serial(memory, &mut left, pending);
                    consumed += quota - left;
                    if reserved == total || !matches!(result, Ok(SerialStop::QuotaExhausted)) {
                        break (result, consumed);
                    }
                    // Only the slot ranges need to be disjoint. Worker state
                    // stays local and Rayon joins all workers before publication.
                    let start = next.fetch_add(CLAIM_SLOTS, Ordering::Relaxed);
                    quota = total.saturating_sub(start).min(CLAIM_SLOTS);
                    if quota == 0 {
                        break (result, consumed);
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
