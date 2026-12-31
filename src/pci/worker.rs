/* SPDX-License-Identifier: MIT */

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::Duration;

use vfio_user::{DmaMapFlags, DmaUnmapFlags, Server, ServerBackend};

use super::{Device, Profile};

struct State {
    device: Device,
    stopping: bool,
}

struct Endpoint {
    state: Mutex<State>,
    wake: Condvar,
    request_pending: AtomicBool,
}

impl State {
    fn has_gpu_work(&self) -> bool {
        self.device
            .fsp
            .as_ref()
            .is_some_and(|fsp| fsp.has_gpu_work())
            || (self.device.software_interrupt.asserted()
                && self.device.intx_unmask_event.is_some())
    }

    fn scheduled_job_count(&self) -> usize {
        self.device
            .fsp
            .as_ref()
            .map_or(0, |fsp| fsp.scheduled_job_count())
    }

    fn step_gpu_work(&mut self, request_pending: &AtomicBool) -> bool {
        if let Err(error) = self.device.poll_intx_events() {
            log::warn!("GPU INTx resample failed: {error}");
        }
        let mut progress = false;
        if let Some(fsp) = self.device.fsp.as_mut() {
            progress = fsp.step_gpu_work(&self.device.dma, request_pending);
            if fsp.take_replayable_fault_interrupt() {
                self.device.software_interrupt.raise_fault();
            }
            self.device
                .software_interrupt
                .set_gsp_status(fsp.status_interrupt_pending());
        }
        if let Err(error) = self.device.signal_software_interrupt() {
            log::warn!("GPU interrupt delivery failed: {error}");
        }
        progress
    }
}

impl Endpoint {
    fn request<T>(&self, operation: impl FnOnce(&mut Device) -> io::Result<T>) -> io::Result<T> {
        self.request_pending.store(true, Ordering::Release);
        let mut state = self.state.lock().unwrap();
        let result = operation(&mut state.device);
        self.request_pending.store(false, Ordering::Release);
        self.wake.notify_one();
        result
    }

    fn process_work(&self) {
        let mut stalled_jobs = 0;
        loop {
            let state = self.state.lock().unwrap();
            let mut state = self
                .wake
                .wait_while(state, |state| {
                    !state.stopping
                        && (!state.has_gpu_work() || self.request_pending.load(Ordering::Acquire))
                })
                .unwrap();
            if state.stopping {
                return;
            }
            // Each bounded slice releases the lock. A pending VFIO request
            // blocks the next slice through the wait predicate above.
            if state.step_gpu_work(&self.request_pending) {
                stalled_jobs = 0;
            } else {
                stalled_jobs += 1;
                // The GSP rotates scheduled channels. Try each channel once
                // before sleeping, since another channel may satisfy an acquire.
                if stalled_jobs < state.scheduled_job_count().max(1) {
                    continue;
                }
                stalled_jobs = 0;
                // A GPU or an mmap writer on another endpoint may satisfy an
                // acquire without a request on this endpoint's socket.
                let (state, _) = self
                    .wake
                    .wait_timeout(state, Duration::from_millis(1))
                    .unwrap();
                drop(state);
            }
        }
    }
}

pub(crate) fn serve(server: Server, mut device: Device) -> io::Result<()> {
    if !matches!(device.profile, Profile::Nvidia(model) if model.has_compute_channels()) {
        return server.run(&mut device).map_err(io::Error::other);
    }

    let endpoint = Endpoint {
        state: Mutex::new(State {
            device,
            stopping: false,
        }),
        wake: Condvar::new(),
        request_pending: AtomicBool::new(false),
    };
    thread::scope(|scope| {
        let worker = thread::Builder::new()
            .name("gpu-work".into())
            .spawn_scoped(scope, || endpoint.process_work())?;
        let result = server
            .run(&mut Backend(&endpoint))
            .map_err(io::Error::other);
        endpoint.state.lock().unwrap().stopping = true;
        endpoint.wake.notify_one();
        worker
            .join()
            .map_err(|_| io::Error::other("GPU worker stopped unexpectedly"))?;
        result
    })
}

struct Backend<'a>(&'a Endpoint);

impl ServerBackend for Backend<'_> {
    fn region_read(&mut self, region: u32, offset: u64, data: &mut [u8]) -> io::Result<()> {
        self.0
            .request(|device| device.region_read(region, offset, data))
    }

    fn region_write(&mut self, region: u32, offset: u64, data: &[u8]) -> io::Result<()> {
        self.0
            .request(|device| device.region_write(region, offset, data))
    }

    fn dma_map(
        &mut self,
        flags: DmaMapFlags,
        offset: u64,
        address: u64,
        size: u64,
        file: Option<File>,
    ) -> io::Result<()> {
        self.0
            .request(|device| device.dma_map(flags, offset, address, size, file))
    }

    fn dma_unmap(&mut self, flags: DmaUnmapFlags, address: u64, size: u64) -> io::Result<()> {
        self.0
            .request(|device| device.dma_unmap(flags, address, size))
    }

    fn reset(&mut self) -> io::Result<()> {
        self.0.request(Device::reset)
    }

    fn set_irqs(
        &mut self,
        index: u32,
        flags: u32,
        start: u32,
        count: u32,
        fds: Vec<File>,
    ) -> io::Result<()> {
        self.0
            .request(|device| device.set_irqs(index, flags, start, count, fds))
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc;

    use vfio_user::Client;

    use super::*;
    use crate::gpu::Model;
    use crate::pci::BAR0_WINDOW_BASE_REGISTER;

    #[test]
    fn vfio_reset_clears_gpu_state_and_disconnect_stops_worker() {
        let model = Model::RTX_5090;
        let device = Device::new(Profile::Nvidia(model), model.identity()).unwrap();
        std::fs::create_dir_all("build").unwrap();
        let socket = PathBuf::from(format!("build/vfio-worker-{}.sock", std::process::id()));
        let server = Server::new(&socket, true, device.irqs(), device.regions()).unwrap();
        let (finished, result) = mpsc::channel();
        let worker = thread::spawn(move || {
            finished.send(serve(server, device)).unwrap();
        });

        let mut client = Client::new(&socket).unwrap();
        let mut selector = [0; 4];
        client
            .region_write(0, BAR0_WINDOW_BASE_REGISTER, &1u32.to_le_bytes())
            .unwrap();
        client
            .region_read(0, BAR0_WINDOW_BASE_REGISTER, &mut selector)
            .unwrap();
        assert_eq!(u32::from_le_bytes(selector), 1);

        client.reset().unwrap();
        client
            .region_read(0, BAR0_WINDOW_BASE_REGISTER, &mut selector)
            .unwrap();
        assert_eq!(u32::from_le_bytes(selector), 0);
        drop(client);

        result
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap();
        worker.join().unwrap();
    }
}
