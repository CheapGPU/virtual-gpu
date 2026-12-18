/* SPDX-License-Identifier: MIT */

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::io;
use std::path::Path;
use std::process::ExitCode;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

mod atomic_memory;
mod cx7;
mod dma;
mod fabric;
mod gpu;
mod nvswitch;
mod pci;

use cx7::Cx7;
use fabric::{
    management::{ManagementPort, Qm3Subnet},
    Hgx, HgxFabric,
};
use gpu::Model;
use nvswitch::Ls10;
use pci::{Device, PciIdentity, Profile};

fn parse_hex<T>(value: &OsStr) -> io::Result<T>
where
    T: TryFrom<u32>,
{
    let error = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid PCI value: {value:?}"),
        )
    };
    let value = value.to_str().ok_or_else(error)?.trim_start();
    let value = value.strip_prefix('+').unwrap_or(value);
    let digits = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    T::try_from(u32::from_str_radix(digits, 16).map_err(|_| error())?).map_err(|_| error())
}

fn run_fabric(directory: &Path, layout: Hgx) -> Result<(), Box<dyn std::error::Error>> {
    let board = Arc::new(HgxFabric::new(layout));
    let model = layout.gpu_model();
    let subnet =
        (!layout.uses_ls10()).then(|| Arc::new(Mutex::new(Qm3Subnet::new(Arc::clone(&board)))));
    let gpu_count = layout.gpu_count();
    let count = gpu_count + layout.switch_count();
    let mut endpoints = Vec::with_capacity(count);
    for index in 0..count {
        let device = if index < gpu_count {
            let mut gpu = Device::new(Profile::Nvidia(model), model.identity())?;
            gpu.connect_gpu(board.gpu(index));
            gpu
        } else {
            let switch = board.switch(index - gpu_count);
            if layout.uses_ls10() {
                let mut device = Device::new(Profile::Ls10, Ls10::IDENTITY)?;
                device.connect_switch(switch);
                device
            } else {
                let mut device = Device::new(Profile::Cx7, Cx7::IDENTITY)?;
                let management = ManagementPort::Qm3 {
                    subnet: Arc::clone(subnet.as_ref().unwrap()),
                    index: index - gpu_count,
                };
                device.connect_management(switch, management)?;
                device
            }
        };
        let socket = directory.join(format!("card{}.sock", index + 1));
        let server = vfio_user::Server::new(&socket, true, device.irqs(), device.regions())?;
        endpoints.push((server, device));
    }

    serve_endpoints(endpoints, "HGX")
}

fn run_cx7_pair(directory: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut endpoints = Vec::with_capacity(2);
    for (index, cx7) in Cx7::pair().into_iter().enumerate() {
        let mut device = Device::new(Profile::Cx7, Cx7::IDENTITY)?;
        device.attach_cx7(cx7);
        let socket = directory.join(format!("card{}.sock", index + 1));
        let server = vfio_user::Server::new(&socket, true, device.irqs(), device.regions())?;
        endpoints.push((server, device));
    }
    serve_endpoints(endpoints, "CX7 pair")
}

fn serve_endpoints(
    endpoints: Vec<(vfio_user::Server, Device)>,
    group: &'static str,
) -> Result<(), Box<dyn std::error::Error>> {
    let (outcomes, results) = mpsc::channel();
    for (index, (server, device)) in endpoints.into_iter().enumerate() {
        let outcome = outcomes.clone();
        thread::Builder::new()
            .name(format!("{group}-pci-{}", index + 1))
            .spawn(move || {
                let result = pci::serve(server, device).map_err(|error| {
                    io::Error::other(format!("{group} PCI device {}: {error}", index + 1))
                });
                let _ = outcome.send(result);
            })?;
    }
    drop(outcomes);
    for result in results {
        result?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    // Only the endpoint's owner may connect to the device server.
    rustix::process::umask(rustix::fs::Mode::RWXG | rustix::fs::Mode::RWXO);
    let (socket, profile, identity) = match args.as_slice() {
        [flag, socket] if flag == "--gb202" => (
            socket,
            Profile::Nvidia(Model::RTX_5090),
            Model::RTX_5090.identity(),
        ),
        [flag, socket] if flag == "--rtx-pro-6000-server" => (
            socket,
            Profile::Nvidia(Model::RTX_PRO_6000_SERVER),
            Model::RTX_PRO_6000_SERVER.identity(),
        ),
        [flag, socket] if flag == "--rtx-pro-6000-workstation" => (
            socket,
            Profile::Nvidia(Model::RTX_PRO_6000_WORKSTATION),
            Model::RTX_PRO_6000_WORKSTATION.identity(),
        ),
        [flag, socket] if flag == "--gr100" => (
            socket,
            Profile::Nvidia(Model::Gr100),
            Model::Gr100.identity(),
        ),
        [flag, socket] if flag == "--gh100" => (
            socket,
            Profile::Nvidia(Model::H100_SXM),
            Model::H100_SXM.identity(),
        ),
        [flag, socket] if flag == "--h100-pcie" => (
            socket,
            Profile::Nvidia(Model::H100_PCIE),
            Model::H100_PCIE.identity(),
        ),
        [flag, socket] if flag == "--h200-sxm" => (
            socket,
            Profile::Nvidia(Model::H200_SXM),
            Model::H200_SXM.identity(),
        ),
        [flag, socket] if flag == "--gb100" => (
            socket,
            Profile::Nvidia(Model::Gb100),
            Model::Gb100.identity(),
        ),
        [flag, socket] if flag == "--gb102" => (
            socket,
            Profile::Nvidia(Model::Gb110),
            Model::Gb110.identity(),
        ),
        [flag, directory] if flag == "--hgx-h100" => {
            return run_fabric(Path::new(directory), Hgx::H100);
        }
        [flag, directory] if flag == "--hgx-h200" => {
            return run_fabric(Path::new(directory), Hgx::H200);
        }
        [flag, directory] if flag == "--hgx-b200" => {
            return run_fabric(Path::new(directory), Hgx::B200);
        }
        [flag, directory] if flag == "--hgx-b300" => {
            return run_fabric(Path::new(directory), Hgx::B300);
        }
        [flag, directory] if flag == "--gr100-nvlink" => {
            return run_fabric(Path::new(directory), Hgx::Gr100);
        }
        [flag, directory] if flag == "--cx7-pair" => {
            return run_cx7_pair(Path::new(directory));
        }
        [flag, socket] if flag == "--ls10" => (socket, Profile::Ls10, Ls10::IDENTITY),
        [flag, socket] if flag == "--cx7-bridge" => (socket, Profile::Cx7, Cx7::IDENTITY),
        [socket, vendor, device, class] => {
            let identity = PciIdentity {
                vendor: parse_hex(vendor)?,
                device: parse_hex(device)?,
                class: parse_hex(class)?,
            };
            if !(1..u16::MAX).contains(&identity.vendor) || identity.class > 0xff_ffff {
                return Err(
                    io::Error::new(io::ErrorKind::InvalidInput, "Invalid PCI identity").into(),
                );
            }
            (socket, Profile::Fixture, identity)
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Usage: virtual-gpu SOCKET VENDOR_ID DEVICE_ID CLASS_CODE\n       virtual-gpu --gb202|--gb100|--gb102|--gh100|--h100-pcie|--h200-sxm|--gr100|--rtx-pro-6000-server|--rtx-pro-6000-workstation|--ls10|--cx7-bridge SOCKET\n       virtual-gpu --hgx-h100|--hgx-h200|--hgx-b200|--hgx-b300|--gr100-nvlink|--cx7-pair SOCKET_DIRECTORY",
            )
            .into());
        }
    };

    let device = Device::new(profile, identity)?;
    let server = vfio_user::Server::new(Path::new(socket), true, device.irqs(), device.regions())?;
    pci::serve(server, device)?;
    Ok(())
}

fn main() -> ExitCode {
    env_logger::init();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("virtual-gpu: {error}");
            ExitCode::FAILURE
        }
    }
}
