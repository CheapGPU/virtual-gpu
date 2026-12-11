/* SPDX-License-Identifier: MIT */

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::io;
use std::path::Path;
use std::process::ExitCode;

mod dma;
mod gpu;
mod nvswitch;
mod pci;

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

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (socket, profile, identity) = match args.as_slice() {
        [flag, socket] if flag == "--gb202" => (
            socket,
            Profile::Nvidia(Model::Gb202),
            Model::Gb202.identity(),
        ),
        [flag, socket] if flag == "--gh100" => (
            socket,
            Profile::Nvidia(Model::Gh100),
            Model::Gh100.identity(),
        ),
        [flag, socket] if flag == "--ls10" => (socket, Profile::Ls10, Ls10::IDENTITY),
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
                "Usage: virtual-gpu SOCKET VENDOR_ID DEVICE_ID CLASS_CODE\n       virtual-gpu --gb202|--gh100|--ls10 SOCKET",
            )
            .into());
        }
    };

    // Only the endpoint's owner may connect to the device server.
    rustix::process::umask(rustix::fs::Mode::RWXG | rustix::fs::Mode::RWXO);
    let mut device = Device::new(profile, identity)?;
    let server = vfio_user::Server::new(Path::new(socket), true, device.irqs(), device.regions())?;
    server.run(&mut device)?;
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
