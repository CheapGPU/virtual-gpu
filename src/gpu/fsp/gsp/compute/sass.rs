/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;
use std::io;

use super::super::invalid;
use super::Memory;

const INSTRUCTION_BYTES: u64 = 16;
const MAX_INSTRUCTIONS_PER_THREAD: usize = 1024;
// Keep doorbell servicing bounded because it runs on the VFIO request thread.
const MAX_INSTRUCTIONS_PER_GRID: usize = 1 << 20;
const ZERO_REGISTER: u8 = 255;
const UNIFORM_ZERO_REGISTER: usize = 63;

#[derive(Clone, Copy)]
enum Instruction {
    LoadConstant {
        dst: u8,
        offset: u32,
        width: usize,
        uniform: bool,
    },
    ReadThreadX(u8),
    ReadBlockX(u8),
    Move(u8, u8),
    MultiplyAdd {
        dst: u8,
        multiplicand: u8,
        immediate: u32,
        addend: u8,
    },
    MultiplyAddWide {
        dst: u8,
        multiplicand: u8,
        immediate: u32,
        addend: u8,
    },
    Add3 {
        dst: u8,
        operands: [u8; 3],
    },
    AddUniform {
        dst: u8,
        left: u8,
        right: u8,
        carry_in: bool,
    },
    AddWideUniform {
        dst: u8,
        left: u8,
        right: u8,
    },
    ShiftLeftHigh {
        dst: u8,
        low: u8,
        high: u8,
        shift: u32,
    },
    CompareUnsigned {
        left: u8,
        right: u8,
        extended: bool,
    },
    CompareWideUnsigned {
        left: u8,
        right: u8,
    },
    LoadGlobal {
        dst: u8,
        address: u8,
        descriptor: u8,
    },
    StoreGlobal {
        src: u8,
        address: u8,
        descriptor: u8,
    },
    ExitIfPredicate,
    Exit,
}

impl Instruction {
    fn decode(low: u64, high: u64) -> io::Result<Self> {
        // These encodings use the unconditional predicate and ignore the
        // scoreboard fields in the upper word on the synchronous executor.
        let opcode = low as u16;
        let dst = (low >> 16) as u8;
        let src = (low >> 24) as u8;
        let operand = (low >> 32) as u32;
        let mode = high as u32;
        let instruction = match opcode {
            0x7b82 if src == ZERO_REGISTER && operand & 0x3f == 0 => {
                let width = match mode {
                    0x800 => 4,
                    0xa00 => 8,
                    _ => return Err(invalid("Unsupported constant load mode")),
                };
                Self::LoadConstant {
                    dst,
                    offset: operand >> 6,
                    width,
                    uniform: false,
                }
            }
            0x7ab9 if src == 0 && operand & 0x3f == 0 && mode == 0xa00 => Self::LoadConstant {
                dst,
                offset: operand >> 6,
                width: 8,
                uniform: true,
            },
            0x77ac if src == ZERO_REGISTER && operand & 0x1f == 0 => {
                let width = match mode {
                    0x0800_0a00 => 8,
                    0x0800_0c00 => 16,
                    _ => return Err(invalid("Unsupported uniform constant load mode")),
                };
                Self::LoadConstant {
                    dst,
                    offset: operand >> 5,
                    width,
                    uniform: true,
                }
            }
            0x7919 if mode == 0x2100 && src == 0 && operand == 0 => Self::ReadThreadX(dst),
            0x7919 if mode == 0x2500 && src == 0 && operand == 0 => Self::ReadBlockX(dst),
            0x7224
                if (src == ZERO_REGISTER || operand == u32::from(ZERO_REGISTER))
                    && operand < 256
                    && mode & !0xff == 0x078e_0000 =>
            {
                Self::Move(dst, mode as u8)
            }
            // HFMA2 Rdst, -RZ, RZ, 0, 0 clears both halves of Rdst.
            0x7431 if src == ZERO_REGISTER && operand == 0 && mode == 0x1ff => {
                Self::Move(dst, ZERO_REGISTER)
            }
            0x7824 if mode & !0xff == 0x078e_0000 => Self::MultiplyAdd {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
            },
            0x7825 if mode & !0xff == 0x078e_0000 => Self::MultiplyAddWide {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
            },
            0x7235 if mode == 0x078e_0000 && operand < 256 => Self::Add3 {
                dst,
                operands: [src, operand as u8, ZERO_REGISTER],
            },
            0x7210 if mode & !0xff == 0x07ff_e000 && operand < 256 => Self::Add3 {
                dst,
                operands: [src, operand as u8, mode as u8],
            },
            0x7c10 if matches!(mode, 0x0ff1_e0ff | 0x087f_e4ff) && operand < 64 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: operand as u8,
                    carry_in: mode == 0x087f_e4ff,
                }
            }
            0x7c35 if mode == 0x0f8e_0200 && operand < 64 => Self::AddWideUniform {
                dst,
                left: src,
                right: operand as u8,
            },
            0x7819 if mode & !0xff == 0x0001_0200 && operand < 64 => Self::ShiftLeftHigh {
                dst,
                low: src,
                high: mode as u8,
                shift: operand,
            },
            0x7c0c if matches!(mode, 0x0bf0_6070 | 0x0bf0_6100) && dst == 0 && operand < 64 => {
                Self::CompareUnsigned {
                    left: src,
                    right: operand as u8,
                    extended: mode == 0x0bf0_6100,
                }
            }
            0x7c0c if mode == 0x0bf1_6070 && dst == 0 && operand < 64 => {
                Self::CompareWideUnsigned {
                    left: src,
                    right: operand as u8,
                }
            }
            0x7981 if matches!(mode, 0x0c1e_1900 | 0x0c1e_f900) && operand < 64 => {
                Self::LoadGlobal {
                    dst,
                    address: src,
                    descriptor: operand as u8,
                }
            }
            0x7986 if mode & !0xff == 0x0c10_1900 && dst == 0 && operand < 256 => {
                Self::StoreGlobal {
                    src: operand as u8,
                    address: src,
                    descriptor: mode as u8,
                }
            }
            0x794d if low == 0x794d && mode == 0x0380_0000 => Self::Exit,
            0x094d if low == 0x094d && mode == 0x0380_0000 => Self::ExitIfPredicate,
            _ => {
                log::debug!("Unsupported SASS instruction opcode={opcode:#06x}, mode={mode:#010x}");
                return Err(invalid("Unsupported shader instruction"));
            }
        };
        Ok(instruction)
    }
}

pub(super) fn run_grid(
    memory: &Memory,
    program: u64,
    constant: &[u8],
    blocks: u32,
    threads: u32,
) -> io::Result<BTreeMap<u64, u32>> {
    let mut instructions = Vec::new();
    for index in 0..MAX_INSTRUCTIONS_PER_THREAD as u64 {
        let mut bytes = [0; INSTRUCTION_BYTES as usize];
        let address = program
            .checked_add(index * INSTRUCTION_BYTES)
            .ok_or_else(|| invalid("shader address wraps"))?;
        memory.read(address, &mut bytes)?;
        let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let high = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let instruction = Instruction::decode(low, high)?;
        if matches!(instruction, Instruction::Exit) {
            break;
        }
        instructions.push(instruction);
        if index + 1 == MAX_INSTRUCTIONS_PER_THREAD as u64 {
            return Err(invalid("shader has no bounded exit"));
        }
    }
    if u64::from(blocks) * u64::from(threads)
        > (MAX_INSTRUCTIONS_PER_GRID / instructions.len().max(1)) as u64
    {
        return Err(invalid("grid exceeds the software execution budget"));
    }

    // Keep stores private until the program and all its translated accesses
    // have been checked. No semaphore is signaled for a rejected grid.
    let mut writes = BTreeMap::new();
    for block in 0..blocks {
        for thread in 0..threads {
            execute_thread(&instructions, block, thread, constant, memory, &mut writes)?;
        }
    }
    Ok(writes)
}

fn constant_bytes(constant: &[u8], offset: u32, width: usize) -> io::Result<&[u8]> {
    let offset = offset as usize;
    constant
        .get(offset..offset + width)
        .ok_or_else(|| invalid("constant load exceeds its buffer"))
}

fn constant_value(constant: &[u8], offset: u32, width: usize) -> io::Result<u64> {
    let bytes = constant_bytes(constant, offset, width)?;
    let mut value = [0; 8];
    value[..width].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}

fn pair(registers: &[u32], index: u8) -> io::Result<u64> {
    if index == ZERO_REGISTER && registers.len() == 256 {
        return Ok(0);
    }
    let index = usize::from(index);
    if index % 2 != 0 || index + 1 >= registers.len() {
        return Err(invalid("Invalid source register pair"));
    }
    Ok(u64::from(registers[index]) | (u64::from(registers[index + 1]) << 32))
}

fn set_pair(registers: &mut [u32], index: u8, value: u64) -> io::Result<()> {
    let index = usize::from(index);
    if index % 2 != 0 || index + 1 >= registers.len() {
        return Err(invalid("Invalid destination register pair"));
    }
    registers[index] = value as u32;
    registers[index + 1] = (value >> 32) as u32;
    Ok(())
}

fn global_address(
    registers: &[u32],
    uniform: &[u32],
    address: u8,
    descriptor: u8,
) -> io::Result<u64> {
    // The stock driver supplies the flat global descriptor in constant bank 0.
    // This mode uses the complete virtual address in the general register pair.
    if pair(uniform, descriptor)? != 0 {
        return Err(invalid("Unsupported global memory descriptor"));
    }
    let address = pair(registers, address)?;
    if !address.is_multiple_of(4) {
        return Err(invalid("Unaligned global address"));
    }
    Ok(address)
}

fn execute_thread(
    instructions: &[Instruction],
    block: u32,
    thread: u32,
    constant: &[u8],
    memory: &Memory,
    writes: &mut BTreeMap<u64, u32>,
) -> io::Result<()> {
    let mut registers = [0u32; 256];
    let mut uniform = [0u32; 64];
    let mut predicate = false;
    for instruction in instructions {
        match *instruction {
            Instruction::LoadConstant {
                dst,
                offset,
                width,
                uniform: true,
            } => {
                let start = usize::from(dst);
                let words = width / 4;
                if start % words != 0 || start + words > uniform.len() {
                    return Err(invalid("Invalid uniform destination register"));
                }
                for (register, bytes) in uniform[start..start + words]
                    .iter_mut()
                    .zip(constant_bytes(constant, offset, width)?.chunks_exact(4))
                {
                    *register = u32::from_le_bytes(bytes.try_into().unwrap());
                }
            }
            Instruction::LoadConstant {
                dst,
                offset,
                width,
                uniform: false,
            } => {
                let value = constant_value(constant, offset, width)?;
                if width == 8 {
                    set_pair(&mut registers, dst, value)?;
                } else {
                    registers[usize::from(dst)] = value as u32;
                }
            }
            Instruction::ReadThreadX(dst) => registers[usize::from(dst)] = thread,
            Instruction::ReadBlockX(dst) => registers[usize::from(dst)] = block,
            Instruction::Move(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)]
            }
            Instruction::MultiplyAdd {
                dst,
                multiplicand,
                immediate,
                addend,
            } => {
                registers[usize::from(dst)] = registers[usize::from(multiplicand)]
                    .wrapping_mul(immediate)
                    .wrapping_add(registers[usize::from(addend)]);
            }
            Instruction::MultiplyAddWide {
                dst,
                multiplicand,
                immediate,
                addend,
            } => {
                let product =
                    u64::from(registers[usize::from(multiplicand)]) * u64::from(immediate);
                let value = product.wrapping_add(pair(&registers, addend)?);
                set_pair(&mut registers, dst, value)?;
            }
            Instruction::Add3 { dst, operands } => {
                registers[usize::from(dst)] = operands
                    .into_iter()
                    .map(|reg| registers[usize::from(reg)])
                    .fold(0u32, u32::wrapping_add);
            }
            Instruction::AddUniform {
                dst,
                left,
                right,
                carry_in,
            } => {
                let (value, carry) =
                    registers[usize::from(left)].overflowing_add(uniform[usize::from(right)]);
                if carry_in {
                    registers[usize::from(dst)] = value.wrapping_add(u32::from(predicate));
                } else {
                    registers[usize::from(dst)] = value;
                    predicate = carry;
                }
            }
            Instruction::AddWideUniform { dst, left, right } => {
                let value = pair(&registers, left)?.wrapping_add(pair(&uniform, right)?);
                set_pair(&mut registers, dst, value)?;
            }
            Instruction::ShiftLeftHigh {
                dst,
                low,
                high,
                shift,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                registers[usize::from(dst)] = ((value << shift) >> 32) as u32;
            }
            Instruction::CompareUnsigned {
                left,
                right,
                extended,
            } => {
                let left = registers[usize::from(left)];
                let right = uniform[usize::from(right)];
                predicate = if extended {
                    left > right || (left == right && predicate)
                } else {
                    left >= right
                };
            }
            Instruction::CompareWideUnsigned { left, right } => {
                predicate = pair(&registers, left)? >= pair(&uniform, right)?;
            }
            Instruction::LoadGlobal {
                dst,
                address,
                descriptor,
            } => {
                let address = global_address(&registers, &uniform, address, descriptor)?;
                let value = if let Some(value) = writes.get(&address) {
                    *value
                } else {
                    let mut bytes = [0; 4];
                    memory.read(address, &mut bytes)?;
                    u32::from_le_bytes(bytes)
                };
                registers[usize::from(dst)] = value;
            }
            Instruction::StoreGlobal {
                src,
                address,
                descriptor,
            } => {
                let address = global_address(&registers, &uniform, address, descriptor)?;
                memory.check_write(address, 4)?;
                writes.insert(address, registers[usize::from(src)]);
            }
            Instruction::ExitIfPredicate if predicate => return Ok(()),
            Instruction::ExitIfPredicate => {}
            Instruction::Exit => unreachable!(),
        }
        registers[usize::from(ZERO_REGISTER)] = 0;
        uniform[UNIFORM_ZERO_REGISTER] = 0;
    }
    Ok(())
}
