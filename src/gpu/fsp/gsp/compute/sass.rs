/* SPDX-License-Identifier: MIT */

use std::collections::BTreeMap;
use std::io;
use std::ops::Bound::{Excluded, Unbounded};

use super::super::invalid;
use super::Memory;

const INSTRUCTION_BYTES: u64 = 16;
const MAX_INSTRUCTIONS_PER_THREAD: usize = 1024;
// The stock 256 MiB initialization fill launches 32,768 blocks of 512
// threads. Its real instructions must fit while each service slice stays small.
const MAX_INSTRUCTIONS_PER_GRID: usize = 1 << 31;
const MAX_PROGRAM_INSTRUCTIONS: usize = 1024;
const STAGING_PAGE_BYTES: usize = 4096;
const WORDS_PER_PAGE: usize = STAGING_PAGE_BYTES / size_of::<u32>();
// The largest observed stock initialization grid fills 256 MiB. Uniform
// dirty words share a value per page, while mixed pages use at most 64 MiB.
const MAX_STAGED_PAGES: usize = (256 * 1024 * 1024) / STAGING_PAGE_BYTES;
const MAX_MIXED_PAGES: usize = (64 * 1024 * 1024) / STAGING_PAGE_BYTES;
const ZERO_REGISTER: u8 = 255;
const UNIFORM_ZERO_REGISTER: usize = 63;
const TRUE_PREDICATE: usize = 7;

#[derive(Clone, Copy)]
struct Decoded {
    instruction: Instruction,
    predicate: usize,
    inverted: bool,
}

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
    ReadUniformBlockId {
        dst: u8,
        axis: u8,
    },
    Move(u8, u8),
    MoveUniform(u8, u8),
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
        carry: usize,
    },
    AddUniform {
        dst: u8,
        left: u8,
        right: u8,
        carry_in: Option<usize>,
        carry_out: usize,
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
        destination: usize,
        input: usize,
        extended: bool,
        uniform: bool,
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
    UniformMultiplyAdd {
        dst: u8,
        left: u8,
        right: u8,
        addend: u8,
        wide: bool,
    },
    MultiplyWideByUniform {
        dst: u8,
        left: u8,
        right: u8,
        addend: u8,
    },
    UniformNegate {
        dst: u8,
        src: u8,
        extended: bool,
    },
    UniformFunnelShiftRight {
        dst: u8,
        low: u8,
        high: u8,
        shift: u32,
    },
    UniformAnd {
        dst: u8,
        src: u8,
        mask: u32,
    },
    UniformSelect {
        dst: u8,
        when_true: u8,
        when_false: u8,
        inverted: bool,
    },
    AddressAdd {
        dst: u8,
        src: u8,
        base: u8,
        shift: u32,
        carry: usize,
    },
    AddressAddHigh {
        dst: u8,
        low: u8,
        high: u8,
        base: u8,
        shift: u32,
        carry: usize,
    },
    MultiplyAddCarry {
        dst: u8,
        src: u8,
        immediate: u32,
        addend: u8,
        carry: usize,
    },
    Branch(i8),
    Exit,
}

impl Instruction {
    fn decode(low: u64, high: u64) -> io::Result<Decoded> {
        // A lane executes in order, so scoreboard fields need no separate
        // pipeline state. The low word carries its instruction predicate.
        let opcode = 0x7000 | (low as u16 & 0x0fff);
        let predicate = ((low >> 12) & 7) as usize;
        let inverted = low & 0x8000 != 0;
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
                    0x0800_0800 => 4,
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
            0x79c3
                if (0x2500..=0x2700).contains(&mode)
                    && mode & 0xff == 0
                    && src == 0
                    && operand == 0
                    && dst < 64 =>
            {
                Self::ReadUniformBlockId {
                    dst,
                    axis: ((mode >> 8) - 0x25) as u8,
                }
            }
            0x7c82
                if dst < 64
                    && src == 0
                    && mode == 0x0800_0000
                    && (operand < 64 || operand == 255) =>
            {
                Self::MoveUniform(dst, if operand == 255 { 63 } else { operand as u8 })
            }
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
                carry: TRUE_PREDICATE,
            },
            0x7210
                if mode & !(0x000e_0000 | 0xff) == 0x07f1_e000
                    && operand < 256
                    && (((mode >> 17) & 7) as usize == TRUE_PREDICATE
                        || mode as u8 == ZERO_REGISTER) =>
            {
                Self::Add3 {
                    dst,
                    operands: [src, operand as u8, mode as u8],
                    carry: ((mode >> 17) & 7) as usize,
                }
            }
            0x7c10 if mode & !0x000e_0000 == 0x0ff1_e0ff && operand < 64 => Self::AddUniform {
                dst,
                left: src,
                right: operand as u8,
                carry_in: None,
                carry_out: ((mode >> 17) & 7) as usize,
            },
            0x7c10 if mode & !0x0380_0000 == 0x087f_e4ff && operand < 64 => Self::AddUniform {
                dst,
                left: src,
                right: operand as u8,
                carry_in: Some(((mode >> 23) & 7) as usize),
                carry_out: TRUE_PREDICATE,
            },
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
            0x7c0c
                if matches!(mode & !0x000e_0070, 0x0bf0_6000 | 0x0bf0_6100)
                    && dst == 0
                    && operand < 64 =>
            {
                Self::CompareUnsigned {
                    left: src,
                    right: operand as u8,
                    destination: ((mode >> 17) & 7) as usize,
                    input: ((mode >> 4) & 7) as usize,
                    extended: mode & 0x100 != 0,
                    uniform: false,
                }
            }
            0x728c
                if matches!(mode & !0x000e_0070, 0x0bf0_1000 | 0x0bf0_1100)
                    && dst == 0
                    && operand < 64
                    && (src < 64 || src == ZERO_REGISTER) =>
            {
                Self::CompareUnsigned {
                    left: if src == ZERO_REGISTER { 63 } else { src },
                    right: operand as u8,
                    destination: ((mode >> 17) & 7) as usize,
                    input: ((mode >> 4) & 7) as usize,
                    extended: mode & 0x100 != 0,
                    uniform: true,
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
            0x72a5 | 0x72a4
                if dst < 64
                    && src < 64
                    && operand < 64
                    && mode & !0x3f
                        == if opcode == 0x72a5 {
                            0x0f8e_0000
                        } else {
                            0x0f8e_0200
                        } =>
            {
                Self::UniformMultiplyAdd {
                    dst,
                    left: src,
                    right: operand as u8,
                    addend: (mode & 0x3f) as u8,
                    wide: opcode == 0x72a5,
                }
            }
            0x7c25 if operand < 64 && mode & !0xff == 0x0f8e_0000 => Self::MultiplyWideByUniform {
                dst,
                left: src,
                right: operand as u8,
                addend: mode as u8,
            },
            0x7290
                if dst < 64
                    && src == ZERO_REGISTER
                    && operand & !0x3f == 0x8000_0000
                    && matches!(mode, 0x0ff1_e0ff | 0x087f_e4ff) =>
            {
                Self::UniformNegate {
                    dst,
                    src: (operand & 0x3f) as u8,
                    extended: mode == 0x087f_e4ff,
                }
            }
            0x7899 if dst < 64 && src < 64 && operand < 32 && mode & !0x3f == 0x0800_1200 => {
                Self::UniformFunnelShiftRight {
                    dst,
                    low: src,
                    high: (mode & 0x3f) as u8,
                    shift: operand,
                }
            }
            0x7892 if dst < 64 && src < 64 && mode == 0x0f8e_c0ff => Self::UniformAnd {
                dst,
                src,
                mask: operand,
            },
            0x7287
                if dst < 64
                    && src < 64
                    && (operand < 64 || operand == 255)
                    && matches!(mode, 0x0800_0000 | 0x0c00_0000) =>
            {
                Self::UniformSelect {
                    dst,
                    when_true: src,
                    when_false: if operand == 255 { 63 } else { operand as u8 },
                    inverted: mode == 0x0c00_0000,
                }
            }
            0x7c11 if operand < 64 && mode & !0x000e_f800 == 0x0f80_00ff => Self::AddressAdd {
                dst,
                src,
                base: operand as u8,
                shift: (mode >> 11) & 31,
                carry: ((mode >> 17) & 7) as usize,
            },
            0x7c11 if operand < 64 && mode & !0x0380_f8ff == 0x080f_0400 => Self::AddressAddHigh {
                dst,
                low: src,
                high: mode as u8,
                base: operand as u8,
                shift: (mode >> 11) & 31,
                carry: ((mode >> 23) & 7) as usize,
            },
            0x7c36 if operand < 64 && mode == 0x0800_0000 => Self::AddUniform {
                dst,
                left: src,
                right: operand as u8,
                carry_in: None,
                carry_out: TRUE_PREDICATE,
            },
            0x7824 if mode & !0xff == 0x000e_0600 => Self::MultiplyAddCarry {
                dst,
                src,
                immediate: operand,
                addend: mode as u8,
                carry: 0,
            },
            // This short negative displacement is in 16-byte instructions
            // relative to the following instruction.
            0x7947
                if mode == 0x0383_ffff
                    && operand == 0xffff_fffc
                    && low & 0x00c3_0000 == 0x00c0_0000 =>
            {
                Self::Branch((((low >> 18) as u8 & 0x3f) | 0xc0) as i8)
            }
            0x794d if low >> 16 == 0 && mode == 0x0380_0000 => Self::Exit,
            _ => {
                log::debug!("Unsupported SASS instruction opcode={opcode:#06x}, mode={mode:#010x}");
                return Err(invalid("Unsupported shader instruction"));
            }
        };
        Ok(Decoded {
            instruction,
            predicate,
            inverted,
        })
    }
}

pub(super) struct Grid {
    program: u64,
    instructions: Vec<Option<Decoded>>,
    constants: Vec<u8>,
    blocks: u32,
    threads: u32,
    block: u32,
    thread: u32,
    lane: Lane,
    remaining: usize,
    writes: StagedWrites,
}

impl Grid {
    pub(super) fn new(
        program: u64,
        constants: Vec<u8>,
        blocks: u32,
        threads: u32,
    ) -> io::Result<Self> {
        if u64::from(blocks) * u64::from(threads) > MAX_INSTRUCTIONS_PER_GRID as u64 {
            return Err(invalid("grid exceeds the software execution budget"));
        }
        Ok(Self {
            program,
            instructions: vec![None; MAX_PROGRAM_INSTRUCTIONS],
            constants,
            blocks,
            threads,
            block: 0,
            thread: 0,
            lane: Lane::default(),
            remaining: MAX_INSTRUCTIONS_PER_GRID,
            writes: StagedWrites::default(),
        })
    }

    pub(super) fn step(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        while self.block < self.blocks && *budget != 0 {
            if self.remaining == 0 {
                return Err(invalid("shader exceeds the per-grid execution budget"));
            }
            if self.lane.remaining == 0 {
                return Err(invalid("shader exceeds the per-thread execution budget"));
            }
            *budget -= 1;
            self.remaining -= 1;
            self.lane.remaining -= 1;

            let instruction = self.instruction(memory)?;
            self.lane.pc += 1;
            if self.lane.execute(
                instruction,
                self.block,
                self.thread,
                &self.constants,
                memory,
                &mut self.writes,
            )? {
                self.lane = Lane::default();
                self.thread += 1;
                if self.thread == self.threads {
                    self.thread = 0;
                    self.block += 1;
                }
            }
        }
        Ok(self.block == self.blocks)
    }

    fn instruction(&mut self, memory: &Memory) -> io::Result<Decoded> {
        let slot = self
            .instructions
            .get_mut(self.lane.pc)
            .ok_or_else(|| invalid("shader instruction address is outside the program window"))?;
        if let Some(instruction) = *slot {
            return Ok(instruction);
        }
        let address = self
            .program
            .checked_add(self.lane.pc as u64 * INSTRUCTION_BYTES)
            .ok_or_else(|| invalid("shader address wraps"))?;
        let mut bytes = [0; INSTRUCTION_BYTES as usize];
        memory.read(address, &mut bytes)?;
        let low = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let high = u64::from_le_bytes(bytes[8..].try_into().unwrap());
        let instruction = Instruction::decode(low, high)?;
        *slot = Some(instruction);
        Ok(instruction)
    }

    pub(super) fn validate_writes(
        &mut self,
        memory: &Memory,
        budget: &mut usize,
    ) -> io::Result<bool> {
        self.writes.validate(memory, budget)
    }

    // Commit validated stores in bounded batches before publishing completions.
    pub(super) fn publish(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        self.writes.publish(memory, budget)
    }
}

#[derive(Default)]
struct StagedWrites {
    pages: BTreeMap<u64, Box<DirtyPage>>,
    checked_through: Option<(u64, usize)>,
    mixed_pages: usize,
}

enum DirtyWords {
    Uniform(u32),
    Mixed(Box<[u32; WORDS_PER_PAGE]>),
}

struct DirtyPage {
    words: DirtyWords,
    dirty: [u64; WORDS_PER_PAGE / 64],
}

impl DirtyPage {
    fn word(&self, index: usize) -> u32 {
        match &self.words {
            DirtyWords::Uniform(word) => *word,
            DirtyWords::Mixed(words) => words[index],
        }
    }

    fn is_dirty(&self, index: usize) -> bool {
        self.dirty[index / 64] & (1 << (index % 64)) != 0
    }

    fn first_dirty(&self) -> Option<usize> {
        self.dirty.iter().enumerate().find_map(|(index, mask)| {
            (*mask != 0).then(|| index * 64 + mask.trailing_zeros() as usize)
        })
    }
}

impl StagedWrites {
    fn split(address: u64) -> (u64, usize) {
        let offset = (address as usize) & (STAGING_PAGE_BYTES - 1);
        (address - offset as u64, offset / size_of::<u32>())
    }

    fn read(&self, address: u64) -> Option<u32> {
        let (base, index) = Self::split(address);
        let page = self.pages.get(&base)?;
        page.is_dirty(index).then(|| page.word(index))
    }

    fn stage(&mut self, address: u64, value: u32) -> io::Result<()> {
        let (base, index) = Self::split(address);
        let page_limit = self.pages.len() >= MAX_STAGED_PAGES;
        let page = match self.pages.entry(base) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(_) if page_limit => {
                return Err(invalid("shader writes exceed the staging limit"));
            }
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(Box::new(DirtyPage {
                    words: DirtyWords::Uniform(value),
                    dirty: [0; WORDS_PER_PAGE / 64],
                }))
            }
        };
        if let DirtyWords::Uniform(previous) = page.words {
            if previous != value {
                if self.mixed_pages >= MAX_MIXED_PAGES {
                    return Err(invalid("shader writes exceed the mixed staging limit"));
                }
                page.words = DirtyWords::Mixed(Box::new([previous; WORDS_PER_PAGE]));
                self.mixed_pages += 1;
            }
        }
        if let DirtyWords::Mixed(words) = &mut page.words {
            words[index] = value;
        }
        page.dirty[index / 64] |= 1 << (index % 64);
        Ok(())
    }

    fn validate(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        while *budget != 0 {
            let (base, page, cursor) = match self.checked_through {
                Some((base, cursor)) if cursor < WORDS_PER_PAGE => {
                    (base, &self.pages[&base], cursor)
                }
                Some((base, _)) => {
                    let Some((&base, page)) = self.pages.range((Excluded(base), Unbounded)).next()
                    else {
                        return Ok(true);
                    };
                    (base, page, 0)
                }
                None => {
                    let Some((&base, page)) = self.pages.first_key_value() else {
                        return Ok(true);
                    };
                    (base, page, 0)
                }
            };
            let Some(start) = (cursor..WORDS_PER_PAGE).find(|&index| page.is_dirty(index)) else {
                self.checked_through = Some((base, WORDS_PER_PAGE));
                continue;
            };
            let words = (start..WORDS_PER_PAGE)
                .take((*budget).min(WORDS_PER_PAGE - start))
                .take_while(|&index| page.is_dirty(index))
                .count();
            memory.check_write(base + (start * 4) as u64, words * 4)?;
            self.checked_through = Some((base, start + words));
            *budget -= words;
        }
        Ok(false)
    }

    fn publish(&mut self, memory: &Memory, budget: &mut usize) -> io::Result<bool> {
        let mut bytes = [0; STAGING_PAGE_BYTES];
        while *budget != 0 {
            let Some(mut entry) = self.pages.first_entry() else {
                break;
            };
            let base = *entry.key();
            let page = entry.get_mut();
            let first = page.first_dirty().unwrap();
            let end = first + (*budget).min(WORDS_PER_PAGE - first);
            let mut length = 0;
            for index in first..end {
                if !page.is_dirty(index) {
                    break;
                }
                bytes[length..length + 4].copy_from_slice(&page.word(index).to_le_bytes());
                length += 4;
            }
            memory.write(base + (first * 4) as u64, &bytes[..length])?;
            let words = length / 4;
            for index in first..first + words {
                page.dirty[index / 64] &= !(1 << (index % 64));
            }
            *budget -= words;
            if page.first_dirty().is_none() {
                entry.remove();
            }
        }
        Ok(self.pages.is_empty())
    }
}

struct Lane {
    pc: usize,
    remaining: usize,
    registers: [u32; 256],
    uniform: [u32; 64],
    predicates: [bool; 8],
    uniform_predicates: [bool; 8],
}

impl Default for Lane {
    fn default() -> Self {
        Self {
            pc: 0,
            remaining: MAX_INSTRUCTIONS_PER_THREAD,
            registers: [0; 256],
            uniform: [0; 64],
            predicates: [false, false, false, false, false, false, false, true],
            uniform_predicates: [false, false, false, false, false, false, false, true],
        }
    }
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

impl Lane {
    fn execute(
        &mut self,
        decoded: Decoded,
        block: u32,
        thread: u32,
        constant: &[u8],
        memory: &Memory,
        writes: &mut StagedWrites,
    ) -> io::Result<bool> {
        if self.predicates[decoded.predicate] == decoded.inverted {
            return Ok(false);
        }
        let registers = &mut self.registers;
        let uniform = &mut self.uniform;
        let predicates = &mut self.predicates;
        let uniform_predicates = &mut self.uniform_predicates;
        match decoded.instruction {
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
                    set_pair(registers, dst, value)?;
                } else {
                    registers[usize::from(dst)] = value as u32;
                }
            }
            Instruction::ReadThreadX(dst) => registers[usize::from(dst)] = thread,
            Instruction::ReadBlockX(dst) => registers[usize::from(dst)] = block,
            Instruction::ReadUniformBlockId { dst, axis } => {
                uniform[usize::from(dst)] = if axis == 0 { block } else { 0 };
            }
            Instruction::Move(dst, src) => {
                registers[usize::from(dst)] = registers[usize::from(src)]
            }
            Instruction::MoveUniform(dst, src) => {
                uniform[usize::from(dst)] = uniform[usize::from(src)];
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
                let value = product.wrapping_add(pair(registers, addend)?);
                set_pair(registers, dst, value)?;
            }
            Instruction::Add3 {
                dst,
                operands,
                carry,
            } => {
                let value: u64 = operands
                    .into_iter()
                    .map(|reg| u64::from(registers[usize::from(reg)]))
                    .sum();
                registers[usize::from(dst)] = value as u32;
                predicates[carry] = value >> 32 != 0;
            }
            Instruction::AddUniform {
                dst,
                left,
                right,
                carry_in,
                carry_out,
            } => {
                let value = u64::from(registers[usize::from(left)])
                    + u64::from(uniform[usize::from(right)])
                    + u64::from(carry_in.is_some_and(|index| predicates[index]));
                registers[usize::from(dst)] = value as u32;
                predicates[carry_out] = value >> 32 != 0;
            }
            Instruction::AddWideUniform { dst, left, right } => {
                let value = pair(registers, left)?.wrapping_add(pair(uniform, right)?);
                set_pair(registers, dst, value)?;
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
                destination,
                input,
                extended,
                uniform: both_uniform,
            } => {
                let right = uniform[usize::from(right)];
                if both_uniform {
                    let left = uniform[usize::from(left)];
                    uniform_predicates[destination] = if extended {
                        left < right || (left == right && uniform_predicates[input])
                    } else {
                        left < right
                    };
                } else {
                    let left = registers[usize::from(left)];
                    predicates[destination] = if extended {
                        left > right || (left == right && predicates[input])
                    } else {
                        left >= right
                    };
                }
            }
            Instruction::CompareWideUnsigned { left, right } => {
                predicates[0] = pair(registers, left)? >= pair(uniform, right)?;
            }
            Instruction::UniformMultiplyAdd {
                dst,
                left,
                right,
                addend,
                wide,
            } => {
                let value =
                    u64::from(uniform[usize::from(left)]) * u64::from(uniform[usize::from(right)]);
                if wide {
                    let value = value.wrapping_add(pair(uniform, addend)?);
                    set_pair(uniform, dst, value)?;
                } else {
                    uniform[usize::from(dst)] =
                        (value as u32).wrapping_add(uniform[usize::from(addend)]);
                }
            }
            Instruction::MultiplyWideByUniform {
                dst,
                left,
                right,
                addend,
            } => {
                let value = u64::from(registers[usize::from(left)])
                    * u64::from(uniform[usize::from(right)]);
                let value = value.wrapping_add(pair(registers, addend)?);
                set_pair(registers, dst, value)?;
            }
            Instruction::UniformNegate { dst, src, extended } => {
                let value = uniform[usize::from(src)];
                uniform[usize::from(dst)] = if extended {
                    (!value).wrapping_add(u32::from(uniform_predicates[0]))
                } else {
                    uniform_predicates[0] = value == 0;
                    value.wrapping_neg()
                };
            }
            Instruction::UniformFunnelShiftRight {
                dst,
                low,
                high,
                shift,
            } => {
                let value = u64::from(uniform[usize::from(low)])
                    | (u64::from(uniform[usize::from(high)]) << 32);
                uniform[usize::from(dst)] = (value >> shift) as u32;
            }
            Instruction::UniformAnd { dst, src, mask } => {
                uniform[usize::from(dst)] = uniform[usize::from(src)] & mask
            }
            Instruction::UniformSelect {
                dst,
                when_true,
                when_false,
                inverted,
            } => {
                let src = if uniform_predicates[0] != inverted {
                    when_true
                } else {
                    when_false
                };
                uniform[usize::from(dst)] = uniform[usize::from(src)];
            }
            Instruction::AddressAdd {
                dst,
                src,
                base,
                shift,
                carry,
            } => {
                let shifted = registers[usize::from(src)].wrapping_shl(shift);
                let (value, overflow) = shifted.overflowing_add(uniform[usize::from(base)]);
                registers[usize::from(dst)] = value;
                predicates[carry] = overflow;
            }
            Instruction::AddressAddHigh {
                dst,
                low,
                high,
                base,
                shift,
                carry,
            } => {
                let value = u64::from(registers[usize::from(low)])
                    | (u64::from(registers[usize::from(high)]) << 32);
                registers[usize::from(dst)] = ((value << shift) >> 32) as u32;
                registers[usize::from(dst)] = registers[usize::from(dst)]
                    .wrapping_add(uniform[usize::from(base)])
                    .wrapping_add(u32::from(predicates[carry]));
            }
            Instruction::MultiplyAddCarry {
                dst,
                src,
                immediate,
                addend,
                carry,
            } => {
                registers[usize::from(dst)] = registers[usize::from(src)]
                    .wrapping_mul(immediate)
                    .wrapping_add(registers[usize::from(addend)])
                    .wrapping_add(u32::from(predicates[carry]));
            }
            Instruction::Branch(delta) => {
                self.pc = self
                    .pc
                    .checked_add_signed(isize::from(delta))
                    .ok_or_else(|| invalid("shader branch target underflows"))?;
            }
            Instruction::LoadGlobal {
                dst,
                address,
                descriptor,
            } => {
                let address = global_address(registers, uniform, address, descriptor)?;
                let value = if let Some(value) = writes.read(address) {
                    value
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
                let address = global_address(registers, uniform, address, descriptor)?;
                writes.stage(address, registers[usize::from(src)])?;
            }
            Instruction::Exit => return Ok(true),
        }
        registers[usize::from(ZERO_REGISTER)] = 0;
        uniform[UNIFORM_ZERO_REGISTER] = 0;
        predicates[TRUE_PREDICATE] = true;
        uniform_predicates[TRUE_PREDICATE] = true;
        Ok(false)
    }
}
