/* SPDX-License-Identifier: MIT */

use std::io;

use super::{invalid, TRUE_PREDICATE, ZERO_REGISTER};

#[derive(Clone, Copy)]
pub(super) struct Decoded {
    pub(super) instruction: Instruction,
    pub(super) predicate: usize,
    pub(super) inverted: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    LoadConstant {
        dst: u8,
        offset: u32,
        index: u8,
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
        negate_addend: bool,
    },
    MultiplyAddWide {
        dst: u8,
        multiplicand: u8,
        immediate: u32,
        addend: u8,
        signed: bool,
    },
    Add3 {
        dst: u8,
        operands: [u8; 3],
        carry: usize,
        negated: u8,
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
        offset: i32,
        width: usize,
    },
    StoreGlobal {
        src: u8,
        address: u8,
        descriptor: u8,
        offset: i32,
        width: usize,
        system: bool,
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
    Branch(isize),
    BranchIfDivergent {
        mask: u8,
        offset: isize,
    },
    BeginReconvergence {
        id: usize,
        offset: isize,
    },
    Reconverge(usize),
    SynchronizeWarp,
    BlockBarrier {
        id: usize,
        count: Option<u8>,
    },
    LoadShared {
        dst: u8,
        address: u8,
        uniform: u8,
        offset: i32,
        width: usize,
    },
    StoreShared {
        src: u8,
        address: u8,
        uniform: u8,
        offset: i32,
        width: usize,
    },
    ReadClusterBlock {
        dst: u8,
        uniform: bool,
    },
    MoveUniformImmediate(u8, u32),
    ShiftLeft(u8, u8, u8),
    UniformAddressAdd(u8, u8, u8, u32),
    Logic {
        dst: u8,
        left: u8,
        right: u32,
        immediate: bool,
        truth: u8,
        predicate: usize,
    },
    Compare {
        left: u8,
        right: u32,
        target: usize,
        kind: u32,
        signed: bool,
        source: CompareSource,
        combine: u32,
        input: u8,
        extended: Option<u8>,
    },
    MoveImmediate(u8, u32),
    MoveFromUniform(u8, u8),
    CountBits(u8, u8),
    ShiftLeftRegister(u8, u8, u8),
    ShiftRightLow(u8, u8, u8, u8),
    ShiftLeftHighImmediate(u8, u8, u8, u32),
    ShiftRightImmediate(u8, u8, u32),
    AddUniformRegisters(u8, u8, u8),
    AddImmediate(u8, u8, u32),
    AddImmediateCarry {
        dst: u8,
        src: u8,
        value: u32,
        carry: usize,
    },
    AddPredicate(u8, u8, usize),
    AddSignedHigh(u8, u8, u8, usize),
    ShiftLeftHighRegister(u8, u8, u8, u8),
    ShiftRightLowImmediate(u8, u8, u8, u32),
    ShiftRightSigned(u8, u8, u32),
    MultiplyAddRegisters {
        dst: u8,
        left: u8,
        right: u8,
        addend: u8,
        wide: bool,
        uniform: bool,
    },
    ReadClock(u8),
    ClearPair(u8),
    Absolute(u8, u8),
    IntToFloatUp(u8, u8),
    FloatToUnsigned(u8, u8),
    Reciprocal(u8, u8),
    MultiplyHigh(u8, u8, u8, u8),
    AddCarry(u8, u8, u8, usize),
    AddressAddRegisterHigh(u8, u8, u8, u8, u32),
    Negate(u8, u8),
    Permute(u8, u8, u8, u16),
    AddressAddRegister(u8, u8, u8, u32),
    Nop,
    Exit,
}

#[derive(Clone, Copy)]
pub(super) enum CompareSource {
    Immediate,
    Register,
    Uniform,
}

impl Instruction {
    pub(super) fn decode(low: u64, high: u64) -> io::Result<Decoded> {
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
            0x7b82 if operand & 0x3f == 0 => {
                let width = match mode {
                    0x800 => 4,
                    0xa00 => 8,
                    _ => return Err(invalid("Unsupported constant load mode")),
                };
                Self::LoadConstant {
                    dst,
                    offset: operand >> 6,
                    index: src,
                    width,
                    uniform: false,
                }
            }
            0x7ab9 if src == 0 && operand & 0x3f == 0 && mode == 0xa00 => Self::LoadConstant {
                dst,
                offset: operand >> 6,
                index: ZERO_REGISTER,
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
                    index: ZERO_REGISTER,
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
            0x7431 if src == ZERO_REGISTER && operand <= 0x7ff && mode == 0x1ff => {
                Self::MoveImmediate(dst, operand)
            }
            0x7824 if mode & !0xff == 0x078e_0000 => Self::MultiplyAdd {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
                negate_addend: false,
            },
            0x7825 if mode & !0x2ff == 0x078e_0000 => Self::MultiplyAddWide {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
                signed: mode & 0x200 != 0,
            },
            0x7235 if mode == 0x078e_0000 && operand < 256 => Self::Add3 {
                dst,
                operands: [src, operand as u8, ZERO_REGISTER],
                carry: TRUE_PREDICATE,
                negated: 0,
            },
            0x7210
                if mode & !(0x000e_0000 | 0x9ff) == 0x07f1_e000
                    && operand & 0x7fff_ff00 == 0
                    && (((mode >> 17) & 7) as usize == TRUE_PREDICATE
                        || mode as u8 == ZERO_REGISTER) =>
            {
                Self::Add3 {
                    dst,
                    operands: [src, operand as u8, mode as u8],
                    carry: ((mode >> 17) & 7) as usize,
                    negated: (((mode >> 8) & 1) | ((operand >> 30) & 2) | ((mode >> 9) & 4)) as u8,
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
            0x7981 | 0x7980 if (operand as u8) < 64 => {
                let width = match (opcode, mode) {
                    (0x7981, 0x0c1e_1900 | 0x0c1e_f900 | 0x0c1f_5900) | (0x7980, 0x0c10_1900) => 4,
                    (0x7981, 0x0c1f_5b00) | (0x7980, 0x0c10_1b00) => 8,
                    (0x7981, 0x0c1f_5d00) | (0x7980, 0x0c10_1d00) => 16,
                    _ => return Err(invalid("Unsupported global load encoding")),
                };
                Self::LoadGlobal {
                    dst,
                    address: src,
                    descriptor: operand as u8,
                    offset: (operand as i32) >> 8,
                    width,
                }
            }
            0x7986 | 0x7985 if dst == 0 && (mode as u8) < 64 => {
                let encoding = mode & !0xff;
                let (width, system) = match encoding {
                    0x0c10_1900 => (4, false),
                    0x0c10_1b00 => (8, false),
                    0x0c10_1d00 => (16, false),
                    0x0c11_5900 => (4, true),
                    0x0c11_5b00 => (8, true),
                    0x0c11_5d00 => (16, true),
                    _ => return Err(invalid("Unsupported global store encoding")),
                };
                Self::StoreGlobal {
                    src: operand as u8,
                    address: src,
                    descriptor: mode as u8,
                    offset: (operand as i32) >> 8,
                    width,
                    system,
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
            0x7947
                if mode & !0x0003_ffff == 0x0380_0000
                    && operand & 3 == 0
                    && low & 0xff03_0000 == 0 =>
            {
                Self::Branch(branch_offset(dst, operand, mode))
            }
            0x7947
                if mode & !0x0003_ffff == 0x0b80_0000
                    && operand & 3 == 2
                    && dst & 3 == 0
                    && src < 64
                    && predicate == TRUE_PREDICATE
                    && !inverted =>
            {
                Self::BranchIfDivergent {
                    mask: src,
                    offset: branch_offset(dst, operand, mode),
                }
            }
            0x7945
                if matches!(mode, 0x0380_0000 | 0x0380_0200)
                    && dst < 16
                    && src == 0
                    && operand & 15 == 0 =>
            {
                Self::BeginReconvergence {
                    id: usize::from(dst),
                    offset: (operand as i32 / 16) as isize,
                }
            }
            0x7941
                if matches!(mode, 0x0380_0000 | 0x0380_0200)
                    && dst < 16
                    && src == 0
                    && operand == 0 =>
            {
                Self::Reconverge(usize::from(dst))
            }
            0x7948 if mode == 0x0380_0000 && low >> 16 == 0 => Self::SynchronizeWarp,
            0x7b1d if mode == 0x10000 && dst == 0 && src == 0 && operand & !0x03c0_0000 == 0 => {
                Self::BlockBarrier {
                    id: (operand >> 22) as usize,
                    count: None,
                }
            }
            0x791d if mode == 0x10000 && dst == 0 && src == 0 && operand & !0x03c0_00ff == 0 => {
                Self::BlockBarrier {
                    id: (operand >> 22) as usize,
                    count: Some(operand as u8),
                }
            }
            0x7919 if mode == 0x8800 && src == 0 && operand == 0 => Self::ReadClusterBlock {
                dst,
                uniform: false,
            },
            0x79c3 if mode == 0x8800 && src == 0 && operand == 0 && dst < 64 => {
                Self::ReadClusterBlock { dst, uniform: true }
            }
            0x7882 if mode == 0 && src == 0 && dst < 64 => Self::MoveUniformImmediate(dst, operand),
            0x7819 if mode == 0x6ff && operand < 32 => Self::ShiftLeft(dst, src, operand as u8),
            0x7291 if mode & !(31 << 11) == 0x0f8e_00ff && dst < 64 && src < 64 && operand < 64 => {
                Self::UniformAddressAdd(dst, src, operand as u8, (mode >> 11) & 31)
            }
            0x7812 | 0x7212
                if (opcode == 0x7812 || operand < 256) && mode & !0x000e_ff00 == 0x0780_00ff =>
            {
                Self::Logic {
                    dst,
                    left: src,
                    right: operand,
                    immediate: opcode == 0x7812,
                    truth: (mode >> 8) as u8,
                    predicate: ((mode >> 17) & 7) as usize,
                }
            }
            0x720c | 0x780c | 0x7c0c
                if dst == 0
                    && (opcode != 0x720c || operand < 256)
                    && (opcode != 0x7c0c || operand < 64)
                    && (mode >> 20) & 7 == 7
                    && (mode >> 10) & 3 != 3
                    && mode & !0x07fe_7ff0 == if opcode == 0x7c0c { 0x0800_0000 } else { 0 } =>
            {
                Self::Compare {
                    left: src,
                    right: operand,
                    target: ((mode >> 17) & 7) as usize,
                    kind: (mode >> 12) & 7,
                    signed: mode & 0x200 != 0,
                    source: match opcode {
                        0x720c => CompareSource::Register,
                        0x7c0c => CompareSource::Uniform,
                        _ => CompareSource::Immediate,
                    },
                    combine: (mode >> 10) & 3,
                    input: ((mode >> 23) & 15) as u8,
                    extended: (mode & 0x100 != 0).then_some(((mode >> 4) & 15) as u8),
                }
            }
            0x7802 if mode == 0xf00 && src == 0 => Self::MoveImmediate(dst, operand),
            0x7202 if mode == 0xf00 && src == 0 && operand < 256 => Self::Move(dst, operand as u8),
            0x7c02 if mode == 0x0800_0f00 && src == 0 && operand < 64 => {
                Self::MoveFromUniform(dst, operand as u8)
            }
            0x7424 if mode == 0x078e_00ff && src == ZERO_REGISTER => {
                Self::MoveImmediate(dst, operand)
            }
            0x7824 if mode & !0x8ff == 0x078e_0200 => Self::MultiplyAdd {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
                negate_addend: mode & 0x800 != 0,
            },
            0x7309 if mode == 0 && src == 0 && operand < 256 => Self::CountBits(dst, operand as u8),
            0x7219 if mode == 0x6ff && operand < 256 => {
                Self::ShiftLeftRegister(dst, src, operand as u8)
            }
            0x7219 if mode & !0xff == 0x1200 && operand < 256 => {
                Self::ShiftRightLow(dst, src, mode as u8, operand as u8)
            }
            0x7419 if mode & !0xff == 0x0001_0200 => {
                Self::ShiftLeftHighImmediate(dst, src, mode as u8, operand)
            }
            0x7819 if mode & !0xff == 0x0001_1600 && src == ZERO_REGISTER && operand < 32 => {
                Self::ShiftRightImmediate(dst, mode as u8, operand)
            }
            0x7290 if mode == 0x0fff_e0ff && dst < 64 && src < 64 && operand < 64 => {
                Self::AddUniformRegisters(dst, src, operand as u8)
            }
            0x7211 if mode & !(31 << 11) == 0x078e_00ff && operand < 256 => {
                Self::AddressAddRegister(dst, src, operand as u8, (mode >> 11) & 31)
            }
            0x7810 if mode & !0x000e_0000 == 0x07f1_e0ff => Self::AddImmediateCarry {
                dst,
                src,
                value: operand,
                carry: ((mode >> 17) & 7) as usize,
            },
            0x7224
                if mode & !(0x0380_0000 | 0xff) == 0x000e_0600
                    && src == ZERO_REGISTER
                    && operand == 255 =>
            {
                Self::AddPredicate(dst, mode as u8, ((mode >> 23) & 7) as usize)
            }
            0x7211 if mode == 0x010f_0eff && operand < 256 => {
                Self::AddSignedHigh(dst, src, operand as u8, 2)
            }
            0x7219 if mode & !0xff == 0x0001_0200 && operand < 256 => {
                Self::ShiftLeftHighRegister(dst, src, mode as u8, operand as u8)
            }
            0x7819 if mode & !0xff == 0x1200 && operand < 64 => {
                Self::ShiftRightLowImmediate(dst, src, mode as u8, operand)
            }
            0x7819 if mode & !0xff == 0x0001_1400 && src == ZERO_REGISTER && operand < 32 => {
                Self::ShiftRightSigned(dst, mode as u8, operand)
            }
            0x7224 | 0x7225
                if operand < 256
                    && matches!(
                        (opcode, mode & !0xff),
                        (0x7224, 0x078e_0200) | (0x7225, 0x078e_0000)
                    ) =>
            {
                Self::MultiplyAddRegisters {
                    dst,
                    left: src,
                    right: operand as u8,
                    addend: mode as u8,
                    wide: opcode == 0x7225,
                    uniform: false,
                }
            }
            0x7e24 if operand < 64 && mode & !0xff == 0x0f8e_0200 => Self::MultiplyAddRegisters {
                dst,
                left: src,
                right: mode as u8,
                addend: operand as u8,
                wide: false,
                uniform: true,
            },
            0x7805 if mode == 0x0001_5200 && src == 0 && operand == 0 => Self::ReadClock(dst),
            0x7805 if mode == 0x0001_ff00 && src == 0 && operand == 0 => Self::ClearPair(dst),
            0x7836 if mode == 0 => Self::AddImmediate(dst, src, operand),
            0x7210 if mode == 0x007f_e4ff && operand < 256 => {
                Self::AddCarry(dst, src, operand as u8, 0)
            }
            0x7211 if mode & !0xf8ff == 0x078f_0000 && operand < 256 => {
                Self::AddressAddRegisterHigh(dst, src, mode as u8, operand as u8, (mode >> 11) & 31)
            }
            0x7224 if mode & !0xff == 0x078e_0a00 && src == ZERO_REGISTER && operand == 255 => {
                Self::Negate(dst, mode as u8)
            }
            0x7816 if mode < 256 && operand < 65536 => {
                Self::Permute(dst, src, mode as u8, operand as u16)
            }
            0x7213 if mode == 0 && src == 0 && operand < 256 => Self::Absolute(dst, operand as u8),
            0x7306 if mode == 0x0020_9400 && src == 0 && operand < 256 => {
                Self::IntToFloatUp(dst, operand as u8)
            }
            0x7305 if mode == 0x0021_f000 && src == 0 && operand < 256 => {
                Self::FloatToUnsigned(dst, operand as u8)
            }
            0x7308 if mode == 0x1000 && src == 0 && operand < 256 => {
                Self::Reciprocal(dst, operand as u8)
            }
            0x7227 if mode & !0xff == 0x078e_0000 && operand < 256 => {
                Self::MultiplyHigh(dst, src, operand as u8, mode as u8)
            }
            0x7918 | 0x7946 if low >> 16 == 0 && mode == 0 => {
                // The CTA scheduler rotates among ready warps on every
                // dispatch, including the issue slot following YIELD.
                Self::Nop
            }
            0x7984 if mode & !0x0800_0000 <= 0xc00 && (operand as u8) < 64 => Self::LoadShared {
                dst,
                address: src,
                uniform: if mode & 0x0800_0000 != 0 {
                    operand as u8
                } else {
                    63
                },
                offset: (operand as i32) >> 8,
                width: shared_width(mode & !0x0800_0000)?,
            },
            0x7988 | 0x7388 if dst == 0 && mode & 0x0800_0000 != 0 && (mode as u8) < 64 => {
                Self::StoreShared {
                    src: operand as u8,
                    address: src,
                    uniform: mode as u8,
                    offset: (operand as i32) >> 8,
                    width: shared_width(mode & !0x0800_00ff)?,
                }
            }
            0x7388 if dst == 0 => Self::StoreShared {
                src: operand as u8,
                address: src,
                uniform: 63,
                offset: (operand as i32) >> 8,
                width: shared_width(mode)?,
            },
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

fn branch_offset(dst: u8, operand: u32, mode: u32) -> isize {
    let delta = ((u64::from(mode & 0x3ffff) << 36)
        | (u64::from(operand >> 2) << 6)
        | u64::from(dst >> 2)) as i64;
    ((delta << 10) >> 10) as isize
}

fn shared_width(mode: u32) -> io::Result<usize> {
    match mode {
        0 => Ok(1),
        0x400 => Ok(2),
        0x800 => Ok(4),
        0xa00 => Ok(8),
        0xc00 => Ok(16),
        _ => Err(invalid("Unsupported CTA shared memory access width")),
    }
}
