/* SPDX-License-Identifier: MIT */

use std::io;

use rustc_apfloat::{ieee::Half, Float, Round};

use super::{
    invalid,
    tensor::{BarrierArrival, TensorInstruction},
    uniform_register, TRUE_PREDICATE, UNIFORM_ZERO_REGISTER, ZERO_REGISTER,
};

#[derive(Clone, Copy)]
pub(super) struct Decoded {
    pub(super) instruction: Instruction,
    pub(super) predicate: usize,
    pub(super) inverted: bool,
    pub(super) uniform_predicate: bool,
}

#[derive(Clone, Copy)]
pub(super) enum ShuffleMode {
    Up,
    Down,
    Butterfly,
    Index,
}

#[derive(Clone, Copy)]
pub(super) enum ConvergenceRegister {
    ThreadState(usize),
    Exited,
    Active,
    OptimizationStack,
}

impl ConvergenceRegister {
    fn decode(register: u8) -> Option<Self> {
        match register {
            16..=23 => Some(Self::ThreadState(usize::from(register - 16))),
            24 => Some(Self::Exited),
            26 => Some(Self::Active),
            28 => Some(Self::OptimizationStack),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum IntToFloatFormat {
    U16,
    U32,
    U64,
    S64,
    S8,
    S16,
    S32,
}

#[derive(Clone, Copy)]
pub(super) enum HalfSource {
    Lane(u8),
    Uniform(u8),
    Immediate(u32),
}

#[derive(Clone, Copy)]
pub(super) enum HalfLanes {
    Pair,
    Low,
    High,
}

#[derive(Clone, Copy)]
pub(super) struct HalfInput {
    pub(super) source: HalfSource,
    pub(super) lanes: HalfLanes,
    pub(super) negate: bool,
    pub(super) absolute: bool,
}

impl HalfInput {
    fn packed(source: HalfSource) -> Self {
        Self {
            source,
            lanes: HalfLanes::Pair,
            negate: false,
            absolute: false,
        }
    }

    fn left(register: u8, mode: u32) -> Self {
        Self {
            source: HalfSource::Lane(register),
            lanes: if mode & 0x800 == 0 {
                HalfLanes::Pair
            } else if mode & 0x400 == 0 {
                HalfLanes::Low
            } else {
                HalfLanes::High
            },
            negate: mode & 0x100 != 0,
            absolute: mode & 0x200 != 0,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum HalfOperation {
    Add,
    Equal { float_result: bool },
    MultiplyAdd(HalfInput),
}

#[derive(Clone, Copy)]
pub(super) enum Instruction {
    LoadConstant {
        dst: u8,
        bank: u8,
        offset: i32,
        index: u8,
        width: usize,
        uniform: bool,
        signed: bool,
    },
    ReadThreadId {
        dst: u8,
        axis: u8,
    },
    ReadBlockId {
        dst: u8,
        axis: u8,
    },
    ReadLaneId(u8),
    ReadLowerLaneMask(u8),
    ReadLowerEqualLaneMask(u8),
    ReadEqualLaneMask(u8),
    ReadGreaterEqualLaneMask(u8),
    ReadGreaterLaneMask(u8),
    ReadVirtualWarpId(u8),
    ReadReturnPcLow(u8),
    WriteReturnPcLow(u8),
    ReadConvergenceRegister(u8, ConvergenceRegister),
    WriteConvergenceRegister(ConvergenceRegister, u8),
    WriteActiveMask(u8),
    SaveReconvergence {
        dst: u8,
        id: usize,
    },
    RestoreReconvergence {
        id: usize,
        src: u8,
    },
    Shuffle {
        dst: u8,
        src: u8,
        lane: ScalarOperand,
        clamp: ScalarOperand,
        predicate: usize,
        mode: ShuffleMode,
    },
    MatchAny(u8, u8),
    ReadUniformBlockId {
        dst: u8,
        axis: u8,
    },
    Move(u8, u8),
    RegisterToPredicates {
        src: u8,
        mask: u8,
        byte: u8,
    },
    MovePair(u8, u8),
    MoveUniformToPair(u8, u8),
    MoveUniform(u8, u8),
    MoveUniformPair(u8, u8),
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
        carry_in: Option<u8>,
        carry_out: Option<usize>,
    },
    Add3 {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        third: u8,
        carry_in: [u8; 2],
        carry_out: [usize; 2],
        negated: u8,
        extended: bool,
        uniform: bool,
        uniform_right: bool,
    },
    AddUniform {
        dst: u8,
        left: u8,
        right: u8,
        third: Option<u8>,
        negate_left: bool,
        negate_right: bool,
        negate_third: bool,
        carry_in: Option<usize>,
        carry_in_second: Option<u8>,
        carry_out: usize,
    },
    AddWide {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        uniform_right: bool,
        negate_left: bool,
        negate_right: bool,
        carry_out: Option<usize>,
        carry_in: Option<u8>,
    },
    AddUniformPair {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        third: Option<u8>,
        negate_left: bool,
        negate_right: bool,
        carry_in: Option<[u8; 2]>,
        carry_out: [usize; 2],
    },
    MaskLowBits {
        dst: u8,
        width: u8,
        uniform: bool,
        uniform_destination: bool,
    },
    ShiftLeftHigh {
        dst: u8,
        low: u8,
        high: u8,
        shift: u32,
    },
    ShiftLeftHighUniform {
        dst: u8,
        low: u8,
        high: u8,
        shift: u8,
    },
    CompareUnsigned {
        left: u8,
        right: ScalarOperand,
        destination: usize,
        input: usize,
        extended: bool,
        uniform: bool,
        greater_or_equal: bool,
    },
    CompareWideUnsigned {
        left: u8,
        right: ScalarOperand,
        destination: usize,
        uniform: bool,
        greater_or_equal: bool,
    },
    LoadGlobal {
        dst: u8,
        second_destination: Option<u8>,
        address: u8,
        descriptor: u8,
        offset: i32,
        width: usize,
        generic: bool,
        signed: bool,
    },
    StoreGlobal {
        src: u8,
        second_source: Option<u8>,
        word_mask: u8,
        address: u8,
        descriptor: u8,
        offset: i32,
        width: usize,
        system: bool,
        generic: bool,
    },
    ReduceAdd64 {
        system: bool,
        src: u8,
        address: u8,
        descriptor: u8,
        offset: i32,
    },
    Atomic {
        system: bool,
        dst: u8,
        predicate: usize,
        address: u8,
        descriptor: u8,
        offset: i32,
        operands: AtomicOperands,
    },
    AtomicSharedCompareSwap {
        dst: Option<u8>,
        address: u8,
        offset: i32,
        compare: u8,
        value: u8,
        predicate: Option<usize>,
        wide: bool,
    },
    AtomicSharedReduce {
        address: u8,
        uniform_address: bool,
        offset: i32,
        value: u8,
        minimum: bool,
    },
    AtomicSharedIncrement {
        address: u8,
        uniform_offset: u8,
        offset: i32,
    },
    AtomicSharedAdd {
        dst: u8,
        address: u8,
        offset: i32,
        value: u8,
    },
    AtomicSharedOperation {
        dst: u8,
        address: u8,
        uniform_address: bool,
        offset: i32,
        value: u8,
        operation: SharedAtomicOperation,
    },
    UniformMultiplyAdd {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        addend: ScalarOperand,
        negate_addend: bool,
        wide: bool,
        high: bool,
        carry_out: usize,
        carry_in: Option<usize>,
    },
    MultiplyWideMixed {
        dst: u8,
        left: u8,
        right: u8,
        right_uniform: bool,
        addend: u8,
        addend_uniform: bool,
        carry_out: Option<usize>,
        carry_in: Option<u8>,
        signed: bool,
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
        high_result: bool,
    },
    UniformFunnelShiftRightRegister {
        dst: u8,
        low: u8,
        high: u8,
        shift: u8,
    },
    UniformAndNotImmediate(u8, u8, u32),
    UniformBitwiseImmediate {
        dst: u8,
        src: u8,
        operand: u32,
        or: bool,
        masked_rhs: Option<u8>,
        predicate: Option<(usize, u8)>,
    },
    UniformNot(u8, u8),
    UniformXor(u8, u8, u8),
    UniformXorImmediate(u8, u8, u32),
    UniformAndXorImmediate(u8, u8, u32, u8),
    UniformXor3(u8, u8, u8, u8),
    UniformAnd(u8, u8, u8),
    UniformOr(u8, u8, u8),
    UniformOr3(u8, u8, u8, u8),
    UniformPredicateOr {
        src: u8,
        target: usize,
    },
    ReduceWarpAnd(u8, u8),
    ReduceWarpMin(u8, u8),
    ReduceWarpSum(u8, u8),
    ReduceWarpMaxSigned(u8, u8),
    ReduceWarpMinSigned(u8, u8),
    ReduceWarpMax(u8, u8),
    ReduceWarpOr(u8, u8),
    ReduceWarpXor(u8, u8),
    UniformSelect {
        dst: u8,
        when_true: ScalarOperand,
        when_false: ScalarOperand,
        predicate: usize,
        inverted: bool,
    },
    UniformSelectAllOnes(u8, u8),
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
        multiplier: ScalarOperand,
        addend: ScalarOperand,
        carry: Option<usize>,
        complement: bool,
        uniform_addend: bool,
    },
    BranchUniform(isize, u8),
    BranchWarpAny(isize),
    Branch(isize, u8),
    JumpImmediate(u64),
    JumpRegister(u8),
    JumpUniformRegister(u8),
    BranchRelativeRegister(u8, isize, u8),
    LoadEffectivePc(u8, isize),
    BranchIfDivergent {
        mask: u8,
        offset: isize,
    },
    BranchIfConverged {
        mask: u8,
        offset: isize,
    },
    BeginReconvergence {
        id: usize,
        offset: isize,
        reconvergent: bool,
    },
    Reconverge(usize),
    BreakReconvergence(usize),
    SynchronizeWarp(Option<u8>, bool),
    Elect {
        target: usize,
        leader: u32,
    },
    Tensor(TensorInstruction),
    BeginCollective {
        mask: u8,
        end: isize,
    },
    EndCollective,
    BlockBarrier {
        id: usize,
        count: Option<ScalarOperand>,
    },
    BlockBarrierRedOr {
        id: usize,
        input: u8,
    },
    BlockBarrierRedAnd {
        id: usize,
        input: u8,
    },
    BarrierResultPredicate {
        target: usize,
    },
    ClusterArrive,
    ClusterWait,
    CancelClusterLaunchControl {
        result: u8,
        barrier: u8,
    },
    MemoryFence,
    CopyGlobalToShared {
        shared: u8,
        global: u8,
        descriptor: u8,
        shared_offset: i32,
        global_offset: i32,
        width: usize,
    },
    BulkCopyGlobalToShared {
        shared: u8,
        global: u8,
        size: u8,
    },
    BulkCopySharedToGlobal {
        global: u8,
        shared: u8,
        size: u8,
    },
    BulkCopySharedToGlobalMasked {
        global: u8,
        shared: u8,
        mask: u8,
    },
    LoadClusterShared {
        dst: u8,
        address: u8,
    },
    StoreClusterShared {
        src: u8,
        address: u8,
    },
    LoadShared {
        dst: u8,
        address: u8,
        uniform: u8,
        offset: i32,
        width: usize,
        signed: bool,
    },
    StoreShared {
        src: u8,
        address: u8,
        uniform: u8,
        offset: i32,
        width: usize,
    },
    LoadThreadLocal {
        dst: u8,
        address: u8,
        offset: i32,
        width: usize,
        signed: bool,
    },
    QueryAddressSpace {
        address: u8,
        offset: i32,
        predicate: usize,
        space: QueriedAddressSpace,
    },
    StoreThreadLocal {
        src: u8,
        address: u8,
        uniform_address: bool,
        offset: i32,
        width: usize,
    },
    ReadClusterBlock {
        dst: u8,
        uniform: bool,
    },
    ReadClusterSizeMode(u8),
    ReadSharedWindow(u8),
    ReadUniformSharedSize(u8),
    MoveUniformImmediate(u8, u32),
    MoveUniformPredicates(u8, u8),
    ShiftLeft(u8, u8, u8),
    UniformAddressAdd(u8, u8, ScalarOperand, u32),
    UniformAddressAddCarry {
        dst: u8,
        src: u8,
        base: u8,
        shift: u32,
        carry: usize,
    },
    UniformAddressAddHigh {
        dst: u8,
        low: u8,
        high: ScalarOperand,
        base: ScalarOperand,
        shift: u32,
        carry_in: Option<usize>,
        carry_out: usize,
    },
    Logic {
        dst: u8,
        left: u8,
        right: u32,
        source: OperandSource,
        third: u8,
        truth: u8,
        predicate: usize,
        predicate_input: u8,
    },
    PredicateLogic {
        input: [u8; 3],
        output: [usize; 2],
        tables: [u8; 2],
        uniform_input: bool,
        uniform_destination: bool,
    },
    Compare {
        left: u8,
        right: u32,
        target: usize,
        kind: u32,
        signed: bool,
        uniform: bool,
        source: OperandSource,
        combine: u32,
        input: u8,
        extended: Option<u8>,
        wide: bool,
    },
    MoveImmediate(u8, u32),
    MoveFromUniform(u8, u8),
    MoveToUniform(u8, u8),
    CheckUniformTransfer {
        src: u8,
        target: usize,
    },
    VoteUniformAll {
        dst: usize,
        predicate: u8,
    },
    VoteUniformAny {
        dst: usize,
        predicate: u8,
    },
    VoteUniformMask(u8, u8),
    VoteAny {
        dst: u8,
        target: usize,
        predicate: u8,
    },
    VoteAll {
        dst: u8,
        target: usize,
        predicate: u8,
    },
    WriteVote {
        dst: u8,
        target: usize,
        mask: u32,
        value: bool,
    },
    FindLeadingBit(u8, u8, bool),
    FindLeadingBitShift(u8, u8),
    ReverseBits(u8, u8),
    UniformFindLeadingBit(u8, u8),
    CountBitsFromUniform(u8, u8),
    UniformPopulationCount(u8, u8),
    SetUniformPredicate(usize, bool),
    AddUniformImmediate(u8, u8, u32),
    CountBits(u8, u8),
    ShiftLeftRegister(u8, u8, u8, bool),
    ShiftLeftUniform(u8, u8, u8),
    ShiftRightHighUniform(u8, u8, u8),
    UniformShiftLeftRegister(u8, u8, u8),
    UniformShiftRightRegister(u8, u8, u8),
    ShiftRightLow {
        dst: u8,
        low: u8,
        high: u8,
        shift: u8,
        uniform_shift: bool,
        wrap: bool,
    },
    ShiftRightHighRegister(u8, u8, u8),
    ShiftRightLowImmediateHigh(u8, u8, u8, u32),
    ShiftRightImmediate(u8, u8, u32),
    UniformFunnelShiftLeft {
        dst: u8,
        low: u8,
        high: u8,
        shift: u32,
        high_result: bool,
    },
    UniformShiftRightSigned(u8, u8, u32),
    UniformExtractUnsigned(u8, u8, u8),
    AddUniformRegisters {
        dst: u8,
        left: u8,
        right: u8,
        negate_left: bool,
        negate_right: bool,
    },
    AddImmediate(u8, u8, u32),
    AddPredicate(u8, u8, usize, bool),
    ShiftLeftHighVariable {
        dst: u8,
        low: u8,
        high: ScalarOperand,
        shift: u8,
        wrap: bool,
    },
    ShiftRightLowImmediate(u8, u8, u8, u32),
    ShiftRightSigned(u8, u8, u32),
    DotProduct {
        dst: u8,
        left: u8,
        right: u8,
        uniform_right: bool,
        addend: u8,
        signed_left: bool,
        signed_right: bool,
        half_words: bool,
        high_bytes: bool,
    },
    MultiplyAddRegisters {
        dst: u8,
        left: u8,
        right: u8,
        addend: u8,
        uniform_addend: bool,
        uniform_right: bool,
    },
    ReadClock(u8),
    ReadClockLow(u8),
    ReadUniformClockLow(u8),
    ClearPair(u8),
    Select {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        condition: u8,
        uniform_right: bool,
        absolute_left: bool,
        negate_left: bool,
        absolute_right: bool,
        negate_right: bool,
    },
    SelectPair {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        condition: u8,
        uniform_right: bool,
        uniform_destination: bool,
    },
    PredicatesToRegister(u8, u8, u8),
    IntegerPairMinMax {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        selector: u8,
        uniform_right: bool,
        uniform_destination: bool,
        signed: bool,
    },
    IntegerMinMax {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        selector: u8,
        uniform_right: bool,
        uniform_destination: bool,
        signed: bool,
        packed_u16: bool,
    },
    Absolute(u8, u8),
    FloatAdd {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        absolute_left: bool,
        negate_left: bool,
        negate_right: bool,
        flush_subnormal: bool,
    },
    FloatAddUniform(u8, u8, u8),
    FloatSubtractUniform(u8, u8, u8),
    FloatAddUniformNegateLeft(u8, u8, u8, bool),
    UniformFloatSubtract(u8, u8, u8),
    FloatMultiply {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        absolute_left: bool,
        uniform_right: bool,
        flush_subnormal: bool,
        round_toward_zero: bool,
    },
    UniformFloatMultiply(u8, u8, u8),
    FloatMultiplyAdd {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        addend: ScalarOperand,
        negate_left: bool,
        uniform: bool,
        right_uniform: bool,
        addend_uniform: bool,
        rounding: Round,
    },

    PackFloatToFp8 {
        dst: u8,
        src: u8,
        e5m2: bool,
    },
    DoubleMultiplyAdd {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        addend: ScalarOperand,
        negate_left: bool,
        negate_right: bool,
        negate_addend: bool,
        right_uniform: bool,
        addend_uniform: bool,
    },
    FloatCompare {
        target: usize,
        input_predicate: usize,
        invert_input_predicate: bool,
        predicate_combination: PredicateCombination,
        swap_operands: bool,
        left: u8,
        right: ScalarOperand,
        uniform_right: bool,
        comparison: FloatComparison,
        absolute_left: bool,
        flush_subnormal: bool,
    },
    FloatSet {
        dst: u8,
        left: u8,
        right: u8,
        comparison: FloatComparison,
    },
    DoubleCompareImmediate {
        target: usize,
        input_predicate: usize,
        left: u8,
        right: u64,
        comparison: FloatComparison,
        absolute_left: bool,
    },
    DoubleCompareUniform {
        comparison: FloatComparison,
        left: u8,
        right: u8,
        target: usize,
    },
    DoubleNotEqualZero {
        left: u8,
        target: usize,
    },
    DoubleCompareRegister {
        left: u8,
        right: u8,
        target: usize,
        input_predicate: usize,
        invert_input_predicate: bool,
        swap_operands: bool,
        predicate_combination: PredicateCombination,
        comparison: FloatComparison,
    },
    DoubleMinMaxCompare {
        left: u8,
        right: ScalarOperand,
        uniform_right: bool,
        select_left: usize,
        both_nan: usize,
        minimum: bool,
    },
    FloatMinMax {
        dst: u8,
        left: u8,
        right: ScalarOperand,
        uniform_right: bool,
        minimum: bool,
        absolute_left: bool,
        absolute_right: bool,
    },
    DoubleAddImmediate(u8, u8, u64, bool),
    DoubleAddRegister {
        dst: u8,
        left: u8,
        right: u8,
        negate_left: bool,
        absolute_right: bool,
        negate_right: bool,
        round_toward_zero: bool,
    },
    DoubleAddUniform {
        dst: u8,
        left: u8,
        right: u8,
        negate_left: bool,
        negate_right: bool,
    },
    DoubleMultiplyImmediate(u8, u8, u64),
    DoubleMultiplyRegister(u8, u8, u8, Round),
    DoubleMultiplyUniform(u8, u8, u8),
    DoubleRoundTruncate(u8, u8),
    FloatExtremumImmediate {
        dst: u8,
        src: u8,
        immediate: u32,
        minimum: u8,
    },
    HalfCompareImmediate {
        left: HalfInput,
        right: u16,
        target: usize,
        bfloat: bool,
        comparison: FloatComparison,
    },
    PackedHalfCompare {
        left: u8,
        right: u8,
        bfloat: bool,
        target: usize,
        second_target: usize,
        input_predicate: usize,
        invert_input_predicate: bool,
        left_broadcast: bool,
        left_high: bool,
        right_uniform: bool,
        right_broadcast: bool,
        right_high: bool,
        comparison: FloatComparison,
    },
    HalfMinMax {
        dst: u8,
        left: u8,
        right: u8,
        broadcast: bool,
        right_high: bool,
        minimum: bool,
        bfloat: bool,
    },
    HalfMultiply {
        dst: u8,
        left: u8,
        right: u8,
        broadcast: bool,
        left_high: bool,
        right_broadcast: bool,
        right_high: bool,
        bfloat: bool,
    },
    PackedHalf {
        dst: u8,
        left: HalfInput,
        right: HalfInput,
        operation: HalfOperation,
        bfloat: bool,
    },
    FloatDivideRangeCheck(u8, u8, usize),
    PackFloatToHalf(u8, u8, u8),
    PackBfloatFromFloat(u8, u8, ScalarOperand),
    HalfToFloat {
        dst: u8,
        src: u8,
        high: bool,
    },
    IntToFloat {
        dst: u8,
        src: u8,
        format: IntToFloatFormat,
        uniform: bool,
        destination_uniform: bool,
        rounding: Round,
    },
    IntToDouble {
        dst: u8,
        src: u8,
        uniform: bool,
        short: bool,
    },
    FloatToDouble(u8, u8),
    DoubleToFloat(u8, u8),
    SignedWideToDouble(u8, u8),
    UnsignedWideToDouble(u8, u8),
    UnsignedWideToDoubleUniform(u8, u8),
    IntToNarrowFloat {
        dst: u8,
        source: ScalarOperand,
        bfloat: bool,
        source_uniform: bool,
        destination_uniform: bool,
        format: IntToFloatFormat,
    },
    ConvertNarrowFloat {
        dst: u8,
        src: u8,
        double: bool,
        bfloat: bool,
    },
    UnsignedToFloat(u8, u8, Round),
    UniformUnsignedToFloatUpward(u8, u8),
    FloatToUnsigned(u8, u8),
    FloatToSigned(u8, u8),
    FloatToSignedNearest(u8, u8),
    NarrowFloatToInt {
        dst: u8,
        src: u8,
        bfloat: bool,
        uniform: bool,
        signed: bool,
        width: u8,
    },
    UniformFloatToSigned(u8, u8),
    UniformFloatToUnsigned(u8, u8),
    SignedDoubleToSignedTruncate {
        dst: u8,
        src: u8,
        uniform_source: bool,
    },
    FloatToWideTruncate {
        dst: u8,
        src: u8,
        signed: bool,
    },
    SignedDoubleToWideTruncate(u8, u8),
    Reciprocal(u8, u8, bool),
    ReciprocalDoubleHigh(u8, ScalarOperand),
    SquareRoot(u8, u8),
    Exp2(u8, u8),
    Log2(u8, u8),
    ReciprocalSquareRoot(u8, ScalarOperand, bool),
    ReciprocalSquareRootDoubleHigh(u8, u8),
    MultiplyHigh {
        dst: u8,
        carry_out: usize,
        left: u8,
        right: ScalarOperand,
        addend: u8,
        signed: bool,
        uniform_right: bool,
    },
    AddressInteger {
        dst: u8,
        low: u8,
        high: u8,
        base: ScalarOperand,
        negate_base: bool,
        uniform_base: bool,
        shift: u32,
        output_high: bool,
        signed: bool,
        carry_in: u8,
        carry_out: usize,
    },
    Negate(u8, u8),
    Permute {
        dst: u8,
        low: u8,
        high: ScalarOperand,
        selectors: ScalarOperand,
        uniform: bool,
    },
    PermuteForward4 {
        dst: u8,
        low: u8,
        high: u8,
        selector: u8,
    },
    ExtractLowBits {
        dst: u8,
        src: u8,
        width: ScalarOperand,
        signed: bool,
    },
    TextureLoad {
        data: u8,
        coord: u8,
        handle: u8,
        components: u8,
        extra_data: u8,
    },
    Yield,
    NanoSleep,
    Nop,
    Exit(u8),
    MoveImmediatePair(u8, [u32; 2]),
    MoveUniformImmediatePair(u8, [u32; 2]),
    MoveUniformImmediateQuad(u8, [u32; 4]),
}

#[derive(Clone, Copy)]
pub(super) enum AtomicOperands {
    Add32(u8),
    Increment32(u8),
    Add64(u8),
    AddFloat32(u8),
    AddFloat64(u8),
    And32(u8),
    And64(u8),
    Or32(u8),
    Or64(u8),
    Xor32(u8),
    Xor64(u8),
    Extremum {
        src: u8,
        wide: bool,
        signed: bool,
        minimum: bool,
    },
    CompareExchange32(u8, u8),
    CompareExchange64(u8, u8),
    Exchange32(u8),
    Exchange64(u8),
}

#[derive(Clone, Copy)]
pub(super) enum SharedAtomicOperation {
    Extremum32 { signed: bool, minimum: bool },
    Exchange32,
    And32,
}

#[derive(Clone, Copy)]
pub(super) enum QueriedAddressSpace {
    Global,
    Local,
    Shared,
    ClusterShared,
}

#[derive(Clone, Copy)]
pub(super) enum ScalarOperand {
    Immediate(u32),
    Register(u8),
}

#[derive(Clone, Copy)]
pub(super) enum OperandSource {
    Immediate,
    Register,
    Uniform,
}

#[derive(Clone, Copy)]
pub(super) enum FloatComparison {
    Less,
    LessOrEqual,
    Number,
    Greater,
    Equal,
    GreaterOrEqual,
    GreaterOrEqualUnordered,
    GreaterUnordered,
    NotEqual,
    NotEqualUnordered,
    EqualUnordered,
    Nan,
}

#[derive(Clone, Copy)]
pub(super) enum PredicateCombination {
    And,
    Or,
    Xor,
}

impl Instruction {
    pub(super) fn uses_uniform_predicate(low: u64) -> bool {
        // Read the guard before decoding so a disabled lane can skip the instruction.
        matches!(
            0x7000 | (low as u16 & 0x0fff),
            0x7290 | 0x7890            // UIADD3
                | 0x7297 | 0x7897     // UIADD3.64
                | 0x7291 | 0x7891     // ULEA
                | 0x72a6 | 0x78a6     // UIMAD.HI
                | 0x73ba              // UBLKCP uses a uniform guard
                | 0x73bc              // UBLKPF uses a uniform guard
                | 0x7254              // UFADD uses a uniform guard
                | 0x7255 | 0x7455     // UFFMA
                | 0x725a | 0x785a     // UI2F
                | 0x75b2              // SYNCS.EXCH.64
                | 0x728c | 0x788c     // UISETP
                | 0x7285              // UIMNMX
                | 0x724a | 0x784a     // UVIMNMX
                | 0x725c              // UF2I
                | 0x7287 | 0x7487 | 0x7c87 // USEL
                | 0x7292 | 0x7892     // ULOP3
                | 0x7299 | 0x7899     // USHF
                | 0x729b              // UBMSK
                | 0x7882              // UMOV immediate
                | 0x79c3              // S2UR
                | 0x789c              // UPLOP3
                | 0x7c82 // UMOV
        )
    }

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
        // Constant operands encode the bank above the signed displacement.
        let constant_bank = ((operand >> 22) & 0x1f) as u8;
        let constant_offset =
            |shift: u32| ((operand << (u32::BITS - 22)) as i32) >> (u32::BITS - 22 + shift);
        // Global async-proxy fences publish the same staged writes as MEMBAR.ALL.GPU.
        let (opcode, mode) = match (opcode, mode, low >> 16) {
            (0x73c6, 0x100, 0) => (0x7992, 0xa000),
            _ => (opcode, mode),
        };
        let instruction = match opcode {
            0x7b82 if operand & 0xf800_003f == 0 => {
                let width = match mode {
                    0 | 0x200 => 1,
                    0x400 => 2,
                    0x800 => 4,
                    0xa00 => 8,
                    _ => return Err(invalid("Unsupported constant load mode")),
                };
                Self::LoadConstant {
                    dst,
                    bank: constant_bank,
                    offset: constant_offset(6),
                    index: src,
                    width,
                    uniform: false,
                    signed: mode == 0x200,
                }
            }
            0x7ab9 if src == 0 && operand & 0xf800_003f == 0 && matches!(mode, 0x800 | 0xa00) => {
                Self::LoadConstant {
                    dst,
                    bank: constant_bank,
                    offset: constant_offset(6),
                    index: ZERO_REGISTER,
                    width: if mode == 0xa00 { 8 } else { 4 },
                    uniform: true,
                    signed: false,
                }
            }
            0x77ac if (src < 64 || src == ZERO_REGISTER) && operand & 0xf800_001f == 0 => {
                let width = match mode {
                    0x0800_0000 => 1,
                    0x0800_0400 => 2,
                    0x0800_0800 => 4,
                    0x0800_0a00 => 8,
                    0x0800_0c00 => 16,
                    _ => return Err(invalid("Unsupported uniform constant load mode")),
                };
                Self::LoadConstant {
                    dst,
                    bank: constant_bank,
                    offset: constant_offset(5),
                    index: src,
                    width,
                    uniform: true,
                    signed: false,
                }
            }
            0x7919 if matches!(mode, 0x2100 | 0x2200 | 0x2300) && src == 0 && operand == 0 => {
                Self::ReadThreadId {
                    dst,
                    axis: ((mode >> 8) - 0x21) as u8,
                }
            }
            0x7919 if matches!(mode, 0x2500 | 0x2600 | 0x2700) && src == 0 && operand == 0 => {
                Self::ReadBlockId {
                    dst,
                    axis: ((mode >> 8) - 0x25) as u8,
                }
            }
            0x7919 if mode == 0 && src == 0 && operand == 0 => Self::ReadLaneId(dst),
            0x7919 if mode == 0x3900 && src == 0 && operand == 0 => Self::ReadLowerLaneMask(dst),
            0x7919 if mode == 0x3a00 && src == 0 && operand == 0 => {
                Self::ReadLowerEqualLaneMask(dst)
            }
            0x7919 if mode == 0x3800 && src == 0 && operand == 0 => Self::ReadEqualLaneMask(dst),
            0x7919 if mode == 0x3c00 && src == 0 && operand == 0 => {
                Self::ReadGreaterEqualLaneMask(dst)
            }
            0x7919 if mode == 0x3b00 && src == 0 && operand == 0 => Self::ReadGreaterLaneMask(dst),
            0x7919 if mode == 0x0300 && src == 0 && operand == 0 => Self::ReadVirtualWarpId(dst),
            // Each device queue worker CTA processes one pending entry.
            0x7919 if mode == 0x2900 && src == 0 && operand == 0 => Self::MoveImmediate(dst, 0),
            // The interpreter schedules this GPU's work on one virtual SM.
            0x7919 if mode == 0x4300 && src == 0 && operand == 0 => Self::MoveImmediate(dst, 0),
            0x7352 if mode == 0 && dst == 0 && src == 0 && operand < 256 => {
                Self::WriteReturnPcLow(operand as u8)
            }
            0x7353 if mode == 0 && src == 0 && operand == 0 => Self::ReadReturnPcLow(dst),
            0x7355 if mode == 0x0010_0000 && src < 16 && operand == 0 => Self::SaveReconvergence {
                dst,
                id: usize::from(src),
            },
            0x7356 if mode == 0 && dst == 0 && src < 16 && operand < 256 => {
                Self::RestoreReconvergence {
                    id: usize::from(src),
                    src: operand as u8,
                }
            }
            0x7356 if matches!(mode, 0 | 0x0010_0000) && dst == 0 && src == 26 && operand < 256 => {
                Self::WriteActiveMask(operand as u8)
            }
            0x7355 if mode == 0 && operand == 0 => {
                let register = ConvergenceRegister::decode(src)
                    .ok_or_else(|| invalid("Unsupported convergence state register"))?;
                Self::ReadConvergenceRegister(dst, register)
            }
            0x7356 if mode == 0 && dst == 0 && operand < 256 => {
                let register = ConvergenceRegister::decode(src)
                    .filter(|register| !matches!(register, ConvergenceRegister::Active))
                    .ok_or_else(|| invalid("Unsupported convergence state destination"))?;
                Self::WriteConvergenceRegister(register, operand as u8)
            }
            0x73a1 if mode == 0x000e_8000 && operand == 0 => Self::MatchAny(dst, src),
            0x7389 | 0x7989
                if mode & !0x000e_00ff == 0
                    && operand & !(if opcode == 0x7989 { 31 << 21 } else { 0xff })
                        == 0x0400_0000 =>
            {
                Self::Shuffle {
                    dst,
                    src,
                    lane: if opcode == 0x7989 {
                        ScalarOperand::Immediate((operand >> 21) & 31)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    clamp: ScalarOperand::Register(mode as u8),
                    predicate: ((mode >> 17) & 7) as usize,
                    mode: ShuffleMode::Up,
                }
            }
            0x7989 if mode & !0x000e_00ff == 0 && operand & !(31 << 21) == 0x0800_0000 => {
                Self::Shuffle {
                    dst,
                    src,
                    lane: ScalarOperand::Immediate((operand >> 21) & 31),
                    clamp: ScalarOperand::Register(mode as u8),
                    predicate: ((mode >> 17) & 7) as usize,
                    mode: ShuffleMode::Down,
                }
            }
            0x7f89 if mode & !0x000e_0000 == 0 && operand & !0x03ff_ff00 == 0x0800_0000 => {
                Self::Shuffle {
                    dst,
                    src,
                    lane: ScalarOperand::Immediate((operand >> 21) & 31),
                    clamp: ScalarOperand::Immediate((operand >> 8) & 0x1fff),
                    predicate: ((mode >> 17) & 7) as usize,
                    mode: ShuffleMode::Down,
                }
            }
            0x7f89 if mode & !0x000e_0000 == 0 && operand & !0x03ff_ff00 == 0x0400_0000 => {
                Self::Shuffle {
                    dst,
                    src,
                    lane: ScalarOperand::Immediate((operand >> 21) & 31),
                    clamp: ScalarOperand::Immediate((operand >> 8) & 0x1fff),
                    predicate: ((mode >> 17) & 7) as usize,
                    mode: ShuffleMode::Up,
                }
            }
            0x7f89 if mode & !0x000e_0000 == 0 && operand & !0x03ff_ff00 == 0x0c00_0000 => {
                Self::Shuffle {
                    dst,
                    src,
                    lane: ScalarOperand::Immediate((operand >> 21) & 31),
                    clamp: ScalarOperand::Immediate((operand >> 8) & 0x1fff),
                    predicate: ((mode >> 17) & 7) as usize,
                    mode: ShuffleMode::Butterfly,
                }
            }
            0x7389 if mode & !0x000e_00ff == 0 && operand & !0xff == 0x0800_0000 => Self::Shuffle {
                dst,
                src,
                lane: ScalarOperand::Register(operand as u8),
                clamp: ScalarOperand::Register(mode as u8),
                predicate: ((mode >> 17) & 7) as usize,
                mode: ShuffleMode::Down,
            },
            0x7f89 if mode & !0x000e_0000 == 0 && operand & !0x03ff_ff00 == 0 => Self::Shuffle {
                dst,
                src,
                lane: ScalarOperand::Immediate((operand >> 21) & 31),
                clamp: ScalarOperand::Immediate((operand >> 8) & 0x1fff),
                predicate: ((mode >> 17) & 7) as usize,
                mode: ShuffleMode::Index,
            },
            0x7389 if mode & !0x000e_00ff == 0 && operand < 256 => Self::Shuffle {
                dst,
                src,
                lane: ScalarOperand::Register(operand as u8),
                clamp: ScalarOperand::Register(mode as u8),
                predicate: ((mode >> 17) & 7) as usize,
                mode: ShuffleMode::Index,
            },
            0x7589 if mode & !0x000e_0000 == 0 && operand < (1 << 21) => Self::Shuffle {
                dst,
                src,
                lane: ScalarOperand::Register(operand as u8),
                clamp: ScalarOperand::Immediate(operand >> 8),
                predicate: ((mode >> 17) & 7) as usize,
                mode: ShuffleMode::Index,
            },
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
                    && dst.is_multiple_of(2)
                    && src == 0
                    && mode == 0x0801_0000
                    && (operand < 64 || operand == u32::from(ZERO_REGISTER)) =>
            {
                Self::MoveUniformPair(dst, uniform_register(operand as u8))
            }
            0x7c82
                if dst < 64
                    && src == 0
                    && mode == 0x0800_0000
                    && (operand < 64 || operand == 255) =>
            {
                Self::MoveUniform(dst, uniform_register(operand as u8))
            }
            0x7224
                if (src == ZERO_REGISTER || operand == u32::from(ZERO_REGISTER))
                    && operand < 256
                    && mode & !0xff == 0x078e_0000 =>
            {
                Self::Move(dst, mode as u8)
            }
            // HFMA2 Rd, -RZ, RZ, hi, lo adds -0 to each literal half. This
            // preserves the literal's bits except for Blackwell's canonical NaN.
            0x7431 if src == ZERO_REGISTER && mode == 0x1ff => {
                let [lo, hi] = [operand as u16, (operand >> 16) as u16].map(|bits| {
                    if Half::from_bits(u128::from(bits)).is_nan() {
                        0x7fff
                    } else {
                        bits
                    }
                });
                Self::MoveImmediate(dst, u32::from(lo) | (u32::from(hi) << 16))
            }
            0x7435 if src == ZERO_REGISTER && operand <= 0x7ff && mode == 0x1ff => {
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
                carry_in: None,
                carry_out: None,
            },
            0x7825 if mode & !0x000e_00ff == 0x0780_0000 => Self::MultiplyAddWide {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
                signed: false,
                carry_in: None,
                carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
            },
            0x7825 if mode & !0x0380_00ff == 0x000e_0400 => Self::MultiplyAddWide {
                dst,
                multiplicand: src,
                immediate: operand,
                addend: mode as u8,
                signed: false,
                carry_in: Some(((mode >> 23) & 7) as u8),
                carry_out: None,
            },
            // IADD and IADD.X have two operands and one carry destination.
            0x7235 | 0x7835
                if mode & !0x078e_0500 == 0 && (opcode == 0x7835 || operand & 0x7fff_ff00 == 0) =>
            {
                let extended = mode & 0x400 != 0;
                Self::Add3 {
                    dst,
                    left: src,
                    right: if opcode == 0x7835 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    third: ZERO_REGISTER,
                    carry_in: [
                        if extended {
                            ((mode >> 23) & 15) as u8
                        } else {
                            15
                        },
                        15,
                    ],
                    carry_out: [((mode >> 17) & 7) as usize, TRUE_PREDICATE],
                    negated: (((mode >> 8) & 1)
                        | (if opcode == 0x7235 {
                            (operand >> 30) & 2
                        } else {
                            0
                        })) as u8,
                    extended,
                    uniform: false,
                    uniform_right: false,
                }
            }
            0x7210 | 0x7810
                if mode & !0x07ff_edff == 0 && (opcode == 0x7810 || operand & 0x7fff_ff00 == 0) =>
            {
                let immediate = opcode == 0x7810;
                let right = if immediate {
                    ScalarOperand::Immediate(operand)
                } else {
                    ScalarOperand::Register(operand as u8)
                };
                Self::Add3 {
                    dst,
                    left: src,
                    right,
                    third: mode as u8,
                    carry_in: if mode & 0x400 != 0 {
                        [((mode >> 23) & 15) as u8, ((mode >> 13) & 15) as u8]
                    } else {
                        [15; 2]
                    },
                    carry_out: [((mode >> 17) & 7) as usize, ((mode >> 20) & 7) as usize],
                    negated: (((mode >> 8) & 1)
                        | (if immediate { 0 } else { (operand >> 30) & 2 })
                        | ((mode >> 9) & 4)) as u8,
                    extended: mode & 0x400 != 0,
                    uniform: false,
                    uniform_right: false,
                }
            }
            0x7290 | 0x7890
                if (dst < 64 || dst == 255)
                    && (src < 64 || src == ZERO_REGISTER)
                    && (opcode == 0x7890
                        || operand & !0x8000_003f == 0
                        || (operand == u32::from(ZERO_REGISTER)
                            && (matches!(mode, 0x0fff_e0ff | 0x0fff_e1ff)
                                || mode & !0x038e_0000 == 0x0871_e4ff
                                || mode & !0x0380_e03f == 0x087e_0400)))
                    && (matches!(mode, 0x0ff1_e03f | 0x0fff_e03f | 0x087f_e43f | 0x0ff1_e0ff)
                        || matches!(mode, 0x0ff1_e0ff | 0x087f_e4ff)
                        || mode & !0x000e_0000 == 0x0ff1_e0ff
                        || mode & !0x000e_003f == 0x0ff1_e000
                        || mode & !0x038e_0000 == 0x0871_e4ff
                        // UIADD3.X with two uniform carry inputs and a third register.
                        || (opcode == 0x7290 && mode & !0x0380_e03f == 0x087e_0400)
                        || (opcode == 0x7290 && mode == 0x0fff_e805)
                        || mode == 0x0fff_e1ff
                        || (opcode == 0x7290 && matches!(mode, 0x0ff1_e1ff | 0x087f_e5ff))) =>
            {
                let extended = mode & 0x400 != 0;
                Self::Add3 {
                    dst: uniform_register(dst),
                    left: uniform_register(src),
                    right: if opcode == 0x7890 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(uniform_register(operand as u8))
                    },
                    third: uniform_register(mode as u8),
                    carry_in: if extended {
                        [((mode >> 23) & 15) as u8, ((mode >> 13) & 15) as u8]
                    } else {
                        [15; 2]
                    },
                    carry_out: [((mode >> 17) & 7) as usize, TRUE_PREDICATE],
                    // The high bit negates a register source. For immediate
                    // UIADD3 it is part of the signed immediate itself.
                    negated: (((mode >> 8) & 1)
                        | if opcode == 0x7290 {
                            (operand >> 30) & 2
                        } else {
                            0
                        }
                        | ((mode >> 9) & 4)) as u8,
                    extended,
                    uniform: true,
                    uniform_right: false,
                }
            }
            // Released CUB exclusive scan writes both carry predicates from
            // a lane + uniform + lane IADD3.
            0x7c10
                if mode & !0xff == 0x0f91_e000
                    && (mode as u8) < 64
                    && operand < 64 =>
            {
                Self::Add3 {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    third: mode as u8,
                    carry_in: [15; 2],
                    carry_out: [((mode >> 17) & 7) as usize, ((mode >> 20) & 7) as usize],
                    negated: 0,
                    extended: false,
                    uniform: false,
                    uniform_right: true,
                }
            }
            0x7c10 if mode & !0x000e_0100 == 0x0ff1_e0ff && operand & !0x8000_003f == 0 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: operand as u8,
                    third: None,
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                    negate_third: false,
                    carry_in: None,
                    carry_in_second: None,
                    carry_out: ((mode >> 17) & 7) as usize,
                }
            }
            0x7c10 if mode & !0x0380_0000 == 0x087f_e4ff && operand & !0x8000_003f == 0 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: (operand & 0x3f) as u8,
                    third: None,
                    negate_left: false,
                    negate_right: operand & 0x8000_0000 != 0,
                    negate_third: false,
                    carry_in: Some(((mode >> 23) & 7) as usize),
                    carry_in_second: Some(((mode >> 13) & 15) as u8),
                    carry_out: TRUE_PREDICATE,
                }
            }
            // Released PSTL reduce emits IADD3.X with two carry inputs, both PT.
            0x7c10 if mode & !0x0380_0000 == 0x087e_e4ff && operand & !0x8000_003f == 0 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: (operand & 0x3f) as u8,
                    third: None,
                    negate_left: false,
                    negate_right: operand & 0x8000_0000 != 0,
                    negate_third: false,
                    carry_in: Some(((mode >> 23) & 7) as usize),
                    carry_in_second: Some(((mode >> 13) & 15) as u8),
                    carry_out: TRUE_PREDICATE,
                }
            }
            // The released CUB exclusive scan also uses a third lane source
            // and both predicate inputs with the uniform IADD3.X form.
            0x7c10 if mode & !0xff == 0x087e_2400 && (mode as u8) < 64 && operand < 64 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: operand as u8,
                    third: Some(mode as u8),
                    negate_left: false,
                    negate_right: false,
                    negate_third: false,
                    carry_in: Some(((mode >> 23) & 7) as usize),
                    carry_in_second: Some(((mode >> 13) & 15) as u8),
                    carry_out: TRUE_PREDICATE,
                }
            }
            // CCCL mdspan and PSTL use PT carry destinations and lane third sources.
            0x7c10 if mode & !0x9ff == 0x0fff_e000 && operand & !0x8000_003f == 0 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: (operand & 0x3f) as u8,
                    third: Some(mode as u8),
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                    negate_third: mode & 0x800 != 0,
                    carry_in: None,
                    carry_in_second: None,
                    carry_out: TRUE_PREDICATE,
                }
            }
            0x7c35 if mode & !0x000e_0100 == 0x0f80_0000 && operand & !0x8000_003f == 0 => {
                Self::AddUniform {
                    dst,
                    left: src,
                    right: operand as u8,
                    third: None,
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                    negate_third: false,
                    carry_in: None,
                    carry_in_second: None,
                    carry_out: ((mode >> 17) & 7) as usize,
                }
            }
            0x7235 | 0x7835
                if mode & !0x000e_0100 == 0x0780_0200
                    && (opcode == 0x7835 || operand & !0x8000_00ff == 0) =>
            {
                Self::AddWide {
                    dst,
                    left: src,
                    right: if opcode == 0x7835 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    uniform_right: false,
                    negate_left: mode & 0x100 != 0,
                    negate_right: opcode == 0x7235 && operand & 0x8000_0000 != 0,
                    carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
                    carry_in: None,
                }
            }
            0x7235 | 0x7835
                if mode & !0x038e_0100 == 0x0000_0600
                    && (opcode == 0x7835 || operand & !0x8000_00ff == 0) =>
            {
                Self::AddWide {
                    dst,
                    left: src,
                    right: if opcode == 0x7835 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    uniform_right: false,
                    negate_left: mode & 0x100 != 0,
                    negate_right: opcode == 0x7235 && operand & 0x8000_0000 != 0,
                    carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
                    carry_in: Some(((mode >> 23) & 7) as u8),
                }
            }
            0x7c35 if mode & !0x000e_0100 == 0x0f80_0200 && operand & !0x8000_007f == 0 => {
                Self::AddWide {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    uniform_right: true,
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                    carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
                    carry_in: None,
                }
            }
            0x7c35 if mode & !0x038e_0100 == 0x0800_0600 && operand & !0x8000_003f == 0 => {
                Self::AddWide {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    uniform_right: true,
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                    carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
                    carry_in: Some(((mode >> 23) & 7) as u8),
                }
            }
            // Released PSTL transform-reduce emits 32-bit IADD.X with a uniform source.
            0x7c35 if mode == 0x0b8e_0400 && operand < 64 => Self::AddUniform {
                dst,
                left: src,
                right: operand as u8,
                third: None,
                negate_left: false,
                negate_right: false,
                negate_third: false,
                carry_in: Some(TRUE_PREDICATE),
                carry_in_second: None,
                carry_out: TRUE_PREDICATE,
            },
            0x7297 | 0x7897
                if (mode & !0x1ff == 0x0fff_e000
                    || mode & !0x000e_0000 == 0x0ff1_e0ff
                    || mode & !0x038e_0000 == 0x0871_e4ff)
                    && (dst < 64 || dst == ZERO_REGISTER)
                    && (src < 64
                        || (src == ZERO_REGISTER && mode & !0x038e_0000 == 0x0871_e4ff)
                        || (opcode == 0x7297
                            && src == ZERO_REGISTER
                            && mode & !0x000e_0000 == 0x0ff1_e0ff))
                    && (mode as u8 == 0xff
                        || (opcode == 0x7297
                            && (mode as u8) < 64
                            && (mode as u8).is_multiple_of(2)))
                    && (opcode == 0x7897 || operand == 0xff || operand & !0x8000_003f == 0) =>
            {
                // The released form can discard the result in URZ while retaining UP0.
                Self::AddUniformPair {
                    dst: uniform_register(dst),
                    left: uniform_register(src),
                    right: if opcode == 0x7897 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(if operand == 0xff {
                            UNIFORM_ZERO_REGISTER as u8
                        } else {
                            operand as u8
                        })
                    },
                    third: (mode as u8 != 0xff).then_some(mode as u8),
                    negate_left: mode & 0x100 != 0,
                    negate_right: opcode == 0x7297 && operand & 0x8000_0000 != 0,
                    carry_in: (mode & 0x400 != 0)
                        .then_some([((mode >> 23) & 15) as u8, ((mode >> 13) & 15) as u8]),
                    carry_out: [((mode >> 17) & 7) as usize, ((mode >> 20) & 7) as usize],
                }
            }
            // Released CUB radix sort uses UBMSK with a zero start and uniform width.
            0x729b if dst < 64 && src == ZERO_REGISTER && operand < 64 && mode == 0x0800_0000 => {
                Self::MaskLowBits {
                    dst,
                    width: operand as u8,
                    uniform: true,
                    uniform_destination: true,
                }
            }
            // Released PSTL sort uses BMSK with zero start and register or uniform width.
            0x721b | 0x7c1b
                if mode == if opcode == 0x7c1b { 0x0800_0000 } else { 0 }
                    && src == ZERO_REGISTER
                    && operand < if opcode == 0x7c1b { 64 } else { 256 } =>
            {
                Self::MaskLowBits {
                    dst,
                    width: operand as u8,
                    uniform: opcode == 0x7c1b,
                    uniform_destination: false,
                }
            }
            0x7819 if matches!(mode & !0xff, 0x0001_0200 | 0x0001_0e00) && operand < 64 => {
                Self::ShiftLeftHigh {
                    dst,
                    low: src,
                    high: mode as u8,
                    shift: operand,
                }
            }
            0x7c0c
                if matches!(mode & !0x000e_0070, 0x0bf0_6000 | 0x0bf0_6100)
                    && dst == 0
                    && operand < 64 =>
            {
                Self::CompareUnsigned {
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    destination: ((mode >> 17) & 7) as usize,
                    input: ((mode >> 4) & 7) as usize,
                    extended: mode & 0x100 != 0,
                    uniform: false,
                    greater_or_equal: true,
                }
            }
            0x728c
                if matches!(
                    mode & !0x000e_0070,
                    0x0bf0_1000 | 0x0bf0_1100 | 0x0bf0_6000 | 0x0bf0_6100
                ) && dst == 0
                    && (operand < 64 || operand == u32::from(ZERO_REGISTER))
                    && (src < 64 || src == ZERO_REGISTER) =>
            {
                // Blackwell also uses 0xff for URZ in this register form.
                Self::CompareUnsigned {
                    left: uniform_register(src),
                    right: ScalarOperand::Register(uniform_register(operand as u8)),
                    destination: ((mode >> 17) & 7) as usize,
                    input: ((mode >> 4) & 7) as usize,
                    extended: mode & 0x100 != 0,
                    uniform: true,
                    greater_or_equal: mode & 0x4000 != 0,
                }
            }
            0x788c if mode & !0x000e_0000 == 0x0bf0_6070 && dst == 0 && src < 64 => {
                Self::CompareUnsigned {
                    left: src,
                    right: ScalarOperand::Immediate(operand),
                    destination: ((mode >> 17) & 7) as usize,
                    input: TRUE_PREDICATE,
                    extended: false,
                    uniform: true,
                    greater_or_equal: true,
                }
            }
            0x788c if mode & !0x000e_0000 == 0x0bf1_6070 && dst == 0 && src < 64 => {
                Self::CompareWideUnsigned {
                    left: src,
                    right: ScalarOperand::Immediate(operand),
                    destination: ((mode >> 17) & 7) as usize,
                    uniform: true,
                    greater_or_equal: true,
                }
            }
            0x7980 if mode == 0x0010_0900 && operand == 0 => {
                Self::LoadClusterShared { dst, address: src }
            }
            0x7385 if mode & !0xff == 0x0010_0900 && operand == 0 && dst == 0 => {
                Self::StoreClusterShared {
                    src: mode as u8,
                    address: src,
                }
            }
            // ENL2 names two four-register halves of a 256-bit transfer.
            0x797e
                if operand & !0x3ff == 0xfe00_0000
                    && dst < 252
                    && dst.is_multiple_of(4)
                    && src.is_multiple_of(2)
                    && (mode & !0xff) == 0x0812_1900
                    && (mode as u8) < 252
                    && (mode as u8).is_multiple_of(4)
                    && (mode as u8) != dst =>
            {
                Self::LoadGlobal {
                    dst,
                    second_destination: Some(mode as u8),
                    address: src,
                    descriptor: operand as u8,
                    // The released mdspan copy uses 0, +0x20, +0x40 and
                    // +0x60 bytes in this two-bit displacement field.
                    offset: ((operand >> 8) & 3) as i32 * 32,
                    width: 32,
                    generic: false,
                    signed: false,
                }
            }
            0x797f
                if matches!(
                    (operand & 0xf800_0000, mode & !0x3f),
                    (0xf800_0000, 0x0f12_1800)
                        | (0xd800_0000, 0x0912_1800)
                        | (0xd800_0000, 0x0f12_1800)
                )
                    && (operand as u8) < 252
                    && (operand as u8).is_multiple_of(4)
                    && src.is_multiple_of(2)
                    && dst < 252
                    && (operand & 0xf800_0000 == 0xd800_0000 || dst.is_multiple_of(4)) =>
            {
                Self::StoreGlobal {
                    src: operand as u8,
                    second_source: Some(dst),
                    // CUB TopK updates k, len, and key bits without replacing
                    // previous_len in the third word of its counter.
                    word_mask: match (operand & 0xf800_0000, mode & !0x3f) {
                        (0xd800_0000, 0x0912_1800) => 0x3b,
                        (0xd800_0000, 0x0f12_1800) => 0xfb,
                        _ => 0xff,
                    },
                    address: src,
                    descriptor: mode as u8,
                    // Bits 8..26 hold a signed displacement in 32-byte units.
                    // Bits 0..7 name the first four-register source.
                    offset: ((operand & !0xff).wrapping_shl(5) as i32) >> 8,
                    width: 32,
                    system: false,
                    generic: false,
                }
            }
            0x7981 | 0x7980
                if (operand as u8) < 64
                    || (opcode == 0x7981 && (operand as u8) < super::UNIFORM_REGISTERS as u8) =>
            {
                let width = match (opcode, mode) {
                    // LD.E cache priority and scope do not change the byte width.
                    (
                        0x7980,
                        0x0c00_1100 | 0x0c10_1100 | 0x0c10_b100 | 0x0c10_f100 | 0x0c11_5100,
                    )
                    | (
                        0x7981,
                        0x0c1e_1300 | 0x0c1e_1100 | 0x0c1e_9100 | 0x0c1e_9300 | 0x0c1e_f100
                        | 0x0c1f_5100,
                    ) => 1,
                    (
                        0x7980,
                        0x0c00_1500 | 0x0c10_1500 | 0x0c10_b500 | 0x0c10_f500 | 0x0c11_5500,
                    ) => 2,
                    (0x7981, 0x0c1e_1500 | 0x0c1e_1700 | 0x0c1e_9500 | 0x0c1f_5500) => 2,
                    (0x7981, 0x0c1e_1900 | 0x0c1e_9900 | 0x0c1e_f900 | 0x0c1f_5900)
                    | (
                        0x7980,
                        0x0c00_1900 | 0x0c10_1900 | 0x0c10_b900 | 0x0c10_f900 | 0x0c11_5900,
                    ) => 4,
                    (0x7981, 0x0c1e_1b00 | 0x0c1e_9b00 | 0x0c1e_fb00 | 0x0c1f_5b00)
                    | (
                        0x7980,
                        0x0c00_1b00 | 0x0c10_1b00 | 0x0c10_bb00 | 0x0c10_fb00 | 0x0c11_5b00,
                    ) => 8,
                    // Cache policy and scope do not change the 128-bit load width.
                    (0x7981, 0x0c1e_1d00 | 0x0c1e_9d00 | 0x0c1e_fd00 | 0x0c1f_5d00)
                    | (
                        0x7980,
                        0x0c00_1d00 | 0x0c10_1d00 | 0x0c10_bd00 | 0x0c10_fd00 | 0x0c11_5d00,
                    ) => 16,
                    _ => {
                        log::debug!(
                            "Unsupported global load encoding opcode={opcode:#06x}, encoding={low:#018x}/{high:#018x}"
                        );
                        return Err(invalid("Unsupported global load encoding"));
                    }
                };
                Self::LoadGlobal {
                    dst,
                    second_destination: None,
                    address: src,
                    descriptor: operand as u8,
                    offset: (operand as i32) >> 8,
                    width,
                    generic: opcode == 0x7980,
                    signed: matches!(mode, 0x0c1e_1300 | 0x0c1e_1700 | 0x0c1e_9300),
                }
            }
            0x7986 | 0x7985 if dst == 0 && (mode as u8) < 127 => {
                let encoding = mode & !0xff;
                let (width, system) = match encoding {
                    // The released CUB warp stores use EF eviction priority.
                    // Cache policy does not change the checked memory write.
                    0x0c00_1100 | 0x0c10_1100 | 0x0c10_b100 | 0x0c10_f100 => (1, false),
                    0x0c00_1500 | 0x0c10_1500 | 0x0c10_b500 | 0x0c10_f500 => (2, false),
                    0x0c00_1900 | 0x0c10_1900 | 0x0c10_b900 | 0x0c10_f900 => (4, false),
                    0x0c00_1b00 | 0x0c10_1b00 | 0x0c10_bb00 | 0x0c10_fb00 => (8, false),
                    0x0c11_5100 => (1, true),
                    0x0c11_5500 => (2, true),
                    0x0c10_1d00 | 0x0c10_bd00 | 0x0c10_fd00 => (16, false),
                    0x0c11_5900 => (4, true),
                    0x0c11_5b00 => (8, true),
                    0x0c11_5d00 => (16, true),
                    _ => return Err(invalid("Unsupported global store encoding")),
                };
                Self::StoreGlobal {
                    src: operand as u8,
                    second_source: None,
                    word_mask: 0xff,
                    address: src,
                    descriptor: mode as u8,
                    offset: (operand as i32) >> 8,
                    width,
                    system,
                    generic: opcode == 0x7985,
                }
            }
            0x798e
                if matches!(mode & !0x3f, 0x0c12_e500 | 0x0c10_e580 | 0x0c13_4500) && dst == 0 =>
            {
                Self::ReduceAdd64 {
                    system: mode & 0x10000 != 0,
                    src: operand as u8,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: (operand as i32) >> 8,
                }
            }
            0x798e if dst == 0 && (operand as u8) < 64 && mode & !0x3f == 0x0c12_e100 => {
                Self::Atomic {
                    system: false,
                    dst: ZERO_REGISTER,
                    predicate: TRUE_PREDICATE,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: (operand as i32) >> 8,
                    operands: AtomicOperands::Add32(operand as u8),
                }
            }
            0x79a6 if dst == 0 && (operand as u8) < 64 && mode & !0x3f == 0x0c12_f300 => {
                Self::Atomic {
                    system: false,
                    dst: ZERO_REGISTER,
                    predicate: TRUE_PREDICATE,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: (operand as i32) >> 8,
                    operands: AtomicOperands::AddFloat32(operand as u8),
                }
            }
            0x798e
                if dst == 0
                    && matches!(mode & !0x3f, 0x0c92_e100 | 0x0c92_e500)
                    && operand < 256 =>
            {
                Self::Atomic {
                    system: true,
                    dst: ZERO_REGISTER,
                    predicate: TRUE_PREDICATE,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: (operand as i32) >> 8,
                    operands: AtomicOperands::Extremum {
                        src: operand as u8,
                        wide: mode & 0x400 != 0,
                        signed: false,
                        minimum: true,
                    },
                }
            }
            0x798e if dst == 0 && operand < 256 && mode & !0x3f == 0x0d12_e100 => Self::Atomic {
                system: true,
                dst: ZERO_REGISTER,
                predicate: TRUE_PREDICATE,
                address: src,
                descriptor: (mode & 0x3f) as u8,
                offset: (operand as i32) >> 8,
                operands: AtomicOperands::Extremum {
                    src: operand as u8,
                    wide: false,
                    signed: false,
                    minimum: false,
                },
            },
            // ATOMS.CAST.SPIN.64 reports whether the shared-memory CAS won;
            // the released kernel branches back to its load when it did not.
            0x758d
                if dst == 0
                    && matches!(
                        mode & !0x000e_00ff,
                        0x0180_0000 | 0x0180_0400
                    ) =>
            {
                Self::AtomicSharedCompareSwap {
                    dst: None,
                    address: src,
                    offset: (operand as i32) >> 8,
                    compare: operand as u8,
                    value: mode as u8,
                    predicate: Some(((mode >> 17) & 7) as usize),
                    wide: mode & 0x400 != 0,
                }
            }
            0x738d
                if dst < 64 && src < 64 && operand < 64 && mode & !(0x400 | 0x3f) == 0 =>
            {
                // ATOMS.CAS writes the previous shared value to its destination.
                Self::AtomicSharedCompareSwap {
                    dst: Some(dst),
                    address: src,
                    offset: (operand as i32) >> 8,
                    compare: operand as u8,
                    value: mode as u8,
                    predicate: None,
                    wide: mode & 0x400 != 0,
                }
            }
            // Released PSTL none_of and CUB block reduce use uniform shared
            // addresses for ATOMS.MIN and ATOMS.ADD respectively.
            0x798c
                if dst == ZERO_REGISTER
                    && src == ZERO_REGISTER
                    && matches!(mode & !0x3f, 0x0880_0000 | 0x0800_0000) =>
            {
                Self::AtomicSharedReduce {
                    address: (mode & 0x3f) as u8,
                    uniform_address: true,
                    offset: (operand as i32) >> 8,
                    value: operand as u8,
                    minimum: mode & 0x0080_0000 != 0,
                }
            }
            // libcu++ returns the previous extremum or exchange value
            // from a uniform-addressed shared-memory atomic.
            0x798c
                if dst < 64
                    && src == ZERO_REGISTER
                    && matches!(
                        mode & !0x3f,
                        0x0900_0200 | 0x0880_0200 | 0x0900_0000 | 0x0880_0000 | 0x0c00_0000
                    )
                    && ((operand as u8) < 64 || operand as u8 == ZERO_REGISTER) =>
            {
                let operation = match mode & !0x3f {
                    0x0900_0200 | 0x0900_0000 => SharedAtomicOperation::Extremum32 {
                        signed: mode & 0x200 != 0,
                        minimum: false,
                    },
                    0x0880_0200 | 0x0880_0000 => SharedAtomicOperation::Extremum32 {
                        signed: mode & 0x200 != 0,
                        minimum: true,
                    },
                    0x0c00_0000 => SharedAtomicOperation::Exchange32,
                    _ => unreachable!(),
                };
                Self::AtomicSharedOperation {
                    dst,
                    address: (mode & 0x3f) as u8,
                    uniform_address: true,
                    offset: (operand as i32) >> 8,
                    value: operand as u8,
                    operation,
                }
            }
            0x738c
                if dst == ZERO_REGISTER
                    && src < 64
                    && (operand as u8) < 64
                    && mode == 0x0280_0000 =>
            {
                Self::AtomicSharedOperation {
                    dst,
                    address: src,
                    uniform_address: false,
                    offset: (operand as i32) >> 8,
                    value: operand as u8,
                    operation: SharedAtomicOperation::And32,
                }
            }
            // The released CDP device runtime uses the register-addressed
            // counterpart of the existing unsigned shared minimum.
            0x738c
                if dst == ZERO_REGISTER
                    && src < 64
                    && (operand as u8) < 64
                    && mode == 0x0080_0000 =>
            {
                Self::AtomicSharedReduce {
                    address: src,
                    uniform_address: false,
                    offset: (operand as i32) >> 8,
                    value: operand as u8,
                    minimum: true,
                }
            }
            // Each active lane contributes one to the shared counter. The
            // released radix-sort kernel discards the previous value.
            0x7f8c
                if dst == ZERO_REGISTER
                    && operand as u8 == 0
                    && mode & !0xff == 0x0d80_0000
                    && ((mode as u8) < 64 || mode as u8 == 0xff) =>
            {
                Self::AtomicSharedIncrement {
                    address: src,
                    uniform_offset: uniform_register(mode as u8),
                    offset: (operand as i32) >> 8,
                }
            }
            0x738c if src < ZERO_REGISTER && (operand as u8) < ZERO_REGISTER && mode == 0 => {
                Self::AtomicSharedAdd {
                    dst,
                    address: src,
                    offset: (operand as i32) >> 8,
                    value: operand as u8,
                }
            }
            0x738b | 0x73a9 if mode & !0x000e_00ff == 0x0010_a100 => Self::Atomic {
                system: false,
                dst,
                predicate: ((mode >> 17) & 7) as usize,
                address: src,
                descriptor: UNIFORM_ZERO_REGISTER as u8,
                offset: (operand as i32) >> 8,
                operands: AtomicOperands::CompareExchange32(operand as u8, mode as u8),
            },
            0x738b | 0x73a9
                if matches!(
                    mode & !0x000e_00ff,
                    0x0010_e100 | 0x0010_e500 | 0x0011_4100 | 0x0011_4500
                ) =>
            {
                let compare = operand as u8;
                let value = mode as u8;
                let operands = if mode & 0x400 == 0 {
                    AtomicOperands::CompareExchange32(compare, value)
                } else {
                    AtomicOperands::CompareExchange64(compare, value)
                };
                Self::Atomic {
                    system: mode & 0x10000 != 0,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: UNIFORM_ZERO_REGISTER as u8,
                    offset: (operand as i32) >> 8,
                    operands,
                }
            }
            0x798a | 0x79a8
                // Signed and unsigned 32-bit add have the same wrapped result.
                if matches!(
                    mode & !0x000e_003f,
                    0x0810_b100 | 0x0810_b300 | 0x0810_f100 | 0x0810_f300
                )
                    && operand & 0x8000_0000 != 0 =>
            {
                Self::Atomic {
                    system: mode & 0x10000 != 0,
                    dst,
                    predicate: TRUE_PREDICATE,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands: AtomicOperands::Add32(operand as u8),
                }
            }
            0x798a | 0x79a8
                if matches!(
                    mode & !0x000e_003f,
                    0x0810_b500 | 0x0810_f500 | 0x0811_5100 | 0x0811_5300 | 0x0811_5500
                ) && operand & 0x8000_0000 != 0 =>
            {
                let operands = if mode & 0x400 != 0 {
                    AtomicOperands::Add64(operand as u8)
                } else {
                    AtomicOperands::Add32(operand as u8)
                };
                Self::Atomic {
                    system: mode & 0x10000 != 0,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands,
                }
            }
            // Released CUB top-k uses a GPU-scope bounded increment counter.
            0x79a8 if mode & !0x000e_003f == 0x0990_f100 && operand & 0x8000_0000 != 0 => {
                Self::Atomic {
                    system: false,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands: AtomicOperands::Increment32(operand as u8),
                }
            }
            0x798a if mode & !0x3f == 0x0a9e_f100 && operand & 0x8000_0000 != 0 => Self::Atomic {
                system: false,
                dst,
                predicate: TRUE_PREDICATE,
                address: src,
                descriptor: (mode & 0x3f) as u8,
                offset: ((operand << 1) as i32) >> 9,
                operands: AtomicOperands::And32(operand as u8),
            },
            0x79a8
                if matches!(
                    mode & !0x000e_003f,
                    0x0a90_f100 | 0x0a90_f500 | 0x0b10_f100 | 0x0b10_f500 | 0x0c10_f500
                ) && operand & 0x8000_0000 != 0 =>
            {
                let operands = match mode & !0x000e_003f {
                    0x0a90_f100 => AtomicOperands::And32(operand as u8),
                    0x0a90_f500 => AtomicOperands::And64(operand as u8),
                    0x0b10_f100 => AtomicOperands::Or32(operand as u8),
                    0x0b10_f500 => AtomicOperands::Or64(operand as u8),
                    0x0c10_f500 => AtomicOperands::Exchange64(operand as u8),
                    _ => unreachable!(),
                };
                Self::Atomic {
                    system: false,
                    dst,
                    predicate: TRUE_PREDICATE,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands,
                }
            }
            0x79a8
                if matches!(
                    mode & !0x000e_003f,
                    0x0a91_5100
                        | 0x0a91_5500
                        | 0x0b11_5100
                        | 0x0b11_5500
                        | 0x0b91_5100
                        | 0x0b91_5500
                ) && operand & 0x8000_0000 != 0 =>
            {
                let operands = match mode & !0x000e_003f {
                    0x0a91_5100 => AtomicOperands::And32(operand as u8),
                    0x0a91_5500 => AtomicOperands::And64(operand as u8),
                    0x0b11_5100 => AtomicOperands::Or32(operand as u8),
                    0x0b11_5500 => AtomicOperands::Or64(operand as u8),
                    0x0b91_5100 => AtomicOperands::Xor32(operand as u8),
                    0x0b91_5500 => AtomicOperands::Xor64(operand as u8),
                    _ => unreachable!(),
                };
                Self::Atomic {
                    system: true,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands,
                }
            }
            0x798a | 0x79a8 if mode & !0x000e_003f == 0x0c11_5500 && operand & 0x8000_0000 != 0 => {
                Self::Atomic {
                    system: true,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    // Bit 31 tags the extended address form above the signed displacement.
                    offset: ((operand << 1) as i32) >> 9,
                    operands: AtomicOperands::Exchange64(operand as u8),
                }
            }
            0x798a | 0x79a8
                if matches!(
                    mode & !0x000e_003f,
                    0x0c11_5100 | 0x0c10_f100 | 0x0c10_b100
                )
                    && operand & 0x8000_0000 != 0 =>
            {
                Self::Atomic {
                    system: mode & 0x10000 != 0,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands: AtomicOperands::Exchange32(operand as u8),
                }
            }
            0x798a | 0x79a8
                if matches!(
                    mode & !0x000e_063f,
                    0x0890_f100
                        | 0x0891_5100
                        | 0x0891_5500
                        | 0x0911_5100
                        | 0x0911_5500
                        | 0x0910_f100
                ) && operand & 0x8000_0000 != 0 =>
            {
                Self::Atomic {
                    system: mode & 0x10000 != 0,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands: AtomicOperands::Extremum {
                        src: operand as u8,
                        wide: mode & 0x400 != 0,
                        signed: mode & 0x200 != 0,
                        minimum: mode & 0x0100_0000 == 0,
                    },
                }
            }
            0x79a2 | 0x79a3
                if matches!(mode & !0x000e_003f, 0x0c11_5300 | 0x0c11_5f00)
                    && operand & 0x8000_0000 != 0 =>
            {
                let operands = if mode & 0x400 != 0 {
                    AtomicOperands::AddFloat64(operand as u8)
                } else {
                    AtomicOperands::AddFloat32(operand as u8)
                };
                Self::Atomic {
                    system: true,
                    dst,
                    predicate: ((mode >> 17) & 7) as usize,
                    address: src,
                    descriptor: (mode & 0x3f) as u8,
                    offset: ((operand << 1) as i32) >> 9,
                    operands,
                }
            }
            0x74a4
                if dst < 64
                    && src < 64
                    && mode & !0x3f == 0x0f8e_0200 =>
            {
                // Released sm_120 code uses UIMAD URdst, URsrc, URthird,
                // imm32. The immediate is the addend even when it fits in
                // 16 bits (as in the device runtime's 0x5d1f form).
                Self::UniformMultiplyAdd {
                    dst,
                    left: src,
                    right: ScalarOperand::Register((mode & 0x3f) as u8),
                    addend: ScalarOperand::Immediate(operand),
                    negate_addend: false,
                    wide: false,
                    high: false,
                    carry_out: TRUE_PREDICATE,
                    carry_in: None,
                }
            }
            0x72a4 | 0x78a4 | 0x72a5 | 0x78a5
                if dst < 64
                    && (src < 64 || src == ZERO_REGISTER)
                    && (matches!(opcode, 0x78a4 | 0x78a5) || operand < 64 || operand == u32::from(ZERO_REGISTER))
                    && (matches!(opcode, 0x72a4 | 0x78a4)
                        && (mode & !0x3f == 0x0f8e_0200
                            || mode == 0x0f8e_02ff
                            || mode & !0x0380_003f == 0x080e_0600
                            || (opcode == 0x78a4 && mode == 0x0f8e_0a04))
                        || matches!(opcode, 0x72a5 | 0x78a5)
                            && (matches!(mode & !0x000e_003f, 0x0f80_0000 | 0x0f80_0200)
                                || mode & !0x0380_003f == 0x080e_0400
                                // The 0xff URZ addend also permits a carry destination
                                // (UP0 in SM120 mul_hi, UPT in DeviceScan).
                                || matches!(mode & !0x000e_0000, 0x0f80_00ff | 0x0f80_02ff))) =>
            {
                // The wide forms can encode URZ as 0x3f or 0xff.
                Self::UniformMultiplyAdd {
                    dst,
                    left: uniform_register(src),
                    right: if matches!(opcode, 0x78a4 | 0x78a5) {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(uniform_register(operand as u8))
                    },
                    addend: ScalarOperand::Register(uniform_register(mode as u8)),
                    negate_addend: mode & 0x800 != 0,
                    wide: matches!(opcode, 0x72a5 | 0x78a5),
                    high: false,
                    carry_out: ((mode >> 17) & 7) as usize,
                    carry_in: (mode & 0x400 != 0).then_some(((mode >> 23) & 7) as usize),
                }
            }
            0x72a6 | 0x78a6
                if dst < 64
                    && (src < 64 || src == ZERO_REGISTER)
                    && (opcode == 0x78a6 || operand < 64 || operand == 255)
                    && mode & !0x3f == 0x0f8e_0000 =>
            {
                Self::UniformMultiplyAdd {
                    dst,
                    left: uniform_register(src),
                    right: if opcode == 0x78a6 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(uniform_register(operand as u8))
                    },
                    addend: ScalarOperand::Register((mode & 0x3f) as u8),
                    negate_addend: false,
                    wide: false,
                    high: true,
                    carry_out: TRUE_PREDICATE,
                    carry_in: None,
                }
            }
            // IMAD.WIDE encodes the same carry destination for R and UR multipliers.
            0x7225 | 0x7c25
                if (opcode == 0x7225 && operand < 256
                    && (mode & !0x000e_00ff == 0x0780_0000
                        || mode & !0xff == 0x078e_0200
                        || mode & !0x0380_00ff == 0x000e_0400))
                    || (opcode == 0x7c25 && operand < 64
                        && (mode & !0x000e_00ff == 0x0f80_0000
                            || mode & !0x000e_00ff == 0x0f80_0200
                            || mode & !0x0380_00ff == 0x080e_0400)) =>
            {
                Self::MultiplyWideMixed {
                    dst,
                    left: src,
                    right: operand as u8,
                    right_uniform: opcode == 0x7c25,
                    addend: mode as u8,
                    addend_uniform: false,
                    carry_out: (((mode >> 17) & 7) < 7).then_some(((mode >> 17) & 7) as usize),
                    carry_in: (mode & 0x400 != 0).then_some(((mode >> 23) & 7) as u8),
                    signed: mode & 0x200 != 0,
                }
            }
            0x7e25
                if operand < 64
                    && (matches!(mode & !0xff, 0x0f8e_0000 | 0x0f8e_0200)
                        || mode & !0x0380_00ff == 0x080e_0400) =>
            {
                Self::MultiplyWideMixed {
                    dst,
                    left: src,
                    right: mode as u8,
                    right_uniform: false,
                    addend: operand as u8,
                    addend_uniform: true,
                    carry_out: None,
                    carry_in: (mode & 0x400 != 0).then_some(((mode >> 23) & 7) as u8),
                    signed: mode & 0x200 != 0,
                }
            }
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
            0x7899 if dst < 63 && src < 63 && operand < 32 && mode == 0x0801_02ff => {
                Self::UniformFunnelShiftLeft {
                    dst,
                    low: src,
                    high: UNIFORM_ZERO_REGISTER as u8,
                    shift: operand,
                    high_result: true,
                }
            }
            0x7299 if dst < 64 && src < 64 && operand < 64 && mode == 0x0800_06ff => {
                Self::UniformShiftLeftRegister(dst, src, operand as u8)
            }
            // CUDA's device-launch runtime shifts a 64-bit uniform pair by
            // another uniform register when packing a queue entry.
            0x7299 if dst < 64 && src < 64 && operand < 64 && mode & !0x3f == 0x0800_1200 => {
                Self::UniformFunnelShiftRightRegister {
                    dst,
                    low: src,
                    high: (mode & 0x3f) as u8,
                    shift: operand as u8,
                }
            }
            0x7299
                if dst < 64
                    && src == ZERO_REGISTER
                    && operand < 64
                    && mode & !0x3f == 0x0801_1600 =>
            {
                // USHF.R.U32.HI dst, URZ, shift, high: the third operand
                // supplies the count, while the fourth supplies the value.
                Self::UniformShiftRightRegister(dst, (mode & 0x3f) as u8, operand as u8)
            }
            // URZ in the fourth operand uses 0xff here; this is the low
            // result of USHF.R.U32 even though bit 10 is set.
            0x7899 if dst < 64 && src < 64 && operand < 32 && mode == 0x0800_16ff => {
                Self::UniformFunnelShiftRight {
                    dst,
                    low: src,
                    high: UNIFORM_ZERO_REGISTER as u8,
                    shift: operand,
                    high_result: false,
                }
            }
            0x7899
                if dst < 64
                    && (src < 64 || src == 0xff)
                    && operand < 32
                    && matches!(mode & !0x3f, 0x0800_1000 | 0x0800_1200 | 0x0801_1600) =>
            {
                // The released CDP USHF.R.S64 low result has the same bits
                // as this logical shift for the admitted 0..31 count.
                Self::UniformFunnelShiftRight {
                    dst,
                    low: uniform_register(src),
                    high: (mode & 0x3f) as u8,
                    shift: operand,
                    high_result: mode & 0x400 != 0,
                }
            }
            0x7899
                if dst < 64
                    && (src < 64 || src == ZERO_REGISTER)
                    && operand < 32
                    && (matches!(mode & !0x3f, 0x0800_0600 | 0x0801_0200 | 0x0801_0e00)
                        || mode == 0x0800_06ff) =>
            {
                // Blackwell USHF.L.U32 can encode URZ as 0xff.
                Self::UniformFunnelShiftLeft {
                    dst,
                    low: uniform_register(src),
                    high: uniform_register(mode as u8),
                    shift: operand,
                    high_result: mode & 0x10000 != 0,
                }
            }
            0x7899
                if dst < 64
                    && matches!(src, 63 | ZERO_REGISTER)
                    && operand < 32
                    && mode & !0x3f == 0x0801_1400 =>
            {
                Self::UniformShiftRightSigned(dst, (mode & 0x3f) as u8, operand)
            }
            // LUT 0x33 with zero first/third operands inverts the middle
            // operand. Released CUB vectorized memcpy uses this exact form.
            0x7292
                if dst < 64
                    && src == ZERO_REGISTER
                    && operand < 64
                    && mode == 0x0f8e_33ff =>
            {
                Self::UniformNot(dst, operand as u8)
            }
            0x7292
                if dst < 64
                    && src < 64
                    && operand < 64
                    && matches!(mode, 0x0f8e_3c3f | 0x0f8e_3cff) =>
            {
                Self::UniformXor(dst, src, operand as u8)
            }
            // LUT 0x96 is the parity of its three register inputs.
            0x7292 if dst < 64 && src < 64 && operand < 64 && mode & !0x3f == 0x0f8e_9600 => {
                Self::UniformXor3(dst, src, operand as u8, mode as u8)
            }
            // With URZ as the third input, LUT 0xc0 is the bitwise AND of the first two.
            0x7292 if dst < 64 && src < 64 && operand < 64 && mode == 0x0f8e_c0ff => {
                Self::UniformAnd(dst, src, operand as u8)
            }
            // ULOP3.LUT with URZ as the third input and truth table 0xfc is OR.
            0x7292 if dst < 64 && src < 64 && operand < 64 && mode == 0x0f8e_fcff => {
                Self::UniformOr(dst, src, operand as u8)
            }
            // LUT 0xc0 ANDs the two uniform registers when the third is URZ.
            0x7292 if dst < 64 && src < 64 && operand < 64 && mode == 0x0f8e_c0ff => {
                Self::UniformAnd(dst, src, operand as u8)
            }
            // LUT 0xfe is the OR of its three uniform register inputs.
            0x7292 if dst < 64 && src < 64 && operand < 64 && mode & !0x3f == 0x0f8e_fe00 => {
                Self::UniformOr3(dst, src, operand as u8, mode as u8)
            }
            // With the other two register operands set to URZ, the released
            // overflow test ORs the nonzero result with UP0 and discards URZ.
            0x7292
                if dst == ZERO_REGISTER
                    && src < 64
                    && operand == u32::from(ZERO_REGISTER)
                    && mode & !0x000e_0000 == 0x0800_fcff
                    && (mode >> 17) & 7 < 7 =>
            {
                Self::UniformPredicateOr {
                    src,
                    target: ((mode >> 17) & 7) as usize,
                }
            }
            0x73c4 if dst < 64 && operand == 0 && mode == 0 => Self::ReduceWarpAnd(dst, src),
            0x73c4 if dst < 64 && operand == 0 && mode == 0x10000 => Self::ReduceWarpMin(dst, src),
            0x73c4 if dst < 64 && operand == 0 && matches!(mode, 0xc000 | 0xc200) => {
                Self::ReduceWarpSum(dst, src)
            }
            0x73c4 if dst < 64 && operand == 0 && mode == 0x14200 => {
                Self::ReduceWarpMaxSigned(dst, src)
            }
            0x73c4 if dst < 64 && operand == 0 && mode == 0x10200 => {
                Self::ReduceWarpMinSigned(dst, src)
            }
            0x73c4 if dst < 64 && operand == 0 && mode == 0x14000 => Self::ReduceWarpMax(dst, src),
            0x73c4 if dst < 64 && operand == 0 && mode == 0x4000 => Self::ReduceWarpOr(dst, src),
            0x73c4 if dst < 64 && operand == 0 && mode == 0x8000 => Self::ReduceWarpXor(dst, src),
            // HMNMX2 with both H0 halves broadcast, as emitted by warp reduction.
            0x7240
                if matches!(mode, 0x0380_0800 | 0x0780_0800 | 0x03a0_0800 | 0x07a0_0800)
                    && operand & !0x3000_00ff == 0
                    && operand & 0x2000_0000 != 0 =>
            {
                Self::HalfMinMax {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: true,
                    right_high: operand & 0x1000_0000 != 0,
                    minimum: mode & 0x0400_0000 == 0,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // Released thread reduction compares both packed BF16 lanes.
            0x7240
                if dst < 64
                    && src < 64
                    && operand < 64
                    && matches!(mode, 0x0380_0000 | 0x0780_0000 | 0x03a0_0000 | 0x07a0_0000) =>
            {
                Self::HalfMinMax {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: false,
                    right_high: false,
                    minimum: mode & 0x0400_0000 == 0,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // Released partial thread scans multiply two low-half broadcasts.
            0x7232
                if dst < 64
                    && src < 64
                    && operand & !0x3000_00ff == 0
                    && operand & 0x2000_0000 != 0
                    && (operand as u8) < 64
                    && matches!(mode, 0x0000_0800 | 0x0000_0c00 | 0x0020_0800 | 0x0020_0c00) =>
            {
                Self::HalfMultiply {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: true,
                    left_high: mode & 0x400 != 0,
                    right_broadcast: true,
                    right_high: operand & 0x1000_0000 != 0,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // Reduction scales each packed lane by one low-half scalar.
            0x7232
                if dst < 64
                    && src < 64
                    && operand & !0x3f == 0x2000_0000
                    && matches!(mode, 0 | 0x0020_0000) =>
            {
                Self::HalfMultiply {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: false,
                    left_high: false,
                    right_broadcast: true,
                    right_high: false,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // Released thread reduction multiplies both packed lanes.
            0x7232 if dst < 64 && src < 64 && operand < 64 && matches!(mode, 0 | 0x0020_0000) => {
                Self::HalfMultiply {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: false,
                    left_high: false,
                    right_broadcast: false,
                    right_high: false,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // HFMA2 with -RZ addend multiplies corresponding packed lanes.
            0x7231
                if dst < 64
                    && src < 64
                    && operand < 64
                    && matches!(mode, 0x0010_00ff | 0x0030_00ff) =>
            {
                Self::HalfMultiply {
                    dst,
                    left: src,
                    right: operand as u8,
                    broadcast: false,
                    left_high: false,
                    right_broadcast: false,
                    right_high: false,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            0x7892
                if dst < 64
                    && src < 64
                    && matches!(mode, 0x0f8e_c03f | 0x0f8e_c0ff | 0x0f8e_e2ff | 0x0f8e_fcff) =>
            {
                Self::UniformBitwiseImmediate {
                    dst,
                    src,
                    operand,
                    or: mode == 0x0f8e_fcff,
                    masked_rhs: None,
                    predicate: None,
                }
            }
            // LUT 0x3c XORs a uniform register with a 32-bit immediate.
            // Released CUB top-k uses this form to toggle the sign bit.
            0x7892 if dst < 64 && src < 64 && mode == 0x0f8e_3cff => {
                Self::UniformXorImmediate(dst, src, operand)
            }
            // LUT 0x60 computes A & (B ^ C); the top-k kernel uses an
            // immediate for B and a uniform register for C.
            0x7892 if dst < 64 && src < 64 && mode & !0x3f == 0x0f8e_6000 => {
                Self::UniformAndXorImmediate(dst, src, operand, (mode & 0x3f) as u8)
            }
            // LUT 0x0c selects !A & B; the released device-launch runtime
            // uses URZ for C and discards the predicate result.
            0x7892 if dst < 64 && src < 64 && mode == 0x0f8e_0cff => {
                Self::UniformAndNotImmediate(dst, src, operand)
            }
            // LUT 0xf8 is A | (B & C). DeviceScan combines a tile value
            // with the masked bits of a third uniform register.
            0x7892 if dst < 64 && src < 64 && mode & !0x3f == 0x0f8e_f800 => {
                Self::UniformBitwiseImmediate {
                    dst,
                    src,
                    operand,
                    or: false,
                    masked_rhs: Some((mode & 0x3f) as u8),
                    predicate: None,
                }
            }
            // LUT 0xc0 ANDs the uniform register with the immediate and
            // tests its result. Released kernels may also write the result.
            0x7892
                if (dst < 64 || dst == ZERO_REGISTER)
                    && src < 64
                    && mode & !0x000e_0000 == 0x0f80_c0ff =>
            {
                Self::UniformBitwiseImmediate {
                    dst: uniform_register(dst),
                    src,
                    operand,
                    or: false,
                    masked_rhs: None,
                    predicate: Some((((mode >> 17) & 7) as usize, ((mode >> 23) & 15) as u8)),
                }
            }
            0x7287
                if dst < 64
                    && src < 64
                    && (operand < 64 || operand == 255)
                    && matches!(mode & !0x0380_0000, 0x0800_0000 | 0x0c00_0000) =>
            {
                Self::UniformSelect {
                    dst,
                    when_true: ScalarOperand::Register(src),
                    when_false: ScalarOperand::Register(
                        uniform_register(operand as u8),
                    ),
                    predicate: ((mode >> 23) & 7) as usize,
                    inverted: mode & 0x0400_0000 != 0,
                }
            }
            0x7887
                if dst < 64
                    && src == ZERO_REGISTER
                    && operand == 1
                    && mode & !0x0780_0000 == 0x0800_0000 =>
            {
                Self::UniformSelect {
                    dst,
                    when_true: ScalarOperand::Register(UNIFORM_ZERO_REGISTER as u8),
                    when_false: ScalarOperand::Immediate(1),
                    predicate: ((mode >> 23) & 7) as usize,
                    inverted: mode & 0x0400_0000 != 0,
                }
            }
            0x7887
                if dst < 64
                    && src < 64
                    && operand != u32::MAX
                    && mode & !0x0380_0000 == 0x0800_0000 =>
            {
                Self::UniformSelect {
                    dst,
                    when_true: ScalarOperand::Register(src),
                    when_false: ScalarOperand::Immediate(operand),
                    predicate: ((mode >> 23) & 7) as usize,
                    inverted: false,
                }
            }
            0x7887
                if dst < 64
                    && src < 64
                    && operand == u32::MAX
                    && mode & !0x0380_0000 == 0x0c00_0000 =>
            {
                Self::UniformSelect {
                    dst,
                    when_true: ScalarOperand::Register(src),
                    when_false: ScalarOperand::Immediate(u32::MAX),
                    predicate: ((mode >> 23) & 7) as usize,
                    inverted: true,
                }
            }
            0x7887 if dst < 64 && src < 64 && operand == u32::MAX && mode == 0x0800_0000 => {
                Self::UniformSelectAllOnes(dst, src)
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
            0x7c11 if operand & !0x8000_003f == 0 && mode & !0xf800 == 0x0f8f_00ff => {
                Self::AddressInteger {
                    dst,
                    low: src,
                    high: ZERO_REGISTER,
                    base: ScalarOperand::Register(operand as u8),
                    negate_base: operand & 0x8000_0000 != 0,
                    uniform_base: true,
                    shift: (mode >> 11) & 31,
                    output_high: true,
                    signed: false,
                    carry_in: 15,
                    carry_out: TRUE_PREDICATE,
                }
            }
            0x7c36 if operand & !0x8000_003f == 0 && mode == 0x0800_0000 => Self::AddUniform {
                dst,
                left: src,
                right: operand as u8,
                third: None,
                negate_left: false,
                negate_right: operand & 0x8000_0000 != 0,
                negate_third: false,
                carry_in: None,
                carry_in_second: None,
                carry_out: TRUE_PREDICATE,
            },
            0x7424 | 0x7824 | 0x7e24
                if match opcode {
                    0x7424 => mode & !0x0380_08ff == 0x000e_0600 || mode & !0xff == 0x078e_0200,
                    0x7e24 => operand < 64 && mode & !0x0380_08ff == 0x080e_0600,
                    _ => mode & !0x0380_08ff == 0x000e_0600,
                } =>
            {
                let register = ScalarOperand::Register(mode as u8);
                let immediate = ScalarOperand::Immediate(operand);
                let (multiplier, addend) = match opcode {
                    0x7424 => (register, immediate),
                    0x7e24 => (register, ScalarOperand::Register(operand as u8)),
                    _ => (immediate, register),
                };
                Self::MultiplyAddCarry {
                    dst,
                    src,
                    multiplier,
                    addend,
                    carry: (mode & 0x400 != 0).then_some(((mode >> 23) & 7) as usize),
                    complement: mode & 0x800 != 0,
                    uniform_addend: opcode == 0x7e24,
                }
            }
            0x7547
                if mode & !0x0003_ffff == 0x0b80_0000
                    && operand & 3 == 1
                    && dst & 3 == 0
                    && src < 16
                    && predicate == TRUE_PREDICATE
                    && !inverted =>
            {
                Self::BranchUniform(branch_offset(dst, operand, mode), src)
            }
            0x7947 if mode & !0x0783_ffff == 0 && operand & 2 == 0 && low & 0xff03_0000 == 0 => {
                Self::Branch(branch_offset(dst, operand, mode), ((mode >> 23) & 15) as u8)
            }
            0x7947
                if mode & !0x0003_ffff == 0x0390_0000
                    && operand & 3 == 0
                    && low & 0xff03_0000 == 0 =>
            {
                Self::BranchWarpAny(branch_offset(dst, operand, mode))
            }
            0x7947
                if mode & !0x0003_ffff == 0x0b80_0000
                    && operand & 3 == 2
                    && dst & 3 == 0
                    && src < 64 =>
            {
                Self::BranchIfDivergent {
                    mask: src,
                    offset: branch_offset(dst, operand, mode),
                }
            }
            0x7947
                if mode & !0x0003_ffff == 0x0b80_0000
                    && operand & 3 == 3
                    && dst & 3 == 0
                    && src < 64
                    && predicate == TRUE_PREDICATE
                    && !inverted =>
            {
                Self::BranchIfConverged {
                    mask: src,
                    offset: branch_offset(dst, operand, mode),
                }
            }
            0x7943
                if mode & !0x0003_ffff == 0x03c0_0000
                    && operand & 3 == 0
                    && src == 0
                    && dst & 3 == 0 =>
            {
                Self::JumpImmediate(branch_bits(dst, operand, mode) << 4)
            }
            0x7343 if mode == 0x03c0_0000 && operand == 0 && dst == 0 => Self::JumpRegister(src),
            0x7950 if mode == 0x03e0_0000 && operand == 0 && dst == 0 => Self::JumpRegister(src),
            0x7959 if mode == 0x0b80_0000 && operand == 0 && dst == 0 && src < 63 => {
                Self::JumpUniformRegister(src)
            }
            // These forms use an explicit return address and leave the call stack alone.
            0x7944
                if mode & !0x3ffff == 0x03c0_0000
                    && operand & 3 == 0
                    && dst & 3 == 0
                    && src == 0 =>
            {
                Self::Branch(branch_offset(dst, operand, mode), TRUE_PREDICATE as u8)
            }
            // Register-relative CALL.NOINC and RET.NODEC use the same
            // displaced successor as BRX. RET can additionally gate the
            // transfer on a predicate distinct from instruction predication.
            0x7949 | 0x7344 | 0x7950
                if operand & 3 == 0 && dst & 3 == 0
                    && match opcode {
                        0x7949 => mode & !0x3ffff == 0x0380_0000,
                        0x7344 => mode & !0x3ffff == 0x03c0_0000,
                        _ => mode & !0x0783_ffff == 0x0040_0000,
                    } =>
            {
                Self::BranchRelativeRegister(src, branch_offset(dst, operand, mode), ((mode >> 23) & 15) as u8)
            }
            0x794e if dst.is_multiple_of(2) && src & 15 == 0 && mode == 0 => {
                Self::LoadEffectivePc(dst, ((low as i64) >> 28) as isize)
            }
            0x734e if dst.is_multiple_of(2) && src == 0 && operand == 0 && mode == 0 => {
                Self::LoadEffectivePc(dst, -1)
            }
            // Blackwell also encodes partial reconvergence with the RELIABLE modifier.
            0x7945
                if matches!(mode, 0x0380_0000 | 0x0380_0100 | 0x0380_0200)
                    && dst < 16
                    && src == 0
                    && operand & 15 == 0 =>
            {
                Self::BeginReconvergence {
                    id: usize::from(dst),
                    offset: (operand as i32 / 16) as isize,
                    reconvergent: mode == 0x0380_0200,
                }
            }
            0x7941
                if matches!(mode, 0x0380_0000 | 0x0380_0100 | 0x0380_0200)
                    && dst < 16
                    && src == 0
                    && operand == 0 =>
            {
                Self::Reconverge(usize::from(dst))
            }
            0x7942
                if matches!(mode, 0x0180_0100 | 0x0380_0000 | 0x0380_0100)
                    && dst < 16
                    && src == 0
                    && operand == 0 =>
            {
                Self::BreakReconvergence(usize::from(dst))
            }
            0x7348 if mode == 0x03c0_0000 && dst & 3 == 0 && operand & 3 == 0 => {
                Self::BeginCollective {
                    mask: src,
                    end: branch_offset(dst, operand, 0),
                }
            }
            0x791b if mode == 0x0380_0000 && low >> 16 == 0 => Self::EndCollective,
            0x7948 if mode == 0x0380_0000 && low >> 16 == 0 => Self::SynchronizeWarp(None, false),
            0x7348 if matches!(mode, 0x0380_0000 | 0x03a0_0000) && dst == 0 && operand == 0 => {
                Self::SynchronizeWarp(Some(src), mode == 0x03a0_0000)
            }
            0x7b1d if mode == 0x10000 && dst == 0 && src == 0 && operand & !0x03c0_0000 == 0 => {
                Self::BlockBarrier {
                    id: (operand >> 22) as usize,
                    count: None,
                }
            }
            0x7b1d
                if mode == 0x10000
                    && dst == 0
                    && src == 0
                    && operand & !0x03ff_fc00 == 0
                    && operand & 0x003f_fc00 != 0 =>
            {
                Self::BlockBarrier {
                    id: (operand >> 22) as usize,
                    count: Some(ScalarOperand::Immediate((operand >> 10) & 0xfff)),
                }
            }
            0x7b1d
                if mode & !0x0780_0000 == 0x14800
                    && dst == 0
                    && src == 0
                    && operand & !0x03c0_0000 == 0 =>
            {
                Self::BlockBarrierRedOr {
                    id: (operand >> 22) as usize,
                    input: ((mode >> 23) & 15) as u8,
                }
            }
            0x7b1d
                if mode & !0x0780_0000 == 0x14400
                    && dst == 0
                    && src == 0
                    && operand & !0x03c0_0000 == 0 =>
            {
                Self::BlockBarrierRedAnd {
                    id: (operand >> 22) as usize,
                    input: ((mode >> 23) & 15) as u8,
                }
            }
            0x731c
                if mode & !0x000e_0000 == 0x4000
                    && dst == ZERO_REGISTER
                    && src == 0
                    && operand == 0 =>
            {
                Self::BarrierResultPredicate {
                    target: ((mode >> 17) & 7) as usize,
                }
            }
            0x791d if mode == 0x10000 && dst == 0 && src == 0 && operand & !0x03c0_00ff == 0 => {
                Self::BlockBarrier {
                    id: (operand >> 22) as usize,
                    count: Some(ScalarOperand::Register(operand as u8)),
                }
            }
            0x79c7 if mode == 0x0800_0000 && low >> 16 == 0 => Self::ClusterArrive,
            0x7dc7 if mode == 0x0800_0000 && low >> 16 == 0 => Self::ClusterWait,
            0x73ca if mode == 0x0800_0000 && dst == 0 && src < 63 && operand == 0 => {
                Self::CancelClusterLaunchControl {
                    result: src,
                    barrier: src + 1,
                }
            }
            // Shared memory and forwarded stores are already visible within
            // the same CTA. Wider fences publish staged stores to other workers.
            0x7992 if low >> 16 == 0 && matches!(mode, 0 | 0x8000) => Self::Nop,
            // PREEXIT is a dependent-task launch hint. Child launches are not
            // modeled by this interpreter, so it has no execution effect.
            0x782d if low >> 16 == 0 && mode == 0 => Self::Nop,
            // UBLKPF.L2 is a cache hint; memory remains in program order here.
            0x73bc if dst == 0 && src < 64 && operand == 0 && mode & !0x3f == 0x0800_0000 => {
                Self::Nop
            }
            // SYNCS.CCTL.IV invalidates the hardware synchronization cache.
            // Barrier state is read directly from shared memory here.
            0x79b1
                if dst == 0
                    && operand == 0
                    && ((src == ZERO_REGISTER && mode & !0x3f == 0x0800_0000)
                        || mode == 0x0800_00ff) =>
            {
                Self::Nop
            }
            0x7992 if low >> 16 == 0 && matches!(mode, 0x2000 | 0x3000 | 0xa000 | 0xb000) => {
                Self::MemoryFence
            }
            // ACQBULK orders completed bulk transfers before subsequent reads.
            // The interpreter executes the transfer synchronously and publishes staged writes here.
            0x782e if low >> 16 == 0 && mode == 0 => Self::MemoryFence,
            // LDGDEPBAR waits for earlier LDG operations, which have already
            // completed before the interpreter advances this lane.
            0x79af if low >> 16 == 0 && mode == 0 => Self::Nop,
            0x7fae
                if matches!(mode & !0x3f, 0x0b9a_1000 | 0x0b9a_1400)
                    && src != ZERO_REGISTER
                    && src.is_multiple_of(2) =>
            {
                // LDGSTS.E uses a 12-bit global displacement and a signed
                // shared displacement in 16-byte units.
                Self::CopyGlobalToShared {
                    shared: dst,
                    global: src,
                    descriptor: (mode & 0x3f) as u8,
                    shared_offset: (operand as i32) >> 12,
                    global_offset: ((operand << 20) as i32) >> 20,
                    width: if mode & 0x400 != 0 { 8 } else { 4 },
                }
            }
            // UBLKCP.S.G [UR8], [UR4], UR6 copies a byte count from global
            // into CTA shared memory. Keep this form separate from .G.S.
            0x73ba if dst == 0 && src < 63 && operand < 64 && mode & !0x3f == 0x0800_0200 => {
                Self::BulkCopyGlobalToShared {
                    shared: operand as u8,
                    global: src,
                    size: (mode & 0x3f) as u8,
                }
            }
            0x73ba
                if dst == 0
                    && src < 64
                    && operand < 63
                    && operand.is_multiple_of(2)
                    && mode & !0x3f == 0x0800_0400 =>
            {
                Self::BulkCopySharedToGlobal {
                    global: operand as u8,
                    shared: src,
                    size: (mode & 0x3f) as u8,
                }
            }
            // The released scan's cp.async.bulk.global.shared::cta.bulk_group.cp_mask
            // copies one aligned 16-byte region with one bit per destination byte.
            0x73ba
                if dst == 0
                    && src < 64
                    && operand < 63
                    && operand.is_multiple_of(2)
                    && mode & !0x3f == 0x0810_0400 =>
            {
                Self::BulkCopySharedToGlobalMasked {
                    global: operand as u8,
                    shared: src,
                    mask: (mode & 0x3f) as u8,
                }
            }
            // The interpreter completes memory operations in order and has no
            // per-SM caches or deferred hardware errors to drain.
            0x79ab | 0x75ab if mode == 0 && low >> 16 == 0 => Self::Nop,
            // R580's device runtime invalidates its cache before scanning
            // the child launch queue. The interpreter has no such cache.
            0x7391 if low == 0x0000_00ff_0000_7391 && mode == 0x0040_0000 => Self::Nop,
            // CCTL.E.PF1/PF2 only request cache prefetches.
            0x798f if dst == 0 && operand == 0 && matches!(mode, 0x0000_0100 | 0x0080_0100) => {
                Self::Nop
            }
            // CCTL.E.RML2 evicts a cache line. The interpreter has no L2 cache.
            0x798f if dst == 0 && src < 64 && operand == 0 && mode == 0x0580_0100 => Self::Nop,
            0x798f if mode == 0x0200_0000 && low >> 16 == 0xff00 => Self::Nop,
            0x7919 if mode == 0x2f00 && src == 0 && operand == 0 => Self::ReadSharedWindow(dst),
            0x79c3 if mode == 0x2f00 && src == 0 && operand == 0 && dst < 64 => {
                Self::MoveUniformImmediate(dst, super::SHARED_WINDOW_HIGH)
            }
            0x79c3 if mode == 0x3200 && src == 0 && operand == 0 && dst < 64 => {
                Self::ReadUniformSharedSize(dst)
            }
            0x7805 if mode == 0x8a00 && src == 0 && operand == 0 => Self::ReadClusterSizeMode(dst),
            0x7919 if mode == 0x8800 && src == 0 && operand == 0 => Self::ReadClusterBlock {
                dst,
                uniform: false,
            },
            0x79c3 if mode == 0x8800 && src == 0 && operand == 0 && dst < 64 => {
                Self::ReadClusterBlock { dst, uniform: true }
            }
            0x7882 if mode == 0 && src == 0 && dst < 64 => Self::MoveUniformImmediate(dst, operand),
            0x7883 if mode == 0x0800_0000 && src == ZERO_REGISTER && dst < 64 && operand < 0x80 => {
                // UP2UR replaces the selected bits of the zero register with predicate bits.
                Self::MoveUniformPredicates(dst, operand as u8)
            }
            0x7819 if mode == 0x6ff && operand < 32 => Self::ShiftLeft(dst, src, operand as u8),
            0x7291
                if dst < 64 && src < 64 && operand < 64 && mode & !0x000e_f800 == 0x0f80_00ff =>
            {
                Self::UniformAddressAddCarry {
                    dst,
                    src,
                    base: operand as u8,
                    shift: (mode >> 11) & 31,
                    carry: ((mode >> 17) & 7) as usize,
                }
            }
            0x7291
                if dst < 64
                    && src < 64
                    && operand < 64
                    && ((mode as u8) < 64 || mode as u8 == 0xff)
                    && mode & !0x0380_f8ff == 0x080f_0400 =>
            {
                Self::UniformAddressAddHigh {
                    dst,
                    low: src,
                    // The encoded 0xff operand reads URZ, not register 255.
                    high: ScalarOperand::Register(uniform_register(mode as u8)),
                    base: ScalarOperand::Register(operand as u8),
                    shift: (mode >> 11) & 31,
                    carry_in: Some(((mode >> 23) & 7) as usize),
                    carry_out: TRUE_PREDICATE,
                }
            }
            0x7291 if dst < 64 && src < 64 && operand < 64 && mode & !(31 << 11) == 0x0f8f_00ff => {
                // This ULEA.HI form omits the carry input and reads URZ as
                // its high word.
                Self::UniformAddressAddHigh {
                    dst,
                    low: src,
                    high: ScalarOperand::Register(UNIFORM_ZERO_REGISTER as u8),
                    base: ScalarOperand::Register(operand as u8),
                    shift: (mode >> 11) & 31,
                    carry_in: None,
                    carry_out: TRUE_PREDICATE,
                }
            }
            0x7891
                if dst < 64
                    && (src < 64 || src == ZERO_REGISTER)
                    && mode & !0x000e_f800 == 0x0f81_00ff =>
            {
                // The immediate is added to the shifted high word. Released
                // SM120 CUB top-k uses it to compute ceil_div(items, tile_size).
                Self::UniformAddressAddHigh {
                    dst,
                    low: uniform_register(src),
                    high: ScalarOperand::Register(UNIFORM_ZERO_REGISTER as u8),
                    base: ScalarOperand::Immediate(operand),
                    shift: (mode >> 11) & 31,
                    carry_in: None,
                    carry_out: ((mode >> 17) & 7) as usize,
                }
            }
            0x7291
                if matches!(mode & !(31 << 11), 0x0f8e_003f | 0x0f8e_00ff)
                    && dst < 64
                    && src < 64
                    && operand < 64 =>
            {
                // Hopper and Blackwell emit different encodings for the same ULEA form.
                Self::UniformAddressAdd(
                    dst,
                    src,
                    ScalarOperand::Register(operand as u8),
                    (mode >> 11) & 31,
                )
            }
            0x7891
                if matches!(mode & !(31 << 11), 0x0f8e_003f | 0x0f8e_00ff)
                    && dst < 64
                    && src < 64 =>
            {
                Self::UniformAddressAdd(
                    dst,
                    src,
                    ScalarOperand::Immediate(operand),
                    (mode >> 11) & 31,
                )
            }
            0x7812 | 0x7212 | 0x7c12
                if (opcode != 0x7212 || operand < 256)
                    && (opcode != 0x7c12 || operand < 64)
                    && mode & !0x078e_ffff == if opcode == 0x7c12 { 0x0800_0000 } else { 0 } =>
            {
                Self::Logic {
                    dst,
                    left: src,
                    right: operand,
                    source: match opcode {
                        0x7212 => OperandSource::Register,
                        0x7c12 => OperandSource::Uniform,
                        _ => OperandSource::Immediate,
                    },
                    third: mode as u8,
                    truth: (mode >> 8) as u8,
                    predicate: ((mode >> 17) & 7) as usize,
                    predicate_input: ((mode >> 23) & 15) as u8,
                }
            }
            0x781c | 0x789c if src == 0 && operand == 0 && mode & !0x07ff_ffff == 0 => {
                // Predicate LUTs encode the first table in two fields and
                // the second in the low word. All sources are read before
                // either output is written.
                Self::PredicateLogic {
                    input: [
                        ((mode >> 23) & 15) as u8,
                        ((mode >> 13) & 15) as u8,
                        ((mode >> 4) & 15) as u8,
                    ],
                    output: [((mode >> 17) & 7) as usize, ((mode >> 20) & 7) as usize],
                    tables: [((mode & 7) | ((mode >> 5) & 0xf8)) as u8, dst],
                    uniform_input: mode & 8 != 0,
                    uniform_destination: opcode == 0x789c,
                }
            }
            0x720c | 0x780c | 0x7c0c
                if dst == 0
                    && (opcode != 0x720c || operand < 256)
                    && (opcode != 0x7c0c || operand < 64)
                    && (mode >> 20) & 7 == 7
                    && (mode >> 10) & 3 != 3
                    && mode & !0x07ff_7ff0 == if opcode == 0x7c0c { 0x0800_0000 } else { 0 }
                    && (mode & 0x1_0000 == 0 || mode & 0x100 == 0) =>
            {
                Self::Compare {
                    left: src,
                    right: operand,
                    target: ((mode >> 17) & 7) as usize,
                    kind: (mode >> 12) & 7,
                    signed: mode & 0x200 != 0,
                    uniform: false,
                    source: match opcode {
                        0x720c => OperandSource::Register,
                        0x7c0c => OperandSource::Uniform,
                        _ => OperandSource::Immediate,
                    },
                    combine: (mode >> 10) & 3,
                    input: ((mode >> 23) & 15) as u8,
                    extended: (mode & 0x100 != 0).then_some(((mode >> 4) & 15) as u8),
                    wide: mode & 0x1_0000 != 0,
                }
            }
            0x728c | 0x788c
                if (matches!(mode & !0x000e_0200, 0x0bf0_5070 | 0x0bf1_5070)
                    || matches!(
                        mode & !0x000e_0000,
                        0x0bf0_4070 | 0x0bf0_4270 | 0x0bf1_2070 | 0x0bf1_4070 | 0x0bf1_5070
                    )
                    || (opcode == 0x728c
                        && matches!(
                            mode & !0x078e_0000,
                            0x0870_1670
                                | 0x0870_2470
                                | 0x0870_5470
                                | 0x0871_2470
                                | 0x0871_3470
                                | 0x0871_5070
                                | 0x0871_5470
                        ))
                    || (opcode == 0x728c && mode & !0x000e_0000 == 0x0c71_5470)
                    || (opcode == 0x728c && mode & !0x000e_0000 == 0x0c70_4470)
                    || (opcode == 0x728c && mode & !0x000e_0000 == 0x0bf1_4270)
                    || (opcode == 0x728c && mode & !0x000e_0000 == 0x0bf0_1270)
                    || (opcode == 0x728c
                        && matches!(
                            mode & !0x000e_0000,
                            0x0bf0_6270 | 0x0bf1_6070 | 0x0bf1_6270
                        ))
                    || (opcode == 0x788c
                        && matches!(
                            mode & !0x000e_0000,
                            0x0870_2070
                                | 0x0871_2470
                                | 0x0c70_2070
                                | 0x08f0_5470
                                | 0x0bf0_2070
                                | 0x0bf0_2270
                                | 0x0bf0_4070
                                | 0x0bf0_4270
                                | 0x0bf0_6270
                                | 0x0bf1_6270
                                | 0x0bf1_4270
                                | 0x0c71_4670
                        ))
                    || (opcode == 0x788c && mode == 0x0870_1670)
                    || (opcode == 0x788c && mode & !0x000e_0000 == 0x0c70_4470))
                    && dst == 0
                    && (src < 64 || src == ZERO_REGISTER)
                    && (opcode == 0x788c
                        || operand < 64
                        || operand == u32::from(ZERO_REGISTER)) =>
            {
                // Blackwell can encode URZ as 0xff in either uniform operand.
                let (right, source) = if opcode == 0x788c {
                    (operand, OperandSource::Immediate)
                } else {
                    (u32::from(uniform_register(operand as u8)), OperandSource::Uniform)
                };
                Self::Compare {
                    left: uniform_register(src),
                    right,
                    target: ((mode >> 17) & 7) as usize,
                    kind: (mode >> 12) & 7,
                    signed: mode & 0x200 != 0,
                    uniform: true,
                    source,
                    combine: (mode >> 10) & 3,
                    input: ((mode >> 23) & 15) as u8,
                    extended: None,
                    wide: mode & 0x1_0000 != 0,
                }
            }
            // R2P.B0 through B3 move one source byte into the selected
            // predicate bits. Released CUB set operations uses B1 and B2.
            0x7804
                if dst == 0
                    && operand <= 0x7f
                    && mode <= 0x3000
                    && mode & 0xfff == 0 =>
            {
                Self::RegisterToPredicates {
                    src,
                    mask: operand as u8,
                    byte: (mode >> 12) as u8,
                }
            }
            0x7802 if mode == 0xf00 && src == 0 => Self::MoveImmediate(dst, operand),
            0x7202 if mode == 0xf00 && src == 0 && operand < 256 => Self::Move(dst, operand as u8),
            0x7202 if mode == 0x1_0f00 && src == 0 && operand < 256 => {
                Self::MovePair(dst, operand as u8)
            }
            0x7402 if mode <= 0x00ff_ffff => {
                let high = (mode << 8) | (operand >> 24);
                let low = (operand << 8) | u32::from(src);
                Self::MoveImmediatePair(dst, [low, high])
            }
            0x7482 if dst < 64 && dst.is_multiple_of(2) && mode & 0xff00_0000 == 0x0800_0000 => {
                let high = (mode << 8) | (operand >> 24);
                let low = (operand << 8) | u32::from(src);
                Self::MoveUniformImmediatePair(dst, [low, high])
            }
            0x7c02 if mode == 0x0800_0f00 && src == 0 && operand < 64 => {
                Self::MoveFromUniform(dst, operand as u8)
            }
            0x7c02 if mode == 0x0801_0f00 && src == 0 && operand < 64 => {
                Self::MoveUniformToPair(dst, operand as u8)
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
            0x7219 if matches!(mode, 0x6ff | 0xeff) && operand < 256 => {
                Self::ShiftLeftRegister(dst, src, operand as u8, mode == 0xeff)
            }
            // SHF.L.U32 with a uniform shift amount and an implicit zero high word.
            0x7c19 if mode == 0x0800_06ff && operand < 64 => {
                Self::ShiftLeftUniform(dst, src, operand as u8)
            }
            0x7c19
                if dst < 64
                    && src < 64
                    && mode & !0xff == 0x0801_0200
                    && operand < 64
                    && ((mode as u8) < 64 || mode as u8 == ZERO_REGISTER) =>
            {
                Self::ShiftLeftHighUniform {
                    dst,
                    low: src,
                    high: mode as u8,
                    shift: operand as u8,
                }
            }
            0x7c19 if mode & !0xff == 0x0801_1600 && src == ZERO_REGISTER && operand < 64 => {
                Self::ShiftRightHighUniform(dst, mode as u8, operand as u8)
            }
            0x7c19 if mode & !0xff == 0x0800_1200 && operand < 64 => Self::ShiftRightLow {
                dst,
                low: src,
                high: mode as u8,
                shift: operand as u8,
                uniform_shift: true,
                wrap: false,
            },
            0x7219 if matches!(mode & !0xff, 0x1200 | 0x1600 | 0x1e00) && operand < 256 => {
                Self::ShiftRightLow {
                    dst,
                    low: src,
                    high: mode as u8,
                    shift: operand as u8,
                    uniform_shift: false,
                    wrap: mode & !0xff == 0x1e00,
                }
            }
            0x7419 if mode & !0xff == 0x0000_1200 => {
                Self::ShiftRightLowImmediateHigh(dst, src, mode as u8, operand)
            }
            0x7819 if mode & !0xff == 0x0001_1600 && src == ZERO_REGISTER && operand < 32 => {
                Self::ShiftRightImmediate(dst, mode as u8, operand)
            }
            0x7290
                if matches!(mode & !0x100, 0x0fff_e03f | 0x0fff_e0ff)
                    && dst < 64
                    && src < 64
                    && operand & !0x8000_003f == 0 =>
            {
                Self::AddUniformRegisters {
                    dst,
                    left: src,
                    right: uniform_register(operand as u8),
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                }
            }
            0x7224
                if mode & !(0x0380_0000 | 0x8ff) == 0x000e_0600
                    && src == ZERO_REGISTER
                    && operand == 255 =>
            {
                Self::AddPredicate(
                    dst,
                    mode as u8,
                    ((mode >> 23) & 7) as usize,
                    mode & 0x800 != 0,
                )
            }
            0x7219 | 0x7419
                if matches!(mode & !0xff, 0x0001_0200 | 0x0001_0e00)
                    && (opcode == 0x7419 || operand < 256) =>
            {
                let (shift, high) = if opcode == 0x7419 {
                    (mode as u8, ScalarOperand::Immediate(operand))
                } else {
                    (operand as u8, ScalarOperand::Register(mode as u8))
                };
                Self::ShiftLeftHighVariable {
                    dst,
                    low: src,
                    high,
                    shift,
                    wrap: mode & 0x800 != 0,
                }
            }
            0x7219 if mode & !0xff == 0x0001_1600 && src == ZERO_REGISTER && operand < 256 => {
                Self::ShiftRightHighRegister(dst, mode as u8, operand as u8)
            }
            // The low word of SHF.R.S64 matches the unsigned funnel shift
            // when the immediate count is below 32. The adjacent S32.HI
            // instruction produces the sign-extended high word.
            0x7819 if mode & !0xff == 0x1000 && operand < 32 => {
                Self::ShiftRightLowImmediate(dst, src, mode as u8, operand)
            }
            0x7819 if mode & !0xff == 0x1200 && operand < 64 => {
                Self::ShiftRightLowImmediate(dst, src, mode as u8, operand)
            }
            0x7819 if mode & !0xff == 0x0001_1400 && src == ZERO_REGISTER && operand < 32 => {
                Self::ShiftRightSigned(dst, mode as u8, operand)
            }
            0x7224 if operand < 256 && mode & !0xff == 0x078e_0200 => {
                Self::MultiplyAddRegisters {
                    dst,
                    left: src,
                    right: operand as u8,
                    addend: mode as u8,
                    uniform_addend: false,
                    uniform_right: false,
                }
            }
            0x7e24 if operand < 64 && matches!(mode & !0xff, 0x0f8e_0000 | 0x0f8e_0200) => {
                Self::MultiplyAddRegisters {
                    dst,
                    left: src,
                    right: mode as u8,
                    addend: operand as u8,
                    uniform_addend: true,
                    uniform_right: false,
                }
            }
            // IDP.4A multiplies four byte pairs; IDP.2A uses two halfwords
            // and selects either byte pair from its second source.
            0x7226 | 0x7c26
                if operand < if opcode == 0x7c26 { 64 } else { 256 }
                    && mode & !0x0800_36ff == 0
                    && mode & 0x0800_0000 == if opcode == 0x7c26 { 0x0800_0000 } else { 0 }
                    && matches!(mode & 0x3000, 0 | 0x1000 | 0x3000) =>
            {
                Self::DotProduct {
                    dst,
                    left: src,
                    right: operand as u8,
                    uniform_right: opcode == 0x7c26,
                    addend: mode as u8,
                    signed_left: mode & 0x200 != 0,
                    signed_right: mode & 0x400 != 0,
                    half_words: mode & 0x1000 != 0,
                    high_bytes: mode & 0x2000 != 0,
                }
            }
            0x7c24 if operand < 64 && matches!(mode & !0xff, 0x0f8e_0000 | 0x0f8e_0200) => {
                Self::MultiplyAddRegisters {
                    dst,
                    left: src,
                    right: operand as u8,
                    addend: mode as u8,
                    uniform_addend: false,
                    uniform_right: true,
                }
            }
            0x72ca if matches!(mode, 0x000e_0000 | 0x008e_0000) && operand == 0 && dst < 128 => {
                Self::MoveToUniform(dst, src)
            }
            0x72ca if dst == ZERO_REGISTER && operand == 0 && src < 64 && mode & !0x000e_0000 == 0 => {
                Self::CheckUniformTransfer { src, target: ((mode >> 17) & 7) as usize }
            }
            0x789a if mode == 0x0800_0000 && dst < 64 && src < 64 && operand < 32 => {
                Self::UniformExtractUnsigned(dst, src, operand as u8)
            }
            0x7890 if mode == 0x0fff_e0ff && dst < 64 && src < 64 => {
                Self::AddUniformImmediate(dst, src, operand)
            }
            0x7805 if mode == 0x0001_5200 && src == 0 && operand == 0 => Self::ReadClock(dst),
            0x7805 if mode == 0x0001_5000 && src == 0 && operand == 0 => Self::ReadClockLow(dst),
            0x78cb
                if matches!(mode, 0x0000_5000 | 0x0001_5000 | 0x0001_5200)
                    && src == 0
                    && operand == 0
                    && dst < 64 =>
            {
                Self::ReadUniformClockLow(dst)
            }
            0x7805 if mode == 0x0001_ff00 && src == 0 && operand == 0 => Self::ClearPair(dst),
            0x7836 if mode == 0 => Self::AddImmediate(dst, src, operand),
            0x7211
                if operand & !0x8000_00ff == 0
                    && mode & !0x07ff_feff == 0
                    && (mode & 0x10000 != 0
                        || (mode as u8 == ZERO_REGISTER && mode & 0x200 == 0)) =>
            {
                Self::AddressInteger {
                    dst,
                    low: src,
                    high: mode as u8,
                    base: ScalarOperand::Register(operand as u8),
                    negate_base: operand & 0x8000_0000 != 0,
                    uniform_base: false,
                    shift: (mode >> 11) & 31,
                    output_high: mode & 0x10000 != 0,
                    signed: mode & 0x200 != 0,
                    carry_in: if mode & 0x400 != 0 {
                        ((mode >> 23) & 15) as u8
                    } else {
                        15
                    },
                    carry_out: ((mode >> 17) & 7) as usize,
                }
            }
            // The released segmented radix-sort kernel writes the low LEA
            // carry to P0; earlier immediate forms discard it through PT.
            0x7811
                if matches!(
                    mode & !0xf800,
                    0x0780_00ff | 0x0781_00ff | 0x078e_00ff | 0x078f_00ff | 0x078f_02ff
                ) =>
            {
                Self::AddressInteger {
                    dst,
                    low: src,
                    high: ZERO_REGISTER,
                    base: ScalarOperand::Immediate(operand),
                    negate_base: false,
                    uniform_base: false,
                    shift: (mode >> 11) & 31,
                    output_high: mode & 0x10000 != 0,
                    signed: mode & 0x200 != 0,
                    carry_in: 15,
                    carry_out: ((mode >> 17) & 7) as usize,
                }
            }
            0x7224 if mode & !0xff == 0x078e_0a00 && src == ZERO_REGISTER && operand == 255 => {
                Self::Negate(dst, mode as u8)
            }
            // PRMT.F4E takes four consecutive bytes from the source pair,
            // starting at the low two bits of its register selector. In this
            // SASS encoding operand names the selector and mode's low byte
            // names the second data register.
            0x7216 if mode & !0xff == 0x100 && operand < 256 => Self::PermuteForward4 {
                dst,
                low: src,
                high: mode as u8,
                selector: operand as u8,
            },
            0x7416 if mode < 256 => Self::Permute {
                dst,
                low: src,
                high: ScalarOperand::Immediate(operand),
                selectors: ScalarOperand::Register(mode as u8),
                uniform: false,
            },
            0x7216 | 0x7816
                if mode < 256 && operand < if opcode == 0x7216 { 256 } else { 65536 } =>
            {
                let selectors = if opcode == 0x7216 {
                    ScalarOperand::Register(operand as u8)
                } else {
                    ScalarOperand::Immediate(operand)
                };
                Self::Permute {
                    dst,
                    low: src,
                    high: ScalarOperand::Register(mode as u8),
                    selectors,
                    uniform: false,
                }
            }
            0x7896
                if src < 64
                    && dst < 64
                    && operand <= 0xffff
                    && (mode & !0x3f == 0x0800_0000 || mode == 0x0800_00ff) =>
            {
                // Blackwell UPRMT encodes the uniform zero source as 0xff.
                Self::Permute {
                    dst,
                    low: src,
                    high: ScalarOperand::Register(uniform_register(mode as u8)),
                    selectors: ScalarOperand::Immediate(operand),
                    uniform: true,
                }
            }
            0x75b4 | 0x73b5
                if matches!(mode, 0x0800_8000 | 0x0801_8000 | 0x0802_0000)
                    && dst == 0
                    && src < 64
                    && operand < 64 =>
            {
                let load = opcode == 0x75b4;
                Self::Tensor(TensorInstruction::Copy {
                    rank: ((mode >> 15) & 7) as usize + 1,
                    shared: operand as u8,
                    descriptor: src,
                    load,
                })
            }
            0x75b2
                if mode == 0x0800_0100
                    && dst == ZERO_REGISTER
                    && src < 64
                    && (operand as u8) < 64 =>
            {
                Self::Tensor(TensorInstruction::InitializeBarrier {
                    address: src,
                    offset: (operand as i32) >> 8,
                    state: operand as u8,
                })
            }
            0x79a7 if mode == 0x0800_00ff => Self::Tensor(TensorInstruction::Arrive {
                dst,
                address: src,
                offset: (operand as i32) >> 8,
                arrival: BarrierArrival::Expect(operand as u8),
                uniform_address: false,
            }),
            0x79a7
                if mode == 0x0810_00ff
                    && (dst == ZERO_REGISTER || (dst < 64 && dst.is_multiple_of(2)))
                    && src < 64
                    && operand == 0xff =>
            {
                Self::Tensor(TensorInstruction::Arrive {
                    dst,
                    address: src,
                    offset: 0,
                    arrival: BarrierArrival::One,
                    uniform_address: false,
                })
            }
            0x79a7
                if src == ZERO_REGISTER
                    && (dst == ZERO_REGISTER || (dst < 64 && dst.is_multiple_of(2)))
                    && operand < 256
                    && matches!(mode & !0x3f, 0x0800_0000 | 0x0850_0000) =>
            {
                Self::Tensor(TensorInstruction::Arrive {
                    dst,
                    address: (mode & 0x3f) as u8,
                    offset: 0,
                    arrival: if mode & 0x0050_0000 == 0 {
                        BarrierArrival::Expect(operand as u8)
                    } else {
                        BarrierArrival::Count(operand as u8)
                    },
                    uniform_address: true,
                })
            }
            0x79a7
                if src == ZERO_REGISTER
                    && operand == 0xff
                    && (mode & !0x3f == 0x0810_0000
                        || (dst == ZERO_REGISTER && mode & !0x3f == 0x0810_0400)) =>
            {
                Self::Tensor(TensorInstruction::Arrive {
                    dst,
                    address: mode as u8 & 63,
                    offset: 0,
                    arrival: BarrierArrival::One,
                    uniform_address: true,
                })
            }
            0x79a7
                if dst == ZERO_REGISTER && src == ZERO_REGISTER
                    && operand < 256 && mode & !0x3f == 0x0840_0400 =>
            {
                Self::Tensor(TensorInstruction::CompleteTransactions {
                    address: (mode & 0x3f) as u8,
                    bytes: Some(operand as u8),
                })
            }
            0x79a7
                if dst == ZERO_REGISTER
                    && src == ZERO_REGISTER
                    && operand == 0xff
                    && mode & !0x3f == 0x0820_0400 =>
            {
                Self::Tensor(TensorInstruction::ExpectAsyncCopy {
                    address: (mode & 0x3f) as u8,
                })
            }
            0x79b0
                if dst == 0
                    && src == ZERO_REGISTER
                    && operand == 0
                    && mode & !0x3f == 0x0800_2a00 =>
            {
                Self::Tensor(TensorInstruction::CompleteTransactions {
                    bytes: None,
                    address: (mode & 0x3f) as u8,
                })
            }
            0x75a7 if mode & !0x000e_0000 == 0x0800_11ff && ((mode >> 17) & 7) < 7 && dst < 7 => {
                Self::Tensor(TensorInstruction::TryWait {
                    dst: ((mode >> 17) & 7) as usize,
                    address: src,
                    offset: (operand as i32) >> 8,
                    token: operand as u8,
                    uniform_address: false,
                })
            }
            0x75a7
                if mode & !0x000e_003f == 0x0800_1100
                    && ((mode >> 17) & 7) < 7
                    && src == ZERO_REGISTER
                    && dst < 7
                    && operand < 256 =>
            {
                Self::Tensor(TensorInstruction::TryWait {
                    dst: ((mode >> 17) & 7) as usize,
                    address: (mode & 0x3f) as u8,
                    offset: 0,
                    token: operand as u8,
                    uniform_address: true,
                })
            }
            // Shared accesses and tensor transfers retire synchronously. These
            // shared-proxy and bulk-group operations have no pending input.
            0x73c6 | 0x79b7 if mode == 0 && low >> 16 == 0 => Self::Nop,
            0x791a if mode == 0 && low >> 16 == 0x8000_0000 => Self::Nop,
            // All texture fetches complete before the next interpreted
            // instruction, so the released DEPBAR.LE scoreboard wait retires.
            0x791a if mode == 0 && dst == 0 && src == 0 && operand & !0x7c0 == 0xd000 => Self::Nop,
            0x782f
                if mode & !0x000e_0000 == 0x0380_0000
                    && src == 0
                    && dst == ZERO_REGISTER
                    && operand == 0 =>
            {
                Self::Elect {
                    target: ((mode >> 17) & 7) as usize,
                    leader: u32::MAX,
                }
            }
            0x721a if mode == 0 && operand < 256 => Self::ExtractLowBits {
                dst,
                src,
                width: ScalarOperand::Register(operand as u8),
                signed: false,
            },
            0x781a if mode == 0 || (mode == 0x200 && (1..=32).contains(&operand)) => {
                Self::ExtractLowBits {
                    dst,
                    src,
                    width: ScalarOperand::Immediate(operand),
                    signed: mode == 0x200,
                }
            }
            0x7207 | 0x7208 | 0x7807 | 0x7808
                if (mode & !0x0780_0000 == 0 || (opcode == 0x7208 && mode & !0x0780_0000 == 0x200) || (matches!(opcode, 0x7208 | 0x7808) && mode & !0x0780_0000 == 0x100))
                    && (matches!(opcode, 0x7807 | 0x7808)
                        || (opcode == 0x7208 && operand & !0xc000_00ff == 0)
                        || operand < 256) =>
            {
                let right = if matches!(opcode, 0x7807 | 0x7808) {
                    ScalarOperand::Immediate(operand)
                } else {
                    ScalarOperand::Register(operand as u8)
                };
                Self::Select {
                    dst,
                    left: src,
                    right,
                    condition: ((mode >> 23) & 15) as u8,
                    uniform_right: false,
                    absolute_left: mode & 0x200 != 0,
                    negate_left: mode & 0x100 != 0,
                    absolute_right: opcode == 0x7208 && operand & 0x4000_0000 != 0,
                    negate_right: opcode == 0x7208 && operand & 0x8000_0000 != 0,
                }
            }
            // FSEL accepts the same uniform-register source as SEL.
            0x7c07 | 0x7c08 if mode & !0x0780_0000 == 0x0800_0000 && operand < 64 => Self::Select {
                dst,
                left: src,
                right: ScalarOperand::Register(operand as u8),
                condition: ((mode >> 23) & 15) as u8,
                uniform_right: true,
                absolute_left: false,
                negate_left: false,
                absolute_right: false,
                negate_right: false,
            },
            0x7407 | 0x7607 | 0x7e07 | 0x7487 | 0x7c87
                if match opcode {
                    0x7e07 => mode & !0x0780_0000 == 0x0800_0000 && operand < 64,
                    0x7607 => mode & !0x0780_0000 == 0 && operand < 256,
                    0x7487 | 0x7c87 => {
                        mode & !0x0780_0000 == 0x0800_0000
                            && dst < 64
                            && (src < 64 || src == ZERO_REGISTER)
                            && (opcode == 0x7487
                                || operand < 64
                                || operand == u32::from(ZERO_REGISTER))
                    }
                    _ => {
                        mode & !0x0780_0000 == 0
                            || (opcode == 0x7407 && mode & !0x0780_0000 == 1 && operand == u32::MAX)
                    }
                } =>
            {
                Self::SelectPair {
                    dst,
                    left: if matches!(opcode, 0x7487 | 0x7c87) {
                        uniform_register(src)
                    } else {
                        src
                    },
                    right: match opcode {
                        0x7407 | 0x7487 => ScalarOperand::Immediate(operand),
                        0x7c87 => ScalarOperand::Register(uniform_register(operand as u8)),
                        _ => ScalarOperand::Register(operand as u8),
                    },
                    condition: ((mode >> 23) & 15) as u8,
                    uniform_right: matches!(opcode, 0x7e07 | 0x7c87),
                    uniform_destination: matches!(opcode, 0x7487 | 0x7c87),
                }
            }
            // IMNMX.64 and UIMNMX.64 retain the value result even when both
            // predicate outputs target PT or UPT.
            0x7217 | 0x7817 | 0x7c17 | 0x7285 | 0x7885
                if match opcode {
                    0x7c17 => mode & !0x0780_0200 == 0x087f_e400 && operand < 64,
                    0x7817 => mode & !0x0780_0200 == 0x007f_e400,
                    0x7285 => {
                        mode & !0x0780_0200 == 0x087f_e400 && operand < 64 && src < 64 && dst < 64
                    }
                    0x7885 => mode & !0x200 == 0x0bff_e400 && src < 64 && dst < 64,
                    _ => mode & !0x0780_0200 == 0x007f_e400 && operand < 256,
                } =>
            {
                Self::IntegerPairMinMax {
                    dst,
                    left: src,
                    right: if matches!(opcode, 0x7817 | 0x7885) {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    selector: ((mode >> 23) & 15) as u8,
                    uniform_right: matches!(opcode, 0x7c17 | 0x7285),
                    uniform_destination: matches!(opcode, 0x7285 | 0x7885),
                    signed: mode & 0x200 != 0,
                }
            }
            0x7248 | 0x7848 | 0x7c48
                if match opcode {
                    0x7248 => {
                        matches!(
                            mode & !0x0780_0000,
                            0x007e_0000 | 0x007e_0100 | 0x007e_0200 | 0x007e_0300
                        ) && operand < 256
                    }
                    0x7848 => matches!(
                        mode & !0x0780_0000,
                        0x007e_0000 | 0x007e_0100 | 0x007e_0200 | 0x007e_0300
                    ),
                    _ => {
                        matches!(
                            mode & !0x0780_0000,
                            0x087e_0000 | 0x087e_0100 | 0x087e_0200 | 0x087e_0300
                        ) && operand < 64
                    }
                } =>
            {
                Self::IntegerMinMax {
                    dst,
                    left: src,
                    right: if opcode == 0x7848 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    selector: ((mode >> 23) & 15) as u8,
                    uniform_right: opcode == 0x7c48,
                    uniform_destination: false,
                    signed: mode & 0x100 != 0,
                    packed_u16: mode & 0x200 != 0,
                }
            }
            0x784a
                if dst < 64
                    && src < 64
                    && matches!(mode, 0x0ffe_0000 | 0x0bfe_0000 | 0x0bfe_0100) =>
            {
                // UVIMNMX.U32 UR4, UR6, 0x1, !UPT selects the unsigned maximum.
                Self::IntegerMinMax {
                    dst,
                    left: src,
                    right: ScalarOperand::Immediate(operand),
                    selector: ((mode >> 23) & 15) as u8,
                    uniform_right: false,
                    uniform_destination: true,
                    signed: mode & 0x100 != 0,
                    packed_u16: false,
                }
            }
            0x724a
                if dst < 64
                    && operand < 64
                    && ((src < 64 && matches!(mode, 0x0bfe_0000 | 0x0ffe_0000))
                        || (src == ZERO_REGISTER && mode == 0x0ffe_0100)) =>
            {
                Self::IntegerMinMax {
                    dst,
                    left: uniform_register(src),
                    right: ScalarOperand::Register(operand as u8),
                    selector: ((mode >> 23) & 15) as u8,
                    uniform_right: true,
                    uniform_destination: true,
                    signed: mode & 0x100 != 0,
                    packed_u16: false,
                }
            }
            0x7803 if mode == 0 && operand < 256 => {
                Self::PredicatesToRegister(dst, src, operand as u8)
            }
            0x7213 if mode == 0 && src == 0 && operand < 256 => Self::Absolute(dst, operand as u8),
            0x7221 | 0x7421
                if mode & !0x0001_0300 == 0
                    && (opcode == 0x7421 || operand & !0x8000_00ff == 0) =>
            {
                Self::FloatAdd {
                    dst,
                    left: src,
                    right: if opcode == 0x7421 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    absolute_left: mode & 0x200 != 0,
                    negate_left: mode & 0x100 != 0,
                    negate_right: opcode == 0x7221 && operand & 0x8000_0000 != 0,
                    flush_subnormal: mode & 0x10000 != 0,
                }
            }
            0x7e21 if mode == 0x0800_0000 && operand < 64 => {
                Self::FloatAddUniform(dst, src, operand as u8)
            }
            0x7e21 if mode == 0x0800_0100 && operand & !0x4000_003f == 0 => {
                Self::FloatAddUniformNegateLeft(dst, src, operand as u8, operand & 0x4000_0000 != 0)
            }
            0x7e21
                if mode == 0x0800_0000
                    && operand & !0x8000_003f == 0
                    && operand & 0x8000_0000 != 0 =>
            {
                Self::FloatSubtractUniform(dst, src, operand as u8)
            }
            0x7254 if dst < 64 && src < 64 && operand == 0 && mode & !0x3f == 0x0800_0800 => {
                Self::UniformFloatSubtract(dst, src, (mode & 0x3f) as u8)
            }
            0x7220 | 0x7820 | 0x7c20
                if match opcode {
                    0x7220 => {
                        operand < 256
                            && matches!(mode, 0x0040_0000 | 0x0040_0200 | 0x0040_c000 | 0x0041_0000)
                    }
                    0x7820 => matches!(mode, 0x0040_0000 | 0x0040_0200 | 0x0041_0000),
                    _ => operand < 64 && matches!(mode, 0x0840_0000 | 0x0840_c000 | 0x0841_0000),
                } =>
            {
                Self::FloatMultiply {
                    dst,
                    left: src,
                    right: if opcode == 0x7820 {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    uniform_right: opcode == 0x7c20,
                    absolute_left: mode & 0x200 != 0,
                    round_toward_zero: mode & 0xc000 == 0xc000,
                    flush_subnormal: mode & 0x10000 != 0,
                }
            }
            0x7256 if mode == 0x0840_0000 && dst < 64 && src < 64 && operand < 64 => {
                Self::UniformFloatMultiply(dst, src, operand as u8)
            }
            0x7809 if matches!(mode, 0x0380_0000 | 0x0780_0000) => Self::FloatMinMax {
                dst,
                left: src,
                right: ScalarOperand::Immediate(operand),
                uniform_right: false,
                minimum: mode == 0x0380_0000,
                absolute_left: false,
                absolute_right: false,
            },
            0x7209
                if operand & !0x4000_00ff == 0
                    && matches!(mode & !0x200, 0x0380_0000 | 0x0780_0000) =>
            {
                Self::FloatMinMax {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    uniform_right: false,
                    minimum: mode & !0x200 == 0x0380_0000,
                    absolute_left: mode & 0x200 != 0,
                    absolute_right: operand & 0x4000_0000 != 0,
                }
            }
            0x7c09 if operand < 64 && matches!(mode, 0x0b80_0000 | 0x0f80_0000) => {
                Self::FloatMinMax {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(operand as u8),
                    uniform_right: true,
                    minimum: mode == 0x0b80_0000,
                    absolute_left: false,
                    absolute_right: false,
                }
            }
            0x7223 | 0x7423 | 0x7823
                if (mode & !0xc1ff == 0 && (opcode != 0x7223 || operand < 256))
                    || (opcode == 0x7823 && mode == 0x08ff) =>
            {
                let register = ScalarOperand::Register(mode as u8);
                let (right, addend) = match opcode {
                    0x7423 => (register, ScalarOperand::Immediate(operand)),
                    // FFMA with -RZ preserves a negative zero product.
                    0x7823 if mode == 0x08ff => (ScalarOperand::Immediate(operand), ScalarOperand::Immediate((-0.0f32).to_bits())),
                    0x7823 => (ScalarOperand::Immediate(operand), register),
                    _ => (ScalarOperand::Register(operand as u8), register),
                };
                Self::FloatMultiplyAdd {
                    dst,
                    left: src,
                    right,
                    addend,
                    uniform: false,
                    right_uniform: false,
                    addend_uniform: false,
                    negate_left: mode & 0x100 != 0,
                    rounding: match (mode >> 14) & 3 {
                        0 => Round::NearestTiesToEven,
                        1 => Round::TowardNegative,
                        2 => Round::TowardPositive,
                        _ => Round::TowardZero,
                    },
                }
            }
            0x7e23 | 0x7c23
                if operand < 64
                    && (mode & !0xff == 0x0800_0000
                        || (opcode == 0x7e23 && mode & !0xff == 0x0800_0100)) =>
            {
                let (right, addend) = if opcode == 0x7e23 {
                    (mode as u8, operand as u8)
                } else {
                    (operand as u8, mode as u8)
                };
                Self::FloatMultiplyAdd {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(right),
                    addend: ScalarOperand::Register(addend),
                    negate_left: mode & 0x100 != 0,
                    uniform: false,
                    right_uniform: opcode == 0x7c23,
                    addend_uniform: opcode == 0x7e23,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x7255 | 0x7455
                if dst < 64
                    && (src < 64 || src == ZERO_REGISTER)
                    && mode & !0xff == 0x0800_0000
                    && ((mode as u8) < 64 || mode as u8 == ZERO_REGISTER)
                    && (opcode == 0x7455 || operand < 64 || operand == 255) =>
            {
                let last = ScalarOperand::Register(uniform_register(mode as u8));
                let (right, addend) = if opcode == 0x7455 {
                    (last, ScalarOperand::Immediate(operand))
                } else {
                    (
                        ScalarOperand::Register(uniform_register(operand as u8)),
                        last,
                    )
                };
                Self::FloatMultiplyAdd {
                    dst,
                    left: uniform_register(src),
                    right,
                    addend,
                    negate_left: false,
                    uniform: true,
                    right_uniform: true,
                    addend_uniform: true,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x722b | 0x742b
                if mode & !0x9ff == 0
                    && dst & 1 == 0
                    && (src & 1 == 0 || src == ZERO_REGISTER)
                    && (opcode == 0x742b
                        || operand & !0x8000_00ff == 0
                            && ((operand as u8) & 1 == 0 || operand as u8 == ZERO_REGISTER))
                    && ((mode as u8) & 1 == 0 || mode as u8 == ZERO_REGISTER) =>
            {
                Self::DoubleMultiplyAdd {
                    dst,
                    left: src,
                    right: if opcode == 0x742b {
                        ScalarOperand::Register(mode as u8)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    addend: if opcode == 0x742b {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(mode as u8)
                    },
                    negate_left: mode & 0x100 != 0,
                    negate_right: if opcode == 0x742b {
                        mode & 0x800 != 0
                    } else {
                        operand & 0x8000_0000 != 0
                    },
                    negate_addend: opcode == 0x722b && mode & 0x800 != 0,
                    right_uniform: false,
                    addend_uniform: false,
                }
            }
            0x782b
                if mode & !0x8ff == 0
                    && dst & 1 == 0
                    && (src & 1 == 0 || src == ZERO_REGISTER)
                    && ((mode as u8) & 1 == 0 || mode as u8 == ZERO_REGISTER) =>
            {
                Self::DoubleMultiplyAdd {
                    dst,
                    left: src,
                    right: ScalarOperand::Immediate(operand),
                    addend: ScalarOperand::Register(mode as u8),
                    negate_left: false,
                    negate_right: false,
                    negate_addend: mode & 0x800 != 0,
                    right_uniform: false,
                    addend_uniform: false,
                }
            }
            0x7c2b | 0x7e2b
                if mode & !0x8ff == 0x0800_0000
                    && dst & 1 == 0
                    && src & 1 == 0
                    && operand & !0x8000_003f == 0
                    && operand & 1 == 0
                    && (operand as u8) < 63
                    && mode as u8 & 1 == 0 =>
            {
                Self::DoubleMultiplyAdd {
                    dst,
                    left: src,
                    right: ScalarOperand::Register(if opcode == 0x7c2b {
                        operand as u8
                    } else {
                        mode as u8
                    }),
                    addend: ScalarOperand::Register(if opcode == 0x7c2b {
                        mode as u8
                    } else {
                        operand as u8
                    }),
                    negate_left: false,
                    negate_right: opcode == 0x7c2b && operand & 0x8000_0000 != 0
                        || opcode == 0x7e2b && mode & 0x800 != 0,
                    negate_addend: opcode == 0x7e2b && operand & 0x8000_0000 != 0,
                    right_uniform: opcode == 0x7c2b,
                    addend_uniform: opcode == 0x7e2b,
                }
            }
            // The released Thrust functional test uses FSET.BF with a register
            // result. Keep its validated EQ and unordered-NE forms distinct
            // from FSETP, which writes a predicate register.
            0x720a if operand < 256 && matches!(mode, 0x0380_2000 | 0x0380_d000) => {
                Self::FloatSet {
                    dst,
                    left: src,
                    right: operand as u8,
                    comparison: if mode == 0x0380_2000 {
                        FloatComparison::Equal
                    } else {
                        FloatComparison::NotEqualUnordered
                    },
                }
            }
            0x720b | 0x780b | 0x7c0b
                if dst == 0
                    && (opcode == 0x780b
                        || operand < if opcode == 0x7c0b { 64 } else { 256 }
                        || (opcode == 0x720b
                            && mode & 0xf000 == 0x8000
                            && operand & !0x4000_00ff == 0))
                    && (mode & 0x0800_0000 != 0) == (opcode == 0x7c0b)
                    && matches!(
                        mode & !(0x080e_0200 | 0x0380_0000),
                        0x0070_1000
                            | 0x0070_2000
                            | 0x0070_3000
                            | 0x0070_6000
                            | 0x0070_7000
                            | 0x0070_c400
                            | 0x0470_2000
                            | 0x0470_a400
                            | 0x0071_e000
                            | 0x0070_1400
                            | 0x0070_1800
                            | 0x0070_4000
                            | 0x0070_4800
                            | 0x0070_5000
                            | 0x0070_8000
                            | 0x0070_a400
                            | 0x0070_b000
                            | 0x0070_c000
                            | 0x0070_d000
                            | 0x0070_e000
                            | 0x0070_e800
                            | 0x0470_b000
                            | 0x0470_e000
                            | 0x0470_1000
                            | 0x0470_1800
                            | 0x0470_2400
                            | 0x0470_5000
                            | 0x0470_e800
                            | 0x0071_c000
                            | 0x0071_d000
                    ) =>
            {
                let right = if opcode == 0x780b {
                    ScalarOperand::Immediate(operand)
                } else {
                    ScalarOperand::Register(operand as u8)
                };
                Self::FloatCompare {
                    target: ((mode >> 17) & 7) as usize,
                    input_predicate: ((mode >> 23) & 7) as usize,
                    invert_input_predicate: mode & 0x0400_0000 != 0,
                    predicate_combination: match mode & 0xc00 {
                        0x400 => PredicateCombination::Or,
                        0x800 => PredicateCombination::Xor,
                        _ => PredicateCombination::And,
                    },
                    swap_operands: mode & 0xf000 == 0xb000,
                    left: src,
                    right,
                    uniform_right: opcode == 0x7c0b,
                    comparison: match mode & 0xf000 {
                        0x1000 => FloatComparison::Less,
                        0x2000 => FloatComparison::Equal,
                        0x3000 => FloatComparison::LessOrEqual,
                        0x6000 => FloatComparison::GreaterOrEqual,
                        0x7000 => FloatComparison::Number,
                        0x4000 => FloatComparison::Greater,
                        0x5000 => FloatComparison::NotEqual,
                        // Absolute value of the right operand does not change NaN detection.
                        0x8000 => FloatComparison::Nan,
                        0xa000 => FloatComparison::EqualUnordered,
                        0xb000 | 0xe000 => FloatComparison::GreaterOrEqualUnordered,
                        0xc000 => FloatComparison::GreaterUnordered,
                        _ => FloatComparison::NotEqualUnordered,
                    },
                    absolute_left: mode & 0x200 != 0,
                    flush_subnormal: mode & 0x10000 != 0,
                }
            }
            // Half broadcast, duplicated immediate, PT input and a single output.
            0x7234 if dst == 0 && operand == 0x2000_00ff && mode & !0x000e_0000 == 0x03f0_4a00 => {
                Self::HalfCompareImmediate {
                    left: HalfInput::left(src, mode),
                    right: 0,
                    target: ((mode >> 17) & 7) as usize,
                    bfloat: false,
                    comparison: FloatComparison::Greater,
                }
            }
            0x7434
                if dst == 0
                    && operand as u16 == (operand >> 16) as u16
                    && matches!(
                        mode & !0x000e_0002,
                        0x03f0_4800 | 0x03f0_c800 | 0x03f0_d800 | 0x03f0_d900 | 0x03f0_dc00 | 0x03f0_dd00 | 0x03f0_e800 | 0x03f0_ea00
                    ) =>
            {
                Self::HalfCompareImmediate {
                    left: HalfInput::left(src, mode),
                    right: operand as u16,
                    target: ((mode >> 17) & 7) as usize,
                    bfloat: mode & 2 != 0,
                    comparison: match mode & 0xf000 {
                        0x4000 => FloatComparison::Greater,
                        0xc000 => FloatComparison::GreaterUnordered,
                        0xd000 => FloatComparison::NotEqualUnordered,
                        _ => FloatComparison::GreaterOrEqualUnordered,
                    },
                }
            } // The right operand broadcasts its low half and the input
              // predicate is PT. The left operand can broadcast its low half or
              // compare both packed halves into separate predicate destinations.
            0x7e34 | 0x7234
                if dst == 0
                    && (operand & !0x3f == 0x2000_0000
                        || (opcode == 0x7234
                            && operand & !0x3f == 0x3000_0000
                            && matches!(mode & !0x000e_0000, 0x03f0_d802 | 0x03f0_dc02))
                        || (opcode == 0x7234
                            && operand == 0x2000_00ff
                            && matches!(mode & !0x000e_0000, 0x03f0_c800 | 0x03f0_d800 | 0x03f0_d802))
                        || (opcode == 0x7234
                            && operand < 256
                            && matches!(mode & !0x007e_0002, 0x0380_e000 | 0x0380_4000)))
                    && ((opcode == 0x7e34
                        && (matches!(mode & !0x007e_0800, 0x0b80_d000 | 0x0b80_d002)
                        || mode & !0x000e_0002 == 0x0bf0_dc00))
                        || (opcode == 0x7234
                            && matches!(
                                mode & !0x000e_0000,
                                0x03f0_6802 | 0x03f0_c800 | 0x03f0_d800
                                    | 0x03f0_d802
                                    | 0x03f0_dc00
                                    | 0x03f0_dc02
                                    | 0x03f0_8800
                                    | 0x03f0_8802
                                    | 0x03f0_e800
                                    | 0x03f0_e802
                                    | 0x03f0_4800
                                    | 0x03f0_4802
                                    | 0x0470_e800
                                    | 0x0470_e802
                                    | 0x0380_e000
                                    | 0x0380_e002
                                    | 0x0380_4000
                                    | 0x0380_4002
                            )
                            || (opcode == 0x7234
                                && matches!(mode & !0x007e_0002, 0x0380_e000 | 0x0380_4000)))) =>
            {
                Self::PackedHalfCompare {
                    left: src,
                    right: operand as u8,
                    bfloat: mode & 2 != 0 || mode & !0x000e_0000 == 0x03f0_4800,
                    target: ((mode >> 17) & 7) as usize,
                    second_target: ((mode >> 20) & 7) as usize,
                    input_predicate: ((mode >> 23) & 7) as usize,
                    invert_input_predicate: mode & 0x0400_0000 != 0,
                    left_broadcast: mode & 0x800 != 0,
                    left_high: mode & 0x400 != 0,
                    right_uniform: opcode == 0x7e34,
                    right_broadcast: operand & 0x2000_0000 != 0,
                    right_high: operand & 0x1000_0000 != 0,
                    comparison: if matches!(mode & !0x007e_0002, 0x0380_e000 | 0x0380_4000) {
                        FloatComparison::GreaterOrEqualUnordered
                    } else {
                        match mode & !0x000e_0000 {
                            0x03f0_e800 | 0x03f0_e802 | 0x0470_e800 | 0x0470_e802 => {
                                FloatComparison::GreaterOrEqualUnordered
                            }
                            0x03f0_4800 | 0x03f0_4802 => FloatComparison::Greater,
                            0x03f0_c800 => FloatComparison::GreaterUnordered,
                            0x03f0_6802 => FloatComparison::GreaterOrEqual,
                            0x03f0_8800 | 0x03f0_8802 => FloatComparison::Nan,
                            _ => FloatComparison::NotEqualUnordered,
                        }
                    },
                }
            }
            0x742a
                if dst == 0
                    && matches!(
                        mode & !0x038e_0000,
                        0x0070_4000
                            | 0x0070_6000
                            | 0x0070_4200
                            | 0x0070_c000
                            | 0x0070_c200
                            | 0x0070_d000
                            | 0x0070_d200
                            | 0x0070_e000
                    ) =>
            {
                Self::DoubleCompareImmediate {
                    target: ((mode >> 17) & 7) as usize,
                    input_predicate: ((mode >> 23) & 7) as usize,
                    left: src,
                    right: u64::from(operand) << 32,
                    comparison: match mode & 0xf000 {
                        0x4000 => FloatComparison::Greater,
                        0x6000 => FloatComparison::GreaterOrEqual,
                        0xc000 => FloatComparison::GreaterUnordered,
                        0xe000 => FloatComparison::GreaterOrEqualUnordered,
                        _ => FloatComparison::NotEqualUnordered,
                    },
                    absolute_left: mode & 0x200 != 0,
                }
            }
            0x7429 if matches!(mode, 0 | 0x100) => {
                Self::DoubleAddImmediate(dst, src, u64::from(operand) << 32, mode == 0x100)
            }
            0x7229
                if operand == 0
                    && dst & 1 == 0
                    && (src & 1 == 0 || src == ZERO_REGISTER)
                    && (mode as u8) & 1 == 0
                    && matches!(
                        mode & !0xff,
                        0 | 0x100 | 0x400 | 0x500 | 0x800 | 0x900 | 0xc000
                    ) =>
            {
                Self::DoubleAddRegister {
                    dst,
                    left: src,
                    right: mode as u8,
                    negate_left: mode & 0x100 != 0,
                    absolute_right: mode & 0x400 != 0,
                    negate_right: mode & 0x800 != 0,
                    round_toward_zero: mode & 0xc000 == 0xc000,
                }
            }
            0x7e29
                if mode & !0x100 == 0x0800_0000
                    && dst & 1 == 0
                    && src & 1 == 0
                    && operand & !0x8000_003f == 0
                    && operand as u8 & 1 == 0
                    && (operand as u8) < 63 =>
            {
                Self::DoubleAddUniform {
                    dst,
                    left: src,
                    right: operand as u8,
                    negate_left: mode & 0x100 != 0,
                    negate_right: operand & 0x8000_0000 != 0,
                }
            }
            0x722a
                if dst == 0
                    && src & 1 == 0
                    && operand == u32::from(ZERO_REGISTER)
                    && mode & !0x000e_0000 == 0x03f0_5000 =>
            {
                Self::DoubleNotEqualZero {
                    left: src,
                    target: ((mode >> 17) & 7) as usize,
                }
            }
            0x722a | 0x742a | 0x7e2a
                if dst == 0
                    && (src & 1 == 0 || src == ZERO_REGISTER)
                    && (opcode == 0x742a
                        || (operand & 1 == 0
                            && operand < if opcode == 0x7e2a { 63 } else { 255 }))
                    && (opcode == 0x7e2a) == (mode & 0x0800_0000 != 0)
                    && matches!(mode & !0x087e_0000, 0x0380_0000 | 0x0380_f000) =>
            {
                Self::DoubleMinMaxCompare {
                    left: src,
                    right: if opcode == 0x742a {
                        ScalarOperand::Immediate(operand)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    uniform_right: opcode == 0x7e2a,
                    select_left: ((mode >> 17) & 7) as usize,
                    both_nan: ((mode >> 20) & 7) as usize,
                    minimum: mode & 0xf000 == 0,
                }
            }
            0x722a
                if dst == 0
                    && src & 1 == 0
                    && (operand == u32::from(ZERO_REGISTER)
                        || (operand & !0x4000_00ff == 0
                            && operand as u8 != ZERO_REGISTER
                            && operand & 1 == 0
                            && (operand & 0x4000_0000 == 0 || mode & 0xf000 == 0x8000)))
                    && (matches!(
                        mode & !0x000e_0000,
                        0x03f0_4000
                            | 0x03f0_6000
                            | 0x03f0_8000
                            | 0x03f0_8200
                            | 0x03f0_c000
                            | 0x03f0_d000
                            | 0x03f0_e000
                            | 0x0470_b000
                            | 0x0470_e000
                            | 0x0070_1400
                            | 0x0070_e000
                            | 0x00f0_1400
                            | 0x00f0_e000
                    ) || mode & !0x038e_0000 == 0x0070_4800) =>
            {
                Self::DoubleCompareRegister {
                    left: src,
                    right: operand as u8,
                    target: ((mode >> 17) & 7) as usize,
                    input_predicate: ((mode >> 23) & 7) as usize,
                    invert_input_predicate: mode & 0x0400_0000 != 0,
                    swap_operands: mode & 0xf000 == 0xb000,
                    predicate_combination: match mode & 0xc00 {
                        0x400 => PredicateCombination::Or,
                        0x800 => PredicateCombination::Xor,
                        _ => PredicateCombination::And,
                    },
                    comparison: match mode & 0xf000 {
                        0x1000 => FloatComparison::Less,
                        0x4000 => FloatComparison::Greater,
                        0x6000 => FloatComparison::GreaterOrEqual,
                        0x8000 => FloatComparison::Nan,
                        0xc000 => FloatComparison::GreaterUnordered,
                        0xb000 | 0xe000 => FloatComparison::GreaterOrEqualUnordered,
                        _ => FloatComparison::NotEqualUnordered,
                    },
                }
            }
            0x7828 if mode == 0 && dst & 1 == 0 && src & 1 == 0 => {
                Self::DoubleMultiplyImmediate(dst, src, u64::from(operand) << 32)
            }
            0x7228
                if matches!(mode, 0 | 0x8000)
                    && dst & 1 == 0
                    && (src & 1 == 0 || src == ZERO_REGISTER)
                    && operand < 255
                    && operand & 1 == 0 =>
            {
                Self::DoubleMultiplyRegister(
                    dst,
                    src,
                    operand as u8,
                    if mode == 0x8000 {
                        Round::TowardPositive
                    } else {
                        Round::NearestTiesToEven
                    },
                )
            }
            0x7c28
                if mode == 0x0800_0000
                    && dst.is_multiple_of(2)
                    && src.is_multiple_of(2)
                    && operand < 63
                    && operand.is_multiple_of(2) =>
            {
                Self::DoubleMultiplyUniform(dst, src, operand as u8)
            }
            0x7313
                if src == 0
                    && mode == 0x0030_d800
                    && dst & 1 == 0
                    && operand < 256
                    && operand & 1 == 0 =>
            {
                Self::DoubleRoundTruncate(dst, operand as u8)
            }
            0x7e2a
                if dst == 0
                    && operand < 64
                    && matches!(mode & !0x000e_0000, 0x0bf0_d000 | 0x0bf0_6000) =>
            {
                Self::DoubleCompareUniform {
                    comparison: if mode & 0xf000 == 0x6000 {
                        FloatComparison::GreaterOrEqual
                    } else {
                        FloatComparison::NotEqualUnordered
                    },
                    left: src,
                    right: operand as u8,
                    target: ((mode >> 17) & 7) as usize,
                }
            }
            0x7809 if mode & !0x0780_0000 == 0x0002_0000 => Self::FloatExtremumImmediate {
                dst,
                src,
                immediate: operand,
                minimum: ((mode >> 23) & 15) as u8,
            },
            0x7302 if dst == 0 && operand < 256 && mode & !7 == 0 => {
                Self::FloatDivideRangeCheck(src, operand as u8, mode as usize)
            }
            0x7302 if dst == 0 && operand < 64 && mode & !0x000e_0000 == 0 => {
                Self::FloatDivideRangeCheck(src, operand as u8, ((mode >> 17) & 7) as usize)
            }
            0x723e if mode == 0xff && operand < 256 => {
                Self::PackFloatToHalf(dst, src, operand as u8)
            }
            0x783e if mode == 0x10ff => {
                Self::PackBfloatFromFloat(dst, src, ScalarOperand::Immediate(operand))
            }
            0x7304 if src == 0 && mode == 0x0020_2000 && operand < 256 => {
                Self::PackBfloatFromFloat(dst, ZERO_REGISTER, ScalarOperand::Register(operand as u8))
            }
            0x723e if mode == 0x10ff && operand < 256 => {
                Self::PackBfloatFromFloat(dst, src, ScalarOperand::Register(operand as u8))
            }
            0x723e
                if matches!(mode, 0x0480_60ff | 0x0480_70ff)
                    && src == ZERO_REGISTER
                    && operand < 256 =>
            {
                Self::PackFloatToFp8 {
                    dst,
                    src: operand as u8,
                    e5m2: mode == 0x0480_60ff,
                }
            }
            // HADD2.F32 with -RZ and either half broadcast is an exact widening.
            0x7230
                if src == ZERO_REGISTER
                    && mode == 0x4100
                    && operand & !0x1000_00ff == 0x2000_0000 =>
            {
                Self::HalfToFloat {
                    dst,
                    src: operand as u8,
                    high: operand & 0x1000_0000 != 0,
                }
            }
            0x7430 if matches!(mode & !0x0020_0000, 0 | 0x0800 | 0x0900) => Self::PackedHalf {
                dst,
                left: HalfInput::left(src, mode),
                right: HalfInput::packed(HalfSource::Immediate(operand)),
                operation: HalfOperation::Add,
                bfloat: mode & 0x0020_0000 != 0,
            },
            0x7e30
                if matches!(mode & !0x0020_0800, 0x0800_0000)
                    && operand & !0x8000_003f == 0x2000_0000 =>
            {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::left(src, mode),
                    right: HalfInput {
                        lanes: HalfLanes::Low,
                        negate: operand & 0x8000_0000 != 0,
                        ..HalfInput::packed(HalfSource::Uniform(operand as u8))
                    },
                    operation: HalfOperation::Add,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            0x7230
                if dst < 64 && src < 64
                    && ((operand < 64 && matches!(mode, 0 | 0x0020_0000))
                        || ((operand & !0x1000_003f == 0x2000_0000 || operand == 0x2000_00ff)
                            && matches!(mode, 0x0800 | 0x0c00 | 0x0020_0800))
                        || (operand & !0x3f == 0x2000_0000 && mode == 0x0020_0000)
                        || (operand == 0xa000_00ff && matches!(mode, 0x0a00 | 0x0d00))) =>
            {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::left(src, mode),
                    right: HalfInput {
                        source: HalfSource::Lane(operand as u8),
                        lanes: if operand & 0x2000_0000 == 0 {
                            HalfLanes::Pair
                        } else if operand & 0x1000_0000 != 0 {
                            HalfLanes::High
                        } else {
                            HalfLanes::Low
                        },
                        negate: operand & 0x8000_0000 != 0,
                        absolute: false,
                    },
                    operation: HalfOperation::Add,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            // HSET2.EQ with PT returns either an all-ones mask or a floating one per lane.
            0x7233 | 0x7433
                if (opcode == 0x7433 || operand < 256 || (operand == 0x2000_00ff && mode == 0x0380_2800))
                && matches!(mode, 0x0380_2000 | 0x0380_2800 | 0x0380_2082 | 0x0380_2880 | 0x0380_2a80) =>
            {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::left(src, mode),
                    right: HalfInput::packed(if opcode == 0x7433 {
                        HalfSource::Immediate(operand)
                    } else {
                        HalfSource::Lane(operand as u8)
                    }),
                    operation: HalfOperation::Equal { float_result: mode & 0x80 != 0 },
                    bfloat: mode & 2 != 0,
                }
            }
            // HFMA2 correction terms in half math broadcast the addend's low half.
            0x7831 if matches!(mode & !0x3f, 0x0004_0800 | 0x0004_0c00 | 0x000c_0800) => {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::left(src, mode),
                    right: HalfInput::packed(HalfSource::Immediate(operand)),
                    operation: HalfOperation::MultiplyAdd(HalfInput {
                        source: HalfSource::Lane(mode as u8),
                        lanes: HalfLanes::Low,
                        absolute: mode & 0x80000 != 0,
                        negate: false,
                    }),
                    bfloat: false,
                }
            }
            // BF16 projection and conjugation use -0 * 0 plus a modified broadcast addend.
            0x7231 if src == ZERO_REGISTER && operand == 0x2000_00ff && matches!(mode & !0x3f, 0x0036_0900 | 0x002c_0900) => {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::left(src, mode),
                    right: HalfInput::packed(HalfSource::Lane(ZERO_REGISTER)),
                    operation: HalfOperation::MultiplyAdd(HalfInput {
                        source: HalfSource::Lane(mode as u8),
                        lanes: if mode & 0x20000 != 0 { HalfLanes::High } else { HalfLanes::Low },
                        absolute: mode & 0x80000 != 0,
                        negate: mode & 0x100000 != 0,
                    }),
                    bfloat: true,
                }
            }
            // HFMA2 with both literal multipliers equal to one is a packed addition.
            0x7831
                if dst < 64
                    && ((src < 64
                        && matches!(
                            (operand, mode & !0x3f),
                            (0x3c00_3c00, 0) | (0x3f80_3f80, 0x0020_0000)
                        ))
                        || (src == ZERO_REGISTER && operand == 0x3c00_3c00 && mode == 0xff)) =>
            {
                Self::PackedHalf {
                    dst,
                    left: HalfInput::packed(HalfSource::Lane(src)),
                    right: HalfInput::packed(HalfSource::Lane(mode as u8)),
                    operation: HalfOperation::Add,
                    bfloat: mode & 0x0020_0000 != 0,
                }
            }
            0x7306 | 0x7d06
                if src == 0
                    && match opcode {
                        0x7d06 => {
                            matches!(mode, 0x0810_1000 | 0x0820_9000 | 0x0820_9400) && operand < 64
                        }
                        _ => {
                            matches!(mode, 0x0010_1000 | 0x0010_d000 | 0x0020_9000 | 0x0020_9400)
                                && operand < 256
                        }
                    } =>
            {
                let format = if mode & !0x0800_c000 == 0x0010_1000 {
                    IntToFloatFormat::U16
                } else if mode & 0x400 != 0 {
                    IntToFloatFormat::S32
                } else {
                    IntToFloatFormat::U32
                };
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format,
                    uniform: opcode == 0x7d06,
                    destination_uniform: false,
                    rounding: match mode & 0xc000 {
                        0xc000 => Round::TowardZero,
                        0x8000 => Round::TowardPositive,
                        _ => Round::NearestTiesToEven,
                    },
                }
            }
            0x7d06 if mode == 0x0810_1400 && src == 0 && operand < 64 => Self::IntToFloat {
                dst,
                src: operand as u8,
                format: IntToFloatFormat::S16,
                uniform: true,
                destination_uniform: false,
                rounding: Round::NearestTiesToEven,
            },
            0x7d06 if mode == 0x0800_1400 && src == 0 && operand < 64 => Self::IntToFloat {
                dst,
                src: operand as u8,
                format: IntToFloatFormat::S8,
                uniform: true,
                destination_uniform: false,
                rounding: Round::NearestTiesToEven,
            },
            0x725a
                if matches!(mode, 0x0800_1400 | 0x0810_1000 | 0x0810_1400)
                    && dst < 64
                    && src == 0
                    && operand < 64 =>
            {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: match mode {
                        0x0800_1400 => IntToFloatFormat::S8,
                        0x0810_1400 => IntToFloatFormat::S16,
                        _ => IntToFloatFormat::U16,
                    },
                    uniform: true,
                    destination_uniform: true,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x7c45 if mode == 0x0820_1400 && src == 0 && operand < 64 => Self::IntToFloat {
                dst,
                src: operand as u8,
                format: IntToFloatFormat::S32,
                uniform: true,
                destination_uniform: false,
                rounding: Round::NearestTiesToEven,
            },
            0x725e if mode == 0x0820_1400 && src == 0 && dst < 64 && operand < 64 => {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: IntToFloatFormat::S32,
                    uniform: true,
                    destination_uniform: true,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x725e
                if matches!(mode, 0x0820_1000 | 0x0820_d000)
                    && src == 0
                    && dst < 64
                    && operand < 64 =>
            {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: IntToFloatFormat::U32,
                    uniform: true,
                    destination_uniform: true,
                    rounding: if mode == 0x0820_d000 {
                        Round::TowardZero
                    } else {
                        Round::NearestTiesToEven
                    },
                }
            }
            0x7d12 if mode == 0x0820_1c00 && src == 0 && operand < 64 && dst & 1 == 0 => {
                Self::IntToDouble {
                    dst,
                    src: operand as u8,
                    uniform: true,
                    short: false,
                }
            }
            0x7d12 if mode == 0x0810_1c00 && src == 0 && operand < 64 && dst & 1 == 0 => {
                Self::IntToDouble {
                    dst,
                    src: operand as u8,
                    uniform: true,
                    short: true,
                }
            }
            0x7312 if mode == 0x0020_1c00 && src == 0 && operand < 256 && dst & 1 == 0 => {
                Self::IntToDouble {
                    dst,
                    src: operand as u8,
                    uniform: false,
                    short: false,
                }
            }
            // CCCL SM120 mdspan copy uses F2F.F64.F32 to widen a lane float.
            0x7310
                if mode == 0x0020_1800
                    && src == 0
                    && operand < 256
                    && dst < 255
                    && dst.is_multiple_of(2) =>
            {
                Self::FloatToDouble(dst, operand as u8)
            }
            // Released CUB reduction narrows a lane double to a float.
            0x7310
                if mode == 0x0030_1000
                    && src == 0
                    && operand < 255
                    && (operand as u8).is_multiple_of(2)
                    && dst < 255 =>
            {
                Self::DoubleToFloat(dst, operand as u8)
            }
            0x7d12
                if mode == 0x0830_1800
                    && src == 0
                    && operand < 63
                    && operand & 1 == 0
                    && dst & 1 == 0 =>
            {
                Self::UnsignedWideToDoubleUniform(dst, operand as u8)
            }
            0x7312
                if matches!(mode, 0x0030_1000 | 0x0030_9000)
                    && src == 0
                    && operand < 255
                    && operand.is_multiple_of(2)
                    && dst < 255 =>
            {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: IntToFloatFormat::U64,
                    uniform: false,
                    destination_uniform: false,
                    rounding: if mode & 0x8000 != 0 {
                        Round::TowardPositive
                    } else {
                        Round::NearestTiesToEven
                    },
                }
            }
            0x7d12
                if mode == 0x0830_1000 && src == 0 && operand < 63 && operand.is_multiple_of(2) =>
            {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: IntToFloatFormat::U64,
                    uniform: true,
                    destination_uniform: false,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x7d12
                if mode == 0x0830_1400 && src == 0 && operand < 63 && operand.is_multiple_of(2) =>
            {
                Self::IntToFloat {
                    dst,
                    src: operand as u8,
                    format: IntToFloatFormat::S64,
                    uniform: true,
                    destination_uniform: false,
                    rounding: Round::NearestTiesToEven,
                }
            }
            0x7312
                if mode == 0x0030_1800
                    && src == 0
                    && operand < 255
                    && operand.is_multiple_of(2)
                    && dst < 255
                    && dst.is_multiple_of(2) =>
            {
                Self::UnsignedWideToDouble(dst, operand as u8)
            }
            0x7312
                if mode == 0x0030_1c00
                    && src == 0
                    && operand < 255
                    && operand.is_multiple_of(2)
                    && dst < 255
                    && dst.is_multiple_of(2) =>
            {
                Self::SignedWideToDouble(dst, operand as u8)
            }
            // I2F to F16/BF16 encodes source width separately from signedness.
            0x7306 | 0x7d06 | 0x725a | 0x785a | 0x7906 | 0x7312 | 0x7d12
                if src == 0
                    && matches!(mode & 0x3bff, 0x0800 | 0x2000)
                    && match opcode {
                        0x7306 => {
                            operand < 256 && matches!(mode & !0x3c00, 0x0010_0000 | 0x0020_0000)
                        }
                        0x7d06 | 0x725a => {
                            (operand < 64 || (opcode == 0x725a && operand == 0xff))
                                && (opcode != 0x725a || dst < 64)
                                && mode & !0x3800 == 0x0820_0400
                        }
                        0x785a => dst < 64 && mode & !0x3800 == 0x0820_0400,
                        0x7906 => mode & !0x3c00 == 0x0020_0000,
                        0x7312 => {
                            (operand == 255 || (operand < 254 && operand.is_multiple_of(2)))
                                && mode & !0x3c00 == 0x0030_0000
                        }
                        _ => {
                            operand < 63
                                && operand.is_multiple_of(2)
                                && mode & !0x3c00 == 0x0830_0000
                        }
                    } =>
            {
                Self::IntToNarrowFloat {
                    dst,
                    source: if matches!(opcode, 0x785a | 0x7906) {
                        ScalarOperand::Immediate(operand)
                    } else if opcode == 0x725a && operand == 0xff {
                        ScalarOperand::Immediate(0)
                    } else {
                        ScalarOperand::Register(operand as u8)
                    },
                    bfloat: mode & 0x2000 != 0,
                    source_uniform: matches!(opcode, 0x7d06 | 0x725a | 0x7d12),
                    destination_uniform: matches!(opcode, 0x725a | 0x785a),
                    format: match (mode >> 20 & 3, mode & 0x400 != 0) {
                        (1, false) => IntToFloatFormat::U16,
                        (1, true) => IntToFloatFormat::S16,
                        (2, false) => IntToFloatFormat::U32,
                        (2, true) => IntToFloatFormat::S32,
                        (3, false) => IntToFloatFormat::U64,
                        (3, true) => IntToFloatFormat::S64,
                        _ => unreachable!(),
                    },
                }
            }
            0x7304 | 0x7310
                if src == 0
                    && dst < 255
                    && match opcode {
                        0x7304 => operand < 256 && matches!(mode, 0x0040_0800 | 0x0010_2000),
                        _ => {
                            operand < 254
                                && operand.is_multiple_of(2)
                                && matches!(mode, 0x0030_0800 | 0x0030_2000)
                        }
                    } =>
            {
                Self::ConvertNarrowFloat {
                    dst,
                    src: operand as u8,
                    double: opcode == 0x7310,
                    bfloat: mode & 0x2000 != 0,
                }
            }
            0x7305 if matches!(mode, 0x0020_f000 | 0x0021_f000) && src == 0 && operand < 256 => {
                Self::FloatToUnsigned(dst, operand as u8)
            }
            0x7305 if mode == 0x0020_3100 && src == 0 && operand < 256 => {
                Self::FloatToSignedNearest(dst, operand as u8)
            }
            0x7305 if mode == 0x0020_f100 && src == 0 && operand < 256 => {
                Self::FloatToSigned(dst, operand as u8)
            }
            0x7305 | 0x725c | 0x7311
                if src == 0
                    && operand < 256
                    && match opcode {
                        0x725c => {
                            dst < 64
                                && (operand < 64 || operand == 255)
                                && matches!(mode & !0x100, 0x0810_e000 | 0x0810_e800)
                        }
                        0x7305 => {
                            matches!(mode & !0x1900, 0x0010_e000 | 0x0040_e000)
                                && mode & 0x1800 != 0x1800
                        }
                        _ => {
                            dst < 254
                                && dst.is_multiple_of(2)
                                && matches!(mode & !0x100, 0x0010_d800 | 0x0040_d800)
                        }
                    } =>
            {
                Self::NarrowFloatToInt {
                    dst,
                    src: if opcode == 0x725c {
                        uniform_register(operand as u8)
                    } else {
                        operand as u8
                    },
                    uniform: opcode == 0x725c,
                    signed: mode & 0x100 != 0,
                    bfloat: mode & 0x0040_0000 != 0,
                    width: 8 << ((mode >> 11) & 3),
                }
            }
            0x725c if mode == 0x0820_f100 && src == 0 && operand < 64 && dst < 64 => {
                Self::UniformFloatToSigned(dst, operand as u8)
            }
            0x725c
                if matches!(mode, 0x0820_f000 | 0x0821_f000)
                    && src == 0
                    && operand < 64
                    && dst < 64 =>
            {
                Self::UniformFloatToUnsigned(dst, operand as u8)
            }
            0x7311
                if mode == 0x0030_d100
                    && src == 0
                    && operand < 255
                    && operand.is_multiple_of(2) =>
            {
                Self::SignedDoubleToSignedTruncate {
                    dst,
                    src: operand as u8,
                    uniform_source: false,
                }
            }
            0x7d11
                if mode == 0x0830_d100 && src == 0 && operand < 63 && operand.is_multiple_of(2) =>
            {
                Self::SignedDoubleToSignedTruncate {
                    dst,
                    src: operand as u8,
                    uniform_source: true,
                }
            }
            0x7311
                if matches!(mode, 0x0020_d800 | 0x0020_d900)
                    && src == 0
                    && operand < 256
                    && dst < 255
                    && dst.is_multiple_of(2) =>
            {
                Self::FloatToWideTruncate {
                    dst,
                    src: operand as u8,
                    signed: mode & 0x100 != 0,
                }
            }
            0x7311
                if mode == 0x0030_d900
                    && src == 0
                    && operand < 255
                    && operand.is_multiple_of(2)
                    && dst < 255
                    && dst.is_multiple_of(2) =>
            {
                Self::SignedDoubleToWideTruncate(dst, operand as u8)
            }
            0x7308 if mode == 0x0800 && src == 0 && operand < 256 => Self::Exp2(dst, operand as u8),
            0x7308 if mode == 0x0c00 && src == 0 && operand < 256 => Self::Log2(dst, operand as u8),
            0x7308 if mode == 0x1000 && src == 0 && operand < 256 => {
                Self::Reciprocal(dst, operand as u8, false)
            }
            // MUFU.RCP64H reads the high word of a double and produces the
            // high word of a reciprocal seed for the subsequent DFMA steps.
            0x7308 if mode == 0x1800 && src == 0 && operand < 256 => {
                Self::ReciprocalDoubleHigh(dst, ScalarOperand::Register(operand as u8))
            }
            0x7908 if mode == 0x1800 && src == 0 => {
                Self::ReciprocalDoubleHigh(dst, ScalarOperand::Immediate(operand))
            }
            0x7d08 if mode == 0x0800_1000 && src == 0 && operand < 64 => {
                Self::Reciprocal(dst, operand as u8, true)
            }
            0x7d08 if mode == 0x0800_1400 && src == 0 && operand < 64 => {
                Self::ReciprocalSquareRoot(dst, ScalarOperand::Register(operand as u8), true)
            }
            0x7308 if mode == 0x1c00 && src == 0 && operand < 256 => {
                Self::ReciprocalSquareRootDoubleHigh(dst, operand as u8)
            }
            0x7308 if mode == 0x2000 && src == 0 && operand < 256 => {
                Self::SquareRoot(dst, operand as u8)
            }
            0x7308 | 0x7908
                if mode == 0x1400 && src == 0 && (opcode == 0x7908 || operand < 256) =>
            {
                let value = if opcode == 0x7908 {
                    ScalarOperand::Immediate(operand)
                } else {
                    ScalarOperand::Register(operand as u8)
                };
                Self::ReciprocalSquareRoot(dst, value, false)
            }
            0x7245 if matches!(mode, 0x0020_1000 | 0x0020_d000) && src == 0 && operand < 256 => {
                Self::UnsignedToFloat(
                    dst,
                    operand as u8,
                    if mode == 0x0020_d000 {
                        Round::TowardZero
                    } else {
                        Round::NearestTiesToEven
                    },
                )
            }
            0x7245 if mode == 0x0020_1400 && src == 0 && operand < 256 => Self::IntToFloat {
                dst,
                src: operand as u8,
                format: IntToFloatFormat::S32,
                uniform: false,
                destination_uniform: false,
                rounding: Round::NearestTiesToEven,
            },
            0x725a if mode == 0x0820_9000 && dst < 64 && src == 0 && operand < 64 => {
                Self::UniformUnsignedToFloatUpward(dst, operand as u8)
            }
            0x7227 | 0x7827 | 0x7c27
                if mode & !0x000e_02ff == if opcode == 0x7c27 { 0x0f80_0000 } else { 0x0780_0000 }
                    && (opcode != 0x7227 || operand < 256)
                    && (opcode != 0x7c27 || operand < 64) =>
            {
                let right = if opcode == 0x7827 {
                    ScalarOperand::Immediate(operand)
                } else {
                    ScalarOperand::Register(operand as u8)
                };
                Self::MultiplyHigh {
                    dst,
                    carry_out: ((mode >> 17) & 7) as usize,
                    left: src,
                    right,
                    addend: mode as u8,
                    signed: mode & 0x200 != 0,
                    uniform_right: opcode == 0x7c27,
                }
            }
            0x7886 if low >> 16 == 0xff && mode & !0x078e_0000 == 0 => Self::VoteUniformAll {
                dst: ((mode >> 17) & 7) as usize,
                predicate: ((mode >> 23) & 0xf) as u8,
            },
            0x7886 if low >> 16 == 0xff && mode & !0x078e_0000 == 0x100 => Self::VoteUniformAny {
                dst: ((mode >> 17) & 7) as usize,
                predicate: ((mode >> 23) & 0xf) as u8,
            },
            0x7886
                if dst < 64 && src == 0 && operand == 0 && mode & !0x0780_0000 == 0x000e_0100 =>
            {
                Self::VoteUniformMask(dst, ((mode >> 23) & 0xf) as u8)
            }
            0x7d00 if src == 0 && operand < 64 && mode == 0x080e_0000 => {
                Self::FindLeadingBit(dst, operand as u8, true)
            }
            0x7300 if src == 0 && operand < 256 && mode == 0x000e_0000 => {
                Self::FindLeadingBit(dst, operand as u8, false)
            }
            0x7300 if src == 0 && operand < 64 && mode == 0x000e_0400 => {
                Self::FindLeadingBitShift(dst, operand as u8)
            }
            0x7301 if src == 0 && operand < 64 && mode == 0 => {
                Self::ReverseBits(dst, operand as u8)
            }
            0x72bd if dst < 64 && src == 0 && operand < 64 && mode == 0x080e_0000 => {
                Self::UniformFindLeadingBit(dst, operand as u8)
            }
            0x7806 if src == 0 && operand == 0 && mode & !0x078e_0000 == 0x0000_0100 => {
                Self::VoteAny {
                    dst,
                    target: ((mode >> 17) & 7) as usize,
                    predicate: ((mode >> 23) & 0xf) as u8,
                }
            }
            0x7806 if src == 0 && operand == 0 && mode & !0x078e_0000 == 0 => Self::VoteAll {
                dst,
                target: ((mode >> 17) & 7) as usize,
                predicate: ((mode >> 23) & 0xf) as u8,
            },
            0x72bf if dst < 64 && src == 0 && operand < 64 && mode == 0x0800_0000 => {
                Self::UniformPopulationCount(dst, operand as u8)
            }
            0x7d09 if src == 0 && operand < 64 && mode == 0x0800_0000 => {
                Self::CountBitsFromUniform(dst, operand as u8)
            }
            // CTA shared memory is initialized before any lane can execute.
            0x7877 if low >> 16 == 0 && mode == 0 => Self::Nop,
            // IDE changes architectural interrupt delivery. A software
            // service slice resumes the same lane state without an interrupt.
            0x7951
                if dst == 0 && src == 0 && operand == 0xc10 && matches!(mode, 0 | 0x0010_0000) =>
            {
                Self::Nop
            }
            0x7918 if low >> 16 == 0 && mode == 0 => Self::Nop,
            // NANOSLEEP is a scheduling hint; yield this warp so peers can
            // make progress before it resumes.
            0x735d if operand < 256 && dst == 0 && src == 0 && mode == 0x0380_0000 => {
                Self::NanoSleep
            }
            0x795d if dst == 0 && src == 0 && mode == 0x0380_0000 => Self::NanoSleep,
            0x7946 if low >> 16 == 0 && matches!(mode, 0 | 0x0380_0000) => Self::Yield,
            // LDL.LU adds a last-use cache hint to the same local read.
            0x7983 if operand as u8 == 0 && mode & !0x0020_0e00 == 0x0010_0000 => {
                let kind = mode & 0xe00;
                let (width, signed) = match kind {
                    0x200 => (1, true),
                    0x600 => (2, true),
                    _ => (local_or_shared_width(kind)?, false),
                };
                Self::LoadThreadLocal {
                    dst,
                    address: src,
                    offset: (operand as i32) >> 8,
                    width,
                    signed,
                }
            }
            0x73aa
                if dst == ZERO_REGISTER
                    && operand as u8 == 0
                    && matches!(mode & !0x000e_0000, 0x100 | 0x300 | 0x500 | 0x700) =>
            {
                let space = match mode & !0x000e_0000 {
                    0x100 => QueriedAddressSpace::Global,
                    0x300 => QueriedAddressSpace::Local,
                    0x500 => QueriedAddressSpace::Shared,
                    0x700 => QueriedAddressSpace::ClusterShared,
                    _ => unreachable!(),
                };
                Self::QueryAddressSpace {
                    address: src,
                    offset: (operand as i32) >> 8,
                    predicate: ((mode >> 17) & 7) as usize,
                    space,
                }
            }
            0x7387 if dst == 0 && mode & !0xe00 == 0x0010_0000 => Self::StoreThreadLocal {
                src: operand as u8,
                address: src,
                uniform_address: false,
                offset: (operand as i32) >> 8,
                // Signed and unsigned narrow stores both truncate the register.
                width: local_or_shared_width(match mode & 0xe00 {
                    0x200 => 0,
                    0x600 => 0x400,
                    kind => kind,
                })?,
            },
            0x7987
                if dst == 0
                    && src == ZERO_REGISTER
                    && (mode as u8) < 64
                    && ((operand as u8) < 64 || operand as u8 == ZERO_REGISTER)
                    && mode & !0xe3f == 0x0810_0000 =>
            {
                Self::StoreThreadLocal {
                    src: operand as u8,
                    address: mode as u8,
                    uniform_address: true,
                    offset: (operand as i32) >> 8,
                    width: local_or_shared_width(mode & 0xe00)?,
                }
            }
            0x7984 if mode & !0x0800_0000 <= 0xc00 && (operand as u8) < 64 => {
                let kind = mode & !0x0800_0000;
                let (width, signed) = match kind {
                    0x200 => (1, true),
                    0x600 => (2, true),
                    _ => (local_or_shared_width(kind)?, false),
                };
                Self::LoadShared {
                    dst,
                    address: src,
                    uniform: if mode & 0x0800_0000 != 0 {
                        operand as u8
                    } else {
                        UNIFORM_ZERO_REGISTER as u8
                    },
                    offset: (operand as i32) >> 8,
                    width,
                    signed,
                }
            }
            0x7988 | 0x7388
                if dst == 0
                    && mode & 0x0800_0000 != 0
                    && ((mode as u8) < 64 || mode as u8 == 255) =>
            {
                Self::StoreShared {
                    src: operand as u8,
                    address: src,
                    uniform: uniform_register(mode as u8),
                    offset: (operand as i32) >> 8,
                    width: local_or_shared_width(mode & !0x0800_00ff)?,
                }
            }
            0x7388 if dst == 0 => Self::StoreShared {
                src: operand as u8,
                address: src,
                uniform: UNIFORM_ZERO_REGISTER as u8,
                offset: (operand as i32) >> 8,
                width: local_or_shared_width(mode)?,
            },
            0x794d if low >> 16 == 0 && mode & !0x0780_0000 == 0 => {
                Self::Exit(((mode >> 23) & 15) as u8)
            }
            // SYNCS.CCTL.IVALL invalidates the hardware cache. This
            // interpreter has no read cache to invalidate.
            0x79b1 if low >> 16 == 0 && mode == 0 => Self::Nop,
            0x7f66 if operand == 0x00ff_04ff && matches!(mode, 0x081e_01ff | 0x081e_03ff) => {
                Self::TextureLoad {
                    data: dst,
                    coord: src,
                    handle: (operand >> 8) as u8,
                    components: if mode == 0x081e_01ff { 1 } else { 2 },
                    extra_data: 255,
                }
            }
            0x7f66
                if operand == 0x00ff_04ff
                    && mode & 0xffff_ff00 == 0x081e_0f00
                    && dst & 1 == 0
                    && dst < 254
                    && (mode as u8) & 1 == 0
                    && (mode as u8) != dst
                    && (mode as u8) < 254 =>
            {
                Self::TextureLoad {
                    data: dst,
                    coord: src,
                    handle: (operand >> 8) as u8,
                    components: 4,
                    extra_data: mode as u8,
                }
            }
            _ => {
                log::debug!(
                    "Unsupported SASS instruction opcode={opcode:#06x}, encoding={low:#018x}/{high:#018x}"
                );
                return Err(invalid("Unsupported shader instruction"));
            }
        };
        Ok(Decoded {
            instruction,
            predicate,
            inverted,
            uniform_predicate: Self::uses_uniform_predicate(low),
        })
    }
}

fn branch_bits(dst: u8, operand: u32, mode: u32) -> u64 {
    (u64::from(mode & 0x3ffff) << 36) | (u64::from(operand >> 2) << 6) | u64::from(dst >> 2)
}

fn branch_offset(dst: u8, operand: u32, mode: u32) -> isize {
    let delta = branch_bits(dst, operand, mode) as i64;
    ((delta << 10) >> 10) as isize
}

fn local_or_shared_width(mode: u32) -> io::Result<usize> {
    match mode {
        0 => Ok(1),
        0x400 => Ok(2),
        0x800 => Ok(4),
        0xa00 => Ok(8),
        0xc00 => Ok(16),
        _ => Err(invalid("Unsupported local or shared memory access width")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_texture_iterator_fetches_selected_words() {
        for (low, high, data, coord, components, extra_data) in [
            (0x00ff04ff00117f66, 0x000f6200081e01ff, 17, 0, 1, 255),
            (0x00ff04ff00107f66, 0x000f6200081e03ff, 16, 0, 2, 255),
            (0x00ff04ff1e1c7f66, 0x002f6200081e0f1e, 28, 30, 4, 30),
            (0x00ff04ff20227f66, 0x000f6200081e0f20, 34, 32, 4, 32),
            (0x00ff04ff0c0c7f66, 0x000f6200081e0f18, 12, 12, 4, 24),
        ] {
            assert!(matches!(
                Instruction::decode(low, high).unwrap().instruction,
                Instruction::TextureLoad { data: dst, coord: index, handle: 4, components: count, extra_data: extra }
                    if dst == data && index == coord && count == components && extra == extra_data
            ));
        }
        assert!(matches!(
            Instruction::decode(0x0000d1400000791a, 0x000fc80000000000)
                .unwrap()
                .instruction,
            Instruction::Nop
        ));
        assert!(matches!(
            Instruction::decode(0x0000d4800000791a, 0x000fc80000000000)
                .unwrap()
                .instruction,
            Instruction::Nop
        ));
        assert!(matches!(
            Instruction::decode(0x0000000d00107d06, 0x000ea20008001400)
                .unwrap()
                .instruction,
            Instruction::IntToFloat {
                format: IntToFloatFormat::S8,
                ..
            }
        ));
    }

    #[test]
    fn decodes_released_cccl_heterogeneous_sass() {
        let encodings = [
            (0x000000ff0400728c, 0x002fd2000bf15070),
            (0xffffffff2600788c, 0x000fd2000bf14270),
            (0x80000005020079a8, 0x000ea8000c1f5104),
            (0x0000040402007981, 0x001ea4000c1e1100),
            (0x0000082402007981, 0x002ea4000c1e1100),
            (0x0000000000007992, 0x000fec000000b000),
            (0x0000000000ff7886, 0x000fe20000000100),
            (0x000000ff02007986, 0x002fe2000c115104),
            (0x80000005020309a8, 0x004ea800081f5104),
            (0x80000005020279a8, 0x002ea8000b9f5104),
            (0x80000005020279a8, 0x002ea8000b1f5104),
            (0x80000005020279a8, 0x002ea8000a9f5104),
            (0x80000004020279a8, 0x002ea8000b9f5504),
            (0x80000004020279a8, 0x002ea8000b1f5504),
            (0x80000004020279a8, 0x002ea8000a9f5504),
            (0x80000005020279a3, 0x002ea8000c1f5304),
            (0x80000004160409a8, 0x004ea800081f5524),
            (0x00000010021073a9, 0x000ea800001f4111),
            (0x00000004020073a9, 0x004ea800001f4105),
            (0x0000000402027981, 0x002ea8000c1f5100),
            (0x000000121600798e, 0x0003e4000c134524),
            (0x000000790500788c, 0x000fe20008702070),
            (0x0000006e0900788c, 0x000fc80008f25470),
            (0x80000004020279a8, 0x002ea8000c1f5504),
            (0x000000000000094d, 0x000fea0000800000),
            (0x00000001ff047887, 0x000fcc000c000000),
            (0x0000000500007c19, 0x000fe40008010205),
            (0x0000003f07057892, 0x000fe2000f8e0cff),
            (0x0000000b060a7299, 0x008fe20008001207),
            (0x000000011a007356, 0x0033ea0000100000),
            (0x000000001a007356, 0x0033ea0000000000),
            (0x0000000000007959, 0x003fea000b800000),
            (0x80000009040409a8, 0x000ea200081ef306),
            (0x00000000000478cb, 0x000fe20000005000),
            (0x0000001b0404789a, 0x000fe20008000000),
            (0xffffffff05057419, 0x080fe40000001206),
            (0x80028804060479a8, 0x000ea2000a9ef504),
            (0x800290ff041279a8, 0x000ea4000c1ef504),
            (0x8000000b040679a8, 0x000ea4000a9ef104),
            (0x000000000fff72ca, 0x000fe40000000000),
            (0x0000004004047c35, 0x000fc4000f8e0200),
            (0x00005d1f040474a4, 0x000fc8000f8e0205),
            (0x2695f515050574a4, 0x000fc8000f8e0206),
            (0x000000000200098f, 0x0003e40005800100),
            (0x000000ff00007391, 0x000fe60000400000),
            (0x000000ff0400728c, 0x001fd2000bf15270),
            (0x80000003040379a8, 0x000ea4000b1ef104),
            (0x000000040005725c, 0x000fc6000821f000),
            (0x0000000f050472a6, 0x000fc8000f8e0004),
            (0x000000050400728c, 0x001fcc000c704470),
        ];
        for (low, high) in encodings {
            assert!(Instruction::decode(low, high).is_ok(), "{low:#x}/{high:#x}");
        }
        assert!(matches!(
            Instruction::decode(0x000000000200098f, 0x0003e40005800100)
                .unwrap()
                .instruction,
            Instruction::Nop
        ));
        assert!(matches!(
            Instruction::decode(0x0000_0004_0005_725c, 0x000f_c600_0821_f000)
                .unwrap()
                .instruction,
            Instruction::UniformFloatToUnsigned(5, 4)
        ));
        assert!(matches!(
            Instruction::decode(0x0000_000f_0504_72a6, 0x000f_c800_0f8e_0004)
                .unwrap()
                .instruction,
            Instruction::UniformMultiplyAdd {
                dst: 4,
                left: 5,
                right: ScalarOperand::Register(15),
                addend: ScalarOperand::Register(4),
                high: true,
                ..
            }
        ));
        assert!(matches!(
            Instruction::decode(0x00000001ff047887, 0x000fcc000c000000)
                .unwrap()
                .instruction,
            Instruction::UniformSelect {
                inverted: true,
                when_true: ScalarOperand::Register(zero),
                when_false: ScalarOperand::Immediate(1),
                ..
            } if zero == UNIFORM_ZERO_REGISTER as u8
        ));
        assert!(matches!(
            Instruction::decode(0x000000121600798e, 0x0003e4000c134524)
                .unwrap()
                .instruction,
            Instruction::ReduceAdd64 { system: true, .. }
        ));
        assert!(matches!(
            Instruction::decode(0x80000005020279a8, 0x002ea8000b9f5104)
                .unwrap()
                .instruction,
            Instruction::Atomic {
                system: true,
                operands: AtomicOperands::Xor32(5),
                ..
            }
        ));
        assert!(matches!(
            Instruction::decode(0x80000004020279a8, 0x002ea8000c1f5504)
                .unwrap()
                .instruction,
            Instruction::Atomic {
                system: true,
                operands: AtomicOperands::Exchange64(4),
                ..
            }
        ));
        assert!(matches!(
            Instruction::decode(0x80000007040479a8, 0x000f2400099ef10a)
                .unwrap()
                .instruction,
            Instruction::Atomic {
                system: false,
                dst: 4,
                predicate: TRUE_PREDICATE,
                address: 4,
                descriptor: 10,
                offset: 0,
                operands: AtomicOperands::Increment32(7),
            }
        ));
        assert!(matches!(
            Instruction::decode(0x8000_0003_04ff_79a8, 0x0004_a400_081e_b104)
                .unwrap()
                .instruction,
            Instruction::Atomic {
                system: false,
                dst: ZERO_REGISTER,
                predicate: TRUE_PREDICATE,
                address: 4,
                descriptor: 4,
                offset: 0,
                operands: AtomicOperands::Add32(3),
            }
        ));
        for (high, system) in [
            (0x00ae_e800_0c1f_5104, true),
            (0x00ae_e800_0c1e_f104, false),
            (0x00ae_e400_0c1e_b104, false),
        ] {
            assert!(matches!(
                Instruction::decode(0x8000_04ff_1800_798a, high)
                    .unwrap()
                    .instruction,
                Instruction::Atomic {
                    system: actual_system,
                    dst: 0,
                    predicate: TRUE_PREDICATE,
                    address: 24,
                    descriptor: 4,
                    offset: 4,
                    operands: AtomicOperands::Exchange32(ZERO_REGISTER),
                } if actual_system == system
            ));
        }
        assert!(matches!(
            Instruction::decode(0x004010040300758d, 0x000e240001840406)
                .unwrap()
                .instruction,
            Instruction::AtomicSharedCompareSwap {
                dst: None,
                address: 3,
                offset: 0x4010,
                compare: 4,
                value: 6,
                predicate: Some(2),
                wide: true,
            }
        ));
        assert!(matches!(
            Instruction::decode(0x0000000000ff7886, 0x000fe20000000100)
                .unwrap()
                .instruction,
            Instruction::VoteUniformAny { .. }
        ));
        assert!(matches!(
            Instruction::decode(0x000000ff03ff79a7, 0x0045e200081000ff)
                .unwrap()
                .instruction,
            Instruction::Tensor(TensorInstruction::Arrive {
                dst: ZERO_REGISTER,
                address: 3,
                offset: 0,
                arrival: BarrierArrival::One,
                uniform_address: false,
            })
        ));
        assert!(matches!(
            Instruction::decode(0x0042000000007b1d, 0x000fec0000010000)
                .unwrap()
                .instruction,
            Instruction::BlockBarrier {
                id: 1,
                count: Some(ScalarOperand::Immediate(128))
            }
        ));
        assert!(matches!(
            Instruction::decode(0x0000_00ff_0304_79a7, 0x000e_6400_0810_00ff)
                .unwrap()
                .instruction,
            Instruction::Tensor(TensorInstruction::Arrive {
                dst: 4,
                address: 3,
                offset: 0,
                arrival: BarrierArrival::One,
                uniform_address: false,
            })
        ));
        for (low, high, address, predicate) in [
            (0x0000_0000_02ff_73aa, 0x000e_6200_0002_0100, 2, 1),
            (0x0000_0000_1cff_73aa, 0x000e_e200_0000_0100, 28, 0),
        ] {
            assert!(matches!(
                Instruction::decode(low, high).unwrap().instruction,
                Instruction::QueryAddressSpace {
                    address: actual_address,
                    offset: 0,
                    predicate: actual_predicate,
                    space: QueriedAddressSpace::Global,
                } if actual_address == address && actual_predicate == predicate
            ));
        }
        assert!(matches!(
            Instruction::decode(0x0000_0000_10ff_73aa, 0x000f_6200_0000_0700)
                .unwrap()
                .instruction,
            Instruction::QueryAddressSpace {
                address: 16,
                offset: 0,
                predicate: 0,
                space: QueriedAddressSpace::ClusterShared,
            }
        ));
        for (mode, input) in [(0x0001_4800, 0), (0x0781_4800, 15)] {
            assert!(matches!(
                Instruction::decode(0x0000_0000_0000_7b1d, 0x000f_ec00_0000_0000 | mode as u64)
                    .unwrap()
                    .instruction,
                Instruction::BlockBarrierRedOr { id: 0, input: actual } if actual == input
            ));
        }
        assert!(matches!(
            Instruction::decode(0x0000_0000_0000_7b1d, 0x000f_ec00_0001_4400)
                .unwrap()
                .instruction,
            Instruction::BlockBarrierRedAnd { id: 0, input: 0 }
        ));
        assert!(matches!(
            Instruction::decode(0xd800_0008_0e04_797f, 0x0013_e400_0f12_1808)
                .unwrap()
                .instruction,
            Instruction::StoreGlobal {
                src: 8,
                second_source: Some(4),
                word_mask: 0xfb,
                address: 14,
                descriptor: 8,
                offset: 0,
                width: 32,
                system: false,
                generic: false,
            }
        ));
        assert!(matches!(
            Instruction::decode(0xd800_0008_0c12_997f, 0x0005_e800_0912_180a)
                .unwrap()
                .instruction,
            Instruction::StoreGlobal {
                src: 8,
                second_source: Some(18),
                word_mask: 0x3b,
                width: 32,
                ..
            }
        ));
        assert!(matches!(
            Instruction::decode(0x0000000402007986, 0x0003e4000c10fb24)
                .unwrap()
                .instruction,
            Instruction::StoreGlobal {
                src: 4,
                address: 2,
                descriptor: 36,
                width: 8,
                system: false,
                generic: false,
                ..
            }
        ));
    }
}
