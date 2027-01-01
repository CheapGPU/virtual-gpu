/* SPDX-License-Identifier: MIT */

use std::io;

use super::invalid;

pub(super) const CALL: u32 = 0x3800;
// Bound expansion from guest programs, including iterations that emit nothing.
pub(super) const STEPS_PER_PUSHBUFFER: usize = 4096;
const WORDS_PER_INSTRUCTION: usize = 3;
const ZERO: usize = 24;
const LOAD0: usize = 28;
const LOAD1: usize = 29;

// Keep FIFO data symbolic until the pushbuffer executes. The GB202 macro
// forwards each word directly to LOAD_INLINE_DATA, so the copy engine can
// validate and retire the whole read in order with preceding GPU work.
pub(super) struct InlineRead {
    pub(super) address: u64,
    pub(super) words: usize,
}

#[derive(Default)]
enum Fifo {
    #[default]
    Idle,
    Upper(u32),
    Address(u64),
    Pending(InlineRead),
    Ready(InlineRead, usize),
}

impl Fifo {
    fn issue(&mut self, method: u32, value: u32) -> io::Result<()> {
        // NVCDC0_SET_MME_MEM_ADDRESS_A/B and MME_DMA_READ_FIFOED.
        *self = match (&*self, method) {
            (Self::Idle, 0x0550) if value < 1 << 25 => Self::Upper(value),
            (Self::Upper(upper), 0x0554) => {
                Self::Address(u64::from(*upper) << 32 | u64::from(value))
            }
            (Self::Address(address), 0x0560)
                if (1..=STEPS_PER_PUSHBUFFER as u32).contains(&value) =>
            {
                Self::Pending(InlineRead {
                    address: *address,
                    words: value as usize,
                })
            }
            _ => return Err(invalid("Invalid MME FIFO read")),
        };
        Ok(())
    }

    fn barrier(&mut self) -> io::Result<()> {
        let Self::Pending(read) = std::mem::take(self) else {
            return Err(invalid("MME barrier has no pending read"));
        };
        *self = Self::Ready(read, 0);
        Ok(())
    }

    fn finish(self) -> io::Result<Option<InlineRead>> {
        match self {
            Self::Idle => Ok(None),
            Self::Ready(read, consumed) if consumed == read.words => Ok(Some(read)),
            _ => Err(invalid("Incomplete MME FIFO read")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ProgramRam {
    words: [u32; 64],
    written_words: u64,
    entries: [u32; 16],
    written_entries: u16,
    word_pointer: usize,
    entry_pointer: usize,
}

impl Default for ProgramRam {
    fn default() -> Self {
        Self {
            words: [0; 64],
            written_words: 0,
            entries: [0; 16],
            written_entries: 0,
            word_pointer: 0,
            entry_pointer: 0,
        }
    }
}

impl ProgramRam {
    pub(super) fn set_word_pointer(&mut self, pointer: u32) -> io::Result<()> {
        if pointer as usize >= self.words.len() {
            return Err(invalid(
                "MME instruction pointer is outside instruction memory",
            ));
        }
        self.word_pointer = pointer as usize;
        Ok(())
    }

    pub(super) fn upload_word(&mut self, word: u32) -> io::Result<()> {
        *self
            .words
            .get_mut(self.word_pointer)
            .ok_or_else(|| invalid("MME instruction upload is outside instruction memory"))? = word;
        self.written_words |= 1 << self.word_pointer;
        self.word_pointer += 1;
        Ok(())
    }

    pub(super) fn set_entry_pointer(&mut self, pointer: u32) -> io::Result<()> {
        if pointer as usize >= self.entries.len() {
            return Err(invalid("MME entry pointer is outside entry memory"));
        }
        self.entry_pointer = pointer as usize;
        Ok(())
    }

    pub(super) fn upload_entry(&mut self, address: u32) -> io::Result<()> {
        if address as usize >= self.words.len()
            || !address.is_multiple_of(WORDS_PER_INSTRUCTION as u32)
        {
            return Err(invalid("MME entry address is not an instruction boundary"));
        }
        *self
            .entries
            .get_mut(self.entry_pointer)
            .ok_or_else(|| invalid("MME entry upload is outside entry memory"))? = address;
        self.written_entries |= 1 << self.entry_pointer;
        self.entry_pointer += 1;
        Ok(())
    }

    pub(super) fn is_call(method: u32) -> bool {
        (CALL..CALL + 16 * 8).contains(&method) && method.is_multiple_of(8)
    }

    pub(super) fn run(
        &self,
        method: u32,
        mut parameters: impl Iterator<Item = u32>,
        steps: &mut usize,
        mut emit: impl FnMut(u32, u32) -> io::Result<()>,
    ) -> io::Result<Option<InlineRead>> {
        let entry = ((method - CALL) / 8) as usize;
        if self.written_entries & (1 << entry) == 0 {
            return Err(invalid("MME entry was not uploaded"));
        }
        let mut pc = self.entries[entry] as usize;
        let mut end = false;
        let mut registers = [None; ZERO];
        let mut output_method = None;
        let mut fifo = Fifo::default();
        let mut counted_loop = None;
        while *steps > 0 {
            *steps -= 1;
            let instruction = self.instruction(pc)?;
            if instruction.field(1, 4) != 0 {
                return Err(invalid("Unsupported MME predicate"));
            }
            let alu = [instruction.alu(0), instruction.alu(1)];
            let output = [instruction.output(0), instruction.output(1)];
            let load = |source, selector| {
                alu.iter().any(|slot| slot.sources.contains(&source))
                    || output.iter().any(|slot| slot.contains(&selector))
            };
            let loads_first = load(LOAD0, 3);
            let loads_second = load(LOAD1, 4);
            if loads_second && !loads_first {
                return Err(invalid("MME second load requires the first load"));
            }
            // DMA words can be forwarded without reading guest memory at
            // decode time. Reject arithmetic or method selection on those words.
            let fifo_load = loads_first && matches!(fifo, Fifo::Ready(..));
            if fifo_load
                && (loads_second
                    || alu.iter().any(|slot| slot.sources.contains(&LOAD0))
                    || output.iter().any(|slot| slot[0] == 3)
                    || output.iter().filter(|slot| slot[1] == 3).count() != 1)
            {
                return Err(invalid("Unsupported MME FIFO operand"));
            }
            let mut params = [0; 2];
            for (param, required) in params.iter_mut().zip([loads_first, loads_second]) {
                if required && !fifo_load {
                    *param = parameters
                        .next()
                        .ok_or_else(|| invalid("Missing MME argument"))?;
                }
            }

            let mut results = [0; 2];
            for (index, slot) in alu.iter().enumerate() {
                let [x, y] = slot.sources.map(|source| match source {
                    0..ZERO => registers[source].ok_or_else(|| invalid("Unset MME register")),
                    ZERO => Ok(0),
                    25 => Ok(instruction.immediate(index) as i16 as i32 as u32),
                    26 => Ok(instruction.immediate(1 - index) as i16 as i32 as u32),
                    27 => Ok(instruction.immediate_pair()),
                    LOAD0 | LOAD1 => Ok(params[source - LOAD0]),
                    _ => Err(invalid("Unsupported MME source register")),
                });
                let (x, y) = (x?, y?);
                let result = match slot.op {
                    0 => x.wrapping_add(y),
                    // EXTENDED(0x1000, 1) makes the FIFO read available to later LOADs.
                    7 if x == 0x1000 && y == 1 && slot.destination == ZERO => {
                        fifo.barrier()?;
                        0
                    }
                    23 if counted_loop.is_none() && slot.destination == ZERO && y == 0 => {
                        let length = instruction.immediate(index) as usize;
                        if length < 2 {
                            return Err(invalid("Invalid MME loop length"));
                        }
                        counted_loop = Some(CountedLoop {
                            first: pc + WORDS_PER_INSTRUCTION,
                            last: pc + (length - 1) * WORDS_PER_INSTRUCTION,
                            remaining: x.saturating_sub(1),
                        });
                        0
                    }
                    _ => return Err(invalid("Unsupported MME ALU operation")),
                };
                results[index] = result;
            }
            // Both slots read their operands before either destination is
            // written. A macro can emit the old address and replace it with
            // the word count in the same instruction.
            for (slot, result) in alu.into_iter().zip(results) {
                match slot.destination {
                    0..ZERO => registers[slot.destination] = Some(result),
                    ZERO => {}
                    _ => return Err(invalid("Unsupported MME destination register")),
                }
            }

            let output_value = |selector| match selector {
                1 | 2 => Ok(results[selector as usize - 1]),
                3 | 4 => Ok(params[selector as usize - 3]),
                5 | 6 => Ok(u32::from(instruction.immediate(selector as usize - 5))),
                8 | 9 => Ok(u32::from(instruction.immediate(selector as usize - 8)) >> 12),
                10 => Ok(instruction.immediate_pair()),
                _ => Err(invalid("Unsupported MME output selector")),
            };
            for [select_method, select_data] in output {
                if select_method != 0 {
                    let value = output_value(select_method)?;
                    output_method = Some(((value & 0xfff) * 4, ((value >> 12) & 0xf) * 4));
                }
                if select_data != 0 {
                    let (method, stride) = output_method
                        .as_mut()
                        .ok_or_else(|| invalid("MME output has no destination method"))?;
                    if *method >= CALL {
                        return Err(invalid(
                            "MME output method is outside the compute register range",
                        ));
                    }
                    if fifo_load && select_data == 3 {
                        let Fifo::Ready(read, consumed) = &mut fifo else {
                            return Err(invalid("MME FIFO load before barrier"));
                        };
                        if *method != 0x01b4 || *consumed >= read.words {
                            return Err(invalid("Invalid MME FIFO output"));
                        }
                        *consumed += 1;
                    } else if matches!(*method, 0x0550 | 0x0554 | 0x0560) {
                        fifo.issue(*method, output_value(select_data)?)?;
                    } else if matches!(fifo, Fifo::Idle) {
                        emit(*method, output_value(select_data)?)?;
                    } else {
                        return Err(invalid("Unsupported method during MME FIFO read"));
                    }
                    *method += *stride;
                }
            }

            if end {
                if parameters.next().is_some() {
                    return Err(invalid("Unused MME arguments"));
                }
                return fifo.finish();
            }
            end = instruction.field(0, 1) != 0;
            let previous = pc;
            pc += WORDS_PER_INSTRUCTION;
            if let Some(active) = &mut counted_loop {
                if previous == active.last {
                    if active.remaining == 0 {
                        counted_loop = None;
                    } else {
                        active.remaining -= 1;
                        pc = active.first;
                    }
                }
            }
        }
        Err(invalid("MME pushbuffer execution limit exceeded"))
    }

    fn instruction(&self, pc: usize) -> io::Result<Instruction> {
        let words = self
            .words
            .get(pc..pc + WORDS_PER_INSTRUCTION)
            .filter(|_| self.written_words >> pc & 7 == 7)
            .ok_or_else(|| invalid("MME instruction was not uploaded"))?;
        let bits =
            (u128::from(words[0]) << 64) | (u128::from(words[1]) << 32) | u128::from(words[2]);
        Ok(Instruction(bits))
    }
}

struct CountedLoop {
    first: usize,
    last: usize,
    remaining: u32,
}

struct Instruction(u128);

impl Instruction {
    // TU104 and later MME use two ALU slots and two method output slots.
    // See Mesa's src/nouveau/mme/mme_tu104.c for the 96-bit instruction layout.
    fn field(&self, offset: u32, width: u32) -> u32 {
        ((self.0 >> offset) as u32) & ((1 << width) - 1)
    }

    fn immediate(&self, slot: usize) -> u16 {
        self.field(30 + 36 * slot as u32, 16) as u16
    }

    fn immediate_pair(&self) -> u32 {
        (u32::from(self.immediate(0)) << 16) | u32::from(self.immediate(1))
    }

    fn alu(&self, slot: u32) -> Alu {
        let offset = 10 + 36 * slot;
        Alu {
            op: self.field(offset, 5),
            destination: self.field(offset + 5, 5) as usize,
            sources: [
                self.field(offset + 10, 5) as usize,
                self.field(offset + 15, 5) as usize,
            ],
        }
    }

    fn output(&self, slot: u32) -> [u32; 2] {
        let offset = 82 + 7 * slot;
        [self.field(offset, 3), self.field(offset + 3, 4)]
    }
}

struct Alu {
    op: u32,
    destination: usize,
    sources: [usize; 2],
}
