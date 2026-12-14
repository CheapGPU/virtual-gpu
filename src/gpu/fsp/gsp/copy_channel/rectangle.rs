/* SPDX-License-Identifier: MIT */

use std::io;

use crate::dma::DmaMappings;
use crate::gpu::bar2::{Bar2, VirtualDirectory};

use super::{invalid, GMMU_V3_VA_SIZE, MAX_COPY_BYTES_PER_PUSHBUFFER};

const GOB_WIDTH: u64 = 64;
const GOB_HEIGHT: u64 = 8;
const GOB_BYTES: u64 = GOB_WIDTH * GOB_HEIGHT;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BlockLinearRegisters {
    pub(super) block_size: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
    pub(super) layer: u32,
    pub(super) x: u32,
    pub(super) y: u32,
}

impl BlockLinearRegisters {
    pub(super) fn set_origin(&mut self, packed: u32) {
        self.x = packed & 0xffff;
        self.y = packed >> 16;
    }

    pub(super) fn surface(self, base: u64, width: u32, rows: u32) -> io::Result<Surface> {
        // NVIDIA's DMA classes use one-GOB-wide blocks and 64x8-byte GOBs.
        // NVCAB5 additionally selects the sector order with KIND_BPP.
        let height_log2 = (self.block_size >> 4) & 0xf;
        let depth_log2 = (self.block_size >> 8) & 0xf;
        if self.block_size & !0x3_0ff0 != 0x1000 || height_log2 > 5 || depth_log2 > 5 {
            return Err(invalid("Unsupported DMA block size"));
        }
        let sector_order = match self.block_size >> 16 {
            0 => SectorOrder::Color32,
            1 => SectorOrder::Color8,
            2 => SectorOrder::Color16,
            _ => return Err(invalid("Unsupported DMA sector order")),
        };
        if !self
            .x
            .checked_add(width)
            .is_some_and(|end| end <= self.width)
            || !self
                .y
                .checked_add(rows)
                .is_some_and(|end| end <= self.height)
            || self.layer >= self.depth
        {
            return Err(invalid("DMA rectangle exceeds the block-linear surface"));
        }
        let block_height = GOB_HEIGHT << height_log2;
        let block_depth = 1u64 << depth_log2;
        let block_bytes = GOB_WIDTH * block_height * block_depth;
        let block_row_stride = u64::from(self.width).div_ceil(GOB_WIDTH) * block_bytes;
        let depth_group_stride = u64::from(self.height)
            .div_ceil(block_height)
            .checked_mul(block_row_stride)
            .ok_or_else(|| invalid("DMA block-linear surface is too large"))?;
        let layer = u64::from(self.layer);
        let layer_offset = (layer / block_depth)
            .checked_mul(depth_group_stride)
            .and_then(|offset| offset.checked_add(base))
            .ok_or_else(|| invalid("DMA block-linear address overflows"))?;
        // Bound the entire depth group so all block, GOB, and sector offsets
        // within it fit the GPU virtual address space.
        if !layer_offset
            .checked_add(depth_group_stride)
            .is_some_and(|end| end <= GMMU_V3_VA_SIZE)
        {
            return Err(invalid(
                "DMA block-linear surface exceeds the GPU address space",
            ));
        }
        Ok(Surface::BlockLinear(BlockLinear {
            layer_offset: layer_offset + (layer % block_depth) * block_height * GOB_WIDTH,
            x: u64::from(self.x),
            y: u64::from(self.y),
            block_height,
            block_bytes,
            block_row_stride,
            sector_order,
        }))
    }
}

#[derive(Clone, Copy)]
enum SectorOrder {
    Color32,
    Color8,
    Color16,
}

impl SectorOrder {
    fn line_bytes(self) -> u64 {
        match self {
            Self::Color8 => 8,
            Self::Color16 | Self::Color32 => 16,
        }
    }

    fn offset(self, x: u64, y: u64) -> u64 {
        // Within a GOB, the sector order follows Nouveau NIL's color layouts
        // (TuringColor2D, Blackwell8Bit, and Blackwell16Bit).
        match self {
            Self::Color32 => {
                (x / 32) * 256 + (y / 4) * 128 + (x % 32 / 16) * 64 + (y % 4) * 16 + x % 16
            }
            Self::Color8 => (x / 8) * 64 + y * 8 + x % 8,
            Self::Color16 => {
                (x / 32) * 256 + (x % 32 / 16) * 128 + (y / 4) * 64 + (y % 4) * 16 + x % 16
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct BlockLinear {
    layer_offset: u64,
    x: u64,
    y: u64,
    block_height: u64,
    block_bytes: u64,
    block_row_stride: u64,
    sector_order: SectorOrder,
}

impl BlockLinear {
    fn visit(
        self,
        width: u32,
        rows: u32,
        mut visit: impl FnMut(u64, usize) -> io::Result<()>,
    ) -> io::Result<()> {
        let end_x = self.x + u64::from(width);
        let line_bytes = self.sector_order.line_bytes();
        for y in self.y..self.y + u64::from(rows) {
            let row = self.layer_offset
                + (y / self.block_height) * self.block_row_stride
                + (y % self.block_height / GOB_HEIGHT) * GOB_BYTES;
            let mut x = self.x;
            while x < end_x {
                let gob = row + (x / GOB_WIDTH) * self.block_bytes;
                let offset = self.sector_order.offset(x % GOB_WIDTH, y % GOB_HEIGHT);
                let length = (line_bytes - x % line_bytes).min(end_x - x);
                visit(gob + offset, length as usize)?;
                x += length;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) enum Surface {
    Pitched { base: u64, pitch: u32 },
    BlockLinear(BlockLinear),
}

impl Surface {
    fn validate(self, width: u32, rows: u32) -> io::Result<()> {
        match self {
            Self::Pitched { base, pitch } => {
                if rows > 1 && pitch < width {
                    return Err(invalid("DMA line length exceeds pitch"));
                }
                let last_row = u64::from(rows - 1) * u64::from(pitch);
                if !base
                    .checked_add(last_row)
                    .and_then(|address| address.checked_add(u64::from(width)))
                    .is_some_and(|end| end <= GMMU_V3_VA_SIZE)
                {
                    return Err(invalid("DMA rectangle exceeds the GPU address space"));
                }
                Ok(())
            }
            Self::BlockLinear(_) => Ok(()),
        }
    }

    fn visit(
        self,
        width: u32,
        rows: u32,
        mut visit: impl FnMut(u64, usize) -> io::Result<()>,
    ) -> io::Result<()> {
        match self {
            Self::Pitched { base, pitch } if pitch == width => {
                visit(base, width as usize * rows as usize)
            }
            Self::Pitched { base, pitch } => {
                for row in 0..u64::from(rows) {
                    visit(base + row * u64::from(pitch), width as usize)?;
                }
                Ok(())
            }
            Self::BlockLinear(surface) => surface.visit(width, rows, visit),
        }
    }
}

pub(super) struct Rectangle {
    source: Surface,
    destination: Surface,
    width: u32,
    rows: u32,
}

impl Rectangle {
    pub(super) fn new(
        source: Surface,
        destination: Surface,
        width: u32,
        rows: u32,
    ) -> io::Result<Self> {
        if width == 0 || rows == 0 {
            return Err(invalid("Empty DMA rectangle"));
        }
        if u64::from(width) * u64::from(rows) > MAX_COPY_BYTES_PER_PUSHBUFFER as u64 {
            return Err(invalid("DMA copy exceeds the pushbuffer transfer limit"));
        }
        source.validate(width, rows)?;
        destination.validate(width, rows)?;
        Ok(Self {
            source,
            destination,
            width,
            rows,
        })
    }

    pub(super) fn byte_count(&self) -> u64 {
        u64::from(self.width) * u64::from(self.rows)
    }

    pub(super) fn validate(
        &self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        self.source.visit(self.width, self.rows, |address, size| {
            bar2.check_virtual_read(directory, address, size, dma)
        })?;
        self.destination
            .visit(self.width, self.rows, |address, size| {
                bar2.check_virtual_write(directory, address, size, dma)
            })
    }

    pub(super) fn execute(
        &self,
        bar2: &Bar2,
        directory: VirtualDirectory,
        dma: &DmaMappings,
    ) -> io::Result<()> {
        // Snapshot the source before writing so this matches linear DMA when
        // virtual mappings alias, even across different rows.
        let length = self.byte_count() as usize;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(length).map_err(io::Error::other)?;
        bytes.resize(length, 0);
        let mut offset = 0;
        self.source.visit(self.width, self.rows, |address, size| {
            let end = offset + size;
            bar2.read_virtual(directory, address, &mut bytes[offset..end], dma)?;
            offset = end;
            Ok(())
        })?;
        offset = 0;
        self.destination
            .visit(self.width, self.rows, |address, size| {
                let end = offset + size;
                bar2.write_virtual(directory, address, &bytes[offset..end], dma)?;
                offset = end;
                Ok(())
            })
    }
}
