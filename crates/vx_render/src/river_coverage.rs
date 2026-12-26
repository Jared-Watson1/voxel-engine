//! River coverage (M4.8 W): the lighting pass counts the pixels on a grid of one in
//! [`COVERAGE_STRIDE`] squared whose water hit is a river corridor (`river_coverage` in
//! `water.wgsl`), and the count is read back a few frames later through a ring of mapped
//! buffers. A frame that finds every buffer in flight is not sampled, so the samples carry the
//! renderer's frame number: the engine compares the counts of consecutive frames to find frames
//! on which river water left the view (`river_missing_frames` in the BENCH line).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Pixel stride of the counted grid in x and y; the WGSL constant `COVERAGE_STRIDE` matches.
pub const COVERAGE_STRIDE: u32 = 4;

/// Readback buffers in flight; a frame finding none idle is not sampled.
const SLOTS: usize = 4;
/// Samples kept for the caller; older ones are dropped when it does not take them.
const KEPT: usize = 256;

const MAP_IDLE: u8 = 0;
const MAP_PENDING: u8 = 1;
const MAP_OK: u8 = 2;
const MAP_FAILED: u8 = 3;

/// One frame's count of river pixels on the counted grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiverCoverageSample {
    /// The renderer's frame number the count belongs to (frames encoded, counted from 1).
    /// Consecutive samples may be more than one frame apart: a frame finding no idle readback
    /// buffer is not sampled.
    pub frame: u64,
    /// Counted pixels on the grid whose water is a river corridor.
    pub river_samples: u32,
    /// Pixels on the counted grid this frame.
    pub grid_samples: u32,
}

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    frame: u64,
    grid: u32,
}

pub(crate) struct RiverCoverage {
    counter: wgpu::Buffer,
    slots: Vec<Slot>,
    copied: Option<usize>,
    frame: u64,
    samples: VecDeque<RiverCoverageSample>,
}

impl RiverCoverage {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        let counter = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("river coverage"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let slots = (0..SLOTS)
            .map(|_| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("river coverage readback"),
                    size: 4,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                state: Arc::new(AtomicU8::new(MAP_IDLE)),
                frame: 0,
                grid: 0,
            })
            .collect();
        Self {
            counter,
            slots,
            copied: None,
            frame: 0,
            samples: VecDeque::new(),
        }
    }

    /// The counter the lighting pass adds to (group 3, binding 15).
    pub(crate) fn counter(&self) -> &wgpu::Buffer {
        &self.counter
    }

    /// Zeroes the counter before the lighting pass of the renderer's frame `frame`.
    pub(crate) fn encode_clear(&mut self, encoder: &mut wgpu::CommandEncoder, frame: u64) {
        self.frame = frame;
        encoder.clear_buffer(&self.counter, 0, None);
    }

    /// Copies the count after the lighting pass into an idle readback buffer, if one is.
    pub(crate) fn encode_readback(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        width: u32,
        height: u32,
    ) {
        let Some(i) = self
            .slots
            .iter()
            .position(|s| s.state.load(Ordering::Acquire) == MAP_IDLE)
        else {
            return;
        };
        encoder.copy_buffer_to_buffer(&self.counter, 0, &self.slots[i].buffer, 0, 4);
        let slot = &mut self.slots[i];
        slot.frame = self.frame;
        slot.grid = width.div_ceil(COVERAGE_STRIDE) * height.div_ceil(COVERAGE_STRIDE);
        slot.state.store(MAP_PENDING, Ordering::Release);
        self.copied = Some(i);
    }

    pub(crate) fn after_submit(&mut self) {
        let Some(i) = self.copied.take() else {
            return;
        };
        let flag = self.slots[i].state.clone();
        self.slots[i]
            .buffer
            .map_async(wgpu::MapMode::Read, .., move |result| {
                flag.store(
                    if result.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
    }

    /// Collects the counts that have landed, in frame order.
    pub(crate) fn poll(&mut self, device: &wgpu::Device) {
        if self
            .slots
            .iter()
            .any(|s| s.state.load(Ordering::Acquire) == MAP_PENDING)
        {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let mut landed = Vec::new();
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                MAP_OK => {
                    if let Ok(view) = slot.buffer.get_mapped_range(..) {
                        let count = u32::from_le_bytes([view[0], view[1], view[2], view[3]]);
                        landed.push(RiverCoverageSample {
                            frame: slot.frame,
                            river_samples: count,
                            grid_samples: slot.grid,
                        });
                    }
                    slot.buffer.unmap();
                    slot.state.store(MAP_IDLE, Ordering::Release);
                }
                MAP_FAILED => {
                    tracing::warn!("river coverage readback failed to map");
                    slot.state.store(MAP_IDLE, Ordering::Release);
                }
                _ => {}
            }
        }
        landed.sort_by_key(|s| s.frame);
        self.samples.extend(landed);
        while self.samples.len() > KEPT {
            self.samples.pop_front();
        }
    }

    /// The counts landed since the last call, oldest first.
    pub(crate) fn take(&mut self) -> Vec<RiverCoverageSample> {
        self.samples.drain(..).collect()
    }
}
