//! The atlas cache file and key (D31). Owned by M3 workstream A2.
//!
//! Layout, all integers and floats little endian:
//!
//! | offset | field |
//! |---|---|
//! | 0 | magic `VXATLAS1` (8 bytes) |
//! | 8 | `ATLAS_VERSION` (u32) |
//! | 12 | flags (u32, zero) |
//! | 16 | the [`AtlasKey`] (u64) |
//! | 24 | cells per face (u32) |
//! | 28 | elevation mip count, mip 0 included (u32) |
//! | 32 | radius in metres (f64) |
//! | 40 | lake count (u64) |
//! | 48 | channel count (u32) |
//! | 52 | reserved (u32, zero) |
//! | 56 | the channel table: per channel `id` (u32), `elem_size` (u32), `offset` (u64, from the start of the file), `count` (u64, elements) |
//!
//! The channel arrays follow in table order, each starting at the next multiple of 8 bytes
//! (zero padded), and a trailer holds a 64 bit checksum of every byte before it. Readers need
//! no seeking: the table offsets must run in order without gaps beyond the padding.

use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bytemuck::Pod;
use glam::DVec3;
use vx_core::PlanetParams;

use crate::seed::splitmix64;

use super::pyramid::{BoundsLevel, BoundsPyramid, FaceGrids};
use super::{
    ATLAS_VERSION, AtlasKey, AtlasProgress, AtlasReport, AtlasStage, HydroData, PlanetAtlas, River,
    RiverPoint, RiverSegment,
};
use crate::hydro::{LakeRecord, LakeType, WaterMix};

const _: () = assert!(
    cfg!(target_endian = "little"),
    "atlas files are little endian and written straight from memory"
);

const MAGIC: [u8; 8] = *b"VXATLAS1";
const HEADER_BYTES: usize = 56;
const ENTRY_BYTES: usize = 24;
const MAX_ENTRIES: u32 = 1024;
const MAX_MIPS: u32 = 32;
const MIN_CELLS: u32 = 2;
const MAX_CELLS: u32 = 8192;

const ID_ELEVATION: u32 = 1;
const ID_WATER_LEVEL: u32 = 2;
const ID_ROUGHNESS: u32 = 3;
const ID_HARDNESS: u32 = 4;
const ID_TEMPERATURE: u32 = 5;
const ID_MOISTURE: u32 = 6;
const ID_COAST_DISTANCE: u32 = 7;
const ID_BIOME: u32 = 8;
const ID_MIP_BASE: u32 = 16;
const ID_BOUNDS_BASE: u32 = 64;
const ID_RIVER_OFFSETS: u32 = 128;
const ID_RIVER_DIRS: u32 = 129;
const ID_RIVER_LEVELS: u32 = 130;
const ID_RIVER_WIDTHS: u32 = 131;
const ID_RIVER_DEPTHS: u32 = 132;
const ID_CELL_OFFSETS: u32 = 133;
const ID_CELL_SEGMENTS: u32 = 134;
const ID_WATER_LAYERS: u32 = 135;
const ID_LOG_AREA: u32 = 136;
const ID_FLOW_X: u32 = 137;
const ID_FLOW_Y: u32 = 138;
const ID_FLOW_Z: u32 = 139;
const ID_SLOPE: u32 = 140;
const ID_HAND: u32 = 141;
const ID_PRECIPITATION: u32 = 142;
const ID_DISCHARGE: u32 = 143;
const ID_STRAHLER: u32 = 144;
const ID_LAKE_ID: u32 = 145;
const ID_LAKES: u32 = 146;
const ID_LAKE_DIRS: u32 = 147;
const ID_RIVER_DISCHARGE: u32 = 148;
const ID_RIVER_MIX: u32 = 149;
/// Geology (atlas version 6, D67, D68): byte grids, scalar grids and the record words.
const ID_PROVINCE: u32 = 150;
const ID_PLATE: u32 = 151;
const ID_CONTINENTAL: u32 = 152;
const ID_BOUNDARY_CLASS: u32 = 153;
const ID_BOUNDARY_DISTANCE: u32 = 154;
const ID_UPLIFT: u32 = 155;
const ID_LANDMARK_M: u32 = 156;
const ID_GEOLOGY: u32 = 157;

/// Hashes the seed, the version and the bit patterns of every parameter the atlas reads.
pub(crate) fn cache_key(seed: u64, params: &PlanetParams) -> AtlasKey {
    let mut h = splitmix64(seed ^ (u64::from(ATLAS_VERSION) << 32));
    let mut mix = |v: u64| {
        h = splitmix64(h ^ v);
    };
    let f = |x: f64| x.to_bits();
    mix(f(params.radius_km));
    // The planet's physics enters the relief, the erosion and the uplift (D69).
    mix(f(params.surface_gravity_m_s2));
    mix(f(params.age_gyr));
    mix(f(params.tectonic_activity));
    let a = &params.atlas;
    mix(u64::from(a.cells_per_face));
    mix(u64::from(a.plate_count));
    mix(f(a.ocean_fraction));
    mix(f(a.relief_m));
    mix(f(a.ocean_depth_m));
    mix(u64::from(a.erosion_steps));
    mix(f(a.erosion_strength));
    mix(f(a.river_area_km2));
    mix(f(a.equator_temperature_c));
    mix(f(a.pole_temperature_c));
    mix(f(a.lapse_rate_c_per_km));
    mix(f(a.moisture_range_km));
    mix(f(a.snow_temperature_c));
    mix(f(a.precipitation_m));
    mix(f(a.precipitation_erosion));
    mix(f(a.province_spacing_km));
    mix(f(a.landmark_density));
    mix(f(a.monolith_height_m));
    mix(f(a.arch_span_m));
    mix(f(a.canyon_depth_m));
    mix(f(a.mesa_height_m));
    mix(f(a.volcano_height_m));
    mix(f(a.crater_flux));
    mix(f(a.lake_runoff_share));
    mix(f(a.lake_evaporation));
    mix(f(a.playa_share));
    mix(f(a.lake_ice_temperature_c));
    let t = &params.terrain;
    mix(f(t.relief_noise_m));
    mix(f(t.lake_drop_m));
    mix(f(t.plains_roughness));
    mix(f(t.detail_amplitude_m));
    mix(f(t.river_width_coeff));
    mix(f(t.river_width_cap_m));
    mix(f(t.river_depth_coeff));
    mix(f(t.river_depth_cap_m));
    mix(f(t.valley_width_factor));
    AtlasKey(h)
}

/// A 64 bit checksum over a byte stream, eight bytes at a time.
struct Checksum {
    state: u64,
    pending: [u8; 8],
    pending_len: usize,
    total: u64,
}

impl Checksum {
    fn new() -> Self {
        Self {
            state: 0x6A09_E667_F3BC_C909,
            pending: [0; 8],
            pending_len: 0,
            total: 0,
        }
    }

    #[inline(always)]
    fn mix(&mut self, word: u64) {
        self.state = (self.state ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.state ^= self.state >> 29;
    }

    fn update(&mut self, mut bytes: &[u8]) {
        self.total += bytes.len() as u64;
        if self.pending_len > 0 {
            let take = (8 - self.pending_len).min(bytes.len());
            self.pending[self.pending_len..self.pending_len + take].copy_from_slice(&bytes[..take]);
            self.pending_len += take;
            bytes = &bytes[take..];
            if self.pending_len < 8 {
                return;
            }
            self.mix(u64::from_le_bytes(self.pending));
            self.pending_len = 0;
        }
        let mut words = bytes.chunks_exact(8);
        for w in &mut words {
            self.mix(u64::from_le_bytes([
                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
            ]));
        }
        let rest = words.remainder();
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_len = rest.len();
    }

    fn finish(mut self) -> u64 {
        let mut last = [0u8; 8];
        last[..self.pending_len].copy_from_slice(&self.pending[..self.pending_len]);
        self.mix(u64::from_le_bytes(last));
        splitmix64(self.state ^ self.total)
    }
}

struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    sum: Checksum,
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.sum.update(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashingReader<'a, R: Read> {
    inner: &'a mut R,
    sum: Checksum,
}

impl<R: Read> Read for HashingReader<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.sum.update(&buf[..n]);
        Ok(n)
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// One channel of the file: its id, element size and bytes.
struct Blob<'a> {
    id: u32,
    elem_size: u32,
    count: u64,
    bytes: std::borrow::Cow<'a, [u8]>,
}

fn blob<T: Pod>(id: u32, data: &[T]) -> Blob<'_> {
    Blob {
        id,
        elem_size: std::mem::size_of::<T>() as u32,
        count: data.len() as u64,
        bytes: std::borrow::Cow::Borrowed(bytemuck::cast_slice(data)),
    }
}

fn owned_blob<T: Pod>(id: u32, data: &[T]) -> Blob<'static> {
    Blob {
        id,
        elem_size: std::mem::size_of::<T>() as u32,
        count: data.len() as u64,
        bytes: std::borrow::Cow::Owned(bytemuck::cast_slice(data).to_vec()),
    }
}

fn pack_mix(m: WaterMix) -> u32 {
    u32::from(m.sediment)
        | u32::from(m.glacial) << 8
        | u32::from(m.tannin) << 16
        | u32::from(m.algae) << 24
}

fn unpack_mix(v: u32) -> WaterMix {
    WaterMix {
        sediment: v as u8,
        glacial: (v >> 8) as u8,
        tannin: (v >> 16) as u8,
        algae: (v >> 24) as u8,
    }
}

fn align8(v: u64) -> u64 {
    v.div_ceil(8) * 8
}

/// Cells per face of every elevation mip, mip 0 first: the chain `FaceGrids::half` produces.
fn mip_cells_chain(cells: u32, mips: u32) -> Vec<u32> {
    let mut out = vec![cells];
    while (out.len() as u32) < mips {
        let last = out[out.len() - 1];
        out.push((last / 2).max(1));
    }
    out
}

/// Cells per face of every bounds pyramid level, level 0 first, down to one cell.
fn bounds_cells_chain(cells: u32) -> Vec<u32> {
    let mut out = vec![cells];
    while out[out.len() - 1] > 1 {
        let last = out[out.len() - 1];
        out.push(last.div_ceil(2));
    }
    out
}

fn grid_len(cells: u32) -> u64 {
    6 * u64::from(cells + 3) * u64::from(cells + 3)
}

pub(crate) fn write_to(atlas: &PlanetAtlas, writer: &mut impl Write) -> io::Result<()> {
    let river_points: usize = atlas.rivers.iter().map(|r| r.points.len()).sum();
    let mut river_offsets: Vec<u32> = Vec::with_capacity(atlas.rivers.len() + 1);
    let mut dirs: Vec<f64> = Vec::with_capacity(3 * river_points);
    let mut levels: Vec<f32> = Vec::with_capacity(river_points);
    let mut widths: Vec<f32> = Vec::with_capacity(river_points);
    let mut depths: Vec<f32> = Vec::with_capacity(river_points);
    let mut river_discharge: Vec<f32> = Vec::with_capacity(river_points);
    river_offsets.push(0);
    for river in &atlas.rivers {
        for p in &river.points {
            dirs.extend_from_slice(&p.dir.to_array());
            levels.push(p.level_m);
            widths.push(p.width_m);
            depths.push(p.depth_m);
            river_discharge.push(p.discharge_m3_s);
        }
        river_offsets.push(levels.len() as u32);
    }
    let segments: Vec<[u32; 2]> = atlas
        .river_cell_segments
        .iter()
        .map(|s| [s.river, s.from])
        .collect();

    let mut blobs: Vec<Blob<'_>> = vec![
        blob(ID_ELEVATION, &atlas.elevation.data),
        blob(ID_WATER_LEVEL, &atlas.water_level.data),
        blob(ID_ROUGHNESS, &atlas.roughness.data),
        blob(ID_HARDNESS, &atlas.hardness.data),
        blob(ID_TEMPERATURE, &atlas.temperature.data),
        blob(ID_MOISTURE, &atlas.moisture.data),
        blob(ID_COAST_DISTANCE, &atlas.coast_distance.data),
        blob(ID_BIOME, &atlas.biome),
    ];
    for (k, mip) in atlas.elevation_mips.iter().enumerate().skip(1) {
        blobs.push(blob(ID_MIP_BASE + k as u32, &mip.data));
    }
    for (k, level) in atlas.bounds.levels.iter().enumerate() {
        blobs.push(blob(ID_BOUNDS_BASE + 2 * k as u32, &level.lo));
        blobs.push(blob(ID_BOUNDS_BASE + 2 * k as u32 + 1, &level.hi));
    }
    blobs.push(owned_blob(ID_RIVER_OFFSETS, &river_offsets));
    blobs.push(owned_blob(ID_RIVER_DIRS, &dirs));
    blobs.push(owned_blob(ID_RIVER_LEVELS, &levels));
    blobs.push(owned_blob(ID_RIVER_WIDTHS, &widths));
    blobs.push(owned_blob(ID_RIVER_DEPTHS, &depths));
    blobs.push(blob(ID_CELL_OFFSETS, &atlas.river_cell_offsets));
    blobs.push(owned_blob(ID_CELL_SEGMENTS, &segments));
    blobs.push(blob(ID_WATER_LAYERS, &atlas.water_level_layers));
    let hy = &atlas.hydro;
    for (id, grid) in [
        (ID_LOG_AREA, &hy.log_area),
        (ID_FLOW_X, &hy.flow_x),
        (ID_FLOW_Y, &hy.flow_y),
        (ID_FLOW_Z, &hy.flow_z),
        (ID_SLOPE, &hy.slope),
        (ID_HAND, &hy.hand),
        (ID_PRECIPITATION, &hy.precipitation),
        (ID_DISCHARGE, &hy.discharge),
    ] {
        blobs.push(blob(id, &grid.data));
    }
    blobs.push(blob(ID_STRAHLER, &hy.strahler));
    blobs.push(blob(ID_LAKE_ID, &hy.lake_id));
    let lake_rows: Vec<[u32; 8]> = hy
        .lakes
        .iter()
        .zip(&hy.lake_mix)
        .map(|(l, m)| {
            [
                l.level_m.to_bits(),
                l.area_m2.to_bits(),
                l.outlet_vertex,
                l.inflow_m3_s.to_bits(),
                l.catchment_m2.to_bits(),
                l.kind as u32,
                pack_mix(*m),
                0,
            ]
        })
        .collect();
    blobs.push(owned_blob(ID_LAKES, &lake_rows));
    let lake_dirs: Vec<f64> = hy
        .lake_outlet_dirs
        .iter()
        .flat_map(|d| d.to_array())
        .collect();
    blobs.push(owned_blob(ID_LAKE_DIRS, &lake_dirs));
    blobs.push(owned_blob(ID_RIVER_DISCHARGE, &river_discharge));
    let river_mix: Vec<u32> = hy.river_mix.iter().map(|m| pack_mix(*m)).collect();
    blobs.push(owned_blob(ID_RIVER_MIX, &river_mix));
    let geo = &atlas.geology;
    blobs.push(blob(ID_PROVINCE, &geo.province));
    blobs.push(blob(ID_PLATE, &geo.tectonics.plate));
    blobs.push(blob(ID_CONTINENTAL, &geo.tectonics.continental));
    blobs.push(blob(ID_BOUNDARY_CLASS, &geo.tectonics.class));
    blobs.push(blob(ID_BOUNDARY_DISTANCE, &geo.tectonics.distance.data));
    blobs.push(blob(ID_UPLIFT, &geo.tectonics.uplift.data));
    blobs.push(blob(ID_LANDMARK_M, &geo.landmark_m.data));
    blobs.push(owned_blob(ID_GEOLOGY, &geo.encode_records()));

    let mut header = Vec::with_capacity(HEADER_BYTES + ENTRY_BYTES * blobs.len());
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&ATLAS_VERSION.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&atlas.key.0.to_le_bytes());
    header.extend_from_slice(&atlas.cells.to_le_bytes());
    header.extend_from_slice(&(atlas.elevation_mips.len() as u32).to_le_bytes());
    header.extend_from_slice(&atlas.radius_m.to_le_bytes());
    header.extend_from_slice(&(atlas.lakes as u64).to_le_bytes());
    header.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    let mut offset = (HEADER_BYTES + ENTRY_BYTES * blobs.len()) as u64;
    let mut offsets = Vec::with_capacity(blobs.len());
    for b in &blobs {
        offset = align8(offset);
        offsets.push(offset);
        header.extend_from_slice(&b.id.to_le_bytes());
        header.extend_from_slice(&b.elem_size.to_le_bytes());
        header.extend_from_slice(&offset.to_le_bytes());
        header.extend_from_slice(&b.count.to_le_bytes());
        offset += b.bytes.len() as u64;
    }

    let mut w = HashingWriter {
        inner: writer,
        sum: Checksum::new(),
    };
    w.write_all(&header)?;
    let mut pos = header.len() as u64;
    for (b, &at) in blobs.iter().zip(&offsets) {
        w.write_all(&[0u8; 8][..(at - pos) as usize])?;
        w.write_all(&b.bytes)?;
        pos = at + b.bytes.len() as u64;
    }
    let HashingWriter { inner, sum } = w;
    inner.write_all(&sum.finish().to_le_bytes())?;
    inner.flush()
}

/// Reads `count` plain values, growing the vector as the data arrives so that a corrupt count
/// cannot allocate more than the file holds.
fn read_pod<T: Pod>(reader: &mut impl Read, count: usize) -> io::Result<Vec<T>> {
    let chunk = (1usize << 18) / std::mem::size_of::<T>().max(1);
    let mut out: Vec<T> = Vec::with_capacity(count.min(1 << 22));
    let mut remaining = count;
    while remaining > 0 {
        let take = remaining.min(chunk);
        let old = out.len();
        out.resize(old + take, T::zeroed());
        reader.read_exact(bytemuck::cast_slice_mut(&mut out[old..]))?;
        remaining -= take;
    }
    Ok(out)
}

/// The element size and exact element count that the layout fixes for channel `id`, or `None`
/// for ids that are unknown. River arrays have data dependent counts (`Some((size, None))`).
fn expected(id: u32, cells: u32, mips: &[u32], bounds: &[u32]) -> Option<(u32, Option<u64>)> {
    let grid = Some(grid_len(cells));
    match id {
        ID_ELEVATION | ID_WATER_LEVEL | ID_ROUGHNESS | ID_HARDNESS | ID_TEMPERATURE
        | ID_MOISTURE | ID_COAST_DISTANCE | ID_LOG_AREA | ID_FLOW_X | ID_FLOW_Y | ID_FLOW_Z
        | ID_SLOPE | ID_HAND | ID_PRECIPITATION | ID_DISCHARGE | ID_LAKE_ID
        | ID_BOUNDARY_DISTANCE | ID_UPLIFT | ID_LANDMARK_M => Some((4, grid)),
        ID_BIOME | ID_STRAHLER | ID_PROVINCE | ID_PLATE | ID_CONTINENTAL | ID_BOUNDARY_CLASS => {
            Some((1, grid))
        }
        ID_GEOLOGY => Some((4, None)),
        ID_LAKES => Some((32, None)),
        ID_LAKE_DIRS => Some((8, None)),
        ID_RIVER_DISCHARGE | ID_RIVER_MIX => Some((4, None)),
        ID_RIVER_OFFSETS | ID_RIVER_LEVELS | ID_RIVER_WIDTHS | ID_RIVER_DEPTHS
        | ID_CELL_OFFSETS => Some((4, None)),
        ID_RIVER_DIRS => Some((8, None)),
        ID_CELL_SEGMENTS => Some((8, None)),
        ID_WATER_LAYERS => Some((4, Some(6 * u64::from(cells + 1) * u64::from(cells + 1)))),
        id if id > ID_MIP_BASE && ((id - ID_MIP_BASE) as usize) < mips.len() => {
            Some((4, Some(grid_len(mips[(id - ID_MIP_BASE) as usize]))))
        }
        id if id >= ID_BOUNDS_BASE && ((id - ID_BOUNDS_BASE) / 2) < bounds.len() as u32 => {
            let c = u64::from(bounds[((id - ID_BOUNDS_BASE) / 2) as usize]);
            Some((4, Some(6 * c * c)))
        }
        _ => None,
    }
}

enum Loaded {
    F32(Vec<f32>),
    F64(Vec<f64>),
    U8(Vec<u8>),
    U32(Vec<u32>),
    Lakes(Vec<[u32; 8]>),
    Pairs(Vec<[u32; 2]>),
}

fn missing(id: u32) -> io::Error {
    invalid(format!("atlas file lacks channel {id}"))
}

pub(crate) fn read_from(reader: &mut impl Read, expected_key: AtlasKey) -> io::Result<PlanetAtlas> {
    let mut r = HashingReader {
        inner: reader,
        sum: Checksum::new(),
    };
    let mut head = [0u8; HEADER_BYTES];
    r.read_exact(&mut head)?;
    if head[..8] != MAGIC {
        return Err(invalid("not an atlas file"));
    }
    let u32_at = |o: usize| u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]);
    let u64_at = |o: usize| {
        u64::from_le_bytes([
            head[o],
            head[o + 1],
            head[o + 2],
            head[o + 3],
            head[o + 4],
            head[o + 5],
            head[o + 6],
            head[o + 7],
        ])
    };
    if u32_at(8) != ATLAS_VERSION {
        return Err(invalid("atlas file of another version"));
    }
    if u32_at(12) != 0 || u32_at(52) != 0 {
        return Err(invalid("atlas file with reserved bits set"));
    }
    let key = AtlasKey(u64_at(16));
    if key != expected_key {
        return Err(invalid("atlas file of another key"));
    }
    let cells = u32_at(24);
    let mip_count = u32_at(28);
    let radius_m = f64::from_bits(u64_at(32));
    let lakes = u64_at(40);
    let entry_count = u32_at(48);
    if !(MIN_CELLS..=MAX_CELLS).contains(&cells)
        || !(1..=MAX_MIPS).contains(&mip_count)
        || entry_count > MAX_ENTRIES
        || !radius_m.is_finite()
        || radius_m <= 0.0
    {
        return Err(invalid("atlas file header out of range"));
    }
    let mips = mip_cells_chain(cells, mip_count);
    let bounds_chain = bounds_cells_chain(cells);

    let mut table = vec![0u8; ENTRY_BYTES * entry_count as usize];
    r.read_exact(&mut table)?;
    let mut loaded: std::collections::BTreeMap<u32, Loaded> = std::collections::BTreeMap::new();
    let mut pos = (HEADER_BYTES + table.len()) as u64;
    for entry in table.chunks_exact(ENTRY_BYTES) {
        let id = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let elem_size = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
        let offset = u64::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11], entry[12], entry[13], entry[14], entry[15],
        ]);
        let count = u64::from_le_bytes([
            entry[16], entry[17], entry[18], entry[19], entry[20], entry[21], entry[22], entry[23],
        ]);
        let Some((size, exact)) = expected(id, cells, &mips, &bounds_chain) else {
            return Err(invalid(format!("atlas file with unknown channel {id}")));
        };
        if elem_size != size || exact.is_some_and(|e| e != count) || offset != align8(pos) {
            return Err(invalid(format!("atlas file channel {id} is malformed")));
        }
        if loaded.contains_key(&id) {
            return Err(invalid(format!("atlas file repeats channel {id}")));
        }
        let mut pad = [0u8; 8];
        r.read_exact(&mut pad[..(offset - pos) as usize])?;
        let count = usize::try_from(count).map_err(|_| invalid("channel too large"))?;
        let data = match (id, size) {
            (ID_CELL_SEGMENTS, _) => Loaded::Pairs(read_pod(&mut r, count)?),
            (ID_RIVER_DIRS | ID_LAKE_DIRS, _) => Loaded::F64(read_pod(&mut r, count)?),
            (ID_LAKES, _) => Loaded::Lakes(read_pod(&mut r, count)?),
            (
                ID_BIOME | ID_STRAHLER | ID_PROVINCE | ID_PLATE | ID_CONTINENTAL
                | ID_BOUNDARY_CLASS,
                _,
            ) => Loaded::U8(read_pod(&mut r, count)?),
            (ID_RIVER_OFFSETS | ID_CELL_OFFSETS | ID_LAKE_ID | ID_RIVER_MIX | ID_GEOLOGY, _) => {
                Loaded::U32(read_pod(&mut r, count)?)
            }
            _ => Loaded::F32(read_pod(&mut r, count)?),
        };
        pos = offset + (count as u64) * u64::from(size);
        loaded.insert(id, data);
    }
    let computed = r.sum.finish();
    let mut tail = [0u8; 8];
    reader.read_exact(&mut tail)?;
    if u64::from_le_bytes(tail) != computed {
        return Err(invalid("atlas file checksum mismatch"));
    }

    let take_f32 =
        |loaded: &mut std::collections::BTreeMap<u32, Loaded>, id: u32| match loaded.remove(&id) {
            Some(Loaded::F32(v)) => Ok(v),
            _ => Err(missing(id)),
        };
    let take_grid = |loaded: &mut std::collections::BTreeMap<u32, Loaded>, id: u32, c: u32| {
        take_f32(loaded, id).map(|data| FaceGrids { cells: c, data })
    };
    let elevation = take_grid(&mut loaded, ID_ELEVATION, cells)?;
    let mut elevation_mips = vec![elevation.clone()];
    for (k, &c) in mips.iter().enumerate().skip(1) {
        elevation_mips.push(take_grid(&mut loaded, ID_MIP_BASE + k as u32, c)?);
    }
    let mut levels = Vec::with_capacity(bounds_chain.len());
    for (k, &c) in bounds_chain.iter().enumerate() {
        levels.push(BoundsLevel {
            cells: c,
            lo: take_f32(&mut loaded, ID_BOUNDS_BASE + 2 * k as u32)?,
            hi: take_f32(&mut loaded, ID_BOUNDS_BASE + 2 * k as u32 + 1)?,
        });
    }
    let Some(Loaded::U8(biome)) = loaded.remove(&ID_BIOME) else {
        return Err(missing(ID_BIOME));
    };
    let Some(Loaded::U32(river_offsets)) = loaded.remove(&ID_RIVER_OFFSETS) else {
        return Err(missing(ID_RIVER_OFFSETS));
    };
    let Some(Loaded::F64(dirs)) = loaded.remove(&ID_RIVER_DIRS) else {
        return Err(missing(ID_RIVER_DIRS));
    };
    let levels_m = take_f32(&mut loaded, ID_RIVER_LEVELS)?;
    let widths_m = take_f32(&mut loaded, ID_RIVER_WIDTHS)?;
    let depths_m = take_f32(&mut loaded, ID_RIVER_DEPTHS)?;
    let discharges = take_f32(&mut loaded, ID_RIVER_DISCHARGE)?;
    let Some(Loaded::U32(cell_offsets)) = loaded.remove(&ID_CELL_OFFSETS) else {
        return Err(missing(ID_CELL_OFFSETS));
    };
    let Some(Loaded::Pairs(pairs)) = loaded.remove(&ID_CELL_SEGMENTS) else {
        return Err(missing(ID_CELL_SEGMENTS));
    };

    let points = levels_m.len();
    if river_offsets.first() != Some(&0)
        || river_offsets.windows(2).any(|w| w[0] > w[1])
        || river_offsets.last().copied().map(|v| v as usize) != Some(points)
        || dirs.len() != 3 * points
        || widths_m.len() != points
        || depths_m.len() != points
        || discharges.len() != points
    {
        return Err(invalid("atlas file with inconsistent rivers"));
    }
    let rivers: Vec<River> = river_offsets
        .windows(2)
        .map(|w| River {
            points: (w[0] as usize..w[1] as usize)
                .map(|k| RiverPoint {
                    dir: DVec3::new(dirs[3 * k], dirs[3 * k + 1], dirs[3 * k + 2]),
                    level_m: levels_m[k],
                    discharge_m3_s: discharges[k],
                    width_m: widths_m[k],
                    depth_m: depths_m[k],
                })
                .collect(),
        })
        .collect();
    let cell_total = 6 * (cells as usize) * (cells as usize);
    let offsets_ok = cell_offsets.is_empty()
        || (cell_offsets.len() == cell_total + 1
            && cell_offsets[0] == 0
            && cell_offsets.windows(2).all(|w| w[0] <= w[1])
            && cell_offsets.last().copied().map(|v| v as usize) == Some(pairs.len()));
    let segments_ok = cell_offsets.is_empty() && pairs.is_empty()
        || (!cell_offsets.is_empty()
            && pairs.iter().all(|&[river, from]| {
                rivers
                    .get(river as usize)
                    .is_some_and(|r| (from as usize) + 1 < r.points.len())
            }));
    if !offsets_ok || !segments_ok {
        return Err(invalid("atlas file with inconsistent river lists"));
    }

    let hydro = read_hydro(&mut loaded, cells, lakes, &river_offsets)?;
    let mut take_u8 = |id: u32| match loaded.remove(&id) {
        Some(Loaded::U8(v)) => Ok(v),
        _ => Err(missing(id)),
    };
    let province = take_u8(ID_PROVINCE)?;
    let plate = take_u8(ID_PLATE)?;
    let continental = take_u8(ID_CONTINENTAL)?;
    let class = take_u8(ID_BOUNDARY_CLASS)?;
    let tectonics = crate::geology::TectonicFields {
        cells,
        plate,
        continental,
        class,
        distance: take_grid(&mut loaded, ID_BOUNDARY_DISTANCE, cells)?,
        uplift: take_grid(&mut loaded, ID_UPLIFT, cells)?,
        hotspots: Vec::new(),
    };
    let landmark_m = take_grid(&mut loaded, ID_LANDMARK_M, cells)?;
    let Some(Loaded::U32(words)) = loaded.remove(&ID_GEOLOGY) else {
        return Err(missing(ID_GEOLOGY));
    };
    let geology =
        crate::geology::Geology::decode(&words, radius_m, tectonics, province, landmark_m)
            .ok_or_else(|| invalid("atlas file with malformed geology"))?;
    Ok(PlanetAtlas {
        geology,
        key,
        radius_m,
        cells,
        hydro,
        water_level: take_grid(&mut loaded, ID_WATER_LEVEL, cells)?,
        roughness: take_grid(&mut loaded, ID_ROUGHNESS, cells)?,
        hardness: take_grid(&mut loaded, ID_HARDNESS, cells)?,
        temperature: take_grid(&mut loaded, ID_TEMPERATURE, cells)?,
        moisture: take_grid(&mut loaded, ID_MOISTURE, cells)?,
        coast_distance: take_grid(&mut loaded, ID_COAST_DISTANCE, cells)?,
        biome,
        elevation,
        elevation_mips,
        bounds: BoundsPyramid { levels },
        rivers,
        river_cell_offsets: cell_offsets,
        river_cell_segments: pairs
            .into_iter()
            .map(|[river, from]| RiverSegment { river, from })
            .collect(),
        lakes: usize::try_from(lakes).map_err(|_| invalid("lake count too large"))?,
        water_level_layers: take_f32(&mut loaded, ID_WATER_LAYERS)?,
    })
}

fn read_hydro(
    loaded: &mut std::collections::BTreeMap<u32, Loaded>,
    cells: u32,
    lake_count: u64,
    river_offsets: &[u32],
) -> io::Result<HydroData> {
    let mut grid = |id: u32| match loaded.remove(&id) {
        Some(Loaded::F32(data)) => Ok(FaceGrids { cells, data }),
        _ => Err(missing(id)),
    };
    let log_area = grid(ID_LOG_AREA)?;
    let flow_x = grid(ID_FLOW_X)?;
    let flow_y = grid(ID_FLOW_Y)?;
    let flow_z = grid(ID_FLOW_Z)?;
    let slope = grid(ID_SLOPE)?;
    let hand = grid(ID_HAND)?;
    let precipitation = grid(ID_PRECIPITATION)?;
    let discharge = grid(ID_DISCHARGE)?;
    let Some(Loaded::U8(strahler)) = loaded.remove(&ID_STRAHLER) else {
        return Err(missing(ID_STRAHLER));
    };
    let Some(Loaded::U32(lake_id)) = loaded.remove(&ID_LAKE_ID) else {
        return Err(missing(ID_LAKE_ID));
    };
    let Some(Loaded::Lakes(rows)) = loaded.remove(&ID_LAKES) else {
        return Err(missing(ID_LAKES));
    };
    let Some(Loaded::F64(dirs)) = loaded.remove(&ID_LAKE_DIRS) else {
        return Err(missing(ID_LAKE_DIRS));
    };
    let Some(Loaded::U32(river_mix)) = loaded.remove(&ID_RIVER_MIX) else {
        return Err(missing(ID_RIVER_MIX));
    };
    if rows.len() as u64 != lake_count
        || dirs.len() != 3 * rows.len()
        || lake_id
            .iter()
            .any(|&l| l != u32::MAX && l as usize >= rows.len())
        || river_offsets.last().map(|&v| v as usize) != Some(river_mix.len())
    {
        return Err(invalid("atlas file with an inconsistent lake table"));
    }
    let mut lakes = Vec::with_capacity(rows.len());
    let mut lake_mix = Vec::with_capacity(rows.len());
    for row in &rows {
        let kind = u8::try_from(row[5])
            .ok()
            .and_then(LakeType::from_index)
            .ok_or_else(|| invalid("atlas file with an unknown lake type"))?;
        lakes.push(LakeRecord {
            level_m: f32::from_bits(row[0]),
            area_m2: f32::from_bits(row[1]),
            outlet_vertex: row[2],
            inflow_m3_s: f32::from_bits(row[3]),
            catchment_m2: f32::from_bits(row[4]),
            kind,
        });
        lake_mix.push(unpack_mix(row[6]));
    }
    Ok(HydroData {
        log_area,
        flow_x,
        flow_y,
        flow_z,
        slope,
        hand,
        precipitation,
        discharge,
        strahler,
        lake_id,
        lakes,
        lake_outlet_dirs: dirs
            .chunks_exact(3)
            .map(|d| DVec3::new(d[0], d[1], d[2]))
            .collect(),
        lake_mix,
        river_mix: river_mix.into_iter().map(unpack_mix).collect(),
        river_offsets: river_offsets.to_vec(),
    })
}

pub(crate) fn default_cache_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("VX_ATLAS_DIR") {
        return Some(PathBuf::from(dir));
    }
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/voxel-engine/atlas"))
}

/// `<dir>/<key hex>.atlas`.
pub(crate) fn cache_path(dir: &Path, key: AtlasKey) -> PathBuf {
    dir.join(format!("{:016x}.atlas", key.0))
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Writes the atlas to a temporary file next to its final name and renames it into place, so a
/// reader never sees a partial file.
fn store(dir: &Path, atlas: &PlanetAtlas) -> io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = cache_path(dir, atlas.key);
    let tmp = dir.join(format!(
        "{:016x}.{}.{}.tmp",
        atlas.key.0,
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| {
        let mut out = BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
        atlas.write_to(&mut out)?;
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, &path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

pub(crate) fn load_or_build(
    cache_dir: Option<&Path>,
    seed: u64,
    params: &PlanetParams,
    threads: usize,
    progress: &AtlasProgress,
) -> (PlanetAtlas, AtlasReport) {
    let start = Instant::now();
    let key = cache_key(seed, params);
    if let Some(dir) = cache_dir
        && let Ok(file) = std::fs::File::open(cache_path(dir, key))
    {
        let mut reader = BufReader::with_capacity(1 << 20, file);
        if let Ok(atlas) = PlanetAtlas::read_from(&mut reader, key) {
            progress.set(AtlasStage::Done, 100);
            return (
                atlas,
                AtlasReport {
                    cached: true,
                    total_ms: start.elapsed().as_secs_f64() * 1.0e3,
                    stage_ms: Vec::new(),
                },
            );
        }
    }
    let (atlas, built) = PlanetAtlas::build_with_report(seed, params, threads.max(1), progress);
    let total_ms = start.elapsed().as_secs_f64() * 1.0e3;
    if let Some(dir) = cache_dir
        && let Err(error) = store(dir, &atlas)
    {
        // A lost cache costs a rebuild next run, never an error for the caller.
        tracing::warn!("atlas cache write to {} failed: {error}", dir.display());
    }
    (
        atlas,
        AtlasReport {
            cached: false,
            total_ms,
            stage_ms: built.stage_ms,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::AtlasParams;

    fn params(cells: u32) -> PlanetParams {
        PlanetParams {
            atlas: AtlasParams {
                cells_per_face: cells,
                ..AtlasParams::default()
            },
            ..PlanetParams::default()
        }
    }

    fn bytes_of(atlas: &PlanetAtlas) -> Vec<u8> {
        let mut out = Vec::new();
        atlas.write_to(&mut out).unwrap();
        out
    }

    fn unique_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "vx_atlas_test_{name}_{}_{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ))
    }

    #[test]
    fn the_key_follows_the_seed_the_version_and_the_parameters() {
        let p = PlanetParams::default();
        let a = cache_key(1, &p);
        assert_eq!(a, cache_key(1, &p));
        assert_ne!(a, cache_key(2, &p));
        let mut q = p;
        q.atlas.ocean_fraction += 0.01;
        assert_ne!(a, cache_key(1, &q));
        let mut r = p;
        r.atmosphere.mie_asymmetry = 0.5;
        assert_eq!(a, cache_key(1, &r), "the atmosphere is not an atlas input");
    }

    #[test]
    fn cache_key_changes_with_gravity_age_and_activity() {
        let p = PlanetParams::default();
        let a = cache_key(1, &p);
        let edits: [fn(&mut PlanetParams); 3] = [
            |q| q.surface_gravity_m_s2 = 3.7,
            |q| q.age_gyr = 8.0,
            |q| q.tectonic_activity = 1.8,
        ];
        for edit in edits {
            let mut q = p;
            edit(&mut q);
            assert_ne!(a, cache_key(1, &q));
        }
    }

    #[test]
    fn an_atlas_built_on_another_planet_keeps_the_key_of_its_configured_parameters() {
        let mut p = params(64);
        p.surface_gravity_m_s2 = 3.7;
        p.age_gyr = 8.0;
        p.atlas.erosion_steps = 8;
        let built = PlanetAtlas::build(5, &p, 2, &AtlasProgress::default());
        assert_eq!(built.key(), cache_key(5, &p));
        assert_eq!(PlanetAtlas::placeholder(5, &p).key(), cache_key(5, &p));
    }

    #[test]
    fn a_round_trip_is_byte_identical() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(5, &p);
        let bytes = bytes_of(&atlas);
        let back = PlanetAtlas::read_from(&mut bytes.as_slice(), atlas.key()).unwrap();
        assert!(back == atlas, "the atlas differs after a round trip");
        assert_eq!(bytes_of(&back), bytes);
        assert_eq!(bytes.len() % 8, 0);
    }

    #[test]
    fn rivers_and_their_lists_survive_a_round_trip() {
        let p = params(64);
        let base = PlanetAtlas::placeholder(5, &p);
        let river = River {
            points: (0..8)
                .map(|k| RiverPoint {
                    dir: DVec3::new(1.0, 0.02 * k as f64, -0.1).normalize(),
                    level_m: 50.0 - k as f32,
                    discharge_m3_s: 0.0,
                    width_m: 80.0 + k as f32,
                    depth_m: 4.0,
                })
                .collect(),
        };
        let atlas = super::super::placeholder::finish(
            5,
            &p,
            base.radius_m,
            base.cells,
            base.elevation.clone(),
            base.water_level.clone(),
            base.roughness.clone(),
            base.hardness.clone(),
            base.temperature.clone(),
            base.moisture.clone(),
            base.coast_distance.clone(),
            base.biome.clone(),
            vec![river.clone(), river],
            {
                let mut hydro = HydroData::empty(base.cells);
                hydro.lakes = (0..3)
                    .map(|k| LakeRecord {
                        level_m: 10.0 * k as f32,
                        area_m2: 1.0e6,
                        outlet_vertex: if k == 1 { u32::MAX } else { 7 },
                        inflow_m3_s: 2.5,
                        catchment_m2: 4.0e7,
                        kind: LakeType::FloodBasin,
                    })
                    .collect();
                hydro.lake_outlet_dirs = vec![glam::DVec3::X, glam::DVec3::ZERO, glam::DVec3::Y];
                hydro.lake_mix = vec![
                    WaterMix {
                        sediment: 1,
                        glacial: 2,
                        tannin: 3,
                        algae: 4,
                    };
                    3
                ];
                hydro
            },
        );
        assert!(!atlas.river_cell_segments.is_empty());
        let bytes = bytes_of(&atlas);
        let back = PlanetAtlas::read_from(&mut bytes.as_slice(), atlas.key()).unwrap();
        assert!(back == atlas);
        assert_eq!(back.lakes, 3);
        assert_eq!(bytes_of(&back), bytes);
    }

    #[test]
    fn corrupt_short_and_foreign_files_are_rejected() {
        let p = params(64);
        let atlas = PlanetAtlas::placeholder(5, &p);
        let bytes = bytes_of(&atlas);
        let key = atlas.key();
        assert!(PlanetAtlas::read_from(&mut bytes.as_slice(), key).is_ok());
        // A wrong key.
        let other = AtlasKey(key.0 ^ 1);
        assert!(PlanetAtlas::read_from(&mut bytes.as_slice(), other).is_err());
        // A flipped byte anywhere: the magic, the header, the table, a channel, the padding
        // between channels, the trailer.
        let mut positions: Vec<usize> = vec![0, 9, 17, 25, 33, 41, 49, 60, 100, 300, 4000];
        positions.extend([
            bytes.len() / 2,
            bytes.len() - 20,
            bytes.len() - 9,
            bytes.len() - 1,
        ]);
        for at in positions {
            let mut bad = bytes.clone();
            bad[at] ^= 0x10;
            assert!(
                PlanetAtlas::read_from(&mut bad.as_slice(), key).is_err(),
                "a flipped byte at {at} was accepted"
            );
        }
        // Short files, including empty and one byte short.
        for len in [
            0,
            7,
            55,
            56,
            200,
            bytes.len() / 3,
            bytes.len() - 8,
            bytes.len() - 1,
        ] {
            assert!(
                PlanetAtlas::read_from(&mut &bytes[..len], key).is_err(),
                "a file cut at {len} was accepted"
            );
        }
        // An absurd channel count cannot allocate the file away.
        let mut bad = bytes.clone();
        bad[48..52].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(PlanetAtlas::read_from(&mut bad.as_slice(), key).is_err());
    }

    #[test]
    fn load_or_build_builds_then_loads_identical_bytes() {
        let p = params(64);
        let dir = unique_dir("cache");
        let progress = AtlasProgress::default();
        let (built, first) = PlanetAtlas::load_or_build(Some(&dir), 11, &p, 2, &progress);
        assert!(!first.cached);
        let path = cache_path(&dir, built.key());
        assert!(path.is_file(), "{path:?}");
        let (loaded, second) = PlanetAtlas::load_or_build(Some(&dir), 11, &p, 2, &progress);
        assert!(second.cached);
        assert!(loaded == built);
        assert_eq!(bytes_of(&loaded), bytes_of(&built));
        assert_eq!(std::fs::read(&path).unwrap(), bytes_of(&built));
        // No temporary file is left behind.
        let names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names.len(), 1, "{names:?}");
        // A corrupt cache file is rebuilt and replaced.
        let mut bad = std::fs::read(&path).unwrap();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xff;
        std::fs::write(&path, &bad).unwrap();
        let (rebuilt, third) = PlanetAtlas::load_or_build(Some(&dir), 11, &p, 2, &progress);
        assert!(!third.cached);
        assert!(rebuilt == built);
        let (_, fourth) = PlanetAtlas::load_or_build(Some(&dir), 11, &p, 2, &progress);
        assert!(fourth.cached);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_or_build_survives_a_missing_or_unwritable_directory() {
        let p = params(64);
        let progress = AtlasProgress::default();
        let (a, report) = PlanetAtlas::load_or_build(None, 2, &p, 1, &progress);
        assert!(!report.cached);
        // A directory below a regular file cannot be created.
        let dir = unique_dir("blocked");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("file");
        std::fs::write(&file, b"x").unwrap();
        let (b, report) = PlanetAtlas::load_or_build(Some(&file.join("sub")), 2, &p, 1, &progress);
        assert!(!report.cached);
        assert!(a == b);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_checksum_does_not_depend_on_how_the_stream_is_cut() {
        let data: Vec<u8> = (0..1000u32).map(|v| (v * 7 + 3) as u8).collect();
        let mut whole = Checksum::new();
        whole.update(&data);
        let mut cut = Checksum::new();
        for piece in data.chunks(13) {
            cut.update(piece);
        }
        assert_eq!(whole.finish(), cut.finish());
        let mut other = data.clone();
        other[999] ^= 1;
        let mut c = Checksum::new();
        c.update(&other);
        let mut d = Checksum::new();
        d.update(&data);
        assert_ne!(c.finish(), d.finish());
    }
}
