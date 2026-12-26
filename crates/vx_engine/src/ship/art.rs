//! The voxels of an asset as `tools/asset` writes them from a drawing (D83): `art.vxm`. The writer
//! is `tools/asset_export.js`, and both name the format's version.

use std::ops::RangeInclusive;
use std::path::Path;

use glam::{DQuat, DVec3, UVec3};

use super::build::ShipError;
use super::model::{Paint, PaintKind, PartGrid};

const MAGIC: &[u8] = b"VXMODEL\n";
/// The one that is written. Format 1, without turned parts, and 2, without
/// shells, are read too.
const VERSION: u64 = 3;
/// Cells of all grids together, a shared one counted for each part that has it, so that a broken
/// file cannot ask for all memory.
const MAX_CELLS: u64 = 256_000_000;
/// Edges of a hull cell and of a part's voxel that make sense, in metres.
const CELL_M: RangeInclusive<f64> = 0.02..=1.0;
const VOXEL_M: RangeInclusive<f64> = 0.002..=4.0;
/// Roughness of a drawn colour; a drawing has none.
const ROUGHNESS: f32 = 0.7;

/// A drawing, in cells of its hull counted from the hull's first corner.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Art {
    pub voxel_m: f64,
    /// Where ship space begins.
    pub origin: DVec3,
    pub hull: PartGrid,
    /// 1 for a cell of a room.
    pub inner: Vec<u8>,
    /// Paint of a cell's faces that border a room, coded as the hull's cells.
    pub inside: Vec<u8>,
    pub parts: Vec<ArtPart>,
    pub lamps: Vec<ArtLamp>,
    pub low_lamps: Vec<ArtLamp>,
    pub screens: Vec<ArtScreen>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ArtPart {
    pub name: String,
    /// What it moves with, empty if it stands still.
    pub group: String,
    pub grid: PartGrid,
    /// Edge of its voxels.
    pub voxel: f64,
    /// Its first corner, before the turn.
    pub at: DVec3,
    /// How its group lies: a turn about the hull's first corner, then a shift.
    pub turn: Option<(DQuat, DVec3)>,
    pub solid: bool,
    /// See [`super::model::Part::shell`].
    pub shell: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ArtLamp {
    pub at: DVec3,
    pub colour: DVec3,
    pub strength: f64,
    pub reach: f64,
}

/// Where the drawing shows a picture; the picture itself does not come along.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ArtScreen {
    pub name: String,
    /// Lower left, lower right, upper right, upper left.
    pub corners: [DVec3; 4],
}

/// Reads an `art.vxm`.
pub(crate) fn read(path: &Path) -> Result<Art, ShipError> {
    let fail = |problem: String| ShipError::File {
        path: path.display().to_string(),
        problem,
    };
    let bytes = std::fs::read(path).map_err(|e| fail(e.to_string()))?;
    decode(&bytes).map_err(fail)
}

const CUT: &str = "the file ends too early; build it again with tools/asset build";
const BROKEN: &str = "the file is broken; build it again with tools/asset build";

pub(crate) fn decode(bytes: &[u8]) -> Result<Art, String> {
    let Some(rest) = bytes.strip_prefix(MAGIC) else {
        return Err("this is not a file of tools/asset".into());
    };
    let mut r = Reader { rest, cells: 0 };
    let version = r.uint()?;
    if !(1..=VERSION).contains(&version) {
        return Err(format!(
            "the file has format {version} and this engine reads up to format {VERSION}; build it again \
             with the tools/asset of this version"
        ));
    }
    // The hash of the drawing, for tools/asset alone.
    r.take(32)?;
    let voxel_m = r.positive()?;
    if !CELL_M.contains(&voxel_m) {
        return Err(BROKEN.into());
    }
    let origin = r.point()?;
    let hull = r.grid()?;
    let size = hull.size;
    let inner = r.cells(size, 1)?;
    let inside = r.cells(size, hull.paints.len())?;
    let mut grids = Vec::new();
    for _ in 0..r.uint()? {
        grids.push(r.grid()?);
    }
    let mut parts = Vec::new();
    for _ in 0..r.uint()? {
        let (name, group) = (r.text()?, r.text()?);
        let index = r.uint()? as usize;
        let flags = r.uint()?;
        let (solid, shell) = (flags & 1 != 0, flags & 2 != 0);
        let grid = grids.get(index).ok_or(BROKEN)?;
        let voxel = r.positive()?;
        if !VOXEL_M.contains(&(voxel * voxel_m)) {
            return Err(BROKEN.into());
        }
        r.count(grid.cells.len() as u64)?;
        parts.push(ArtPart {
            name,
            group,
            grid: grid.clone(),
            solid,
            shell,
            voxel,
            at: r.point()?,
            turn: if version > 1 && r.uint()? != 0 {
                Some((r.turn()?, r.point()?))
            } else {
                None
            },
        });
    }
    let lamps = r.lamps()?;
    let low_lamps = r.lamps()?;
    let mut screens = Vec::new();
    for _ in 0..r.uint()? {
        screens.push(ArtScreen {
            name: r.text()?,
            corners: [r.point()?, r.point()?, r.point()?, r.point()?],
        });
    }
    if !r.rest.is_empty() {
        return Err(BROKEN.into());
    }
    Ok(Art {
        voxel_m,
        origin,
        hull,
        inner,
        inside,
        parts,
        lamps,
        low_lamps,
        screens,
    })
}

struct Reader<'a> {
    rest: &'a [u8],
    /// Cells read so far.
    cells: u64,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8], String> {
        let (taken, rest) = self.rest.split_at_checked(count).ok_or(CUT)?;
        self.rest = rest;
        Ok(taken)
    }

    /// Seven bits a byte, the lowest first, the eighth set while more follow.
    fn uint(&mut self) -> Result<u64, String> {
        let mut value = 0;
        for shift in (0..49).step_by(7) {
            let byte = self.take(1)?[0];
            value |= u64::from(byte & 127) << shift;
            if byte < 128 {
                return Ok(value);
            }
        }
        Err(BROKEN.into())
    }

    fn text(&mut self) -> Result<String, String> {
        let length = self.uint()? as usize;
        String::from_utf8(self.take(length)?.to_vec()).map_err(|_| BROKEN.into())
    }

    fn real(&mut self) -> Result<f64, String> {
        let bytes = self.take(8)?.try_into().map_err(|_| BROKEN)?;
        let value = f64::from_le_bytes(bytes);
        if value.is_finite() {
            Ok(value)
        } else {
            Err(BROKEN.into())
        }
    }

    fn positive(&mut self) -> Result<f64, String> {
        let value = self.real()?;
        if value > 0.0 {
            Ok(value)
        } else {
            Err(BROKEN.into())
        }
    }

    fn point(&mut self) -> Result<DVec3, String> {
        Ok(DVec3::new(self.real()?, self.real()?, self.real()?))
    }

    fn turn(&mut self) -> Result<DQuat, String> {
        let turn = DQuat::from_xyzw(self.real()?, self.real()?, self.real()?, self.real()?);
        if turn.is_normalized() {
            Ok(turn)
        } else {
            Err(BROKEN.into())
        }
    }

    fn lamps(&mut self) -> Result<Vec<ArtLamp>, String> {
        let mut lamps = Vec::new();
        for _ in 0..self.uint()? {
            lamps.push(ArtLamp {
                at: self.point()?,
                colour: self.point()?,
                strength: self.real()?,
                reach: self.positive()?,
            });
        }
        Ok(lamps)
    }

    fn grid(&mut self) -> Result<PartGrid, String> {
        let mut size = [0; 3];
        for side in &mut size {
            *side = u32::try_from(self.uint()?).map_err(|_| BROKEN)?;
        }
        let mut paints = Vec::new();
        for _ in 0..self.uint()? {
            let head = self.take(4)?;
            let value = self.real()? as f32;
            let kind = match head[0] {
                0 => PaintKind::Solid {
                    roughness: ROUGHNESS,
                },
                1 => PaintKind::Glass { opacity: value },
                2 => PaintKind::Glow { strength: value },
                3 => PaintKind::Lamp { strength: value },
                _ => return Err(BROKEN.into()),
            };
            let rgb = [head[1], head[2], head[3]];
            paints.push(Paint { rgb, kind });
        }
        let size = UVec3::from_array(size);
        let cells = self.cells(size, paints.len())?;
        Ok(PartGrid {
            size,
            paints,
            cells,
        })
    }

    /// Counts the cells of one more grid, before there is memory for them.
    fn count(&mut self, cells: u64) -> Result<(), String> {
        self.cells = self.cells.saturating_add(cells);
        if cells == 0 || self.cells > MAX_CELLS {
            return Err(BROKEN.into());
        }
        Ok(())
    }

    /// Codes of `n * 4 + kind`: 0 a run of the byte that follows, 1 as the row before, 2 as the
    /// layer before, 3 bytes as they are. No cell is over `max`.
    fn cells(&mut self, size: UVec3, max: usize) -> Result<Vec<u8>, String> {
        let row = u64::from(size.x);
        let count = row
            .checked_mul(u64::from(size.y))
            .and_then(|c| c.checked_mul(u64::from(size.z)))
            .ok_or(BROKEN)?;
        self.count(count)?;
        let count = count as usize;
        let layer = row as usize * size.y as usize;
        let mut cells = Vec::new();
        while cells.len() < count {
            let code = self.uint()?;
            let n = (code / 4) as usize;
            if n == 0 || n > count - cells.len() {
                return Err(BROKEN.into());
            }
            match code % 4 {
                0 => {
                    let value = self.take(1)?[0];
                    cells.resize(cells.len() + n, value);
                }
                3 => cells.extend_from_slice(self.take(n)?),
                kind => {
                    let back = if kind == 1 { row as usize } else { layer };
                    let from = cells.len().checked_sub(back).ok_or(BROKEN)?;
                    // One at a time: the copy may run into what it writes.
                    for i in from..from + n {
                        cells.push(cells[i]);
                    }
                }
            }
        }
        if cells.iter().any(|&c| c as usize > max) {
            return Err(BROKEN.into());
        }
        Ok(cells)
    }
}

#[cfg(test)]
mod tests;
