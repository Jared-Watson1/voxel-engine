//! River centrelines and surface strips (D32, D33).
//!
//! A river segment's centreline is the Catmull-Rom spline through the river's points (the end
//! points reflected at the source and the mouth), normalised onto the unit sphere and sampled at
//! up to `MAX_PIECES` points per segment, so the chord between two samples departs from the
//! spline by about an eighth of the river's width at most. The planet sampler carves the channel
//! around that polyline and [`river_tiles`] lays the water strip along the same polyline, at the
//! same level and width, so the strip sits inside the channel by construction.
//!
//! Level, width and depth vary linearly along a segment in the spline parameter, between the
//! values of its two points; levels are non increasing downstream (D31), so the strips are too.

use glam::DVec3;
use vx_core::PlanetParams;

use crate::atlas::{PlanetAtlas, RiverPoint, grid_u, locate, node_direction};

/// Most pieces of one segment's centreline. Sixteen pieces keep the chord within a metre of the
/// spline for the sharpest turn of a 1.84 km atlas cell (the default) at the 60 m reference width.
pub(crate) const MAX_PIECES: usize = 16;

/// Largest departure of the centreline's chords from the spline, as a share of the river's
/// narrower end width.
const CHORD_TOLERANCE_SHARE: f64 = 0.125;

/// A segment's centreline: `pieces + 1` unit directions from the segment's first point to its
/// second, with the level, width and depth at both ends.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Centreline {
    pub(crate) dirs: [DVec3; MAX_PIECES + 1],
    pub(crate) pieces: usize,
    pub(crate) level_m: [f64; 2],
    pub(crate) width_m: [f64; 2],
    pub(crate) depth_m: [f64; 2],
}

impl Centreline {
    /// Level, width and depth at spline parameter `u` (0 at the first point, 1 at the second).
    #[inline(always)]
    pub(crate) fn profile_at(&self, u: f64) -> (f64, f64, f64) {
        let lerp = |v: [f64; 2]| v[0] + (v[1] - v[0]) * u;
        (lerp(self.level_m), lerp(self.width_m), lerp(self.depth_m))
    }
}

/// The four Catmull-Rom control directions of the segment from `points[from]`: its neighbours,
/// or the end points reflected where the river starts or ends.
pub(crate) fn controls(points: &[RiverPoint], from: usize) -> [DVec3; 4] {
    let p1 = points[from].dir;
    let p2 = points[from + 1].dir;
    let p0 = if from > 0 {
        points[from - 1].dir
    } else {
        2.0 * p1 - p2
    };
    let p3 = if from + 2 < points.len() {
        points[from + 2].dir
    } else {
        2.0 * p2 - p1
    };
    [p0, p1, p2, p3]
}

/// The uniform Catmull-Rom spline through `c` at `u` in 0 to 1, normalised.
#[inline(always)]
fn spline(c: &[DVec3; 4], u: f64) -> DVec3 {
    let u2 = u * u;
    let u3 = u2 * u;
    let w0 = 0.5 * (-u3 + 2.0 * u2 - u);
    let w1 = 0.5 * (3.0 * u3 - 5.0 * u2 + 2.0);
    let w2 = 0.5 * (-3.0 * u3 + 4.0 * u2 + u);
    let w3 = 0.5 * (u3 - u2);
    let p = c[0] * w0 + c[1] * w1 + c[2] * w2 + c[3] * w3;
    let len_sq = p.length_squared();
    if len_sq > 0.0 {
        p * (1.0 / len_sq.sqrt())
    } else {
        c[1]
    }
}

/// Distance from `p` to the line through `a` and `b` (any units, the inputs' own).
fn distance_to_line(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    let ap = p - a;
    if len_sq == 0.0 {
        return ap.length();
    }
    (ap - ab * (ap.dot(ab) / len_sq)).length()
}

/// The centreline of the segment from `points[from]` to `points[from + 1]` on a planet of
/// `radius_m`. Pure in its inputs, so the sampler and the strips agree bit for bit.
pub(crate) fn centreline(points: &[RiverPoint], from: usize, radius_m: f64) -> Centreline {
    let c = controls(points, from);
    let (a, b) = (points[from], points[from + 1]);
    let sag = [0.25, 0.5, 0.75]
        .into_iter()
        .map(|u| distance_to_line(spline(&c, u), c[1], c[2]))
        .fold(0.0f64, f64::max)
        * radius_m;
    let width_m = f64::from(a.width_m.min(b.width_m)).max(1e-3);
    // A chord's sagitta falls with the square of the piece count.
    let pieces = (sag / (CHORD_TOLERANCE_SHARE * width_m))
        .sqrt()
        .ceil()
        .clamp(1.0, MAX_PIECES as f64) as usize;
    let mut dirs = [c[1]; MAX_PIECES + 1];
    for (k, d) in dirs.iter_mut().enumerate().take(pieces + 1).skip(1) {
        *d = if k == pieces {
            c[2]
        } else {
            spline(&c, k as f64 / pieces as f64)
        };
    }
    Centreline {
        dirs,
        pieces,
        level_m: [f64::from(a.level_m), f64::from(b.level_m)],
        width_m: [f64::from(a.width_m), f64::from(b.width_m)],
        depth_m: [f64::from(a.depth_m), f64::from(b.depth_m)],
    }
}

/// A vertex of a river strip: position relative to the tile origin in body fixed axes, and the
/// unit downstream direction in the tile's tangent plane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverVertex {
    /// Metres from the tile origin in body fixed axes.
    pub position_m: [f32; 3],
    /// Downstream direction along the tile's east and north axes ([`RiverTile::axes`]).
    pub flow: [f32; 2],
}

/// The strips of one region of the planet, with every vertex within `radius_m` of `origin_m`.
#[derive(Debug, Clone, PartialEq)]
pub struct RiverTile {
    /// The tile centre's direction times the planet radius, body fixed metres.
    pub origin_m: DVec3,
    /// Bound on the distance in metres from `origin_m` to every vertex.
    pub radius_m: f64,
    /// Strip vertices, indexed by `indices`.
    pub vertices: Vec<RiverVertex>,
    /// Two counter clockwise triangles (seen from above) per strip piece.
    pub indices: Vec<u32>,
}

impl RiverTile {
    /// The tangent axes the vertex flow refers to: east `normalize(+Y x up)` (towards -Z on the
    /// prime meridian, -Z at the poles) and north `up x east`, `up` the origin's direction.
    pub fn axes(&self) -> (DVec3, DVec3) {
        tangent_axes(self.origin_m.normalize_or(DVec3::Y))
    }
}

fn tangent_axes(up: DVec3) -> (DVec3, DVec3) {
    let east = DVec3::Y.cross(up);
    let east = if east.length_squared() > 1e-18 {
        east.normalize()
    } else {
        DVec3::NEG_Z
    };
    (east, up.cross(east))
}

/// One cross section of a strip: centre direction, unit downstream tangent, half width (radians)
/// and level.
#[derive(Debug, Clone, Copy)]
struct Section {
    dir: DVec3,
    tangent: DVec3,
    half_width_rad: f64,
    level_m: f64,
}

/// A strip piece between two consecutive sections of a river, and the tile it falls into.
struct Piece {
    tile: u64,
    river: u32,
    /// Index of the piece along its river, for joining consecutive pieces in a tile.
    seq: u32,
    from: Section,
    to: Section,
}

/// Builds the strips of every river, grouped into tiles of `cells_per_tile` atlas cells per face
/// edge (a piece belongs to the tile holding its upstream section). Tiles come in face, row,
/// column order; empty tiles are left out. Positions are computed in f64 and stored relative to
/// the tile origin as f32.
pub fn river_tiles(
    atlas: &PlanetAtlas,
    params: &PlanetParams,
    cells_per_tile: u32,
) -> Vec<RiverTile> {
    profiling::scope!("river_tiles");
    let radius_m = params.radius_m();
    let cells = atlas.cells_per_face();
    let per_tile = cells_per_tile.clamp(1, cells);
    let tiles_per_edge = cells.div_ceil(per_tile);
    let tile_of = |dir: DVec3| -> u64 {
        let (face, x, y) = locate(dir);
        let index = |g: f64| {
            let c = (grid_u(g, cells).floor() as i64).clamp(0, i64::from(cells) - 1);
            (c as u64) / u64::from(per_tile)
        };
        (u64::from(face) * u64::from(tiles_per_edge) + index(y)) * u64::from(tiles_per_edge)
            + index(x)
    };

    let mut pieces: Vec<Piece> = Vec::new();
    for (river_index, river) in atlas.rivers().iter().enumerate() {
        let sections = river_sections(&river.points, radius_m);
        for (seq, pair) in sections.windows(2).enumerate() {
            pieces.push(Piece {
                tile: tile_of(pair[0].dir),
                river: river_index as u32,
                seq: seq as u32,
                from: pair[0],
                to: pair[1],
            });
        }
    }
    // Stable: pieces of a tile keep their river and downstream order.
    pieces.sort_by_key(|p| p.tile);

    let mut tiles = Vec::new();
    let mut start = 0;
    while start < pieces.len() {
        let tile = pieces[start].tile;
        let end = start + pieces[start..].partition_point(|p| p.tile == tile);
        tiles.push(build_tile(
            &pieces[start..end],
            tile,
            tiles_per_edge,
            per_tile,
            cells,
            radius_m,
        ));
        start = end;
    }
    tiles
}

/// The sections of a river: every centreline point of every segment, the shared points once,
/// with the tangent from the neighbouring points.
fn river_sections(points: &[RiverPoint], radius_m: f64) -> Vec<Section> {
    let mut centre: Vec<(DVec3, f64, f64)> = Vec::new();
    for from in 0..points.len().saturating_sub(1) {
        let line = centreline(points, from, radius_m);
        let first = if from == 0 { 0 } else { 1 };
        for k in first..=line.pieces {
            let (level, width, _) = line.profile_at(k as f64 / line.pieces as f64);
            centre.push((line.dirs[k], level, width));
        }
    }
    let n = centre.len();
    (0..n)
        .map(|k| {
            let (dir, level_m, width_m) = centre[k];
            let ahead = centre[(k + 1).min(n - 1)].0;
            let behind = centre[k.saturating_sub(1)].0;
            let along = ahead - behind;
            // The downstream direction in the tangent plane at the section.
            let tangent = (along - dir * along.dot(dir)).normalize_or(DVec3::ZERO);
            Section {
                dir,
                tangent,
                half_width_rad: 0.5 * width_m / radius_m,
                level_m,
            }
        })
        .collect()
}

fn build_tile(
    pieces: &[Piece],
    tile: u64,
    tiles_per_edge: u32,
    per_tile: u32,
    cells: u32,
    radius_m: f64,
) -> RiverTile {
    let per_face = u64::from(tiles_per_edge) * u64::from(tiles_per_edge);
    let face = (tile / per_face) as u8;
    let tj = ((tile % per_face) / u64::from(tiles_per_edge)) as u32;
    let ti = (tile % u64::from(tiles_per_edge)) as u32;
    // The centre of the tile's cell range, in nodes of the atlas grid.
    let centre_node = |t: u32| {
        let lo = t * per_tile;
        let hi = (lo + per_tile).min(cells);
        f64::from(lo + hi) * 0.5
    };
    let up = centre_direction(face, cells, centre_node(ti), centre_node(tj));
    let origin_m = up * radius_m;
    let (east, north) = tangent_axes(up);

    let mut vertices: Vec<RiverVertex> = Vec::with_capacity(4 * pieces.len());
    let mut indices: Vec<u32> = Vec::with_capacity(6 * pieces.len());
    let mut radius_sq = 0.0f64;
    let mut push = |s: &Section, vertices: &mut Vec<RiverVertex>| -> u32 {
        let base = vertices.len() as u32;
        let flow = DVec3::new(s.tangent.dot(east), s.tangent.dot(north), 0.0);
        let flow = flow.normalize_or(DVec3::ZERO);
        // Left of the flow seen from above is `up x tangent`.
        let left = s.dir.cross(s.tangent);
        for side in [1.0, -1.0] {
            let dir = (s.dir + left * (side * s.half_width_rad)).normalize();
            let p = dir * (radius_m + s.level_m) - origin_m;
            radius_sq = radius_sq.max(p.length_squared());
            vertices.push(RiverVertex {
                position_m: [p.x as f32, p.y as f32, p.z as f32],
                flow: [flow.x as f32, flow.y as f32],
            });
        }
        base
    };
    let mut last: Option<(u32, u32, u32)> = None;
    for piece in pieces {
        let start = match last {
            Some((river, seq, base)) if river == piece.river && seq + 1 == piece.seq => base,
            _ => push(&piece.from, &mut vertices),
        };
        let end = push(&piece.to, &mut vertices);
        // Sections hold (left, right); left is +side.
        let (l0, r0, l1, r1) = (start, start + 1, end, end + 1);
        indices.extend_from_slice(&[l0, r0, r1, l0, r1, l1]);
        last = Some((piece.river, piece.seq, end));
    }
    // f32 positions round by at most half an ulp of the largest coordinate per axis.
    let radius_m = radius_sq.sqrt() * (1.0 + 1e-6) + 1e-3;
    RiverTile {
        origin_m,
        radius_m,
        vertices,
        indices,
    }
}

/// Unit direction of the point `(u, v)` (in nodes, ghosts excluded) of `face` on a grid of
/// `cells`.
fn centre_direction(face: u8, cells: u32, u: f64, v: f64) -> DVec3 {
    let n = cells as i32;
    let (i, j) = (u.floor() as i32, v.floor() as i32);
    // Between the four nodes around the point, then normalised: the tile origin only has to lie
    // near the tile, not on a node.
    let corner = |di: i32, dj: i32| node_direction(face, n, (i + di).min(n), (j + dj).min(n));
    let (fu, fv) = (u - f64::from(i), v - f64::from(j));
    let d = corner(0, 0) * ((1.0 - fu) * (1.0 - fv))
        + corner(1, 0) * (fu * (1.0 - fv))
        + corner(0, 1) * ((1.0 - fu) * fv)
        + corner(1, 1) * (fu * fv);
    d.normalize()
}
