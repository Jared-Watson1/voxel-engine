//! What a drawing cannot say about an asset (D83): `sheet.ron`, written by hand. It names rooms,
//! parts, pieces, doors and legs instead of counting them. `tools/test_asset/box/sheet.ron` has every
//! field with an explanation, for those who write one.
//!
//! These types are the file; [`super::asset`] turns them into a `ShipModel`.

use std::fmt;

use glam::DVec3;
use ron::extensions::Extensions;
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use vx_physics::{Handling, ShipBox};

/// Reads a sheet; the error names the line.
pub(crate) fn parse(text: &str) -> Result<Sheet, String> {
    ron::Options::default()
        .with_default_extension(Extensions::IMPLICIT_SOME)
        .from_str(text)
        .map_err(|e| {
            let at = e.span.start;
            format!("line {}, column {}: {}", at.line, at.col, e.code)
        })
}

/// The drawing's frame: how its cells lie in ship space.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frame {
    pub voxel_m: f64,
    /// Ship space's origin over the corner of the cell that the drawing calls (0, 0, 0), in cells.
    pub within: DVec3,
}

/// A place in ship space: `(x, y, z)` in metres, or `(vox: (x, y, z))` in hull voxels from the
/// origin, as the drawing's own lamps and cameras count.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Place {
    Metres([f64; 3]),
    Vox([f64; 3]),
}

impl Place {
    pub fn metres(self, frame: Frame) -> DVec3 {
        match self {
            Self::Metres(p) => p.into(),
            Self::Vox(p) => DVec3::from(p) * frame.voxel_m,
        }
    }
}

/// A box: `(cells: (x0, y0, z0, x1, y1, z1))` from cell to cell, both included, as in the drawing's
/// `box`; or its two corners as `(vox: ...)` or `(m: ...)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Span {
    Metres([f64; 6]),
    Vox([f64; 6]),
    Cells([f64; 6]),
}

impl Span {
    pub fn metres(self, frame: Frame) -> ShipBox {
        let (v, scale, last, shift) = match self {
            Self::Metres(v) => (v, 1.0, 0.0, DVec3::ZERO),
            Self::Vox(v) => (v, frame.voxel_m, 0.0, DVec3::ZERO),
            Self::Cells(v) => (v, frame.voxel_m, 1.0, frame.within),
        };
        let (a, b) = (DVec3::new(v[0], v[1], v[2]), DVec3::new(v[3], v[4], v[5]));
        let low = (a.min(b) - shift) * scale;
        let high = (a.max(b) + last - shift) * scale;
        ShipBox {
            centre_m: (low + high) * 0.5,
            half_m: (high - low) * 0.5,
        }
    }
}

#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "lowercase")]
enum Unit {
    M,
    Vox,
    Cells,
}

/// Numbers with a unit: `(1, 2, 3)`, which is metres, or `(vox: (1, 2, 3))`.
struct Measured<const N: usize>;

impl<'de, const N: usize> Visitor<'de> for Measured<N> {
    type Value = (Unit, [f64; N]);

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match N {
            3 => write!(f, "(x, y, z) in metres or (vox: (x, y, z))"),
            _ => write!(
                f,
                "(cells: (x0, y0, z0, x1, y1, z1)), or vox or m in the place of cells"
            ),
        }
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
        let mut out = [0.0; N];
        for (i, v) in out.iter_mut().enumerate() {
            *v = seq
                .next_element()?
                .ok_or_else(|| de::Error::invalid_length(i, &self))?;
        }
        if seq.next_element::<f64>()?.is_some() {
            return Err(de::Error::invalid_length(N + 1, &self));
        }
        usable(&out)?;
        Ok((Unit::M, out))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let unit = map
            .next_key()?
            .ok_or_else(|| de::Error::invalid_length(0, &self))?;
        let (_, out) = map.next_value_seed(Bare::<N>)?;
        if map.next_key::<Unit>()?.is_some() {
            return Err(de::Error::custom("one unit only: m, vox or cells"));
        }
        Ok((unit, out))
    }
}

/// The numbers alone.
struct Bare<const N: usize>;

impl<'de, const N: usize> de::DeserializeSeed<'de> for Bare<N> {
    type Value = (Unit, [f64; N]);

    fn deserialize<D: Deserializer<'de>>(self, d: D) -> Result<Self::Value, D::Error> {
        d.deserialize_tuple(N, Measured::<N>)
    }
}

/// Farthest place of a sheet, in its own unit.
const FAR: f64 = 1e6;

fn usable<E: de::Error>(v: &[f64]) -> Result<(), E> {
    if v.iter().all(|v| v.abs() <= FAR) {
        Ok(())
    } else {
        Err(E::custom("a number is not finite or too far away"))
    }
}

impl<'de> Deserialize<'de> for Place {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match d.deserialize_any(Measured::<3>)? {
            (Unit::M, v) => Ok(Self::Metres(v)),
            (Unit::Vox, v) => Ok(Self::Vox(v)),
            (Unit::Cells, _) => Err(de::Error::custom(
                "a place is a point: use vox, cells is for boxes",
            )),
        }
    }
}

impl<'de> Deserialize<'de> for Span {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(match d.deserialize_any(Measured::<6>)? {
            (Unit::M, v) => Self::Metres(v),
            (Unit::Vox, v) => Self::Vox(v),
            (Unit::Cells, v) => Self::Cells(v),
        })
    }
}

/// A unit direction: one of six words, or `(x, y, z)` of any length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Direction(pub DVec3);

impl<'de> Deserialize<'de> for Direction {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Way;
        impl<'de> Visitor<'de> for Way {
            type Value = Direction;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(
                    f,
                    "\"ahead\", \"astern\", \"port\", \"starboard\", \"up\", \"down\" or (x, y, z)"
                )
            }

            fn visit_str<E: de::Error>(self, word: &str) -> Result<Direction, E> {
                Ok(Direction(match word {
                    "ahead" => DVec3::NEG_Z,
                    "astern" => DVec3::Z,
                    "port" => DVec3::NEG_X,
                    "starboard" => DVec3::X,
                    "up" => DVec3::Y,
                    "down" => DVec3::NEG_Y,
                    _ => return Err(E::invalid_value(de::Unexpected::Str(word), &self)),
                }))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Direction, A::Error> {
                let (_, v) = Measured::<3>.visit_seq(seq)?;
                DVec3::from(v)
                    .try_normalize()
                    .map(Direction)
                    .ok_or_else(|| de::Error::custom("a direction cannot be (0, 0, 0)"))
            }
        }
        d.deserialize_any(Way)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub(crate) struct Sheet {
    pub name: Option<String>,
    pub rooms: Vec<RoomSheet>,
    pub parts: Vec<PartSheet>,
    pub paints: Vec<PaintSheet>,
    pub pieces: Vec<PieceSheet>,
    /// Lamps besides those of the drawing, and whether the drawing's count.
    pub lamps: Vec<LampSheet>,
    pub low_lamps: Vec<LampSheet>,
    pub drawn_lamps: bool,
    pub doors: Vec<DoorSheet>,
    pub docks: Vec<DockSheet>,
    pub seats: Vec<SeatSheet>,
    pub spots: Vec<SpotSheet>,
    pub screens: Vec<ScreenSheet>,
    pub slots: Vec<SlotSheet>,
    pub physics: Option<PhysicsSheet>,
}

impl Default for Sheet {
    fn default() -> Self {
        Self {
            name: None,
            rooms: Vec::new(),
            parts: Vec::new(),
            paints: Vec::new(),
            pieces: Vec::new(),
            lamps: Vec::new(),
            low_lamps: Vec::new(),
            drawn_lamps: true,
            doors: Vec::new(),
            docks: Vec::new(),
            seats: Vec::new(),
            spots: Vec::new(),
            screens: Vec::new(),
            slots: Vec::new(),
            physics: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RoomSheet {
    pub name: String,
    pub space: Span,
}

/// Corrections to the parts of a name or group.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PartSheet {
    pub name: String,
    /// A room's name, or "outside".
    #[serde(default)]
    pub room: Option<String>,
    #[serde(default)]
    pub solid: Option<bool>,
    /// Moves it from where it was drawn.
    #[serde(default)]
    pub shift: Option<Place>,
}

/// Another surface for a colour of the drawing; one of the last four.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PaintSheet {
    /// `#rrggbb`, as in the drawing.
    pub colour: String,
    #[serde(default)]
    pub roughness: Option<f32>,
    #[serde(default)]
    pub opacity: Option<f32>,
    #[serde(default)]
    pub glow: Option<f32>,
    #[serde(default)]
    pub lamp: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PieceSheet {
    pub name: String,
    /// Names or groups of parts, `*` for any letters.
    #[serde(default)]
    pub parts: Vec<String>,
    #[serde(default)]
    pub motions: Vec<(DriveSheet, MotionSheet)>,
    #[serde(default)]
    pub blocks: Vec<Span>,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) enum DriveSheet {
    Door(String),
    LegStowed(String),
    LegPressed(String),
    Swing(String),
    Game(usize),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) enum MotionSheet {
    Slide {
        by: Place,
    },
    Turn {
        pivot: Place,
        axis: Direction,
        from_deg: f64,
        to_deg: f64,
    },
    Show {
        above: f64,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LampSheet {
    pub at: Place,
    pub colour: [f32; 3],
    pub strength: f32,
    pub reach_m: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DoorSheet {
    pub name: String,
    pub way: Span,
    pub out: Direction,
    pub open_s: f64,
    #[serde(default)]
    pub ramp: Option<RampSheet>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RampSheet {
    pub top: Place,
    pub foot: Place,
    pub width_m: f64,
    pub piece: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DockSheet {
    pub name: String,
    /// The door that opens onto it.
    pub door: String,
    pub centre: Place,
    pub outward: Direction,
    pub up: Direction,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SeatSheet {
    pub name: String,
    pub eye: Place,
    pub facing: Direction,
    /// How far the view starts below that, for a seat with instruments.
    #[serde(default)]
    pub down_deg: f64,
    /// Vertical field of view in the seat; without it, that on foot.
    pub view_deg: Option<f64>,
    pub stand: Place,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SpotSheet {
    pub target: Span,
    pub what: SpotTarget,
    pub reach_m: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) enum SpotTarget {
    Door(String),
    Seat(String),
    Game(usize),
}

/// Placed like a screen of the drawing, or by its corners.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ScreenSheet {
    #[serde(default)]
    pub drawn: Option<String>,
    #[serde(default)]
    pub corners: Option<[Place; 4]>,
    pub uv: [f32; 4],
    pub room: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SlotSheet {
    pub name: String,
    pub at: Place,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PhysicsSheet {
    pub dry_mass_kg: f64,
    pub centre_of_mass: Place,
    pub inertia_half: Place,
    pub hull: Vec<Span>,
    #[serde(default)]
    pub thrusters: Vec<ThrusterSheet>,
    #[serde(default)]
    pub legs: Vec<LegSheet>,
    pub air: AirSheet,
    #[serde(default)]
    pub floats: Vec<Span>,
    pub tank: TankSheet,
    pub hold: Place,
    pub handling: Handling,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ThrusterSheet {
    pub name: String,
    pub at: Place,
    pub direction: Direction,
    pub max_n: f64,
    pub response_s: f64,
    #[serde(default)]
    pub swing: Option<SwingSheet>,
    pub main: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SwingSheet {
    pub axis: Direction,
    pub min_deg: f64,
    pub max_deg: f64,
    /// The same for a pilot who steers by looking (D110).
    #[serde(default)]
    pub steered_max_deg: Option<f64>,
    pub rate_deg_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LegSheet {
    pub name: String,
    pub hip: Place,
    pub length_m: f64,
    pub travel_m: f64,
    pub spring_n_m: f64,
    pub damping_n_s_m: f64,
    pub foot_radius_m: f64,
    pub friction: f64,
    pub deploy_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AirSheet {
    pub drag_area_m2: DVec3,
    pub lift_area_m2: f64,
    pub centre: Place,
    pub spin_damping_n_m_s: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TankSheet {
    pub capacity_kg: f64,
    pub centre: Place,
    pub burn_kg_n_s: f64,
    #[serde(default)]
    pub reserve_thrust: f64,
}
