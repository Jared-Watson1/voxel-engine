//! Shared vocabulary of the hydrology of M4.6 (D51 to D53, D56 to D58): the types the atlas, the
//! river function, the corridor water and the ground materials exchange. Data only; the stages
//! that fill and read them live in `atlas`, `rivers` and `planet`.

/// The character of a river reach, from its slope and discharge (D53; a reduction of Rosgen
/// 1994). The class selects the centreline, the cross section, the bed material and the surface
/// treatment. The numeric value is stable: it is stored per vertex and read by shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ReachClass {
    /// Slope over the cascade threshold (4 % by default): straight, narrow and deep, rock sills
    /// with pools between, white water.
    Cascade = 0,
    /// Between the riffle and cascade thresholds (2 to 4 %): low sinuosity over cobbles.
    RifflePool = 1,
    /// Under the riffle threshold: meanders with an asymmetric section, point bars and a
    /// floodplain.
    Meandering = 2,
    /// Slope over `0.0125 Q^-0.44` (Q in m^3/s, Leopold and Wolman 1957) on a gravel bed:
    /// several shallow channels over a wide gravel plain.
    Braided = 3,
    /// A step in the water surface at a hardness contrast, with a plunge pool below.
    Waterfall = 4,
}

impl ReachClass {
    /// Every class in the order of its numeric value.
    pub const ALL: [ReachClass; 5] = [
        ReachClass::Cascade,
        ReachClass::RifflePool,
        ReachClass::Meandering,
        ReachClass::Braided,
        ReachClass::Waterfall,
    ];

    /// The class of a stored value; values past the last class read as [`ReachClass::Waterfall`].
    pub fn from_index(index: u8) -> Self {
        Self::ALL[usize::from(index).min(Self::ALL.len() - 1)]
    }
}

/// The river function of D52 at one point of a reach: `river(s, n)` for the distance `s` along
/// the centreline and `n` across it. The carve is `surface_m - depth_m`; the water, the bed
/// materials, the foam and the wet bank read the same value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiverSample {
    /// Water surface height `z_w(s)` in metres relative to the sea level: monotone downstream
    /// and independent of `n`.
    pub surface_m: f64,
    /// Depth of the bed under the water surface in metres; zero or negative on the banks, where
    /// the ground stands above the water.
    pub depth_m: f64,
    /// Depth averaged speed along the centreline tangent in metres per second, zero outside the
    /// water.
    pub speed_m_s: f64,
    /// Distance across the centreline in metres, positive to the left looking downstream.
    pub across_m: f64,
    /// The character of the reach.
    pub class: ReachClass,
}

/// The setting of a lake (D56).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LakeType {
    /// A depression filled to its spill height by its inflow.
    FloodBasin = 0,
    /// A terminal lake below its spill height in a dry basin.
    Terminal = 1,
    /// A basin whose water balance leaves no standing water: a salt flat.
    Playa = 2,
    /// A tarn in a glaciated valley head (D62).
    Tarn = 3,
    /// A finger lake in an overdeepened glacial valley (D62).
    Finger = 4,
}

/// One row of the atlas lake table (D51).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LakeRecord {
    /// Water surface level in metres relative to the sea level.
    pub level_m: f32,
    /// Surface area in square metres.
    pub area_m2: f32,
    /// Atlas vertex where the lake spills, `u32::MAX` for a lake without an outlet.
    pub outlet_vertex: u32,
    /// Inflow from the catchment in cubic metres per second.
    pub inflow_m3_s: f32,
    /// Catchment area in square metres, the lake's own surface included.
    pub catchment_m2: f32,
    /// The setting.
    pub kind: LakeType,
}

/// Optical parameters of one water body (D57), in linear RGB: Beer-Lambert absorption per metre
/// of path and the albedo of the light scattered back by what the water carries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterOptics {
    /// Absorption coefficient per metre. Clear water after Pope and Fry 1997 is about
    /// (0.34, 0.06, 0.01).
    pub absorption_per_m: [f32; 3],
    /// Albedo of the back scattered light at depth: sediment, glacial flour, tannin, algae.
    pub scattering: [f32; 3],
    /// Scattering coefficient per metre: how quickly the back scattered colour replaces the bed.
    pub turbidity_per_m: f32,
}

impl WaterOptics {
    /// Clear water: Pope and Fry's absorption and a faint blue back scatter.
    pub const CLEAR: WaterOptics = WaterOptics {
        absorption_per_m: [0.34, 0.06, 0.01],
        scattering: [0.01, 0.05, 0.09],
        turbidity_per_m: 0.02,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_class_values_round_trip_and_saturate() {
        for (index, class) in ReachClass::ALL.iter().enumerate() {
            assert_eq!(*class as usize, index);
            assert_eq!(ReachClass::from_index(index as u8), *class);
        }
        assert_eq!(ReachClass::from_index(200), ReachClass::Waterfall);
    }
}
