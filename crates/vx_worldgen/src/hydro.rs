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
    /// Distance from the channel's centre over the valley's half width: 0 on the thalweg, rising
    /// towards 1 at the valley edge, past which there is no sample. Bank effects (the wet ground
    /// of D58) fade out with it, so nothing steps where the valley ends.
    pub valley_share: f64,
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
    /// A lake in an impact crater or a caldera.
    Crater = 5,
}

impl LakeType {
    /// Every type in the order of its numeric value.
    pub const ALL: [LakeType; 6] = [
        Self::FloodBasin,
        Self::Terminal,
        Self::Playa,
        Self::Tarn,
        Self::Finger,
        Self::Crater,
    ];

    /// Lower case name for the viewer and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::FloodBasin => "flood basin",
            Self::Terminal => "terminal",
            Self::Playa => "salt flat",
            Self::Tarn => "tarn",
            Self::Finger => "finger",
            Self::Crater => "crater",
        }
    }

    /// The type stored as `index`, `None` for an unknown value.
    pub fn from_index(index: u8) -> Option<Self> {
        Self::ALL.get(usize::from(index)).copied()
    }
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

/// What a water body carries, as weights from 0 to 255 (D57). The atlas derives them from the
/// catchment; [`WaterMix::optics`] blends the named presets continuously from them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WaterMix {
    /// Silt of a large or fast lowland river: turbid brown.
    pub sediment: u8,
    /// Glacial flour of a cold, high catchment: pale turquoise.
    pub glacial: u8,
    /// Tannin of a wet boreal catchment: tea brown.
    pub tannin: u8,
    /// Algae of warm, still water: green.
    pub algae: u8,
}

impl WaterOptics {
    /// Silt laden water. Tuning constant, no source: a Secchi depth near a metre.
    pub const SEDIMENT: WaterOptics = WaterOptics {
        absorption_per_m: [0.90, 0.55, 0.35],
        scattering: [0.30, 0.22, 0.12],
        turbidity_per_m: 0.8,
    };
    /// Glacial flour. Tuning constant, no source.
    pub const GLACIAL: WaterOptics = WaterOptics {
        absorption_per_m: [0.40, 0.08, 0.03],
        scattering: [0.20, 0.50, 0.50],
        turbidity_per_m: 0.5,
    };
    /// Tannin stained water. Tuning constant, no source.
    pub const TANNIN: WaterOptics = WaterOptics {
        absorption_per_m: [0.30, 0.50, 1.10],
        scattering: [0.05, 0.03, 0.01],
        turbidity_per_m: 0.1,
    };
    /// Algae rich water. Tuning constant, no source.
    pub const ALGAE: WaterOptics = WaterOptics {
        absorption_per_m: [0.40, 0.12, 0.25],
        scattering: [0.05, 0.20, 0.04],
        turbidity_per_m: 0.3,
    };
    /// The open sea: clear water with a little plankton. Tuning constant, no source.
    pub const SEA: WaterOptics = WaterOptics {
        absorption_per_m: [0.40, 0.07, 0.015],
        scattering: [0.01, 0.06, 0.12],
        turbidity_per_m: 0.03,
    };
}

impl WaterMix {
    /// The optics of the mix: [`WaterOptics::CLEAR`] moved towards each preset by its weight,
    /// the weights scaled down together when they add to more than 1. Continuous in the weights.
    pub fn optics(self) -> WaterOptics {
        let w = [
            f32::from(self.sediment) / 255.0,
            f32::from(self.glacial) / 255.0,
            f32::from(self.tannin) / 255.0,
            f32::from(self.algae) / 255.0,
        ];
        let sum: f32 = w.iter().sum();
        let norm = if sum > 1.0 { 1.0 / sum } else { 1.0 };
        let presets = [
            WaterOptics::SEDIMENT,
            WaterOptics::GLACIAL,
            WaterOptics::TANNIN,
            WaterOptics::ALGAE,
        ];
        let mut out = WaterOptics::CLEAR;
        for (weight, preset) in w.iter().zip(presets) {
            let k = weight * norm;
            for c in 0..3 {
                out.absorption_per_m[c] +=
                    k * (preset.absorption_per_m[c] - WaterOptics::CLEAR.absorption_per_m[c]);
                out.scattering[c] += k * (preset.scattering[c] - WaterOptics::CLEAR.scattering[c]);
            }
            out.turbidity_per_m +=
                k * (preset.turbidity_per_m - WaterOptics::CLEAR.turbidity_per_m);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lake_types_keep_their_values() {
        for (index, kind) in LakeType::ALL.iter().enumerate() {
            assert_eq!(*kind as usize, index);
            assert_eq!(LakeType::from_index(index as u8), Some(*kind));
        }
        assert_eq!(LakeType::from_index(LakeType::ALL.len() as u8), None);
    }

    #[test]
    fn a_water_mix_blends_continuously_between_the_presets() {
        assert_eq!(WaterMix::default().optics(), WaterOptics::CLEAR);
        let full = WaterMix {
            glacial: 255,
            ..WaterMix::default()
        };
        assert_eq!(full.optics(), WaterOptics::GLACIAL);
        let half = WaterMix {
            glacial: 128,
            ..WaterMix::default()
        };
        let (a, b) = (half.optics(), WaterOptics::GLACIAL);
        assert!(
            (a.turbidity_per_m - 0.5 * (b.turbidity_per_m + WaterOptics::CLEAR.turbidity_per_m))
                .abs()
                < 0.01
        );
        let over = WaterMix {
            sediment: 255,
            glacial: 255,
            tannin: 255,
            algae: 255,
        }
        .optics();
        assert!(
            over.absorption_per_m
                .iter()
                .all(|a| a.is_finite() && *a < 1.2)
        );
    }

    #[test]
    fn reach_class_values_round_trip_and_saturate() {
        for (index, class) in ReachClass::ALL.iter().enumerate() {
            assert_eq!(*class as usize, index);
            assert_eq!(ReachClass::from_index(index as u8), *class);
        }
        assert_eq!(ReachClass::from_index(200), ReachClass::Waterfall);
    }
}
