//! The Whittaker style biome table of D31: a class per node from the elevation, the annual mean
//! temperature at that elevation and the moisture. Owned by M3 workstream A2.

use vx_core::{AtlasParams, PlanetParams};

use super::Biome;
use super::pyramid::{FaceGrids, NodeIdentity};

/// Above this temperature (degrees Celsius) the warm table applies (tropical forest, savanna).
const WARM_C: f64 = 20.0;
/// Between `snow_temperature_c + 6` and this the cool table applies (boreal forest, tundra).
const COOL_C: f64 = 10.0;
/// Temperature drop from the elevation alone that turns land under `snow_temperature_c + 6`
/// alpine rather than tundra.
const ALPINE_MIN_LIFT_C: f64 = 3.0;
/// Width of the tundra band above the snow temperature.
const TUNDRA_BAND_C: f64 = 6.0;

/// The biome of a node. `temperature_c` is the annual mean at `elevation_m`, so the temperature
/// at the sea level below it is `temperature_c` plus the lapse rate times the elevation.
pub(crate) fn biome_of(
    elevation_m: f64,
    temperature_c: f64,
    moisture: f64,
    atlas: &AtlasParams,
) -> Biome {
    if elevation_m <= 0.0 {
        return Biome::Ocean;
    }
    let snow_c = atlas.snow_temperature_c;
    let lift_c = atlas.lapse_rate_c_per_km * elevation_m / 1000.0;
    if temperature_c + lift_c < snow_c {
        return Biome::Ice;
    }
    if temperature_c < snow_c + TUNDRA_BAND_C {
        return if lift_c >= ALPINE_MIN_LIFT_C {
            Biome::Alpine
        } else {
            Biome::Tundra
        };
    }
    if temperature_c < COOL_C {
        return if moisture > 0.3 {
            Biome::Boreal
        } else {
            Biome::Tundra
        };
    }
    if temperature_c < WARM_C {
        return if moisture > 0.45 {
            Biome::Temperate
        } else if moisture > 0.2 {
            Biome::Grassland
        } else {
            Biome::Desert
        };
    }
    if moisture > 0.6 {
        Biome::Tropical
    } else if moisture > 0.25 {
        Biome::Savanna
    } else {
        Biome::Desert
    }
}

/// The biome ids of the interior nodes of three channels with the same grid size, in the layout
/// of [`FaceGrids`] (ghosts left at the ocean id; `finish` fills them).
pub(crate) fn classify(
    elevation: &FaceGrids,
    temperature: &FaceGrids,
    moisture: &FaceGrids,
    params: &PlanetParams,
) -> Vec<u8> {
    let identity = NodeIdentity::new(elevation.cells);
    let mut out = vec![Biome::Ocean as u8; elevation.data.len()];
    for slot in 0..identity.vertex.len() {
        let k = identity.data_index(slot);
        out[k] = biome_of(
            f64::from(elevation.data[k]),
            f64::from(temperature.data[k]),
            f64::from(moisture.data[k]),
            &params.atlas,
        ) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_covers_the_bands() {
        let a = AtlasParams::default();
        assert_eq!(biome_of(-5.0, 25.0, 1.0, &a), Biome::Ocean);
        assert_eq!(biome_of(0.0, 25.0, 1.0, &a), Biome::Ocean);
        // Polar land is ice whatever the moisture.
        assert_eq!(biome_of(10.0, -20.0, 0.0, &a), Biome::Ice);
        assert_eq!(biome_of(10.0, -20.0, 1.0, &a), Biome::Ice);
        // Just above the snow temperature (-6 at the defaults) at the sea level: tundra, or
        // alpine when the elevation did the cooling.
        assert_eq!(biome_of(10.0, -4.0, 0.5, &a), Biome::Tundra);
        assert_eq!(biome_of(3000.0, -4.0, 0.5, &a), Biome::Alpine);
        // A high peak in the tropics is alpine, not ice (the sea level temperature is warm).
        assert_eq!(biome_of(5000.0, 30.0 - 32.5, 0.8, &a), Biome::Alpine);
        assert_eq!(biome_of(100.0, 6.0, 0.6, &a), Biome::Boreal);
        assert_eq!(biome_of(100.0, 6.0, 0.1, &a), Biome::Tundra);
        assert_eq!(biome_of(100.0, 15.0, 0.8, &a), Biome::Temperate);
        assert_eq!(biome_of(100.0, 15.0, 0.3, &a), Biome::Grassland);
        assert_eq!(biome_of(100.0, 15.0, 0.05, &a), Biome::Desert);
        assert_eq!(biome_of(100.0, 28.0, 0.9, &a), Biome::Tropical);
        assert_eq!(biome_of(100.0, 28.0, 0.4, &a), Biome::Savanna);
        assert_eq!(biome_of(100.0, 28.0, 0.05, &a), Biome::Desert);
        // Without a lapse rate no elevation cools the air, so nothing is alpine.
        let flat = AtlasParams {
            lapse_rate_c_per_km: 0.0,
            ..a
        };
        assert_eq!(biome_of(5000.0, -4.0, 0.5, &flat), Biome::Tundra);
    }

    #[test]
    fn every_biome_id_round_trips() {
        for b in Biome::ALL {
            assert_eq!(Biome::from_u8(b as u8), b);
        }
    }
}
