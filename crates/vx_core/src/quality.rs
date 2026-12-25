//! Quality presets and the render scale (M4.7, D11, D46): one named choice that resolves to the
//! detail fields of [`WorldConfig`] and [`LightingParams`], with the fields written in
//! `world.ron` taking precedence over it.

use serde::de::IgnoredAny;
use serde::{Deserialize, Deserializer, Serialize};

use crate::config::{LightingParams, WorldConfig};

/// A named level of detail for the whole frame. Each preset resolves to the fields of
/// [`QualitySettings`]; `High` is the design default of every field, so a configuration that
/// names no preset and no detail field draws exactly what it drew before presets existed.
/// Lower presets trade the octree's reach, the shadow maps, the vegetation's draw distance,
/// ambient occlusion, the cloud layer, bloom and the scene's pixel count for speed; `Ultra` raises the reach, the
/// shadow resolution and the vegetation distance for stronger machines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QualityPreset {
    /// Integrated GPUs at high resolutions and older hardware.
    Low,
    /// Integrated GPUs (the automatic choice for them, [`QualityPreset::for_adapter`]).
    Medium,
    /// The design defaults the budgets are measured at (D46).
    High,
    /// Discrete GPUs with headroom.
    Ultra,
}

/// The fields a [`QualityPreset`] sets. Each is the field of the same name in [`WorldConfig`],
/// [`LightingParams`] or [`DisplayParams`], with that field's supported range.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualitySettings {
    /// [`DisplayParams::render_scale`].
    pub render_scale: f64,
    /// [`WorldConfig::lod_radius_chunks`].
    pub lod_radius_chunks: f64,
    /// [`LightingParams::shadow_cascades`].
    pub shadow_cascades: u32,
    /// [`LightingParams::shadow_map_size`].
    pub shadow_map_size: u32,
    /// [`LightingParams::vegetation_range_m`].
    pub vegetation_range_m: f64,
    /// [`LightingParams::ground_plant_range_m`].
    pub ground_plant_range_m: f64,
    /// [`LightingParams::ground_plant_full_m`].
    pub ground_plant_full_m: f64,
    /// [`LightingParams::shrub_range_m`].
    pub shrub_range_m: f64,
    /// [`LightingParams::shrub_full_m`].
    pub shrub_full_m: f64,
    /// [`LightingParams::vegetation_shadow_cascades`].
    pub vegetation_shadow_cascades: u32,
    /// [`LightingParams::half_res_ambient`].
    pub half_res_ambient: bool,
    /// [`LightingParams::ambient_occlusion`].
    pub ambient_occlusion: bool,
    /// [`LightingParams::bloom_intensity`].
    pub bloom_intensity: f64,
    /// [`crate::AirParams::cloud_layer`].
    pub cloud_layer: bool,
}

impl QualityPreset {
    /// Every preset, lowest first.
    pub const ALL: [Self; 4] = [Self::Low, Self::Medium, Self::High, Self::Ultra];

    /// The lower case name used by `--quality`, logs and the BENCH line.
    pub fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Ultra => "ultra",
        }
    }

    /// The preset of a name, any case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|p| p.name().eq_ignore_ascii_case(name))
    }

    /// The preset chosen when neither the configuration nor the command line names one: `Medium`
    /// for an integrated GPU (it shares memory bandwidth with the CPU and drives laptop panels of
    /// two to three times the pixels of 1080p), `Low` for a software rasteriser, `High`
    /// otherwise (discrete, virtual or unknown adapters).
    pub fn for_adapter(kind: AdapterKind) -> Self {
        match kind {
            AdapterKind::Integrated => Self::Medium,
            AdapterKind::Software => Self::Low,
            AdapterKind::Discrete | AdapterKind::Other => Self::High,
        }
    }

    /// The field values of this preset. `High` returns the design defaults exactly.
    pub fn settings(self) -> QualitySettings {
        let lighting = LightingParams::default();
        let high = QualitySettings {
            render_scale: DisplayParams::default().render_scale,
            lod_radius_chunks: WorldConfig::default().lod_radius_chunks,
            shadow_cascades: lighting.shadow_cascades,
            shadow_map_size: lighting.shadow_map_size,
            vegetation_range_m: lighting.vegetation_range_m,
            ground_plant_range_m: lighting.ground_plant_range_m,
            ground_plant_full_m: lighting.ground_plant_full_m,
            shrub_range_m: lighting.shrub_range_m,
            shrub_full_m: lighting.shrub_full_m,
            vegetation_shadow_cascades: lighting.vegetation_shadow_cascades,
            half_res_ambient: lighting.half_res_ambient,
            ambient_occlusion: lighting.ambient_occlusion,
            bloom_intensity: lighting.bloom_intensity,
            cloud_layer: lighting.air.cloud_layer,
        };
        match self {
            Self::Low => QualitySettings {
                render_scale: 0.5,
                lod_radius_chunks: 2.5,
                shadow_cascades: 2,
                shadow_map_size: 1024,
                vegetation_range_m: 300.0,
                ground_plant_range_m: 150.0,
                ground_plant_full_m: 25.0,
                shrub_range_m: 160.0,
                shrub_full_m: 50.0,
                vegetation_shadow_cascades: 1,
                ambient_occlusion: false,
                bloom_intensity: 0.0,
                cloud_layer: false,
                ..high
            },
            Self::Medium => QualitySettings {
                render_scale: 0.75,
                lod_radius_chunks: 3.0,
                shadow_map_size: 1024,
                vegetation_range_m: 600.0,
                ground_plant_range_m: 190.0,
                ground_plant_full_m: 45.0,
                shrub_range_m: 190.0,
                shrub_full_m: 90.0,
                vegetation_shadow_cascades: 1,
                ..high
            },
            Self::High => high,
            Self::Ultra => QualitySettings {
                lod_radius_chunks: 6.0,
                vegetation_range_m: 2000.0,
                ground_plant_range_m: 380.0,
                ground_plant_full_m: 100.0,
                shrub_range_m: 380.0,
                shrub_full_m: 200.0,
                half_res_ambient: false,
                ..high
            },
        }
    }
}

impl std::fmt::Display for QualityPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// What kind of adapter renders the frame, the input of [`QualityPreset::for_adapter`]; the
/// renderer maps `wgpu::DeviceType` onto it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdapterKind {
    /// A GPU sharing the CPU's package and memory.
    Integrated,
    /// A GPU with its own memory.
    Discrete,
    /// A software rasteriser on the CPU.
    Software,
    /// A virtual or unknown device.
    Other,
}

/// How the scene's pixels reach the window (M4.7): the scene renders at `render_scale` times the
/// window size and an upscale pass writes the window; the UI draws at the window's size after
/// it. Part of [`WorldConfig`]; never changes the world, only how it is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DisplayParams {
    /// Scene width and height as a share of the window's. Design default 1.0 (`High`; the
    /// upscale pass does not run). Range [`DisplayParams::RENDER_SCALE_RANGE`]: under a half the
    /// bilinear upscale blurs single voxels at 1080p.
    pub render_scale: f64,
    /// Adjust `render_scale` within [`DisplayParams::RENDER_SCALE_RANGE`] each second or so to
    /// hold the GPU frame time under `frame_time_target_ms`. Design default false.
    pub dynamic_resolution: bool,
    /// The GPU time per frame dynamic resolution holds, in milliseconds. Design default 16.0
    /// (60 Hz with a margin for the CPU and the compositor). Range
    /// [`DisplayParams::FRAME_TIME_TARGET_RANGE_MS`].
    pub frame_time_target_ms: f64,
    /// Strength of the contrast adaptive sharpening of the upscale (0 plain bilinear). Applies
    /// only below a render scale of 1. Design default 0.3. Range [`DisplayParams::SHARPNESS_RANGE`].
    pub upscale_sharpness: f64,
}

impl Default for DisplayParams {
    fn default() -> Self {
        Self {
            render_scale: 1.0,
            dynamic_resolution: false,
            frame_time_target_ms: 16.0,
            upscale_sharpness: 0.3,
        }
    }
}

impl DisplayParams {
    /// Supported range of `render_scale`.
    pub const RENDER_SCALE_RANGE: std::ops::RangeInclusive<f64> = 0.5..=1.0;
    /// Supported range of `frame_time_target_ms` (250 Hz to 20 Hz).
    pub const FRAME_TIME_TARGET_RANGE_MS: std::ops::RangeInclusive<f64> = 4.0..=50.0;
    /// Supported range of `upscale_sharpness`.
    pub const SHARPNESS_RANGE: std::ops::RangeInclusive<f64> = 0.0..=1.0;

    /// The scene size for a window of `window` pixels: each side scaled and rounded, at least 1.
    pub fn scene_size(render_scale: f64, window: (u32, u32)) -> (u32, u32) {
        let side = |s: u32| ((f64::from(s) * render_scale).round() as u32).clamp(1, s.max(1));
        (side(window.0), side(window.1))
    }
}

/// Deserialises any value and records that the field was written; missing fields are `false`.
#[derive(Debug, Default, Clone, Copy)]
struct Written(bool);

impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        IgnoredAny::deserialize(d)?;
        Ok(Self(true))
    }
}

/// Which preset controlled fields the RON text writes, so the preset fills only the others.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct WrittenFields {
    lod_radius_chunks: Written,
    lighting: WrittenLighting,
    display: WrittenDisplay,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct WrittenLighting {
    shadow_cascades: Written,
    shadow_map_size: Written,
    vegetation_range_m: Written,
    ground_plant_range_m: Written,
    ground_plant_full_m: Written,
    shrub_range_m: Written,
    shrub_full_m: Written,
    vegetation_shadow_cascades: Written,
    half_res_ambient: Written,
    ambient_occlusion: Written,
    bloom_intensity: Written,
    air: WrittenAir,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct WrittenAir {
    cloud_layer: Written,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct WrittenDisplay {
    render_scale: Written,
}

impl WrittenFields {
    /// Reads the field names of `text`; text that does not parse writes nothing (the full parse
    /// reports the error).
    pub(crate) fn of(text: &str) -> Self {
        ron::from_str(text).unwrap_or_default()
    }
}

impl QualitySettings {
    /// Writes every field `written` does not name into `config`.
    pub(crate) fn apply_unwritten(&self, config: &mut WorldConfig, written: &WrittenFields) {
        let set = |w: Written, field: &mut f64, value: f64| {
            if !w.0 {
                *field = value;
            }
        };
        set(
            written.lod_radius_chunks,
            &mut config.lod_radius_chunks,
            self.lod_radius_chunks,
        );
        set(
            written.display.render_scale,
            &mut config.display.render_scale,
            self.render_scale,
        );
        let wl = &written.lighting;
        let l = &mut config.lighting;
        set(
            wl.vegetation_range_m,
            &mut l.vegetation_range_m,
            self.vegetation_range_m,
        );
        set(
            wl.ground_plant_range_m,
            &mut l.ground_plant_range_m,
            self.ground_plant_range_m,
        );
        set(
            wl.ground_plant_full_m,
            &mut l.ground_plant_full_m,
            self.ground_plant_full_m,
        );
        set(wl.shrub_range_m, &mut l.shrub_range_m, self.shrub_range_m);
        set(wl.shrub_full_m, &mut l.shrub_full_m, self.shrub_full_m);
        set(
            wl.bloom_intensity,
            &mut l.bloom_intensity,
            self.bloom_intensity,
        );
        if !wl.shadow_cascades.0 {
            l.shadow_cascades = self.shadow_cascades;
        }
        if !wl.shadow_map_size.0 {
            l.shadow_map_size = self.shadow_map_size;
        }
        if !wl.vegetation_shadow_cascades.0 {
            l.vegetation_shadow_cascades = self.vegetation_shadow_cascades;
        }
        if !wl.half_res_ambient.0 {
            l.half_res_ambient = self.half_res_ambient;
        }
        if !wl.ambient_occlusion.0 {
            l.ambient_occlusion = self.ambient_occlusion;
        }
        if !wl.air.cloud_layer.0 {
            l.air.cloud_layer = self.cloud_layer;
        }
    }
}

/// Serde helper: `quality: Medium` in RON for an `Option<QualityPreset>`, without `Some(...)`.
pub(crate) mod bare_option {
    use super::QualityPreset;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(crate) fn serialize<S: Serializer>(
        value: &Option<QualityPreset>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        match value {
            Some(p) => p.serialize(s),
            None => s.serialize_none(),
        }
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<QualityPreset>, D::Error> {
        QualityPreset::deserialize(d).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_is_the_design_default_of_every_field() {
        let config = WorldConfig::default();
        let high = QualityPreset::High.settings();
        assert_eq!(high.render_scale, config.display.render_scale);
        assert_eq!(high.lod_radius_chunks, config.lod_radius_chunks);
        let l = config.lighting;
        assert_eq!(high.shadow_cascades, l.shadow_cascades);
        assert_eq!(high.shadow_map_size, l.shadow_map_size);
        assert_eq!(high.vegetation_range_m, l.vegetation_range_m);
        assert_eq!(high.ground_plant_range_m, l.ground_plant_range_m);
        assert_eq!(high.ground_plant_full_m, l.ground_plant_full_m);
        assert_eq!(high.shrub_range_m, l.shrub_range_m);
        assert_eq!(high.shrub_full_m, l.shrub_full_m);
        assert_eq!(
            high.vegetation_shadow_cascades,
            l.vegetation_shadow_cascades
        );
        assert_eq!(high.half_res_ambient, l.half_res_ambient);
        assert_eq!(high.ambient_occlusion, l.ambient_occlusion);
        assert_eq!(high.bloom_intensity, l.bloom_intensity);
        assert_eq!(high.cloud_layer, l.air.cloud_layer);
        // An empty file resolves to the default with High recorded.
        assert_eq!(WorldConfig::from_ron_str("()").expect("empty"), config);
        assert_eq!(config.quality, Some(QualityPreset::High));
    }

    /// Every preset resolves to a configuration inside every supported range (rule 11), and the
    /// presets order: each lower one draws no more than the next.
    #[test]
    fn every_preset_validates_and_the_presets_order() {
        for preset in QualityPreset::ALL {
            let text = format!("(quality: {preset:?})");
            let config = WorldConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(config.quality, Some(preset));
            let s = preset.settings();
            assert_eq!(config.lod_radius_chunks, s.lod_radius_chunks);
            assert_eq!(config.display.render_scale, s.render_scale);
            assert_eq!(config.lighting.shadow_map_size, s.shadow_map_size);
        }
        for pair in QualityPreset::ALL.windows(2) {
            let (lo, hi) = (pair[0].settings(), pair[1].settings());
            assert!(lo.render_scale <= hi.render_scale);
            assert!(lo.lod_radius_chunks <= hi.lod_radius_chunks);
            assert!(lo.shadow_cascades <= hi.shadow_cascades);
            assert!(lo.shadow_map_size <= hi.shadow_map_size);
            assert!(lo.vegetation_range_m <= hi.vegetation_range_m);
            assert!(lo.ground_plant_range_m <= hi.ground_plant_range_m);
            assert!(lo.ground_plant_full_m <= hi.ground_plant_full_m);
            assert!(lo.shrub_range_m <= hi.shrub_range_m);
            assert!(lo.shrub_full_m <= hi.shrub_full_m);
            assert!(lo.vegetation_shadow_cascades <= hi.vegetation_shadow_cascades);
            assert!(lo.bloom_intensity <= hi.bloom_intensity);
        }
    }

    /// The shipped `world.ron` writes none of the preset's fields, so every preset takes effect
    /// with it.
    #[test]
    fn every_preset_applies_to_the_shipped_world_ron() {
        let text = include_str!("../../../assets/config/world.ron");
        for preset in QualityPreset::ALL {
            let c = WorldConfig::from_ron_str_with_quality(text, Some(preset), QualityPreset::High)
                .expect("parses");
            let s = preset.settings();
            let l = c.lighting;
            let resolved = QualitySettings {
                render_scale: c.display.render_scale,
                lod_radius_chunks: c.lod_radius_chunks,
                shadow_cascades: l.shadow_cascades,
                shadow_map_size: l.shadow_map_size,
                vegetation_range_m: l.vegetation_range_m,
                ground_plant_range_m: l.ground_plant_range_m,
                ground_plant_full_m: l.ground_plant_full_m,
                shrub_range_m: l.shrub_range_m,
                shrub_full_m: l.shrub_full_m,
                vegetation_shadow_cascades: l.vegetation_shadow_cascades,
                half_res_ambient: l.half_res_ambient,
                ambient_occlusion: l.ambient_occlusion,
                bloom_intensity: l.bloom_intensity,
                cloud_layer: l.air.cloud_layer,
            };
            assert_eq!(resolved, s, "{preset}");
        }
    }

    #[test]
    fn written_fields_override_the_preset() {
        let config = WorldConfig::from_ron_str(
            "(quality: Low, lod_radius_chunks: 5.0, lighting: (shadow_map_size: 4096, \
             ambient_occlusion: true, air: (cloud_layer: true)), display: (render_scale: 0.9))",
        )
        .expect("parses");
        assert_eq!(config.quality, Some(QualityPreset::Low));
        assert_eq!(config.lod_radius_chunks, 5.0);
        assert_eq!(config.lighting.shadow_map_size, 4096);
        assert!(config.lighting.ambient_occlusion);
        assert!(config.lighting.air.cloud_layer);
        assert_eq!(config.display.render_scale, 0.9);
        // The rest comes from Low.
        let low = QualityPreset::Low.settings();
        assert_eq!(config.lighting.shadow_cascades, low.shadow_cascades);
        assert_eq!(config.lighting.vegetation_range_m, low.vegetation_range_m);
        assert_eq!(config.lighting.bloom_intensity, low.bloom_intensity);
    }

    #[test]
    fn a_requested_preset_wins_over_the_file_and_the_automatic_one_fills_in() {
        let file = "(quality: Ultra)";
        let requested = WorldConfig::from_ron_str_with_quality(
            file,
            Some(QualityPreset::Low),
            QualityPreset::High,
        )
        .expect("parses");
        assert_eq!(requested.quality, Some(QualityPreset::Low));
        let from_file = WorldConfig::from_ron_str_with_quality(file, None, QualityPreset::Medium)
            .expect("parses");
        assert_eq!(from_file.quality, Some(QualityPreset::Ultra));
        let automatic = WorldConfig::from_ron_str_with_quality("()", None, QualityPreset::Medium)
            .expect("parses");
        assert_eq!(automatic.quality, Some(QualityPreset::Medium));
        assert_eq!(automatic.display.render_scale, 0.75);
    }

    #[test]
    fn the_adapter_picks_the_automatic_preset() {
        assert_eq!(
            QualityPreset::for_adapter(AdapterKind::Integrated),
            QualityPreset::Medium
        );
        assert_eq!(
            QualityPreset::for_adapter(AdapterKind::Discrete),
            QualityPreset::High
        );
        assert_eq!(
            QualityPreset::for_adapter(AdapterKind::Other),
            QualityPreset::High
        );
        assert_eq!(
            QualityPreset::for_adapter(AdapterKind::Software),
            QualityPreset::Low
        );
    }

    #[test]
    fn names_round_trip() {
        for preset in QualityPreset::ALL {
            assert_eq!(QualityPreset::from_name(preset.name()), Some(preset));
            assert_eq!(
                QualityPreset::from_name(&preset.name().to_uppercase()),
                Some(preset)
            );
        }
        assert_eq!(QualityPreset::from_name("epic"), None);
    }

    #[test]
    fn display_ranges_are_accepted_at_both_ends_and_refused_beyond() {
        let world = |display: &str| WorldConfig::from_ron_str(&format!("(display: ({display}))"));
        for (field, range) in [
            ("render_scale", DisplayParams::RENDER_SCALE_RANGE),
            (
                "frame_time_target_ms",
                DisplayParams::FRAME_TIME_TARGET_RANGE_MS,
            ),
            ("upscale_sharpness", DisplayParams::SHARPNESS_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                world(&format!("{field}: {v:?}")).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
            }
            for v in [*range.start() - 0.01, *range.end() + 0.01] {
                assert!(world(&format!("{field}: {v:?}")).is_err(), "{field} {v}");
            }
        }
        world("dynamic_resolution: true").expect("bool");
    }

    #[test]
    fn the_scene_size_scales_and_rounds_each_side() {
        assert_eq!(DisplayParams::scene_size(1.0, (1920, 1080)), (1920, 1080));
        assert_eq!(DisplayParams::scene_size(0.75, (1920, 1080)), (1440, 810));
        assert_eq!(DisplayParams::scene_size(0.5, (2880, 1920)), (1440, 960));
        assert_eq!(DisplayParams::scene_size(0.5, (1, 1)), (1, 1));
    }
}
