use std::ops::RangeInclusive;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::air::AirParams;
use crate::quality::{DisplayParams, QualityPreset, WrittenFields};

/// Voxels along each edge of a chunk. The one compile time scale constant (D11): a fixed size
/// keeps meshing, compression and the GPU layout branch free.
pub const CHUNK_SIZE: usize = 32;

#[derive(Debug, thiserror::Error)]
/// Why a configuration could not be loaded, or a value is outside its supported range.
pub enum ConfigError {
    #[error("reading {path}: {source}")]
    /// The file could not be read.
    Io {
        /// The path that was read.
        path: String,
        #[source]
        /// The underlying I/O error.
        source: std::io::Error,
    },
    #[error("parsing world config: {0}")]
    /// The RON text is malformed or does not match the fields.
    Parse(#[from] ron::error::SpannedError),
    #[error("planet preset name {0:?} must be letters, digits, '-' or '_'")]
    /// A planet preset name that is not a plain file stem (D69).
    PresetName(String),
    #[error("{field} = {value} must be a power of two")]
    /// A value that must be a power of two is not.
    NotPowerOfTwo {
        /// Dotted name of the field.
        field: &'static str,
        /// The rejected value.
        value: f64,
    },
    #[error("{field} = {value} is outside the supported range {min} to {max}")]
    /// A value is outside the range supported for its field.
    OutOfRange {
        /// Dotted name of the field.
        field: &'static str,
        /// The rejected value.
        value: f64,
        /// Lower bound of the supported range.
        min: f64,
        /// Upper bound of the supported range.
        max: f64,
    },
}

/// World scale parameters (D11), loaded from `assets/config/world.ron`.
///
/// Every field has a design default that the performance budgets are measured at and a supported
/// range that tests cover at both ends. Missing fields in the file take the design default. The
/// planet itself is described by [`PlanetParams`] in the system configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorldConfig {
    /// Edge length of one level 0 voxel in metres; level `L` voxels are `2^L` times larger.
    /// Design default 1.0 (D11): 0.5 doubles memory and meshing cost per visible area, and 1 m
    /// matches godot_voxel, Veloren and Space Engineers class engines. Supported values: the
    /// powers of two in [`WorldConfig::VOXEL_SIZE_RANGE_M`] (0.25, 0.5, 1, 2, 4), so vertex
    /// positions and chunk offsets are exact in f32 and LOD seams meet bit for bit (D23, D26).
    pub voxel_size_m: f64,
    /// World seed (D5). Every generated value is a pure function of position and this seed.
    /// Design default 1.
    pub seed: u64,
    /// Levels of the planet octree (D20); the top level's chunks are the roots. Design default 14
    /// for the 600 km planet (level 13 chunks are 262 km at 1 m voxels, about 150 roots); 8 for
    /// the 10 km parameter run and 10 for 50 km. Supported range
    /// [`WorldConfig::LOD_LEVELS_RANGE`].
    pub lod_levels: u32,
    /// A node splits when the camera is within this many of its own chunk extents of the node's
    /// box. Design default 4.0 (the design document's level 0 radius of four chunks): at 1080p
    /// and a 70 degree field of view a voxel then spans about seven pixels at every level.
    /// Supported range [`WorldConfig::LOD_RADIUS_RANGE_CHUNKS`].
    pub lod_radius_chunks: f64,
    /// A split node merges only beyond `lod_radius_chunks + lod_hysteresis_chunks` extents, so a
    /// camera at the boundary does not thrash. Design default 1.0. Supported range
    /// [`WorldConfig::LOD_HYSTERESIS_RANGE_CHUNKS`].
    pub lod_hysteresis_chunks: f64,
    /// Seconds of travel the octree refines ahead of a moving camera (M4.8 S): splits, merges
    /// and request priorities measure to the path from the camera to its position this far
    /// ahead at its current velocity. Design default 0.5: at 300 m/s and 300 m it halves the
    /// area drawn coarser than wanted for a third more resident chunks, where 1.0 s reaches a
    /// tenth for half again as many (measured at Medium, M4.8 S). Supported range
    /// [`WorldConfig::LOD_LEAD_RANGE_S`];
    /// 0 refines around the camera only, as before M4.8.
    pub lod_lead_s: f64,
    /// Seconds over which a level change crossfades the coarse and fine meshes with a screen
    /// door dither (M4.8 S), so a split or merge never pops. Design default 0.3. Supported range
    /// [`WorldConfig::LOD_FADE_RANGE_S`]; 0 swaps at once, as before M4.8.
    pub lod_fade_s: f64,
    /// The render origin rebases when the camera is farther than this from it (D4, D23). Design
    /// default 4,000 m: f32 offsets within it keep a quarter millimetre of resolution. Supported
    /// range [`WorldConfig::ORIGIN_REBASE_RANGE_M`], further limited by
    /// [`WorldConfig::max_origin_rebase_m`] so vertex sums stay exact.
    pub origin_rebase_m: f64,
    /// Shadows, ambient occlusion, exposure, bloom and the night sky (M4, D37 to D43).
    pub lighting: LightingParams,
    /// The quality preset the detail fields not written in the file come from (M4.7,
    /// [`QualityPreset`]). Written in RON as a bare name (`quality: Medium`). When the file and
    /// the command line name none, the game chooses one from the adapter
    /// ([`QualityPreset::for_adapter`]); a parsed configuration always holds the preset it was
    /// resolved with. Design default `Some(High)`, the design defaults of every field; a file
    /// without the field parses to `None` before the preset is resolved.
    #[serde(
        default,
        with = "crate::quality::bare_option",
        skip_serializing_if = "Option::is_none"
    )]
    pub quality: Option<QualityPreset>,
    /// The render scale, dynamic resolution and the upscale (M4.7).
    pub display: DisplayParams,
}

/// Lighting parameters of M4: the sun's shadow cascades (D37), ambient occlusion (D40), exposure
/// and bloom (D41) and the star catalogue (D43), part of the world configuration. Lengths in
/// metres, times in seconds, exposures in stops. Every field carries its design default and
/// supported range; [`LightingParams::validate`] checks them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LightingParams {
    /// Shadow cascades, 0 for no sun shadows. Design default 3 (D37). Range
    /// [`LightingParams::SHADOW_CASCADES_RANGE`].
    pub shadow_cascades: u32,
    /// Edge of every shadow map layer in texels. Design default 2048 (D37). A power of two in
    /// [`LightingParams::SHADOW_MAP_SIZE_RANGE`].
    pub shadow_map_size: u32,
    /// Far end of each cascade's split for a walker, metres from the camera. Design default 20,
    /// 150 and 1,000 (D37). Each in [`LightingParams::SHADOW_SPLIT_RANGE_M`], strictly
    /// increasing.
    pub shadow_splits_m: [f64; 3],
    /// Each split is raised to `factor * height_above_ground` when that is larger, so a high
    /// camera keeps shadows over what it sees. Design default 1.5, 8 and 40 (D37). Each in
    /// [`LightingParams::SHADOW_SPLIT_FACTOR_RANGE`], non decreasing.
    pub shadow_altitude_split_factors: [f64; 3],
    /// Cap on the far end of the last split. Design default 8,000 (D37). Range
    /// [`LightingParams::SHADOW_DISTANCE_RANGE_M`].
    pub shadow_distance_max_m: f64,
    /// How far towards the light the cull box of a cascade reaches for casters. Design default
    /// 4,000 (D37). Range [`LightingParams::SHADOW_CASTER_REACH_RANGE_M`].
    pub shadow_caster_reach_m: f64,
    /// Heights above the ground between which the cascades fade out. Design default 3,000 and
    /// 6,000 (D37). Each in [`LightingParams::SHADOW_FADE_RANGE_M`], the first below the second.
    pub shadow_fade_m: [f64; 2],
    /// World space radius of the ambient occlusion search. Design default 2.0 (D40). Range
    /// [`LightingParams::AO_RADIUS_RANGE_M`].
    pub ao_radius_m: f64,
    /// Distance from the camera by which the ambient occlusion has faded out. Design default
    /// 150 (D40). Range [`LightingParams::AO_FADE_RANGE_M`].
    pub ao_fade_m: f64,
    /// Share of the bloom pyramid added to the frame, with no threshold. Design default 0.04
    /// (D41). Range [`LightingParams::UNIT_RANGE`].
    pub bloom_intensity: f64,
    /// Lowest and highest exposure the automatic exposure may choose, in stops. Design default
    /// -3 and 14 (D41: noon to a moonless night). Each in
    /// [`LightingParams::EXPOSURE_RANGE_EV`], the first below the second.
    pub exposure_range_ev: [f64; 2],
    /// Share of a darkening below the mesopic threshold that the exposure follows, so the night
    /// stays darker than the day. Design default 0.75 (D41). Range
    /// [`LightingParams::UNIT_RANGE`].
    pub night_adaptation: f64,
    /// Time constants of the adaptation, brightening first, then darkening. Design default 1.0
    /// and 3.0 (D41). Each in [`LightingParams::ADAPTATION_RANGE_S`].
    pub adaptation_s: [f64; 2],
    /// Stars in the seeded catalogue. Design default 6,000 (D43). Range
    /// [`LightingParams::STAR_COUNT_RANGE`].
    pub star_count: u32,
    /// Faintest apparent magnitude in the catalogue. Design default 6.5, the naked eye limit
    /// (D43). Range [`LightingParams::STAR_MAGNITUDE_RANGE`].
    pub star_magnitude_limit: f64,
    /// Amplitude of the macro colour variation the terrain pass applies to the ground albedo at
    /// about 30 and 300 m wavelengths, as a share of the luminance (D49); 0 disables it.
    /// Design default 0.12. Range [`LightingParams::ALBEDO_VARIATION_RANGE`].
    pub albedo_variation: f64,
    /// Strength of the detail normal the terrain pass derives from the screen space derivatives
    /// of the material cavity (D49); 0 disables it. Design default 0.5.
    /// Range [`LightingParams::DETAIL_NORMAL_RANGE`].
    pub detail_normal_strength: f64,
    /// Whether the lighting pass shades its low frequency terms (the sky ambient, the ground
    /// bounce, the specular sky ambient and the aerial perspective) at half resolution and
    /// upsamples them with a depth aware filter, keeping the sun's direct light and the albedo
    /// at full resolution (D39, D40 and D44 as amended, M4.6). Design default true; false is the
    /// per pixel reference (`--full-res-lighting`).
    pub half_res_ambient: bool,
    /// Distance from the camera within which trees are drawn (D59); boulders are drawn to half
    /// of it, each further limited to the distance within which the octree keeps the levels that
    /// scatter its layer ([`FloraParams::max_levels`]). Beyond, forest ground takes the canopy
    /// tint of the terrain pass. 0 draws no vegetation, ground plants and shrubs included. Design
    /// default 1,000. Range [`LightingParams::VEGETATION_RANGE_M`].
    pub vegetation_range_m: f64,
    /// Distance from the camera by which the last grass tufts and flowers have thinned out (D74),
    /// limited like `vegetation_range_m` to the octree's coverage of their level; the terrain
    /// pass draws their colour and grain where they thin. Design default 250. Range
    /// [`LightingParams::GROUND_PLANT_RANGE_M`].
    pub ground_plant_range_m: f64,
    /// Distance from the camera within which every grass tuft and flower is drawn; from here
    /// they thin and the kept ones grow (D74, `vx_core::flora::ground_keep`). Design default 65.
    /// Range [`LightingParams::GROUND_PLANT_FULL_RANGE_M`].
    pub ground_plant_full_m: f64,
    /// As `ground_plant_range_m`, for the shrubs. Design default 250. Range
    /// [`LightingParams::GROUND_PLANT_RANGE_M`].
    pub shrub_range_m: f64,
    /// As `ground_plant_full_m`, for the shrubs. Design default 130. Range
    /// [`LightingParams::GROUND_PLANT_FULL_RANGE_M`].
    pub shrub_full_m: f64,
    /// Distance from the camera at which a tree, shrub or boulder model switches from full
    /// detail to its first coarser level (twice the voxel), half of it for grass and flowers
    /// (whose voxel is half); each further level starts at twice the distance of the one
    /// before, so a model voxel spans about the same pixels at every level. Design default 30.
    /// Range [`LightingParams::VEGETATION_LOD_RANGE_M`].
    pub vegetation_lod_m: f64,
    /// Shadow cascades, nearest first, into which the vegetation casts (D37, D59); the far
    /// cascade's parts by slot are not followed, so a value over 2 has no effect with the
    /// default three cascades. Design default 2. Range [`LightingParams::SHADOW_CASCADES_RANGE`].
    pub vegetation_shadow_cascades: u32,
    /// Distance from the camera within which trees are drawn as impostors beyond their models
    /// (M4.8 V, amends D59): one camera facing quad per tree from `impostor_from_m` on, baked at
    /// startup from the tree's own voxel model, further limited to the distance within which the
    /// octree keeps `FloraParams::far_tree_level`. Beyond, the forest is the terrain's canopy
    /// relief. 0 draws the trees as models to `vegetation_range_m` (the M4.6 behaviour). Design
    /// default 3,000. Range [`LightingParams::IMPOSTOR_RANGE_M`].
    pub impostor_range_m: f64,
    /// Distance from the camera at which a tree begins its dithered crossfade from its model to
    /// its impostor (M4.8 V); the crossfade ends at 1.4 times it, where the model stops. Design
    /// default 100. Range [`LightingParams::IMPOSTOR_FROM_RANGE_M`].
    pub impostor_from_m: f64,
    /// Scale of the far canopy relief (M4.8 V): far forest lifts the terrain surface by this
    /// times the canopy height of its climate, with a crown scale normal and gap darkening. 0
    /// keeps the flat canopy tint of D59. Design default 1. Range
    /// [`LightingParams::CANOPY_RELIEF_RANGE`].
    pub canopy_relief: f64,
    /// Whether ambient occlusion is drawn (D40); false skips its passes and the lighting reads a
    /// visibility of 1, as `--no-ao` does. Design default true; `Low` turns it off
    /// ([`QualityPreset`]).
    pub ambient_occlusion: bool,
    /// The local air (D60): visibility, valley fog, clouds and grading from the climate at the
    /// camera.
    pub air: AirParams,
}

/// Physical inputs of an atmosphere (D44), from which [`AtmosphereParams::from_physical`]
/// derives the renderer's relative parameters. The default is Earth at sea level with the art
/// directed aerosol depth of [`AtmosphereParams::default`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalAtmosphere {
    /// Pressure at the mean radius, pascals. Earth 101,325.
    pub surface_pressure_pa: f64,
    /// Gravity at the mean radius, m/s^2. Earth 9.80665.
    pub gravity_m_s2: f64,
    /// Mean temperature of the air column, kelvin; sets the scale height. Earth 288.15.
    pub temperature_k: f64,
    /// Molar mass of the air, kg/mol. Earth 0.0289644.
    pub molar_mass_kg_mol: f64,
    /// Zenith extinction optical depth of the aerosols (scattering plus absorption). Default
    /// 0.022, the art directed haze of [`AtmosphereParams::default`] (about twice Earth's
    /// typical clear sky value at 550 nm).
    pub aerosol_optical_depth: f64,
    /// Ozone column in Dobson units. Earth about 300.
    pub ozone_column_du: f64,
}

/// Physical parameters of one planet (D11, D24, D25), part of the system configuration. Lengths
/// in the names' units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PlanetParams {
    /// Mean radius, the sea level of the atlas (D31). Design default 600 km from M3 on (D30, the
    /// generated world default of D11); the M2 slice used 10 km, which stays the parameter run.
    /// Range [`PlanetParams::RADIUS_RANGE_KM`].
    pub radius_km: f64,
    /// Gravity at the mean radius; with the radius it fixes the gravitational parameter
    /// `g R^2`. Design default 9.81. Range [`PlanetParams::SURFACE_GRAVITY_RANGE_M_S2`].
    pub surface_gravity_m_s2: f64,
    /// Sidereal rotation period. Design default 3,600 s, a visible day in a short session.
    /// Range [`PlanetParams::ROTATION_PERIOD_RANGE_S`].
    pub rotation_period_s: f64,
    /// Angle between the rotation axis and the orbit normal. Design default 15 degrees.
    /// Range [`PlanetParams::AXIAL_TILT_RANGE_DEG`].
    pub axial_tilt_deg: f64,
    /// Age of the surface in billions of years (D69): an old world has had longer to wear its
    /// ranges down, so the atlas erosion strength is multiplied by
    /// `(age_gyr / 4.5)^AGE_EROSION_EXPONENT` and the roughness channel is raised to the power
    /// `(age_gyr / 4.5)^AGE_ROUGHNESS_EXPONENT` (see [`PlanetParams::effective_erosion_strength`]
    /// and [`PlanetParams::roughness_exponent`]). Design default 4.5 (Earth), which leaves both
    /// untouched. Range [`PlanetParams::AGE_RANGE_GYR`].
    pub age_gyr: f64,
    /// Tectonic activity relative to Earth (D69): a factor on the plate uplift rates of the
    /// atlas erosion solve, so an active world keeps the raw uplift's young, sharp forms against
    /// the erosion and a quiet one is worn to the drainage network's shape. Design default 1.0,
    /// which leaves the solve untouched. Range [`PlanetParams::TECTONIC_ACTIVITY_RANGE`].
    pub tectonic_activity: f64,
    /// Terrain shape and materials below the atlas scale; heights are radial, relative to the sea
    /// level at the mean radius.
    pub terrain: TerrainParams,
    /// The planet atlas pipeline (D31): plates, erosion, rivers, climate and biomes.
    pub atlas: AtlasParams,
    /// Scattering atmosphere shape and coefficients (D25).
    pub atmosphere: AtmosphereParams,
    /// The first vegetation layer: procedural fine voxel models and their scatter (D59, D63).
    pub flora: FloraParams,
}

/// Parameters of the planet atlas (D31), the once per planet pipeline that shapes continents,
/// mountain belts, rivers, lakes and climate on a cube sphere grid. Lengths in the names' units;
/// elevations relative to the sea level at the mean radius. Each field carries its design default
/// and supported range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AtlasParams {
    /// Cells per cube face edge. Design default 512 (1.84 km per cell at 600 km; the smallest
    /// coherent atlas feature). Range [`AtlasParams::CELLS_PER_FACE_RANGE`].
    pub cells_per_face: u32,
    /// Tectonic plates. Design default 12. Range [`AtlasParams::PLATE_COUNT_RANGE`].
    pub plate_count: u32,
    /// Share of the surface under the sea level, exact by construction. Design default 0.62.
    /// Range [`AtlasParams::OCEAN_FRACTION_RANGE`].
    pub ocean_fraction: f64,
    /// Height the tallest mountain belts reach above the sea level, the target of the uplift
    /// scaling. Design default 4,000. Range [`AtlasParams::RELIEF_RANGE_M`].
    pub relief_m: f64,
    /// Mean depth of the ocean basins. Design default 3,000. Range
    /// [`AtlasParams::OCEAN_DEPTH_RANGE_M`].
    pub ocean_depth_m: f64,
    /// Steps of the implicit stream power erosion solve. Design default 120. Range
    /// [`AtlasParams::EROSION_STEPS_RANGE`].
    pub erosion_steps: u32,
    /// Erosion rate relative to the uplift, 0 keeps the raw uplift and 1 erodes to low rolling
    /// relief. Design default 0.5. Range [`AtlasParams::UNIT_RANGE`].
    pub erosion_strength: f64,
    /// Drainage area at which a stream becomes a river. Design default 40 km^2. Range
    /// [`AtlasParams::RIVER_AREA_RANGE_KM2`].
    pub river_area_km2: f64,
    /// Annual mean temperature at the sea level on the equator. Design default 30.
    /// Range [`AtlasParams::TEMPERATURE_RANGE_C`].
    pub equator_temperature_c: f64,
    /// Annual mean temperature at the sea level at the poles. Design default -15: with the
    /// cos^2 latitude profile and the snow temperature of -6 the ice caps start at 63 degrees
    /// (-25 and -2 put them at 50 degrees, a fifth of the land).
    /// Range [`AtlasParams::TEMPERATURE_RANGE_C`].
    pub pole_temperature_c: f64,
    /// Temperature fall per kilometre of elevation. Design default 6.5. Range
    /// [`AtlasParams::LAPSE_RATE_RANGE_C_PER_KM`].
    pub lapse_rate_c_per_km: f64,
    /// Distance inland over which moisture falls by a factor of e along the prevailing wind.
    /// Design default 800 (continents are 1,000 to 2,000 km across at 600 km, so their interiors
    /// dry to grassland and desert). Range [`AtlasParams::MOISTURE_RANGE_RANGE_KM`].
    pub moisture_range_km: f64,
    /// Annual mean temperature under which the surface is snow or ice. Design default -6
    /// (mid latitude peaks above about 2 km, equatorial peaks only above 5.5 km). Range
    /// [`AtlasParams::TEMPERATURE_RANGE_C`].
    pub snow_temperature_c: f64,
    /// Annual precipitation in metres where the air is saturated and rises over a range (the
    /// wettest windward slopes; a flat saturated coast receives 0.7 of it). Scales the whole
    /// precipitation channel and so the discharge of every river (D51, D61). Design default 3.0.
    /// Range [`AtlasParams::PRECIPITATION_RANGE_M`].
    pub precipitation_m: f64,
    /// Share of the stream power erodibility that follows the precipitation: the drainage area
    /// each vertex erodes with is weighted by `(1 - s) + s P / mean P`, so wet ranges incise and
    /// dry ranges stay steep (Braun and Willett 2013). 0 reproduces the uniform rain of
    /// version 4. Design default 0.6. Range [`AtlasParams::UNIT_RANGE`].
    pub precipitation_erosion: f64,
    /// Mean spacing of the geological provinces (D67): each plate splits into provinces about
    /// this far apart, each with its own rock column. Design default 200 km at the 600 km
    /// radius (about 110 provinces; Earth's geological provinces span a few hundred kilometres),
    /// at most 255 provinces whatever the spacing. Range [`AtlasParams::PROVINCE_SPACING_RANGE_KM`].
    pub province_spacing_km: f64,
    /// Factor on the number of landmarks every recipe places (D68): 1 places each recipe's own
    /// planet count, 0 places none. Design default 1.0. Range
    /// [`AtlasParams::LANDMARK_DENSITY_RANGE`].
    pub landmark_density: f64,
    /// Height of the tallest monolith (an inselberg or bornhardt, D68) at the reference gravity,
    /// metres above the plain; gravity scales it like the relief (D69). Design default 450
    /// (Uluru stands 348 m, Spitzkoppe about 700 m over its plain). Range
    /// [`AtlasParams::MONOLITH_HEIGHT_RANGE_M`].
    pub monolith_height_m: f64,
    /// Longest natural arch span (D68) at the reference gravity in rock of the sandstone
    /// family's strength, metres; gravity scales it as `g_ref / g` up to twice the value (D69).
    /// Design default 90 (Landscape Arch spans about 88 m, Kolob Arch about the same). Range
    /// [`AtlasParams::ARCH_SPAN_RANGE_M`].
    pub arch_span_m: f64,
    /// Depth of the deepest incised canyon (D68, R1) at the reference gravity, metres from the
    /// rim to the river: the depth a canyon reaches where uplift and discharge are both at their
    /// full share; gravity scales it like the relief (D69). Design default 1500 (the Grand
    /// Canyon is about 1,800 m deep, the Fish River Canyon about 550 m). Range
    /// [`AtlasParams::CANYON_DEPTH_RANGE_M`].
    pub canyon_depth_m: f64,
    /// Height of the tallest mesa or butte (D68, R1) at the reference gravity, metres from the
    /// plain to the caprock; pillar forests reach about the same. Gravity scales it like the
    /// relief (D69). Design default 350 (the buttes of Monument Valley stand about 300 m, the
    /// tallest Wulingyuan pillars about 350 m). Range [`AtlasParams::MESA_HEIGHT_RANGE_M`].
    pub mesa_height_m: f64,
    /// Height of the tallest volcanic edifice above its base at the reference gravity, metres
    /// (D68, D69): a hotspot shield reaches it, arc cones about half; gravity scales it like the
    /// relief, and the summit stays under the level shell limit. Design default 5,500 (Mauna Loa
    /// rises about 9 km from the sea floor and 4.2 km above the sea; continental shields and
    /// arc cones stand 1.5 to 4 km over their base). Range
    /// [`AtlasParams::VOLCANO_HEIGHT_RANGE_M`].
    pub volcano_height_m: f64,
    /// Factor on the impact flux that makes craters (D68): the number of craters a surface
    /// collects per Gyr before erosion removes them. Design default 1.0. Range
    /// [`AtlasParams::CRATER_FLUX_RANGE`].
    pub crater_flux: f64,
    /// Share of the rain on a lake's catchment that reaches the lake, the rest evaporating on the
    /// land (D56). Design default 0.5 (general hydrology: 0.6 and more in cold wet country, under
    /// 0.1 in deserts; one value for the planet). Range [`AtlasParams::LAKE_RUNOFF_SHARE_RANGE`].
    pub lake_runoff_share: f64,
    /// Factor on the evaporation from open water in the water balance of the lakes (D56), which
    /// rises with the temperature from 0.15 m a year in the cold to 2.5 m in hot deserts. 0 fills
    /// every basin to its spill, over 1 suits a thin or windy atmosphere. Design default 1.0.
    /// Range [`AtlasParams::LAKE_EVAPORATION_RANGE`].
    pub lake_evaporation: f64,
    /// Share of a closed basin's full lake under which the balance leaves no lake but a salt
    /// flat, which covers this share of the basin (D56). Design default 0.12. Range
    /// [`AtlasParams::PLAYA_SHARE_RANGE`].
    pub playa_share: f64,
    /// Annual mean temperature under which a lake is frozen over: its surface is walkable ice at
    /// the water level (D62). Design default -3 (the lakes of the tundra and the snow line). The
    /// lower end of the range leaves every lake open. Range
    /// [`AtlasParams::TEMPERATURE_RANGE_C`].
    pub lake_ice_temperature_c: f64,
}

/// Atmosphere of one planet for the Hillaire sky (D8, D25), given as zenith optical depths and
/// scale heights relative to the atmosphere's height, so a small planet keeps an Earth like sky.
/// Defaults are Earth's values from Hillaire 2020 (Rayleigh 5.802, 13.558, 33.1 per Mm over 8 km;
/// ozone 0.650, 1.881, 0.085 per Mm in a 30 km tent centred at 25 km; a 100 km atmosphere),
/// converted to optical depths, except the Mie layer, which is hazier than Earth's for the art
/// direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AtmosphereParams {
    /// Height of the top of the atmosphere above the mean radius as a fraction of the radius.
    /// Design default 0.1 (D11, the M2 slice). Range [`AtmosphereParams::HEIGHT_FRACTION_RANGE`].
    pub height_fraction: f64,
    /// Rayleigh scattering optical depth at the zenith for red, green and blue (680, 550 and
    /// 440 nm). Design default 0.0464, 0.1085, 0.2648. Range [`AtmosphereParams::OPTICAL_DEPTH_RANGE`].
    pub rayleigh_optical_depth: [f64; 3],
    /// Rayleigh density scale height as a fraction of the atmosphere height. Design default 0.08.
    /// Range [`AtmosphereParams::SCALE_HEIGHT_FRACTION_RANGE`].
    pub rayleigh_scale_height_fraction: f64,
    /// Mie scattering optical depth at the zenith (grey). Design default 0.02, about four times
    /// Earth's 0.0048, for the bright warm haze of the art direction (Lay of the Land).
    pub mie_scattering_optical_depth: f64,
    /// Mie absorption optical depth at the zenith (grey). Design default 0.002 (Earth 0.00528),
    /// so the haze stays bright rather than grey.
    pub mie_absorption_optical_depth: f64,
    /// Mie density scale height as a fraction of the atmosphere height. Design default 0.012.
    pub mie_scale_height_fraction: f64,
    /// Mie phase asymmetry (Cornette-Shanks g). Design default 0.8. Range
    /// [`AtmosphereParams::MIE_ASYMMETRY_RANGE`].
    pub mie_asymmetry: f64,
    /// Ozone absorption optical depth at the zenith. Design default 0.00975, 0.0282, 0.00128.
    pub ozone_optical_depth: [f64; 3],
    /// Altitude of the ozone tent's peak as a fraction of the atmosphere height. Design default
    /// 0.25. Range [`AtmosphereParams::FRACTION_RANGE`].
    pub ozone_centre_fraction: f64,
    /// Full width of the ozone tent as a fraction of the atmosphere height. Design default 0.3.
    /// Range [`AtmosphereParams::FRACTION_RANGE`].
    pub ozone_width_fraction: f64,
    /// Ground albedo seen by the multiple scattering LUT. Design default 0.3.
    /// Range [`AtmosphereParams::FRACTION_RANGE`].
    pub ground_albedo: [f64; 3],
    /// Colour of the aerosols: a per channel factor on the grey Mie optical depths (D44).
    /// Design default 1, 1, 1 (grey). Range [`AtmosphereParams::FRACTION_RANGE`].
    pub mie_tint: [f64; 3],
    /// Radiance of the night sky's airglow per unit of sun illuminance, the floor the lighting
    /// adds to the sky, the terrain and the water and the auto exposure adapts to on a moonless
    /// night (D41, D43). Design default 8e-7, 1.33e-6, 3e-6, the hue of the M2 floor at 3e-6 in
    /// blue, to be tuned on the night screenshot. Range
    /// [`AtmosphereParams::NIGHT_RADIANCE_RANGE`].
    pub night_radiance: [f64; 3],
    /// Factor on the physical sky irradiance of the ambient term (D44). Design default 1.0.
    /// Range [`AtmosphereParams::SKY_AMBIENT_SCALE_RANGE`].
    pub sky_ambient_scale: f64,
}

/// Shape and material parameters of the terrain below the atlas scale (D32). Every height is
/// radial and relative to the sea level at the mean radius. All lengths in metres. Each field
/// carries its design default and supported range.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainParams {
    /// Amplitude of the shape noise added to the atlas elevation where the atlas roughness is 1
    /// (mountains); plains get `plains_roughness` of it. Design default 500.0.
    /// Range [`TerrainParams::AMPLITUDE_RANGE_M`].
    pub relief_noise_m: f64,
    /// Wavelength of the largest shape noise feature. Design default 6000.0.
    /// Range [`TerrainParams::WAVELENGTH_RANGE_M`].
    pub wavelength_m: f64,
    /// Shape noise fractal octaves. Design default 8: the finest octave then has a 47 m
    /// wavelength; a ninth (23 m, about 1 m of amplitude on mountains) sat under the 3 m detail
    /// noise and cost a ninth of every height node. Range [`TerrainParams::OCTAVES_RANGE`].
    pub octaves: u32,
    /// Share of `relief_noise_m` on flat lowland (atlas roughness 0). Design default 0.08.
    /// Range [`TerrainParams::UNIT_RANGE`].
    pub plains_roughness: f64,
    /// Amplitude of the 3D detail noise added to the signed distance (roughness, small overhangs).
    /// Design default 3.0. Range [`TerrainParams::DETAIL_AMPLITUDE_RANGE_M`].
    pub detail_amplitude_m: f64,
    /// Wavelength of the 3D detail noise. Design default 40.0.
    /// Range [`TerrainParams::DETAIL_WAVELENGTH_RANGE_M`].
    pub detail_wavelength_m: f64,
    /// Gentle surfaces within this height above the local water level are sand (beaches).
    /// Design default 3.0. Range [`TerrainParams::BEACH_HEIGHT_RANGE_M`].
    pub beach_height_m: f64,
    /// The same for lakes, which have little surf. Design default 0.8.
    /// Range [`TerrainParams::BEACH_HEIGHT_RANGE_M`].
    pub lake_beach_height_m: f64,
    /// Share of the shape noise and the erosion filter kept on the bed of a lake and on a salt
    /// flat, away from the shore (D56): the noise is made for land and would break a shallow lake
    /// into puddles. Design default 0.1. Range [`TerrainParams::UNIT_RANGE`].
    pub lake_bed_noise: f64,
    /// Depth of the shelf along a lake's shore, over which the bed falls as the land above it
    /// does (D56). Design default 1.5. Range [`TerrainParams::LAKE_SHELF_RANGE_M`].
    pub lake_shelf_m: f64,
    /// Depth the bed of a lake gains beyond the shelf (D56), at two and a half times the slope of
    /// the ground. Design default 8.0; 0 leaves the bed as it is. Range
    /// [`TerrainParams::LAKE_DROP_RANGE_M`].
    pub lake_drop_m: f64,
    /// Thickness of the grass (or sand) layer at the surface; soil lies beneath it. Design default
    /// 1.5. Range [`TerrainParams::SOIL_DEPTH_RANGE_M`].
    pub grass_depth_m: f64,
    /// Depth below the surface at which soil gives way to rock. Design default 4.0.
    /// Range [`TerrainParams::SOIL_DEPTH_RANGE_M`].
    pub soil_depth_m: f64,
    /// Slopes steeper than this (rise over run) are bare rock. Design default 0.6 (about 31
    /// degrees, about 3 % of the M2 surface). Range [`TerrainParams::ROCK_SLOPE_RANGE`].
    pub rock_slope: f64,
    /// Hydraulic geometry of D53: a river of discharge `Q` m^3/s is `river_width_coeff * Q^0.5`
    /// metres wide (Leopold and Maddock 1953; their `k` is 3 to 4.75 in metric units). The
    /// width is a length over the surface and discharge scales with the area, so the coefficient
    /// needs no scaling with the radius. Design default 4.0, so a river at the 40 km^2
    /// threshold (about 1.3 m^3/s at 1 m of rain a year) is 4.6 m wide. Range
    /// [`TerrainParams::RIVER_WIDTH_COEFF_RANGE`].
    pub river_width_coeff: f64,
    /// Largest width a river reaches however large its discharge; the depth of a capped reach
    /// is capped in proportion so a capped river does not become a trench. Scales with the
    /// radius. Design default 150.0. Range [`TerrainParams::RIVER_WIDTH_RANGE_M`].
    pub river_width_cap_m: f64,
    /// Channel depth `river_depth_coeff * Q^0.4` metres (D53, `c` after Leopold and Maddock
    /// 1953, about 0.2 to 0.3). Divided by the fourth root of the radius ratio under a
    /// radius override so the depth keeps pace with the relief (which scales with the square
    /// root of the radius) while the discharge scales with its square. Design default 0.3, so
    /// a threshold stream is 0.3 m deep and a 100 m^3/s river 1.9 m. Range
    /// [`TerrainParams::RIVER_DEPTH_COEFF_RANGE`].
    pub river_depth_coeff: f64,
    /// Deepest channel of any river. Scales with the square root of the radius like the relief.
    /// Design default 25.0. Range [`TerrainParams::RIVER_DEPTH_RANGE_M`].
    pub river_depth_cap_m: f64,
    /// Width of the carved valley over the river's width. Design default 8.0. The range starts
    /// at 2 so the valley always reaches past the water strip's widest edge (1.3 half widths with
    /// the bank shift of D50) and keeps a fade band to the natural ground; under that the carve
    /// weight would step to zero at the valley edge and cut a cliff.
    /// Range [`TerrainParams::VALLEY_WIDTH_FACTOR_RANGE`].
    pub valley_width_factor: f64,
    /// Half width of the band over which a biome or snow line border blends, in degrees Celsius
    /// of the climate's temperature (D45). Design default 1.0 (154 m of elevation at 6.5 C per
    /// km). Range [`TerrainParams::BIOME_BAND_RANGE_C`].
    pub biome_band_c: f64,
    /// Half width of the band over which a moisture border blends, in moisture units (D45).
    /// Design default 0.03 (about 24 km at the 800 km moisture range). Range
    /// [`TerrainParams::BIOME_BAND_MOISTURE_RANGE`].
    pub biome_band_moisture: f64,
    /// Share of the shape noise on hard, rough ground (atlas roughness and hardness 1) that is
    /// the ridged multifractal instead of the smooth fractal; plains keep the smooth fractal
    /// (D48). Design default 0.7. Range [`TerrainParams::UNIT_RANGE`].
    pub ridge_share: f64,
    /// Strength of the terrace transform (benches with soft risers) on hard, dry lowland (D48).
    /// Design default 0.5. Range [`TerrainParams::UNIT_RANGE`].
    pub terrace_share: f64,
    /// Lateral reach in metres at the surface of the domain warp that bends the shape noise's
    /// features (D48): the octaves after the first sample the direction shifted by up to this
    /// distance; 0 disables the warp and its kernel call. Design default 300.0 (5 % of the
    /// default 6 km wavelength), the largest tried that keeps the cold chunk medians within 15 %
    /// of the M3 close. Range [`TerrainParams::WARP_RANGE_M`].
    pub warp_m: f64,
    /// Wavelength of the patch noise kernel (D49, D58): the detail patches of the height noise
    /// read it at this wavelength; the ground cover's broad noise rescales it to its own fixed
    /// 2.5 km (M4.8), so the cover does not depend on it. Design default 60.0.
    /// Range [`TerrainParams::PATCH_WAVELENGTH_RANGE_M`].
    pub patch_wavelength_m: f64,
    /// How readily soil, rock and scree show through the biome surface (D49, D58, M4.8): the
    /// exposure potentials of slope, shape and dryness are scaled by `0.65 + patch_share`, so the
    /// default gives them their tuned edges; 0 disables the exposure. Design default 0.35.
    /// Range [`TerrainParams::UNIT_RANGE`].
    pub patch_share: f64,
    /// Height above the nearest drainage (HAND) at which the riparian wetness of the ground
    /// moisture has fallen to a half (D58): valley floors and shores stay green within about this
    /// height of the water. Design default 8.0. Range [`TerrainParams::RIPARIAN_HEIGHT_RANGE_M`].
    pub riparian_height_m: f64,
    /// Share of the dryness the riparian wetness removes next to water (D58): 1 makes the ground
    /// at the water saturated whatever the climate. Design default 0.85.
    /// Range [`TerrainParams::UNIT_RANGE`].
    pub riparian_gain: f64,
    /// Ground moisture at which the ground is fully moist for the exposure (D58, M4.8): bare earth
    /// has closed under grass and rock keeps its moist share (steep crests stay rock in any
    /// climate); drier ground shows more of both. Design default 0.85.
    /// Range [`TerrainParams::PATCH_CLOSE_RANGE`].
    pub patch_moisture_close: f64,
    /// Height above the nearest drainage under which wet, flat ground reads as marsh (D58): mud
    /// blends into the grass. 0 disables marsh. Design default 3.0.
    /// Range [`TerrainParams::MARSH_HEIGHT_RANGE_M`].
    pub marsh_hand_m: f64,
    /// Slope (rise over run) under which no soil, rock or gravel shows through the biome cover
    /// (D58, D63): gentle hills keep their grass whatever the noise; the exposure grows from here
    /// to `rock_slope`. Design default 0.2 (about 11 degrees).
    /// Range [`TerrainParams::EXPOSURE_SLOPE_RANGE`].
    pub exposure_slope_from: f64,
    /// Node spacing in metres of the height grid the ground cover reads its smoothed slope and
    /// its convexity from (D58, D63): the grid of the level whose voxels are nearest this size,
    /// or the vertex's own level where that is coarser, so crests and spurs are measured over
    /// about twice this distance and the detail noise's bumps do not count. Every vertex level up
    /// to that grid's reads the same grid, so the cover does not change with a chunk's level
    /// there (M4.8). Design default 64.0 (levels 0 to 6 at 1 m voxels).
    /// Range [`TerrainParams::EXPOSURE_CREST_RANGE_M`].
    pub exposure_crest_m: f64,
    /// Convexity at which a crest or a spur is fully exposed and a hollow fully covered (D58,
    /// D63), in slope units: the mean fall of the grid from a node to its four neighbours over
    /// their distance (a ridge with flanks of slope `s` has `s / 2`). Design default 0.07, the
    /// 95th percentile on slopes over 0.15 of the 600 km planet at the default 64 m grid (0.03
    /// was the 94th at the 16 m grid of D58).
    /// Range [`TerrainParams::EXPOSURE_CONVEXITY_RANGE`].
    pub exposure_convexity_full: f64,
    /// Height above a river's water surface under which its banks are saturated (D58): the ground
    /// moisture reaches 1 at the water and returns to the climate and riparian value at this
    /// height (and within a few half widths of the channel), so a bank reads wet in any climate.
    /// 0 disables. Design default 1.0.
    /// Range [`TerrainParams::WET_BANK_HEIGHT_RANGE_M`].
    pub wet_bank_height_m: f64,
    /// Vertical period of the rock strata that modulate the detail noise on steep rock (D49); 0
    /// disables the strata. Design default 12.0. Range [`TerrainParams::STRATA_RANGE_M`].
    pub strata_m: f64,
    /// Lateral amplitude of the river meanders as a share of the valley half width (D50).
    /// Design default 0.35. Range [`TerrainParams::SHARE_RANGE`].
    pub meander_share: f64,
    /// Wavelength of the meanders in river widths (D50; about 11 in nature). Design default
    /// 11.0. Range [`TerrainParams::MEANDER_WAVELENGTH_RANGE_WIDTHS`].
    pub meander_wavelength_widths: f64,
    /// Relative variation of the river width along a reach; the depth varies inversely, so
    /// narrow reaches are pools and wide ones riffles (D50). Design default 0.3.
    /// Range [`TerrainParams::SHARE_RANGE`].
    pub width_variation: f64,
    /// Share of the valley half width beyond the channel that is a flat floodplain at the river
    /// level (D50). Design default 0.3. Range [`TerrainParams::SHARE_RANGE`].
    pub floodplain_share: f64,
    /// Shortest meander wavelength in metres whatever the river width (D52): a stream a few
    /// metres wide would otherwise meander faster than the centreline's pieces can follow, so the
    /// wavelength is the larger of `meander_wavelength_widths` widths and this floor. Design
    /// default 200.0 (scaled with the radius like `river_width_cap_m`). Range
    /// [`TerrainParams::MEANDER_MIN_WAVELENGTH_RANGE_M`].
    pub meander_min_wavelength_m: f64,
    /// Slope (drop per metre along the valley) from which a reach is a cascade (D53): straight,
    /// narrow and deep with sills and pools. Design default 0.04. Range
    /// [`TerrainParams::CASCADE_SLOPE_RANGE`]; must exceed `riffle_slope`.
    pub cascade_slope: f64,
    /// Slope from which a reach is a riffle and pool sequence instead of meandering (D53). Design
    /// default 0.02. Range [`TerrainParams::RIFFLE_SLOPE_RANGE`]; must stay under `cascade_slope`.
    pub riffle_slope: f64,
    /// Coefficient `c` of the braiding threshold `S > c Q^-0.44` (Leopold and Wolman 1957, `Q` in
    /// cubic metres per second), above which a reach under the cascade slope is braided (D53).
    /// Design default 0.0125. Range [`TerrainParams::BRAID_COEFFICIENT_RANGE`].
    pub braid_slope_coefficient: f64,
    /// Slope from which a cascade's sills merge into waterfalls (D52, D53): from `cascade_slope`
    /// the sills give way smoothly to fewer, larger steps that take the drop of four sills each
    /// over a near vertical riser, with a plunge pool scoured below; at this slope and above
    /// every step is a fall. Design default 0.08. Range [`TerrainParams::WATERFALL_SLOPE_RANGE`];
    /// must exceed `cascade_slope`.
    pub waterfall_slope: f64,
    /// Spacing of the sills of a cascade in river widths (D53). Design default 5.0. Range
    /// [`TerrainParams::CASCADE_STEP_RANGE_WIDTHS`].
    pub cascade_step_widths: f64,
    /// Smallest depth in metres the carve gives a river channel (D52): the atlas depth of a
    /// threshold stream is a few decimetres, which a 1 m node grid cannot hold as visible water.
    /// The carved bed lies at least this far under the water level wherever the channel is
    /// represented at all. Design default 0.6 (scaled with the square root of the radius). Range
    /// [`TerrainParams::RIVER_MIN_DEPTH_RANGE_M`].
    pub river_min_depth_m: f64,
    /// Rise over run of a river valley's sides beyond the floodplain, and the steepest slope of
    /// the band in which the valley floor meets the natural ground (D52): the band widens with
    /// the height it bridges (the shape noise faded towards the river, the ground cut down to the
    /// valley), so a stream a few metres wide beside a hill or a hollow a hundred metres deep
    /// gets a valley side or an embankment at this slope instead of a wall. Design default 0.35
    /// (about 19 degrees). Range [`TerrainParams::VALLEY_SIDE_SLOPE_RANGE`].
    pub valley_side_slope: f64,
    /// Widest the band of `valley_side_slope` grows beyond the floodplain, in metres; a height
    /// difference over `valley_side_slope` times this (about two thirds of it) is bridged more
    /// steeply. Bounds how far from a river the carve reaches and so its cost. Design default
    /// 600.0 (scaled with the radius). Range [`TerrainParams::VALLEY_REACH_RANGE_M`].
    pub valley_reach_max_m: f64,
    /// Narrowest river, in metres of atlas width, that braids (D53): the braiding slope of
    /// Leopold and Wolman holds for a gravel bed, which a stream a few metres wide does not
    /// build into a braid plain, so narrower reaches over the braiding slope meander. Design
    /// default 20.0 (scaled with the radius). Range [`TerrainParams::BRAID_MIN_WIDTH_RANGE_M`].
    pub braid_min_width_m: f64,
    /// Width in metres of the smooth minimum that joins the carves of two rivers where their
    /// valleys meet (D52): the spur between a tributary and the river it joins is rounded by at
    /// most a quarter of this instead of ending in a sharp crease, and never lowered under the
    /// higher of the two water levels plus the freeboard, so no new water shows outside the
    /// corridors. 0 gives the hard minimum. Design default 16.0 (scaled with the square root of
    /// the radius). Range [`TerrainParams::CONFLUENCE_BLEND_RANGE_M`].
    pub confluence_blend_m: f64,
    /// Bank asymmetry of a bend (0 straight, 1 a bend of four widths radius, D50) from which the
    /// inside of a meander is a sand point bar and the outside a cut bank that keeps the land
    /// cover down to the water (D57). Design default 0.3. Range [`TerrainParams::UNIT_RANGE`].
    pub point_bar_bend: f64,
    /// Depth scale of the coarsest gullies of the erosion filter (D54) where the atlas roughness
    /// is 1; plains get `plains_roughness` of it like the shape noise, and each finer octave
    /// half. Near crests the gullies cut up to twice this under the shaped ground, near valley
    /// floors the spurs stand as much above it; flat ground does not move. 0 disables the filter
    /// and gives the terrain of D48 bit for bit. Scales with the relief (the square root of the
    /// radius). Design default 80.0. Range [`TerrainParams::EROSION_AMPLITUDE_RANGE_M`].
    pub erosion_amplitude_m: f64,
    /// Spacing of the coarsest gullies of the erosion filter (D54); each further octave halves
    /// it. Scales with the square root of the radius like `wavelength_m`, so the gullies keep
    /// their steepness. Design default 1600.0 (under the 1.84 km atlas cell of the design
    /// planet). Range [`TerrainParams::EROSION_WAVELENGTH_RANGE_M`].
    pub erosion_wavelength_m: f64,
    /// Octaves of the erosion filter (D54). Design default 4 (1,600 m down to 200 m): a 100 m
    /// octave would put the level gap of levels 2 to 4 on the real atlas over the two voxel slab
    /// skip of D26. Range [`TerrainParams::EROSION_OCTAVES_RANGE`].
    pub erosion_octaves: u32,
    /// Sharpness of the gully bottoms (D54): 0 gives rounded gullies (the cosine of the stripe
    /// wave), 1 narrow V gullies with a bottom rounded over 0.6 radians of phase either side;
    /// spurs stay rounded. Design default 0.5 (0.6 put the level gap estimate of the hand made
    /// river atlas over the slab skip at level 6). Range [`TerrainParams::UNIT_RANGE`].
    pub erosion_sharpness: f64,
    /// Slope (rise over run) of the steering surface at which the gullies reach their full depth
    /// (D54); gentler ground fades towards the fade target and under a fifth of it grows none, so
    /// plains and broad crests stay calm. Design default 0.2 (11 degrees). Range
    /// [`TerrainParams::EROSION_SLOPE_RANGE`].
    pub erosion_slope: f64,
    /// Height above the nearest drainage (the atlas HAND) under which the gullies fade out on
    /// valley floors, shores and lake beds (D54). Scales with the relief. Design default 30.0.
    /// Range [`TerrainParams::EROSION_FLOOR_RANGE_M`].
    pub erosion_floor_hand_m: f64,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            voxel_size_m: 1.0,
            seed: 1,
            lod_levels: 14,
            lod_radius_chunks: 4.0,
            lod_hysteresis_chunks: 1.0,
            lod_lead_s: 0.5,
            lod_fade_s: 0.3,
            origin_rebase_m: 4000.0,
            lighting: LightingParams::default(),
            quality: Some(QualityPreset::High),
            display: DisplayParams::default(),
        }
    }
}

impl Default for LightingParams {
    fn default() -> Self {
        Self {
            shadow_cascades: 3,
            shadow_map_size: 2048,
            shadow_splits_m: [20.0, 150.0, 1000.0],
            shadow_altitude_split_factors: [1.5, 8.0, 40.0],
            shadow_distance_max_m: 8000.0,
            shadow_caster_reach_m: 4000.0,
            shadow_fade_m: [3000.0, 6000.0],
            ao_radius_m: 2.0,
            ao_fade_m: 150.0,
            bloom_intensity: 0.04,
            exposure_range_ev: [-3.0, 14.0],
            night_adaptation: 0.75,
            adaptation_s: [1.0, 3.0],
            star_count: 6000,
            star_magnitude_limit: 6.5,
            albedo_variation: 0.12,
            detail_normal_strength: 0.5,
            half_res_ambient: true,
            vegetation_range_m: 1000.0,
            ground_plant_range_m: 250.0,
            ground_plant_full_m: 65.0,
            shrub_range_m: 250.0,
            shrub_full_m: 130.0,
            vegetation_lod_m: 30.0,
            vegetation_shadow_cascades: 2,
            impostor_range_m: 3000.0,
            impostor_from_m: 100.0,
            canopy_relief: 1.0,
            ambient_occlusion: true,
            air: AirParams::default(),
        }
    }
}

impl LightingParams {
    /// Supported range of `shadow_cascades`.
    pub const SHADOW_CASCADES_RANGE: RangeInclusive<u32> = 0..=4;
    /// Supported range of `shadow_map_size`.
    pub const SHADOW_MAP_SIZE_RANGE: RangeInclusive<u32> = 512..=4096;
    /// Supported range of each of `shadow_splits_m`.
    pub const SHADOW_SPLIT_RANGE_M: RangeInclusive<f64> = 2.0..=20_000.0;
    /// Supported range of each of `shadow_altitude_split_factors`; 0 keeps the walker's split.
    pub const SHADOW_SPLIT_FACTOR_RANGE: RangeInclusive<f64> = 0.0..=1000.0;
    /// Supported range of `shadow_distance_max_m`.
    pub const SHADOW_DISTANCE_RANGE_M: RangeInclusive<f64> = 500.0..=50_000.0;
    /// Supported range of `shadow_caster_reach_m`.
    pub const SHADOW_CASTER_REACH_RANGE_M: RangeInclusive<f64> = 0.0..=50_000.0;
    /// Supported range of each of `shadow_fade_m`.
    pub const SHADOW_FADE_RANGE_M: RangeInclusive<f64> = 0.0..=100_000.0;
    /// Supported range of `ao_radius_m`.
    pub const AO_RADIUS_RANGE_M: RangeInclusive<f64> = 0.25..=16.0;
    /// Supported range of `ao_fade_m`.
    pub const AO_FADE_RANGE_M: RangeInclusive<f64> = 10.0..=2000.0;
    /// Supported range of `bloom_intensity` and `night_adaptation`.
    pub const UNIT_RANGE: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of each of `exposure_range_ev`.
    pub const EXPOSURE_RANGE_EV: RangeInclusive<f64> = -20.0..=24.0;
    /// Supported range of each of `adaptation_s`.
    pub const ADAPTATION_RANGE_S: RangeInclusive<f64> = 0.01..=60.0;
    /// Supported range of `star_count`.
    pub const STAR_COUNT_RANGE: RangeInclusive<u32> = 0..=50_000;
    /// Supported range of `star_magnitude_limit`.
    pub const STAR_MAGNITUDE_RANGE: RangeInclusive<f64> = 0.0..=10.0;
    /// Supported range of `albedo_variation`.
    pub const ALBEDO_VARIATION_RANGE: RangeInclusive<f64> = 0.0..=0.5;
    /// Supported range of `detail_normal_strength`.
    pub const DETAIL_NORMAL_RANGE: RangeInclusive<f64> = 0.0..=2.0;
    /// Supported range of `vegetation_range_m`.
    pub const VEGETATION_RANGE_M: RangeInclusive<f64> = 0.0..=5000.0;
    /// Supported range of `ground_plant_range_m` and `shrub_range_m`.
    pub const GROUND_PLANT_RANGE_M: RangeInclusive<f64> = 0.0..=1000.0;
    /// Supported range of `ground_plant_full_m` and `shrub_full_m`.
    pub const GROUND_PLANT_FULL_RANGE_M: RangeInclusive<f64> = 5.0..=500.0;
    /// Supported range of `vegetation_lod_m`.
    pub const VEGETATION_LOD_RANGE_M: RangeInclusive<f64> = 5.0..=500.0;
    /// Supported range of `impostor_range_m`.
    pub const IMPOSTOR_RANGE_M: RangeInclusive<f64> = 0.0..=8000.0;
    /// Supported range of `impostor_from_m`.
    pub const IMPOSTOR_FROM_RANGE_M: RangeInclusive<f64> = 20.0..=1000.0;
    /// Supported range of `canopy_relief`.
    pub const CANOPY_RELIEF_RANGE: RangeInclusive<f64> = 0.0..=2.0;

    /// Checks every field against its supported range and the orderings the fields document.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let u32_range = |r: &RangeInclusive<u32>| f64::from(*r.start())..=f64::from(*r.end());
        check(
            "lighting.shadow_cascades",
            f64::from(self.shadow_cascades),
            &u32_range(&Self::SHADOW_CASCADES_RANGE),
        )?;
        check(
            "lighting.shadow_map_size",
            f64::from(self.shadow_map_size),
            &u32_range(&Self::SHADOW_MAP_SIZE_RANGE),
        )?;
        if !self.shadow_map_size.is_power_of_two() {
            return Err(ConfigError::NotPowerOfTwo {
                field: "lighting.shadow_map_size",
                value: f64::from(self.shadow_map_size),
            });
        }
        for split in self.shadow_splits_m {
            check(
                "lighting.shadow_splits_m",
                split,
                &Self::SHADOW_SPLIT_RANGE_M,
            )?;
        }
        for pair in self.shadow_splits_m.windows(2) {
            check_order("lighting.shadow_splits_m", pair[0], pair[1], true)?;
        }
        for factor in self.shadow_altitude_split_factors {
            check(
                "lighting.shadow_altitude_split_factors",
                factor,
                &Self::SHADOW_SPLIT_FACTOR_RANGE,
            )?;
        }
        for pair in self.shadow_altitude_split_factors.windows(2) {
            check_order(
                "lighting.shadow_altitude_split_factors",
                pair[0],
                pair[1],
                false,
            )?;
        }
        check(
            "lighting.shadow_distance_max_m",
            self.shadow_distance_max_m,
            &Self::SHADOW_DISTANCE_RANGE_M,
        )?;
        check(
            "lighting.shadow_caster_reach_m",
            self.shadow_caster_reach_m,
            &Self::SHADOW_CASTER_REACH_RANGE_M,
        )?;
        for fade in self.shadow_fade_m {
            check("lighting.shadow_fade_m", fade, &Self::SHADOW_FADE_RANGE_M)?;
        }
        check_order(
            "lighting.shadow_fade_m",
            self.shadow_fade_m[0],
            self.shadow_fade_m[1],
            true,
        )?;
        check(
            "lighting.ao_radius_m",
            self.ao_radius_m,
            &Self::AO_RADIUS_RANGE_M,
        )?;
        check("lighting.ao_fade_m", self.ao_fade_m, &Self::AO_FADE_RANGE_M)?;
        check(
            "lighting.bloom_intensity",
            self.bloom_intensity,
            &Self::UNIT_RANGE,
        )?;
        for ev in self.exposure_range_ev {
            check("lighting.exposure_range_ev", ev, &Self::EXPOSURE_RANGE_EV)?;
        }
        check_order(
            "lighting.exposure_range_ev",
            self.exposure_range_ev[0],
            self.exposure_range_ev[1],
            true,
        )?;
        check(
            "lighting.night_adaptation",
            self.night_adaptation,
            &Self::UNIT_RANGE,
        )?;
        for seconds in self.adaptation_s {
            check("lighting.adaptation_s", seconds, &Self::ADAPTATION_RANGE_S)?;
        }
        check(
            "lighting.star_count",
            f64::from(self.star_count),
            &u32_range(&Self::STAR_COUNT_RANGE),
        )?;
        check(
            "lighting.star_magnitude_limit",
            self.star_magnitude_limit,
            &Self::STAR_MAGNITUDE_RANGE,
        )?;
        check(
            "lighting.albedo_variation",
            self.albedo_variation,
            &Self::ALBEDO_VARIATION_RANGE,
        )?;
        check(
            "lighting.detail_normal_strength",
            self.detail_normal_strength,
            &Self::DETAIL_NORMAL_RANGE,
        )?;
        check(
            "lighting.vegetation_range_m",
            self.vegetation_range_m,
            &Self::VEGETATION_RANGE_M,
        )?;
        for (name, value, range) in [
            (
                "lighting.ground_plant_range_m",
                self.ground_plant_range_m,
                &Self::GROUND_PLANT_RANGE_M,
            ),
            (
                "lighting.ground_plant_full_m",
                self.ground_plant_full_m,
                &Self::GROUND_PLANT_FULL_RANGE_M,
            ),
            (
                "lighting.shrub_range_m",
                self.shrub_range_m,
                &Self::GROUND_PLANT_RANGE_M,
            ),
            (
                "lighting.shrub_full_m",
                self.shrub_full_m,
                &Self::GROUND_PLANT_FULL_RANGE_M,
            ),
        ] {
            check(name, value, range)?;
        }
        check(
            "lighting.vegetation_lod_m",
            self.vegetation_lod_m,
            &Self::VEGETATION_LOD_RANGE_M,
        )?;
        check(
            "lighting.impostor_range_m",
            self.impostor_range_m,
            &Self::IMPOSTOR_RANGE_M,
        )?;
        check(
            "lighting.impostor_from_m",
            self.impostor_from_m,
            &Self::IMPOSTOR_FROM_RANGE_M,
        )?;
        check(
            "lighting.canopy_relief",
            self.canopy_relief,
            &Self::CANOPY_RELIEF_RANGE,
        )?;
        check(
            "lighting.vegetation_shadow_cascades",
            f64::from(self.vegetation_shadow_cascades),
            &u32_range(&Self::SHADOW_CASCADES_RANGE),
        )?;
        self.air.validate()
    }
}

impl Default for PhysicalAtmosphere {
    fn default() -> Self {
        Self {
            surface_pressure_pa: 101_325.0,
            gravity_m_s2: 9.806_65,
            temperature_k: 288.15,
            molar_mass_kg_mol: 0.028_964_4,
            aerosol_optical_depth: 0.022,
            ozone_column_du: 300.0,
        }
    }
}

impl Default for PlanetParams {
    fn default() -> Self {
        Self {
            radius_km: 600.0,
            surface_gravity_m_s2: 9.81,
            rotation_period_s: 3600.0,
            axial_tilt_deg: 15.0,
            age_gyr: 4.5,
            tectonic_activity: 1.0,
            terrain: TerrainParams::default(),
            atlas: AtlasParams::default(),
            atmosphere: AtmosphereParams::default(),
            flora: FloraParams::default(),
        }
    }
}

impl Default for AtlasParams {
    fn default() -> Self {
        Self {
            cells_per_face: 512,
            plate_count: 12,
            ocean_fraction: 0.62,
            relief_m: 4000.0,
            ocean_depth_m: 3000.0,
            erosion_steps: 120,
            erosion_strength: 0.5,
            river_area_km2: 40.0,
            equator_temperature_c: 30.0,
            pole_temperature_c: -15.0,
            lapse_rate_c_per_km: 6.5,
            moisture_range_km: 800.0,
            snow_temperature_c: -6.0,
            precipitation_m: 3.0,
            precipitation_erosion: 0.6,
            province_spacing_km: 200.0,
            landmark_density: 1.0,
            monolith_height_m: 450.0,
            arch_span_m: 90.0,
            canyon_depth_m: 1500.0,
            mesa_height_m: 350.0,
            volcano_height_m: 5500.0,
            crater_flux: 1.0,
            lake_runoff_share: 0.5,
            lake_evaporation: 1.0,
            playa_share: 0.12,
            lake_ice_temperature_c: -3.0,
        }
    }
}

impl AtlasParams {
    /// Supported range of `precipitation_m`.
    pub const PRECIPITATION_RANGE_M: RangeInclusive<f64> = 0.1..=20.0;
    /// Supported range of `cells_per_face`.
    pub const CELLS_PER_FACE_RANGE: RangeInclusive<u32> = 64..=2048;
    /// Supported range of `plate_count`.
    pub const PLATE_COUNT_RANGE: RangeInclusive<u32> = 4..=64;
    /// Supported range of `ocean_fraction`.
    pub const OCEAN_FRACTION_RANGE: RangeInclusive<f64> = 0.0..=0.95;
    /// Supported range of `relief_m`.
    pub const RELIEF_RANGE_M: RangeInclusive<f64> = 100.0..=12_000.0;
    /// Supported range of `ocean_depth_m`.
    pub const OCEAN_DEPTH_RANGE_M: RangeInclusive<f64> = 100.0..=10_000.0;
    /// Supported range of `erosion_steps`.
    pub const EROSION_STEPS_RANGE: RangeInclusive<u32> = 0..=2000;
    /// Supported range of `erosion_strength`.
    pub const UNIT_RANGE: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of `river_area_km2`.
    pub const RIVER_AREA_RANGE_KM2: RangeInclusive<f64> = 1.0e-4..=1.0e6;
    /// Supported range of `equator_temperature_c`, `pole_temperature_c`, `snow_temperature_c` and
    /// `lake_ice_temperature_c`.
    pub const TEMPERATURE_RANGE_C: RangeInclusive<f64> = -150.0..=100.0;
    /// Supported range of `lapse_rate_c_per_km`.
    pub const LAPSE_RATE_RANGE_C_PER_KM: RangeInclusive<f64> = 0.0..=20.0;
    /// Supported range of `moisture_range_km`.
    pub const MOISTURE_RANGE_RANGE_KM: RangeInclusive<f64> = 1.0..=1.0e5;
    /// Supported range of `province_spacing_km`.
    pub const PROVINCE_SPACING_RANGE_KM: RangeInclusive<f64> = 20.0..=3000.0;
    /// Supported range of `landmark_density`.
    pub const LANDMARK_DENSITY_RANGE: RangeInclusive<f64> = 0.0..=4.0;
    /// Supported range of `monolith_height_m`.
    pub const MONOLITH_HEIGHT_RANGE_M: RangeInclusive<f64> = 50.0..=2000.0;
    /// Supported range of `arch_span_m`.
    pub const ARCH_SPAN_RANGE_M: RangeInclusive<f64> = 20.0..=300.0;
    /// Supported range of `canyon_depth_m`.
    pub const CANYON_DEPTH_RANGE_M: RangeInclusive<f64> = 100.0..=4000.0;
    /// Supported range of `mesa_height_m`.
    pub const MESA_HEIGHT_RANGE_M: RangeInclusive<f64> = 30.0..=1500.0;
    /// Supported range of `volcano_height_m`.
    pub const VOLCANO_HEIGHT_RANGE_M: RangeInclusive<f64> = 500.0..=15000.0;
    /// Supported range of `crater_flux`.
    pub const CRATER_FLUX_RANGE: RangeInclusive<f64> = 0.0..=10.0;
    /// Supported range of `lake_runoff_share`.
    pub const LAKE_RUNOFF_SHARE_RANGE: RangeInclusive<f64> = 0.05..=1.0;
    /// Supported range of `lake_evaporation`.
    pub const LAKE_EVAPORATION_RANGE: RangeInclusive<f64> = 0.0..=5.0;
    /// Supported range of `playa_share`.
    pub const PLAYA_SHARE_RANGE: RangeInclusive<f64> = 0.0..=0.5;

    /// Checks every field against its supported range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let u32_range = |r: &RangeInclusive<u32>| f64::from(*r.start())..=f64::from(*r.end());
        check(
            "atlas.cells_per_face",
            f64::from(self.cells_per_face),
            &u32_range(&Self::CELLS_PER_FACE_RANGE),
        )?;
        check(
            "atlas.plate_count",
            f64::from(self.plate_count),
            &u32_range(&Self::PLATE_COUNT_RANGE),
        )?;
        check(
            "atlas.ocean_fraction",
            self.ocean_fraction,
            &Self::OCEAN_FRACTION_RANGE,
        )?;
        check("atlas.relief_m", self.relief_m, &Self::RELIEF_RANGE_M)?;
        check(
            "atlas.ocean_depth_m",
            self.ocean_depth_m,
            &Self::OCEAN_DEPTH_RANGE_M,
        )?;
        check(
            "atlas.erosion_steps",
            f64::from(self.erosion_steps),
            &u32_range(&Self::EROSION_STEPS_RANGE),
        )?;
        check(
            "atlas.erosion_strength",
            self.erosion_strength,
            &Self::UNIT_RANGE,
        )?;
        check(
            "atlas.river_area_km2",
            self.river_area_km2,
            &Self::RIVER_AREA_RANGE_KM2,
        )?;
        check(
            "atlas.equator_temperature_c",
            self.equator_temperature_c,
            &Self::TEMPERATURE_RANGE_C,
        )?;
        check(
            "atlas.pole_temperature_c",
            self.pole_temperature_c,
            &Self::TEMPERATURE_RANGE_C,
        )?;
        check(
            "atlas.lapse_rate_c_per_km",
            self.lapse_rate_c_per_km,
            &Self::LAPSE_RATE_RANGE_C_PER_KM,
        )?;
        check(
            "atlas.moisture_range_km",
            self.moisture_range_km,
            &Self::MOISTURE_RANGE_RANGE_KM,
        )?;
        check(
            "atlas.snow_temperature_c",
            self.snow_temperature_c,
            &Self::TEMPERATURE_RANGE_C,
        )?;
        check(
            "atlas.precipitation_m",
            self.precipitation_m,
            &Self::PRECIPITATION_RANGE_M,
        )?;
        check(
            "atlas.precipitation_erosion",
            self.precipitation_erosion,
            &Self::UNIT_RANGE,
        )?;
        check(
            "atlas.province_spacing_km",
            self.province_spacing_km,
            &Self::PROVINCE_SPACING_RANGE_KM,
        )?;
        check(
            "atlas.landmark_density",
            self.landmark_density,
            &Self::LANDMARK_DENSITY_RANGE,
        )?;
        check(
            "atlas.monolith_height_m",
            self.monolith_height_m,
            &Self::MONOLITH_HEIGHT_RANGE_M,
        )?;
        check(
            "atlas.arch_span_m",
            self.arch_span_m,
            &Self::ARCH_SPAN_RANGE_M,
        )?;
        check(
            "atlas.canyon_depth_m",
            self.canyon_depth_m,
            &Self::CANYON_DEPTH_RANGE_M,
        )?;
        check(
            "atlas.mesa_height_m",
            self.mesa_height_m,
            &Self::MESA_HEIGHT_RANGE_M,
        )?;
        check(
            "atlas.volcano_height_m",
            self.volcano_height_m,
            &Self::VOLCANO_HEIGHT_RANGE_M,
        )?;
        check(
            "atlas.crater_flux",
            self.crater_flux,
            &Self::CRATER_FLUX_RANGE,
        )?;
        check(
            "atlas.lake_runoff_share",
            self.lake_runoff_share,
            &Self::LAKE_RUNOFF_SHARE_RANGE,
        )?;
        check(
            "atlas.lake_evaporation",
            self.lake_evaporation,
            &Self::LAKE_EVAPORATION_RANGE,
        )?;
        check(
            "atlas.playa_share",
            self.playa_share,
            &Self::PLAYA_SHARE_RANGE,
        )?;
        check(
            "atlas.lake_ice_temperature_c",
            self.lake_ice_temperature_c,
            &Self::TEMPERATURE_RANGE_C,
        )
    }
}

impl Default for AtmosphereParams {
    fn default() -> Self {
        Self {
            height_fraction: 0.1,
            rayleigh_optical_depth: [0.0464, 0.1085, 0.2648],
            rayleigh_scale_height_fraction: 0.08,
            mie_scattering_optical_depth: 0.02,
            mie_absorption_optical_depth: 0.002,
            mie_scale_height_fraction: 0.012,
            mie_asymmetry: 0.8,
            ozone_optical_depth: [0.00975, 0.0282, 0.00128],
            ozone_centre_fraction: 0.25,
            ozone_width_fraction: 0.3,
            ground_albedo: [0.3, 0.3, 0.3],
            mie_tint: [1.0, 1.0, 1.0],
            night_radiance: [8.0e-7, 1.33e-6, 3.0e-6],
            sky_ambient_scale: 1.0,
        }
    }
}

impl Default for TerrainParams {
    /// Design defaults for the 600 km M3 planet (D30, D32): shape noise of up to 500 m over 6 km
    /// wavelengths in eight octaves on rough ground and 40 m on plains, pale rock outcrops on slopes steeper than
    /// 0.6 (the Lay of the Land reference), 3 m beaches, rivers 4.6 m wide and 0.3 m deep at the
    /// threshold discharge (growing with its square root and the 0.4 power) in valleys eight times their width.
    fn default() -> Self {
        Self {
            relief_noise_m: 500.0,
            wavelength_m: 6000.0,
            octaves: 8,
            plains_roughness: 0.08,
            detail_amplitude_m: 3.0,
            detail_wavelength_m: 40.0,
            beach_height_m: 3.0,
            lake_beach_height_m: 0.8,
            lake_bed_noise: 0.1,
            lake_shelf_m: 1.5,
            lake_drop_m: 8.0,
            grass_depth_m: 1.5,
            soil_depth_m: 4.0,
            rock_slope: 0.6,
            river_width_coeff: 4.0,
            river_width_cap_m: 150.0,
            river_depth_coeff: 0.3,
            river_depth_cap_m: 25.0,
            valley_width_factor: 8.0,
            biome_band_c: 1.0,
            biome_band_moisture: 0.03,
            ridge_share: 0.7,
            terrace_share: 0.5,
            warp_m: 300.0,
            patch_wavelength_m: 60.0,
            patch_share: 0.35,
            riparian_height_m: 8.0,
            riparian_gain: 0.85,
            patch_moisture_close: 0.85,
            marsh_hand_m: 3.0,
            exposure_slope_from: 0.2,
            exposure_crest_m: 64.0,
            exposure_convexity_full: 0.07,
            wet_bank_height_m: 1.0,
            strata_m: 12.0,
            meander_share: 0.35,
            meander_wavelength_widths: 11.0,
            width_variation: 0.3,
            floodplain_share: 0.3,
            meander_min_wavelength_m: 200.0,
            cascade_slope: 0.04,
            riffle_slope: 0.02,
            braid_slope_coefficient: 0.0125,
            waterfall_slope: 0.08,
            cascade_step_widths: 5.0,
            river_min_depth_m: 0.6,
            valley_side_slope: 0.35,
            valley_reach_max_m: 600.0,
            braid_min_width_m: 20.0,
            confluence_blend_m: 16.0,
            point_bar_bend: 0.3,
            erosion_amplitude_m: 80.0,
            erosion_wavelength_m: 1600.0,
            erosion_octaves: 4,
            erosion_sharpness: 0.5,
            erosion_slope: 0.2,
            erosion_floor_hand_m: 30.0,
        }
    }
}

impl TerrainParams {
    /// Supported range of `relief_noise_m`.
    pub const AMPLITUDE_RANGE_M: RangeInclusive<f64> = 0.0..=5000.0;
    /// Supported range of `wavelength_m`.
    pub const WAVELENGTH_RANGE_M: RangeInclusive<f64> = 16.0..=100_000.0;
    /// Supported range of `octaves`.
    pub const OCTAVES_RANGE: RangeInclusive<u32> = 1..=12;
    /// Supported range of `plains_roughness`.
    pub const UNIT_RANGE: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of `detail_amplitude_m`.
    pub const DETAIL_AMPLITUDE_RANGE_M: RangeInclusive<f64> = 0.0..=64.0;
    /// Supported range of `detail_wavelength_m`.
    pub const DETAIL_WAVELENGTH_RANGE_M: RangeInclusive<f64> = 1.0..=1000.0;
    /// Supported range of `beach_height_m` and `lake_beach_height_m`.
    pub const BEACH_HEIGHT_RANGE_M: RangeInclusive<f64> = 0.0..=100.0;
    /// Supported range of `lake_shelf_m`.
    pub const LAKE_SHELF_RANGE_M: RangeInclusive<f64> = 0.0..=20.0;
    /// Supported range of `lake_drop_m`.
    pub const LAKE_DROP_RANGE_M: RangeInclusive<f64> = 0.0..=50.0;
    /// Supported range of `grass_depth_m` and `soil_depth_m`.
    pub const SOIL_DEPTH_RANGE_M: RangeInclusive<f64> = 0.0..=64.0;
    /// Supported range of `rock_slope`.
    pub const ROCK_SLOPE_RANGE: RangeInclusive<f64> = 0.1..=10.0;
    /// Supported range of `river_width_cap_m`.
    pub const RIVER_WIDTH_RANGE_M: RangeInclusive<f64> = 1.0..=2000.0;
    /// Supported range of `river_width_coeff`.
    pub const RIVER_WIDTH_COEFF_RANGE: RangeInclusive<f64> = 0.5..=20.0;
    /// Supported range of `river_depth_coeff`.
    pub const RIVER_DEPTH_COEFF_RANGE: RangeInclusive<f64> = 0.02..=3.0;
    /// Supported range of `river_depth_cap_m`.
    pub const RIVER_DEPTH_RANGE_M: RangeInclusive<f64> = 0.1..=500.0;
    /// Supported range of `valley_width_factor`.
    pub const VALLEY_WIDTH_FACTOR_RANGE: RangeInclusive<f64> = 2.0..=100.0;
    /// Supported range of `biome_band_c`; 0 keeps the hard border.
    pub const BIOME_BAND_RANGE_C: RangeInclusive<f64> = 0.0..=10.0;
    /// Supported range of `biome_band_moisture`; 0 keeps the hard border.
    pub const BIOME_BAND_MOISTURE_RANGE: RangeInclusive<f64> = 0.0..=0.5;
    /// Supported range of `warp_m`.
    pub const WARP_RANGE_M: RangeInclusive<f64> = 0.0..=5000.0;
    /// Supported range of `patch_wavelength_m`.
    pub const PATCH_WAVELENGTH_RANGE_M: RangeInclusive<f64> = 4.0..=2000.0;
    /// Supported range of `riparian_height_m`.
    pub const RIPARIAN_HEIGHT_RANGE_M: RangeInclusive<f64> = 1.0..=100.0;
    /// Supported range of `patch_moisture_close`.
    pub const PATCH_CLOSE_RANGE: RangeInclusive<f64> = 0.1..=1.0;
    /// Supported range of `marsh_hand_m`.
    pub const MARSH_HEIGHT_RANGE_M: RangeInclusive<f64> = 0.0..=50.0;
    /// Supported range of `exposure_slope_from`.
    pub const EXPOSURE_SLOPE_RANGE: RangeInclusive<f64> = 0.0..=2.0;
    /// Supported range of `exposure_crest_m`.
    pub const EXPOSURE_CREST_RANGE_M: RangeInclusive<f64> = 1.0..=1024.0;
    /// Supported range of `exposure_convexity_full`.
    pub const EXPOSURE_CONVEXITY_RANGE: RangeInclusive<f64> = 0.005..=1.0;
    /// Supported range of `wet_bank_height_m`.
    pub const WET_BANK_HEIGHT_RANGE_M: RangeInclusive<f64> = 0.0..=20.0;
    /// Supported range of `strata_m`.
    pub const STRATA_RANGE_M: RangeInclusive<f64> = 0.0..=500.0;
    /// Supported range of `meander_share`, `width_variation` and `floodplain_share`.
    pub const SHARE_RANGE: RangeInclusive<f64> = 0.0..=0.9;
    /// Supported range of `meander_wavelength_widths`.
    pub const MEANDER_WAVELENGTH_RANGE_WIDTHS: RangeInclusive<f64> = 2.0..=50.0;
    /// Supported range of `meander_min_wavelength_m`.
    pub const MEANDER_MIN_WAVELENGTH_RANGE_M: RangeInclusive<f64> = 1.0..=5000.0;
    /// Supported range of `cascade_slope`.
    pub const CASCADE_SLOPE_RANGE: RangeInclusive<f64> = 0.01..=0.3;
    /// Supported range of `riffle_slope`.
    pub const RIFFLE_SLOPE_RANGE: RangeInclusive<f64> = 0.002..=0.1;
    /// Supported range of `braid_slope_coefficient`.
    pub const BRAID_COEFFICIENT_RANGE: RangeInclusive<f64> = 0.001..=0.1;
    /// Supported range of `river_min_depth_m`.
    pub const RIVER_MIN_DEPTH_RANGE_M: RangeInclusive<f64> = 0.0..=5.0;
    /// Supported range of `waterfall_slope`.
    pub const WATERFALL_SLOPE_RANGE: RangeInclusive<f64> = 0.02..=0.6;
    /// Supported range of `cascade_step_widths`.
    pub const CASCADE_STEP_RANGE_WIDTHS: RangeInclusive<f64> = 1.0..=30.0;
    /// Supported range of `valley_side_slope`.
    pub const VALLEY_SIDE_SLOPE_RANGE: RangeInclusive<f64> = 0.05..=2.0;
    /// Supported range of `valley_reach_max_m`.
    pub const VALLEY_REACH_RANGE_M: RangeInclusive<f64> = 10.0..=5000.0;
    /// Supported range of `braid_min_width_m`.
    pub const BRAID_MIN_WIDTH_RANGE_M: RangeInclusive<f64> = 1.0..=2000.0;
    /// Supported range of `confluence_blend_m`.
    pub const CONFLUENCE_BLEND_RANGE_M: RangeInclusive<f64> = 0.0..=100.0;
    /// Supported range of `erosion_amplitude_m`.
    pub const EROSION_AMPLITUDE_RANGE_M: RangeInclusive<f64> = 0.0..=1000.0;
    /// Supported range of `erosion_wavelength_m`.
    pub const EROSION_WAVELENGTH_RANGE_M: RangeInclusive<f64> = 32.0..=50_000.0;
    /// Supported range of `erosion_octaves`.
    pub const EROSION_OCTAVES_RANGE: RangeInclusive<u32> = 1..=8;
    /// Supported range of `erosion_slope`. Lower, the mask would reach towards the critical
    /// points of the steering surface, where its direction turns fastest and the stripes
    /// compress (0.05 put the level difference over the level gap estimate).
    pub const EROSION_SLOPE_RANGE: RangeInclusive<f64> = 0.1..=5.0;
    /// Supported range of `erosion_floor_hand_m`.
    pub const EROSION_FLOOR_RANGE_M: RangeInclusive<f64> = 1.0..=1000.0;

    /// Checks every field against its supported range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check(
            "terrain.biome_band_c",
            self.biome_band_c,
            &Self::BIOME_BAND_RANGE_C,
        )?;
        check(
            "terrain.biome_band_moisture",
            self.biome_band_moisture,
            &Self::BIOME_BAND_MOISTURE_RANGE,
        )?;
        check(
            "terrain.relief_noise_m",
            self.relief_noise_m,
            &Self::AMPLITUDE_RANGE_M,
        )?;
        check(
            "terrain.plains_roughness",
            self.plains_roughness,
            &Self::UNIT_RANGE,
        )?;
        check(
            "terrain.wavelength_m",
            self.wavelength_m,
            &Self::WAVELENGTH_RANGE_M,
        )?;
        check(
            "terrain.octaves",
            f64::from(self.octaves),
            &(f64::from(*Self::OCTAVES_RANGE.start())..=f64::from(*Self::OCTAVES_RANGE.end())),
        )?;
        check(
            "terrain.detail_amplitude_m",
            self.detail_amplitude_m,
            &Self::DETAIL_AMPLITUDE_RANGE_M,
        )?;
        check(
            "terrain.detail_wavelength_m",
            self.detail_wavelength_m,
            &Self::DETAIL_WAVELENGTH_RANGE_M,
        )?;
        check(
            "terrain.beach_height_m",
            self.beach_height_m,
            &Self::BEACH_HEIGHT_RANGE_M,
        )?;
        check(
            "terrain.lake_beach_height_m",
            self.lake_beach_height_m,
            &Self::BEACH_HEIGHT_RANGE_M,
        )?;
        check(
            "terrain.lake_bed_noise",
            self.lake_bed_noise,
            &Self::UNIT_RANGE,
        )?;
        check(
            "terrain.lake_shelf_m",
            self.lake_shelf_m,
            &Self::LAKE_SHELF_RANGE_M,
        )?;
        check(
            "terrain.lake_drop_m",
            self.lake_drop_m,
            &Self::LAKE_DROP_RANGE_M,
        )?;
        check(
            "terrain.grass_depth_m",
            self.grass_depth_m,
            &Self::SOIL_DEPTH_RANGE_M,
        )?;
        check(
            "terrain.soil_depth_m",
            self.soil_depth_m,
            &Self::SOIL_DEPTH_RANGE_M,
        )?;
        check(
            "terrain.rock_slope",
            self.rock_slope,
            &Self::ROCK_SLOPE_RANGE,
        )?;
        check(
            "terrain.river_width_coeff",
            self.river_width_coeff,
            &Self::RIVER_WIDTH_COEFF_RANGE,
        )?;
        check(
            "terrain.river_width_cap_m",
            self.river_width_cap_m,
            &Self::RIVER_WIDTH_RANGE_M,
        )?;
        check(
            "terrain.river_depth_coeff",
            self.river_depth_coeff,
            &Self::RIVER_DEPTH_COEFF_RANGE,
        )?;
        check(
            "terrain.river_depth_cap_m",
            self.river_depth_cap_m,
            &Self::RIVER_DEPTH_RANGE_M,
        )?;
        check(
            "terrain.valley_width_factor",
            self.valley_width_factor,
            &Self::VALLEY_WIDTH_FACTOR_RANGE,
        )?;
        check("terrain.ridge_share", self.ridge_share, &Self::UNIT_RANGE)?;
        check(
            "terrain.terrace_share",
            self.terrace_share,
            &Self::UNIT_RANGE,
        )?;
        check("terrain.warp_m", self.warp_m, &Self::WARP_RANGE_M)?;
        check(
            "terrain.patch_wavelength_m",
            self.patch_wavelength_m,
            &Self::PATCH_WAVELENGTH_RANGE_M,
        )?;
        check("terrain.patch_share", self.patch_share, &Self::UNIT_RANGE)?;
        check(
            "terrain.riparian_height_m",
            self.riparian_height_m,
            &Self::RIPARIAN_HEIGHT_RANGE_M,
        )?;
        check(
            "terrain.riparian_gain",
            self.riparian_gain,
            &Self::UNIT_RANGE,
        )?;
        check(
            "terrain.patch_moisture_close",
            self.patch_moisture_close,
            &Self::PATCH_CLOSE_RANGE,
        )?;
        check(
            "terrain.marsh_hand_m",
            self.marsh_hand_m,
            &Self::MARSH_HEIGHT_RANGE_M,
        )?;
        check(
            "terrain.exposure_slope_from",
            self.exposure_slope_from,
            &Self::EXPOSURE_SLOPE_RANGE,
        )?;
        check(
            "terrain.exposure_crest_m",
            self.exposure_crest_m,
            &Self::EXPOSURE_CREST_RANGE_M,
        )?;
        check(
            "terrain.exposure_convexity_full",
            self.exposure_convexity_full,
            &Self::EXPOSURE_CONVEXITY_RANGE,
        )?;
        check(
            "terrain.wet_bank_height_m",
            self.wet_bank_height_m,
            &Self::WET_BANK_HEIGHT_RANGE_M,
        )?;
        check("terrain.strata_m", self.strata_m, &Self::STRATA_RANGE_M)?;
        check(
            "terrain.meander_share",
            self.meander_share,
            &Self::SHARE_RANGE,
        )?;
        check(
            "terrain.meander_wavelength_widths",
            self.meander_wavelength_widths,
            &Self::MEANDER_WAVELENGTH_RANGE_WIDTHS,
        )?;
        check(
            "terrain.width_variation",
            self.width_variation,
            &Self::SHARE_RANGE,
        )?;
        check(
            "terrain.floodplain_share",
            self.floodplain_share,
            &Self::SHARE_RANGE,
        )?;
        check(
            "terrain.meander_min_wavelength_m",
            self.meander_min_wavelength_m,
            &Self::MEANDER_MIN_WAVELENGTH_RANGE_M,
        )?;
        check(
            "terrain.cascade_slope",
            self.cascade_slope,
            &Self::CASCADE_SLOPE_RANGE,
        )?;
        check(
            "terrain.riffle_slope",
            self.riffle_slope,
            &Self::RIFFLE_SLOPE_RANGE,
        )?;
        if self.riffle_slope >= self.cascade_slope {
            return Err(ConfigError::OutOfRange {
                field: "terrain.riffle_slope (under cascade_slope)",
                value: self.riffle_slope,
                min: *Self::RIFFLE_SLOPE_RANGE.start(),
                max: self.cascade_slope,
            });
        }
        check(
            "terrain.braid_slope_coefficient",
            self.braid_slope_coefficient,
            &Self::BRAID_COEFFICIENT_RANGE,
        )?;
        check(
            "terrain.waterfall_slope",
            self.waterfall_slope,
            &Self::WATERFALL_SLOPE_RANGE,
        )?;
        if self.waterfall_slope <= self.cascade_slope {
            return Err(ConfigError::OutOfRange {
                field: "terrain.waterfall_slope (over cascade_slope)",
                value: self.waterfall_slope,
                min: self.cascade_slope,
                max: *Self::WATERFALL_SLOPE_RANGE.end(),
            });
        }
        check(
            "terrain.cascade_step_widths",
            self.cascade_step_widths,
            &Self::CASCADE_STEP_RANGE_WIDTHS,
        )?;
        check(
            "terrain.river_min_depth_m",
            self.river_min_depth_m,
            &Self::RIVER_MIN_DEPTH_RANGE_M,
        )?;
        check(
            "terrain.valley_side_slope",
            self.valley_side_slope,
            &Self::VALLEY_SIDE_SLOPE_RANGE,
        )?;
        check(
            "terrain.valley_reach_max_m",
            self.valley_reach_max_m,
            &Self::VALLEY_REACH_RANGE_M,
        )?;
        check(
            "terrain.braid_min_width_m",
            self.braid_min_width_m,
            &Self::BRAID_MIN_WIDTH_RANGE_M,
        )?;
        check(
            "terrain.confluence_blend_m",
            self.confluence_blend_m,
            &Self::CONFLUENCE_BLEND_RANGE_M,
        )?;
        check(
            "terrain.point_bar_bend",
            self.point_bar_bend,
            &Self::UNIT_RANGE,
        )?;
        check(
            "terrain.erosion_amplitude_m",
            self.erosion_amplitude_m,
            &Self::EROSION_AMPLITUDE_RANGE_M,
        )?;
        check(
            "terrain.erosion_wavelength_m",
            self.erosion_wavelength_m,
            &Self::EROSION_WAVELENGTH_RANGE_M,
        )?;
        check(
            "terrain.erosion_octaves",
            f64::from(self.erosion_octaves),
            &(f64::from(*Self::EROSION_OCTAVES_RANGE.start())
                ..=f64::from(*Self::EROSION_OCTAVES_RANGE.end())),
        )?;
        check(
            "terrain.erosion_sharpness",
            self.erosion_sharpness,
            &Self::UNIT_RANGE,
        )?;
        check(
            "terrain.erosion_slope",
            self.erosion_slope,
            &Self::EROSION_SLOPE_RANGE,
        )?;
        check(
            "terrain.erosion_floor_hand_m",
            self.erosion_floor_hand_m,
            &Self::EROSION_FLOOR_RANGE_M,
        )
    }
}

impl PlanetParams {
    /// Supported range of `radius_km`.
    pub const RADIUS_RANGE_KM: RangeInclusive<f64> = 1.0..=6371.0;
    /// Supported range of `surface_gravity_m_s2`.
    pub const SURFACE_GRAVITY_RANGE_M_S2: RangeInclusive<f64> = 0.1..=30.0;
    /// Supported range of `rotation_period_s`.
    pub const ROTATION_PERIOD_RANGE_S: RangeInclusive<f64> = 60.0..=1.0e8;
    /// Supported range of `axial_tilt_deg`.
    pub const AXIAL_TILT_RANGE_DEG: RangeInclusive<f64> = 0.0..=180.0;
    /// Supported range of `age_gyr`.
    pub const AGE_RANGE_GYR: RangeInclusive<f64> = 0.5..=10.0;
    /// Supported range of `tectonic_activity`.
    pub const TECTONIC_ACTIVITY_RANGE: RangeInclusive<f64> = 0.2..=2.0;
    /// Gravity at which the configured `atlas.relief_m` holds unscaled, m/s^2 (the design default
    /// of `surface_gravity_m_s2`).
    pub const REFERENCE_GRAVITY_M_S2: f64 = 9.81;
    /// Surface age at which the atlas erosion and roughness hold unscaled, Gyr (Earth).
    pub const REFERENCE_AGE_GYR: f64 = 4.5;
    /// Exponent of the relief's dependence on gravity, `relief ~ (g_ref / g)^e` (D69). 1.0: the
    /// height a range can stand to is set by the crust's strength against the weight of its
    /// column (the stress at the base of a mountain of height `h` is `rho g h`) and by the
    /// isostatic compensation of that weight, both of which put the limiting height at `1 / g`
    /// (Weisskopf 1975, "Of atoms, mountains, and stars", Science 187; Olympus Mons at 0.38 g is
    /// the usual illustration).
    pub const GRAVITY_RELIEF_EXPONENT: f64 = 1.0;
    /// Highest relief as a share of the radius the level shells are asked to hold (D69): gravity
    /// never raises the relief above this share of the radius (12 km at the 600 km design
    /// default, the top of [`AtlasParams::RELIEF_RANGE_M`]), so no preset needs a change to the
    /// octree, the shells or the atmosphere depth. A configured `relief_m` above it is kept: the
    /// cap limits only what gravity adds.
    pub const RELIEF_SHELL_SHARE: f64 = 0.02;
    /// Exponent of the erosion strength's dependence on age, `(age / 4.5)^e`. 0.5: erosion works
    /// on a surface for its whole age, but the relief it removes falls as the relief falls, so
    /// the worn state grows slower than the age.
    pub const AGE_EROSION_EXPONENT: f64 = 0.5;
    /// Exponent of the roughness power's dependence on age, `(age / 4.5)^e`: the roughness
    /// channel (0 to 1) raised to a power over 1 is smoother on old worlds and under 1 rougher on
    /// young ones.
    pub const AGE_ROUGHNESS_EXPONENT: f64 = 0.5;
    /// Steepest slope (rise over run) a bare rock face holds at the reference gravity: the
    /// tangent of 40 degrees, the steep end of the angles of repose of coarse angular rock.
    pub const STABLE_SLOPE_AT_REFERENCE: f64 = 0.839;
    /// Exponent of the stable slope's dependence on gravity, `(g_ref / g)^e`. 0.5: the friction
    /// angle of loose rock does not depend on gravity, while a cohesive face of height `h` holds
    /// while `c / (rho g h)` exceeds a limit, so a face of a given height stands steeper on a
    /// light world; the square root splits the two (a heuristic for the phase 2 recipes).
    pub const STABLE_SLOPE_GRAVITY_EXPONENT: f64 = 0.5;
    /// Range of [`PlanetParams::max_stable_slope`]: about 22 to 76 degrees.
    pub const STABLE_SLOPE_RANGE: RangeInclusive<f64> = 0.4..=4.0;
    /// Directory of the planet presets (D69) under the asset directory.
    pub const PRESET_DIR: &'static str = "config/planets";

    /// Mean radius in metres.
    pub fn radius_m(&self) -> f64 {
        self.radius_km * 1000.0
    }

    /// Gravitational parameter `G M = g R^2` in m^3/s^2.
    pub fn gm_m3_s2(&self) -> f64 {
        self.surface_gravity_m_s2 * self.radius_m() * self.radius_m()
    }

    /// These parameters at another radius, keeping the planet's proportions rather than its
    /// metres (the one run `--radius-km` override of D11 and the parameter runs): the river
    /// threshold is a drainage area and scales with the surface; the relief, the ocean depth,
    /// the shape noise (its amplitude and its wavelength) and the river depth scale with the square root of the radius (4 km of
    /// relief on a 10 km planet would be two fifths of its radius and triple the chunk cost);
    /// the river width and the moisture range are distances across the surface and scale with
    /// the radius, so the river network covers the same share of the atlas cells at any radius
    /// (a width scaled like the relief made the 10 km valleys span eight times as many cells and
    /// the carve cost of a coarse chunk grow with them). Every value stays inside its range.
    pub fn with_radius_km(&self, radius_km: f64) -> Self {
        let ratio = radius_km / self.radius_km;
        let height = ratio.sqrt();
        let clamp = |v: f64, range: &RangeInclusive<f64>| v.clamp(*range.start(), *range.end());
        let mut out = *self;
        out.radius_km = radius_km;
        let a = &mut out.atlas;
        a.river_area_km2 = clamp(
            a.river_area_km2 * ratio * ratio,
            &AtlasParams::RIVER_AREA_RANGE_KM2,
        );
        a.relief_m = clamp(a.relief_m * height, &AtlasParams::RELIEF_RANGE_M);
        a.ocean_depth_m = clamp(a.ocean_depth_m * height, &AtlasParams::OCEAN_DEPTH_RANGE_M);
        a.moisture_range_km = clamp(
            a.moisture_range_km * ratio,
            &AtlasParams::MOISTURE_RANGE_RANGE_KM,
        );
        a.province_spacing_km = clamp(
            a.province_spacing_km * ratio,
            &AtlasParams::PROVINCE_SPACING_RANGE_KM,
        );
        a.monolith_height_m = clamp(
            a.monolith_height_m * height,
            &AtlasParams::MONOLITH_HEIGHT_RANGE_M,
        );
        a.canyon_depth_m = clamp(
            a.canyon_depth_m * height,
            &AtlasParams::CANYON_DEPTH_RANGE_M,
        );
        a.mesa_height_m = clamp(a.mesa_height_m * height, &AtlasParams::MESA_HEIGHT_RANGE_M);
        a.volcano_height_m = clamp(
            a.volcano_height_m * height,
            &AtlasParams::VOLCANO_HEIGHT_RANGE_M,
        );
        let t = &mut out.terrain;
        t.river_width_cap_m = clamp(
            t.river_width_cap_m * ratio,
            &TerrainParams::RIVER_WIDTH_RANGE_M,
        );
        t.river_depth_cap_m = clamp(
            t.river_depth_cap_m * height,
            &TerrainParams::RIVER_DEPTH_RANGE_M,
        );
        t.river_depth_coeff = clamp(
            t.river_depth_coeff / ratio.sqrt().sqrt(),
            &TerrainParams::RIVER_DEPTH_COEFF_RANGE,
        );
        t.river_min_depth_m = clamp(
            t.river_min_depth_m * height,
            &TerrainParams::RIVER_MIN_DEPTH_RANGE_M,
        );
        t.meander_min_wavelength_m = clamp(
            t.meander_min_wavelength_m * ratio,
            &TerrainParams::MEANDER_MIN_WAVELENGTH_RANGE_M,
        );
        t.valley_reach_max_m = clamp(
            t.valley_reach_max_m * ratio,
            &TerrainParams::VALLEY_REACH_RANGE_M,
        );
        t.braid_min_width_m = clamp(
            t.braid_min_width_m * ratio,
            &TerrainParams::BRAID_MIN_WIDTH_RANGE_M,
        );
        t.confluence_blend_m = clamp(
            t.confluence_blend_m * height,
            &TerrainParams::CONFLUENCE_BLEND_RANGE_M,
        );
        // Heights above the drainage follow the relief and the river depth (D58).
        t.riparian_height_m = clamp(
            t.riparian_height_m * height,
            &TerrainParams::RIPARIAN_HEIGHT_RANGE_M,
        );
        t.marsh_hand_m = clamp(
            t.marsh_hand_m * height,
            &TerrainParams::MARSH_HEIGHT_RANGE_M,
        );
        t.wet_bank_height_m = clamp(
            t.wet_bank_height_m * height,
            &TerrainParams::WET_BANK_HEIGHT_RANGE_M,
        );
        t.lake_drop_m = clamp(t.lake_drop_m * height, &TerrainParams::LAKE_DROP_RANGE_M);
        t.relief_noise_m = clamp(t.relief_noise_m * height, &TerrainParams::AMPLITUDE_RANGE_M);
        t.wavelength_m = clamp(t.wavelength_m * height, &TerrainParams::WAVELENGTH_RANGE_M);
        // The erosion filter follows the shape noise (D54): depth and spacing both with the
        // square root, so the gully slopes stay as they are.
        t.erosion_amplitude_m = clamp(
            t.erosion_amplitude_m * height,
            &TerrainParams::EROSION_AMPLITUDE_RANGE_M,
        );
        t.erosion_wavelength_m = clamp(
            t.erosion_wavelength_m * height,
            &TerrainParams::EROSION_WAVELENGTH_RANGE_M,
        );
        t.erosion_floor_hand_m = clamp(
            t.erosion_floor_hand_m * height,
            &TerrainParams::EROSION_FLOOR_RANGE_M,
        );
        out
    }

    /// The relief the atlas scales its highest land to (D69): `atlas.relief_m` times
    /// `(REFERENCE_GRAVITY_M_S2 / surface_gravity_m_s2)^GRAVITY_RELIEF_EXPONENT`, clamped to
    /// [`AtlasParams::RELIEF_RANGE_M`] and, for what gravity adds, to the level shell limit
    /// `RELIEF_SHELL_SHARE` times the radius. At the reference gravity it is `atlas.relief_m`
    /// exactly (4,000 at the defaults).
    pub fn effective_relief_m(&self) -> f64 {
        let relief = self.atlas.relief_m;
        if self.surface_gravity_m_s2 == Self::REFERENCE_GRAVITY_M_S2 {
            return relief;
        }
        let scaled = relief
            * exact_power(
                Self::REFERENCE_GRAVITY_M_S2 / self.surface_gravity_m_s2,
                Self::GRAVITY_RELIEF_EXPONENT,
            );
        let range = &AtlasParams::RELIEF_RANGE_M;
        let shell_limit = (Self::RELIEF_SHELL_SHARE * self.radius_m()).max(relief);
        scaled.clamp(*range.start(), *range.end()).min(shell_limit)
    }

    /// The atlas erosion strength after the surface age (D69): `atlas.erosion_strength` times
    /// `(age_gyr / REFERENCE_AGE_GYR)^AGE_EROSION_EXPONENT`, clamped to
    /// [`AtlasParams::UNIT_RANGE`]. At the reference age it is `atlas.erosion_strength` exactly.
    pub fn effective_erosion_strength(&self) -> f64 {
        let strength = self.atlas.erosion_strength;
        if self.age_gyr == Self::REFERENCE_AGE_GYR {
            return strength;
        }
        let factor = exact_power(
            self.age_gyr / Self::REFERENCE_AGE_GYR,
            Self::AGE_EROSION_EXPONENT,
        );
        let range = &AtlasParams::UNIT_RANGE;
        (strength * factor).clamp(*range.start(), *range.end())
    }

    /// The power the atlas raises its roughness channel (0 to 1) to (D69):
    /// `(age_gyr / REFERENCE_AGE_GYR)^AGE_ROUGHNESS_EXPONENT`, over 1 on old worlds (smoother),
    /// under 1 on young ones, exactly 1 at the reference age.
    pub fn roughness_exponent(&self) -> f64 {
        if self.age_gyr == Self::REFERENCE_AGE_GYR {
            return 1.0;
        }
        exact_power(
            self.age_gyr / Self::REFERENCE_AGE_GYR,
            Self::AGE_ROUGHNESS_EXPONENT,
        )
    }

    /// Steepest slope (rise over run) bare rock holds on this planet (D69), for the landform
    /// recipes: `STABLE_SLOPE_AT_REFERENCE` times
    /// `(REFERENCE_GRAVITY_M_S2 / surface_gravity_m_s2)^STABLE_SLOPE_GRAVITY_EXPONENT`, clamped
    /// to [`PlanetParams::STABLE_SLOPE_RANGE`].
    pub fn max_stable_slope(&self) -> f64 {
        let factor = exact_power(
            Self::REFERENCE_GRAVITY_M_S2 / self.surface_gravity_m_s2,
            Self::STABLE_SLOPE_GRAVITY_EXPONENT,
        );
        let range = &Self::STABLE_SLOPE_RANGE;
        (Self::STABLE_SLOPE_AT_REFERENCE * factor).clamp(*range.start(), *range.end())
    }

    /// Parses planet parameters from RON text (a preset in `assets/config/planets/`, or the
    /// `params` block of `system.ron`) and validates them. Missing fields take the design
    /// default.
    pub fn from_ron_str(text: &str) -> Result<Self, ConfigError> {
        let params: Self = ron::from_str(text)?;
        params.validate()?;
        Ok(params)
    }

    /// Reads the preset `name` from `<assets_dir>/config/planets/<name>.ron` and validates it
    /// (D69). Blocking I/O: call from a worker, never the main thread (D9). A name other than
    /// letters, digits, `-` and `_` is rejected, so a preset never reads outside its directory.
    pub fn load_preset_from(assets_dir: &Path, name: &str) -> Result<Self, ConfigError> {
        let plain = !name.is_empty()
            && name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
        if !plain {
            return Err(ConfigError::PresetName(name.to_string()));
        }
        let path = assets_dir
            .join(Self::PRESET_DIR)
            .join(format!("{name}.ron"));
        let text = std::fs::read_to_string(&path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_ron_str(&text)
    }

    /// [`PlanetParams::load_preset_from`] in the asset directory `$VX_ASSETS`, or the
    /// repository's `assets/` when it is unset. Blocking I/O (D9).
    pub fn load_preset(name: &str) -> Result<Self, ConfigError> {
        let assets = std::env::var_os("VX_ASSETS").map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets"),
            std::path::PathBuf::from,
        );
        Self::load_preset_from(&assets, name)
    }

    /// Checks the planet fields and then the terrain, atlas, flora and atmosphere parameters.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check("planet.radius_km", self.radius_km, &Self::RADIUS_RANGE_KM)?;
        check(
            "planet.surface_gravity_m_s2",
            self.surface_gravity_m_s2,
            &Self::SURFACE_GRAVITY_RANGE_M_S2,
        )?;
        check(
            "planet.rotation_period_s",
            self.rotation_period_s,
            &Self::ROTATION_PERIOD_RANGE_S,
        )?;
        check(
            "planet.axial_tilt_deg",
            self.axial_tilt_deg,
            &Self::AXIAL_TILT_RANGE_DEG,
        )?;
        check("planet.age_gyr", self.age_gyr, &Self::AGE_RANGE_GYR)?;
        check(
            "planet.tectonic_activity",
            self.tectonic_activity,
            &Self::TECTONIC_ACTIVITY_RANGE,
        )?;
        self.terrain.validate()?;
        self.atlas.validate()?;
        self.flora.validate()?;
        self.atmosphere.validate()
    }
}

impl AtmosphereParams {
    /// Supported range of `height_fraction`.
    pub const HEIGHT_FRACTION_RANGE: RangeInclusive<f64> = 0.01..=0.5;
    /// Supported range of every optical depth (Rayleigh, ozone, Mie scattering and Mie absorption).
    pub const OPTICAL_DEPTH_RANGE: RangeInclusive<f64> = 0.0..=10.0;
    /// Supported range of `rayleigh_scale_height_fraction` and `mie_scale_height_fraction`.
    pub const SCALE_HEIGHT_FRACTION_RANGE: RangeInclusive<f64> = 0.001..=0.5;
    /// Supported range of `mie_asymmetry`.
    pub const MIE_ASYMMETRY_RANGE: RangeInclusive<f64> = 0.0..=0.99;
    /// Supported range of `ozone_centre_fraction`, `ozone_width_fraction`, `ground_albedo` and
    /// `mie_tint`.
    pub const FRACTION_RANGE: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of each channel of `night_radiance`.
    pub const NIGHT_RADIANCE_RANGE: RangeInclusive<f64> = 0.0..=1.0e-2;
    /// Supported range of `sky_ambient_scale`.
    pub const SKY_AMBIENT_SCALE_RANGE: RangeInclusive<f64> = 0.0..=4.0;

    /// The relative parameters of a physical atmosphere around a planet of `radius_m` (D44): the
    /// dependence on the inputs from first principles, the scale relative to Earth.
    ///
    /// - The Rayleigh scale height is `R T / (M g)`, the top 12.5 scale heights up, as a fraction
    ///   of the radius.
    /// - The Rayleigh optical depths are the column of molecules `p N_A / (M g)` (the column mass
    ///   `p / g` over the molar mass) times the Rayleigh cross section of a molecule of Earth's
    ///   air at the three channel wavelengths (Bodhaine et al. 1999), times a calibration per
    ///   channel.
    /// - The ozone optical depths are the column in Dobson units times ozone's absorption cross
    ///   sections at the channel wavelengths (Serdyuchenko et al. 2014 at 293 K, as tabulated by
    ///   Bruneton 2017), times a calibration per channel.
    /// - The aerosol optical depth splits into scattering and absorption by the single scattering
    ///   albedo of the defaults.
    ///
    /// The calibrations are the defaults over the first principles result for Earth's inputs
    /// ([`PhysicalAtmosphere::default`]), so Earth gives the default optical depths exactly and
    /// every other world is scaled relative to it: the defaults are the reference look. For the
    /// Rayleigh depths they are 1.135, 1.120 and 1.093 in red, green and blue (the defaults,
    /// Hillaire 2020's sea level coefficients over an 8 km scale height, sit that far above
    /// Earth's measured Rayleigh depth), for ozone 1.0005, 0.9996 and 1.0038. The profile shapes
    /// (the Mie scale height, the ozone tent, the asymmetry, the ground albedo, the tint and the
    /// night radiance) stay at their defaults. The result is not validated: a thin atmosphere on a
    /// large planet can fall below [`AtmosphereParams::HEIGHT_FRACTION_RANGE`].
    pub fn from_physical(physical: &PhysicalAtmosphere, radius_m: f64) -> Self {
        /// The top of the atmosphere in Rayleigh scale heights (D44).
        const TOP_SCALE_HEIGHTS: f64 = 12.5;
        let defaults = Self::default();
        let scale_height_m = GAS_CONSTANT_J_MOL_K * physical.temperature_k
            / (physical.molar_mass_kg_mol * physical.gravity_m_s2);
        let rayleigh = physical_rayleigh_depths(physical);
        let ozone = physical_ozone_depths(physical);
        let rayleigh_calibration = rayleigh_calibration();
        let ozone_calibration = ozone_calibration();
        let mie = defaults.mie_scattering_optical_depth + defaults.mie_absorption_optical_depth;
        let single_scattering_albedo = defaults.mie_scattering_optical_depth / mie;
        Self {
            height_fraction: TOP_SCALE_HEIGHTS * scale_height_m / radius_m,
            rayleigh_optical_depth: std::array::from_fn(|c| rayleigh[c] * rayleigh_calibration[c]),
            rayleigh_scale_height_fraction: 1.0 / TOP_SCALE_HEIGHTS,
            mie_scattering_optical_depth: physical.aerosol_optical_depth * single_scattering_albedo,
            mie_absorption_optical_depth: physical.aerosol_optical_depth
                * (1.0 - single_scattering_albedo),
            ozone_optical_depth: std::array::from_fn(|c| ozone[c] * ozone_calibration[c]),
            ..defaults
        }
    }

    /// Height of the top of the atmosphere above the mean radius, in metres.
    pub fn top_m(&self, radius_m: f64) -> f64 {
        self.height_fraction * radius_m
    }

    /// Rayleigh scattering coefficient at the mean radius per metre, `tau / H` (the integral of
    /// an exponential density over a thick atmosphere is its scale height).
    pub fn rayleigh_scattering_per_m(&self, radius_m: f64) -> [f64; 3] {
        let h = self.rayleigh_scale_height_fraction * self.top_m(radius_m);
        self.rayleigh_optical_depth.map(|tau| tau / h)
    }

    /// Mie scattering and absorption coefficients at the mean radius per metre.
    pub fn mie_per_m(&self, radius_m: f64) -> (f64, f64) {
        let h = self.mie_scale_height_fraction * self.top_m(radius_m);
        (
            self.mie_scattering_optical_depth / h,
            self.mie_absorption_optical_depth / h,
        )
    }

    /// Ozone absorption coefficient at the tent's peak per metre: the tent integrates to half
    /// its width.
    pub fn ozone_absorption_per_m(&self, radius_m: f64) -> [f64; 3] {
        let half_width = 0.5 * self.ozone_width_fraction * self.top_m(radius_m);
        self.ozone_optical_depth.map(|tau| tau / half_width)
    }

    /// Checks every field against its supported range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check(
            "atmosphere.height_fraction",
            self.height_fraction,
            &Self::HEIGHT_FRACTION_RANGE,
        )?;
        for tau in self.rayleigh_optical_depth {
            check(
                "atmosphere.rayleigh_optical_depth",
                tau,
                &Self::OPTICAL_DEPTH_RANGE,
            )?;
        }
        for tau in self.ozone_optical_depth {
            check(
                "atmosphere.ozone_optical_depth",
                tau,
                &Self::OPTICAL_DEPTH_RANGE,
            )?;
        }
        check(
            "atmosphere.mie_scattering_optical_depth",
            self.mie_scattering_optical_depth,
            &Self::OPTICAL_DEPTH_RANGE,
        )?;
        check(
            "atmosphere.mie_absorption_optical_depth",
            self.mie_absorption_optical_depth,
            &Self::OPTICAL_DEPTH_RANGE,
        )?;
        check(
            "atmosphere.rayleigh_scale_height_fraction",
            self.rayleigh_scale_height_fraction,
            &Self::SCALE_HEIGHT_FRACTION_RANGE,
        )?;
        check(
            "atmosphere.mie_scale_height_fraction",
            self.mie_scale_height_fraction,
            &Self::SCALE_HEIGHT_FRACTION_RANGE,
        )?;
        check(
            "atmosphere.mie_asymmetry",
            self.mie_asymmetry,
            &Self::MIE_ASYMMETRY_RANGE,
        )?;
        check(
            "atmosphere.ozone_centre_fraction",
            self.ozone_centre_fraction,
            &Self::FRACTION_RANGE,
        )?;
        check(
            "atmosphere.ozone_width_fraction",
            self.ozone_width_fraction,
            &Self::FRACTION_RANGE,
        )?;
        if self.ozone_width_fraction <= 0.0 {
            return Err(ConfigError::OutOfRange {
                field: "atmosphere.ozone_width_fraction",
                value: self.ozone_width_fraction,
                min: f64::MIN_POSITIVE,
                max: 1.0,
            });
        }
        for a in self.ground_albedo {
            check("atmosphere.ground_albedo", a, &Self::FRACTION_RANGE)?;
        }
        for t in self.mie_tint {
            check("atmosphere.mie_tint", t, &Self::FRACTION_RANGE)?;
        }
        for l in self.night_radiance {
            check("atmosphere.night_radiance", l, &Self::NIGHT_RADIANCE_RANGE)?;
        }
        check(
            "atmosphere.sky_ambient_scale",
            self.sky_ambient_scale,
            &Self::SKY_AMBIENT_SCALE_RANGE,
        )
    }
}

/// Wavelengths of the red, green and blue channels of [`AtmosphereParams`], micrometres.
const CHANNEL_WAVELENGTHS_UM: [f64; 3] = [0.68, 0.55, 0.44];
/// Universal gas constant, J/(mol K).
const GAS_CONSTANT_J_MOL_K: f64 = 8.314_462_618;

/// `x^e` for the exponents of the planet's physics (D69), exact on every platform so the atlas
/// inputs are too (D5): 1 is the identity and 1/2 the correctly rounded square root. Another
/// exponent falls back on `powf`, whose last bit may differ between libm versions, so the
/// exponent constants stay 1 or 1/2 (a test holds them there).
fn exact_power(x: f64, e: f64) -> f64 {
    if e == 1.0 {
        x
    } else if e == 0.5 {
        x.sqrt()
    } else {
        x.powf(e)
    }
}
/// Avogadro's number, 1/mol.
const AVOGADRO_PER_MOL: f64 = 6.022_140_76e23;
/// Molecules per square metre in one Dobson unit.
const DOBSON_UNIT_PER_M2: f64 = 2.6867e20;
/// Ozone absorption cross sections at 680, 550 and 440 nm, m^2 (Serdyuchenko et al. 2014,
/// 293 K, as tabulated by Bruneton 2017).
const OZONE_CROSS_SECTION_M2: [f64; 3] = [1.209e-25, 3.5e-25, 1.582e-26];

/// Zenith Rayleigh optical depths of a physical atmosphere before the calibration: the column of
/// molecules `p N_A / (M g)` times the Rayleigh cross section of Earth's air per channel.
fn physical_rayleigh_depths(physical: &PhysicalAtmosphere) -> [f64; 3] {
    let column_per_m2 = physical.surface_pressure_pa * AVOGADRO_PER_MOL
        / (physical.molar_mass_kg_mol * physical.gravity_m_s2);
    CHANNEL_WAVELENGTHS_UM.map(|um| air_rayleigh_cross_section_m2(um) * column_per_m2)
}

/// Zenith ozone optical depths of a physical atmosphere before the calibration: the column in
/// Dobson units times ozone's absorption cross section per channel.
fn physical_ozone_depths(physical: &PhysicalAtmosphere) -> [f64; 3] {
    let column_per_m2 = physical.ozone_column_du * DOBSON_UNIT_PER_M2;
    OZONE_CROSS_SECTION_M2.map(|sigma| sigma * column_per_m2)
}

/// The Rayleigh calibration of [`AtmosphereParams::from_physical`]: the default depths over the
/// first principles result for Earth's inputs, about 1.135, 1.120 and 1.093.
fn rayleigh_calibration() -> [f64; 3] {
    let earth = physical_rayleigh_depths(&PhysicalAtmosphere::default());
    let defaults = AtmosphereParams::default().rayleigh_optical_depth;
    std::array::from_fn(|c| defaults[c] / earth[c])
}

/// The ozone calibration of [`AtmosphereParams::from_physical`], about 1.0005, 0.9996 and 1.0038.
fn ozone_calibration() -> [f64; 3] {
    let earth = physical_ozone_depths(&PhysicalAtmosphere::default());
    let defaults = AtmosphereParams::default().ozone_optical_depth;
    std::array::from_fn(|c| defaults[c] / earth[c])
}

/// Rayleigh scattering cross section of one molecule of Earth's air at `wavelength_um`, m^2, as
/// Bodhaine et al. 1999 ("On Rayleigh optical depth calculations") compute it:
/// `24 pi^3 (n^2 - 1)^2 / (lambda^4 N^2 (n^2 + 2)^2) F`, with the refractivity of standard air
/// at 288.15 K and 1013.25 hPa (Peck and Reeder 1972), where the number density is `N`, and the
/// King factor `F` of N2, O2, Ar and 360 ppm CO2 (Bates 1984). About 4.51e-31 m^2 at 550 nm.
fn air_rayleigh_cross_section_m2(wavelength_um: f64) -> f64 {
    /// Molecules per cubic metre of standard air at 288.15 K and 1013.25 hPa.
    const STANDARD_DENSITY_PER_M3: f64 = 2.546_899e25;
    /// Volume percentages of N2, O2, Ar and CO2.
    const N2: f64 = 78.084;
    const O2: f64 = 20.946;
    const AR: f64 = 0.934;
    const CO2: f64 = 0.036;
    let inv2 = 1.0 / (wavelength_um * wavelength_um);
    let refractivity =
        (8060.51 + 2_480_990.0 / (132.274 - inv2) + 17_455.7 / (39.329_57 - inv2)) * 1.0e-8;
    let n2 = (1.0 + refractivity) * (1.0 + refractivity);
    let king_n2 = 1.034 + 3.17e-4 * inv2;
    let king_o2 = 1.096 + 1.385e-3 * inv2 + 1.448e-4 * inv2 * inv2;
    let king = (N2 * king_n2 + O2 * king_o2 + AR + CO2 * 1.15) / (N2 + O2 + AR + CO2);
    let wavelength_m = wavelength_um * 1.0e-6;
    let lambda4 = wavelength_m * wavelength_m * wavelength_m * wavelength_m;
    let pi3 = std::f64::consts::PI * std::f64::consts::PI * std::f64::consts::PI;
    let density2 = STANDARD_DENSITY_PER_M3 * STANDARD_DENSITY_PER_M3;
    24.0 * pi3 * (n2 - 1.0) * (n2 - 1.0) / (lambda4 * density2 * (n2 + 2.0) * (n2 + 2.0)) * king
}

impl WorldConfig {
    /// Supported range of `voxel_size_m`.
    pub const VOXEL_SIZE_RANGE_M: RangeInclusive<f64> = 0.25..=4.0;
    /// Supported range of `lod_levels`.
    pub const LOD_LEVELS_RANGE: RangeInclusive<u32> = 4..=14;
    /// Supported range of `lod_radius_chunks`.
    pub const LOD_RADIUS_RANGE_CHUNKS: RangeInclusive<f64> = 2.0..=16.0;
    /// Supported range of `lod_hysteresis_chunks`.
    pub const LOD_HYSTERESIS_RANGE_CHUNKS: RangeInclusive<f64> = 0.0..=4.0;
    /// Supported range of `lod_lead_s`.
    pub const LOD_LEAD_RANGE_S: RangeInclusive<f64> = 0.0..=4.0;
    /// Supported range of `lod_fade_s`.
    pub const LOD_FADE_RANGE_S: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of `origin_rebase_m`.
    pub const ORIGIN_REBASE_RANGE_M: RangeInclusive<f64> = 1000.0..=16000.0;

    /// Parses RON text, fills the detail fields it does not write from its `quality` preset
    /// (`High` when it names none) and validates the result.
    pub fn from_ron_str(text: &str) -> Result<Self, ConfigError> {
        Self::from_ron_str_with_quality(text, None, QualityPreset::High)
    }

    /// Parses RON text and fills the detail fields it does not write from a preset: `requested`
    /// when given (`--quality`), else the file's `quality`, else `automatic` (M4.7). Fields the
    /// file writes always win over the preset. The result holds the preset used in `quality`
    /// and is validated.
    pub fn from_ron_str_with_quality(
        text: &str,
        requested: Option<QualityPreset>,
        automatic: QualityPreset,
    ) -> Result<Self, ConfigError> {
        let mut config: Self = ron::from_str(text)?;
        let preset = requested.or(config.quality).unwrap_or(automatic);
        preset
            .settings()
            .apply_unwritten(&mut config, &WrittenFields::of(text));
        config.quality = Some(preset);
        config.validate()?;
        Ok(config)
    }

    /// Reads and validates the file. Blocking I/O: call from a worker, never the main thread (D9).
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_ron_str(&text)
    }

    /// Checks every field against its supported range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        check("voxel_size_m", self.voxel_size_m, &Self::VOXEL_SIZE_RANGE_M)?;
        check(
            "lod_levels",
            f64::from(self.lod_levels),
            &(f64::from(*Self::LOD_LEVELS_RANGE.start())
                ..=f64::from(*Self::LOD_LEVELS_RANGE.end())),
        )?;
        check(
            "lod_radius_chunks",
            self.lod_radius_chunks,
            &Self::LOD_RADIUS_RANGE_CHUNKS,
        )?;
        check(
            "lod_hysteresis_chunks",
            self.lod_hysteresis_chunks,
            &Self::LOD_HYSTERESIS_RANGE_CHUNKS,
        )?;
        check("lod_lead_s", self.lod_lead_s, &Self::LOD_LEAD_RANGE_S)?;
        check("lod_fade_s", self.lod_fade_s, &Self::LOD_FADE_RANGE_S)?;
        check(
            "origin_rebase_m",
            self.origin_rebase_m,
            &Self::ORIGIN_REBASE_RANGE_M,
        )?;
        if self.voxel_size_m.log2().fract() != 0.0 {
            return Err(ConfigError::NotPowerOfTwo {
                field: "voxel_size_m",
                value: self.voxel_size_m,
            });
        }
        check(
            "origin_rebase_m",
            self.origin_rebase_m,
            &(*Self::ORIGIN_REBASE_RANGE_M.start()..=self.max_origin_rebase_m()),
        )?;
        check(
            "display.render_scale",
            self.display.render_scale,
            &DisplayParams::RENDER_SCALE_RANGE,
        )?;
        check(
            "display.frame_time_target_ms",
            self.display.frame_time_target_ms,
            &DisplayParams::FRAME_TIME_TARGET_RANGE_MS,
        )?;
        check(
            "display.upscale_sharpness",
            self.display.upscale_sharpness,
            &DisplayParams::SHARPNESS_RANGE,
        )?;
        self.lighting.validate()
    }

    /// Largest rebase distance at which every drawn vertex's position relative to the render
    /// origin stays exact in f32: packed positions are 1/1024 voxel, so a level's sums are exact
    /// below 32,768 of its voxels, and level 0 chunks reach `lod_radius_chunks +
    /// lod_hysteresis_chunks` extents plus two chunks of slack from the camera.
    pub fn max_origin_rebase_m(&self) -> f64 {
        let reach_voxels =
            (self.lod_radius_chunks + self.lod_hysteresis_chunks + 2.0) * CHUNK_SIZE as f64;
        (32_768.0 - reach_voxels) * self.voxel_size_m
    }

    /// Edge length of one level 0 chunk in metres.
    pub fn chunk_extent_m(&self) -> f64 {
        CHUNK_SIZE as f64 * self.voxel_size_m
    }

    /// Voxel size of octree level `level` in metres.
    pub fn level_voxel_size_m(&self, level: u8) -> f64 {
        self.voxel_size_m * f64::from(1u32 << level)
    }

    /// The coarsest octree level, whose chunks are the roots.
    pub fn top_level(&self) -> u8 {
        (self.lod_levels - 1) as u8
    }
}

/// Parameters of the first vegetation layer (D59, D63): the procedural fine voxel models of the
/// plants and boulders and their scatter per chunk. Lengths in metres, temperatures in degrees
/// Celsius. The scatter has four layers, which claim space in this order: trees, boulders,
/// shrubs and ground plants (grass tufts and flowers). The draw distances are in
/// [`LightingParams`], so they change without rebuilding the world. Each field carries its design
/// default and supported range; [`FloraParams::validate`] checks them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FloraParams {
    /// Edge of one voxel of the tree, shrub and boulder models (D63); grass tufts and flowers
    /// use half of it. Design default 0.25. Range [`FloraParams::VOXEL_RANGE_M`].
    pub voxel_m: f64,
    /// Cell of the jittered scatter grid of each layer (trees, boulders, shrubs, ground plants):
    /// at most one candidate per cell. Design default 7, 16, 3.5 and 1.25. Each in its entry of
    /// [`FloraParams::SPACING_RANGES_M`].
    pub spacing_m: [f64; 4],
    /// Coarsest octree level whose chunks scatter each layer; coarser chunks carry none of it,
    /// so the layer ends where the octree draws coarser levels (about `lod_radius_chunks` times
    /// the extent of the next level: 1,024 m for level 2 at the defaults). Layers of level 0
    /// alone stand on the chunk's samples, the others on the level 0 surface evaluated directly
    /// (a few times dearer per candidate). Design default 2, 1, 0 and 0. Each in
    /// [`FloraParams::LEVEL_RANGE`].
    pub max_levels: [u32; 4],
    /// Multiplier of every layer's density; 0 leaves the world bare. Design default 1.0. Range
    /// [`FloraParams::COVER_RANGE`].
    pub cover: f64,
    /// Growing season mean temperature at the tree line (Korner and Paulsen 2004: 6.4 +- 0.7).
    /// Design default 6.7. Range [`FloraParams::TREE_LINE_RANGE_C`].
    pub tree_line_c: f64,
    /// Excess of the growing season mean over the annual mean temperature at the poles, scaled by
    /// the sine of the latitude (the atlas stores one annual mean, D61). Design default 10.
    /// Range [`FloraParams::SEASON_RANGE_C`].
    pub season_amplitude_c: f64,
    /// Plants grow on slopes up to this share of `TerrainParams::rock_slope`; boulders up to the
    /// rock slope. Design default 0.8. Range [`FloraParams::SLOPE_SHARE_RANGE`].
    pub slope_share: f64,
    /// Seeded variants generated per species. Design default 3. Range
    /// [`FloraParams::VARIANTS_RANGE`].
    pub variants: u32,
    /// First wavelength of the stand noise that splits wooded land into forests, groves and
    /// open ground (D71). Design default 400. Range [`FloraParams::STAND_SCALE_RANGE_M`].
    pub stand_scale_m: f64,
    /// Share of the land open where the climate supports a closed forest: the clearings and
    /// meadows of the stand field (D71). Design default 0.15. Range
    /// [`FloraParams::CLEARING_SHARE_RANGE`].
    pub clearing_share: f64,
    /// First wavelength of the disturbance field (fire, windthrow and slides) whose patches hold
    /// young forest or none (D71). Design default 1,500. Range
    /// [`FloraParams::DISTURBANCE_SCALE_RANGE_M`].
    pub disturbance_scale_m: f64,
    /// Scale of the largest individuals of old stands over a mature tree (D71). Design default
    /// 1.6. Range [`FloraParams::MAX_AGE_SCALE_RANGE`].
    pub max_age_scale: f64,
    /// Coarsest octree level whose chunks scatter the far trees (M4.8 V): the levels above
    /// `max_levels[0]` up to this one scatter only the trees kept at their distance
    /// ([`crate::flora::level_keep`]), the same trees the finer levels place, for the impostors
    /// drawn beyond the tree models. Design default 4 (4,096 m at the defaults). Range
    /// [`FloraParams::LEVEL_RANGE`]; values under `max_levels[0]` add nothing.
    pub far_tree_level: u32,
    /// Camera distance from which the far trees thin out (M4.8 V): the share kept falls as this
    /// over the distance down to `far_tree_keep_min`, and the kept trees grow by the inverse
    /// square root of the share so the forest's cover holds. Design default 300. Range
    /// [`FloraParams::FAR_THIN_RANGE_M`].
    pub far_thin_from_m: f64,
    /// Smallest share of the far trees kept (M4.8 V). Design default 0.25. Range
    /// [`FloraParams::FAR_KEEP_RANGE`].
    pub far_tree_keep_min: f64,
}

impl Default for FloraParams {
    fn default() -> Self {
        Self {
            voxel_m: 0.25,
            spacing_m: [7.0, 16.0, 3.5, 1.25],
            max_levels: [2, 1, 0, 0],
            cover: 1.0,
            tree_line_c: 6.7,
            season_amplitude_c: 10.0,
            slope_share: 0.8,
            variants: 3,
            stand_scale_m: 400.0,
            clearing_share: 0.15,
            disturbance_scale_m: 1500.0,
            max_age_scale: 1.6,
            far_tree_level: 4,
            far_thin_from_m: 300.0,
            far_tree_keep_min: 0.25,
        }
    }
}

impl FloraParams {
    /// Supported range of `voxel_m`.
    pub const VOXEL_RANGE_M: RangeInclusive<f64> = 0.1..=0.5;
    /// Supported range of each entry of `spacing_m`, by layer.
    pub const SPACING_RANGES_M: [RangeInclusive<f64>; 4] =
        [2.0..=50.0, 2.0..=100.0, 1.0..=20.0, 0.5..=5.0];
    /// Supported range of each entry of `max_levels`.
    pub const LEVEL_RANGE: RangeInclusive<u32> = 0..=5;
    /// Supported range of `cover`.
    pub const COVER_RANGE: RangeInclusive<f64> = 0.0..=2.0;
    /// Supported range of `tree_line_c`.
    pub const TREE_LINE_RANGE_C: RangeInclusive<f64> = 0.0..=15.0;
    /// Supported range of `season_amplitude_c`.
    pub const SEASON_RANGE_C: RangeInclusive<f64> = 0.0..=30.0;
    /// Supported range of `slope_share`.
    pub const SLOPE_SHARE_RANGE: RangeInclusive<f64> = 0.1..=1.0;
    /// Supported range of `variants`.
    pub const VARIANTS_RANGE: RangeInclusive<u32> = 1..=8;
    /// Supported range of `stand_scale_m`.
    pub const STAND_SCALE_RANGE_M: RangeInclusive<f64> = 100.0..=2000.0;
    /// Supported range of `clearing_share`.
    pub const CLEARING_SHARE_RANGE: RangeInclusive<f64> = 0.0..=0.5;
    /// Supported range of `disturbance_scale_m`.
    pub const DISTURBANCE_SCALE_RANGE_M: RangeInclusive<f64> = 300.0..=6000.0;
    /// Supported range of `max_age_scale`.
    pub const MAX_AGE_SCALE_RANGE: RangeInclusive<f64> = 1.0..=2.5;
    /// Supported range of `far_thin_from_m`.
    pub const FAR_THIN_RANGE_M: RangeInclusive<f64> = 50.0..=5000.0;
    /// Supported range of `far_tree_keep_min`.
    pub const FAR_KEEP_RANGE: RangeInclusive<f64> = 0.1..=1.0;

    /// Checks every field against its supported range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let u32_range = |r: &RangeInclusive<u32>| f64::from(*r.start())..=f64::from(*r.end());
        check("flora.voxel_m", self.voxel_m, &Self::VOXEL_RANGE_M)?;
        for (spacing, range) in self.spacing_m.iter().zip(&Self::SPACING_RANGES_M) {
            check("flora.spacing_m", *spacing, range)?;
        }
        for level in self.max_levels {
            check(
                "flora.max_levels",
                f64::from(level),
                &u32_range(&Self::LEVEL_RANGE),
            )?;
        }
        check("flora.cover", self.cover, &Self::COVER_RANGE)?;
        check(
            "flora.tree_line_c",
            self.tree_line_c,
            &Self::TREE_LINE_RANGE_C,
        )?;
        check(
            "flora.season_amplitude_c",
            self.season_amplitude_c,
            &Self::SEASON_RANGE_C,
        )?;
        check(
            "flora.slope_share",
            self.slope_share,
            &Self::SLOPE_SHARE_RANGE,
        )?;
        check(
            "flora.variants",
            f64::from(self.variants),
            &u32_range(&Self::VARIANTS_RANGE),
        )?;
        check(
            "flora.stand_scale_m",
            self.stand_scale_m,
            &Self::STAND_SCALE_RANGE_M,
        )?;
        check(
            "flora.clearing_share",
            self.clearing_share,
            &Self::CLEARING_SHARE_RANGE,
        )?;
        check(
            "flora.disturbance_scale_m",
            self.disturbance_scale_m,
            &Self::DISTURBANCE_SCALE_RANGE_M,
        )?;
        check(
            "flora.max_age_scale",
            self.max_age_scale,
            &Self::MAX_AGE_SCALE_RANGE,
        )?;
        check(
            "flora.far_tree_level",
            f64::from(self.far_tree_level),
            &u32_range(&Self::LEVEL_RANGE),
        )?;
        check(
            "flora.far_thin_from_m",
            self.far_thin_from_m,
            &Self::FAR_THIN_RANGE_M,
        )?;
        check(
            "flora.far_tree_keep_min",
            self.far_tree_keep_min,
            &Self::FAR_KEEP_RANGE,
        )
    }
}

pub(crate) fn check(
    field: &'static str,
    value: f64,
    range: &RangeInclusive<f64>,
) -> Result<(), ConfigError> {
    if value.is_finite() && range.contains(&value) {
        Ok(())
    } else {
        Err(ConfigError::OutOfRange {
            field,
            value,
            min: *range.start(),
            max: *range.end(),
        })
    }
}

/// `hi` must exceed `lo` (`strict`) or at least equal it; reported as `hi` out of the range from
/// `lo` up.
pub(crate) fn check_order(
    field: &'static str,
    lo: f64,
    hi: f64,
    strict: bool,
) -> Result<(), ConfigError> {
    if hi > lo || (!strict && hi == lo) {
        Ok(())
    } else {
        Err(ConfigError::OutOfRange {
            field,
            value: hi,
            min: lo,
            max: f64::INFINITY,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planet(text: &str) -> Result<PlanetParams, ConfigError> {
        let p: PlanetParams = ron::from_str(text)?;
        p.validate()?;
        Ok(p)
    }

    /// `waterfall_slope` parses at both ends of its range over a cascade slope under it, and
    /// is refused at or under the cascade slope.
    #[test]
    fn waterfall_slope_range_and_order() {
        let range = TerrainParams::WATERFALL_SLOPE_RANGE;
        for v in [*range.start(), *range.end()] {
            let cascade = 0.5 * v;
            let riffle = (0.5 * cascade).min(0.1);
            let p = planet(&format!(
                "(terrain: (waterfall_slope: {v:?}, cascade_slope: {cascade:?}, riffle_slope: {riffle:?}))"
            ))
            .unwrap_or_else(|e| panic!("waterfall_slope = {v}: {e}"));
            assert_eq!(p.terrain.waterfall_slope, v);
        }
        assert!(planet("(terrain: (waterfall_slope: 0.04, cascade_slope: 0.04))").is_err());
    }

    #[test]
    fn design_defaults() {
        let c = WorldConfig::default();
        assert_eq!(c.voxel_size_m, 1.0);
        assert_eq!(c.chunk_extent_m(), 32.0);
        assert_eq!(c.seed, 1);
        assert_eq!(c.lod_levels, 14);
        assert_eq!(c.top_level(), 13);
        assert_eq!(c.level_voxel_size_m(13), 8192.0);
        assert_eq!(c.origin_rebase_m, 4000.0);
        c.validate().unwrap();
        let p = PlanetParams::default();
        assert_eq!(p.radius_m(), 600_000.0);
        assert!((p.gm_m3_s2() - 9.81 * 3.6e11).abs() < 1.0e3);
        assert_eq!(p.atlas.cells_per_face, 512);
        p.validate().unwrap();
    }

    #[test]
    fn a_radius_override_keeps_the_proportions() {
        let p = PlanetParams::default().with_radius_km(10.0);
        p.validate().unwrap();
        assert_eq!(p.radius_km, 10.0);
        let height = (10.0f64 / 600.0).sqrt();
        assert!((p.atlas.relief_m - 4000.0 * height).abs() < 1e-9);
        assert!((p.atlas.ocean_depth_m - 3000.0 * height).abs() < 1e-9);
        assert!((p.terrain.relief_noise_m - 500.0 * height).abs() < 1e-9);
        assert!((p.terrain.wavelength_m - 6000.0 * height).abs() < 1e-9);
        assert!((p.atlas.river_area_km2 - 40.0 / 3600.0).abs() < 1e-9);
        assert!((p.atlas.moisture_range_km - 800.0 / 60.0).abs() < 1e-9);
        assert_eq!(p.terrain.river_width_coeff, 4.0);
        assert!((p.terrain.river_width_cap_m - 150.0 / 60.0).abs() < 1e-9);
        assert!((p.terrain.river_depth_cap_m - 25.0 * height).abs() < 1e-9);
        assert!((p.terrain.river_depth_coeff - 0.3 * 60.0f64.sqrt().sqrt()).abs() < 1e-9);
        // The erosion filter's depth and spacing both follow the relief, so its gullies keep
        // their slope (D54).
        assert!((p.terrain.erosion_amplitude_m - 80.0 * height).abs() < 1e-9);
        assert!((p.terrain.erosion_wavelength_m - 1600.0 * height).abs() < 1e-9);
        assert!((p.terrain.erosion_floor_hand_m - 30.0 * height).abs() < 1e-9);
        let slope = |t: &TerrainParams| t.erosion_amplitude_m / t.erosion_wavelength_m;
        assert!((slope(&p.terrain) - slope(&TerrainParams::default())).abs() < 1e-12);
        let same = PlanetParams::default().with_radius_km(600.0);
        assert_eq!(same, PlanetParams::default());
        PlanetParams::default()
            .with_radius_km(1.0)
            .validate()
            .unwrap();
        PlanetParams::default()
            .with_radius_km(6371.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn shipped_world_ron_holds_the_design_defaults_of_the_shipped_planet() {
        let text = include_str!("../../../assets/config/world.ron");
        // The seed and the levels of the 300 km planet of system.ron (D73).
        assert_eq!(
            WorldConfig::from_ron_str(text).unwrap(),
            WorldConfig {
                seed: 12,
                lod_levels: 13,
                ..WorldConfig::default()
            }
        );
    }

    #[test]
    fn vegetation_ranges_are_accepted_at_both_ends_and_rejected_beyond() {
        let world =
            |lighting: &str| WorldConfig::from_ron_str(&format!("(lighting: ({lighting}))"));
        for (field, range) in [
            ("vegetation_range_m", LightingParams::VEGETATION_RANGE_M),
            ("vegetation_lod_m", LightingParams::VEGETATION_LOD_RANGE_M),
            ("ground_plant_range_m", LightingParams::GROUND_PLANT_RANGE_M),
            (
                "ground_plant_full_m",
                LightingParams::GROUND_PLANT_FULL_RANGE_M,
            ),
            ("shrub_range_m", LightingParams::GROUND_PLANT_RANGE_M),
            ("shrub_full_m", LightingParams::GROUND_PLANT_FULL_RANGE_M),
            ("impostor_range_m", LightingParams::IMPOSTOR_RANGE_M),
            ("impostor_from_m", LightingParams::IMPOSTOR_FROM_RANGE_M),
            ("canopy_relief", LightingParams::CANOPY_RELIEF_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                world(&format!("{field}: {v:?}")).unwrap_or_else(|e| panic!("{field}: {e}"));
            }
            let beyond = *range.end() * 2.0 + 1.0;
            assert!(world(&format!("{field}: {beyond:?}")).is_err(), "{field}");
        }
        for v in [0, 4] {
            world(&format!("vegetation_shadow_cascades: {v}")).unwrap();
        }
        assert!(world("vegetation_shadow_cascades: 5").is_err());
        let flora = |text: &str| planet(&format!("(flora: ({text}))"));
        for (field, range) in [
            ("voxel_m", FloraParams::VOXEL_RANGE_M),
            ("cover", FloraParams::COVER_RANGE),
            ("tree_line_c", FloraParams::TREE_LINE_RANGE_C),
            ("season_amplitude_c", FloraParams::SEASON_RANGE_C),
            ("slope_share", FloraParams::SLOPE_SHARE_RANGE),
            ("stand_scale_m", FloraParams::STAND_SCALE_RANGE_M),
            ("clearing_share", FloraParams::CLEARING_SHARE_RANGE),
            (
                "disturbance_scale_m",
                FloraParams::DISTURBANCE_SCALE_RANGE_M,
            ),
            ("max_age_scale", FloraParams::MAX_AGE_SCALE_RANGE),
            ("far_thin_from_m", FloraParams::FAR_THIN_RANGE_M),
            ("far_tree_keep_min", FloraParams::FAR_KEEP_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                flora(&format!("{field}: {v:?}")).unwrap_or_else(|e| panic!("{field}: {e}"));
            }
            assert!(flora(&format!("{field}: {:?}", *range.end() + 1.0)).is_err());
        }
        for end in [0usize, 1] {
            let spacing = FloraParams::SPACING_RANGES_M
                .clone()
                .map(|r| if end == 0 { *r.start() } else { *r.end() });
            let text = format!(
                "spacing_m: ({:?}, {:?}, {:?}, {:?})",
                spacing[0], spacing[1], spacing[2], spacing[3]
            );
            flora(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
        }
        assert!(flora("spacing_m: (7.0, 16.0, 3.5, 0.1)").is_err());
        flora("max_levels: (0, 0, 0, 0)").unwrap();
        flora("max_levels: (5, 5, 5, 5)").unwrap();
        assert!(flora("max_levels: (6, 2, 1, 0)").is_err());
        flora("far_tree_level: 0").unwrap();
        flora("far_tree_level: 5").unwrap();
        assert!(flora("far_tree_level: 6").is_err());
        flora("variants: 1").unwrap();
        flora("variants: 8").unwrap();
        assert!(flora("variants: 0").is_err());
    }

    #[test]
    fn missing_fields_take_defaults() {
        assert_eq!(
            WorldConfig::from_ron_str("()").unwrap(),
            WorldConfig::default()
        );
        assert_eq!(planet("()").unwrap(), PlanetParams::default());
        assert_eq!(
            planet("(terrain: (octaves: 3))").unwrap().terrain.octaves,
            3
        );
    }

    #[test]
    fn atmosphere_defaults_reproduce_earth_coefficients() {
        // Earth: 6360 km radius with a 100 km atmosphere (Hillaire 2020).
        let earth = AtmosphereParams {
            height_fraction: 100.0 / 6360.0,
            mie_scattering_optical_depth: 0.0048,
            mie_absorption_optical_depth: 0.00528,
            ..AtmosphereParams::default()
        };
        let r = 6_360_000.0;
        let rayleigh = earth.rayleigh_scattering_per_m(r);
        for (got, want) in rayleigh.iter().zip([5.802e-6, 13.558e-6, 33.1e-6]) {
            assert!((got / want - 1.0).abs() < 1.0e-3, "{got} vs {want}");
        }
        let (mie_s, mie_a) = earth.mie_per_m(r);
        assert!((mie_s / 3.996e-6 - 1.0).abs() < 2.0e-3);
        assert!((mie_a / 4.40e-6 - 1.0).abs() < 2.0e-3);
        let ozone = earth.ozone_absorption_per_m(r);
        assert!((ozone[1] / 1.881e-6 - 1.0).abs() < 2.0e-3);
        // A 10 km planet keeps the optical depths, so its coefficients are 636 times larger.
        let small = AtmosphereParams::default().rayleigh_scattering_per_m(10_000.0);
        assert!((small[2] * 1000.0 * 0.08 - 0.2648).abs() < 1.0e-9);
    }

    /// The exit check of D44: Earth's inputs reproduce the default Rayleigh and ozone optical
    /// depths exactly, because `from_physical` is calibrated per channel against them (the
    /// defaults are the reference look; other worlds scale from Earth by first principles). The
    /// calibrations are the defaults over the first principles result for Earth: 1.135, 1.120
    /// and 1.093 for Rayleigh, since the defaults (Hillaire 2020's sea level coefficients, 5.802,
    /// 13.558 and 33.1 per Mm, over an 8 km scale height) sit that far above Earth's measured
    /// Rayleigh optical depth (0.097 at 550 nm, Bodhaine et al. 1999), and 1.0005, 0.9996 and
    /// 1.0038 for ozone. The Mie depths are not calibrated: the default aerosol depth of
    /// [`PhysicalAtmosphere`] is the art direction's 0.022, about twice the extinction and four
    /// times the scattering of Hillaire's Earth (0.0048 scattering, 0.00528 absorption); the check
    /// is that the split follows the input.
    #[test]
    fn earth_inputs_give_the_default_optical_depths() {
        let d = AtmosphereParams::default();
        let earth = AtmosphereParams::from_physical(&PhysicalAtmosphere::default(), 6_360_000.0);
        let error = |a: f64, b: f64| a / b - 1.0;
        for c in 0..3 {
            let e = error(earth.rayleigh_optical_depth[c], d.rayleigh_optical_depth[c]);
            assert!(e.abs() < 1e-12, "Rayleigh channel {c}: {e}");
            let e = error(earth.ozone_optical_depth[c], d.ozone_optical_depth[c]);
            assert!(e.abs() < 1e-12, "ozone channel {c}: {e}");
        }
        for (got, want) in rayleigh_calibration().iter().zip([1.135, 1.120, 1.093]) {
            assert!((got - want).abs() < 0.001, "Rayleigh calibration {got}");
        }
        for (got, want) in ozone_calibration().iter().zip([1.0005, 0.9996, 1.0038]) {
            assert!((got - want).abs() < 0.0001, "ozone calibration {got}");
        }
        let sigma = air_rayleigh_cross_section_m2(0.55);
        assert!((sigma / 4.51e-31 - 1.0).abs() < 0.005, "{sigma}");
        let aerosol = earth.mie_scattering_optical_depth + earth.mie_absorption_optical_depth;
        assert!((aerosol - PhysicalAtmosphere::default().aerosol_optical_depth).abs() < 1e-12);
        let mie = error(
            earth.mie_scattering_optical_depth,
            d.mie_scattering_optical_depth,
        );
        assert!(mie.abs() < 1e-9);
        assert_eq!(
            earth.rayleigh_scale_height_fraction,
            d.rayleigh_scale_height_fraction
        );
        // 12.5 scale heights of 8.43 km: a 105 km atmosphere.
        let top_km = earth.top_m(6_360_000.0) / 1000.0;
        assert!((105.0..106.0).contains(&top_km), "{top_km}");
        earth.validate().unwrap();
        // Half the pressure halves the Rayleigh column and a hotter column lifts the top; a
        // heavier gas at the same pressure holds half the molecules; the ozone and the aerosols
        // follow their inputs.
        let thin = AtmosphereParams::from_physical(
            &PhysicalAtmosphere {
                surface_pressure_pa: 50_662.5,
                temperature_k: 2.0 * 288.15,
                ..PhysicalAtmosphere::default()
            },
            6_360_000.0,
        );
        let ratio = thin.rayleigh_optical_depth[1] / earth.rayleigh_optical_depth[1];
        assert!((ratio - 0.5).abs() < 1e-9);
        assert!((thin.height_fraction / earth.height_fraction - 2.0).abs() < 1e-9);
        let heavy = AtmosphereParams::from_physical(
            &PhysicalAtmosphere {
                molar_mass_kg_mol: 2.0 * 0.028_964_4,
                ozone_column_du: 150.0,
                aerosol_optical_depth: 0.1,
                ..PhysicalAtmosphere::default()
            },
            6_360_000.0,
        );
        let ratio = heavy.rayleigh_optical_depth[0] / earth.rayleigh_optical_depth[0];
        assert!((ratio - 0.5).abs() < 1e-9);
        let ratio = heavy.ozone_optical_depth[1] / earth.ozone_optical_depth[1];
        assert!((ratio - 0.5).abs() < 1e-9);
        let aerosol = heavy.mie_scattering_optical_depth + heavy.mie_absorption_optical_depth;
        assert!((aerosol - 0.1).abs() < 1e-12);
    }

    #[test]
    fn lighting_ranges_are_accepted_at_both_ends() {
        let world = |lighting: &str| {
            WorldConfig::from_ron_str(&format!("(lighting: ({lighting}))"))
                .unwrap_or_else(|e| panic!("{lighting}: {e}"))
        };
        let u32_fields = [
            ("shadow_cascades", LightingParams::SHADOW_CASCADES_RANGE),
            ("shadow_map_size", LightingParams::SHADOW_MAP_SIZE_RANGE),
            ("star_count", LightingParams::STAR_COUNT_RANGE),
        ];
        for (field, range) in u32_fields {
            for v in [*range.start(), *range.end()] {
                world(&format!("{field}: {v}"));
            }
        }
        let f64_fields = [
            (
                "shadow_distance_max_m",
                LightingParams::SHADOW_DISTANCE_RANGE_M,
            ),
            (
                "shadow_caster_reach_m",
                LightingParams::SHADOW_CASTER_REACH_RANGE_M,
            ),
            ("ao_radius_m", LightingParams::AO_RADIUS_RANGE_M),
            ("ao_fade_m", LightingParams::AO_FADE_RANGE_M),
            ("bloom_intensity", LightingParams::UNIT_RANGE),
            ("night_adaptation", LightingParams::UNIT_RANGE),
            ("star_magnitude_limit", LightingParams::STAR_MAGNITUDE_RANGE),
        ];
        for (field, range) in f64_fields {
            for v in [*range.start(), *range.end()] {
                world(&format!("{field}: {v:?}"));
            }
        }
        let splits = LightingParams::SHADOW_SPLIT_RANGE_M;
        world(&format!(
            "shadow_splits_m: ({:?}, 3.0, {:?})",
            splits.start(),
            splits.end()
        ));
        let factors = LightingParams::SHADOW_SPLIT_FACTOR_RANGE;
        world(&format!(
            "shadow_altitude_split_factors: ({:?}, {:?}, {:?})",
            factors.start(),
            factors.start(),
            factors.end()
        ));
        let fade = LightingParams::SHADOW_FADE_RANGE_M;
        world(&format!(
            "shadow_fade_m: ({:?}, {:?})",
            fade.start(),
            fade.end()
        ));
        let ev = LightingParams::EXPOSURE_RANGE_EV;
        world(&format!(
            "exposure_range_ev: ({:?}, {:?})",
            ev.start(),
            ev.end()
        ));
        let s = LightingParams::ADAPTATION_RANGE_S;
        for v in [*s.start(), *s.end()] {
            world(&format!("adaptation_s: ({v:?}, {v:?})"));
        }
        for (field, range) in [
            ("biome_band_c", TerrainParams::BIOME_BAND_RANGE_C),
            (
                "biome_band_moisture",
                TerrainParams::BIOME_BAND_MOISTURE_RANGE,
            ),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("(terrain: ({field}: {v:?}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            (
                "sky_ambient_scale",
                AtmosphereParams::SKY_AMBIENT_SCALE_RANGE,
            ),
            ("mie_tint", AtmosphereParams::FRACTION_RANGE),
            ("night_radiance", AtmosphereParams::NIGHT_RADIANCE_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                let value = if field == "sky_ambient_scale" {
                    format!("{v:?}")
                } else {
                    format!("({v:?}, {v:?}, {v:?})")
                };
                planet(&format!("(atmosphere: ({field}: {value}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
    }

    #[test]
    fn lighting_out_of_range_or_out_of_order_is_rejected() {
        for text in [
            "(lighting: (shadow_cascades: 5))",
            "(lighting: (shadow_map_size: 256))",
            "(lighting: (shadow_splits_m: (20.0, 10.0, 1000.0)))",
            "(lighting: (shadow_splits_m: (20.0, 150.0, 30000.0)))",
            "(lighting: (shadow_altitude_split_factors: (8.0, 1.5, 40.0)))",
            "(lighting: (shadow_fade_m: (6000.0, 3000.0)))",
            "(lighting: (exposure_range_ev: (14.0, -3.0)))",
            "(lighting: (ao_radius_m: 0.1))",
            "(lighting: (bloom_intensity: 1.5))",
            "(lighting: (adaptation_s: (0.0, 3.0)))",
            "(lighting: (star_count: 50001))",
            "(lighting: (star_magnitude_limit: -1.0))",
        ] {
            let r = WorldConfig::from_ron_str(text);
            assert!(matches!(r, Err(ConfigError::OutOfRange { .. })), "{text}");
        }
        assert!(matches!(
            WorldConfig::from_ron_str("(lighting: (shadow_map_size: 1000))"),
            Err(ConfigError::NotPowerOfTwo { .. })
        ));
        for text in [
            "(terrain: (biome_band_c: -1.0))",
            "(terrain: (biome_band_moisture: 0.6))",
            "(atmosphere: (sky_ambient_scale: 5.0))",
            "(atmosphere: (mie_tint: (1.0, 1.5, 1.0)))",
            "(atmosphere: (night_radiance: (0.0, 0.0, 0.1)))",
        ] {
            let r = planet(text);
            assert!(matches!(r, Err(ConfigError::OutOfRange { .. })), "{text}");
        }
    }

    #[test]
    fn both_ends_of_every_range_are_accepted() {
        for v in [
            *WorldConfig::VOXEL_SIZE_RANGE_M.start(),
            *WorldConfig::VOXEL_SIZE_RANGE_M.end(),
        ] {
            let c = WorldConfig::from_ron_str(&format!("(voxel_size_m: {v})")).unwrap();
            assert_eq!(c.voxel_size_m, v);
        }
        for v in [
            *WorldConfig::LOD_LEVELS_RANGE.start(),
            *WorldConfig::LOD_LEVELS_RANGE.end(),
        ] {
            let c = WorldConfig::from_ron_str(&format!("(lod_levels: {v})")).unwrap();
            assert_eq!(c.lod_levels, v);
        }
        for (field, range) in [
            ("lod_radius_chunks", WorldConfig::LOD_RADIUS_RANGE_CHUNKS),
            (
                "lod_hysteresis_chunks",
                WorldConfig::LOD_HYSTERESIS_RANGE_CHUNKS,
            ),
            ("lod_lead_s", WorldConfig::LOD_LEAD_RANGE_S),
            ("lod_fade_s", WorldConfig::LOD_FADE_RANGE_S),
            ("origin_rebase_m", WorldConfig::ORIGIN_REBASE_RANGE_M),
        ] {
            for v in [*range.start(), *range.end()] {
                WorldConfig::from_ron_str(&format!("({field}: {v:?})"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            ("radius_km", PlanetParams::RADIUS_RANGE_KM),
            (
                "surface_gravity_m_s2",
                PlanetParams::SURFACE_GRAVITY_RANGE_M_S2,
            ),
            ("rotation_period_s", PlanetParams::ROTATION_PERIOD_RANGE_S),
            ("axial_tilt_deg", PlanetParams::AXIAL_TILT_RANGE_DEG),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("({field}: {v:?})"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            ("relief_noise_m", TerrainParams::AMPLITUDE_RANGE_M),
            ("plains_roughness", TerrainParams::UNIT_RANGE),
            ("wavelength_m", TerrainParams::WAVELENGTH_RANGE_M),
            (
                "detail_amplitude_m",
                TerrainParams::DETAIL_AMPLITUDE_RANGE_M,
            ),
            (
                "detail_wavelength_m",
                TerrainParams::DETAIL_WAVELENGTH_RANGE_M,
            ),
            ("beach_height_m", TerrainParams::BEACH_HEIGHT_RANGE_M),
            ("lake_beach_height_m", TerrainParams::BEACH_HEIGHT_RANGE_M),
            ("lake_bed_noise", TerrainParams::UNIT_RANGE),
            ("lake_shelf_m", TerrainParams::LAKE_SHELF_RANGE_M),
            ("lake_drop_m", TerrainParams::LAKE_DROP_RANGE_M),
            ("grass_depth_m", TerrainParams::SOIL_DEPTH_RANGE_M),
            ("soil_depth_m", TerrainParams::SOIL_DEPTH_RANGE_M),
            ("rock_slope", TerrainParams::ROCK_SLOPE_RANGE),
            ("river_width_coeff", TerrainParams::RIVER_WIDTH_COEFF_RANGE),
            ("river_width_cap_m", TerrainParams::RIVER_WIDTH_RANGE_M),
            ("river_depth_coeff", TerrainParams::RIVER_DEPTH_COEFF_RANGE),
            ("river_depth_cap_m", TerrainParams::RIVER_DEPTH_RANGE_M),
            ("river_min_depth_m", TerrainParams::RIVER_MIN_DEPTH_RANGE_M),
            ("valley_side_slope", TerrainParams::VALLEY_SIDE_SLOPE_RANGE),
            ("valley_reach_max_m", TerrainParams::VALLEY_REACH_RANGE_M),
            ("braid_min_width_m", TerrainParams::BRAID_MIN_WIDTH_RANGE_M),
            (
                "confluence_blend_m",
                TerrainParams::CONFLUENCE_BLEND_RANGE_M,
            ),
            ("point_bar_bend", TerrainParams::UNIT_RANGE),
            (
                "cascade_step_widths",
                TerrainParams::CASCADE_STEP_RANGE_WIDTHS,
            ),
            (
                "meander_min_wavelength_m",
                TerrainParams::MEANDER_MIN_WAVELENGTH_RANGE_M,
            ),
            ("riparian_height_m", TerrainParams::RIPARIAN_HEIGHT_RANGE_M),
            ("riparian_gain", TerrainParams::UNIT_RANGE),
            ("patch_moisture_close", TerrainParams::PATCH_CLOSE_RANGE),
            ("marsh_hand_m", TerrainParams::MARSH_HEIGHT_RANGE_M),
            ("exposure_slope_from", TerrainParams::EXPOSURE_SLOPE_RANGE),
            ("exposure_crest_m", TerrainParams::EXPOSURE_CREST_RANGE_M),
            (
                "exposure_convexity_full",
                TerrainParams::EXPOSURE_CONVEXITY_RANGE,
            ),
            ("wet_bank_height_m", TerrainParams::WET_BANK_HEIGHT_RANGE_M),
            (
                "erosion_amplitude_m",
                TerrainParams::EROSION_AMPLITUDE_RANGE_M,
            ),
            (
                "erosion_wavelength_m",
                TerrainParams::EROSION_WAVELENGTH_RANGE_M,
            ),
            ("erosion_sharpness", TerrainParams::UNIT_RANGE),
            ("erosion_slope", TerrainParams::EROSION_SLOPE_RANGE),
            ("erosion_floor_hand_m", TerrainParams::EROSION_FLOOR_RANGE_M),
            (
                "valley_width_factor",
                TerrainParams::VALLEY_WIDTH_FACTOR_RANGE,
            ),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("(terrain: ({field}: {v:?}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            ("ocean_fraction", AtlasParams::OCEAN_FRACTION_RANGE),
            ("relief_m", AtlasParams::RELIEF_RANGE_M),
            ("ocean_depth_m", AtlasParams::OCEAN_DEPTH_RANGE_M),
            ("erosion_strength", AtlasParams::UNIT_RANGE),
            ("river_area_km2", AtlasParams::RIVER_AREA_RANGE_KM2),
            ("equator_temperature_c", AtlasParams::TEMPERATURE_RANGE_C),
            ("pole_temperature_c", AtlasParams::TEMPERATURE_RANGE_C),
            (
                "lapse_rate_c_per_km",
                AtlasParams::LAPSE_RATE_RANGE_C_PER_KM,
            ),
            ("moisture_range_km", AtlasParams::MOISTURE_RANGE_RANGE_KM),
            ("snow_temperature_c", AtlasParams::TEMPERATURE_RANGE_C),
            ("precipitation_m", AtlasParams::PRECIPITATION_RANGE_M),
            ("precipitation_erosion", AtlasParams::UNIT_RANGE),
            (
                "province_spacing_km",
                AtlasParams::PROVINCE_SPACING_RANGE_KM,
            ),
            ("landmark_density", AtlasParams::LANDMARK_DENSITY_RANGE),
            ("monolith_height_m", AtlasParams::MONOLITH_HEIGHT_RANGE_M),
            ("arch_span_m", AtlasParams::ARCH_SPAN_RANGE_M),
            ("canyon_depth_m", AtlasParams::CANYON_DEPTH_RANGE_M),
            ("mesa_height_m", AtlasParams::MESA_HEIGHT_RANGE_M),
            ("volcano_height_m", AtlasParams::VOLCANO_HEIGHT_RANGE_M),
            ("crater_flux", AtlasParams::CRATER_FLUX_RANGE),
            ("lake_runoff_share", AtlasParams::LAKE_RUNOFF_SHARE_RANGE),
            ("lake_evaporation", AtlasParams::LAKE_EVAPORATION_RANGE),
            ("playa_share", AtlasParams::PLAYA_SHARE_RANGE),
            ("lake_ice_temperature_c", AtlasParams::TEMPERATURE_RANGE_C),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("(atlas: ({field}: {v:?}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            ("cells_per_face", AtlasParams::CELLS_PER_FACE_RANGE),
            ("plate_count", AtlasParams::PLATE_COUNT_RANGE),
            ("erosion_steps", AtlasParams::EROSION_STEPS_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("(atlas: ({field}: {v}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
        for (field, range) in [
            ("height_fraction", AtmosphereParams::HEIGHT_FRACTION_RANGE),
            (
                "rayleigh_scale_height_fraction",
                AtmosphereParams::SCALE_HEIGHT_FRACTION_RANGE,
            ),
            ("mie_asymmetry", AtmosphereParams::MIE_ASYMMETRY_RANGE),
            (
                "mie_scattering_optical_depth",
                AtmosphereParams::OPTICAL_DEPTH_RANGE,
            ),
            ("ozone_centre_fraction", AtmosphereParams::FRACTION_RANGE),
        ] {
            for v in [*range.start(), *range.end()] {
                planet(&format!("(atmosphere: ({field}: {v:?}))"))
                    .unwrap_or_else(|e| panic!("{field} = {v}: {e}"));
            }
        }
    }

    #[test]
    fn out_of_range_is_rejected() {
        for text in [
            "(voxel_size_m: 0.1)",
            "(voxel_size_m: 8.0)",
            "(voxel_size_m: 0.0)",
            "(voxel_size_m: -1.0)",
            "(lod_levels: 3)",
            "(lod_levels: 15)",
            "(lod_radius_chunks: 1.0)",
            "(origin_rebase_m: 100.0)",
            "(voxel_size_m: 0.25, origin_rebase_m: 16000.0)",
        ] {
            let r = WorldConfig::from_ron_str(text);
            assert!(matches!(r, Err(ConfigError::OutOfRange { .. })), "{text}");
        }
        for text in [
            "(radius_km: 0.5)",
            "(radius_km: 7000.0)",
            "(surface_gravity_m_s2: 0.0)",
            "(terrain: (octaves: 0))",
            "(terrain: (octaves: 13))",
            "(terrain: (wavelength_m: 1.0))",
            "(terrain: (rock_slope: 0.0))",
            "(terrain: (relief_noise_m: -1.0))",
            "(terrain: (plains_roughness: 1.5))",
            "(terrain: (valley_width_factor: 0.5))",
            "(atlas: (cells_per_face: 32))",
            "(atlas: (cells_per_face: 4096))",
            "(atlas: (ocean_fraction: 0.99))",
            "(atlas: (plate_count: 2))",
            "(terrain: (grass_depth_m: -5.0))",
            "(terrain: (grass_depth_m: 1e300))",
            "(atmosphere: (height_fraction: 0.0))",
            "(atmosphere: (ozone_width_fraction: 0.0))",
            "(atmosphere: (mie_asymmetry: 1.0))",
            "(atmosphere: (rayleigh_optical_depth: (0.1, -0.1, 0.1)))",
        ] {
            let r = planet(text);
            assert!(matches!(r, Err(ConfigError::OutOfRange { .. })), "{text}");
        }
    }

    #[test]
    fn voxel_sizes_must_be_powers_of_two() {
        for v in [0.25, 0.5, 1.0, 2.0, 4.0] {
            WorldConfig::from_ron_str(&format!("(voxel_size_m: {v:?})")).unwrap();
        }
        for v in [0.3, 0.75, 1.5, 3.0] {
            assert!(matches!(
                WorldConfig::from_ron_str(&format!("(voxel_size_m: {v:?})")),
                Err(ConfigError::NotPowerOfTwo { .. })
            ));
        }
        assert!(WorldConfig::default().max_origin_rebase_m() > 30_000.0);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        assert!(matches!(
            WorldConfig::from_ron_str("(voxel_size: 1.0)"),
            Err(ConfigError::Parse(_))
        ));
        assert!(matches!(
            WorldConfig::from_ron_str("(terrain: (octaves: 3))"),
            Err(ConfigError::Parse(_))
        ));
        assert!(matches!(
            planet("(terrain: (height: 1.0))"),
            Err(ConfigError::Parse(_))
        ));
    }

    /// The planet presets shipped in `assets/config/planets/` (D69).
    const PRESETS: [&str; 3] = ["default", "light-dry-old", "heavy-wet-young"];

    /// The physical atmosphere each preset's `atmosphere` block was derived from with
    /// [`AtmosphereParams::from_physical`] at its radius (the default keeps the art directed
    /// defaults, which are Earth's inputs).
    fn preset_physical(name: &str) -> PhysicalAtmosphere {
        match name {
            // Thin, cold and dusty: a tenth of Earth's pressure on a light world.
            "light-dry-old" => PhysicalAtmosphere {
                surface_pressure_pa: 10_130.0,
                gravity_m_s2: 3.7,
                temperature_k: 240.0,
                molar_mass_kg_mol: 0.034,
                aerosol_optical_depth: 0.5,
                ozone_column_du: 0.0,
            },
            // Thick, warm and humid: about 2.5 times Earth's pressure on a heavy world.
            "heavy-wet-young" => PhysicalAtmosphere {
                surface_pressure_pa: 253_000.0,
                gravity_m_s2: 14.0,
                temperature_k: 300.0,
                molar_mass_kg_mol: 0.028_964_4,
                aerosol_optical_depth: 0.4,
                ozone_column_du: 300.0,
            },
            _ => PhysicalAtmosphere::default(),
        }
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 2.0e-3 * b.abs().max(1.0e-6)
    }

    #[test]
    #[ignore = "prints the atmosphere blocks of the presets"]
    fn print_preset_atmospheres() {
        for name in PRESETS {
            let a = AtmosphereParams::from_physical(&preset_physical(name), 600_000.0);
            println!("{name}: {a:?}");
        }
    }

    #[test]
    fn effective_relief_is_the_relief_at_earth_gravity() {
        let p = PlanetParams::default();
        assert_eq!(p.surface_gravity_m_s2, PlanetParams::REFERENCE_GRAVITY_M_S2);
        assert_eq!(p.effective_relief_m().to_bits(), 4000.0f64.to_bits());
        assert_eq!(
            p.effective_erosion_strength().to_bits(),
            p.atlas.erosion_strength.to_bits()
        );
        assert_eq!(p.roughness_exponent(), 1.0);
        // Every radius of the parameter runs keeps its relief at the reference gravity.
        for radius_km in [1.0, 10.0, 50.0, 6371.0] {
            let q = p.with_radius_km(radius_km);
            assert_eq!(q.effective_relief_m().to_bits(), q.atlas.relief_m.to_bits());
        }
    }

    #[test]
    fn effective_relief_scales_inversely_with_gravity_and_is_capped() {
        let p = PlanetParams::default();
        let at = |g: f64| {
            PlanetParams {
                surface_gravity_m_s2: g,
                ..p
            }
            .effective_relief_m()
        };
        assert!((at(3.7) - 4000.0 * 9.81 / 3.7).abs() < 1.0e-9);
        assert!((at(14.0) - 4000.0 * 9.81 / 14.0).abs() < 1.0e-9);
        assert!((at(2.0 * 9.81) - 2000.0).abs() < 1.0e-9);
        // The light end is capped by the relief range and the level shell limit (12 km at
        // 600 km); the heavy end stays inside the range.
        let light = at(*PlanetParams::SURFACE_GRAVITY_RANGE_M_S2.start());
        assert_eq!(light, *AtlasParams::RELIEF_RANGE_M.end());
        assert!(light <= PlanetParams::RELIEF_SHELL_SHARE * p.radius_m());
        let heavy = at(*PlanetParams::SURFACE_GRAVITY_RANGE_M_S2.end());
        assert!((heavy - 4000.0 * 9.81 / 30.0).abs() < 1.0e-9);
        assert!(AtlasParams::RELIEF_RANGE_M.contains(&heavy));
        // On a small planet the shell limit binds before the range.
        let small = PlanetParams {
            surface_gravity_m_s2: 1.0,
            ..p.with_radius_km(100.0)
        };
        assert!(small.atlas.relief_m < PlanetParams::RELIEF_SHELL_SHARE * small.radius_m());
        assert_eq!(
            small.effective_relief_m(),
            PlanetParams::RELIEF_SHELL_SHARE * small.radius_m()
        );
        // A relief configured over the shell limit is kept, and gravity never takes the relief
        // under the range.
        let mut tall = p.with_radius_km(10.0);
        tall.atlas.relief_m = 4000.0;
        tall.surface_gravity_m_s2 = 1.0;
        assert_eq!(tall.effective_relief_m(), 4000.0);
        tall.atlas.relief_m = 100.0;
        tall.surface_gravity_m_s2 = 30.0;
        assert_eq!(tall.effective_relief_m(), 100.0);
        let mut last = f64::INFINITY;
        for k in 0..=60 {
            let g = 0.1 + f64::from(k) * 0.49;
            let r = at(g);
            assert!(r <= last && r.is_finite(), "{g}: {r}");
            last = r;
        }
    }

    #[test]
    fn age_and_activity_ranges_and_their_atlas_inputs() {
        let p = PlanetParams::default();
        for age in [
            *PlanetParams::AGE_RANGE_GYR.start(),
            *PlanetParams::AGE_RANGE_GYR.end(),
        ] {
            let q = PlanetParams { age_gyr: age, ..p };
            q.validate().unwrap();
            assert!(AtlasParams::UNIT_RANGE.contains(&q.effective_erosion_strength()));
            assert!(q.roughness_exponent() > 0.0);
        }
        let old = PlanetParams { age_gyr: 8.0, ..p };
        let young = PlanetParams { age_gyr: 1.5, ..p };
        assert!(old.effective_erosion_strength() > p.atlas.erosion_strength);
        assert!(young.effective_erosion_strength() < p.atlas.erosion_strength);
        assert!(old.roughness_exponent() > 1.0 && young.roughness_exponent() < 1.0);
        for activity in [
            *PlanetParams::TECTONIC_ACTIVITY_RANGE.start(),
            *PlanetParams::TECTONIC_ACTIVITY_RANGE.end(),
        ] {
            PlanetParams {
                tectonic_activity: activity,
                ..p
            }
            .validate()
            .unwrap();
        }
        for bad in [
            PlanetParams { age_gyr: 0.1, ..p },
            PlanetParams { age_gyr: 12.0, ..p },
            PlanetParams {
                tectonic_activity: 0.1,
                ..p
            },
            PlanetParams {
                tectonic_activity: 2.5,
                ..p
            },
        ] {
            assert!(matches!(
                bad.validate(),
                Err(ConfigError::OutOfRange { .. })
            ));
        }
    }

    #[test]
    fn the_physics_exponents_are_exact_on_every_platform() {
        for e in [
            PlanetParams::GRAVITY_RELIEF_EXPONENT,
            PlanetParams::AGE_EROSION_EXPONENT,
            PlanetParams::AGE_ROUGHNESS_EXPONENT,
            PlanetParams::STABLE_SLOPE_GRAVITY_EXPONENT,
        ] {
            assert!(e == 1.0 || e == 0.5, "{e} would fall back on powf");
        }
        assert_eq!(exact_power(2.65, 1.0), 2.65);
        assert_eq!(exact_power(4.0, 0.5), 2.0);
    }

    #[test]
    fn the_stable_slope_steepens_on_light_worlds() {
        let p = PlanetParams::default();
        assert!((p.max_stable_slope() - PlanetParams::STABLE_SLOPE_AT_REFERENCE).abs() < 1e-12);
        let mut last = f64::INFINITY;
        for g in [0.1, 1.0, 3.7, 9.81, 14.0, 30.0] {
            let s = PlanetParams {
                surface_gravity_m_s2: g,
                ..p
            }
            .max_stable_slope();
            assert!(PlanetParams::STABLE_SLOPE_RANGE.contains(&s));
            assert!(s <= last, "{g}: {s}");
            last = s;
        }
    }

    #[test]
    fn presets_parse_and_validate() {
        for name in PRESETS {
            let p = PlanetParams::load_preset(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            p.validate().unwrap();
            assert_eq!(p.radius_km, 600.0, "{name}");
            // The atmosphere follows its physical inputs (D44), the profile shapes aside.
            let physical = AtmosphereParams::from_physical(&preset_physical(name), p.radius_m());
            let a = p.atmosphere;
            // The height keeps the default's compression of Earth's physical height (0.1 of the
            // radius against 12.5 scale heights), so the presets compare with the default look.
            let earth =
                AtmosphereParams::from_physical(&PhysicalAtmosphere::default(), p.radius_m());
            let compression = AtmosphereParams::default().height_fraction / earth.height_fraction;
            assert!(
                close(a.height_fraction, physical.height_fraction * compression),
                "{name}: {} vs {}",
                a.height_fraction,
                physical.height_fraction * compression
            );
            for c in 0..3 {
                assert!(
                    close(
                        a.rayleigh_optical_depth[c],
                        physical.rayleigh_optical_depth[c]
                    ),
                    "{name}: {a:?} vs {physical:?}"
                );
                assert!(
                    close(a.ozone_optical_depth[c], physical.ozone_optical_depth[c]),
                    "{name}"
                );
            }
            let aerosol = a.mie_scattering_optical_depth + a.mie_absorption_optical_depth;
            let expected =
                physical.mie_scattering_optical_depth + physical.mie_absorption_optical_depth;
            assert!(close(aerosol, expected), "{name}");
            // The tallest land stays well under the top of the atmosphere.
            assert!(
                p.effective_relief_m() < 0.25 * a.top_m(p.radius_m()),
                "{name}"
            );
        }
        assert_eq!(
            PlanetParams::load_preset("default").unwrap(),
            PlanetParams::default(),
            "the default preset is the design default world"
        );
        let light = PlanetParams::load_preset("light-dry-old").unwrap();
        let heavy = PlanetParams::load_preset("heavy-wet-young").unwrap();
        assert!(light.effective_relief_m() > 10_000.0);
        assert!(heavy.effective_relief_m() < 3_000.0);
        assert!(light.atlas.ocean_fraction < heavy.atlas.ocean_fraction);
        assert!(light.atlas.precipitation_m < heavy.atlas.precipitation_m);
        assert!(light.age_gyr > heavy.age_gyr);
        assert!(light.tectonic_activity < heavy.tectonic_activity);
    }

    #[test]
    fn preset_names_stay_inside_the_preset_directory() {
        for name in ["", "../world", "a/b", "x.ron", "a b"] {
            assert!(matches!(
                PlanetParams::load_preset(name),
                Err(ConfigError::PresetName(_))
            ));
        }
        assert!(matches!(
            PlanetParams::load_preset("no-such-planet"),
            Err(ConfigError::Io { .. })
        ));
    }
}
