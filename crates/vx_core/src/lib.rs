//! Math and frames, time, configuration, the job system, budgets and the constants every other
//! crate shares.
//!
//! Positions are f64 in an explicit frame; the GPU only ever sees camera relative f32 (D4).

/// The local air: visibility, valley fog, clouds and grading from the climate (D60).
pub mod air;
pub mod budget;
/// World, lighting, planet, atlas, terrain and atmosphere parameters (D11) with their supported
/// ranges.
pub mod config;
pub mod flora;
/// Explicit frames and f64 positions (D4).
pub mod frame;
pub mod job;
pub mod mesh;
/// Rigid placements of a frame in another (D75).
pub mod pose;
/// The reverse-Z perspective projection with an infinite far plane (D4).
pub mod projection;
/// Quality presets, the render scale and dynamic resolution (M4.7).
pub mod quality;
pub mod shadow;
/// A ship's mesh as the renderer takes it (D76, D77).
pub mod ship_mesh;
/// Fixed step time accumulation (engineering rule 8).
pub mod time;
/// File watching for shader and config hot reload.
pub mod watch;

pub use air::{Air, AirParams, AirSite, Weather};
pub use budget::{BudgetMonitor, BudgetUse, Budgets};
pub use config::{
    AtlasParams, AtmosphereParams, CHUNK_SIZE, ConfigError, FloraParams, LightingParams,
    PhysicalAtmosphere, PlanetParams, TerrainParams, WorldConfig,
};
pub use flora::{InstanceFields, ModelVertex, PackedInstance};
pub use frame::{Frame, WorldPos, camera_relative};
pub use job::{CancelToken, JobSystem, Priority, PriorityCell, Stage, StageStats};
pub use mesh::{PackedVertex, VertexAttributes};
pub use pose::Pose;
pub use projection::Projection;
pub use quality::{AdapterKind, DisplayParams, QualityPreset, QualitySettings};
pub use ship_mesh::{FaceKind, ShipLightMap, ShipMesh, ShipRange, ShipVertex};
pub use time::FixedStep;
pub use watch::{FileEvent, FileWatcher};
