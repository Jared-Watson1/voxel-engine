//! Ships: what they are made of, where they are and who is aboard (D75, D76).

mod aboard;
mod aim;
pub mod build;
mod delivery;
mod door;
pub mod field;
mod fleet;
mod light;
mod mesh;
pub mod model;
pub(crate) mod testship;
#[cfg(test)]
pub(crate) mod trial;

pub use aim::Aim;
pub(crate) use fleet::FleetStats;
pub use fleet::{ShipFacts, Ships, level_pose};

/// The plain types of the ship physics, so that a game needs no second dependency (D81).
pub use vx_physics as physics;
