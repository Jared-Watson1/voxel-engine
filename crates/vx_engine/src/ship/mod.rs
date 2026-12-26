//! Ships: what they are made of, where they are and who is aboard (D75, D76).

mod aboard;
mod aim;
pub(crate) mod around;
mod art;
mod asset;
pub mod build;
pub mod check;
mod course;
mod delivery;
mod dock;
mod door;
mod doorway;
mod draw;
pub mod field;
mod fleet;
mod flight;
mod ground;
mod light;
mod mesh;
pub mod model;
#[cfg(test)]
mod mothership_tests;
mod range;
pub mod room;
mod sheet;
pub mod site;
#[cfg(test)]
pub(crate) mod testship;
#[cfg(test)]
pub(crate) mod trial;

pub use aim::Aim;
pub use asset::{load, load_drawing};
pub use course::{CourseOver, CourseState, Waits};
pub use dock::{Docking, InTheWay};
pub(crate) use fleet::{FleetStats, Spent};
pub use fleet::{ShipFacts, Ships, level_pose};

/// The plain types of the ship physics, so that a game needs no second dependency (D81).
pub use vx_physics as physics;
