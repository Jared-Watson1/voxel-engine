//! Ships: what they are made of, where they are and who is aboard (D75, D76).

mod art;
mod asset;
pub mod build;
pub mod check;
mod doorway;
pub mod field;
mod light;
mod mesh;
pub mod model;
mod range;
mod sheet;
#[cfg(test)]
pub(crate) mod testship;

pub use asset::{load, load_drawing};
/// The plain types of the ship physics, so that a game needs no second dependency (D81).
pub use vx_physics as physics;
