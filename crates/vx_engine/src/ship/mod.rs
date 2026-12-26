//! Ships: what they are made of, where they are and who is aboard (D75, D76).

pub mod model;

/// The plain types of the ship physics, so that a game needs no second dependency (D81).
pub use vx_physics as physics;
