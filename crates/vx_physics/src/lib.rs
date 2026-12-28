//! Ship physics for any game (D7, D78, D81): rigid bodies, thrusters, legs and ground contact,
//! drag, lift and floating, and the flight computer's control laws, all from a plain
//! [`ShipDesc`]. Knows nothing of rendering, input or a particular ship.

mod agility;
mod aim;
mod allocate;
mod computer;
mod course;
mod desc;
mod fast;
mod forces;
mod ground;
mod guide;
mod legs;
mod lookout;
mod phase;
mod plan;
mod state;
#[cfg(test)]
mod tests;
mod underside;
mod world;

pub use course::{Course, CourseEnd, Phase, Progress, Refusal};
pub use desc::{
    AirShape, ByHand, FastFlight, Handling, Leg, ShipBox, ShipDesc, Swing, Tank, Thruster,
};
pub use ground::Ground;
pub use state::{
    Controls, FlightMode, Globe, GroundKey, LegState, ShipId, ShipState, Surroundings,
    ThrusterState,
};
pub use world::Physics;
