//! Ship physics for any game (D7, D78, D81): rigid bodies, thrusters, legs and ground contact,
//! drag, lift and floating, and the flight computer's control laws, all from a plain
//! [`ShipDesc`]. Knows nothing of rendering, input or a particular ship.

mod desc;
mod state;

pub use desc::{AirShape, Handling, Leg, ShipBox, ShipDesc, Swing, Tank, Thruster};
pub use state::{
    Controls, FlightMode, GroundKey, LegState, ShipId, ShipState, Surroundings, ThrusterState,
};
