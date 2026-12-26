//! What the scripts do, step by step.

use glam::DVec3;
use vx_engine::ship::model::SpotKind;
use winit::keyboard::KeyCode;

use super::Step;
use super::goals::Goal;
use crate::courses::Destination;

/// Height to which the way down from an orbit goes before the ship looks for its place.
const LOW_M: f64 = 300.0;

const DOOR: SpotKind = SpotKind::Door(0);
const SEAT: SpotKind = SpotKind::Seat(0);

/// In voxels of an eighth of a metre, as the sheet has them.
fn at(x: f64, y: f64, z: f64) -> Step {
    Step::Straight(DVec3::new(x, y, z) / 8.0)
}

/// From before the ramp over its foot and the sill to inside, or the way back.
fn go_in() -> [Step; 3] {
    [
        at(50.0, -4.0, 42.0),
        at(20.0, 14.0, 42.0),
        at(11.0, 14.0, 42.0),
    ]
}

fn sit() -> [Step; 3] {
    [Step::Near(SEAT), Step::Use(SEAT), Step::Wait(1.5)]
}

fn go_out(to_x: f64) -> [Step; 7] {
    let [foot, sill, inside] = go_in();
    let (near, open) = (Step::Near(DOOR), Step::Use(DOOR));
    [
        near,
        open,
        Step::Door(true),
        inside,
        sill,
        foot,
        at(to_x, -4.0, 42.0),
    ]
}

/// The whole flight: aboard and through the rooms, a loop, a walk aboard in the air, a landing on
/// a slope with a walk outside, and one on the water.
pub fn flight() -> Vec<Step> {
    use Step::{Climb, Creep, Door, Fly, Land, Press, Refused, Room, RunDown, Running};
    use Step::{Shot, StandUp, Still, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0), Shot("ramp"), Use(DOOR)];
    steps.extend([Door(true), Shot("open")]);
    steps.extend(go_in());
    for room in ["crew", "passage", "hold", "engine", "crew", "cockpit"] {
        steps.extend([Room(room), Shot(room)]);
    }
    steps.extend(sit());
    steps.extend([Shot("seat"), Press(KeyCode::KeyR), Running, Shot("running")]);
    steps.extend([Climb(30.0), Shot("up"), Climb(230.0), Shot("high")]);
    steps.extend([1, 2, 3, 4].map(|n| Fly(Goal::Corner(n), false)));
    // Up from the seat at full speed: the ship brakes under the standing pilot.
    steps.extend([Shot("cruise"), StandUp, Still(8.0), Shot("standing")]);
    steps.extend([Room("engine"), Still(3.0), Shot("engine-in-flight")]);
    steps.extend(sit());
    steps.extend([Fly(Goal::Slope, true), Land, Shot("slope")]);
    steps.extend([
        Press(KeyCode::KeyR),
        RunDown,
        Creep(8.0),
        StandUp,
        Wait(0.5),
    ]);
    // 20 m from the foot of the ramp and back.
    steps.extend(go_out(210.0));
    steps.push(Shot("outside"));
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Press(KeyCode::KeyR), Running, Climb(60.0)]);
    steps.extend([Fly(Goal::Water, true), Land, Shot("water")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, StandUp, Wait(0.5)]);
    steps.extend([
        Step::Near(DOOR),
        Use(DOOR),
        Wait(1.5),
        Refused,
        Shot("afloat"),
    ]);
    steps
}

/// By the pilot's keys alone from the valley to an orbit, a walk aboard there, and back.
pub fn orbit_by_hand() -> Vec<Step> {
    use Step::{Climb, Creep, Door, Fly, InOrbit, Land, Orbit, Press, Refused, Rise, Room};
    use Step::{RunDown, Running, Shot, Sink, StandUp, Still, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0), Use(DOOR), Door(true)];
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Press(KeyCode::KeyR), Running, Shot("seat")]);
    steps.extend([Climb(900.0), Shot("cruise"), Climb(8000.0), Shot("fast")]);
    steps.extend([Rise, Shot("high"), Orbit, Shot("orbit")]);
    // Nobody at the stick from here on.
    steps.extend([StandUp, Wait(0.5), Room("crew"), Shot("crew")]);
    steps.extend([Step::Near(DOOR), Use(DOOR), Wait(1.5), Refused]);
    steps.extend([Room("engine"), Still(21.0), Shot("engine"), InOrbit]);
    steps.extend(sit());
    steps.push(Shot("back-in-the-seat"));
    steps.extend([Fly(Goal::Home, true), Shot("over-home")]);
    steps.extend([Sink(8000.0), Shot("down"), Sink(LOW_M), Shot("low")]);
    steps.extend([Fly(Goal::Flat, true), Land, Shot("landed")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, Creep(3.0), StandUp]);
    steps.extend([Wait(0.5), Step::Near(DOOR), Use(DOOR), Door(true)]);
    steps.push(Shot("home"));
    steps
}

/// Through the rooms to the engine and back to the seat, standing still in two of them.
fn walk_aboard() -> Vec<Step> {
    use Step::{Room, Still};
    let mut steps = vec![Room("crew"), Still(4.0), Room("passage"), Room("hold")];
    steps.extend([Still(8.0), Room("crew"), Room("cockpit")]);
    steps
}

/// From the valley to an orbit and back by the keys of the courses, with a walk aboard on each way.
pub fn orbit_by_courses() -> Vec<Step> {
    use Step::{Arrive, Creep, Door, InOrbit, Near, Press, Refused, RunDown, Shot, StandUp};
    use Step::{Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0), Use(DOOR), Door(true)];
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Shot("seat"), Press(KeyCode::Digit1), Wait(0.5), StandUp]);
    // Whoever walks past the door while it shuts would keep it open.
    steps.extend([Door(false), Shot("away")]);
    steps.extend(walk_aboard());
    steps.extend(sit());
    steps.extend([Shot("climb"), Arrive(Destination::Orbit), Shot("orbit")]);
    steps.extend([StandUp, Near(DOOR), Use(DOOR), Wait(1.5), Refused]);
    steps.extend(sit());
    steps.extend([InOrbit, Press(KeyCode::Digit3), Wait(5.0), Shot("back")]);
    steps.push(StandUp);
    steps.extend(walk_aboard());
    steps.extend(sit());
    steps.extend([Shot("down"), Arrive(Destination::Valley), Shot("landed")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, Creep(3.0), StandUp]);
    steps.push(Wait(0.5));
    steps.extend(go_out(63.0));
    steps.push(Shot("home"));
    steps
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hauler() -> vx_engine::ship::model::ShipModel {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        vx_engine::ship::load(&crate::ships::hauler_path(&assets)).unwrap()
    }

    #[test]
    fn the_flight_goes_through_every_room_of_the_hauler() {
        let steps = flight();
        for room in &hauler().rooms {
            let goes = |s: &Step| matches!(s, Step::Room(name) if *name == room.name);
            assert!(steps.iter().any(goes), "{}", room.name);
        }
    }

    #[test]
    fn the_hauler_has_every_room_and_spot_of_the_scripts() {
        let model = hauler();
        for steps in [flight(), orbit_by_hand(), orbit_by_courses()] {
            for step in &steps {
                match step {
                    Step::Use(what) | Step::Near(what) => {
                        assert!(model.spots.iter().any(|s| s.what == *what), "{step:?}");
                    }
                    Step::Room(name) => {
                        assert!(model.rooms.iter().any(|r| r.name == *name), "{step:?}");
                    }
                    _ => {}
                }
            }
            assert!(matches!(steps.last(), Some(Step::Shot(_))));
        }
    }
}
