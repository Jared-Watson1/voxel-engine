//! What the scripts do, step by step.

use glam::{DVec2, DVec3};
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

/// Up with the map for a picture, and away with it once the picture is taken.
fn look_at_the_map(name: &'static str) -> [Step; 4] {
    use Step::{Map, Shot, Wait};
    [Map(true), Shot(name), Wait(0.5), Map(false)]
}

/// The same once this share of a course is done, held up for a while before the picture.
fn look_at_the_way(share: f64, name: &'static str) -> [Step; 6] {
    use Step::{Map, Share, Shot, Wait};
    [
        Share(share),
        Map(true),
        Wait(3.0),
        Shot(name),
        Wait(0.5),
        Map(false),
    ]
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

/// Steered by the view: round to starboard, up, a half turn at speed, a stop with the engines swung
/// back, and home by the key 3.
pub fn by_the_view() -> Vec<Step> {
    use Step::{Arrive, Climb, Creep, Door, Faces, Keys, Mouse, Press};
    use Step::{RunDown, Running, Shot, StandUp, Steer, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0), Use(DOOR), Door(true)];
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Press(KeyCode::KeyR), Running, Climb(200.0), Steer]);
    steps.extend([Keys(&[]), Wait(1.0), Mouse(DVec2::new(400.0, 0.0), 1.0)]);
    steps.extend([Wait(0.7), Shot("turning"), Faces(3.0), Shot("round")]);
    steps.extend([Mouse(DVec2::new(0.0, -100.0), 0.5), Keys(&[KeyCode::KeyW])]);
    steps.extend([Wait(12.0), Shot("ahead")]);
    steps.push(Keys(&[KeyCode::KeyW, KeyCode::ShiftLeft]));
    steps.extend([Wait(25.0), Shot("fast")]);
    // 180 degrees, faster than the ship turns.
    steps.extend([
        Mouse(DVec2::new(1255.0, 0.0), 0.8),
        Wait(1.0),
        Shot("half-way"),
    ]);
    steps.extend([Faces(5.0), Shot("turned"), Keys(&[KeyCode::KeyS])]);
    steps.extend([Wait(4.0), Shot("braking"), Wait(16.0), Faces(5.0)]);
    steps.extend([Keys(&[]), Press(KeyCode::Digit3), Wait(3.0), Shot("course")]);
    // Taken back while the hull is turned over to brake, and given to the course again.
    steps.extend([Wait(28.0), Shot("turned-over")]);
    steps.push(Step::TakeBack(KeyCode::Digit3));
    steps.extend([Wait(1.5), Shot("taken-back"), Wait(8.0), Shot("on-its-way")]);
    steps.extend([Press(KeyCode::Digit3), Wait(2.0), StandUp, Step::Still(8.0)]);
    steps.extend(sit());
    steps.extend([Arrive(Destination::Valley), Shot("landed")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, Creep(3.0), StandUp]);
    steps.extend([Wait(1.0), Shot("home")]);
    steps
}

/// By the pilot's keys alone from the valley to an orbit, a walk aboard there, and back.
pub fn orbit_by_hand() -> Vec<Step> {
    use Step::{Climb, Creep, Door, Fly, InOrbit, Land, Orbit, Press, Refused, Rise, Room};
    use Step::{RunDown, Running, Shot, Sink, StandUp, Still, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0)];
    steps.extend(look_at_the_map("map-on-foot"));
    steps.extend([Use(DOOR), Door(true)]);
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Press(KeyCode::KeyR), Running, Shot("seat")]);
    steps.extend([Climb(900.0), Shot("cruise"), Climb(8000.0), Shot("fast")]);
    steps.extend([Rise, Shot("high"), Orbit, Shot("orbit")]);
    steps.extend(look_at_the_map("map-in-orbit"));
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

/// Aboard in the valley, away by the key of a course, and a walk until the seat again, with a look
/// at the map before and after.
fn leave_by(key: KeyCode) -> Vec<Step> {
    use Step::{Door, Press, Shot, StandUp, Use, Wait};
    let mut steps = vec![at(63.0, -4.0, 42.0)];
    steps.extend(look_at_the_map("map-on-foot"));
    steps.extend([Use(DOOR), Door(true)]);
    steps.extend(go_in());
    steps.extend(sit());
    steps.extend([Shot("seat"), Press(key), Wait(0.5), StandUp]);
    // Whoever walks past the door while it shuts would keep it open.
    steps.extend([Door(false), Shot("away")]);
    steps.extend(walk_aboard());
    steps.extend(sit());
    steps.extend(look_at_the_map("map-on-the-way"));
    steps
}

/// Aboard in the valley, and to an orbit by its key.
fn up_by_course() -> Vec<Step> {
    use Step::{Arrive, Near, Refused, Shot, StandUp, Use, Wait};
    let mut steps = leave_by(KeyCode::Digit1);
    steps.extend([Shot("climb"), Arrive(Destination::Orbit), Shot("orbit")]);
    steps.extend([StandUp, Near(DOOR), Use(DOOR), Wait(1.5), Refused]);
    steps.extend(sit());
    steps
}

/// In the seat on the course to the valley: until it is there, and out of the door.
fn home_by_course() -> Vec<Step> {
    use Step::{Arrive, Creep, Press, RunDown, Shot, StandUp, Wait};
    let mut steps = vec![Wait(5.0), Shot("back"), StandUp];
    steps.extend(walk_aboard());
    steps.extend(sit());
    steps.extend(look_at_the_way(0.3, "map-on-the-way-home"));
    steps.extend([Shot("down"), Arrive(Destination::Valley), Shot("landed")]);
    steps.extend([Press(KeyCode::KeyR), RunDown, Creep(3.0), StandUp]);
    steps.push(Wait(0.5));
    steps.extend(go_out(63.0));
    steps.push(Shot("home"));
    steps
}

/// From the valley to an orbit and back by the keys of the courses, with a walk aboard on each way.
pub fn orbit_by_courses() -> Vec<Step> {
    let mut steps = up_by_course();
    steps.extend([Step::InOrbit, Step::Press(KeyCode::Digit3)]);
    steps.extend(home_by_course());
    steps
}

/// On the floor of the main ship, in its voxels.
fn over(x: f64, z: f64) -> Step {
    Step::Over(DVec3::new(x, 0.0, z) / 8.0)
}

/// From the docked hauler, which begins at x = 72.5, through the hatch into the cabin and back.
fn visit() -> Vec<Step> {
    use Step::{Look, Near, Shot, StandUp, Wait};
    let [_, _, inside] = go_in();
    let mut steps = vec![StandUp, Wait(0.5), Near(DOOR), inside, over(82.0, 70.0)];
    steps.extend([Look(DVec3::NEG_X), Shot("way-over")]);
    steps.extend([over(60.0, 70.0), over(0.0, 70.0), over(0.0, 100.0)]);
    steps.extend([Shot("corridor"), over(0.0, 125.5), over(20.0, 125.5)]);
    steps.extend([over(20.0, 134.0), Shot("cabin")]);
    steps.extend([Look(DVec3::new(1.0, -0.15, 0.0)), Shot("window")]);
    // The planet begins 63 degrees below the horizon.
    steps.extend([Look(DVec3::new(0.4, -0.9, 0.0)), Shot("planet")]);
    steps.extend([over(20.0, 125.5), over(0.0, 125.5), over(0.0, 70.0)]);
    steps.extend([Look(DVec3::X), Shot("hatch"), over(60.0, 70.0)]);
    steps.extend([over(82.0, 70.0), Shot("back-aboard")]);
    steps
}

/// In the seat on the course to the main ship: until both doors are open.
fn dock_by_course() -> Vec<Step> {
    use Step::{Arrive, Close, Door, Shot, Wait};
    let mut steps = look_at_the_way(0.4, "map-to-the-main-ship").to_vec();
    steps.extend([
        Close(200.0),
        Shot("main-ship"),
        Arrive(Destination::MainShip),
        Shot("caught"),
        // Both open once the dock has drawn the ship in.
        Door(true),
        Wait(1.0),
        Shot("docked"),
    ]);
    steps.extend(look_at_the_map("map-docked"));
    steps
}

/// From the valley to the main ship by its key alone, and home from its dock.
pub fn straight_to_the_main_ship() -> Vec<Step> {
    use Step::{Door, Press};
    let mut steps = leave_by(KeyCode::Digit2);
    steps.extend(dock_by_course());
    steps.extend([Press(KeyCode::Digit3), Door(false)]);
    steps.extend(home_by_course());
    steps
}

/// All of it: to an orbit, on to the main ship, into its rooms, and home to the valley.
pub fn whole_trip() -> Vec<Step> {
    use Step::{Door, InOrbit, Press, Shot, StandUp, Wait};
    let mut steps = up_by_course();
    steps.extend([InOrbit, Press(KeyCode::Digit2), Wait(5.0), Shot("on")]);
    steps.push(StandUp);
    steps.extend(walk_aboard());
    steps.extend(sit());
    steps.extend(dock_by_course());
    steps.extend(visit());
    steps.extend(sit());
    // As above, whoever walks past the door would keep the ship at the dock.
    steps.extend([Shot("filled"), Press(KeyCode::Digit3), Door(false)]);
    steps.extend(home_by_course());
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
        for steps in [
            flight(),
            orbit_by_hand(),
            orbit_by_courses(),
            by_the_view(),
            straight_to_the_main_ship(),
            whole_trip(),
        ] {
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
            let ups = steps.iter().filter(|s| **s == Step::Map(true)).count();
            let downs = steps.iter().filter(|s| **s == Step::Map(false)).count();
            assert_eq!(ups, downs);
        }
    }
}
