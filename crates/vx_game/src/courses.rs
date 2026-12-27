//! The places that the hauler flies to by itself (D95): their keys in the pilot's seat, where they
//! are, and what is said on the way, at the end and when a course is refused.

use glam::DVec3;
use vx_core::Pose;
use vx_engine::ship::physics::{Course, FlightMode, Phase, Refusal};
use vx_engine::ship::{CourseOver, CourseState, Waits};
use winit::keyboard::KeyCode;

use crate::pilot::{Prompt, Seen, on_its_side};
use crate::ships::instruments::{CourseReading, Left, time, way};

/// Height of the orbit over the planet's radius, well above the air.
pub const ORBIT_M: f64 = 40_000.0;
/// Why a ship stays at its dock or on the ground.
pub const IN_THE_WAY: &str = "the ship stays: somebody is in the door";
pub const NOBODY_ABOARD: &str = "the ship stays: nobody is aboard";
/// A ship on the ground this near its place is there.
const THERE_M: f64 = 50.0;
/// For how long the green screen tells an arrival.
const ARRIVED_S: f64 = 6.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Destination {
    Orbit,
    MainShip,
    Valley,
}

/// What is known of the places, and where the ship is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Places {
    pub ship_m: DVec3,
    /// The hauler where it stood first.
    pub valley: Option<Pose>,
    /// The course to the dock of the main ship, or why there is none.
    pub main_ship: Result<Course, &'static str>,
}

/// What the key of a destination does.
#[derive(Debug, Clone, PartialEq)]
pub enum Press {
    Go(Course),
    /// The key of the course that the ship is on takes the ship back.
    End,
    Refused(String),
}

impl Destination {
    pub const ALL: [Self; 3] = [Self::Orbit, Self::MainShip, Self::Valley];

    pub fn of(code: KeyCode) -> Option<Self> {
        match code {
            KeyCode::Digit1 => Some(Self::Orbit),
            KeyCode::Digit2 => Some(Self::MainShip),
            KeyCode::Digit3 => Some(Self::Valley),
            _ => None,
        }
    }

    fn key(self) -> &'static str {
        match self {
            Self::Orbit => "1",
            Self::MainShip => "2",
            Self::Valley => "3",
        }
    }

    /// As it stands in a sentence.
    pub fn name(self) -> &'static str {
        match self {
            Self::Orbit => "orbit",
            Self::MainShip => "the main ship",
            Self::Valley => "the river valley",
        }
    }

    /// On the green screen.
    fn label(self) -> &'static str {
        match self {
            Self::Orbit => "ORBIT",
            Self::MainShip => "MAIN SHIP",
            Self::Valley => "VALLEY",
        }
    }

    /// Why there is none, in the words of the seat.
    fn course(self, places: &Places) -> Result<Course, &'static str> {
        match self {
            Self::Orbit => Ok(Course::Orbit { height_m: ORBIT_M }),
            Self::MainShip => places.main_ship,
            Self::Valley => match places.valley {
                Some(pose) => Ok(Course::Land {
                    at_m: pose.position_m,
                    ahead: pose.dir_out(DVec3::NEG_Z),
                }),
                None => Err("the river valley is not here yet"),
            },
        }
    }

    fn is_there(self, places: &Places, seen: &Seen) -> bool {
        match self {
            Self::Orbit => seen.mode == FlightMode::Orbit,
            Self::MainShip => seen.mode == FlightMode::Docked,
            Self::Valley => {
                let off_m = places.valley.map(|p| p.position_m.distance(places.ship_m));
                seen.on_ground && off_m.is_some_and(|m| m < THERE_M)
            }
        }
    }
}

/// The key of a destination, pressed in the seat of a ship that is on its way to `running`.
pub fn press(to: Destination, running: Option<Destination>, places: &Places, seen: &Seen) -> Press {
    if running == Some(to) {
        return Press::End;
    }
    if on_its_side(seen) {
        return Press::Refused("set the ship upright first".into());
    }
    match to.course(places) {
        // By hand the ship may be in another orbit than that of the course.
        // On a course it is about to leave its place.
        Ok(_) if running.is_none() && to != Destination::Orbit && to.is_there(places, seen) => {
            Press::Refused(format!("the ship is at {} already", to.name()))
        }
        Ok(course) => Press::Go(course),
        Err(why) => Press::Refused(why.into()),
    }
}

/// Why the ship does not fly there.
pub fn refusal(to: Destination, why: Refusal) -> String {
    match why {
        Refusal::Fuel { needs_kg, has_kg } => format!(
            "not enough fuel for {}: {needs_kg:.0} kg needed, {has_kg:.0} in the tank",
            to.name()
        ),
        why => format!("no course to {}: {why}", to.name()),
    }
}

/// What is said when a course is over.
pub fn ending(to: Destination, over: CourseOver) -> String {
    match (over, to) {
        (CourseOver::Arrived, Destination::Orbit) => "arrived: the ship is in orbit".into(),
        (CourseOver::Arrived, Destination::MainShip) => "arrived: docked at the main ship".into(),
        (CourseOver::Arrived, Destination::Valley) => "arrived: landed in the river valley".into(),
        (CourseOver::TakenBack, _) => "the ship is in the pilot's hands again".into(),
        (CourseOver::CannotLand, _) => {
            format!("no landing at {}: the ship hovers over it", to.name())
        }
        (CourseOver::NoProgress, _) => "gave up: no progress, the ship holds".into(),
        (CourseOver::SomeoneInTheWay, _) => IN_THE_WAY.into(),
        (CourseOver::Refused(why), _) => refusal(to, why),
    }
}

/// The lines of the seat: the course there is and how to end it, or the places that there are.
pub fn prompts(
    running: Option<(Destination, CourseState)>,
    places: &Places,
    seen: &Seen,
) -> Vec<Prompt> {
    if let Some((to, state)) = running {
        let back = Prompt::key(to.key(), "or W A S D, Space, C: take the ship back");
        return vec![Prompt::words(line(to, &state)), back];
    }
    let open = Destination::ALL.into_iter();
    let open = open.filter(|to| to.course(places).is_ok() && !to.is_there(places, seen));
    let keys: Vec<String> = open
        .map(|to| format!("{} to {}", to.key(), to.name()))
        .collect();
    if keys.is_empty() {
        return Vec::new();
    }
    vec![Prompt::words(format!("by itself:  {}", keys.join(",  ")))]
}

/// The course on the green screen: the one that the ship flies, and for a while one that arrived.
#[derive(Debug, Default)]
pub struct Shown {
    /// With the seconds for which it is shown still.
    arrived: Option<(Destination, f64)>,
}

impl Shown {
    pub fn end(&mut self, to: Destination, over: CourseOver) {
        self.arrived = (over == CourseOver::Arrived).then_some((to, ARRIVED_S));
    }

    /// Once a frame.
    pub fn reading(
        &mut self,
        running: Option<(Destination, CourseState)>,
        dt_s: f64,
    ) -> Option<CourseReading> {
        if let Some((to, state)) = running {
            self.arrived = None;
            return Some(reading(to, &state));
        }
        let (to, left_s) = self.arrived.filter(|(_, left_s)| *left_s > 0.0)?;
        self.arrived = Some((to, left_s - dt_s));
        Some(CourseReading {
            name: to.label(),
            phase: "ARRIVED",
            left: Some(Left::NOTHING),
        })
    }
}

fn reading(to: Destination, state: &CourseState) -> CourseReading {
    CourseReading {
        name: to.label(),
        phase: phase_names(state)[0],
        left: match state {
            CourseState::Flying(progress) => Some(Left::from(progress)),
            _ => None,
        },
    }
}

/// For everybody aboard: where the ship goes, what it does, how far and how long it still is, and
/// how much is done.
pub fn line(to: Destination, state: &CourseState) -> String {
    let start = format!("to {}: {}", to.name(), phase_names(state)[1]);
    match reading(to, state).left {
        Some(left) => {
            let far = format!("{}, {}", way(left.way_m), time(left.time_s));
            format!("{start}, {}, {} %", far.to_lowercase(), left.done_percent)
        }
        None => start,
    }
}

/// On the screen and in the line.
fn phase_names(state: &CourseState) -> [&'static str; 2] {
    match state {
        CourseState::Waiting { why: Waits::Door } => ["DOOR SHUTS", "the door shuts"],
        CourseState::Waiting {
            why: Waits::SomeoneInTheWay,
        } => ["IN THE WAY", "somebody is in the door"],
        CourseState::Undocking => ["UNDOCKING", "leaving the dock"],
        CourseState::Flying(progress) => match progress.phase {
            Phase::Lift => ["LIFT OFF", "lifting off"],
            Phase::Climb => ["CLIMB", "climbing"],
            Phase::Go => ["ON THE WAY", "on the way"],
            Phase::TurnRound => ["TURN ROUND", "turning round"],
            Phase::Brake => ["BRAKE", "braking"],
            Phase::Approach => ["APPROACH", "closing in"],
            Phase::Settle if matches!(progress.course, Course::Orbit { .. }) => {
                ["SETTLE", "settling into orbit"]
            }
            Phase::Settle => ["SETTLE", "coming to rest"],
        },
    }
}

#[cfg(test)]
mod tests {
    use glam::DQuat;
    use vx_engine::ship::physics::Progress;

    use super::*;
    use crate::mothership::{NONE_HERE, NOT_YET};
    use crate::pilot::tests::{at, parked};

    fn places() -> Places {
        let valley = Pose::body_fixed(DVec3::Y * 3.0e5, DQuat::IDENTITY);
        Places {
            ship_m: valley.position_m,
            valley: Some(valley),
            main_ship: Err(NOT_YET),
        }
    }

    fn berth() -> Course {
        Course::Meet {
            pose: Pose::body_fixed(DVec3::X * 6.6e5, DQuat::IDENTITY),
            from_m: DVec3::X * 100.0,
        }
    }

    fn flying(to: Destination, phase: Phase) -> CourseState {
        CourseState::Flying(Progress {
            course: to.course(&places()).unwrap(),
            phase,
            left_s: 731.0,
            left_m: 412_300.0,
            done: 0.4279,
        })
    }

    /// The line of the places that there are.
    fn told(places: &Places, seen: &Seen) -> String {
        prompts(None, places, seen).remove(0).text
    }

    #[test]
    fn each_key_has_its_place() {
        let keys = [KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3];
        assert_eq!(keys.map(Destination::of), Destination::ALL.map(Some));
        assert_eq!(Destination::of(KeyCode::Digit4), None);
        let high = at(500.0);
        let go = |to| press(to, None, &places(), &high);
        assert_eq!(
            go(Destination::Orbit),
            Press::Go(Course::Orbit { height_m: ORBIT_M })
        );
        let land = Course::Land {
            at_m: DVec3::Y * 3.0e5,
            ahead: DVec3::NEG_Z,
        };
        assert_eq!(go(Destination::Valley), Press::Go(land));
    }

    #[test]
    fn the_main_ship_is_offered_once_it_is_there() {
        let high = at(500.0);
        let mut places = places();
        assert_eq!(
            press(Destination::MainShip, None, &places, &high),
            Press::Refused("the main ship is not here yet".into())
        );
        assert_eq!(
            told(&places, &high),
            "by itself:  1 to orbit,  3 to the river valley"
        );
        places.main_ship = Err(NONE_HERE);
        let refused = press(Destination::MainShip, None, &places, &high);
        assert_eq!(refused, Press::Refused(NONE_HERE.into()));
        assert!(!told(&places, &high).contains('2'));
        places.main_ship = Ok(berth());
        assert_eq!(
            press(Destination::MainShip, None, &places, &high),
            Press::Go(berth())
        );
        assert!(told(&places, &high).contains("2 to the main ship"));
        let docked = Seen {
            mode: FlightMode::Docked,
            ..high
        };
        assert!(!told(&places, &docked).contains('2'));
        let stays = |running| press(Destination::MainShip, running, &places, &docked);
        assert!(matches!(stays(None), Press::Refused(why) if why.contains("already")));
        // While another course shuts the doors or pushes off.
        assert_eq!(stays(Some(Destination::Valley)), Press::Go(berth()));
    }

    #[test]
    fn the_key_again_ends_a_course_and_another_one_replaces_it() {
        let (high, places) = (at(500.0), places());
        for to in [Destination::Orbit, Destination::Valley] {
            assert_eq!(press(to, Some(to), &places, &high), Press::End);
            let lines = prompts(Some((to, flying(to, Phase::Go))), &places, &high);
            assert!(lines[0].text.contains("on the way") && lines[0].key.is_none());
            assert_eq!(lines[1].key, Some(to.key()));
        }
        let other = press(
            Destination::Valley,
            Some(Destination::Orbit),
            &places,
            &high,
        );
        assert!(matches!(other, Press::Go(Course::Land { .. })));
    }

    #[test]
    fn a_ship_in_the_valley_or_on_its_side_stays() {
        let (stands, places) = (parked(), places());
        let refused = |to, seen: &Seen, places: &Places| match press(to, None, places, seen) {
            Press::Refused(why) => why,
            other => panic!("{other:?}"),
        };
        assert!(refused(Destination::Valley, &stands, &places).contains("already"));
        assert!(!told(&places, &stands).contains('3'));
        let elsewhere = Places {
            ship_m: places.ship_m + DVec3::X * 200.0,
            ..places
        };
        assert!(told(&elsewhere, &stands).contains('3'));
        let roof = Seen {
            tilt_rad: 3.0,
            ..stands
        };
        assert!(refused(Destination::Orbit, &roof, &places).contains("upright"));
        let orbit = Seen {
            mode: FlightMode::Orbit,
            ..at(3.0e4)
        };
        assert!(!told(&places, &orbit).contains('1'));
        let go = press(Destination::Orbit, None, &places, &orbit);
        assert!(matches!(go, Press::Go(_)));
    }

    #[test]
    fn a_refusal_says_what_is_missing() {
        let fuel = Refusal::Fuel {
            needs_kg: 900.4,
            has_kg: 400.0,
        };
        let told = "not enough fuel for the main ship: 900 kg needed, 400 in the tank";
        assert_eq!(refusal(Destination::MainShip, fuel), told);
        // The same words when it shows only after the doors have shut.
        let late = CourseOver::Refused(fuel);
        assert_eq!(ending(Destination::MainShip, late), told);
        assert_eq!(
            refusal(Destination::Orbit, Refusal::NoFastFlight),
            "no course to orbit: the ship has no fast flight"
        );
        assert_eq!(
            refusal(Destination::MainShip, Refusal::NoWay),
            "no course to the main ship: the ship would not get there"
        );
    }

    #[test]
    fn the_line_tells_where_and_how_far() {
        let to = Destination::Orbit;
        assert_eq!(
            line(to, &flying(to, Phase::Climb)),
            "to orbit: climbing, 412 km, 12 min, 42 %"
        );
        assert!(line(to, &flying(to, Phase::Settle)).contains("settling into orbit"));
        let valley = Destination::Valley;
        assert!(line(valley, &flying(valley, Phase::Settle)).contains("coming to rest"));
        let waits = |why| line(Destination::Valley, &CourseState::Waiting { why });
        assert_eq!(waits(Waits::Door), "to the river valley: the door shuts");
        assert!(waits(Waits::SomeoneInTheWay).contains("somebody"));
        assert_eq!(reading(to, &CourseState::Undocking).left, None);
        let on_screen = reading(to, &flying(to, Phase::TurnRound));
        assert_eq!((on_screen.name, on_screen.phase), ("ORBIT", "TURN ROUND"));
    }
    #[test]
    fn an_arrival_shows_a_hundred_percent() {
        let to = Destination::MainShip;
        let mut shown = Shown::default();
        let on_way = flying(Destination::Orbit, Phase::Settle);
        let reading = shown.reading(Some((to, on_way)), 0.5).unwrap();
        assert_eq!(reading.left.unwrap().done_percent, 42);
        shown.end(to, CourseOver::Arrived);
        for _ in 0..12 {
            let reading = shown.reading(None, 0.5).unwrap();
            assert_eq!((reading.name, reading.phase), ("MAIN SHIP", "ARRIVED"));
            assert_eq!(reading.left.unwrap().done_percent, 100);
        }
        assert_eq!(shown.reading(None, 0.5), None);
    }

    #[test]
    fn a_course_taken_back_leaves_the_screen() {
        let orbit = Destination::Orbit;
        let running = Some((orbit, flying(orbit, Phase::Go)));
        let mut shown = Shown::default();
        for over in [
            CourseOver::TakenBack,
            CourseOver::CannotLand,
            CourseOver::NoProgress,
        ] {
            assert!(shown.reading(running, 0.5).is_some());
            shown.end(orbit, over);
            assert_eq!(shown.reading(None, 0.5), None);
        }
        // One that begins right after an arrival and is taken back does not bring that back.
        shown.end(orbit, CourseOver::Arrived);
        let next = Some((Destination::Valley, CourseState::Undocking));
        assert_eq!(shown.reading(next, 0.5).unwrap().name, "VALLEY");
        shown.end(Destination::Valley, CourseOver::TakenBack);
        assert_eq!(shown.reading(None, 0.5), None);
    }
}
