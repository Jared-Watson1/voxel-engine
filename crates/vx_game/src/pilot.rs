//! The rules between the pilot's keys and the ship (D78, D79): what each key does now, what the
//! ship does by itself, and what the prompts tell a beginner to do next. It works on plain values,
//! so that every rule has a test without a world.

use glam::DVec3;
use vx_engine::MoveInput;
use vx_engine::ship::Docking;
use vx_engine::ship::physics::{Controls, FlightMode};
use winit::keyboard::KeyCode;

/// Height of the soles over the ground above which the legs go in by themselves.
const GEAR_IN_ABOVE_M: f64 = 60.0;
/// And on the way down out again, a little lower, so that hovering between the two does nothing.
const GEAR_OUT_BELOW_M: f64 = 55.0;
/// Low down with the legs in, as a course that was taken back leaves a ship, they come out once it
/// has sunk by this much.
const LEGS_OUT_AFTER_M: f64 = 2.0;
/// Legs that a landing by a course has out go in once a ship that was taken back has climbed by the
/// first, or is over the second.
const LEGS_IN_AFTER_M: f64 = 50.0;
const LEGS_IN_ABOVE_M: f64 = 250.0;
/// The ball turret hangs 2 m below the belly: under this height it is drawn in.
const TURRET_ABOVE_M: f64 = 15.0;
/// Seconds for the ball turret to go out or in.
const TURRET_S: f64 = 2.5;
/// Thrust below this share has run down.
const THRUST_GONE: f64 = 0.02;
/// For how long Space is held at a dock to leave it.
const LEAVES_AFTER_S: f64 = 1.0;
/// A tank this full is not said to fill.
const FULL: f64 = 0.999;
/// Tilt from which a ship that lies still cannot take off again.
const ON_ITS_SIDE_RAD: f64 = 0.785;
/// Lines that the seat shows at most.
pub const MOST_PROMPTS: usize = 5;
/// How long a message stays.
const NOTE_S: f64 = 5.0;

/// What is told while the computer takes a ship back to the speed of an orbit (D94, D95).
const SLOWS: &str = "hold to keep going: the ship slows to the speed of an orbit";

/// What the rules look at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seen {
    /// The player is in the ship, seated or not.
    pub aboard: bool,
    pub seated: bool,
    pub mode: FlightMode,
    /// How far the ship is with a dock.
    pub docking: Option<Docking>,
    /// 0 shut, 1 open.
    pub door: f64,
    /// Of the soles over the ground or the water.
    pub height_m: f64,
    pub speed_m_s: f64,
    /// A leg or the hull touches the ground.
    pub on_ground: bool,
    pub afloat: bool,
    /// Every leg is stowed.
    pub legs_in: bool,
    /// The largest share of any thruster.
    pub thrust: f64,
    pub tilt_rad: f64,
    pub fuel_kg: f64,
    /// Share of the tank that is full.
    pub tank: f64,
    /// The engines keep a share of their thrust with an empty tank (D97).
    pub reserve: bool,
    /// So high that an orbit is possible (D94).
    pub orbit_here: bool,
    /// Faster than a round orbit at its height, to which the computer slows it (D94).
    pub over_orbit: bool,
    /// The ship flies itself, or is about to (D95).
    pub on_course: bool,
    pub touchdowns: u32,
    pub touchdown_m_s: f64,
}

/// A line under the crosshair: a key and what it does, or without a key only words.
#[derive(Debug, Clone, PartialEq)]
pub struct Prompt {
    pub key: Option<&'static str>,
    pub text: String,
}

impl Prompt {
    pub fn key(key: &'static str, text: &str) -> Self {
        Self {
            key: Some(key),
            text: text.into(),
        }
    }

    pub fn words(text: impl Into<String>) -> Self {
        Self {
            key: None,
            text: text.into(),
        }
    }
}

/// What a key asks of the game, beyond the pilot's own state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wish {
    Lamps,
    /// The view from behind the ship, or back.
    Chase,
    /// Puts a ship that lies on its side or its roof back on its legs.
    Right,
}

#[derive(Debug)]
pub struct Pilot {
    /// The engines are to run; they start once the door is shut.
    engines: bool,
    computer: bool,
    gear_down: bool,
    /// The pilot has moved the legs, which then stay out of the ship's own hands on the way up.
    gear_by_hand: bool,
    /// Below this height of the soles the legs come out by themselves; `None` once they have.
    legs_out_below_m: Option<f64>,
    /// Above this height the legs that a course left out go in.
    legs_in_above_m: Option<f64>,
    /// A course has the engines, the flight computer and the legs, or had them until this frame.
    on_course: bool,
    /// That course leads down to the ground.
    lands: bool,
    turret_wanted: bool,
    /// The ball turret, 0 drawn in.
    turret: f64,
    /// The ship has been in the air since the engines started.
    flown: bool,
    /// The pilot has flown ahead once, and needs no telling.
    knows_ahead: bool,
    /// The last wish up or down was down.
    sinks: bool,
    /// Shift is held, with which the ship goes faster than an orbit.
    boosts: bool,
    /// For how long Space has been held at the dock. `None` for a press that began before, which
    /// counts for nothing there.
    held_up_s: Option<f64>,
    /// The Space that left the dock is still held: the ship stays at rest until it is let go.
    ignores_up: bool,
    wants_out: bool,
    touchdowns: u32,
    note: Option<(String, f64)>,
}

impl Default for Pilot {
    fn default() -> Self {
        Self {
            engines: false,
            computer: true,
            gear_down: true,
            gear_by_hand: false,
            legs_out_below_m: None,
            legs_in_above_m: None,
            on_course: false,
            lands: false,
            turret_wanted: false,
            turret: 0.0,
            flown: false,
            knows_ahead: false,
            sinks: false,
            boosts: false,
            held_up_s: Some(0.0),
            ignores_up: false,
            wants_out: false,
            touchdowns: 0,
            note: None,
        }
    }
}

/// The line of the map's key at the end of the prompts, where there is room for it: whatever else
/// there is to tell comes before it.
pub fn with_map(mut lines: Vec<Prompt>, is_held: bool) -> Vec<Prompt> {
    if lines.len() < MOST_PROMPTS {
        let text = if is_held { "put the map away" } else { "map" };
        lines.push(Prompt::key("M", text));
    }
    lines
}

/// The line of the key between the seat and the view from behind (D112), where there is room for it:
/// in the air, and wherever the ship is seen from behind.
pub fn with_view(mut lines: Vec<Prompt>, seen: &Seen, is_chasing: bool) -> Vec<Prompt> {
    let is_told = is_chasing || !(down(seen) || docked(seen));
    if is_told && lines.len() < MOST_PROMPTS {
        let text = if is_chasing {
            "view from the seat"
        } else {
            "view from behind"
        };
        lines.push(Prompt::key("V", text));
    }
    lines
}

/// The controls while the view steers for `aim`, which the keys of the turn move instead of the
/// ship (D109).
pub fn by_view(controls: Controls, aim: Option<DVec3>) -> Controls {
    if aim.is_none() {
        return controls;
    }
    Controls {
        aim,
        turn: 0.0,
        ..controls
    }
}

fn down(seen: &Seen) -> bool {
    seen.on_ground || seen.afloat
}

/// With a pilot in the seat, clear of the ground, the water and a dock.
pub fn is_flown(seen: &Seen) -> bool {
    seen.seated && seen.docking.is_none() && !docked(seen) && !down(seen)
}

/// It cannot take off.
pub fn on_its_side(seen: &Seen) -> bool {
    seen.on_ground && seen.tilt_rad > ON_ITS_SIDE_RAD && seen.speed_m_s < 0.2
}

/// Held at a dock, with the engines idle (D99): the door is the dock's business then.
fn docked(seen: &Seen) -> bool {
    seen.mode == FlightMode::Docked
}

/// The same once it is drawn in, until it is to leave.
fn is_held(seen: &Seen) -> bool {
    seen.docking == Some(Docking::Docked)
}

/// Why the door has to stay shut, if it has to.
pub fn door_refused(engines: bool, seen: &Seen) -> Option<&'static str> {
    if docked(seen) {
        None
    } else if seen.afloat {
        Some("the door stays shut on the water")
    } else if !down(seen) {
        Some(if seen.orbit_here {
            "the door stays shut in space"
        } else {
            "the door stays shut in the air"
        })
    } else if engines || seen.thrust > THRUST_GONE {
        Some("the door stays shut while the engines run")
    } else {
        None
    }
}

impl Pilot {
    /// A key pressed in the seat; `None` for one that is not the pilot's.
    pub fn press(&mut self, code: KeyCode, seen: &Seen) -> Option<Option<Wish>> {
        match code {
            KeyCode::KeyR | KeyCode::KeyG | KeyCode::KeyX if self.on_course => {
                self.say("the ship flies itself: take it back first");
            }
            KeyCode::KeyR if on_its_side(seen) => {
                self.engines = false;
                return Some(Some(Wish::Right));
            }
            KeyCode::KeyR if !self.engines && seen.fuel_kg <= 0.0 && !seen.reserve => {
                self.say("the tank is empty");
            }
            KeyCode::KeyR if !self.engines => {
                if seen.fuel_kg <= 0.0 {
                    self.say("the tank is empty: the engines run on their reserve");
                }
                self.engines = true;
                self.flown = false;
                self.sinks = false;
                self.gear_by_hand = false;
            }
            // Without them the ship would fall as soon as its dock lets go.
            KeyCode::KeyR if docked(seen) => self.say("the engines idle while docked"),
            KeyCode::KeyR if down(seen) => self.engines = false,
            KeyCode::KeyR => self.say("land before the engines stop"),
            KeyCode::KeyG if self.gear_down && seen.on_ground => {
                self.say("the ship stands on its legs");
            }
            KeyCode::KeyG => {
                self.gear_down = !self.gear_down;
                self.gear_by_hand = true;
            }
            KeyCode::KeyB if self.turret_wanted => self.turret_wanted = false,
            KeyCode::KeyB if self.gear_down => self.say("the ball turret needs the legs in"),
            KeyCode::KeyB if seen.height_m < TURRET_ABOVE_M => {
                self.say("too low for the ball turret");
            }
            KeyCode::KeyB => self.turret_wanted = true,
            KeyCode::KeyX => {
                self.computer = !self.computer;
                let state = if self.computer { "on" } else { "off" };
                self.say(&format!("flight computer {state}"));
            }
            KeyCode::KeyL => return Some(Some(Wish::Lamps)),
            KeyCode::KeyV => return Some(Some(Wish::Chase)),
            _ => return None,
        }
        Some(None)
    }

    pub fn say(&mut self, text: &str) {
        self.note = Some((text.into(), NOTE_S));
    }

    /// The message there is now, for a player on foot.
    pub fn note(&self) -> Option<&str> {
        self.note.as_ref().map(|(text, _)| text.as_str())
    }

    /// The ship has taken a course: what it then does with the engines, the flight computer and
    /// the legs is taken over in [`Pilot::update`], also from one that is over by then.
    pub fn begin_course(&mut self, lands: bool) {
        self.on_course = true;
        self.lands = lands;
    }

    /// Goes on from the controls as a course has them, or has left them.
    fn take_over(&mut self, now: &Controls, seen: &Seen) {
        let height_m = seen.height_m;
        self.engines = now.engines;
        self.computer = now.computer;
        self.gear_down = now.gear_down;
        self.gear_by_hand = false;
        self.legs_out_below_m = if height_m > GEAR_OUT_BELOW_M {
            Some(GEAR_OUT_BELOW_M)
        } else {
            // A course has the legs in lower down. They stay so until the ship sinks.
            (!self.gear_down).then_some(height_m - LEGS_OUT_AFTER_M)
        };
        let is_out_high_up = self.gear_down && height_m > GEAR_OUT_BELOW_M;
        self.legs_in_above_m = is_out_high_up
            .then_some((height_m + LEGS_IN_AFTER_M).min(LEGS_IN_ABOVE_M.max(height_m)));
        if !seen.on_course && !down(seen) {
            // The prompts go on from where the course was leading.
            self.knows_ahead = true;
            self.sinks = self.lands;
        }
    }

    /// Counts for how long Space is held in the seat of a docked ship.
    fn hold_to_leave(&mut self, is_up: bool, seen: &Seen, dt_s: f64) {
        self.ignores_up &= is_up;
        self.held_up_s = match self.held_up_s {
            _ if !is_up => Some(0.0),
            Some(s) if is_held(seen) && !seen.on_course => Some(s + dt_s),
            _ => None,
        };
        if self.held_up_s.is_some_and(|s| s >= LEAVES_AFTER_S) {
            self.held_up_s = None;
            self.ignores_up = true;
            self.wants_out = true;
            // The ship would fall without them once it is let go.
            self.engines = true;
            self.computer = true;
        }
    }

    /// Whether the pilot has just asked to leave the dock.
    pub fn leaves_dock(&mut self) -> bool {
        std::mem::take(&mut self.wants_out)
    }

    /// Whether the ship comes round to where the pilot looks (D109): in the air under the hands of
    /// the flight computer, and never on a course, which the mouse would end.
    pub fn steers(&self, seen: &Seen) -> bool {
        is_flown(seen) && self.engines && self.computer && !seen.on_course
    }

    pub fn engines(&self) -> bool {
        self.engines
    }

    /// The ball turret's share, 0 drawn in.
    pub fn turret(&self) -> f64 {
        self.turret
    }

    /// What goes on by itself in `dt_s`, and the controls that the ship gets. `now` are those that
    /// it has, which count during a course and right after it.
    pub fn update(
        &mut self,
        keys: &MoveInput,
        seen: &Seen,
        now: &Controls,
        hard_landing_m_s: f64,
        dt_s: f64,
    ) -> Controls {
        if let Some((_, left)) = &mut self.note {
            *left -= dt_s;
            if *left <= 0.0 {
                self.note = None;
            }
        }
        if seen.touchdowns > self.touchdowns && seen.touchdown_m_s > hard_landing_m_s {
            self.say(&format!("hard landing: {:.1} m/s", seen.touchdown_m_s));
        }
        self.touchdowns = seen.touchdowns;
        if self.on_course || seen.on_course {
            self.take_over(now, seen);
        }
        self.on_course = seen.on_course;
        // A pilot who slipped out while the door was shutting could never get back in.
        if !seen.aboard && down(seen) {
            self.engines = false;
        }
        // Without a hand on the stick only the computer keeps the ship up.
        self.computer |= !seen.seated;
        self.flown |= self.engines && !down(seen) && seen.height_m > 1.0;

        self.boosts = seen.seated && keys.boost;
        let is_up = seen.seated && keys.axes().up > 0.0;
        self.hold_to_leave(is_up, seen, dt_s);

        let is_armed = |below_m: f64| below_m >= GEAR_OUT_BELOW_M;
        if seen.height_m > GEAR_IN_ABOVE_M && !self.legs_out_below_m.is_some_and(is_armed) {
            self.legs_out_below_m = Some(GEAR_OUT_BELOW_M);
            if !self.gear_by_hand {
                self.gear_down = false;
            }
        } else if self.legs_out_below_m.is_some_and(|m| seen.height_m < m) {
            self.legs_out_below_m = None;
            self.legs_in_above_m = None;
            self.gear_down = true;
        }
        if self.legs_in_above_m.is_some_and(|m| seen.height_m > m) {
            self.legs_in_above_m = None;
            self.gear_down &= self.gear_by_hand;
        }
        if self.gear_down || seen.height_m < TURRET_ABOVE_M {
            self.turret_wanted = false;
        }
        let out = self.turret_wanted && seen.legs_in;
        let way = dt_s / TURRET_S;
        self.turret = (self.turret + if out { way } else { -way }).clamp(0.0, 1.0);

        let mut controls = Controls {
            engines: self.engines && (seen.door <= 0.0 || docked(seen)),
            computer: self.computer,
            gear_down: self.gear_down,
            ..Controls::default()
        };
        if seen.seated {
            let axes = keys.axes();
            controls.up = if self.ignores_up { 0.0 } else { axes.up };
            controls.turn = axes.starboard;
            controls.boost = keys.boost;
            if controls.up != 0.0 {
                self.sinks = controls.up < 0.0;
            }
            let (ahead, side) = (axes.ahead, axes.drift);
            if self.computer {
                controls.ahead = ahead;
                controls.starboard = side;
                self.knows_ahead |= self.flown && ahead > 0.0;
            } else {
                // Like a stick: pushed ahead, the nose goes down.
                controls.pitch = -ahead;
                controls.roll = side;
            }
        }
        controls
    }

    /// The door is to shut and stay so.
    pub fn shuts_door(&self, seen: &Seen) -> bool {
        self.engines && !docked(seen)
    }

    /// What the seat tells the pilot, the next step first. `courses` tells of the
    /// course there is and how to end it, or which there are.
    pub fn prompts(&self, seen: &Seen, too_steep: bool, courses: Vec<Prompt>) -> Vec<Prompt> {
        let mut lines = Vec::from_iter(self.note().map(Prompt::words));
        if seen.on_course {
            lines.extend(courses);
            lines.push(Prompt::key("E", "stand up and walk about"));
            return lines;
        }
        lines.extend(self.by_hand(seen, too_steep));
        let courses = if on_its_side(seen) {
            Vec::new()
        } else {
            courses
        };
        // Too many would reach the crosshair. What only tells how things are goes first, after a
        // message: at a dock that the way is open, then how full the tank is. The line of the
        // courses has their keys in its words and stays.
        let first = usize::from(self.note.is_some());
        while lines.len() + courses.len() > MOST_PROMPTS
            && let Some(i) = (first..lines.len()).find(|&i| lines[i].key.is_none())
        {
            lines.remove(i);
        }
        let last = lines.iter().position(|line| line.key == Some("E"));
        let at = last.unwrap_or(lines.len());
        lines.splice(at..at, courses);
        lines
    }

    fn by_hand(&self, seen: &Seen, too_steep: bool) -> Vec<Prompt> {
        let mut lines = Vec::new();
        let stop = Prompt::key("R", "stop the engines");
        let lift = Prompt::key("Space", "hold to lift off");
        // A note may be about the tank itself.
        let tells_dry = seen.fuel_kg <= 0.0 && self.note.is_none();
        if docked(seen) {
            if matches!(seen.docking, Some(Docking::Closing | Docking::Leaving)) {
                lines.push(Prompt::words("leaving the dock"));
            } else if seen.door > 0.0 {
                lines.push(Prompt::words("docked: the way over is open"));
            }
            if is_held(seen) && seen.tank < FULL {
                let percent = (seen.tank * 100.0).floor();
                lines.push(Prompt::words(format!("the tank fills: {percent:.0} %")));
            }
            if !self.engines {
                lines.push(Prompt::key("R", "start the engines"));
            }
            if is_held(seen) {
                lines.push(Prompt::key("Space", "hold to leave by hand"));
            }
            lines.push(Prompt::key("E", "stand up"));
        } else if on_its_side(seen) {
            lines.push(Prompt::key("R", "set the ship upright"));
        } else if !self.engines {
            lines.push(Prompt::key("R", "start the engines"));
            lines.push(Prompt::key("E", "stand up"));
        } else if seen.door > 0.0 {
            lines.push(Prompt::words("the door shuts"));
        } else if down(seen) && seen.fuel_kg <= 0.0 {
            if tells_dry {
                lines.push(Prompt::words(
                    "the tank is empty: it fills once the engines stop",
                ));
            }
            lines.push(stop);
            if seen.reserve {
                lines.push(lift);
            }
        } else if down(seen) {
            let next = if self.flown {
                [stop, lift]
            } else {
                [lift, stop]
            };
            lines.extend(next);
        } else if too_steep {
            lines.push(Prompt::words(
                "too steep to stand here: fly to flatter ground",
            ));
        } else if !self.computer {
            lines.push(Prompt::key("X", "flight computer on"));
        } else {
            if tells_dry {
                lines.push(Prompt::words("the tank is empty: land to fill it"));
            }
            if seen.mode == FlightMode::Fast && seen.over_orbit && !self.boosts {
                lines.push(Prompt::key("Shift", SLOWS));
            }
            lines.extend(self.in_the_air(seen));
        }
        lines
    }

    /// The way up to an orbit and down again, under the hands of the computer.
    fn in_the_air(&self, seen: &Seen) -> Vec<Prompt> {
        let climb = Prompt::key("Space", "hold to climb to orbit");
        let land = Prompt::key("C", "hold to land");
        let go_down = Prompt::key("C", "hold to go down");
        match seen.mode {
            FlightMode::Orbit => vec![
                Prompt::words("in orbit: the ship needs no hand now"),
                Prompt::key("E", "stand up and walk about"),
                go_down,
            ],
            FlightMode::Fast if self.sinks => vec![go_down, Prompt::key("S", "brake")],
            FlightMode::Fast if seen.orbit_here => {
                vec![Prompt::key("W", "hold until in orbit"), go_down]
            }
            FlightMode::Fast => vec![climb, go_down],
            _ if self.sinks => vec![land, climb],
            _ if !self.knows_ahead => {
                vec![
                    Prompt::key("W", "fly ahead"),
                    Prompt::key("Mouse", "steer"),
                    Prompt::key("Alt", "hold to look around"),
                ]
            }
            FlightMode::Hover => vec![land, climb],
            _ => vec![climb, land],
        }
    }
}

/// The name of a mode, as the flight log has it.
pub fn mode_name(mode: FlightMode) -> &'static str {
    match mode {
        FlightMode::Off => "engines off",
        FlightMode::Manual => "by hand",
        FlightMode::Landed => "landed",
        FlightMode::Hover => "hover",
        FlightMode::Cruise => "cruise",
        FlightMode::Fast => "fast flight",
        FlightMode::Orbit => "in orbit",
        FlightMode::Docked => "docked",
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn parked() -> Seen {
        Seen {
            aboard: true,
            seated: true,
            mode: FlightMode::Off,
            docking: None,
            door: 0.0,
            height_m: 0.0,
            speed_m_s: 0.0,
            on_ground: true,
            afloat: false,
            legs_in: false,
            thrust: 0.0,
            tilt_rad: 0.0,
            fuel_kg: 100.0,
            tank: 1.0,
            reserve: false,
            orbit_here: false,
            over_orbit: false,
            on_course: false,
            touchdowns: 0,
            touchdown_m_s: 0.0,
        }
    }

    pub fn at(height_m: f64) -> Seen {
        Seen {
            mode: FlightMode::Hover,
            height_m,
            on_ground: false,
            thrust: 0.5,
            ..parked()
        }
    }

    fn with(pilot: &mut Pilot, keys: &MoveInput, seen: &Seen) -> Controls {
        pilot.update(keys, seen, &Controls::default(), 4.0, 0.1)
    }

    fn step(pilot: &mut Pilot, seen: &Seen) -> Controls {
        with(pilot, &MoveInput::default(), seen)
    }

    fn flying() -> Pilot {
        let mut pilot = Pilot::default();
        assert_eq!(pilot.press(KeyCode::KeyR, &parked()), Some(None));
        pilot
    }

    fn first(pilot: &Pilot, seen: &Seen) -> (Option<&'static str>, String) {
        let prompt = pilot.prompts(seen, false, Vec::new()).remove(0);
        (prompt.key, prompt.text)
    }

    #[test]
    fn the_engines_start_once_the_door_is_shut() {
        let mut pilot = flying();
        let open = Seen {
            door: 0.4,
            ..parked()
        };
        assert!(!step(&mut pilot, &open).engines);
        assert_eq!(first(&pilot, &open).1, "the door shuts");
        assert!(step(&mut pilot, &parked()).engines);
    }

    #[test]
    fn the_engines_stop_on_the_ground_and_on_water_only() {
        let mut pilot = flying();
        pilot.press(KeyCode::KeyR, &at(30.0));
        assert!(step(&mut pilot, &at(30.0)).engines);
        assert_eq!(first(&pilot, &at(30.0)).1, "land before the engines stop");
        let swims = Seen {
            afloat: true,
            ..at(0.5)
        };
        pilot.press(KeyCode::KeyR, &swims);
        assert!(!step(&mut pilot, &swims).engines);
        let dry = Seen {
            fuel_kg: 0.0,
            ..parked()
        };
        pilot.press(KeyCode::KeyR, &dry);
        assert!(!step(&mut pilot, &dry).engines);
    }

    #[test]
    fn a_pilot_who_slips_out_can_get_back_in() {
        let mut pilot = flying();
        let out = Seen {
            aboard: false,
            seated: false,
            door: 0.4,
            ..parked()
        };
        step(&mut pilot, &out);
        assert!(!pilot.engines());
        assert_eq!(door_refused(pilot.engines(), &out), None);
    }

    #[test]
    fn standing_up_leaves_the_computer_flying() {
        let mut pilot = flying();
        pilot.press(KeyCode::KeyX, &at(80.0));
        assert!(!step(&mut pilot, &at(80.0)).computer);
        let up = Seen {
            seated: false,
            ..at(80.0)
        };
        assert!(step(&mut pilot, &up).computer);
        assert!(step(&mut pilot, &at(80.0)).computer);
    }

    #[test]
    fn an_empty_tank_is_told_before_it_puzzles() {
        let mut pilot = flying();
        let dry = Seen {
            fuel_kg: 0.0,
            afloat: true,
            on_ground: false,
            ..parked()
        };
        step(&mut pilot, &dry);
        assert!(first(&pilot, &dry).1.contains("tank is empty"));
        assert_eq!(pilot.prompts(&dry, false, Vec::new())[1].key, Some("R"));
    }

    #[test]
    fn the_door_opens_on_land_with_the_thrust_gone() {
        assert_eq!(door_refused(false, &parked()), None);
        let runs_down = Seen {
            thrust: 0.1,
            ..parked()
        };
        let swims = Seen {
            afloat: true,
            ..parked()
        };
        for (engines, seen) in [
            (true, parked()),
            (false, runs_down),
            (false, swims),
            (false, at(3.0)),
        ] {
            assert!(door_refused(engines, &seen).is_some(), "{seen:?}");
        }
    }

    #[test]
    fn the_legs_go_in_and_out_by_themselves() {
        let mut pilot = flying();
        assert!(step(&mut pilot, &at(59.0)).gear_down);
        assert!(!step(&mut pilot, &at(61.0)).gear_down);
        assert!(!step(&mut pilot, &at(57.0)).gear_down);
        assert!(step(&mut pilot, &at(54.0)).gear_down);
        // Put in by hand below, they stay in; on the way down they come out all the same.
        pilot.press(KeyCode::KeyG, &at(30.0));
        assert!(!step(&mut pilot, &at(30.0)).gear_down);
        assert!(!step(&mut pilot, &at(80.0)).gear_down);
        assert!(step(&mut pilot, &at(50.0)).gear_down);
        // Put out by hand, they stay out on the way up.
        assert!(step(&mut pilot, &at(80.0)).gear_down);
        // A ship that stands keeps them.
        pilot.press(KeyCode::KeyG, &parked());
        assert!(step(&mut pilot, &parked()).gear_down);
    }

    #[test]
    fn the_ball_turret_hangs_out_only_high_up_with_the_legs_in() {
        let mut pilot = flying();
        pilot.press(KeyCode::KeyB, &at(30.0));
        step(&mut pilot, &at(30.0));
        assert_eq!(pilot.turret(), 0.0);
        step(&mut pilot, &at(100.0));
        pilot.press(KeyCode::KeyB, &at(100.0));
        step(&mut pilot, &at(100.0));
        assert_eq!(pilot.turret(), 0.0, "the legs are still on their way");
        let stowed = Seen {
            legs_in: true,
            ..at(100.0)
        };
        for _ in 0..30 {
            step(&mut pilot, &stowed);
        }
        assert_eq!(pilot.turret(), 1.0);
        for _ in 0..30 {
            step(&mut pilot, &at(50.0));
        }
        assert_eq!(pilot.turret(), 0.0);
    }

    #[test]
    fn keys_steer_from_the_seat_alone() {
        let mut pilot = flying();
        let keys = MoveInput {
            forward: true,
            right: true,
            arrow_left: true,
            up: true,
            boost: true,
            ..MoveInput::default()
        };
        let c = with(&mut pilot, &keys, &at(80.0));
        assert_eq!((c.ahead, c.turn, c.starboard, c.up), (1.0, 1.0, -1.0, 1.0));
        assert!(c.boost && c.pitch == 0.0 && c.roll == 0.0);
        pilot.press(KeyCode::KeyX, &at(80.0));
        let c = with(&mut pilot, &keys, &at(80.0));
        assert_eq!((c.ahead, c.pitch, c.roll), (0.0, -1.0, -1.0));
        let up = Seen {
            seated: false,
            ..at(80.0)
        };
        let c = with(&mut pilot, &keys, &up);
        assert!(c.engines && !c.boost);
        assert_eq!([c.ahead, c.turn, c.up, c.pitch, c.roll], [0.0; 5]);
    }

    #[test]
    fn the_prompts_lead_a_beginner_through_a_flight() {
        let mut pilot = Pilot::default();
        assert_eq!(first(&pilot, &parked()).0, Some("R"));
        pilot.press(KeyCode::KeyR, &parked());
        step(&mut pilot, &parked());
        assert_eq!(first(&pilot, &parked()).0, Some("Space"));
        step(&mut pilot, &at(5.0));
        assert_eq!(first(&pilot, &at(5.0)).0, Some("W"));
        let ahead = MoveInput {
            forward: true,
            ..MoveInput::default()
        };
        with(&mut pilot, &ahead, &at(20.0));
        assert_eq!(first(&pilot, &at(20.0)).0, Some("C"));
        assert!(
            pilot.prompts(&at(20.0), true, Vec::new())[0]
                .text
                .contains("steep")
        );
        step(&mut pilot, &parked());
        assert_eq!(first(&pilot, &parked()).0, Some("R"));
        assert_eq!(first(&pilot, &parked()).1, "stop the engines");
    }

    fn texts(pilot: &Pilot, seen: &Seen) -> Vec<(Option<&'static str>, String)> {
        let prompts = pilot.prompts(seen, false, Vec::new()).into_iter();
        prompts.map(|p| (p.key, p.text)).collect()
    }

    #[test]
    fn the_prompts_lead_to_an_orbit_and_down_again() {
        let mut pilot = flying();
        let key = |pilot: &mut Pilot, keys: MoveInput, seen: &Seen| {
            with(pilot, &keys, seen);
            texts(pilot, seen)
        };
        let up = MoveInput {
            up: true,
            ..MoveInput::default()
        };
        let ahead = MoveInput {
            forward: true,
            ..MoveInput::default()
        };
        let sinks = MoveInput {
            down: true,
            ..MoveInput::default()
        };
        let mode = |mode, height_m, orbit_here| Seen {
            mode,
            orbit_here,
            ..at(height_m)
        };
        let cruise = mode(FlightMode::Cruise, 500.0, false);
        let fast = mode(FlightMode::Fast, 9.0e3, false);
        let high = mode(FlightMode::Fast, 3.0e4, true);
        let orbit = mode(FlightMode::Orbit, 3.0e4, true);
        assert_eq!(key(&mut pilot, up, &fast)[0].0, Some("Space"));
        assert_eq!(key(&mut pilot, ahead, &cruise)[0].0, Some("Space"));
        assert_eq!(key(&mut pilot, up, &high)[0].0, Some("W"));
        let round = key(&mut pilot, ahead, &orbit);
        assert!(round[0].1.contains("in orbit") && round[1].0 == Some("E"));
        assert_eq!(round[2].0, Some("C"));
        for (seen, keys) in [
            (high, vec![Some("C"), Some("S")]),
            (fast, vec![Some("C"), Some("S")]),
            (cruise, vec![Some("C"), Some("Space")]),
            (at(100.0), vec![Some("C"), Some("Space")]),
        ] {
            let told = key(&mut pilot, sinks, &seen);
            assert_eq!(told.iter().map(|t| t.0).collect::<Vec<_>>(), keys);
        }
        assert_eq!(key(&mut pilot, up, &fast)[0].0, Some("Space"));
    }

    #[test]
    fn a_ship_faster_than_an_orbit_says_that_it_slows() {
        let mut pilot = flying();
        let fast = Seen {
            mode: FlightMode::Fast,
            orbit_here: true,
            over_orbit: true,
            ..at(2.0e5)
        };
        step(&mut pilot, &fast);
        assert_eq!(first(&pilot, &fast), (Some("Shift"), SLOWS.into()));
        let shift = MoveInput {
            boost: true,
            ..MoveInput::default()
        };
        with(&mut pilot, &shift, &fast);
        assert_ne!(first(&pilot, &fast).0, Some("Shift"));
        step(&mut pilot, &fast);
        let slowed = Seen {
            over_orbit: false,
            ..fast
        };
        for seen in [slowed, on_course(2.0e5)] {
            assert_ne!(first(&pilot, &seen).0, Some("Shift"));
        }
    }

    /// The most lines there are: at a dock, with and without a message, and in orbit.
    #[test]
    fn no_more_than_five_lines_show_and_the_keys_stay() {
        let docked = Seen {
            mode: FlightMode::Docked,
            docking: Some(Docking::Docked),
            on_ground: false,
            door: 1.0,
            tank: 0.5,
            ..parked()
        };
        let line = || vec![Prompt::words("courses")];
        let told = |pilot: &Pilot, seen: &Seen| -> Vec<String> {
            let lines = pilot.prompts(seen, false, line()).into_iter();
            lines.map(|p| p.text).collect()
        };
        let mut pilot = Pilot::default();
        let keys = [
            "start the engines",
            "hold to leave by hand",
            "courses",
            "stand up",
        ];
        let quiet = told(&pilot, &docked);
        assert_eq!(quiet[0], "the tank fills: 50 %");
        assert_eq!(quiet[1..], keys);
        pilot.say("arrived");
        let noted = told(&pilot, &docked);
        assert_eq!(noted[0], "arrived");
        assert_eq!(noted[1..], keys);
        let orbit = Seen {
            mode: FlightMode::Orbit,
            orbit_here: true,
            ..at(4.0e4)
        };
        pilot.press(KeyCode::KeyR, &parked());
        pilot.say("arrived");
        let orbit = told(&pilot, &orbit);
        assert_eq!(orbit.len(), MOST_PROMPTS);
        assert!(orbit[1].contains("no hand") && orbit[4] == "hold to go down");
    }

    /// The line of the courses has keys in it: whatever else there is to tell, it stays.
    #[test]
    fn the_line_of_the_courses_is_never_left_out() {
        let mut most = 0;
        let docks = [
            None,
            Some(Docking::Closing),
            Some(Docking::Docked),
            Some(Docking::Leaving),
        ];
        for (docking, height_m, bits) in docks
            .into_iter()
            .flat_map(|d| [0.0, 5.0, 100.0, 4.0e4].map(|h| (d, h)))
            .flat_map(|(d, h)| (0..256).map(move |bits| (d, h, bits)))
        {
            let is = |bit: u32| bits & (1 << bit) != 0;
            let held = docking == Some(Docking::Docked);
            let seen = Seen {
                mode: match height_m {
                    _ if held => FlightMode::Docked,
                    h if h > 1.0e4 && is(0) => FlightMode::Orbit,
                    h if h > 1.0e4 => FlightMode::Fast,
                    _ => at(height_m).mode,
                },
                docking,
                on_ground: height_m == 0.0 && docking.is_none(),
                door: if is(1) { 1.0 } else { 0.0 },
                tank: 0.5,
                fuel_kg: if is(2) { 0.0 } else { 500.0 },
                reserve: is(3),
                over_orbit: is(4),
                orbit_here: height_m > 1.0e4,
                ..at(height_m)
            };
            let mut pilot = Pilot::default();
            if is(5) {
                pilot.press(KeyCode::KeyR, &parked());
            }
            if is(6) {
                pilot.say("arrived");
            }
            let without = pilot.prompts(&seen, is(7), vec![Prompt::words("courses")]);
            let lines = with_map(without.clone(), is(0));
            assert!(lines.starts_with(&without));
            let has_map = lines.iter().any(|p| p.key == Some("M"));
            assert_eq!(has_map, without.len() < MOST_PROMPTS);
            let told: Vec<_> = lines.iter().map(|p| p.text.as_str()).collect();
            assert!(told.contains(&"courses"), "{told:?}, {seen:?}");
            assert!(told.len() <= MOST_PROMPTS, "{told:?}, {seen:?}");
            assert!(!is(6) || told[0] == "arrived", "{told:?}");
            most = most.max(told.len());
        }
        assert_eq!(most, MOST_PROMPTS);
    }

    #[test]
    fn the_key_of_the_map_is_none_of_the_pilots() {
        for seen in [parked(), at(100.0), on_course(4.0e4)] {
            let mut pilot = flying();
            assert_eq!(pilot.press(KeyCode::KeyM, &seen), None);
        }
    }

    #[test]
    fn a_pilot_who_never_flew_ahead_is_told_how_to_land() {
        let mut pilot = flying();
        step(&mut pilot, &at(100.0));
        assert_eq!(first(&pilot, &at(100.0)).0, Some("W"));
        let sinks = MoveInput {
            down: true,
            ..MoveInput::default()
        };
        with(&mut pilot, &sinks, &at(100.0));
        step(&mut pilot, &at(90.0));
        let keys: Vec<_> = texts(&pilot, &at(90.0)).iter().map(|t| t.0).collect();
        assert_eq!(keys, [Some("C"), Some("Space")]);
    }

    #[test]
    fn a_docked_ship_leaves_its_door_open_and_its_engines_idle() {
        let docked = Seen {
            mode: FlightMode::Docked,
            docking: Some(Docking::Docked),
            on_ground: false,
            orbit_here: true,
            door: 1.0,
            ..parked()
        };
        let told = [
            (None, "docked: the way over is open".into()),
            (Some("Space"), "hold to leave by hand".into()),
            (Some("E"), "stand up".into()),
        ];
        let mut pilot = flying();
        assert_eq!(texts(&pilot, &docked), told);
        assert_eq!(door_refused(pilot.engines(), &docked), None);
        assert!(!pilot.shuts_door(&docked) && pilot.shuts_door(&at(100.0)));
        // The key does not leave the ship without engines when it is let go.
        pilot.press(KeyCode::KeyR, &docked);
        assert!(step(&mut pilot, &docked).engines);
        assert_eq!(texts(&pilot, &docked)[1..], told);
        // One that was caught with its engines off may start them.
        let mut still = Pilot::default();
        let start = (Some("R"), "start the engines".into());
        assert_eq!(texts(&still, &docked)[1], start);
        still.press(KeyCode::KeyR, &docked);
        assert_eq!(texts(&still, &docked), told);
        assert!(still.engines() && door_refused(true, &docked).is_none());
        let fills = Seen {
            tank: 0.629,
            ..docked
        };
        assert_eq!(
            texts(&still, &fills)[1],
            (None, "the tank fills: 62 %".into())
        );
        // Not before it is held.
        let drawn_in = Seen {
            docking: Some(Docking::Arriving),
            door: 0.0,
            ..fills
        };
        assert_eq!(texts(&still, &drawn_in), told[2..]);
        // With the door shut by hand.
        let shut = Seen {
            door: 0.0,
            ..docked
        };
        assert_eq!(texts(&still, &shut), told[1..]);
    }

    #[test]
    fn space_held_for_a_second_leaves_the_dock_at_rest() {
        let docked = Seen {
            mode: FlightMode::Docked,
            docking: Some(Docking::Docked),
            on_ground: false,
            orbit_here: true,
            door: 1.0,
            ..parked()
        };
        let up = MoveInput {
            up: true,
            ..MoveInput::default()
        };
        // Steps of 0.1 s with Space held until the pilot asks to leave.
        let asks = |pilot: &mut Pilot, seen: &Seen| {
            (1..=30).find(|_| {
                with(pilot, &up, seen);
                pilot.leaves_dock()
            })
        };
        let mut pilot = Pilot::default();
        for _ in 0..3 {
            // Let go too early.
            for _ in 0..8 {
                with(&mut pilot, &up, &docked);
            }
            step(&mut pilot, &docked);
        }
        assert!(!pilot.leaves_dock() && !pilot.engines());
        let steps = asks(&mut pilot, &docked).unwrap();
        assert!((10..=11).contains(&steps), "{steps}");
        assert!(pilot.engines());
        let leaves = Seen {
            docking: Some(Docking::Leaving),
            door: 0.0,
            ..docked
        };
        assert!(with(&mut pilot, &up, &leaves).engines);
        assert_eq!(texts(&pilot, &leaves)[0].1, "leaving the dock");
        // Out, with the key still held; a new press climbs.
        let out = at(3.0e5);
        let controls = with(&mut pilot, &up, &out);
        assert!(controls.engines && controls.computer && controls.up == 0.0);
        step(&mut pilot, &out);
        assert_eq!(with(&mut pilot, &up, &out).up, 1.0);
        // A key held since the ship came, one that takes it from a course, and one on foot.
        assert_eq!(asks(&mut pilot, &docked), None);
        step(&mut pilot, &docked);
        let on_course = Seen {
            on_course: true,
            ..docked
        };
        assert_eq!(with(&mut pilot, &up, &on_course).up, 1.0);
        assert_eq!(asks(&mut pilot, &docked), None);
        step(&mut pilot, &docked);
        let on_foot = Seen {
            seated: false,
            ..docked
        };
        assert_eq!(asks(&mut pilot, &on_foot), None);
    }

    #[test]
    fn the_door_says_whether_there_is_air_outside() {
        let space = Seen {
            orbit_here: true,
            ..at(3.0e4)
        };
        assert!(door_refused(false, &space).unwrap().contains("space"));
        assert!(door_refused(false, &at(300.0)).unwrap().contains("air"));
    }

    #[test]
    fn an_empty_tank_with_a_reserve_still_starts_the_engines() {
        let dry = Seen {
            fuel_kg: 0.0,
            reserve: true,
            ..parked()
        };
        let mut pilot = Pilot::default();
        pilot.press(KeyCode::KeyR, &dry);
        assert!(step(&mut pilot, &dry).engines);
        assert!(first(&pilot, &dry).1.contains("reserve"));
        let keys: Vec<_> = texts(&pilot, &dry).iter().map(|t| t.0).collect();
        assert_eq!(keys, [None, Some("R"), Some("Space")]);
        let flies = Seen {
            fuel_kg: 0.0,
            ..at(300.0)
        };
        let is_told = |pilot: &Pilot| {
            let mut told = texts(pilot, &flies).into_iter();
            told.any(|t| t.1.contains("land to fill"))
        };
        assert!(!is_told(&pilot));
        for _ in 0..60 {
            step(&mut pilot, &flies);
        }
        assert!(is_told(&pilot));
        assert!(first(&pilot, &dry).1.contains("fills once"));
    }

    #[test]
    fn a_hard_landing_and_a_ship_on_its_roof_are_told() {
        let mut pilot = flying();
        step(&mut pilot, &at(5.0));
        let hit = Seen {
            touchdowns: 1,
            touchdown_m_s: 5.2,
            ..parked()
        };
        step(&mut pilot, &hit);
        assert_eq!(first(&pilot, &hit).1, "hard landing: 5.2 m/s");
        for _ in 0..60 {
            step(&mut pilot, &hit);
        }
        assert_eq!(first(&pilot, &hit).0, Some("R"));
        let roof = Seen {
            tilt_rad: 3.0,
            ..hit
        };
        assert_eq!(first(&pilot, &roof).1, "set the ship upright");
        assert_eq!(pilot.press(KeyCode::KeyR, &roof), Some(Some(Wish::Right)));
        assert!(!step(&mut pilot, &roof).engines);
        let rolls = Seen {
            speed_m_s: 2.0,
            ..roof
        };
        assert_ne!(first(&pilot, &rolls).1, "set the ship upright");
    }

    const HELD: Controls = Controls {
        engines: true,
        computer: true,
        gear_down: false,
        ahead: 0.0,
        starboard: 0.0,
        up: 0.0,
        turn: 0.0,
        pitch: 0.0,
        roll: 0.0,
        boost: false,
        aim: None,
    };

    fn on_course(height_m: f64) -> Seen {
        Seen {
            on_course: true,
            ..at(height_m)
        }
    }

    /// The pilot of a parked ship who chose a course, and what the course does since.
    fn after_a_course(now: &Controls, seen: &Seen) -> (Pilot, Controls) {
        let mut pilot = Pilot::default();
        let keys = MoveInput::default();
        step(&mut pilot, &parked());
        pilot.begin_course(now.gear_down);
        pilot.update(&keys, &on_course(seen.height_m), now, 4.0, 0.1);
        let after = pilot.update(&keys, seen, now, 4.0, 0.1);
        (pilot, after)
    }

    #[test]
    fn a_course_that_ends_leaves_its_controls_to_the_pilot() {
        for height_m in [21.0, 40.0, 57.0, 150.0, 4.0e4] {
            for gear_down in [false, true] {
                let now = Controls { gear_down, ..HELD };
                let (mut pilot, after) = after_a_course(&now, &at(height_m));
                assert_eq!(after, now, "at {height_m} m");
                assert!(pilot.engines());
                assert_eq!(step(&mut pilot, &at(height_m)), now, "at {height_m} m");
            }
        }
        // One that was set and given up between two frames, with the engines still off.
        let mut pilot = flying();
        pilot.begin_course(false);
        let off = Controls {
            engines: false,
            ..HELD
        };
        let after = pilot.update(&MoveInput::default(), &parked(), &off, 4.0, 0.1);
        assert!(!after.engines && !pilot.engines());
    }

    #[test]
    fn a_ship_taken_back_low_down_lands_on_its_legs() {
        let (mut pilot, _) = after_a_course(&HELD, &at(40.0));
        assert!(!step(&mut pilot, &at(45.0)).gear_down);
        assert!(!step(&mut pilot, &at(39.0)).gear_down);
        assert!(step(&mut pilot, &at(37.0)).gear_down);
        // Up and away first, and then as ever.
        let (mut pilot, _) = after_a_course(&HELD, &at(40.0));
        assert!(!step(&mut pilot, &at(80.0)).gear_down);
        assert!(!step(&mut pilot, &at(57.0)).gear_down);
        assert!(step(&mut pilot, &at(54.0)).gear_down);
    }

    #[test]
    fn legs_that_a_landing_left_out_go_in_on_the_way_up() {
        let out = Controls {
            gear_down: true,
            ..HELD
        };
        for (taken_m, in_above_m) in [(57.0, 107.0), (100.0, 150.0), (230.0, 250.0)] {
            let (mut pilot, _) = after_a_course(&out, &at(taken_m));
            assert!(step(&mut pilot, &at(in_above_m - 1.0)).gear_down);
            assert!(!step(&mut pilot, &at(in_above_m + 1.0)).gear_down);
            assert!(!step(&mut pilot, &at(56.0)).gear_down);
            assert!(step(&mut pilot, &at(54.0)).gear_down);
            // Down first, and then as ever.
            let (mut pilot, _) = after_a_course(&out, &at(taken_m));
            assert!(step(&mut pilot, &at(50.0)).gear_down);
            assert!(!step(&mut pilot, &at(61.0)).gear_down);
        }
        // In and out again by hand, they stay out.
        let (mut pilot, _) = after_a_course(&out, &at(100.0));
        pilot.press(KeyCode::KeyG, &at(100.0));
        pilot.press(KeyCode::KeyG, &at(100.0));
        assert!(step(&mut pilot, &at(300.0)).gear_down);
    }

    #[test]
    fn the_prompts_after_a_course_fit_where_it_was_leading() {
        // The legs are out on a landing.
        for (lands, height_m, key) in [(true, 100.0, "C"), (false, 700.0, "Space")] {
            let now = Controls {
                gear_down: lands,
                ..HELD
            };
            let seen = Seen {
                mode: FlightMode::Cruise,
                ..at(height_m)
            };
            let (pilot, _) = after_a_course(&now, &seen);
            assert_eq!(first(&pilot, &seen).0, Some(key));
        }
    }

    #[test]
    fn the_keys_of_the_engines_and_legs_wait_for_the_end_of_a_course() {
        let mut pilot = Pilot::default();
        let keys = MoveInput::default();
        pilot.begin_course(false);
        for height_m in [0.0, 30.0, 2.0e4] {
            let seen = on_course(height_m);
            for key in [KeyCode::KeyR, KeyCode::KeyG, KeyCode::KeyX] {
                pilot.press(key, &seen);
                assert_eq!(pilot.update(&keys, &seen, &HELD, 4.0, 0.1), HELD);
                assert!(first(&pilot, &seen).1.contains("take it back"));
            }
        }
    }

    #[test]
    fn standing_up_and_sitting_down_gives_no_key_to_a_course() {
        let mut pilot = Pilot::default();
        pilot.begin_course(false);
        let walks = MoveInput {
            forward: true,
            right: true,
            ..MoveInput::default()
        };
        let up = Seen {
            seated: false,
            ..on_course(300.0)
        };
        assert_eq!(pilot.update(&walks, &up, &HELD, 4.0, 0.1), HELD);
        let sits = pilot.update(&MoveInput::default(), &on_course(300.0), &HELD, 4.0, 0.1);
        assert_eq!(sits, HELD);
        let steers = pilot.update(&walks, &on_course(300.0), &HELD, 4.0, 0.1);
        assert_eq!((steers.ahead, steers.turn), (1.0, 1.0));
    }

    #[test]
    fn the_line_of_the_courses_comes_before_standing_up() {
        let line = || vec![Prompt::words("courses")];
        let told = |pilot: &Pilot, seen: &Seen| -> Vec<_> {
            let prompts = pilot.prompts(seen, false, line()).into_iter();
            prompts.map(|p| p.key).collect()
        };
        let mut pilot = Pilot::default();
        assert_eq!(told(&pilot, &parked()), [Some("R"), None, Some("E")]);
        let roof = Seen {
            tilt_rad: 3.0,
            ..parked()
        };
        assert_eq!(told(&pilot, &roof), [Some("R")]);
        assert_eq!(told(&pilot, &on_course(500.0)), [None, Some("E")]);
        pilot.press(KeyCode::KeyR, &parked());
        assert_eq!(
            told(&pilot, &at(100.0)),
            [Some("W"), Some("Mouse"), Some("Alt"), None]
        );
    }

    #[test]
    fn the_view_steers_only_in_the_air_with_the_computer_on() {
        let mut pilot = flying();
        step(&mut pilot, &parked());
        assert!(!pilot.steers(&parked()));
        let air = at(100.0);
        step(&mut pilot, &air);
        assert!(pilot.steers(&air));
        for seen in [
            Seen {
                on_ground: true,
                ..air
            },
            Seen {
                afloat: true,
                ..air
            },
            Seen {
                mode: FlightMode::Docked,
                docking: Some(Docking::Docked),
                ..air
            },
            Seen {
                docking: Some(Docking::Leaving),
                ..air
            },
            Seen {
                on_course: true,
                ..air
            },
            Seen {
                seated: false,
                ..air
            },
        ] {
            assert!(!pilot.steers(&seen), "{seen:?}");
        }
        for mode in [FlightMode::Cruise, FlightMode::Fast, FlightMode::Orbit] {
            assert!(pilot.steers(&Seen { mode, ..air }));
        }
        pilot.press(KeyCode::KeyX, &air);
        step(&mut pilot, &air);
        assert!(!pilot.steers(&air));
        assert!(!Pilot::default().steers(&air), "without engines");
    }

    #[test]
    fn a_course_taken_back_hands_the_aim_over() {
        let mut pilot = flying();
        step(&mut pilot, &at(300.0));
        pilot.begin_course(false);
        let course = on_course(300.0);
        pilot.update(&MoveInput::default(), &course, &HELD, 4.0, 0.1);
        assert!(!pilot.steers(&course));
        // The keys reach the ship during the course, which is how they take it back.
        let turns = MoveInput {
            right: true,
            ..MoveInput::default()
        };
        assert_eq!(pilot.update(&turns, &course, &HELD, 4.0, 0.1).turn, 1.0);
        // From the first step after it the view steers, which begins at the nose.
        pilot.update(&turns, &at(300.0), &HELD, 4.0, 0.1);
        assert!(pilot.steers(&at(300.0)));
    }

    #[test]
    fn the_mouse_never_takes_a_course_back() {
        let keys = Controls {
            turn: 1.0,
            ahead: 1.0,
            ..HELD
        };
        assert_eq!(by_view(keys, None), keys);
        let aim = DVec3::new(0.0, 0.6, 0.8);
        let steered = by_view(keys, Some(aim));
        assert_eq!(
            (steered.aim, steered.turn, steered.ahead),
            (Some(aim), 0.0, 1.0)
        );
        // On a course the view does not steer, so there is no direction for it to take.
        let mut pilot = flying();
        let course = on_course(300.0);
        pilot.begin_course(false);
        let controls = pilot.update(&MoveInput::default(), &course, &HELD, 4.0, 0.1);
        assert!(!pilot.steers(&course) && controls == HELD);
    }

    #[test]
    fn the_key_of_the_view_is_told_in_the_air() {
        let mut pilot = flying();
        step(&mut pilot, &at(100.0));
        let told = |seen: &Seen, is_chasing: bool, count: usize| {
            let lines = vec![Prompt::words("line"); count];
            let mut lines = with_view(lines, seen, is_chasing);
            (lines.len() > count).then(|| lines.pop().unwrap())
        };
        let behind = Some(Prompt::key("V", "view from behind"));
        let seat = Some(Prompt::key("V", "view from the seat"));
        assert_eq!(told(&at(100.0), false, 3), behind);
        assert_eq!(told(&on_course(100.0), false, 3), behind);
        assert_eq!(told(&at(100.0), true, 3), seat);
        assert_eq!(told(&at(100.0), true, MOST_PROMPTS), None);
        assert_eq!(told(&parked(), false, 2), None);
        assert_eq!(told(&parked(), true, 2), seat, "the way back");
    }
}
