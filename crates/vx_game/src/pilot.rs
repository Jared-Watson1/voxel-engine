//! The rules between the pilot's keys and the ship (D78, D79): what each key does now, what the
//! ship does by itself, and what the prompts tell a beginner to do next. It works on plain values,
//! so that every rule has a test without a world.

use vx_engine::MoveInput;
use vx_engine::ship::physics::{Controls, FlightMode};
use winit::keyboard::KeyCode;

/// Height of the soles over the ground above which the legs go in by themselves.
const GEAR_IN_ABOVE_M: f64 = 60.0;
/// And on the way down out again, a little lower, so that hovering between the two does nothing.
const GEAR_OUT_BELOW_M: f64 = 55.0;
/// The ball turret hangs 2 m below the belly: under this height it is drawn in.
const TURRET_ABOVE_M: f64 = 15.0;
/// Seconds for the ball turret to go out or in.
const TURRET_S: f64 = 2.5;
/// Thrust below this share has run down.
const THRUST_GONE: f64 = 0.02;
/// Tilt from which a ship that lies still cannot take off again.
const ON_ITS_SIDE_RAD: f64 = 0.785;
/// How long a message stays.
const NOTE_S: f64 = 5.0;

/// What the rules look at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seen {
    /// The player is in the ship, seated or not.
    pub aboard: bool,
    pub seated: bool,
    pub mode: FlightMode,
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
    /// The engines keep a share of their thrust with an empty tank (D97).
    pub reserve: bool,
    /// So high that an orbit is possible (D94).
    pub orbit_here: bool,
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
    /// The soles were above the height at which the legs go in.
    high: bool,
    turret_wanted: bool,
    /// The ball turret, 0 drawn in.
    turret: f64,
    /// The ship has been in the air since the engines started.
    flown: bool,
    /// The pilot has flown ahead once, and needs no telling.
    knows_ahead: bool,
    /// The last wish up or down was down.
    sinks: bool,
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
            high: false,
            turret_wanted: false,
            turret: 0.0,
            flown: false,
            knows_ahead: false,
            sinks: false,
            touchdowns: 0,
            note: None,
        }
    }
}

fn down(seen: &Seen) -> bool {
    seen.on_ground || seen.afloat
}

fn on_its_side(seen: &Seen) -> bool {
    seen.on_ground && seen.tilt_rad > ON_ITS_SIDE_RAD && seen.speed_m_s < 0.2
}

/// Held at a dock, with the engines idle (D99): the door is the dock's business then.
fn docked(seen: &Seen) -> bool {
    seen.mode == FlightMode::Docked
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
            _ => return None,
        }
        Some(None)
    }

    pub fn say(&mut self, text: &str) {
        self.note = Some((text.into(), NOTE_S));
    }

    pub fn engines(&self) -> bool {
        self.engines
    }

    /// The ball turret's share, 0 drawn in.
    pub fn turret(&self) -> f64 {
        self.turret
    }

    /// What goes on by itself in `dt_s`, and the controls that the ship gets.
    pub fn update(
        &mut self,
        keys: &MoveInput,
        seen: &Seen,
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
        // A pilot who slipped out while the door was shutting could never get back in.
        if !seen.aboard && down(seen) {
            self.engines = false;
        }
        // Without a hand on the stick only the computer keeps the ship up.
        self.computer |= !seen.seated;
        self.flown |= self.engines && !down(seen) && seen.height_m > 1.0;

        if seen.height_m > GEAR_IN_ABOVE_M && !self.high {
            self.high = true;
            if !self.gear_by_hand {
                self.gear_down = false;
            }
        } else if seen.height_m < GEAR_OUT_BELOW_M && self.high {
            self.high = false;
            self.gear_down = true;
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
            controls.up = axes.up;
            controls.turn = axes.starboard;
            controls.boost = keys.boost;
            if axes.up != 0.0 {
                self.sinks = axes.up < 0.0;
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

    /// What the seat tells the pilot, the next step first.
    pub fn prompts(&self, seen: &Seen, too_steep: bool) -> Vec<Prompt> {
        let mut lines = Vec::new();
        if let Some((note, _)) = &self.note {
            lines.push(Prompt::words(note.clone()));
        }
        let stop = Prompt::key("R", "stop the engines");
        let lift = Prompt::key("Space", "hold to lift off");
        // A note may be about the tank itself.
        let tells_dry = seen.fuel_kg <= 0.0 && self.note.is_none();
        if docked(seen) {
            if seen.door > 0.0 {
                lines.push(Prompt::words("docked: the way over is open"));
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
                vec![Prompt::key("W", "fly ahead"), Prompt::key("A D", "turn")]
            }
            FlightMode::Hover => vec![land, climb],
            _ => vec![climb, land],
        }
    }
}

/// The name of a mode for the line below.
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
mod tests {
    use super::*;

    fn parked() -> Seen {
        Seen {
            aboard: true,
            seated: true,
            mode: FlightMode::Off,
            door: 0.0,
            height_m: 0.0,
            speed_m_s: 0.0,
            on_ground: true,
            afloat: false,
            legs_in: false,
            thrust: 0.0,
            tilt_rad: 0.0,
            fuel_kg: 100.0,
            reserve: false,
            orbit_here: false,
            touchdowns: 0,
            touchdown_m_s: 0.0,
        }
    }

    fn at(height_m: f64) -> Seen {
        Seen {
            mode: FlightMode::Hover,
            height_m,
            on_ground: false,
            thrust: 0.5,
            ..parked()
        }
    }

    fn step(pilot: &mut Pilot, seen: &Seen) -> Controls {
        pilot.update(&MoveInput::default(), seen, 4.0, 0.1)
    }

    fn flying() -> Pilot {
        let mut pilot = Pilot::default();
        assert_eq!(pilot.press(KeyCode::KeyR, &parked()), Some(None));
        pilot
    }

    fn first(pilot: &Pilot, seen: &Seen) -> (Option<&'static str>, String) {
        let prompt = pilot.prompts(seen, false).remove(0);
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
        assert_eq!(pilot.prompts(&dry, false)[1].key, Some("R"));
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
        let c = pilot.update(&keys, &at(80.0), 4.0, 0.1);
        assert_eq!((c.ahead, c.turn, c.starboard, c.up), (1.0, 1.0, -1.0, 1.0));
        assert!(c.boost && c.pitch == 0.0 && c.roll == 0.0);
        pilot.press(KeyCode::KeyX, &at(80.0));
        let c = pilot.update(&keys, &at(80.0), 4.0, 0.1);
        assert_eq!((c.ahead, c.pitch, c.roll), (0.0, -1.0, -1.0));
        let up = Seen {
            seated: false,
            ..at(80.0)
        };
        let c = pilot.update(&keys, &up, 4.0, 0.1);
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
        pilot.update(&ahead, &at(20.0), 4.0, 0.1);
        assert_eq!(first(&pilot, &at(20.0)).0, Some("C"));
        assert!(pilot.prompts(&at(20.0), true)[0].text.contains("steep"));
        step(&mut pilot, &parked());
        assert_eq!(first(&pilot, &parked()).0, Some("R"));
        assert_eq!(first(&pilot, &parked()).1, "stop the engines");
    }

    fn texts(pilot: &Pilot, seen: &Seen) -> Vec<(Option<&'static str>, String)> {
        let prompts = pilot.prompts(seen, false).into_iter();
        prompts.map(|p| (p.key, p.text)).collect()
    }

    #[test]
    fn the_prompts_lead_to_an_orbit_and_down_again() {
        let mut pilot = flying();
        let key = |pilot: &mut Pilot, keys: MoveInput, seen: &Seen| {
            pilot.update(&keys, seen, 4.0, 0.1);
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
    fn a_pilot_who_never_flew_ahead_is_told_how_to_land() {
        let mut pilot = flying();
        step(&mut pilot, &at(100.0));
        assert_eq!(first(&pilot, &at(100.0)).0, Some("W"));
        let sinks = MoveInput {
            down: true,
            ..MoveInput::default()
        };
        pilot.update(&sinks, &at(100.0), 4.0, 0.1);
        step(&mut pilot, &at(90.0));
        let keys: Vec<_> = texts(&pilot, &at(90.0)).iter().map(|t| t.0).collect();
        assert_eq!(keys, [Some("C"), Some("Space")]);
    }

    #[test]
    fn a_docked_ship_leaves_its_door_open_and_its_engines_idle() {
        let docked = Seen {
            mode: FlightMode::Docked,
            on_ground: false,
            orbit_here: true,
            door: 1.0,
            ..parked()
        };
        let told = [
            (None, "docked: the way over is open".into()),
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
        assert_eq!(texts(&still, &docked), told);
        still.press(KeyCode::KeyR, &docked);
        assert!(still.engines() && door_refused(true, &docked).is_none());
        // On its way in or out, or with the door shut by hand.
        let shut = Seen {
            door: 0.0,
            ..docked
        };
        assert_eq!(texts(&still, &shut), told[1..]);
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
}
