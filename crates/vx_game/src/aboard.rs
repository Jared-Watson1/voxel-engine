//! The hauler in the world: where it stands at the start, what E does near it, and what its
//! screens and engines show.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use anyhow::Context as _;
use glam::DVec3;
use vx_core::{CancelToken, Priority, WorldPos};
use vx_engine::ship::model::{Drive, ShipModel, SpotKind};
use vx_engine::ship::physics::{Controls, Course, Globe, ShipId, ShipState};
use vx_engine::ship::site::{Bounds, EYE_M, Lens, Search, Site, on_its_legs};
use vx_engine::ship::{Aim, CourseOver, CourseState, Docking, Ships, Waits, level_pose, room};
use vx_engine::{Ctx, PlayerMode, STAGE_GAME, geometry};
use winit::keyboard::KeyCode;

use crate::company::Company;
use crate::courses::{self, Destination, Places, Press};
use crate::hud::Flying;
use crate::map::Places as MapPlaces;
use crate::mothership::{MainShip, NOT_YET};
use crate::pilot::{
    Pilot, Prompt, Seen, Wish, by_view, door_refused, is_flown, with_map, with_view,
};
use crate::ships::instruments::{self, Aux, Chart, HeatEase, Held, Readings, thrust_shown};
use crate::ships::{drive, hauler_path, path, spot};

/// How far from the start the hauler may stand.
const REACH_M: f64 = 200.0;
/// Between the places tried.
const SPACING_M: f64 = 8.0;
/// The feet's centre over the ground.
const FEET_M: f64 = 0.4;
/// Drop onto its legs of a ship that is set upright.
const DROP_M: f64 = 0.5;
/// For a lever of the switch panel to flip.
const LEVER_S: f64 = 0.12;
/// A ship this much faster than an orbit is told to slow down to it. The computer ends a little
/// under it.
const OVER_ORBIT_M_S: f64 = 10.0;
/// The pilot seat.
const SEAT: usize = 0;

/// Of the view of the main ship from outside, in its space: beside the hauler, before the bow.
const BESIDE_IT_M: DVec3 = DVec3::new(150.0, 35.0, -110.0);

/// `--aboard` and what goes with it, for pictures.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Options {
    pub lamps_off: bool,
    /// `outside` looks at the ship from before it, else the name of a room.
    pub aboard: Option<String>,
    pub sit: bool,
    /// From the seat to the view behind the ship.
    pub chase: bool,
    /// The hauler starts docked at the main ship.
    pub at_main_ship: bool,
}

impl Options {
    /// Whether the run starts in the pilot's seat.
    pub fn sits(&self) -> bool {
        self.sit || (self.at_main_ship && self.aboard.is_none())
    }

    /// Takes a flag of the ship, and its value from `rest`; `Ok(false)` for one that is not its.
    pub fn take_flag(
        &mut self,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        match flag {
            "--aboard" => self.aboard = Some(rest.next().context("--aboard needs a room")?),
            "--sit" => self.sit = true,
            "--chase" => self.chase = true,
            "--at-main-ship" => self.at_main_ship = true,
            "--ship-lamps" => {
                let value = rest.next().context("--ship-lamps needs on or off")?;
                self.lamps_off = match value.as_str() {
                    "on" => false,
                    "off" => true,
                    _ => anyhow::bail!("--ship-lamps is on or off, not {value}"),
                };
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// The hauler and what the game keeps about it.
pub struct Hauler {
    options: Options,
    id: Option<ShipId>,
    searching: Option<Receiver<Site>>,
    /// Where it stands, once it has a place.
    site: Option<Site>,
    /// The view that the options ask for is still to be set, once the ship is there.
    to_look: bool,
    /// It has been put to the main ship at the start.
    is_put_there: bool,
    main_ship: MainShip,
    company: Company,
    lamps: bool,
    pilot: Pilot,
    /// The view steers in an automated run too, as a script has asked for.
    script_steers: bool,
    /// Where the ship flies by itself, until the end of that course is told.
    heading_for: Option<Destination>,
    /// The last course that ended, and how.
    ended: Option<(Destination, CourseOver)>,
    course_shown: courses::Shown,
    /// The pilot has sent the ship out of its dock by hand.
    leaves_by_hand: bool,
    /// What the ship got last.
    controls: Controls,
    seen: Option<Seen>,
    /// The flight computer found the ground too steep.
    too_steep: bool,
    heat: HeatEase,
    held: Held,
    levers: [f64; drive::LEVERS.end - drive::LEVERS.start],
    readings: Option<Readings>,
    /// What the screens show, so that equal readings are not drawn twice.
    shown: Option<Readings>,
    /// The planet on the green screen.
    chart: Chart,
    /// The map has been in the hand: the player knows its key.
    knows_map: bool,
}

impl Hauler {
    pub fn new(options: Options) -> Self {
        Self {
            lamps: !options.lamps_off,
            options,
            id: None,
            searching: None,
            site: None,
            to_look: true,
            is_put_there: false,
            main_ship: MainShip::default(),
            company: Company::default(),
            pilot: Pilot::default(),
            script_steers: false,
            heading_for: None,
            ended: None,
            course_shown: courses::Shown::default(),
            leaves_by_hand: false,
            controls: Controls::default(),
            seen: None,
            too_steep: false,
            heat: HeatEase::default(),
            held: Held::default(),
            levers: [0.0; drive::LEVERS.end - drive::LEVERS.start],
            readings: None,
            shown: None,
            chart: Chart::default(),
            knows_map: false,
        }
    }

    #[cfg(test)]
    pub fn options(&self) -> &Options {
        &self.options
    }

    /// The middle of the ship as it is drawn, once it has its place.
    pub fn middle_m(&self, ctx: &Ctx) -> Option<DVec3> {
        let id = self.id.filter(|_| self.site.is_some())?;
        let centre = ctx.ships.state(id)?.centre_of_mass_m;
        Some(ctx.ships.pose(id)?.point_out(centre))
    }

    pub fn ship(&self) -> Option<ShipId> {
        self.id
    }

    /// The river valley: where the hauler stood first.
    pub fn valley_m(&self) -> Option<DVec3> {
        self.site.map(|site| site.pose.position_m)
    }

    /// The middle of the main ship as it is drawn, on a planet that has one.
    pub fn main_ship_m(&self, ctx: &Ctx) -> Option<DVec3> {
        let is_here = self.main_ship.is_here(ctx.ships) == Some(true);
        let id = self.main_ship.id().filter(|_| is_here)?;
        Some(ctx.ships.pose(id)?.position_m)
    }

    pub fn main_ship(&self) -> Option<ShipId> {
        self.main_ship.id()
    }

    /// The middle of the main ship as it is drawn, while the hauler flies there by itself.
    pub fn main_ship_ahead_m(&self, ctx: &Ctx) -> Option<DVec3> {
        let is_ahead = self.heading_for == Some(Destination::MainShip);
        let id = self.main_ship.id().filter(|_| is_ahead)?;
        Some(ctx.ships.pose(id)?.position_m)
    }

    /// The first world gets the hauler; a rebuilt one keeps it where it is.
    pub fn scene_ready(&mut self, ctx: &mut Ctx) {
        // Of the planet before.
        self.chart = Chart::default();
        self.shown = None;
        let Some(scene) = ctx.scene.as_deref() else {
            return;
        };
        if self.id.is_some() || ctx.args.no_ships {
            return;
        }
        let start = ctx.view.camera.position.m;
        let up = geometry::radial_up(start);
        // Out of sight until it has its place.
        let away = level_pose(start + up * 2.0e3, up.any_orthonormal_vector());
        let dir = hauler_path(&ctx.args.assets_dir);
        let id = ctx.ships.spawn_asset(ctx.jobs, &dir, away);
        ctx.ships.set_lamps(id, self.lamps);
        ctx.ships.set_drive(id, drive::TURRET, 0.0);
        self.id = Some(id);
        ctx.shell.not_yet = true;

        // The place is looked for while the ship is built, so that a player who starts beside it
        // is there before the world has appeared.
        let Some(flora) = scene.flora().map(Arc::clone) else {
            ctx.shell.not_yet = false;
            return;
        };
        let sampler = Arc::clone(scene.sampler());
        let sun = scene.sky().sun_direction();
        let projection = ctx.view.camera.projection();
        let half_height = f64::from(projection.fov_y_rad * 0.5).tan();
        let lens = Lens {
            half_width: half_height * f64::from(projection.aspect),
            half_height,
        };
        let (tx, rx) = channel();
        let job = move |_: &CancelToken| {
            // The ship's own build reports an error of the files.
            let Ok(model) = vx_engine::ship::load(&dir) else {
                return;
            };
            let land = (&*sampler, &*flora);
            let search = Search {
                land: &land,
                bounds: Bounds::of(&model),
                sun,
                lens,
                reach_m: REACH_M,
                spacing_m: SPACING_M,
            };
            let mut site = search.run(start);
            site.pose = on_its_legs(&land, &model, site.pose);
            tracing::info!(
                "the hauler stands {:.0} m from the start: slope {:.1} degrees, {}",
                site.middle_m.distance(start),
                site.slope_deg,
                if site.open { "open" } else { "trees near" }
            );
            // The game may have ended meanwhile.
            let _ = tx.send(site);
        };
        ctx.jobs
            .spawn(STAGE_GAME, Priority::streaming(0), CancelToken::new(), job);
        self.searching = Some(rx);
    }

    /// The place of the hauler, in the frame in which it gets it.
    pub fn update(&mut self, ctx: &mut Ctx, dt_s: f64) -> Option<DVec3> {
        self.knows_map |= ctx.hologram.is_held();
        let placed = self.update_ships(ctx, dt_s);
        // Without the hauler and its place nobody looks after the main ship.
        let main_ship = self.main_ship.id().filter(|id| {
            let is_cared_for = self.id.is_some_and(|hauler| ctx.ships.ready(hauler));
            is_cared_for && self.site.is_some() && ctx.ships.ready(*id)
        });
        let main_ship = main_ship.and_then(|id| ctx.ships.state(id));
        self.company.update(ctx, main_ship.map(|state| state.pose));
        placed
    }

    fn update_ships(&mut self, ctx: &mut Ctx, dt_s: f64) -> Option<DVec3> {
        let id = self.id?;
        // A measurement begins with all the ships there.
        let is_main_ship_open = self.site.is_some() && self.main_ship.is_here(ctx.ships).is_none();
        let is_one_missing = is_main_ship_open || self.company.is_awaited(ctx.ships);
        let waits = self.to_look || (ctx.shell.automated && is_one_missing);
        // From the frame after the one that moved the view, which has asked for its chunks.
        ctx.shell.not_yet = waits && ctx.ships.error(id).is_none();
        let placed = self.find_a_place(ctx, id);
        if let Some(site) = self.site
            && ctx.ships.ready(id)
        {
            // After the hauler, which the player waits for.
            self.main_ship.update(ctx, id, SEAT, site.pose.position_m);
            if self.to_look && self.is_at_start(ctx, id) {
                self.to_look = false;
                self.look(ctx, id, &site);
            }
        }
        self.fly(ctx, id, dt_s);
        self.show_state(ctx, id, dt_s);
        placed
    }

    /// Moves the hauler to the place the search has found.
    fn find_a_place(&mut self, ctx: &mut Ctx, id: ShipId) -> Option<DVec3> {
        let site = match self.searching.as_ref()?.try_recv() {
            Ok(site) => site,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => {
                tracing::error!("the search for a place for the hauler failed");
                self.searching = None;
                self.to_look = false;
                return None;
            }
        };
        self.searching = None;
        self.site = Some(site);
        ctx.ships.place(id, site.pose);
        // The start of the world config is the hauler's; one from the command line is the
        // player's own, and measurements start where they always did.
        let args = ctx.args;
        let own = args.latitude_deg.is_some()
            || args.longitude_deg.is_some()
            || args.altitude_km.is_some()
            || ctx.shell.automated;
        if !own || self.options.aboard.as_deref() == Some("outside") {
            let up = geometry::radial_up(site.stand_m);
            let feet = WorldPos::body_fixed(site.stand_m + up * FEET_M);
            ctx.view
                .place(feet, site.middle_m - site.stand_m - up * EYE_M);
        }
        Some(site.middle_m)
    }

    /// Whether the hauler is where the run starts; puts it to the main ship for `--at-main-ship`.
    fn is_at_start(&mut self, ctx: &mut Ctx, id: ShipId) -> bool {
        if !self.options.at_main_ship {
            return true;
        }
        match self.main_ship.is_here(ctx.ships) {
            None => return false,
            Some(true) => {}
            Some(false) => {
                tracing::error!("there is no main ship here: the start is in the valley");
                self.options.at_main_ship = false;
                return true;
            }
        }
        if !self.is_put_there
            && let Some(pose) = self.main_ship.docked_pose(ctx.ships, id)
        {
            ctx.ships.place(id, pose);
            self.is_put_there = true;
        }
        ctx.ships.docking(id) == Some(Docking::Docked)
    }

    /// The fixed step of the game, of `dt_s`.
    pub fn fixed_update(&mut self, ctx: &mut Ctx, dt_s: f64) {
        if let Some(id) = self.id {
            self.main_ship.fill(ctx.ships, id, dt_s);
        }
    }

    /// The view into a ship that `--aboard`, `--sit` and `--at-main-ship` ask for.
    fn look(&self, ctx: &mut Ctx, id: ShipId, site: &Site) {
        let main = self.main_ship.id().filter(|_| self.options.at_main_ship);
        if self.options.sits() {
            ctx.view.sit(ctx.ships, id, SEAT);
            if self.options.chase {
                ctx.view.toggle_chase();
            }
            ctx.view.end_lens_ease(ctx.ships);
            return;
        }
        let Some(name) = &self.options.aboard else {
            return;
        };
        let ships: &Ships = ctx.ships;
        let pose_of = |ship| match main {
            Some(_) => ships.state(ship).map(|s| s.pose),
            None => Some(site.pose),
        };
        let into = |ship: ShipId| {
            let (model, pose) = (ships.model(ship)?, pose_of(ship)?);
            let room = model.rooms.iter().position(|r| r.name == *name)?;
            let air = |p: DVec3| ships.distance_m(pose.point_out(p));
            let (eye, way) = room::view(model, room, air)?;
            Some((pose, eye, way))
        };
        let view = match main {
            None if name == "outside" => return,
            Some(ship) if name == "outside" => {
                pose_of(ship).map(|pose| (pose, BESIDE_IT_M, -BESIDE_IT_M))
            }
            _ => into(id).or_else(|| into(main?)),
        };
        match view {
            Some((pose, eye, way)) => {
                ctx.view.player.mode = PlayerMode::Fly;
                ctx.view.camera.position = WorldPos::body_fixed(pose.point_out(eye));
                ctx.view.face(pose.dir_out(way));
            }
            None => {
                let models = [Some(id), main].into_iter().flatten();
                let rooms: Vec<&str> = (models.filter_map(|ship| ships.model(ship)))
                    .flat_map(|model| model.rooms.iter().map(|r| r.name.as_str()))
                    .collect();
                tracing::error!("no view of {name}; rooms: outside, {}", rooms.join(", "));
            }
        }
    }

    /// The pilot's keys, and what the ship does by itself.
    fn fly(&mut self, ctx: &mut Ctx, id: ShipId, dt_s: f64) {
        // Before it has its place the ship is far up, where the rules would draw the legs in.
        let (Some(state), Some(model), None) =
            (ctx.ships.state(id), ctx.ships.model(id), &self.searching)
        else {
            return;
        };
        if state.waits_for_ground {
            // Just placed: its height is still that of before.
            return;
        }
        let player = Player {
            aboard: ctx.view.aboard() == Some(id),
            seated: ctx.view.seat().is_some_and(|(ship, _)| ship == id),
        };
        let door = ctx.ships.door(id, 0);
        self.too_steep = state.too_steep;
        let hard_m_s = model.physics.handling.hard_landing_m_s;
        let mut seen = see(state, model, ctx.ships.globe(), player, door);
        let way = state.steers_from(ctx.ships.globe());
        self.follow_course(ctx, id, player);
        seen.on_course = ctx.ships.course(id).is_some();
        seen.docking = ctx.ships.docking(id);
        let now = ctx.ships.controls(id).copied().unwrap_or_default();
        let controls = (self.pilot).update(&ctx.view.input, &seen, &now, hard_m_s, dt_s);
        // A script flies by the keys alone, unless it says otherwise.
        let may_steer = self.script_steers || !ctx.shell.automated;
        let steers = self.pilot.steers(&seen) && may_steer;
        ctx.view.steer_by_view(steers, way);
        ctx.view.turn_aim(controls.turn, dt_s);
        self.controls = by_view(controls, ctx.view.aim_dir());
        self.leave_by_hand(ctx, id, player);
        self.seen = Some(seen);
        if self.pilot.shuts_door(&seen) {
            ctx.ships.set_door(id, 0, false);
        }
        ctx.ships.set_drive(id, drive::TURRET, self.pilot.turret());
        if let Some(controls) = ctx.ships.controls_mut(id) {
            *controls = self.controls;
        }
    }

    /// Sends the ship out of its dock once the pilot asks, and tells why it stays after all.
    fn leave_by_hand(&mut self, ctx: &mut Ctx, id: ShipId, player: Player) {
        if self.pilot.leaves_dock() {
            self.leaves_by_hand = match ctx.ships.undock(id) {
                Ok(()) => true,
                Err(_) => {
                    self.pilot.say(courses::IN_THE_WAY);
                    false
                }
            };
            return;
        }
        if !self.leaves_by_hand || ctx.ships.course(id).is_some() {
            self.leaves_by_hand = false;
            return;
        }
        match ctx.ships.docking(id) {
            Some(Docking::Closing) if !player.aboard => {
                ctx.ships.stay_docked(id);
                self.pilot.say(courses::NOBODY_ABOARD);
                self.leaves_by_hand = false;
            }
            Some(Docking::Closing) => {}
            // Somebody stepped in before the doors were shut.
            Some(Docking::Docked) => {
                self.pilot.say(courses::IN_THE_WAY);
                self.leaves_by_hand = false;
            }
            _ => self.leaves_by_hand = false,
        }
    }

    /// Tells the end of a course, and ends one whose ship is about to leave without the player.
    fn follow_course(&mut self, ctx: &mut Ctx, id: ShipId, player: Player) {
        let Some(to) = self.heading_for else { return };
        let state = ctx.ships.course(id);
        let is_left = state.is_some_and(|state| leaves_alone(&state, player));
        if is_left {
            ctx.ships.end_course(id);
        } else if state.is_some() {
            return;
        }
        let over = ctx.ships.course_over(id).unwrap_or(CourseOver::TakenBack);
        tracing::info!("the course to {} is over: {over:?}", to.name());
        self.pilot.say(&if is_left {
            courses::NOBODY_ABOARD.into()
        } else {
            courses::ending(to, over)
        });
        self.heading_for = None;
        self.ended = Some((to, over));
        self.course_shown.end(to, over);
    }

    /// From here on the view steers for a script as it does for a player.
    pub fn view_steers_a_script(&mut self) {
        self.script_steers = true;
    }

    /// Where the ship flies by itself.
    pub fn heading_for(&self) -> Option<Destination> {
        self.heading_for
    }

    pub fn ended(&self) -> Option<(Destination, CourseOver)> {
        self.ended
    }

    /// The message there is now.
    pub fn note(&self) -> Option<&str> {
        self.pilot.note()
    }

    fn places(&self, ships: &Ships) -> Places {
        let state = self.id.and_then(|id| ships.state(id));
        let main_ship = self.id.map(|id| self.main_ship.course(ships, id));
        Places {
            ship_m: state.map_or(DVec3::ZERO, |s| s.pose.position_m),
            valley: self.site.map(|site| site.pose),
            main_ship: main_ship.unwrap_or(Err(NOT_YET)),
        }
    }

    fn choose_course(&mut self, ctx: &mut Ctx, id: ShipId, to: Destination, seen: &Seen) {
        match courses::press(to, self.heading_for, &self.places(ctx.ships), seen) {
            Press::End => ctx.ships.end_course(id),
            Press::Refused(why) => self.pilot.say(&why),
            Press::Go(course) => match ctx.ships.set_course(id, course) {
                Ok(()) => {
                    tracing::info!("a course to {}", to.name());
                    self.heading_for = Some(to);
                    self.pilot
                        .begin_course(matches!(course, Course::Land { .. }));
                    // One that is still held must be pressed again to end the course.
                    ctx.view.release_keys();
                }
                Err(why) => self.pilot.say(&courses::refusal(to, why)),
            },
        }
    }

    /// Where the ship goes by itself and how far it is, for a player away from the seat: there the
    /// prompts begin with it.
    pub fn course_line(&self, ctx: &Ctx) -> Option<String> {
        if self.seen.is_some_and(|s| s.seated) {
            return None;
        }
        let state = ctx.ships.course(self.id?)?;
        Some(courses::line(self.heading_for?, &state))
    }

    /// The ship as the marks over the view show it, for a pilot in the air.
    pub fn flying(&self, ctx: &Ctx) -> Option<Flying> {
        let seen = self.seen.filter(is_flown)?;
        let id = self.id?;
        Some(Flying {
            nose: ctx.ships.pose(id)?.dir_out(DVec3::NEG_Z),
            velocity_m_s: ctx.ships.state(id)?.velocity_m_s,
            height_m: seen.height_m,
            fuel: seen.tank,
        })
    }

    /// The ship as the rules of the pilot last saw it.
    pub fn seen(&self) -> Option<Seen> {
        self.seen
    }

    /// A key pressed in the pilot's seat; `false` for one that means nothing there.
    pub fn press(&mut self, ctx: &mut Ctx, code: KeyCode) -> bool {
        let (Some(id), Some(seen)) = (self.id, self.seen.filter(|s| s.seated)) else {
            return false;
        };
        if let Some(to) = Destination::of(code) {
            self.choose_course(ctx, id, to, &seen);
            return true;
        }
        match self.pilot.press(code, &seen) {
            None => return false,
            Some(None) => {}
            Some(Some(Wish::Lamps)) => self.switch_lamps(ctx, id),
            Some(Some(Wish::Chase)) => ctx.view.toggle_chase(),
            Some(Some(Wish::Right)) => set_upright(ctx, id),
        }
        true
    }

    fn switch_lamps(&mut self, ctx: &mut Ctx, id: ShipId) {
        self.lamps = !self.lamps;
        ctx.ships.set_lamps(id, self.lamps);
    }

    /// The engines' glow and the readings of the instruments.
    fn show_state(&mut self, ctx: &mut Ctx, id: ShipId, dt_s: f64) {
        let (Some(state), Some(model)) = (ctx.ships.state(id), ctx.ships.model(id)) else {
            return;
        };
        // The engines warm by what the ship may use, as the bar shows it.
        let thrust = thrust_shown(&model.physics, state);
        self.heat.step(thrust, dt_s);
        let glows = engine_glows(model, state);
        let up = geometry::radial_up(state.pose.position_m);
        let north = geometry::tangent_axes(up).1;
        let height_m = self.seen.map_or(0.0, |s| s.height_m);
        let round = (ctx.ships.globe())
            .and_then(|globe| path::round(&globe, centre_m(state), state.velocity_m_s));
        let running = self.heading_for.zip(ctx.ships.course(id));
        let aux = Aux {
            fuel_capacity_kg: model.physics.tank.capacity_kg,
            turret_out: self.pilot.turret(),
            door_open: ctx.ships.door(id, 0) > 0.0,
            heat: self.heat.value,
            thrust,
            orbit: round.and_then(|r| r.orbit),
            lowest_point_m: round.map(|r| r.lowest_m),
            course: self.course_shown.reading(running, dt_s),
        };
        let readings = Readings::from(
            state,
            &self.controls,
            up,
            north,
            height_m,
            &aux,
            &mut self.held,
        );
        let up = levers_up(&self.controls, self.pilot.turret() > 0.0, self.lamps);
        self.readings = Some(readings);
        for (piece, glow) in glows {
            ctx.ships.set_glow(id, piece, glow);
        }
        for ((lever, up), n) in self.levers.iter_mut().zip(up).zip(drive::LEVERS) {
            let way = if up { dt_s } else { -dt_s } / LEVER_S;
            *lever = (*lever + way).clamp(0.0, 1.0);
            ctx.ships.set_drive(id, n, *lever);
        }
    }

    /// Draws the instruments; `false` while they show the same as before.
    pub fn panel(&mut self, ctx: &Ctx, egui: &egui::Context) -> bool {
        let radius_m = ctx.ships.globe().map(|globe| globe.radius_m);
        let is_new = if let Some(picture) = ctx.hologram.picture()
            && let Some(radius_m) = radius_m
            && let Some(places) = MapPlaces::of(ctx, self)
        {
            let contents = places.contents();
            self.chart.update(egui, picture, &contents, radius_m)
        } else {
            false
        };
        let Some(readings) = &self.readings else {
            return false;
        };
        if !is_new && Some(readings) == self.shown.as_ref() {
            return false;
        }
        let layer = egui::LayerId::new(egui::Order::Background, egui::Id::unique("instruments"));
        instruments::draw(&egui.layer_painter(layer), readings, &self.chart);
        self.shown = Some(readings.clone());
        true
    }

    /// What the keys do now, the next step first; empty when there is nothing to tell.
    pub fn prompts(&self, ctx: &Ctx) -> Vec<Prompt> {
        if ctx.view.player.mode != PlayerMode::Walk {
            return Vec::new();
        }
        let lines = self.prompts_without_map(ctx);
        let is_held = ctx.hologram.is_held();
        let place = Player {
            aboard: ctx.view.aboard().is_some(),
            seated: ctx.view.seat().is_some(),
        };
        if tells_map(place, is_held, self.knows_map) {
            return with_map(lines, is_held);
        }
        lines
    }

    fn prompts_without_map(&self, ctx: &Ctx) -> Vec<Prompt> {
        let Some(aim) = ctx.ships.aim(ctx.view) else {
            let Some(seen) = self.seen.filter(|s| s.seated) else {
                // How a course ended matters on foot too.
                return Vec::from_iter(self.pilot.note().map(Prompt::words));
            };
            let running = self.id.and_then(|id| ctx.ships.course(id));
            let running = self.heading_for.zip(running);
            let courses = courses::prompts(running, &self.places(ctx.ships), &seen);
            let lines = self.pilot.prompts(&seen, self.too_steep, courses);
            return with_view(lines, &seen, ctx.view.is_chasing());
        };
        let note = self.pilot.note().map(Prompt::words).into_iter();
        note.chain(self.aimed_prompt(ctx, &aim)).collect()
    }

    /// What E does with the spot in view, or why it does nothing.
    fn aimed_prompt(&self, ctx: &Ctx, aim: &Aim) -> Option<Prompt> {
        let text = match aim.what {
            SpotKind::Door(door) if is_open(ctx.ships, aim.ship, door) => "close the door",
            SpotKind::Door(door) => match self.door_refused(aim.ship) {
                Some(why) => return Some(Prompt::words(why)),
                None if !ctx.ships.door_may_open(aim.ship, door) => {
                    let on_course = ctx.ships.course(aim.ship).is_some();
                    return Some(Prompt::words(door_shut(on_course)));
                }
                None => "open the door",
            },
            SpotKind::Seat(_) => "sit down",
            SpotKind::Game(spot::LAMPS) if self.lamps => "turn the lamps off",
            SpotKind::Game(spot::LAMPS) => "turn the lamps on",
            SpotKind::Game(_) => return None,
        };
        Some(Prompt::key("E", text))
    }

    /// The pilot's rules hold for the hauler's door alone.
    fn door_refused(&self, ship: ShipId) -> Option<&'static str> {
        let seen = self.seen.filter(|_| self.id == Some(ship))?;
        door_refused(self.pilot.engines(), &seen)
    }

    /// E: uses what the player looks at, or gets up from the seat.
    pub fn use_aimed(&mut self, ctx: &mut Ctx) {
        // Shutting it is always right.
        let open = self.id.filter(|id| is_open(ctx.ships, *id, 0));
        let allow = |aim: &Aim| {
            !matches!(aim.what, SpotKind::Door(_))
                || open == Some(aim.ship)
                || self.door_refused(aim.ship).is_none()
        };
        let aim = ctx.ships.use_aimed(ctx.view, allow);
        if let Some(Aim {
            ship,
            what: SpotKind::Game(spot::LAMPS),
            ..
        }) = aim
        {
            self.switch_lamps(ctx, ship);
        }
    }
}

/// Why the engine keeps a door shut that the pilot's rules would open. It holds while a ship is
/// drawn in or pushed off too.
fn door_shut(on_course: bool) -> &'static str {
    if on_course {
        "the door stays shut on a course"
    } else {
        "this door opens only on the ground or to a docked ship"
    }
}

/// The doors shut for a course and the player is outside, or over in the main ship: the ship would
/// be gone for good.
fn leaves_alone(state: &CourseState, player: Player) -> bool {
    !player.aboard && matches!(state, CourseState::Waiting { why: Waits::Door })
}

/// Whether the prompts end with the key of the map: always in a seat, among the other keys. On foot
/// it would stand under the crosshair for good, so there only while the map is held, and outside
/// until it has been held once.
fn tells_map(player: Player, is_held: bool, was_held: bool) -> bool {
    player.seated || is_held || !(player.aboard || was_held)
}

/// Where the player is, as far as the ship cares.
#[derive(Debug, Clone, Copy)]
pub struct Player {
    pub aboard: bool,
    pub seated: bool,
}

/// The centre of mass, which the ship's velocity belongs to.
fn centre_m(state: &ShipState) -> DVec3 {
    state.pose.point_out(state.centre_of_mass_m)
}

/// What the pilot's rules see of a ship.
pub fn see(
    state: &ShipState,
    model: &ShipModel,
    globe: Option<Globe>,
    player: Player,
    door: f64,
) -> Seen {
    let up = geometry::radial_up(state.pose.position_m);
    let thrusts = state.thrusters.iter().map(|t| t.thrust);
    Seen {
        aboard: player.aboard,
        seated: player.seated,
        mode: state.mode,
        // Known to the ships alone.
        docking: None,
        door,
        height_m: state.height_m,
        speed_m_s: state.velocity_m_s.length(),
        on_ground: state.hull_on_ground || state.legs.iter().any(|leg| leg.on_ground),
        afloat: state.afloat > 0.0,
        legs_in: state.legs.iter().all(|leg| leg.out <= 0.0),
        thrust: thrusts.fold(0.0, f64::max),
        tilt_rad: state.pose.dir_out(DVec3::Y).angle_between(up),
        fuel_kg: state.fuel_kg,
        tank: state.fuel_kg / model.physics.tank.capacity_kg.max(1.0),
        reserve: model.physics.tank.reserve_thrust > 0.0,
        orbit_here: globe.is_some_and(|globe| path::is_free(&globe, centre_m(state))),
        over_orbit: globe.is_some_and(|globe| {
            path::is_free(&globe, centre_m(state))
                && path::over_round_m_s(&globe, centre_m(state), state.velocity_m_s)
                    .is_some_and(|over| over > OVER_ORBIT_M_S)
        }),
        on_course: state.course.is_some(),
        touchdowns: state.touchdowns,
        touchdown_m_s: state.touchdown_m_s,
    }
}

/// Puts a ship that lies on its side back on its legs, over the same place and a little above the
/// highest ground under a sole, from where it drops onto them.
fn set_upright(ctx: &mut Ctx, id: ShipId) {
    let (Some(state), Some(model), Some(scene)) = (
        ctx.ships.state(id),
        ctx.ships.model(id),
        ctx.scene.as_deref(),
    ) else {
        return;
    };
    let old = &state.pose;
    let up = geometry::radial_up(old.position_m);
    let nose = old.dir_out(DVec3::NEG_Z);
    let ahead = (nose - up * nose.dot(up)).normalize_or(up.any_orthonormal_vector());
    let mut pose = level_pose(old.position_m, ahead);
    pose.position_m +=
        old.point_out(state.centre_of_mass_m) - pose.point_out(state.centre_of_mass_m);
    let clear = model.physics.legs.iter().map(|leg| {
        let sole = leg.hip_m - DVec3::Y * leg.length_m;
        scene.altitude_m(pose.point_out(sole))
    });
    let lowest = clear.reduce(f64::min).unwrap_or(0.0);
    pose.position_m += up * (DROP_M - lowest);
    ctx.ships.place(id, pose);
}

fn is_open(ships: &Ships, ship: ShipId, door: usize) -> bool {
    ships.door(ship, door) >= 0.5
}

/// Which levers of the switch panel are up, in the order of [`drive::LEVERS`].
fn levers_up(controls: &Controls, ball_out: bool, lamps: bool) -> [bool; 7] {
    [
        controls.computer,
        controls.gear_down,
        ball_out,
        // The course screen has one page.
        true,
        // Pump and cooling run with the engines.
        controls.engines,
        controls.engines,
        lamps,
    ]
}

/// The pieces that swing with a thruster and what they glow with, by its thrust.
fn engine_glows(model: &ShipModel, state: &ShipState) -> Vec<(usize, f32)> {
    let engine = |motions: &[(Drive, _)]| {
        motions.iter().find_map(|(drive, _)| match drive {
            Drive::Swing(i) => state.thrusters.get(*i),
            _ => None,
        })
    };
    let pieces = model.pieces.iter().enumerate();
    pieces
        .filter_map(|(i, piece)| Some((i, engine(&piece.motions)?.thrust as f32)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_engine::ship::physics::FlightMode;

    #[test]
    fn the_haulers_engines_keep_only_its_own_door_shut() {
        let (own, other) = (ShipId(3), ShipId(4));
        let mut hauler = Hauler::new(Options::default());
        hauler.id = Some(own);
        // High in the air.
        hauler.seen = Some(Seen {
            aboard: true,
            seated: false,
            mode: FlightMode::Hover,
            docking: None,
            door: 0.0,
            height_m: 300.0,
            speed_m_s: 0.0,
            on_ground: false,
            afloat: false,
            legs_in: true,
            thrust: 0.5,
            tilt_rad: 0.0,
            fuel_kg: 100.0,
            tank: 1.0,
            reserve: false,
            orbit_here: false,
            over_orbit: false,
            on_course: false,
            touchdowns: 0,
            touchdown_m_s: 0.0,
        });
        assert!(hauler.door_refused(own).is_some());
        assert_eq!(hauler.door_refused(other), None);
    }

    #[test]
    fn a_ship_does_not_leave_without_the_player() {
        let player = |aboard| Player {
            aboard,
            seated: false,
        };
        let waits = |why| CourseState::Waiting { why };
        assert!(leaves_alone(&waits(Waits::Door), player(false)));
        assert!(!leaves_alone(&waits(Waits::Door), player(true)));
        // Whoever is in the way may still step in.
        assert!(!leaves_alone(&waits(Waits::SomeoneInTheWay), player(false)));
        assert!(!leaves_alone(&CourseState::Undocking, player(false)));
    }

    fn parse(words: &str) -> anyhow::Result<Options> {
        let mut options = Options::default();
        let mut words = words.split_whitespace().map(String::from);
        while let Some(flag) = words.next() {
            anyhow::ensure!(options.take_flag(&flag, &mut words)?, "unknown {flag}");
        }
        Ok(options)
    }

    #[test]
    fn the_flags_of_the_pictures() {
        let options = parse("--ship-lamps off --aboard crew --sit").unwrap();
        assert!(options.lamps_off && options.sit && !options.at_main_ship);
        assert!(!options.chase && parse("--sit --chase").unwrap().chase);
        assert!(parse("--at-main-ship --aboard cabin").unwrap().at_main_ship);
        assert_eq!(options.aboard.as_deref(), Some("crew"));
        assert!(!parse("--ship-lamps on").unwrap().lamps_off);
        for wrong in ["--ship-lamps", "--ship-lamps dim", "--aboard"] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
    }

    /// One thing on at a time, against the names of the levers in the hauler's sheet.
    #[test]
    fn each_lever_shows_the_switch_on_its_plate() {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let model = vx_engine::ship::load(&hauler_path(&assets)).unwrap();
        let name_of = |n: usize| {
            let moves = |p: &&vx_engine::ship::model::Piece| {
                p.motions.iter().any(|m| m.0 == Drive::Game(n))
            };
            model.pieces.iter().find(moves).unwrap().name.as_str()
        };
        let up = |controls: Controls, ball_out, lamps| -> Vec<&str> {
            let levers = drive::LEVERS.zip(levers_up(&controls, ball_out, lamps));
            levers.filter(|l| l.1).map(|l| name_of(l.0)).collect()
        };
        let off = Controls {
            computer: false,
            gear_down: false,
            engines: false,
            ..Controls::default()
        };
        assert_eq!(up(off, false, false), ["lever page"]);
        let on = |change: fn(&mut Controls)| {
            let mut controls = off;
            change(&mut controls);
            up(controls, false, false)
        };
        assert_eq!(on(|c| c.computer = true), ["lever auto", "lever page"]);
        assert_eq!(on(|c| c.gear_down = true), ["lever gear", "lever page"]);
        assert_eq!(
            on(|c| c.engines = true),
            ["lever page", "lever pump", "lever cool"]
        );
        assert_eq!(up(off, true, false), ["lever ball", "lever page"]);
        assert_eq!(up(off, false, true), ["lever page", "lever lamps"]);
    }

    #[test]
    fn the_four_engines_glow_by_their_thrust() {
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let model = vx_engine::ship::load(&hauler_path(&assets)).unwrap();
        let mut thrusters = vec![Default::default(); model.physics.thrusters.len()];
        let count = model.pieces.len();
        let glows = engine_glows(&model, &state_with(thrusters.clone()));
        assert_eq!(glows.len(), 4);
        assert!(glows.iter().all(|(i, glow)| *i < count && *glow == 0.0));
        for thruster in &mut thrusters[..4] {
            *thruster = vx_engine::ship::physics::ThrusterState {
                thrust: 0.5,
                swing_rad: 0.0,
            };
        }
        let glows = engine_glows(&model, &state_with(thrusters));
        assert!(glows.iter().all(|(_, glow)| *glow == 0.5));
    }

    #[test]
    fn on_foot_the_key_of_the_map_is_told_until_it_was_used() {
        let at = |aboard, seated| Player { aboard, seated };
        let (outside, room, seat) = (at(false, false), at(true, false), at(true, true));
        assert!(tells_map(outside, false, false) && !tells_map(outside, false, true));
        assert!(!tells_map(room, false, false) && !tells_map(room, false, true));
        assert!(tells_map(seat, false, false) && tells_map(seat, false, true));
        // How it is put away is told wherever it is held.
        assert!(
            [outside, room, seat]
                .iter()
                .all(|p| tells_map(*p, true, true))
        );
    }

    fn state_with(thrusters: Vec<vx_engine::ship::physics::ThrusterState>) -> ShipState {
        ShipState {
            pose: level_pose(DVec3::Y * 1.0e4, DVec3::X),
            velocity_m_s: DVec3::ZERO,
            spin_rad_s: DVec3::ZERO,
            felt_m_s2: DVec3::ZERO,
            thrusters,
            legs: Vec::new(),
            fuel_kg: 0.0,
            cargo_kg: 0.0,
            mass_kg: 1.0,
            centre_of_mass_m: DVec3::ZERO,
            mode: vx_engine::ship::physics::FlightMode::Off,
            hull_on_ground: false,
            afloat: 0.0,
            height_m: 0.0,
            asleep: true,
            waits_for_ground: false,
            touchdown_m_s: 0.0,
            touchdowns: 0,
            too_steep: false,
            course: None,
            course_end: None,
        }
    }
}
