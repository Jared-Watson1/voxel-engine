//! The hauler in the world: where it stands at the start, what E does near it, and what its
//! screens and engines show.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use anyhow::Context as _;
use glam::DVec3;
use vx_core::{CancelToken, Pose, Priority, WorldPos};
use vx_engine::ship::model::{Drive, SpotKind};
use vx_engine::ship::physics::{Controls, ShipId, ShipState};
use vx_engine::ship::site::{Bounds, Lens, Search, Viewer, on_its_legs};
use vx_engine::ship::{Ships, level_pose, room};
use vx_engine::{Ctx, PlayerMode, STAGE_GAME, geometry};

use crate::ships::instruments::{self, Aux, HeadingHold, HeatEase, Readings, mean_thrust};
use crate::ships::{drive, hauler_path, spot};

/// How far from the start the hauler may stand.
const REACH_M: f64 = 160.0;
/// Between the places tried.
const SPACING_M: f64 = 8.0;
/// Its middle stays this far from the start, so that all of it is in the first view.
const OFF_M: f64 = 32.0;
/// The pilot seat.
const SEAT: usize = 0;

/// `--aboard` and what goes with it, for pictures.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Options {
    pub lamps_off: bool,
    /// `outside` looks at the ship from the start, else the name of a room.
    pub aboard: Option<String>,
    pub sit: bool,
}

impl Options {
    /// Takes a flag of the ship, and its value from `rest`; `Ok(false)` for one that is not its.
    pub fn take_flag(
        &mut self,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        match flag {
            "--aboard" => self.aboard = Some(rest.next().context("--aboard needs a room")?),
            "--sit" => self.sit = true,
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
    searching: Option<Receiver<Pose>>,
    placed: bool,
    lamps: bool,
    pub controls: Controls,
    /// The ball turret, 0 drawn in.
    turret: f64,
    heat: HeatEase,
    heading: HeadingHold,
    readings: Option<Readings>,
    /// What the screens show, so that equal readings are not drawn twice.
    shown: Option<Readings>,
}

impl Hauler {
    pub fn new(options: Options) -> Self {
        Self {
            lamps: !options.lamps_off,
            options,
            id: None,
            searching: None,
            placed: false,
            controls: Controls::default(),
            turret: 0.0,
            heat: HeatEase::default(),
            heading: HeadingHold::default(),
            readings: None,
            shown: None,
        }
    }

    /// Where the hauler stands, once it has a place.
    pub fn place_m(&self, ships: &Ships) -> Option<DVec3> {
        let pose = ships.pose(self.id.filter(|_| self.placed)?)?;
        Some(pose.position_m)
    }

    /// The first world gets the hauler; a rebuilt one keeps it where it is.
    pub fn scene_ready(&mut self, ctx: &mut Ctx) {
        if self.id.is_some() || ctx.args.no_ships {
            return;
        }
        let eye = ctx.view.camera.position.m;
        let up = geometry::radial_up(eye);
        // Out of sight until it is built and has its place.
        let away = level_pose(eye + up * 2.0e3, up.any_orthonormal_vector());
        let id = ctx
            .ships
            .spawn_asset(ctx.jobs, &hauler_path(&ctx.args.assets_dir), away);
        ctx.ships.set_lamps(id, self.lamps);
        ctx.ships.set_drive(id, drive::TURRET, self.turret);
        self.id = Some(id);
        ctx.shell.not_yet = true;
    }

    /// `true` in the frame in which the hauler gets its place.
    pub fn update(&mut self, ctx: &mut Ctx, dt_s: f64) -> bool {
        let Some(id) = self.id else { return false };
        if self.placed || ctx.ships.error(id).is_some() {
            // From the frame after the one that moved the view, which has asked for its chunks.
            ctx.shell.not_yet = false;
        }
        let placed = !self.placed && self.find_a_place(ctx, id);
        self.show_state(ctx, id, dt_s);
        placed
    }

    /// Looks for a place near the start in a job, once the ship is built, and moves it there.
    fn find_a_place(&mut self, ctx: &mut Ctx, id: ShipId) -> bool {
        let (Some(scene), Some(model)) = (ctx.scene.as_deref(), ctx.ships.model(id)) else {
            return false;
        };
        let Some(searching) = &self.searching else {
            let Some(flora) = scene.flora().map(Arc::clone) else {
                return false;
            };
            let sampler = Arc::clone(scene.sampler());
            let model = model.clone();
            let projection = ctx.view.camera.projection();
            let half_height = f64::from(projection.fov_y_rad * 0.5).tan();
            let lens = Lens {
                half_width: half_height * f64::from(projection.aspect),
                half_height,
            };
            let (start, ahead) = (ctx.view.camera.position.m, ctx.view.camera.forward());
            let (tx, rx) = channel();
            let job = move |_: &CancelToken| {
                let land = (&*sampler, &*flora);
                let search = Search {
                    land: &land,
                    bounds: Bounds::of(&model),
                    viewer: Viewer::AtStart {
                        ahead,
                        off_m: OFF_M,
                    },
                    lens,
                    reach_m: REACH_M,
                    spacing_m: SPACING_M,
                };
                let site = search.run(start);
                tracing::info!(
                    "the hauler stands {:.0} m from the start: slope {:.1} degrees, {}",
                    site.middle_m.distance(site.stand_m),
                    site.slope_deg,
                    if site.open { "open" } else { "not open" }
                );
                // The game may have ended meanwhile.
                let _ = tx.send(on_its_legs(&land, &model, site.pose));
            };
            ctx.jobs
                .spawn(STAGE_GAME, Priority::streaming(0), CancelToken::new(), job);
            self.searching = Some(rx);
            return false;
        };
        let pose = match searching.try_recv() {
            Ok(pose) => pose,
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => {
                tracing::error!("the search for a place for the hauler failed");
                self.searching = None;
                self.placed = true;
                return false;
            }
        };
        self.searching = None;
        self.placed = true;
        ctx.ships.place(id, pose);
        self.look(ctx, id, pose);
        true
    }

    /// The view that `--aboard` and `--sit` ask for.
    fn look(&self, ctx: &mut Ctx, id: ShipId, pose: Pose) {
        if self.options.sit {
            ctx.view.sit(ctx.ships, id, SEAT);
            return;
        }
        let (Some(name), Some(model)) = (&self.options.aboard, ctx.ships.model(id)) else {
            return;
        };
        if name == "outside" {
            let middle = pose.point_out(0.5 * (Bounds::of(model).low + Bounds::of(model).high));
            ctx.view.face(middle - ctx.view.camera.position.m);
            return;
        }
        let air = |p: DVec3| ctx.ships.distance_m(pose.point_out(p));
        let index = model.rooms.iter().position(|r| r.name == *name);
        match index.and_then(|room| room::view(model, room, air)) {
            Some((eye, way)) => {
                ctx.view.player.mode = PlayerMode::Fly;
                ctx.view.camera.position = WorldPos::body_fixed(pose.point_out(eye));
                ctx.view.face(pose.dir_out(way));
            }
            None => {
                let rooms: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
                tracing::error!("no view of {name}; rooms: outside, {}", rooms.join(", "));
            }
        }
    }

    /// The engines' glow and the readings of the instruments.
    fn show_state(&mut self, ctx: &mut Ctx, id: ShipId, dt_s: f64) {
        let (Some(state), Some(model)) = (ctx.ships.state(id), ctx.ships.model(id)) else {
            return;
        };
        self.heat.step(mean_thrust(state), dt_s);
        let glows = engine_glows(model, state);
        let up = geometry::radial_up(state.pose.position_m);
        let north = geometry::tangent_axes(up).1;
        let height_m = ctx.scene.as_deref().map_or(0.0, |scene| {
            scene.altitude_m(state.pose.point_out(state.centre_of_mass_m))
        });
        let aux = Aux {
            fuel_capacity_kg: model.physics.tank.capacity_kg,
            turret_out: self.turret,
            door_open: ctx.ships.door(id, 0) > 0.0,
            heat: self.heat.value,
        };
        let readings = Readings::from(
            state,
            &self.controls,
            up,
            north,
            height_m,
            &aux,
            &mut self.heading,
        );
        self.readings = Some(readings);
        for (piece, glow) in glows {
            ctx.ships.set_glow(id, piece, glow);
        }
    }

    /// Draws the instruments; `false` while they show the same as before.
    pub fn panel(&mut self, egui: &egui::Context) -> bool {
        let Some(readings) = self
            .readings
            .as_ref()
            .filter(|r| Some(*r) != self.shown.as_ref())
        else {
            return false;
        };
        let layer = egui::LayerId::new(egui::Order::Background, egui::Id::unique("instruments"));
        instruments::draw(&egui.layer_painter(layer), readings);
        self.shown = Some(readings.clone());
        true
    }

    /// What E does now, as the prompt says it; `None` when it does nothing.
    pub fn prompt(&self, ctx: &Ctx) -> Option<&'static str> {
        if ctx.view.player.mode != PlayerMode::Walk {
            return None;
        }
        match ctx.ships.aim(ctx.view) {
            Some(aim) => Some(match aim.what {
                SpotKind::Door(door) if is_open(ctx.ships, aim.ship, door) => "close the door",
                SpotKind::Door(_) => "open the door",
                SpotKind::Seat(_) => "sit down",
                SpotKind::Game(spot::LAMPS) if self.lamps => "turn the lamps off",
                SpotKind::Game(spot::LAMPS) => "turn the lamps on",
                SpotKind::Game(_) => return None,
            }),
            None => ctx.view.seat().map(|_| "stand up"),
        }
    }

    /// E: uses what the player looks at, or gets up from the seat.
    pub fn use_aimed(&mut self, ctx: &mut Ctx) {
        let Some(aim) = ctx.ships.aim(ctx.view) else {
            ctx.view.stand_up(ctx.ships);
            return;
        };
        match aim.what {
            SpotKind::Door(door) => {
                let open = !is_open(ctx.ships, aim.ship, door);
                ctx.ships.set_door(aim.ship, door, open);
            }
            SpotKind::Seat(seat) => ctx.view.sit(ctx.ships, aim.ship, seat),
            SpotKind::Game(spot::LAMPS) => {
                self.lamps = !self.lamps;
                ctx.ships.set_lamps(aim.ship, self.lamps);
            }
            SpotKind::Game(_) => {}
        }
    }
}

fn is_open(ships: &Ships, ship: ShipId, door: usize) -> bool {
    ships.door(ship, door) >= 0.5
}

/// The pieces that swing with a thruster and what they glow with, by its thrust.
fn engine_glows(model: &vx_engine::ship::model::ShipModel, state: &ShipState) -> Vec<(usize, f32)> {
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
        assert!(options.lamps_off && options.sit);
        assert_eq!(options.aboard.as_deref(), Some("crew"));
        assert!(!parse("--ship-lamps on").unwrap().lamps_off);
        for wrong in ["--ship-lamps", "--ship-lamps dim", "--aboard"] {
            assert!(parse(wrong).is_err(), "{wrong}");
        }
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
            asleep: true,
            waits_for_ground: false,
            touchdown_m_s: 0.0,
            touchdowns: 0,
        }
    }
}
