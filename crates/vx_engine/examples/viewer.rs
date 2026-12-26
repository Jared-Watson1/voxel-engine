//! Looks at ships while they are made: an asset stands on the ground before the player, who walks
//! round and into it, and is built again whenever its files change.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use anyhow::Context as _;
use glam::DVec3;
use vx_core::{CancelToken, Priority, WorldPos};
use vx_engine::ship::model::{Drive, SpotKind};
use vx_engine::ship::physics::ShipId;
use vx_engine::ship::site::{Bounds, EYE_M, Lens, Search, Site, on_its_legs};
use vx_engine::ship::{Ships, level_pose, room};
use vx_engine::{
    Ctx, EngineArgs, Game, Handled, InputEvent, PlayerMode, STAGE_GAME, SceneDesc, geometry,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

/// The feet's centre over the ground.
const FEET_M: f64 = 0.4;
/// Seconds a drive takes from one end to the other.
const DRIVE_S: f64 = 1.0;

#[derive(Default)]
struct Args {
    asset: Option<PathBuf>,
    view: Option<String>,
    look: Option<[DVec3; 2]>,
    open: bool,
}

struct Viewer {
    /// The folders to go through and the one shown.
    assets: Vec<PathBuf>,
    shown: usize,
    /// `outside`, or a room by its name.
    view: String,
    ship: Option<ShipId>,
    /// The eye and what it looks at in ship space, before `view`.
    look: Option<[DVec3; 2]>,
    /// Every door opens before the picture.
    open: bool,
    /// The search for a place for it.
    searching: Option<Receiver<Site>>,
    /// The ship stands on the ground and the player before it.
    placed: bool,
    /// Around where to look for a place.
    start: DVec3,
    lamps: bool,
    drive: usize,
    /// Share and target of the drive that runs.
    share: f64,
    target: f64,
    /// Why the view asked for is not shown.
    note: Option<String>,
}

impl Game for Viewer {
    type Args = Args;
    const TITLE: &'static str = "Ship viewer";
    const USAGE: &'static str = "\
viewer: look at a ship asset on the ground, from outside and from within

USAGE: viewer [OPTIONS] [ASSET FOLDER]

Without a folder it shows the first of assets/models. The asset stands on the nearest flat, dry and
open ground, with the sun on the side that shows.

OPTIONS:
    --view <outside|room>   where the picture is taken from (default outside); the room of an
                            asset without a sheet is called inside
    --look <x,y,z,x,y,z>    the picture from the first place to the second, in metres of ship space
                            (x starboard, y up, z astern), in place of --view
    --open                  with every door open
    --screenshot <path>     save a PNG once the asset is built, exit
    --time-of-day <f>       local solar time, fraction of a day (0.25 sunrise)
    --seed <n>              another planet (default 7)
    --quality <preset>      low, medium, high or ultra
    --size <WxH>            window size in physical pixels (default 1920x1080)
    --no-overlay            hide the debug overlay of an automated run
    -h, --help              print this help
The other options of the engine work too; `vx_game --help` lists them.

CONTROLS: a left click uses what the view points at (a door, a seat), hold the right mouse button
to look, WASD walks, Shift sprints, Space jumps, V flies. E uses as well and gets up from a seat.
1 day, 2 dusk, 3 night, L lamps, O every door, G the next drive, R runs it, N the next asset, Esc
quits.";
    const CONTROLS: &'static str =
        "E use, RMB look, V fly, 1 2 3 time, L lamps, O doors, G drive, R run it, N next";

    /// The pictures are for judging the look players get.
    const AUTO_EXPOSURE: bool = true;

    fn parse_arg(
        args: &mut Args,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        match flag {
            "--view" => args.view = Some(rest.next().context("--view needs a value")?),
            "--open" => args.open = true,
            "--look" => {
                let text = rest.next().context("--look needs a value")?;
                let numbers: Result<Vec<f64>, _> = text.split(',').map(str::parse).collect();
                let &[a, b, c, x, y, z] = numbers.context("--look needs numbers")?.as_slice()
                else {
                    anyhow::bail!("--look needs six numbers");
                };
                args.look = Some([DVec3::new(a, b, c), DVec3::new(x, y, z)]);
            }
            _ if flag.starts_with('-') || args.asset.is_some() => return Ok(false),
            _ => {
                let dir = PathBuf::from(flag);
                anyhow::ensure!(dir.is_dir(), "{} is no folder", dir.display());
                args.asset = Some(dir);
            }
        }
        Ok(true)
    }

    fn scene(_: &EngineArgs, _: &Args) -> SceneDesc {
        SceneDesc {
            seed: Some(7),
            radius_km: Some(10.0),
            lod_levels: Some(8),
        }
    }

    fn init(ctx: &mut Ctx, args: Args) -> Self {
        let mut assets = folders(&ctx.args.assets_dir.join("models"));
        let mut shown = 0;
        if let Some(dir) = args.asset {
            let same = |a: &PathBuf| a.canonicalize().ok() == dir.canonicalize().ok();
            shown = assets.iter().position(same).unwrap_or_else(|| {
                assets.insert(0, dir);
                0
            });
        }
        Self {
            assets,
            shown,
            view: args.view.unwrap_or_else(|| "outside".into()),
            look: args.look,
            open: args.open,
            ship: None,
            searching: None,
            placed: false,
            start: DVec3::ZERO,
            lamps: true,
            drive: 0,
            share: 0.0,
            target: 0.0,
            note: None,
        }
    }

    fn scene_ready(&mut self, ctx: &mut Ctx) {
        // A rebuilt world may have other ground.
        self.placed = false;
        self.searching = None;
        if self.ship.is_none() {
            self.start = ctx.view.aim().0.m;
            self.show(ctx);
        }
        ctx.shell.not_yet = self.ship.is_some();
    }

    fn input(&mut self, ctx: &mut Ctx, event: &InputEvent) -> Handled {
        match *event {
            InputEvent::Click {
                button: MouseButton::Left,
                pressed: true,
            } => use_aimed(ctx),
            InputEvent::Key {
                code,
                pressed: true,
                repeat: false,
            } => return self.key(ctx, code),
            _ => return Handled::No,
        }
        Handled::Yes
    }

    fn update(&mut self, ctx: &mut Ctx, dt_s: f64) {
        let Some(id) = self.ship else { return };
        if self.placed || ctx.ships.error(id).is_some() {
            // From the frame after the one that moved the view, which has asked for its chunks.
            let doors = ctx.ships.model(id).map_or(0, |m| m.doors.len());
            let opens = self.open && (0..doors).any(|door| ctx.ships.door(id, door) < 1.0);
            ctx.shell.not_yet = opens && ctx.ships.error(id).is_none();
        }
        if !self.placed {
            self.find_a_place(ctx, id);
        }
        if self.share != self.target
            && let Some(drive) = self.drives(ctx.ships).get(self.drive)
        {
            let by = dt_s / DRIVE_S;
            self.share += (self.target - self.share).clamp(-by, by);
            ctx.ships.hold_drive(id, *drive, Some(self.share));
        }
    }

    fn ui(&mut self, ctx: &Ctx, egui: &egui::Context) {
        let Some(id) = self.ship else { return };
        let mut lines = Vec::new();
        if let Some(dir) = self.assets.get(self.shown) {
            let name = dir.file_name().unwrap_or(dir.as_os_str());
            lines.push(name.to_string_lossy().into_owned());
        }
        match (ctx.ships.model(id), ctx.ships.facts(id)) {
            (Some(model), Some(facts)) => {
                let rooms: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
                lines.push(format!("rooms: {}", rooms.join(", ")));
                lines.push(format!(
                    "{} faces, {} texels, {:.1} MB, built in {:.0} ms",
                    facts.faces,
                    facts.texels,
                    facts.bytes as f64 / 1.0e6,
                    facts.build_ms
                ));
            }
            _ => lines.push("building".into()),
        }
        let drives = self.drives(ctx.ships);
        if let Some(drive) = drives.get(self.drive) {
            lines.push(format!(
                "drive {} of {}: {drive:?} at {:.2}",
                self.drive + 1,
                drives.len(),
                self.share
            ));
        }
        if let Some(aim) = ctx.ships.aim(ctx.view) {
            lines.push(format!("E: {:?}, {:.1} m", aim.what, aim.distance_m));
        }
        let trouble = ctx.ships.error(id).or(self.note.as_deref());
        egui::Area::new(egui::Id::unique("asset"))
            .anchor(egui::Align2::LEFT_BOTTOM, [16.0, -16.0])
            .show(egui, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    for line in lines {
                        ui.add(egui::Label::new(line).extend());
                    }
                    if let Some(trouble) = trouble {
                        ui.colored_label(egui::Color32::LIGHT_RED, trouble);
                    }
                });
            });
    }
}

impl Viewer {
    /// Puts the shown asset in the place of the last one.
    fn show(&mut self, ctx: &mut Ctx) {
        if let Some(old) = self.ship.take() {
            ctx.ships.remove(old);
        }
        let Some(dir) = self.assets.get(self.shown) else {
            tracing::error!("no asset: name a folder, or put one into assets/models");
            return;
        };
        // Out of the way until its size is known.
        let up = geometry::radial_up(self.start);
        let away = level_pose(self.start + up * 1.0e3, up.any_orthonormal_vector());
        let id = ctx.ships.spawn_asset(ctx.jobs, dir, away);
        ctx.ships.set_lamps(id, self.lamps);
        self.ship = Some(id);
        self.placed = false;
        self.searching = None;
        self.drive = 0;
        self.share = 0.0;
        self.target = 0.0;
    }

    fn key(&mut self, ctx: &mut Ctx, code: KeyCode) -> Handled {
        let time = match code {
            KeyCode::Digit1 => Some(0.4),
            KeyCode::Digit2 => Some(0.76),
            KeyCode::Digit3 => Some(0.0),
            _ => None,
        };
        if let Some(time) = time {
            if let Some(scene) = ctx.scene.as_deref_mut() {
                let eye = ctx.view.camera.position.m;
                scene.sky_mut().set_local_time(eye, time);
            }
            return Handled::Yes;
        }
        match (code, self.ship) {
            (KeyCode::Escape, _) => ctx.shell.quit = true,
            (KeyCode::KeyV, _) => ctx.view.toggle_mode(),
            (KeyCode::KeyE, _) if ctx.view.player.mode == PlayerMode::Walk => use_aimed(ctx),
            (KeyCode::KeyN, _) if !self.assets.is_empty() => {
                self.shown = (self.shown + 1) % self.assets.len();
                self.show(ctx);
            }
            (KeyCode::KeyL, Some(id)) => {
                self.lamps = !self.lamps;
                ctx.ships.set_lamps(id, self.lamps);
            }
            (KeyCode::KeyO, Some(id)) => {
                let doors = ctx.ships.model(id).map_or(0, |m| m.doors.len());
                let open = (0..doors).all(|door| ctx.ships.door(id, door) == 0.0);
                for door in 0..doors {
                    ctx.ships.set_door(id, door, open);
                }
            }
            (KeyCode::KeyG, Some(id)) => {
                let drives = self.drives(ctx.ships);
                if let Some(drive) = drives.get(self.drive) {
                    ctx.ships.hold_drive(id, *drive, None);
                    self.drive = (self.drive + 1) % drives.len();
                }
                self.share = 0.0;
                self.target = 0.0;
            }
            (KeyCode::KeyR, Some(_)) => self.target = 1.0 - self.target,
            _ => return Handled::No,
        }
        Handled::Yes
    }

    /// The drives that move something, but for the doors, which open by themselves.
    fn drives(&self, ships: &Ships) -> Vec<Drive> {
        let mut drives = Vec::new();
        let model = self.ship.and_then(|id| ships.model(id));
        for piece in model.iter().flat_map(|m| &m.pieces) {
            for (drive, _) in &piece.motions {
                if !matches!(drive, Drive::Door(_)) && !drives.contains(drive) {
                    drives.push(*drive);
                }
            }
        }
        drives
    }

    /// Looks for flat ground once the size of the asset is known, in a job, and moves there.
    fn find_a_place(&mut self, ctx: &mut Ctx, id: ShipId) {
        let (Some(scene), Some(model)) = (ctx.scene.as_deref_mut(), ctx.ships.model(id)) else {
            return;
        };
        let Some(searching) = &self.searching else {
            let Some(flora) = scene.flora().map(Arc::clone) else {
                return;
            };
            let sampler = Arc::clone(scene.sampler());
            let sun = scene.sky().sun_direction();
            let model = model.clone();
            let projection = ctx.view.camera.projection();
            let half_height = f64::from(projection.fov_y_rad * 0.5).tan();
            let lens = Lens {
                half_width: half_height * f64::from(projection.aspect),
                half_height,
            };
            let start = self.start;
            let (tx, rx) = channel();
            let job = move |_: &CancelToken| {
                let land = (&*sampler, &*flora);
                let search = Search {
                    land: &land,
                    bounds: Bounds::of(&model),
                    sun,
                    lens,
                    reach_m: 2_500.0,
                    spacing_m: 20.0,
                };
                let mut site = search.run(start);
                site.pose = on_its_legs(&land, &model, site.pose);
                // Nobody waits any more after a change of the asset.
                let _ = tx.send(site);
            };
            ctx.jobs
                .spawn(STAGE_GAME, Priority::streaming(0), CancelToken::new(), job);
            self.searching = Some(rx);
            return;
        };
        let site = match searching.try_recv() {
            Ok(site) => site,
            Err(TryRecvError::Empty) => return,
            Err(TryRecvError::Disconnected) => {
                self.searching = None;
                self.placed = true;
                self.note = Some("the search for a place failed, see the log".into());
                return;
            }
        };
        self.searching = None;
        self.placed = true;
        tracing::info!(
            "the asset stands {:.0} m from the start: slope {:.1} degrees, {:.2} m of fall, {}",
            site.middle_m.distance(self.start),
            site.slope_deg,
            site.fall_m,
            if site.open { "open" } else { "not open" }
        );
        // The hour of the start, which the sun was taken for.
        let hour = scene.sky().local_time(self.start);
        scene.sky_mut().set_local_time(site.middle_m, hour);
        ctx.ships.place(id, site.pose);
        if self.open {
            for door in 0..ctx.ships.model(id).map_or(0, |m| m.doors.len()) {
                ctx.ships.set_door(id, door, true);
            }
        }
        self.look(ctx, id, &site);
    }

    /// Puts the player before the asset, or the camera into the room asked for.
    fn look(&mut self, ctx: &mut Ctx, id: ShipId, site: &Site) {
        let Some(model) = ctx.ships.model(id) else {
            return;
        };
        self.note = None;
        if let Some([eye, at]) = self.look {
            ctx.view.player.mode = PlayerMode::Fly;
            ctx.view.camera.position = WorldPos::body_fixed(site.pose.point_out(eye));
            ctx.view.face(site.pose.dir_out(at - eye));
            return;
        }
        if self.view != "outside" {
            // The field knows the ship where `place` has just put it.
            let air = |p: DVec3| ctx.ships.distance_m(site.pose.point_out(p));
            let room = model.rooms.iter().position(|r| r.name == self.view);
            if let Some((eye, way)) = room.and_then(|room| room::view(model, room, air)) {
                ctx.view.player.mode = PlayerMode::Fly;
                ctx.view.camera.position = WorldPos::body_fixed(site.pose.point_out(eye));
                ctx.view.face(site.pose.dir_out(way));
                return;
            }
            let rooms: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
            let note = format!("no view of {}; rooms: {}", self.view, rooms.join(", "));
            tracing::error!("{note}");
            self.note = Some(note);
        }
        let up = geometry::radial_up(site.stand_m);
        let feet = WorldPos::body_fixed(site.stand_m + up * FEET_M);
        ctx.view
            .place(feet, site.middle_m - site.stand_m - up * EYE_M);
    }
}

/// Uses the spot in view, or gets up from the seat.
fn use_aimed(ctx: &mut Ctx) {
    match ctx.ships.aim(ctx.view) {
        Some(aim) => match aim.what {
            SpotKind::Door(door) => {
                let open = ctx.ships.door(aim.ship, door) < 0.5;
                ctx.ships.set_door(aim.ship, door, open);
            }
            SpotKind::Seat(seat) => ctx.view.sit(ctx.ships, aim.ship, seat),
            _ => {}
        },
        None => ctx.view.stand_up(ctx.ships),
    }
}

/// The folders in `dir`, by name.
fn folders(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut found: Vec<PathBuf> = entries.map(|e| e.path()).filter(|p| p.is_dir()).collect();
    found.sort();
    found
}

fn main() -> anyhow::Result<()> {
    vx_engine::run::<Viewer>()
}
