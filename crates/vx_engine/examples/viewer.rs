//! Looks at ships while they are made: an asset stands on the ground before the player, who walks
//! round and into it, and is built again whenever its files change.

use std::path::{Path, PathBuf};

use anyhow::Context as _;
use glam::DVec3;
use vx_core::{Pose, WorldPos};
use vx_engine::ship::model::{Drive, ShipModel, SpotKind};
use vx_engine::ship::physics::ShipId;
use vx_engine::ship::{Ships, level_pose};
use vx_engine::{
    Ctx, EngineArgs, Game, Handled, InputEvent, PlanetScene, PlayerMode, SceneDesc, geometry,
};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

/// From the player to the asset's nearest side.
const AWAY_M: f64 = 8.0;
/// The feet's centre over the ground.
const FEET_M: f64 = 0.4;
/// Eye height over a floor.
const EYE_M: f64 = 1.7;
/// Seconds a drive takes from one end to the other.
const DRIVE_S: f64 = 1.0;

#[derive(Default)]
struct Args {
    asset: Option<PathBuf>,
    view: Option<String>,
}

struct Viewer {
    /// The folders to go through and the one shown.
    assets: Vec<PathBuf>,
    shown: usize,
    /// `outside`, or a room by its name.
    view: String,
    ship: Option<ShipId>,
    /// The ship stands on the ground and the player before it.
    placed: bool,
    /// The direction from the first stand to the asset.
    ahead: DVec3,
    stand: DVec3,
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

Without a folder it shows the first of assets/models.

OPTIONS:
    --view <outside|room>   where the picture is taken from (default outside)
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

    fn parse_arg(
        args: &mut Args,
        flag: &str,
        rest: &mut dyn Iterator<Item = String>,
    ) -> anyhow::Result<bool> {
        match flag {
            "--view" => args.view = Some(rest.next().context("--view needs a value")?),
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
            ship: None,
            placed: false,
            ahead: DVec3::ZERO,
            stand: DVec3::ZERO,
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
        if self.ship.is_none() {
            let (eye, ahead) = ctx.view.aim();
            self.stand = eye.m;
            self.ahead = ahead;
            self.show(ctx);
        }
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
        if !self.placed
            && let (Some(scene), Some(model)) = (ctx.scene.as_deref(), ctx.ships.model(id))
        {
            let bounds = Bounds::of(model);
            let pose = bounds.on_ground(scene, self.stand, self.ahead);
            ctx.ships.place(id, pose);
            self.placed = true;
            self.look(ctx, id, pose);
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
            lines.push(dir.display().to_string());
        }
        match (ctx.ships.model(id), ctx.ships.facts(id)) {
            (Some(model), Some(facts)) => {
                let rooms: Vec<&str> = model.rooms.iter().map(|r| r.name.as_str()).collect();
                lines.push(format!("{}: rooms {}", model.name, rooms.join(", ")));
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
        let away = level_pose(
            self.stand + geometry::radial_up(self.stand) * 1.0e3,
            self.ahead,
        );
        let id = ctx.ships.spawn_asset(ctx.jobs, dir, away);
        ctx.ships.set_lamps(id, self.lamps);
        self.ship = Some(id);
        self.placed = false;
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

    /// Puts the player before the asset, or the camera into the room asked for.
    fn look(&mut self, ctx: &mut Ctx, id: ShipId, pose: Pose) {
        let (Some(scene), Some(model)) = (ctx.scene.as_deref(), ctx.ships.model(id)) else {
            return;
        };
        self.note = None;
        let room = model.rooms.iter().find(|r| r.name == self.view);
        if room.is_none() && self.view != "outside" {
            let note = format!("no room is called {}", self.view);
            tracing::error!("{note}");
            self.note = Some(note);
        }
        let Some(room) = room else {
            let bounds = Bounds::of(model);
            // From ahead and starboard, far enough to see the whole.
            let middle = pose.point_out(0.5 * (bounds.low + bounds.high));
            let half = 0.5 * (bounds.high - bounds.low).with_y(0.0).length();
            let from = pose.dir_out(DVec3::new(1.0, 0.0, -0.8).normalize());
            let ground = ground_at(scene, middle + from * (half + AWAY_M));
            let feet = ground + geometry::radial_up(ground) * FEET_M;
            let eye = feet + geometry::radial_up(ground) * (EYE_M - FEET_M);
            ctx.view.place(WorldPos::body_fixed(feet), middle - eye);
            return;
        };
        // From the corner with the most air to the opposite one.
        let height = (room.min_m.y + EYE_M).min(0.5 * (room.min_m.y + room.max_m.y) + 0.5);
        let middle = 0.5 * (room.min_m + room.max_m);
        let inset = (0.5 * (room.max_m - room.min_m)).min(DVec3::splat(0.5));
        let corners = [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(x, z)| {
            let half = 0.5 * (room.max_m - room.min_m) - inset;
            (middle + DVec3::new(x * half.x, 0.0, z * half.z)).with_y(height)
        });
        // The field knows the ship where the step left it, which is where `place` just put it.
        let air = |p: &DVec3| ctx.ships.distance_m(pose.point_out(*p));
        let Some(eye) = corners.into_iter().max_by(|a, b| air(a).total_cmp(&air(b))) else {
            return;
        };
        ctx.view.player.mode = PlayerMode::Fly;
        ctx.view.camera.position = WorldPos::body_fixed(pose.point_out(eye));
        ctx.view
            .face(pose.dir_out(middle.with_y(height - 0.3) - eye));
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

/// The box around a ship at rest, with the soles of its legs as its lowest side.
struct Bounds {
    low: DVec3,
    high: DVec3,
}

impl Bounds {
    fn of(model: &ShipModel) -> Self {
        let hull = &model.hull;
        let size = hull.grid.size.as_dvec3() * hull.voxel_m;
        let (mut low, mut high) = (hull.at_m, hull.at_m + size);
        for part in &model.parts {
            low = low.min(part.at_m);
            high = high.max(part.at_m + part.grid.size.as_dvec3() * part.voxel_m);
        }
        let soles = model.physics.legs.iter().map(|l| l.hip_m.y - l.length_m);
        low.y = soles.reduce(f64::min).unwrap_or(low.y);
        Self { low, high }
    }

    /// The pose in which the ship stands level, broadside [`AWAY_M`] before `stand` and no corner
    /// in the ground.
    fn on_ground(&self, scene: &PlanetScene, stand: DVec3, ahead: DVec3) -> Pose {
        let up = geometry::radial_up(stand);
        let ahead = (ahead - up * ahead.dot(up)).normalize_or(up.any_orthonormal_vector());
        let half = 0.5 * (self.high - self.low);
        let middle = 0.5 * (self.low + self.high).with_y(0.0);
        // The starboard side towards the player.
        let bow = ahead.cross(up);
        let level = level_pose(stand + ahead * (AWAY_M + half.x), bow);
        let origin = level.point_out(-middle);
        let highest = (0..25).map(|i| {
            let share = DVec3::new(f64::from(i % 5), 0.0, f64::from(i / 5)) / 4.0;
            let p = self.low + (self.high - self.low) * share;
            ground_at(scene, origin + level.dir_out(p.with_y(0.0))).length()
        });
        let radius = highest.fold(0.0, f64::max) - self.low.y;
        level_pose(geometry::radial_up(origin) * radius, bow)
    }
}

/// The ground straight under or over `p`.
fn ground_at(scene: &PlanetScene, p: DVec3) -> DVec3 {
    let up = geometry::radial_up(p);
    let from = WorldPos::body_fixed(p + up * 100.0);
    scene
        .raycast(from, -up, 400.0)
        .unwrap_or_else(|| up * (scene.planet().radius_m() + scene.sampler().height_m(up)))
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
