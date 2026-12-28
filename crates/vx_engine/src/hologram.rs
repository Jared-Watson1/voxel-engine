//! The planet in the player's hand (D104 to D106): a small globe with marks and lines before the
//! view. What the marks mean is the game's.

mod picture;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::time::Instant;

use glam::{DQuat, DVec2, DVec3, Mat3, Quat, Vec2, Vec3};
use vx_core::{CancelToken, JobSystem, Priority};
use vx_render::{HologramLine, HologramMark, HologramView};
use vx_worldgen::PlanetSampler;

use crate::scene::world::STAGE_HOLOGRAM;
use crate::ship::physics::ShipId;

pub use vx_render::{HologramMap, MarkShape};

/// Of the globe in the picture, and its radius in shares of the picture's height.
/// The foot of its cone of light, 2.15 radii under the middle, just stays in the picture.
const CENTRE: [f32; 2] = [0.5, 0.62];
const RADIUS: f32 = 0.16;
/// The same against the width, for a picture higher than wide.
const RADIUS_OF_WIDTH: f32 = 0.34;
/// How far from its middle marks may lie, in radii. They stay in the picture too.
const REACH: f32 = 1.4;
const OPENS_S: f64 = 0.25;
/// Its size when it begins to open.
const OPENS_AT: f32 = 0.75;
/// It stays behind a view that turns by this much of the picture's height per radian, at most by
/// so much, and comes back within about this time.
const LAG_PER_RAD: f64 = 0.35;
const LAG_MOST: f64 = 0.035;
const LAG_S: f64 = 0.12;
/// A greater turn in one frame is a new view, not one that turned.
const TURN_MOST_RAD: f64 = 0.7;
/// The eye stands east of what the globe faces, and nearer to the equator than to the poles, so
/// that heights show from the side (D106).
const EYE_EAST_RAD: f64 = 0.5;
const EYE_NORTH_RAD: f64 = 0.25;
const EYE_LATITUDE_SHARE: f64 = 0.6;
const EYE_LATITUDE_MOST_RAD: f64 = 0.85;
/// Nearer to a pole than this the longitude of a place says nothing.
const POLE: f64 = 0.05;
/// Of the spring that turns the globe: it is there after about a second.
const TURN_RATE_PER_S: f64 = 5.0;

/// A mark at a place, body fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mark {
    pub at_m: DVec3,
    pub color: [f32; 3],
    /// Half its width as a share of the globe's radius.
    pub size: f32,
    pub shape: MarkShape,
}

/// A line through places, body fixed.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub points_m: Vec<DVec3>,
    pub color: [f32; 3],
    pub dashed: bool,
}

/// How far from the middle a place shows, in radii of the globe (D105): true heights would make
/// the planet tiny.
pub fn squeezed(r_m: f64, radius_m: f64) -> f64 {
    let height_m = (r_m - radius_m).max(0.0);
    if height_m == 0.0 {
        return 1.0;
    }
    1.0 + 0.5 * height_m / (height_m + 0.4 * radius_m)
}

/// Reached through [`Ctx::hologram`](crate::Ctx::hologram).
#[derive(Debug, Default)]
pub struct Hologram {
    held: bool,
    /// 0 away to 1 open, in even steps of time.
    open: f64,
    radius_m: f64,
    picture: Option<HologramMap>,
    making: Option<Making>,
    failed: bool,
    marks: Vec<HologramMark>,
    lines: Vec<ShownLine>,
    turn: Turn,
    lag: Lag,
    /// Width over height of the picture.
    aspect: f32,
}

/// The picture of a new world on its way.
#[derive(Debug)]
struct Making {
    picture: Receiver<HologramMap>,
    cancel: CancelToken,
}

impl Drop for Making {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[derive(Debug)]
struct ShownLine {
    points: Vec<Vec3>,
    color: [f32; 3],
    dashed: bool,
}

impl Hologram {
    /// Holds it up, or puts it away.
    pub fn hold(&mut self, held: bool) {
        self.held = held;
    }

    pub fn is_held(&self) -> bool {
        self.held
    }

    /// What it shows from now on. The globe turns so that the direction `faces` is in view.
    pub fn show(&mut self, marks: Vec<Mark>, lines: Vec<Line>, faces: DVec3) {
        let radius_m = self.radius_m;
        let marks = marks.into_iter().map(|mark| HologramMark {
            at: shown_at(mark.at_m, radius_m),
            color: mark.color,
            size: mark.size,
            shape: mark.shape,
        });
        self.marks = marks.collect();
        let lines = lines.into_iter().map(|line| ShownLine {
            points: (line.points_m.iter())
                .map(|p| shown_at(*p, radius_m))
                .collect(),
            color: line.color,
            dashed: line.dashed,
        });
        self.lines = lines.collect();
        self.turn.face(faces);
    }

    /// Where a place shows in this frame, in shares of the picture from its upper left corner, and
    /// whether the globe hides it. `None` while it is away.
    pub fn on_screen(&self, at_m: DVec3) -> Option<([f32; 2], bool)> {
        let view = self.view(&[])?;
        Some(view.project(shown_at(at_m, self.radius_m), self.aspect))
    }

    /// Radius of the globe on the screen in shares of the picture's height; 0 while it is away.
    pub fn radius_on_screen(&self) -> f32 {
        self.view(&[]).map_or(0.0, |view| view.radius)
    }

    /// The planet's picture, once it is made.
    pub fn picture(&self) -> Option<&HologramMap> {
        self.picture.as_ref()
    }

    /// Whether the picture of this world could not be made. The log says so once.
    pub fn has_failed(&self) -> bool {
        self.failed
    }

    /// Makes the picture of another world, in place of the one it had.
    pub(crate) fn change_worlds(&mut self, sampler: &Arc<PlanetSampler>, jobs: &JobSystem) {
        self.picture = None;
        self.failed = false;
        self.open = 0.0;
        self.radius_m = sampler.radius_m();
        self.marks.clear();
        self.lines.clear();
        let (tx, rx) = channel();
        let cancel = CancelToken::new();
        self.making = Some(Making {
            picture: rx,
            cancel: cancel.clone(),
        });
        let sampler = Arc::clone(sampler);
        let job = move |cancelled: &CancelToken| {
            let begin = Instant::now();
            if let Some(picture) = picture::make(&sampler, picture::SIZE, cancelled) {
                let ms = begin.elapsed().as_secs_f64() * 1.0e3;
                tracing::info!("the hologram's picture made in {ms:.0} ms");
                // Another world may have come meanwhile.
                let _ = tx.send(picture);
            }
        };
        jobs.spawn(STAGE_HOLOGRAM, Priority::streaming(0), cancel, job);
    }

    /// The picture in the frame in which it is ready, for the renderer.
    pub(crate) fn take_new_picture(&mut self) -> Option<&HologramMap> {
        match self.making.as_ref()?.picture.try_recv() {
            Ok(picture) => {
                self.making = None;
                Some(self.picture.insert(picture))
            }
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                tracing::error!("the hologram's picture was not made, there is no map");
                self.making = None;
                self.failed = true;
                None
            }
        }
    }

    /// Once a frame, after the game has said what it shows. `view` is how the view lies, and the
    /// ship that it moves with: the hand turns with the ship.
    pub(crate) fn update(
        &mut self,
        view: DQuat,
        aboard: Option<(ShipId, DQuat)>,
        aspect: f32,
        dt_s: f64,
    ) {
        self.aspect = aspect;
        let in_ship = aboard.map_or(view, |(_, ship)| ship.inverse() * view);
        self.lag.update(in_ship, aboard.map(|(id, _)| id), dt_s);
        let was_away = self.open == 0.0;
        let step = if self.held { dt_s } else { -dt_s } / OPENS_S;
        self.open = if self.picture.is_some() {
            (self.open + step).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if was_away {
            self.turn.jump();
        } else {
            self.turn.update(dt_s);
        }
    }

    /// What [`Hologram::view`] borrows.
    pub(crate) fn lines(&self) -> Vec<HologramLine<'_>> {
        if self.open == 0.0 {
            return Vec::new();
        }
        let lines = self.lines.iter().map(|line| HologramLine {
            points: &line.points,
            color: line.color,
            dashed: line.dashed,
        });
        lines.collect()
    }

    /// The hologram of this frame; `None` while it is away, or in a window without a height or a
    /// width.
    pub(crate) fn view<'a>(&'a self, lines: &'a [HologramLine<'a>]) -> Option<HologramView<'a>> {
        let is_picture = self.aspect.is_finite() && self.aspect > 0.0;
        if self.open == 0.0 || !is_picture {
            return None;
        }
        let open = (self.open * self.open * (3.0 - 2.0 * self.open)) as f32;
        let radius = RADIUS.min(RADIUS_OF_WIDTH * self.aspect);
        let free = 0.5 * self.aspect - REACH * radius;
        let lag = self.lag.off.as_vec2();
        let lag = Vec2::new(lag.x.clamp(-free, free), lag.y);
        Some(HologramView {
            centre: [CENTRE[0] + lag.x / self.aspect, CENTRE[1] - lag.y],
            radius: radius * (OPENS_AT + (1.0 - OPENS_AT) * open),
            rotation: self.turn.rotation(),
            opacity: open,
            marks: &self.marks,
            lines,
        })
    }
}

/// In radii of the planet from its middle, squeezed.
fn shown_at(at_m: DVec3, radius_m: f64) -> Vec3 {
    let r_m = at_m.length();
    (at_m.normalize_or_zero() * squeezed(r_m, radius_m)).as_vec3()
}

/// How a globe lies that shows the direction `faces` (D106), from the planet's axes to x right, y
/// up and z to the eye.
pub fn turned_to(faces: DVec3) -> Quat {
    let mut turn = Turn::default();
    turn.face(faces);
    turn.jump();
    turn.rotation()
}

/// How the globe turns: always north up, by the longitude and the latitude of the eye over it.
/// The way over a pole thus is one round it.
#[derive(Debug, Default)]
struct Turn {
    longitude: Spring,
    latitude: Spring,
}

impl Turn {
    fn face(&mut self, faces: DVec3) {
        let Some(faces) = faces.try_normalize() else {
            return;
        };
        if faces.x.hypot(faces.z) > POLE {
            let longitude = (-faces.z).atan2(faces.x) + EYE_EAST_RAD;
            self.longitude.to = longitude;
            // The shorter way round.
            let turns = (longitude - self.longitude.at) / std::f64::consts::TAU;
            self.longitude.at += turns.round() * std::f64::consts::TAU;
        }
        let latitude = faces.y.clamp(-1.0, 1.0).asin();
        self.latitude.to = (EYE_LATITUDE_SHARE * latitude + EYE_NORTH_RAD)
            .clamp(-EYE_LATITUDE_MOST_RAD, EYE_LATITUDE_MOST_RAD);
    }

    fn jump(&mut self) {
        self.longitude.jump();
        self.latitude.jump();
    }

    fn update(&mut self, dt_s: f64) {
        self.longitude.update(dt_s);
        self.latitude.update(dt_s);
    }

    /// From the planet's axes to x right, y up and z to the eye.
    fn rotation(&self) -> Quat {
        let (sin, cos) = self.longitude.at.sin_cos();
        let (up, level) = self.latitude.at.sin_cos();
        let eye = DVec3::new(level * cos, up, -level * sin);
        let right = DVec3::Y.cross(eye).normalize();
        let axes = [right, eye.cross(right), eye].map(DVec3::as_vec3);
        Quat::from_mat3(&Mat3::from_cols(axes[0], axes[1], axes[2])).inverse()
    }
}

/// Goes to its goal without swinging over it.
#[derive(Debug, Default)]
struct Spring {
    at: f64,
    to: f64,
    per_s: f64,
}

impl Spring {
    fn jump(&mut self) {
        (self.at, self.per_s) = (self.to, 0.0);
    }

    /// The exact step of a critically damped spring, stable for a frame of any length.
    fn update(&mut self, dt_s: f64) {
        let off = self.at - self.to;
        let pull = (self.per_s + TURN_RATE_PER_S * off) * dt_s;
        let left = (-TURN_RATE_PER_S * dt_s).exp();
        self.per_s = (self.per_s - TURN_RATE_PER_S * pull) * left;
        self.at = self.to + (off + pull) * left;
    }
}

/// How far the globe is behind a view that turns.
#[derive(Debug, Default)]
struct Lag {
    /// Right and up, in shares of the picture's height.
    off: DVec2,
    /// The view of the last frame and the ship it was in.
    before: Option<(DQuat, Option<ShipId>)>,
}

impl Lag {
    fn update(&mut self, view: DQuat, ship: Option<ShipId>, dt_s: f64) {
        self.off *= (-dt_s / LAG_S).exp();
        let before = self.before.replace((view, ship));
        if let Some((before, _)) = before.filter(|b| b.1 == ship)
            && before.angle_between(view) < TURN_MOST_RAD
        {
            // Where the old middle of the view is now.
            let old = view.inverse() * (before * DVec3::NEG_Z);
            self.off += old.truncate() * LAG_PER_RAD;
        }
        self.off = self.off.clamp_length_max(LAG_MOST);
    }
}
