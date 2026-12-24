//! The glacial recipe (D68, absorbing D62): a valley a glacier of the last cold stage reshaped,
//! with its cirques, horn, hanging side valleys, moraines and, where it reached the sea, a fjord.
//!
//! Process: where the ground stood above the equilibrium line of a colder stage, snow
//! accumulated in the heads of the stream valleys and flowed down them as ice. Ice erodes the
//! whole wetted perimeter, so a V shaped stream valley widens and deepens into a U shaped trough
//! with a flat sediment floor and steep walls; the valley head is quarried back into a cirque,
//! an armchair hollow whose floor is overdeepened behind a rock lip and holds a tarn; cirques
//! cut back on three sides of a summit leave a horn between them and knife edged aretes along
//! their shared walls. Side glaciers cut less deeply than the trunk, so their valleys hang above
//! the trunk floor at its walls and their streams fall into it. Lateral and terminal moraines
//! mark the ice margins. A trough that reached the sea was cut below the sea level, and the sea
//! drowned it as a fjord behind a shallower sill.
//!
//! The recipe reads the post hydrology atlas: a valley head is glaciated when its present annual
//! mean temperature less the cooling of the last glacial maximum lies below the annual mean
//! temperature at the equilibrium line; the trunk follows the steepest descent from the head
//! (the drainage the trough reshapes) down to the glacier's terminus, the sea or a lake. The
//! form is a pure function of the landmark's values; the near term carves the ground down to the
//! trough and cirque surfaces (it never raises it except for moraines and the horn's summit), so
//! the land between the cirques stays as the ridges and the horn.
//!
//! Calibration, with sources:
//! - Trough cross section `z = a y^b` with `b` near 2 for mature troughs, 1.5 to 2.5 in Europe
//!   and North America, wider spread in Antarctica (Graf 1970, "The geomorphology of the glacial
//!   valley cross section", Arctic and Alpine Research 2; Hirano and Aniya 1988, Earth Surface
//!   Processes and Landforms 13; Aniya and Welch 1981, Victoria Valley). The recipe draws `b`
//!   from 1.5, 2 and 2.5 and adds a flat floor of sediment fill.
//! - Cirques: lengths of a few hundred metres to about 2 km, height ranges a third to a half of
//!   their length, size positively skewed (Evans and Cox 2017, "Comparability of cirque size and
//!   shape measures between regions and between researchers", Zeitschrift fuer Geomorphologie
//!   61 suppl. 2; Barr and Spagnolo 2015, Earth-Science Reviews 151). Radii 400 to 1,200 m here.
//! - Equilibrium line: in the Alps about 700 m above the 0 C annual mean isotherm (Ohmura,
//!   Kasser and Funk 1992, "Climate at the equilibrium line of glaciers", Journal of Glaciology
//!   38), about -4.5 C at the 6.5 K/km lapse rate. Cooling at the last glacial maximum about 6 C
//!   globally (Tierney et al. 2020, Nature 584), more at high latitudes.
//! - Trough sizes: Yosemite Valley about 1.5 km wide and 900 m deep, Lauterbrunnen about 1 km
//!   wide with 300 to 500 m walls, Sognefjord about 1,300 m deep behind a sill near 100 m
//!   (general geomorphology, not checked against a primary source in this session).
//! - Wall steepness: at most 1.3 times [`PlanetParams::max_stable_slope`] at the shoulder
//!   (bedrock stands steeper than its talus), so heavy worlds get gentler, wider troughs.
//!
//! Stage: post hydrology, so the trunk follows the drainage. The rivers' levels through the
//! trough follow the lowered floor (the stage moves river points by what it wrote at their
//! vertices). Hanging valleys: [`Glacial::hanging_lips`] lists each lip (where a side valley's
//! floor meets the trunk wall and the drop below it), the hook for the falls recipe (R3) and the
//! river carve to place a waterfall; this recipe does not route water over the lips.
//!
//! [`LandmarkParams::values`] layout (local metres east and north of the landmark's centre):
//! 0 and 1 the head (the cirque and tarn centre, an atlas node), 2 and 3 the trunk at one third
//! of its length, 4 and 5 at two thirds, 6 and 7 the mouth; 8 the cirque floor and tarn level
//! (m above the sea level); 9 the floor at the mouth (below 0 for a fjord); 10 the trough's half
//! width at the shoulder (m); 11 the wall height at the shoulder (m); 12 the cirque radius (m);
//! 13 the tarn depth (m, 0 without a tarn); 14 the present annual mean temperature at the cirque
//! floor (C); 15 ten times the side valley count (0 to 3) plus the profile code (0, 1, 2 for
//! `b` of 1.5, 2, 2.5).

use glam::DVec2;
use vx_core::PlanetParams;
use vx_voxel::Material;

use super::{
    AtlasView, ElevationGrid, Landmark, LandmarkKind, LandmarkParams, LandmarkSite, LandmarkWater,
    MaterialQuery, Recipe, RecipeStage, TermPoint, local_dir, snap_to_node, write_height_terms,
};
use crate::rock::Draw;
use crate::seed::splitmix64;
use crate::simplex::open_simplex_2s_3d;

/// The glacial recipe.
pub struct Glacial;

/// Radius at which the counts and spacings hold; counts scale with the area.
const REFERENCE_RADIUS_M: f64 = 600_000.0;
/// Most glacial valleys on a 600 km planet at density 1.
const MAX_COUNT: f64 = 6.0;
/// Least spacing between two glacial landmarks at 600 km, metres.
const MIN_SPACING_M: f64 = 45_000.0;
/// Cooling of the last glacial maximum against the present annual mean, C (Tierney 2020).
pub(crate) const LGM_COOLING_C: f64 = 6.0;
/// Annual mean temperature at the equilibrium line, C (Ohmura 1992: about 700 m above the 0 C
/// isotherm).
const ELA_C: f64 = -4.5;
/// Colder than this at the head (present annual mean) the ground is polar desert or under an ice
/// sheet: no valley glacier cut there.
const COLDEST_HEAD_C: f64 = -22.0;
/// Annual mean at the glacial maximum where a tongue ends, C: dry glaciers end near the
/// equilibrium line plus 3 C, wet maritime ones reach 4 C warmer still.
pub(crate) const TERMINUS_C: (f64, f64) = (-1.5, 2.5);
/// Least moisture at the head (0 to 1): dry cold ranges hold few glaciers.
const MIN_MOISTURE: f64 = 0.2;
/// Least drop from the head to the terminus as a share of the effective relief.
const MIN_DROP_SHARE: f64 = 0.08;
/// Least mean depth of the valley below the ridges two vertices out, as a share of the relief.
const MIN_SIDE_SHARE: f64 = 0.08;
/// Trunk length limits, metres.
const MIN_LENGTH_M: f64 = 7_000.0;
const MAX_LENGTH_M: f64 = 42_000.0;
/// Vertices the trunk may follow into the sea past the coast (a fjord's mouth).
const SEA_STEPS: usize = 2;
/// Samples of the trunk curve per evaluation.
const CURVE_SAMPLES: usize = 24;
/// Shoulder half width over trunk length, and its limits in metres.
const WIDTH_OVER_LENGTH: f64 = 0.035;
const WIDTH_M: (f64, f64) = (450.0, 1_500.0);
/// Cirque radius limits, metres.
const CIRQUE_M: (f64, f64) = (400.0, 1_200.0);
/// Cirque headwall height over its radius (Evans and Cox: a third to a half of the length).
const HEADWALL_OVER_RADIUS: f64 = 0.8;
/// Wall slope at the shoulder over the planet's steepest stable slope.
const WALL_OVER_STABLE: f64 = 1.3;
/// Fjord depth limits as a share of the effective relief.
const FJORD_SHARE: (f64, f64) = (0.08, 0.3);
/// Moraine height limits, metres.
const MORAINE_M: (f64, f64) = (6.0, 40.0);
/// Lift of the horn's summit as a share of the headwall height.
const HORN_LIFT: f64 = 0.15;
/// Share of the trunk length where a fjord's sill rises, and its height over the fjord depth.
const SILL_AT: f64 = 0.86;
const SILL_SHARE: f64 = 0.55;
/// Share of the cirque radius that is flat floor, and the tarn's radius over the cirque's.
const CIRQUE_FLOOR: f64 = 0.45;
const TARN_SHARE: f64 = 0.42;
/// Outer slope of the rock and moraine bar that closes a cirque's floor down valley, and the most
/// it raises the ground over the headwall height.
const BAR_SLOPE: f64 = 0.45;
const BAR_SHARE: f64 = 0.35;
/// Temperature at the surface below which a gentle cirque floor holds ice, C.
const ICE_C: f64 = -3.0;

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Polynomial smooth minimum of `a` and `b` with width `k`.
fn smooth_min(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

/// `(1 - x^2)^2` inside `|x| < 1`, 0 outside: a smooth bump.
fn bell(x: f64) -> f64 {
    let q = 1.0 - x * x;
    if q > 0.0 { q * q } else { 0.0 }
}

/// `x^b` for the profile codes (0: 1.5, 1: 2, 2: 2.5) without `powf` (D13) up to the shoulder
/// (`x` = 1), then straight on at the shoulder's slope `b`: above the shoulder the slopes stand
/// at the steepest the wall reached, not steeper.
fn pow_code(x: f64, code: u32) -> f64 {
    let x = x.max(0.0);
    let b = [1.5, 2.0, 2.5][code.min(2) as usize];
    if x > 1.0 {
        return 1.0 + b * (x - 1.0);
    }
    match code {
        0 => x * x.sqrt(),
        1 => x * x,
        _ => x * x * x.sqrt(),
    }
}

/// A trough's surface at distance `d` from its axis: a flat floor of half width `wf`, then the
/// power law wall reaching `wall` above the floor at the shoulder `w`.
fn trough(d: f64, floor: f64, wf: f64, w: f64, wall: f64, code: u32) -> f64 {
    floor + wall * pow_code((d - wf).max(0.0) / (w - wf).max(1.0), code)
}

/// Distance from `p` to the segment `a` to `b` and the share along it (0 at `a`).
fn segment(p: DVec2, a: DVec2, b: DVec2) -> (f64, f64) {
    let ab = b - a;
    let len2 = ab.length_squared();
    let t = if len2 > 0.0 {
        ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((p - (a + ab * t)).length(), t)
}

/// One hanging side valley.
#[derive(Debug, Clone, Copy)]
struct Side {
    /// Where the floor meets the trunk wall (the lip).
    lip: DVec2,
    /// The side valley's head (its cirque).
    head: DVec2,
    floor_lip: f64,
    floor_head: f64,
    w: f64,
    wf: f64,
    wall: f64,
    cirque: f64,
}

/// The decoded form of a landmark: a pure function of its values and seed.
struct Form {
    pts: [DVec2; CURVE_SAMPLES + 1],
    along: [f64; CURVE_SAMPLES + 1],
    length: f64,
    level: f64,
    mouth: f64,
    w: f64,
    wf: f64,
    wall: f64,
    cirque: f64,
    headwall: f64,
    tarn: f64,
    temperature: f64,
    code: u32,
    lip_at: f64,
    riegel: f64,
    sides: [Option<Side>; 3],
    horn: DVec2,
    satellites: [(DVec2, f64); 2],
    moraine: f64,
    fjord: bool,
    noise_seed: i32,
}

impl Form {
    fn of(lm: &Landmark) -> Self {
        let v = &lm.params.values;
        let p = |k: usize| DVec2::new(f64::from(v[k]), f64::from(v[k + 1]));
        let (p0, q1, q2, p3) = (p(0), p(2), p(4), p(6));
        // The cubic through the four points at t = 0, 1/3, 2/3, 1.
        let c1 = (p0 * -5.0 + q1 * 18.0 - q2 * 9.0 + p3 * 2.0) / 6.0;
        let c2 = (p0 * 2.0 - q1 * 9.0 + q2 * 18.0 - p3 * 5.0) / 6.0;
        let mut pts = [DVec2::ZERO; CURVE_SAMPLES + 1];
        let mut along = [0.0; CURVE_SAMPLES + 1];
        for (k, pt) in pts.iter_mut().enumerate() {
            let t = k as f64 / CURVE_SAMPLES as f64;
            let u = 1.0 - t;
            *pt = p0 * (u * u * u)
                + c1 * (3.0 * u * u * t)
                + c2 * (3.0 * u * t * t)
                + p3 * (t * t * t);
        }
        for k in 1..=CURVE_SAMPLES {
            along[k] = along[k - 1] + (pts[k] - pts[k - 1]).length();
        }
        let length = along[CURVE_SAMPLES].max(1.0);
        let level = f64::from(v[8]);
        let mouth = f64::from(v[9]);
        let w = f64::from(v[10]).max(100.0);
        let wall = f64::from(v[11]).max(10.0);
        let cirque = f64::from(v[12]).max(100.0);
        let packed = v[15].max(0.0) as u32;
        let code = (packed % 10).min(2);
        let side_count = (packed / 10).min(3) as usize;
        let mut draw = Draw(splitmix64(lm.params.seed ^ 0x61AC));
        let wf = w * draw.range(0.25, 0.4);
        let headwall = cirque * HEADWALL_OVER_RADIUS;
        let lip_at = cirque * 0.85;
        let riegel = (0.3 * headwall).min(0.25 * (level - mouth).max(0.0));
        let fjord = mouth < 0.0;
        let moraine = (wall * 0.08).clamp(MORAINE_M.0, MORAINE_M.1);
        let mut form = Self {
            pts,
            along,
            length,
            level,
            mouth,
            w,
            wf,
            wall,
            cirque,
            headwall,
            tarn: f64::from(v[13]).max(0.0),
            temperature: f64::from(v[14]),
            code,
            lip_at,
            riegel,
            sides: [None; 3],
            horn: DVec2::ZERO,
            satellites: [(DVec2::ZERO, level); 2],
            moraine,
            fjord,
            noise_seed: (lm.params.seed & 0x7fff_ffff) as i32,
        };
        // The horn: up valley of the head cirque, with two more cirques around it at 120
        // degrees, so three headwalls meet at its summit.
        let toward = (pts[0] - pts[2]).try_normalize().unwrap_or(DVec2::Y);
        form.horn = pts[0] + toward * (cirque * 1.5);
        let back = -toward;
        let (c, s) = (-0.5, 0.75f64.sqrt());
        for (k, sign) in [1.0, -1.0].into_iter().enumerate() {
            let dir = DVec2::new(
                back.x * c - sign * back.y * s,
                sign * back.x * s + back.y * c,
            );
            let centre = form.horn + dir * (cirque * 1.5);
            form.satellites[k] = (centre, level + headwall * draw.range(0.05, 0.35));
        }
        // Side valleys joining at spread places along the trunk, alternating sides.
        let mut sign = if draw.unit() < 0.5 { 1.0 } else { -1.0 };
        for k in 0..side_count {
            let share = (k as f64 + draw.range(0.25, 0.75)) / side_count as f64;
            let a = (0.2 + 0.55 * share) * length;
            let (at, tangent) = form.point_at(a);
            let normal = DVec2::new(-tangent.y, tangent.x) * sign;
            let u = draw.range(0.35, 0.75);
            let dir = (-tangent * u + normal * (1.0 - u * u).sqrt()).normalize();
            let lip = at + normal * (w * 0.8);
            let len = (length * draw.range(0.2, 0.4)).max(cirque * 3.0);
            let head = lip + dir * len;
            let floor_lip = form.floor(a) + wall * draw.range(0.4, 0.8);
            let floor_head = floor_lip + len * draw.range(0.06, 0.14);
            let sw = w * draw.range(0.35, 0.5);
            form.sides[k] = Some(Side {
                lip,
                head,
                floor_lip,
                floor_head,
                w: sw,
                wf: sw * 0.3,
                wall: wall * 0.55,
                cirque: cirque * draw.range(0.6, 0.85),
            });
            sign = -sign;
        }
        form
    }

    /// The trunk point at arc length `a` and the unit tangent there.
    fn point_at(&self, a: f64) -> (DVec2, DVec2) {
        let a = a.clamp(0.0, self.length);
        let mut k = 1;
        while k < CURVE_SAMPLES && self.along[k] < a {
            k += 1;
        }
        let (p0, p1) = (self.pts[k - 1], self.pts[k]);
        let seg = (self.along[k] - self.along[k - 1]).max(1.0e-9);
        let t = ((a - self.along[k - 1]) / seg).clamp(0.0, 1.0);
        (
            p0 + (p1 - p0) * t,
            (p1 - p0).try_normalize().unwrap_or(DVec2::X),
        )
    }

    /// Distance from `p` to the trunk, the arc length of the nearest point, and how far past
    /// the mouth along the last tangent (0 before it).
    fn nearest(&self, p: DVec2) -> (f64, f64) {
        let mut best = (f64::MAX, 0.0);
        for k in 0..CURVE_SAMPLES {
            let (d, t) = segment(p, self.pts[k], self.pts[k + 1]);
            if d < best.0 {
                best = (d, self.along[k] + t * (self.along[k + 1] - self.along[k]));
            }
        }
        best
    }

    /// Width of the smooth minimum between the ground and the carved surface.
    fn blend(&self) -> f64 {
        0.05 * self.wall + 4.0
    }

    /// Height of the head cirque's floor above the tarn's level: over what the smooth minimum
    /// lowers it, so the tarn's shore is the tarn's edge.
    fn rim(&self) -> f64 {
        0.25 * self.blend() + 0.5
    }

    /// The height of the bar around the head cirque's floor at distance `r` from its centre: the
    /// ground below it is raised to it, so the tarn cannot drain down valley.
    fn bar(&self, r: f64) -> f64 {
        self.level + self.rim() - BAR_SLOPE * (r - 1.15 * CIRQUE_FLOOR * self.cirque).max(0.0)
    }

    /// The trunk floor at arc length `a`: flat across the cirque, a rock step (the riegel) at
    /// its lip, then a long profile steepest near the head, with a fjord's sill near the mouth.
    fn floor(&self, a: f64) -> f64 {
        let step = self.riegel * smoothstep(self.lip_at, self.lip_at + 0.5 * self.cirque, a);
        let span = (self.length - self.lip_at).max(1.0);
        let u = ((a - self.lip_at) / span).clamp(0.0, 1.0);
        // Cubic: the ice cut deepest in the upper and middle valley, so the floor falls fast
        // below the riegel and runs nearly level towards the mouth.
        let v = 1.0 - u;
        let fall = (self.level - self.riegel - self.mouth).max(0.0) * (1.0 - v * v * v);
        let rim = self.rim() * (1.0 - smoothstep(self.lip_at, self.lip_at + 0.5 * self.cirque, a));
        let mut f = self.level + rim - step - fall;
        if self.fjord {
            let sill = -self.mouth * SILL_SHARE;
            f += sill * bell((a / self.length - SILL_AT) / 0.06);
        }
        f
    }

    /// The carved surface at `p`: the lowest of the trunk trough, the side troughs, the cirques
    /// and the tarn.
    fn target(&self, p: DVec2) -> f64 {
        let (d, a) = self.nearest(p);
        // The trough narrows towards the head, where the ice was thinner.
        let taper = 0.7 + 0.3 * (a / self.length).min(1.0);
        let mut t = trough(
            d,
            self.floor(a),
            self.wf * taper,
            self.w * taper,
            self.wall,
            self.code,
        );
        // A cirque: a flat floor out to `CIRQUE_FLOOR` of the radius, then the headwall.
        let bowl = |r: f64, radius: f64| {
            let x = ((r / radius - CIRQUE_FLOOR) / (1.0 - CIRQUE_FLOOR)).max(0.0);
            x * x * x
        };
        let r0 = (p - self.pts[0]).length();
        t = t.min(self.level + self.rim() + self.headwall * bowl(r0, self.cirque));
        if self.tarn > 0.0 {
            let rt = TARN_SHARE * self.cirque;
            let q = r0 / rt;
            if q < 1.0 {
                let depth = self.tarn + self.rim();
                t = t.min(self.level + self.rim() - depth * (1.0 - q * q));
            }
        }
        for (centre, floor) in self.satellites {
            let r = (p - centre).length();
            t = t.min(floor + self.headwall * bowl(r, self.cirque));
        }
        for s in self.sides.iter().flatten() {
            let (ds, share) = segment(p, s.lip, s.head);
            let floor = s.floor_lip + (s.floor_head - s.floor_lip) * share;
            t = t.min(trough(ds, floor, s.wf, s.w, s.wall, self.code));
            let r = (p - s.head).length();
            t = t.min(s.floor_head + self.headwall * 0.7 * bowl(r, s.cirque));
        }
        t
    }

    /// Moraine ridges added on top of the carved ground: lateral ones on the lower walls of the
    /// lower trunk, a terminal arc beyond a land terminating mouth.
    fn moraines(&self, p: DVec2) -> f64 {
        let (d, a) = self.nearest(p);
        let s = a / self.length;
        let lateral_d = self.lateral_d();
        let lateral = smoothstep(0.45, 0.75, s)
            * bell((d - lateral_d) / (0.12 * self.w))
            * if self.fjord {
                1.0 - smoothstep(0.7, 0.85, s)
            } else {
                1.0
            };
        let mut m = self.moraine * 0.7 * lateral;
        if !self.fjord {
            let (end, tangent) = self.point_at(self.length);
            let q = p - end;
            let rho = q.length();
            // The arc continues the lateral ridges around the end of the trunk.
            let ahead = smoothstep(-0.1 * self.w, 0.3 * self.w, q.dot(tangent));
            m = m.max(self.moraine * ahead * bell((rho - lateral_d) / (0.16 * self.w)));
        }
        if m <= 0.0 {
            return 0.0;
        }
        // Hummocks and gaps: the ridge is a row of mounds, not a wall.
        let f = 1.0 / (0.35 * self.w);
        let n = open_simplex_2s_3d(
            self.noise_seed,
            [p.x * f, p.x * f * 2.7, 0.0, 0.0],
            [p.y * f, p.y * f * 2.7, 0.0, 0.0],
            [11.3, 29.7, 0.0, 0.0],
        );
        let hummocks = 0.65 + 0.45 * f64::from(n[0]) + 0.2 * f64::from(n[1]);
        m * hummocks.clamp(0.1, 1.0)
    }

    /// Distance of the lateral moraines' crest from the trunk's axis.
    fn lateral_d(&self) -> f64 {
        self.wf + 0.5 * (self.w - self.wf)
    }

    /// The horn's summit lift: only where the ground already stands high above the cirques.
    fn horn_lift(&self, p: DVec2, ground: f64) -> f64 {
        let r = (p - self.horn).length() / (1.2 * self.cirque);
        if r >= 1.0 {
            return 0.0;
        }
        let high = smoothstep(
            self.level + 0.4 * self.headwall,
            self.level + 0.9 * self.headwall,
            ground,
        );
        HORN_LIFT * self.headwall * (1.0 - r) * (1.0 - r) * high
    }

    /// The farthest the form reaches from the centre, metres.
    fn extent(&self) -> f64 {
        let mut e = self.pts.iter().map(|p| p.length()).fold(0.0, f64::max) + 2.6 * self.w;
        e = e.max(self.horn.length() + 1.2 * self.cirque);
        for (c, _) in self.satellites {
            e = e.max(c.length() + 1.8 * self.cirque);
        }
        for s in self.sides.iter().flatten() {
            e = e.max(s.head.length() + 1.8 * s.cirque);
        }
        e
    }

    /// The most the term lowers or raises the ground, metres.
    fn bounds(&self) -> (f64, f64) {
        // Ice cuts a trough about its wall height below the original valley, a little more in
        // the overdeepened upper valley and under the cirque headwalls; deeper ground (a ridge
        // standing far above the trough's surface) keeps the rest.
        let low =
            -(2.0 * self.wall + 0.6 * self.headwall + 0.25 * (self.level - self.mouth).max(0.0));
        let bar = if self.tarn > 0.0 {
            BAR_SHARE * self.headwall
        } else {
            0.0
        };
        let high = self.moraine * 1.1 + (HORN_LIFT * self.headwall).max(bar) + 1.0;
        (low, high)
    }
}

/// A hanging valley's lip: where its floor meets the trunk's wall and its stream falls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HangingLip {
    /// Local metres east and north of the landmark's centre.
    pub east_m: f64,
    /// See `east_m`.
    pub north_m: f64,
    /// The side valley's floor at the lip, metres above the sea level.
    pub lip_m: f64,
    /// The trunk floor below the lip, metres above the sea level.
    pub foot_m: f64,
}

impl Glacial {
    /// The lips of the landmark's hanging side valleys: the hook for falls (R3) and the river
    /// carve to drop the side streams into the trunk.
    pub fn hanging_lips(lm: &Landmark) -> Vec<HangingLip> {
        let form = Form::of(lm);
        form.sides
            .iter()
            .flatten()
            .map(|s| {
                let (_, a) = form.nearest(s.lip);
                HangingLip {
                    east_m: s.lip.x,
                    north_m: s.lip.y,
                    lip_m: s.floor_lip,
                    foot_m: form.floor(a),
                }
            })
            .collect()
    }

    /// The landmark's trunk length (m) and whether it ends in a fjord, for tools.
    pub fn summary(lm: &Landmark) -> (f64, bool) {
        let form = Form::of(lm);
        (form.length, form.fjord)
    }
}

impl Recipe for Glacial {
    fn kind(&self) -> LandmarkKind {
        LandmarkKind::Glacial
    }

    fn stage(&self) -> RecipeStage {
        RecipeStage::PostHydrology
    }

    fn max_count(&self, params: &PlanetParams) -> usize {
        let s = params.radius_m() / REFERENCE_RADIUS_M;
        ((MAX_COUNT * s * s).round() as usize).max(1)
    }

    fn min_spacing_m(&self, params: &PlanetParams) -> f64 {
        MIN_SPACING_M * params.radius_m() / REFERENCE_RADIUS_M
    }

    fn candidates(
        &self,
        view: &AtlasView<'_>,
        params: &PlanetParams,
        seed: u64,
    ) -> Vec<LandmarkSite> {
        let relief = params.effective_relief_m();
        let lapse = params.atlas.lapse_rate_c_per_km / 1000.0;
        let stable = params.max_stable_slope();
        let radius_m = view.radius_m();
        let mut out = Vec::new();
        for v in 0..view.vertex_count() {
            let Some((temp, moisture)) = view.climate(v) else {
                return out;
            };
            let e = view.elevation_m(v);
            if temp - LGM_COOLING_C > ELA_C
                || temp < COLDEST_HEAD_C
                || moisture < MIN_MOISTURE
                || e < 0.2 * relief
                || !view.continental(v)
            {
                continue;
            }
            // A valley head: higher than most neighbours is a summit, not a head; a head has a
            // lower neighbour to drain to and at least two higher ones.
            let nbrs = view.neighbours(v);
            let higher = nbrs
                .iter()
                .filter(|&&u| view.elevation_m(u as usize) > e)
                .count();
            if higher < 2 {
                continue;
            }
            let h = splitmix64(seed ^ (v as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut draw = Draw(h);
            // The trunk: steepest descent to the terminus, the sea, a lake or a pit.
            let terminus = TERMINUS_C.0 + (TERMINUS_C.1 - TERMINUS_C.0) * moisture.min(1.0);
            let mut path = vec![v];
            let mut length = 0.0;
            let mut sea_steps = 0;
            let mut cur = v;
            let mut ok = true;
            loop {
                let ce = view.elevation_m(cur);
                let next = view
                    .neighbours(cur)
                    .iter()
                    .map(|&u| u as usize)
                    .filter(|&u| view.elevation_m(u) < ce)
                    .min_by(|&a, &b| {
                        let sa =
                            (ce - view.elevation_m(a)) / (view.dir(a) - view.dir(cur)).length();
                        let sb =
                            (ce - view.elevation_m(b)) / (view.dir(b) - view.dir(cur)).length();
                        sb.total_cmp(&sa).then(a.cmp(&b))
                    });
                let Some(next) = next else {
                    break;
                };
                if view.drainage(next).is_some_and(|d| d.lake) {
                    ok = false;
                    break;
                }
                length += (view.dir(next) - view.dir(cur)).length() * radius_m;
                path.push(next);
                cur = next;
                if view.elevation_m(next) < 0.0 {
                    sea_steps += 1;
                    if sea_steps > SEA_STEPS {
                        break;
                    }
                    continue;
                }
                let t_next = view.climate(next).map_or(temp, |c| c.0);
                if t_next - LGM_COOLING_C > terminus || length > MAX_LENGTH_M {
                    break;
                }
            }
            let fjord = sea_steps > 0;
            if !ok || length < MIN_LENGTH_M || path.len() < 4 {
                continue;
            }
            let end = *path.last().unwrap_or(&v);
            let end_e = view.elevation_m(end);
            let drop = e - end_e.max(0.0);
            if drop < MIN_DROP_SHARE * relief {
                continue;
            }
            // The valley's depth below its ridges: the highest ground two rings out from each
            // path vertex above the vertex, averaged along the path. Ice deepens deep valleys;
            // a shallow one makes a broad trough with low walls.
            let mut sides_m = 0.0;
            for &u in &path {
                let eu = view.elevation_m(u).max(0.0);
                let mut top = eu;
                for &a in view.neighbours(u) {
                    for &b in view.neighbours(a as usize) {
                        top = top.max(view.elevation_m(b as usize));
                    }
                }
                sides_m += top - eu;
            }
            let sides_m = sides_m / path.len() as f64;
            if sides_m < MIN_SIDE_SHARE * relief {
                continue;
            }
            // The centre at the path's middle; the head snapped to an atlas node (the tarn).
            let mid = path[path.len() / 2];
            let centre = view.dir(mid);
            let probe = Landmark {
                id: 0,
                kind: LandmarkKind::Glacial,
                dir: centre,
                footprint_m: 0.0,
                base_m: 0.0,
                score: 0.0,
                params: LandmarkParams::default(),
            };
            let local = |d| {
                let at = probe.term_point(d, radius_m, 0.0);
                DVec2::new(at.east_m, at.north_m)
            };
            let head = local(snap_to_node(view.dir(v), view.cells()));
            // Points at a third and two thirds of the path's length.
            let mut cum = vec![0.0];
            for k in 1..path.len() {
                let l = (view.dir(path[k]) - view.dir(path[k - 1])).length() * radius_m;
                cum.push(cum[k - 1] + l);
            }
            let at_share = |share: f64| {
                let target = share * length;
                let k = cum
                    .iter()
                    .position(|&c| c >= target)
                    .unwrap_or(path.len() - 1)
                    .max(1);
                let t = ((target - cum[k - 1]) / (cum[k] - cum[k - 1]).max(1.0)).clamp(0.0, 1.0);
                let a = local(view.dir(path[k - 1]));
                let b = local(view.dir(path[k]));
                a + (b - a) * t
            };
            let q1 = at_share(1.0 / 3.0);
            let q2 = at_share(2.0 / 3.0);
            let mouth_pt = local(view.dir(end));
            let w =
                (length * WIDTH_OVER_LENGTH).clamp(WIDTH_M.0, WIDTH_M.1) * draw.range(0.85, 1.15);
            let code = draw.pick(&[(0u32, 1.0), (1, 2.0), (2, 1.0)]);
            let exponent = [1.5, 2.0, 2.5][code as usize];
            // The wall at the shoulder: from the drop, capped by the stable wall slope (the
            // floor's half width is at least a quarter of the shoulder's).
            let wall = (0.55 * drop)
                .min(0.8 * sides_m)
                .min(WALL_OVER_STABLE * stable * 0.6 * w / exponent)
                * draw.range(0.8, 1.0);
            let cirque = (w * draw.range(0.6, 0.95)).clamp(CIRQUE_M.0, CIRQUE_M.1);
            // The cirque's floor: cut into the head, low enough that the bar can close it where
            // the valley falls away.
            let first = (view.dir(path[1]) - view.dir(v)).length() * radius_m;
            let falls = (e - view.elevation_m(path[1])) / first.max(1.0) * CIRQUE_FLOOR * cirque;
            let bar = 0.6 * BAR_SHARE * HEADWALL_OVER_RADIUS * cirque;
            let level = (e - 0.25 * wall).min(e - falls + bar);
            let mouth = if fjord {
                -(relief * draw.range(FJORD_SHARE.0, FJORD_SHARE.1)).min(0.9 * wall + 100.0)
            } else {
                end_e
            };
            if level - mouth < 0.5 * MIN_DROP_SHARE * relief {
                continue;
            }
            let tarn = if moisture > 0.12 && draw.unit() < 0.85 {
                cirque * TARN_SHARE * draw.range(0.08, 0.18)
            } else {
                0.0
            };
            let sides = if length > 25_000.0 {
                3
            } else if length > 14_000.0 {
                2
            } else {
                1
            };
            let sides = (sides - u32::from(draw.unit() < 0.25)).max(1);
            let mut values = [0.0f32; 16];
            for (k, pt) in [head, q1, q2, mouth_pt].iter().enumerate() {
                values[2 * k] = pt.x as f32;
                values[2 * k + 1] = pt.y as f32;
            }
            values[8] = level as f32;
            values[9] = mouth as f32;
            values[10] = w as f32;
            values[11] = wall as f32;
            values[12] = cirque as f32;
            values[13] = tarn as f32;
            values[14] = (temp + lapse * (e - level)) as f32;
            values[15] = (sides * 10 + code) as f32;
            let params = LandmarkParams {
                seed: splitmix64(h ^ 0x6C41_4349),
                values,
            };
            let lm = Landmark { params, ..probe };
            let footprint_m = Form::of(&lm).extent();
            let cold = ((ELA_C - (temp - LGM_COOLING_C)) / 8.0).clamp(0.0, 1.0);
            let score = (drop / relief).min(1.0)
                * (sides_m / (0.25 * relief)).min(1.5)
                * (0.5 + moisture.min(1.0))
                * (0.5 + 0.5 * cold)
                * (length / MAX_LENGTH_M).clamp(0.3, 1.0)
                * if fjord { 1.2 } else { 1.0 }
                * (0.6 + 0.4 * draw.unit());
            out.push(LandmarkSite {
                dir: centre,
                footprint_m,
                score: score as f32,
                params,
            });
        }
        out
    }

    fn write_elevation(&self, grid: &mut ElevationGrid<'_>, lm: &Landmark) {
        write_height_terms(self, grid, lm);
        // A trough cut below the sea level is drowned: a fjord.
        if Form::of(lm).fjord {
            for v in grid.nodes_within(lm.dir, lm.footprint_m) {
                if grid.elevation_m(v) < 0.0 {
                    grid.set_water_level_m(v, 0.0);
                }
            }
        }
    }

    fn height_term(&self, lm: &Landmark, at: &TermPoint) -> f64 {
        if at.distance_m >= lm.footprint_m {
            return 0.0;
        }
        let form = Form::of(lm);
        let p = DVec2::new(at.east_m, at.north_m);
        let ground = at.ground_m;
        let target = form.target(p);
        let mut carved = smooth_min(ground, target, form.blend());
        // The bar closes the tarn's basin where the ground falls away under its level.
        if form.tarn > 0.0 {
            let r = (p - form.pts[0]).length();
            carved = carved.max(form.bar(r).min(target));
        }
        let raise = form.moraines(p) + form.horn_lift(p, ground);
        let (lo, hi) = form.bounds();
        // Fades out over the outer tenth of the footprint, so the term is continuous there.
        let fade = 1.0 - smoothstep(0.9 * lm.footprint_m, lm.footprint_m, at.distance_m);
        ((carved - ground + raise) * fade).clamp(lo, hi)
    }

    fn height_bounds_m(&self, lm: &Landmark) -> (f64, f64) {
        Form::of(lm).bounds()
    }

    fn material_term(&self, lm: &Landmark, q: &MaterialQuery) -> Option<Material> {
        if q.depth_m > 3.0 {
            return None;
        }
        let form = Form::of(lm);
        let p = DVec2::new(q.at.east_m, q.at.north_m);
        let h = q.at.ground_m;
        if form.moraines(p) > (0.3 * form.moraine).max(1.5) && q.slope < 0.7 {
            return Some(Material::GRAVEL);
        }
        // Ice on the gentle floors and benches of the cold cirques; bare rock on their walls.
        let in_cirque = (p - form.pts[0]).length() < 1.3 * form.cirque
            || form
                .satellites
                .iter()
                .any(|(c, _)| (p - *c).length() < 1.3 * form.cirque);
        if in_cirque && h > form.level - 1.0 {
            let t = form.temperature - 0.0065 * (h - form.level);
            if t < ICE_C && q.slope < 0.5 {
                return Some(Material::ICE);
            }
            if q.slope > 0.9 {
                return Some(Material::ROCK);
            }
        }
        // The tarn's bed.
        if form.tarn > 0.0
            && h < form.level - 0.5
            && (p - form.pts[0]).length() < TARN_SHARE * form.cirque
        {
            return Some(Material::GRAVEL);
        }
        None
    }

    fn water_bodies(&self, lm: &Landmark, radius_m: f64) -> Vec<LandmarkWater> {
        let v = &lm.params.values;
        let tarn = f64::from(v[13]);
        if tarn <= 0.0 {
            return Vec::new();
        }
        vec![LandmarkWater {
            dir: local_dir(lm, f64::from(v[0]), f64::from(v[1]), radius_m),
            level_m: f64::from(v[8]),
            allowance_m: 2.0 * tarn + 2.0,
            reach_m: 1.6 * TARN_SHARE * f64::from(v[12]),
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    /// A valley running south from a head 9 km north of the centre to a mouth 9 km south.
    pub(crate) fn landmark(seed: u64, mouth: f32, code: u32, sides: u32) -> Landmark {
        let mut values = [0.0f32; 16];
        values[0] = 0.0;
        values[1] = 9_000.0;
        values[2] = 400.0;
        values[3] = 3_000.0;
        values[4] = -300.0;
        values[5] = -3_000.0;
        values[6] = 0.0;
        values[7] = -9_000.0;
        values[8] = 1_600.0;
        values[9] = mouth;
        values[10] = 900.0;
        values[11] = 500.0;
        values[12] = 700.0;
        values[13] = 40.0;
        values[14] = -6.0;
        values[15] = (sides * 10 + code) as f32;
        let mut lm = Landmark {
            id: 0,
            kind: LandmarkKind::Glacial,
            dir: DVec3::new(0.3, 0.4, 0.866).normalize(),
            footprint_m: 0.0,
            base_m: 800.0,
            score: 1.0,
            params: LandmarkParams { seed, values },
        };
        lm.footprint_m = Form::of(&lm).extent();
        lm
    }

    fn at(lm: &Landmark, east_m: f64, north_m: f64, ground_m: f64) -> TermPoint {
        let r = 600_000.0;
        lm.term_point(local_dir(lm, east_m, north_m, r), r, ground_m)
    }

    /// Mountain ground: a V valley along the trunk under ridges, falling south.
    fn ground(east_m: f64, north_m: f64) -> f64 {
        1_200.0 + north_m * 0.06 + 0.5 * east_m.abs()
    }

    /// A cross section of the trunk is a U: a flat floor and walls steeper than the original V
    /// valley's, carved below the original ground.
    #[test]
    fn the_trunk_is_a_u_with_a_flat_floor_and_steep_walls() {
        let g = Glacial;
        let lm = landmark(3, 300.0, 1, 0);
        let section = |x: f64| {
            let gr = ground(x, 0.0);
            gr + g.height_term(&lm, &at(&lm, x, 0.0, gr))
        };
        let centre = section(0.0);
        let near = section(100.0);
        assert!((near - centre).abs() < 8.0, "floor {centre} {near}");
        assert!(centre < ground(0.0, 0.0) - 50.0, "carved {centre}");
        // The wall between 60 % and 100 % of the shoulder is steeper than the V's 0.5.
        let a = section(560.0);
        let b = section(900.0);
        assert!((b - a) / 340.0 > 0.5, "wall {a} {b}");
    }

    /// The term is continuous along transects through the cirque, the trunk and a side valley,
    /// zero at the footprint and within its bounds.
    #[test]
    fn the_term_is_continuous_bounded_and_ends_at_the_footprint() {
        let g = Glacial;
        for (seed, mouth, code, sides) in [(1, 300.0, 0, 3), (2, -400.0, 2, 2)] {
            let lm = landmark(seed, mouth, code, sides);
            let (lo, hi) = g.height_bounds_m(&lm);
            for line in [-1_500.0, 0.0, 2_000.0] {
                let mut last: Option<f64> = None;
                let mut y = -lm.footprint_m;
                while y < lm.footprint_m {
                    let gr = ground(line, y);
                    let h = g.height_term(&lm, &at(&lm, line, y, gr));
                    assert!(h >= lo && h <= hi, "{h} outside {lo} {hi}");
                    if let Some(prev) = last {
                        assert!((h - prev).abs() < 60.0, "step at {line} {y}: {prev} {h}");
                    }
                    last = Some(h);
                    y += 10.0;
                }
            }
            let edge = at(&lm, lm.footprint_m * 0.999, 0.0, 1_000.0);
            assert!(g.height_term(&lm, &edge).abs() < 1.0);
        }
    }

    /// The cirque holds a tarn: its floor dips below the level at the head and the lip down
    /// valley is at the level, above the trunk floor.
    #[test]
    fn the_head_cirque_holds_a_tarn_behind_its_lip() {
        let g = Glacial;
        let lm = landmark(5, 300.0, 1, 0);
        let gr = 2_200.0;
        let bed = gr + g.height_term(&lm, &at(&lm, 0.0, 9_000.0, gr));
        assert!(bed < 1_600.0 - 20.0, "{bed}");
        let water = g.water_bodies(&lm, 600_000.0);
        assert_eq!(water.len(), 1);
        assert_eq!(water[0].level_m, 1_600.0);
        let form = Form::of(&lm);
        assert!(form.floor(form.lip_at + form.cirque) < 1_600.0 - 50.0);
    }

    /// Where the valley falls away under the tarn's level the bar closes the basin: all around
    /// the tarn the surface stands above its level, and its bed lies within the allowance.
    #[test]
    fn the_bar_closes_the_tarn_down_valley() {
        let g = Glacial;
        let lm = landmark(5, 300.0, 1, 0);
        let form = Form::of(&lm);
        let rt = TARN_SHARE * form.cirque;
        for k in 0..16 {
            let a = f64::from(k) * std::f64::consts::TAU / 16.0;
            let surface = |r: f64| {
                let (x, y) = (r * a.sin(), r * a.cos());
                // The head's ground at 1,700 m, falling to under the level (1,600 m) southward.
                let gr = 1_700.0 + 0.4 * y;
                gr + g.height_term(&lm, &at(&lm, x, 9_000.0 + y, gr))
            };
            assert!(surface(rt * 1.05) > 1_600.0, "{k}: {}", surface(rt * 1.05));
            assert!(surface(rt * 0.5) < 1_600.0 - 10.0, "{k}");
            assert!(surface(rt * 0.5) > 1_600.0 - 42.0, "{k}");
        }
    }

    /// A fjord's floor lies below the sea level, its sill shallower than the basin behind it;
    /// side valleys hang above the trunk floor.
    #[test]
    fn fjords_drown_and_side_valleys_hang() {
        let lm = landmark(7, -500.0, 1, 3);
        let form = Form::of(&lm);
        assert!(form.fjord);
        assert!(form.floor(form.length) < -400.0);
        let sill = form.floor(SILL_AT * form.length);
        let basin = form.floor(0.7 * form.length);
        assert!(sill > basin, "sill {sill} basin {basin}");
        let lips = Glacial::hanging_lips(&lm);
        assert_eq!(lips.len(), 3);
        for l in lips {
            assert!(l.lip_m > l.foot_m + 100.0, "{l:?}");
        }
    }

    /// Two seeds give different side valleys and horns.
    #[test]
    fn two_seeds_differ() {
        let a = Form::of(&landmark(11, 300.0, 1, 2));
        let b = Form::of(&landmark(12, 300.0, 1, 2));
        let la = a.sides[0].map(|s| s.head).unwrap_or_default();
        let lb = b.sides[0].map(|s| s.head).unwrap_or_default();
        assert!((la - lb).length() > 200.0);
    }

    /// On seed 1 at 256 cells per face the post hydrology stage places glacial and karst
    /// landmarks; their tarns and cenotes hold water at their level in the atlas with their own
    /// allowance in the depth map, fjords are sea, and the rivers through them stay non
    /// increasing downstream.
    #[test]
    fn the_atlas_holds_the_landmarks_water() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 256,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = crate::PlanetAtlas::build(1, &params, 4, &crate::AtlasProgress::default());
        let lms = atlas.landmarks().landmarks();
        let glacial = lms
            .iter()
            .filter(|l| l.kind == LandmarkKind::Glacial)
            .count();
        let karst = lms.iter().filter(|l| l.kind == LandmarkKind::Karst).count();
        assert!(glacial > 0 && karst > 0, "{glacial} glacial, {karst} karst");
        let depths = atlas.water_depth_layers();
        let side = 257usize;
        let mut bodies = 0;
        for lm in lms {
            let Some(recipe) = lm.kind.recipe() else {
                continue;
            };
            for body in recipe.water_bodies(lm, params.radius_m()) {
                bodies += 1;
                assert_eq!(atlas.water_level_m(body.dir), body.level_m as f32 as f64);
                let (face, x, y) = crate::atlas::locate(body.dir);
                let (i, j) = crate::atlas::pyramid::nearest_node_of(256, x, y);
                let k = usize::from(face) * side * side + j as usize * side + i as usize;
                assert_eq!(depths[k], body.allowance_m as f32);
                // Water covers the middle of the body: the blended allowance (the dry nodes
                // around carry the fall to zero at the reach) exceeds the depth there.
                if i > 0 && j > 0 && i < 256 && j < 256 {
                    let spacing = params.radius_m() * std::f64::consts::FRAC_PI_2 / 256.0;
                    let s = 0.25 * body.reach_m / spacing;
                    let east = f64::from(depths[k + 1]).min(f64::from(depths[k - 1]));
                    let blend = body.allowance_m * (1.0 - s) + east * s;
                    assert!(blend > 0.5 * body.allowance_m, "{blend} {body:?}");
                }
            }
            if lm.kind == LandmarkKind::Glacial && Form::of(lm).fjord {
                let mouth = local_dir(
                    lm,
                    f64::from(lm.params.values[6]),
                    f64::from(lm.params.values[7]),
                    params.radius_m(),
                );
                assert_eq!(atlas.water_level_m(mouth), 0.0);
            }
        }
        assert!(bodies > 0);
        for river in atlas.rivers() {
            for w in river.points.windows(2) {
                assert!(w[1].level_m <= w[0].level_m);
            }
        }
    }
}
