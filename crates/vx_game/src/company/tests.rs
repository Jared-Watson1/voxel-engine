//! The place of every ship against the hulls, the ways of the hauler and what its pilot sees.
//! `VX_COMPANY_PICTURES` names a directory for pictures of them, plain PPM files.

use std::f64::consts::TAU;
use std::path::Path;

use vx_engine::ship::check::inspect;
use vx_engine::ship::level_pose;
use vx_engine::ship::model::{PaintKind, PartGrid, Rest, ShipModel};
use vx_engine::ship::physics::{
    Controls, Course, Globe, Physics, ShipBox, ShipState, Surroundings,
};

use super::*;
use crate::courses::ORBIT_M;
use crate::mothership::berth;

/// What the hauler keeps from every ship, in any place on its ways (D107).
const CLEAR_M: f64 = 30.0;
/// How far out on the hatch's normal the hauler lines up (D102).
const LINES_UP_M: f64 = 40.0;
/// What it keeps for sure on its ways out, home and to orbit, which today turn off right at the dock.
const FREE_M: f64 = 15.0;
const STEP_S: f64 = 1.0 / 120.0;

fn asset(name: &str) -> ShipModel {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models");
    vx_engine::ship::load(&models.join(name)).unwrap()
}

/// The hauler docked at the main ship at `main`.
fn docked(main: &Pose, main_ship: &ShipModel, hauler: &ShipModel) -> Pose {
    let (its, dock) = (hauler.docks[0], main_ship.docks[0]);
    // Both docks are to starboard: half a turn about the up.
    assert_eq!((its.outward, dock.outward), (DVec3::X, DVec3::X));
    let turn = main.orientation * DQuat::from_xyzw(0.0, 1.0, 0.0, 0.0);
    Pose::body_fixed(main.point_out(dock.centre_m) - turn * its.centre_m, turn)
}

/// Everything at the main ship, which lies along the axes at the origin.
struct Scene {
    main_ship: ShipModel,
    hauler: ShipModel,
    docked: Pose,
    company: Vec<(ShipModel, Pose)>,
}

impl Scene {
    fn new() -> Self {
        let main = Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY);
        let (main_ship, hauler) = (asset("mothership"), asset("hauler"));
        let docked = docked(&main, &main_ship, &hauler);
        let company = places(&main).map(|(name, pose)| (asset(name), pose));
        Self {
            main_ship,
            hauler,
            docked,
            company: company.into(),
        }
    }

    /// The least distance from the hauler at `pose` to any of the company, with whose it is.
    fn gap_m(&self, pose: &Pose) -> (f64, &str) {
        let gaps = self.company.iter().map(|(other, at)| {
            let gap = gap_m(&self.hauler.physics.hull, pose, &other.physics.hull, at);
            (gap, other.name.as_str())
        });
        gaps.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
    }
}

/// Lower bound of the distance between the boxes `a` and `b` of two ships: for every pair the
/// widest gap along a face normal of either or an edge of both.
fn gap_m(a: &[ShipBox], a_at: &Pose, b: &[ShipBox], b_at: &Pose) -> f64 {
    let (u, v) = (
        DVec3::AXES.map(|axis| a_at.dir_out(axis)),
        DVec3::AXES.map(|axis| b_at.dir_out(axis)),
    );
    let edges = u.map(|u| v.map(|v| u.cross(v).normalize_or_zero()));
    let normals: Vec<DVec3> = [u, v].into_iter().chain(edges).flatten().collect();
    let reach = |axes: &[DVec3; 3], half: DVec3, n: DVec3| {
        (0..3).map(|k| axes[k].dot(n).abs() * half[k]).sum::<f64>()
    };
    let pairs = a.iter().flat_map(|a| b.iter().map(move |b| (a, b)));
    pairs
        .map(|(a, b)| {
            let way = a_at.point_out(a.centre_m) - b_at.point_out(b.centre_m);
            let gap =
                |n: &DVec3| way.dot(*n).abs() - reach(&u, a.half_m, *n) - reach(&v, b.half_m, *n);
            normals.iter().map(gap).fold(f64::NEG_INFINITY, f64::max)
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn they_are_whole_cheap_and_only_stand() {
    for name in PLACES.map(|p| p.name) {
        let model = asset(name);
        let report = inspect(&model, 4).unwrap();
        println!("{name}: {} faces, {} bytes", report.faces(), report.bytes);
        assert_eq!(report.warnings, Vec::<String>::new(), "{name}");
        assert!(report.faces() < 16_000, "{name}: {}", report.faces());
        assert_eq!(model.physics.hull.len(), 1, "one coarse box");
        assert!(model.physics.legs.is_empty() && model.physics.thrusters.is_empty());
        assert!(model.doors.is_empty() && model.seats.is_empty() && model.spots.is_empty());
    }
}

#[test]
fn they_come_one_at_a_time_move_with_the_main_ship_and_go_with_it() {
    let at = |x: f64| Pose::body_fixed(DVec3::X * x, DQuat::IDENTITY);
    let (here, there) = (at(1.0), at(2.0));
    let stay = |moves, next| Step::Stay { moves, next };
    // Nobody is there to wait for, then one that is built, then one that is over.
    assert_eq!(step(Some(&here), None, 0, false), stay(true, Some(0)));
    for count in 1..PLACES.len() {
        assert_eq!(
            step(Some(&here), Some(&here), count, false),
            stay(false, None)
        );
        assert_eq!(
            step(Some(&here), Some(&here), count, true),
            stay(false, Some(count))
        );
    }
    let all = PLACES.len();
    assert_eq!(step(Some(&here), Some(&here), all, true), stay(false, None));
    assert_eq!(step(Some(&there), Some(&here), all, true), stay(true, None));
    for before in [None, Some(&here)] {
        assert_eq!(step(None, before, 1, false), Step::Leave);
    }
}

#[test]
fn they_turn_with_the_main_ship() {
    let main = level_pose(DVec3::new(3.0e5, 2.0e5, -5.0e5), DVec3::new(0.2, 1.0, 0.3));
    let still = places(&Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY));
    for ((name, pose), (_, own)) in places(&main).iter().zip(&still) {
        let off_m = main.point_in(pose.position_m).distance(own.position_m);
        assert!(off_m < 1.0e-6, "{name}: {off_m}");
        for axis in DVec3::AXES {
            let turned = main.dir_in(pose.dir_out(axis));
            assert!(turned.distance(own.dir_out(axis)) < 1.0e-9, "{name}");
        }
    }
}

#[test]
fn they_are_clear_of_each_other_and_of_the_main_ship() {
    let s = Scene::new();
    let main = Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY);
    for (i, (ship, at)) in s.company.iter().enumerate() {
        let hull = &ship.physics.hull;
        let gap = gap_m(hull, at, &s.main_ship.physics.hull, &main);
        println!("{} to the main ship {gap:.1} m", ship.name);
        assert!(gap > 5.0, "{}: {gap}", ship.name);
        for (other, other_at) in &s.company[..i] {
            let gap = gap_m(hull, at, &other.physics.hull, other_at);
            println!("{} to {} {gap:.1} m", ship.name, other.name);
            assert!(gap > 5.0, "{} and {}: {gap}", ship.name, other.name);
        }
    }
}

/// Along the hatch's normal, and on straight ways from below that end on it, whatever way the
/// hauler is turned.
#[test]
fn the_ways_to_the_hatch_are_free() {
    let s = Scene::new();
    let mut least = (f64::INFINITY, "");
    for out_m in 0..=40 {
        let at_m = s.docked.position_m + DVec3::X * f64::from(out_m);
        let gap = s.gap_m(&Pose::body_fixed(at_m, s.docked.orientation));
        least = if gap.0 < least.0 { gap } else { least };
    }
    println!("on the normal {:.1} m from the {}", least.0, least.1);
    assert!(least.0 >= CLEAR_M, "{least:?}");

    // A ball about the middle of the hauler holds it however it is turned.
    let corners = s.hauler.physics.hull.iter().flat_map(|b| {
        let side = |bit: u32| if bit == 0 { -1.0 } else { 1.0 };
        let corner = move |i: u32| DVec3::new(side(i & 1), side(i & 2), side(i & 4));
        (0..8).map(move |i| b.centre_m + b.half_m * corner(i))
    });
    let corners: Vec<DVec3> = corners.collect();
    let low = corners.iter().copied().reduce(DVec3::min).unwrap();
    let high = corners.iter().copied().reduce(DVec3::max).unwrap();
    let middle = (low + high) * 0.5;
    let reach_m = corners
        .iter()
        .map(|c| c.distance(middle))
        .fold(0.0, f64::max);
    let mut least = (f64::INFINITY, "", DVec3::ZERO, 0.0);
    for end_m in [LINES_UP_M, 60.0, 80.0, 100.0] {
        let end = s.docked.point_out(middle) + DVec3::X * end_m;
        for (tilt, round) in (0..=5).flat_map(|t| (0..24).map(move |r| (t, r))) {
            let (sin, cos) = (f64::from(tilt) * 7.0).to_radians().sin_cos();
            let (z, x) = (f64::from(round) * TAU / 24.0).sin_cos();
            let from = DVec3::new(sin * x, -cos, sin * z);
            for (ship, at) in &s.company {
                let b = ship.physics.hull[0];
                for i in 0..300 {
                    let p = at.point_in(end + from * (f64::from(i) * 2.0)) - b.centre_m;
                    let gap = (p.abs() - b.half_m).max(DVec3::ZERO).length() - reach_m;
                    if gap < least.0 {
                        least = (gap, &ship.name, from, end_m);
                    }
                }
            }
        }
    }
    println!("from below {least:.1?}, the hauler reaches {reach_m:.1} m");
    assert!(least.0 >= CLEAR_M, "{least:?}");
}

const GLOBE: Globe = Globe {
    radius_m: 3.0e5,
    mu_m3_s2: 9.81 * 3.0e5 * 3.0e5,
    spin_rad_s: DVec3::new(0.0, TAU / 3600.0, 0.0),
    clear_m: 8554.0,
    free_m: 25_000.0,
};

/// The shipped planet, smooth and dry.
struct Planet;

impl Surroundings for Planet {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        let r = p_m.length();
        let spin = GLOBE.spin_rad_s;
        let turning = spin.cross(p_m).cross(spin) + 2.0 * v_m_s.cross(spin);
        let share = ((r - GLOBE.radius_m - 2000.0) / 23_000.0).clamp(0.0, 1.0);
        let share = share * share * (3.0 - 2.0 * share);
        p_m * (-GLOBE.mu_m3_s2 / (r * r * r)) + turning * share
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        1.225 * (-(p_m.length() - GLOBE.radius_m) / 2400.0).exp()
    }

    fn above_water_m(&self, _: DVec3) -> Option<f64> {
        None
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        p_m.length() - GLOBE.radius_m
    }

    fn globe(&self) -> Option<Globe> {
        Some(GLOBE)
    }
}

/// The hauler alone in the physics, over the planet with the main ship at its berth.
struct Flight {
    scene: Scene,
    main: Pose,
    docked: Pose,
    physics: Physics,
    id: ShipId,
}

impl Flight {
    fn new(valley_m: DVec3) -> Self {
        let scene = Scene::new();
        let main = berth(&GLOBE, valley_m).unwrap();
        let docked = docked(&main, &scene.main_ship, &scene.hauler);
        let mut physics = Physics::new();
        let id = physics.add_ship(scene.hauler.physics.clone(), docked);
        Self {
            scene,
            main,
            docked,
            physics,
            id,
        }
    }

    fn state(&self) -> &ShipState {
        self.physics.ship(self.id).unwrap()
    }

    /// In the main ship's axes, as the scene is.
    fn inward(&self, p: &Pose) -> Pose {
        let turn = self.main.orientation.inverse() * p.orientation;
        Pose::body_fixed(self.main.point_in(p.position_m), turn)
    }

    fn meet(&self) -> Course {
        Course::Meet {
            pose: self.docked,
            from_m: self.main.dir_out(DVec3::X) * LINES_UP_M,
        }
    }

    /// As the engine lets the hauler go from the dock: 10 m out, at 1 m/s.
    fn pushed_off(&self) -> (Pose, DVec3) {
        let out = self.main.dir_out(DVec3::X);
        let at_m = self.docked.position_m + out * 10.0;
        (Pose::body_fixed(at_m, self.docked.orientation), out)
    }

    /// Puts the hauler to `from`, with a full tank, if there is one, and flies `course` until
    /// `there`. Returns the least distance to any of the company, planned or flown.
    fn fly(
        &mut self,
        what: &str,
        from: Option<(Pose, DVec3)>,
        course: Course,
        there: fn(&Self) -> bool,
    ) -> f64 {
        if let Some((pose, velocity_m_s)) = from {
            self.physics.place(self.id, pose, velocity_m_s);
        }
        let full_kg = self.scene.hauler.physics.tank.capacity_kg;
        self.physics.load(self.id, full_kg, 0.0);
        *self.physics.controls_mut(self.id).unwrap() = Controls {
            engines: true,
            computer: true,
            gear_down: false,
            ..Controls::default()
        };
        self.physics.set_course(self.id, course, &Planet).unwrap();
        let plan = self.physics.way_ahead(self.id);
        assert!(plan.len() > 1, "{what}: no plan");
        let mut least = [
            (f64::INFINITY, String::new()),
            (f64::INFINITY, String::new()),
        ];
        let look = |least: &mut (f64, String), pose: Pose, scene: &Scene| {
            let (gap, name) = scene.gap_m(&pose);
            if gap < least.0 {
                *least = (gap, name.into());
            }
        };
        for ends in plan.windows(2) {
            let (a, b) = (self.main.point_in(ends[0]), self.main.point_in(ends[1]));
            let way = b - a;
            let nearest_m = way.normalize_or_zero().dot(-a).clamp(0.0, way.length());
            for off_m in -200..=200 {
                let along_m = (nearest_m + f64::from(off_m)).clamp(0.0, way.length());
                let at_m = a + way.normalize_or_zero() * along_m;
                let pose = Pose::body_fixed(at_m, self.scene.docked.orientation);
                look(&mut least[0], pose, &self.scene);
            }
        }
        let mut steps = 0;
        while !there(self) {
            assert!(self.state().course.is_some(), "{what}: over too early");
            assert!(steps < 120 * 600, "{what}: never there");
            self.physics.step(STEP_S, &Planet);
            steps += 1;
            let pose = self.inward(&self.state().pose);
            if pose.position_m.length() < 1000.0 {
                look(&mut least[1], pose, &self.scene);
            }
        }
        let s = f64::from(steps) * STEP_S;
        println!(
            "{what}, {s:.0} s: least as planned {:.1?}, as flown {:.1?}",
            least[0], least[1]
        );
        least[0].0.min(least[1].0)
    }

    fn is_docked(&self) -> bool {
        let off_m = self
            .state()
            .pose
            .position_m
            .distance(self.docked.position_m);
        off_m < 0.5 && self.state().velocity_m_s.length() < 0.2
    }

    fn is_away(&self) -> bool {
        self.state()
            .pose
            .position_m
            .distance(self.docked.position_m)
            > 5000.0
    }

    fn is_over(&self) -> bool {
        self.state().course.is_none()
    }
}

const ORBIT: Course = Course::Orbit { height_m: ORBIT_M };

fn valley_m() -> DVec3 {
    DVec3::new(0.0759, 0.5610, -0.8243).normalize() * GLOBE.radius_m
}

/// The plans and the flights to the main ship and home from it.
#[test]
fn the_courses_keep_clear_of_them() {
    let at_m = valley_m();
    let mut f = Flight::new(at_m);
    let (meet, off) = (f.meet(), f.pushed_off());
    let land = Course::Land {
        at_m,
        ahead: DVec3::NEG_Y,
    };
    let over_m = at_m * (1.0 + 1000.0 / GLOBE.radius_m);
    let over_the_valley = (level_pose(over_m, DVec3::NEG_Y), DVec3::ZERO);
    let in_m = f.fly(
        "from the valley",
        Some(over_the_valley),
        meet,
        Flight::is_docked,
    );
    let out_m = f.fly("to orbit", Some(off), ORBIT, Flight::is_over);
    let back_m = f.fly("from orbit", None, meet, Flight::is_docked);
    assert!(in_m.min(back_m) >= CLEAR_M, "{in_m} {back_m}");
    let home_m = f.fly("home", Some(off), land, Flight::is_away);
    assert!(home_m.min(out_m) >= FREE_M, "{home_m} {out_m}");
}

/// [`CLEAR_M`] on the ways out too.
#[test]
#[ignore = "until a course leaves the dock along the hatch's normal: it turns at once, past the hangar"]
fn the_ways_out_keep_clear_of_them() {
    let at_m = valley_m();
    let mut f = Flight::new(at_m);
    let off = f.pushed_off();
    let land = Course::Land {
        at_m,
        ahead: DVec3::NEG_Y,
    };
    let home_m = f.fly("home", Some(off), land, Flight::is_away);
    let orbit_m = f.fly("to orbit", Some(off), ORBIT, Flight::is_over);
    assert!(home_m.min(orbit_m) >= CLEAR_M, "{home_m} {orbit_m}");
}

/// A grid of a ship as rays meet it.
struct Block<'a> {
    grid: &'a PartGrid,
    voxel_m: f64,
    at_m: DVec3,
    rest: Rest,
}

/// What a ray met: the way to it, the colour and the normal in the ship's space.
struct Hit {
    way_m: f64,
    rgb: DVec3,
    normal: DVec3,
    glows: bool,
}

fn blocks(ship: &ShipModel) -> Vec<Block<'_>> {
    let hull = Block {
        grid: &ship.hull.grid,
        voxel_m: ship.hull.voxel_m,
        at_m: ship.hull.at_m,
        rest: Rest::default(),
    };
    let parts = ship.parts.iter().map(|p| Block {
        grid: &p.grid,
        voxel_m: p.voxel_m,
        at_m: p.at_m,
        rest: ship.pieces[usize::from(p.piece)].rest,
    });
    std::iter::once(hull).chain(parts).collect()
}

impl Block<'_> {
    /// The first voxel that is no glass on the way from `from` along the unit `ray`.
    fn hit(&self, from: DVec3, ray: DVec3, most_m: f64) -> Option<Hit> {
        let p = (self.rest.point_back(from) - self.at_m) / self.voxel_m;
        let d = self.rest.turn.inverse() * ray / self.voxel_m;
        let size = self.grid.size.as_dvec3();
        let (a, b) = (-p / d, (size - p) / d);
        let (near, far) = (a.min(b), a.max(b));
        let mut t = near.max_element().max(0.0);
        let end = far.min_element().min(most_m);
        let mut axis = (0..3).find(|&k| near[k] == t).unwrap_or(0);
        let mut cell = (p + d * (t + 1.0e-9))
            .floor()
            .clamp(DVec3::ZERO, size - 1.0);
        while t <= end {
            let c = cell.as_uvec3();
            let i = c.x + self.grid.size.x * (c.y + self.grid.size.y * c.z);
            let paint = match self.grid.cells[i as usize] {
                0 => None,
                v => Some(self.grid.paints[usize::from(v) - 1]),
            };
            if let Some(paint) = paint.filter(|p| !matches!(p.kind, PaintKind::Glass { .. })) {
                let mut normal = DVec3::ZERO;
                normal[axis] = -d[axis].signum();
                return Some(Hit {
                    way_m: t,
                    rgb: DVec3::from(paint.rgb.map(f64::from)) / 255.0,
                    normal: self.rest.turn * normal,
                    glows: !matches!(paint.kind, PaintKind::Solid { .. }),
                });
            }
            let next = (cell + d.signum().max(DVec3::ZERO) - p) / d;
            axis = (0..3).min_by(|&i, &j| next[i].total_cmp(&next[j])).unwrap();
            t = next[axis];
            cell[axis] += d[axis].signum();
            if cell[axis] < 0.0 || cell[axis] >= size[axis] {
                return None;
            }
        }
        None
    }
}

/// The nearest hit on a ship at `at`, its normal turned out of the ship.
fn meets(blocks: &[Block], at: &Pose, from: DVec3, ray: DVec3, most_m: f64) -> Option<Hit> {
    let (from, ray) = (at.point_in(from), at.dir_in(ray));
    let hits = blocks.iter().filter_map(|b| b.hit(from, ray, most_m));
    let hit = hits.min_by(|a, b| a.way_m.total_cmp(&b.way_m))?;
    Some(Hit {
        normal: at.dir_out(hit.normal),
        ..hit
    })
}

/// The eye, the axes to the right, up and ahead, and the half height of the picture at 1 m.
struct Eye {
    at: DVec3,
    axes: [DVec3; 3],
    half: f64,
}

const ASPECT: f64 = 16.0 / 9.0;

impl Eye {
    fn new(at: DVec3, ahead: DVec3, view_rad: f64) -> Self {
        let ahead = ahead.normalize();
        let right = ahead.cross(DVec3::Y).normalize();
        Self {
            at,
            axes: [right, right.cross(ahead), ahead],
            half: (0.5 * view_rad).tan(),
        }
    }

    fn of_the_pilot(s: &Scene) -> Self {
        let seat = &s.hauler.seats[0];
        let ahead = s.docked.dir_out(seat.facing);
        Self::new(
            s.docked.point_out(seat.eye_m),
            ahead,
            seat.view_rad.unwrap(),
        )
    }

    /// In halves of the picture from its middle.
    fn sees(&self, p: DVec3) -> Option<[f64; 2]> {
        let [x, y, z] = self.axes.map(|axis| axis.dot(p - self.at));
        let at = [x / (z * self.half * ASPECT), y / (z * self.half)];
        (z > 0.0 && at.iter().all(|v| v.abs() < 1.0)).then_some(at)
    }
}

/// Rays from the eye of the docked pilot to places all over each ship.
#[test]
fn the_docked_pilot_sees_them() {
    let s = Scene::new();
    let eye = Eye::of_the_pilot(&s);
    let main = Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY);
    let (outer, own) = (blocks(&s.main_ship), blocks(&s.hauler));
    let mut in_view = 0;
    for (ship, at) in &s.company {
        let b = ship.physics.hull[0];
        let company = blocks(ship);
        let (mut met, mut seen) = (0, 0);
        for i in 0..1000 {
            let share = DVec3::new(
                f64::from(i % 10),
                f64::from(i / 10 % 10),
                f64::from(i / 100),
            );
            let p = at.point_out(b.centre_m + b.half_m * ((share + 0.5) / 5.0 - 1.0));
            let (way, ray) = (p.distance(eye.at), (p - eye.at).normalize());
            let Some(hit) = meets(&company, at, eye.at, ray, way + 30.0) else {
                continue;
            };
            met += 1;
            let is_free =
                |blocks: &[Block], at: &Pose| meets(blocks, at, eye.at, ray, hit.way_m).is_none();
            let is_seen = eye.sees(eye.at + ray * hit.way_m).is_some();
            seen += i32::from(is_seen && is_free(&outer, &main) && is_free(&own, &s.docked));
        }
        let share = f64::from(seen) / f64::from(met);
        let middle = at.point_out(b.centre_m);
        println!(
            "{}: {share:.2} of it, {:.0} m away, at {:.2?}",
            ship.name,
            middle.distance(eye.at),
            eye.sees(middle)
        );
        in_view += i32::from(share > 0.6);
    }
    assert!(in_view >= 2, "{in_view}");
}

/// Pictures from the seat and from afar, for the look of the group: `VX_COMPANY_PICTURES`.
#[test]
fn pictures() {
    let Ok(dir) = std::env::var("VX_COMPANY_PICTURES") else {
        return;
    };
    let s = Scene::new();
    let main = Pose::body_fixed(DVec3::ZERO, DQuat::IDENTITY);
    let mut ships = vec![(blocks(&s.main_ship), main), (blocks(&s.hauler), s.docked)];
    ships.extend(s.company.iter().map(|(ship, at)| (blocks(ship), *at)));
    let middle = DVec3::new(40.0, 5.0, 65.0);
    let from = |x: f64, y: f64, z: f64| {
        let at = middle + DVec3::new(x, y, z).normalize() * 200.0;
        Eye::new(at, middle - at, 1.0)
    };
    let eyes = [
        ("seat", Eye::of_the_pilot(&s)),
        ("starboard", from(1.0, 0.25, -0.2)),
        ("below", from(0.7, -0.8, -0.3)),
        ("stern", from(0.6, 0.3, 1.0)),
    ];
    let sun = DVec3::new(0.75, 0.6, -0.3).normalize();
    let (w, h) = (960_u32, 540_u32);
    for (name, eye) in eyes {
        let pixel = |i: u32| {
            let x = (f64::from(i % w) + 0.5) / f64::from(w) * 2.0 - 1.0;
            let y = 1.0 - (f64::from(i / w) + 0.5) / f64::from(h) * 2.0;
            let [right, up, ahead] = eye.axes;
            let ray = (ahead + (right * x * ASPECT + up * y) * eye.half).normalize();
            let hits = (ships.iter()).filter_map(|(b, at)| meets(b, at, eye.at, ray, 2000.0));
            let hit = hits.min_by(|a, b| a.way_m.total_cmp(&b.way_m));
            let c = match hit {
                Some(h) if h.glows => h.rgb,
                Some(h) => {
                    let p = eye.at + ray * h.way_m + h.normal * 0.02;
                    let dark = ships
                        .iter()
                        .any(|(b, at)| meets(b, at, p, sun, 300.0).is_some());
                    let lit = if dark {
                        0.0
                    } else {
                        h.normal.dot(sun).max(0.0)
                    };
                    h.rgb * (0.18 + 0.12 * h.normal.y.min(0.0).abs() + 0.9 * lit)
                }
                // The planet, 362 km below.
                None if ray.y < -0.891 => DVec3::new(0.16, 0.3, 0.42),
                None => DVec3::splat(0.012),
            };
            (c.clamp(DVec3::ZERO, DVec3::ONE) * 255.0)
                .to_array()
                .map(|v| v as u8)
        };
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        let rows: Vec<u32> = (0..h).collect();
        std::thread::scope(|scope| {
            let parts = rows.chunks(68).map(|rows| {
                let (pixel, rows) = (&pixel, rows.to_vec());
                scope.spawn(move || {
                    let all = rows.into_iter().flat_map(|y| (y * w)..((y + 1) * w));
                    all.flat_map(pixel).collect::<Vec<u8>>()
                })
            });
            for part in parts.collect::<Vec<_>>() {
                ppm.extend(part.join().unwrap());
            }
        });
        std::fs::write(Path::new(&dir).join(format!("company-{name}.ppm")), ppm).unwrap();
    }
}
