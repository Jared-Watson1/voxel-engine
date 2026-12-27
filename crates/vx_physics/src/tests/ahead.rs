//! Ground on the way that a ship really takes: after the keys are let go, in a turn, in a descent,
//! and on slopes that it may land on. The flights are a thin choice of those of the review.

use super::pilot::*;
use super::rescue::{Slope, clearance};
use super::*;
use crate::{Controls, FlightMode};

/// A wall of `rise` metres per metre, `at_m` along its axis, `most_m` high.
fn wall(along_m: f64, rise: f64, at_m: f64, most_m: f64) -> f64 {
    (rise * (along_m - at_m)).clamp(0.0, most_m)
}

const STEEP_85: f64 = 11.43;
const STEEP_60: f64 = 1.732;

/// Speed at which the hull or the feet may meet the ground: that of a landing.
const GENTLE_M_S: f64 = 1.5;

/// Flies on and says how the ship met the ground, if it was harder than a landing. What a hull
/// does that was set down gently is not looked at any more, but each touch of the feet is.
pub fn meets(pilot: &mut Pilot, seconds: f64, set: impl Fn(&mut Controls)) -> Option<String> {
    let mut lies = false;
    for i in 0..(seconds * 10.0) as i32 {
        let track = pilot.fly(0.1, &set);
        let state = pilot.state();
        let speed = track.most(|s| s.velocity.length());
        let hull = state.hull_on_ground || clearance(pilot) < 0.0;
        if state.touchdown_m_s > GENTLE_M_S || (hull && !lies && speed > GENTLE_M_S) {
            let t = f64::from(i) * 0.1;
            return Some(format!("hit after {t:.1} s at {speed:.1} m/s"));
        }
        lies |= hull;
    }
    None
}

fn report(flights: usize, hits: &[String]) {
    println!("{} of {flights} flights hit", hits.len());
    assert!(hits.is_empty(), "{hits:#?}");
}

#[test]
fn keys_let_go_before_a_wall_stop_the_ship() {
    let walls: [(&str, Slope); 2] = [
        ("60", |_, z| wall(-z, STEEP_60, 400.0, 200.0)),
        ("85", |_, z| wall(-z, STEEP_85, 400.0, 200.0)),
    ];
    let (mut flights, mut hits) = (0, Vec::new());
    for (name, desc) in both() {
        for (angle, told) in walls {
            for (boost, height_m) in [(false, 10.0), (false, 60.0), (true, 10.0), (true, 30.0)] {
                for before_m in [130.0, 80.0, 50.0] {
                    let site = Site { told, ..planet() };
                    let mut pilot = Pilot::aboard(desc.clone(), site, site.above(height_m));
                    site.lay_area(&mut pilot.physics, (-1, 1), (-5, -3));
                    pilot.fly(5.0, |_| {});
                    pilot.fly_until(
                        40.0,
                        |c| (c.ahead, c.boost) = (1.0, boost),
                        |s| -site.pose.point_in(s.pose.position_m).z > 400.0 - before_m,
                    );
                    flights += 1;
                    if let Some(hit) = meets(&mut pilot, 22.0, |_| {}) {
                        hits.push(format!(
                            "{name} {angle} degrees boost {boost} {height_m} m up, {before_m} m before: {hit}"
                        ));
                    }
                }
            }
        }
    }
    report(flights, &hits);
}

#[test]
fn a_turn_beside_a_wall_never_ends_in_it() {
    let told = |x: f64, _: f64| wall(x, STEEP_85, 60.0, 200.0);
    let (mut flights, mut hits) = (0, Vec::new());
    for (name, desc) in both() {
        for (boost, turn) in [(false, 0.6), (false, 1.0), (true, 0.3), (true, 1.0)] {
            for x in [-60.0, -20.0, 20.0, 35.0] {
                let site = Site { told, ..planet() };
                let start = site.at(DVec3::new(x, 20.0, 0.0), DQuat::IDENTITY);
                let mut pilot = Pilot::aboard(desc.clone(), site, start);
                site.lay_area(&mut pilot.physics, (0, 1), (-7, 2));
                pilot.fly(5.0, |_| {});
                flights += 1;
                let hit = meets(&mut pilot, 6.0, |c| (c.ahead, c.boost) = (1.0, boost))
                    .or_else(|| {
                        meets(&mut pilot, 8.0, |c| {
                            (c.ahead, c.boost, c.turn) = (1.0, boost, turn);
                        })
                    })
                    // The turn key let go with the wall ahead, or beside.
                    .or_else(|| meets(&mut pilot, 10.0, |c| (c.ahead, c.boost) = (1.0, boost)));
                if let Some(hit) = hit {
                    hits.push(format!(
                        "{name} boost {boost} turn {turn}, {} m beside: {hit}",
                        60.0 - x
                    ));
                }
            }
        }
    }
    report(flights, &hits);
}

#[test]
fn a_turn_key_still_turns_a_ship_beside_a_wall() {
    // Away from the wall at once, and towards it once the ship is slow enough.
    let told = |x: f64, _: f64| wall(x, STEEP_85, 60.0, 200.0);
    for (name, desc) in both() {
        for (turn, least_deg) in [(-1.0, 40.0), (1.0, 60.0)] {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(20.0));
            pilot.fly(5.0, |_| {});
            let from = pilot.fly(6.0, |c| c.ahead = 1.0).last().heading_deg;
            let seconds = if turn < 0.0 { 5.0 } else { 20.0 };
            let track = pilot.fly(seconds, |c| (c.ahead, c.turn) = (1.0, turn));
            let turned = track.most(|s| {
                let by = (s.heading_deg - from).rem_euclid(360.0);
                by.min(360.0 - by)
            });
            println!("{name} turn {turn}: {turned:.0} degrees in {seconds} s");
            assert!(turned > least_deg);
        }
    }
}

#[test]
fn a_descent_towards_a_terrace_stays_over_it_or_stops_before_it() {
    let edges: [(&str, Slope); 2] = [
        ("60", |_, z| wall(-z, STEEP_60, 300.0, 40.0)),
        ("85", |_, z| wall(-z, STEEP_85, 300.0, 40.0)),
    ];
    let (mut flights, mut hits) = (0, Vec::new());
    for ((name, desc), heights) in both().into_iter().zip([
        [120.0, 180.0, 220.0, 260.0, 280.0],
        [100.0, 160.0, 170.0, 180.0, 300.0],
    ]) {
        for (angle, told) in edges {
            for boost in [false, true] {
                for height_m in heights {
                    let site = Site { told, ..planet() };
                    let mut pilot = Pilot::aboard(desc.clone(), site, site.above(height_m));
                    site.lay_area(&mut pilot.physics, (-1, 1), (-8, 1));
                    pilot.fly(5.0, |_| {});
                    flights += 1;
                    let hit = meets(&mut pilot, 35.0, |c| {
                        (c.ahead, c.up, c.boost) = (1.0, -1.0, boost);
                    });
                    if let Some(hit) = hit {
                        hits.push(format!(
                            "{name} {angle} degrees boost {boost} from {height_m} m: {hit}"
                        ));
                    }
                }
            }
        }
    }
    report(flights, &hits);
}

#[test]
fn a_descent_with_the_key_ahead_lands_on_a_slope_a_ship_can_stand_on() {
    let slopes: [(f64, Slope); 2] = [(12.0, |_, z| -0.2126 * z), (14.0, |_, z| -0.2493 * z)];
    for (name, desc) in both() {
        for (degrees, told) in slopes {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(15.0));
            site.lay_area(&mut pilot.physics, (-1, 1), (-3, 1));
            pilot.fly(5.0, |_| {});
            let track = pilot.fly_until(60.0, |c| (c.ahead, c.up) = (1.0, -1.0), |s| s.asleep);
            let state = pilot.state();
            println!(
                "{name} up {degrees} degrees: {:.0} s, touch {:.2} m/s, too steep {}",
                track.seconds(),
                state.touchdown_m_s,
                state.too_steep
            );
            assert!(state.asleep && !state.too_steep && state.touchdown_m_s < 1.5);
        }
    }
}

#[test]
fn a_ship_never_sets_down_on_a_face_of_60_degrees() {
    let told = |_: f64, z: f64| STEEP_60 * -z;
    for (name, desc) in both() {
        for ahead in [0.0, 1.0, -1.0] {
            let site = Site { told, ..planet() };
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(40.0));
            site.lay_area(&mut pilot.physics, (-1, 1), (-1, 1));
            pilot.fly(5.0, |_| {});
            pilot.fly(2.0, |c| (c.up, c.ahead) = (-1.0, ahead));
            let hit = meets(&mut pilot, 30.0, |c| c.up = -1.0);
            let state = pilot.state();
            println!("{name}: clear by {:.1} m", clearance(&pilot));
            assert_eq!(hit, None, "{name}");
            assert!(state.too_steep && !state.hull_on_ground);
            assert!(state.velocity_m_s.length() < 0.1);
        }
    }
}

#[test]
fn a_ship_that_skids_on_the_flat_is_not_on_too_steep_a_slope() {
    for (name, desc) in both() {
        for speed_m_s in [3.0, 6.0, 12.0] {
            let site = planet();
            let mut pilot = Pilot::aboard(desc.clone(), site, site.above(1.6));
            site.lay_wide(&mut pilot.physics);
            let pose = pilot.state().pose;
            let motion = site.pose.dir_out(DVec3::NEG_Z) * speed_m_s;
            pilot.physics.place(pilot.id, pose, motion);
            pilot.fly(0.6, |c| (c.engines, c.computer) = (false, false));
            for _ in 0..200 {
                pilot.fly(0.1, |_| {});
                assert!(!pilot.state().too_steep, "{name} at {speed_m_s} m/s");
            }
            assert_eq!(pilot.state().mode, FlightMode::Landed);
        }
    }
}

/// Remembers where it was asked for the ground.
struct Asked<'a>(&'a Site, std::cell::RefCell<Vec<DVec3>>);

impl Surroundings for Asked<'_> {
    fn gravity_m_s2(&self, p_m: DVec3, v_m_s: DVec3) -> DVec3 {
        self.0.gravity_m_s2(p_m, v_m_s)
    }

    fn air_density_kg_m3(&self, p_m: DVec3) -> f64 {
        self.0.air_density_kg_m3(p_m)
    }

    fn above_water_m(&self, p_m: DVec3) -> Option<f64> {
        self.0.above_water_m(p_m)
    }

    fn above_ground_m(&self, p_m: DVec3) -> f64 {
        self.1.borrow_mut().push(p_m);
        self.0.above_ground_m(p_m)
    }
}

/// Straight on and in a steady turn the points are off by less than a tile of ground, which the
/// engine makes at least a 32nd of the distance wide.
#[test]
fn the_ground_is_asked_for_where_it_was_foretold() {
    for turn in [0.0, 1.0] {
        let site = Site::planet();
        let mut physics = Physics::new();
        let id = physics.add_ship(boxy(), site.above(150.0));
        assert!(physics.looks_ahead(id, 1..9, DT_S).is_empty());
        let controls = physics.controls_mut(id).unwrap();
        (controls.engines, controls.computer) = (true, true);
        (controls.ahead, controls.turn) = (1.0, turn);
        for _ in 0..1_200 {
            physics.step(DT_S, &site);
        }
        let foretold = physics.looks_ahead(id, 9..13, DT_S);
        assert_eq!(foretold.len(), if turn == 0.0 { 8 } else { 16 });
        let asked = Asked(&site, std::cell::RefCell::default());
        for step in 1..13 {
            if step == 9 {
                asked.1.borrow_mut().clear();
            }
            physics.step(DT_S, &asked);
        }
        let asked = asked.1.into_inner();
        let mut far_m = 0.0_f64;
        for (at_m, away_m) in foretold {
            let off = asked.iter().map(|p| {
                let off = *p - at_m;
                (off - site.up() * off.dot(site.up())).length()
            });
            let off_m = off.fold(f64::INFINITY, f64::min);
            assert!(
                off_m < 0.5 + away_m / 32.0,
                "{off_m} m off, {away_m} m away"
            );
            far_m = far_m.max(away_m);
        }
        assert!(far_m > 30.0, "{far_m}");
    }
}
