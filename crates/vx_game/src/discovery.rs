//! Discovery in game (D70): which landmarks the player has sighted and found this session.
//!
//! A landmark is sighted once its top lies within its sight range from the eye, straight and not
//! along the ground, so that a ship in orbit does not sight what lies far below it (the horizon
//! at the eye's height and the form's top, the air's range and the angle it subtends,
//! [`vx_worldgen::DiscoveryEntry::sight_range_m`]) and a line of sight to its top clears the
//! atlas ground; it then shows as a faint marker on the compass and on screen with its name and
//! distance. It is found once the player is inside its footprint, near the ground: it becomes a
//! named waypoint and the HUD shows a short notice. The state lasts for the session; saving it
//! waits for persistence (M10).
//!
//! Cost on the main thread (rule 3, the HUD's 0.1 ms): a distance test per landmark per frame
//! (a few hundred at most) and line of sight tests for at most [`SIGHT_TESTS_PER_FRAME`]
//! landmarks per frame, each [`SIGHT_SAMPLES`] atlas lookups (Catmull-Rom on the elevation, no
//! voxels, no locks).

use std::sync::Arc;

use glam::DVec3;
use vx_engine::{BenchLine, fixed};
use vx_worldgen::{Discovery, DiscoveryEntry, PlanetAtlas};

/// Line of sight tests per frame; candidates take turns.
pub const SIGHT_TESTS_PER_FRAME: usize = 4;
/// Atlas samples along one line of sight.
pub const SIGHT_SAMPLES: usize = 16;
/// The last share of a line of sight lies on the form itself and is not tested.
const SIGHT_FORM_SHARE: f64 = 0.1;
/// The ground may stand this many metres above a sampled line before it hides the form: the
/// atlas blurs the near ground, and a ridge must hide the form clearly.
const SIGHT_TOLERANCE_M: f64 = 20.0;
/// Most metres above the form's top from which arriving over its footprint finds it: a flight
/// at cruising height passes over without landing.
pub const FOUND_ABOVE_TOP_M: f64 = 1_500.0;
/// Seconds a notice stays on the HUD.
pub const NOTICE_S: f64 = 6.0;

/// Where a landmark stands in the session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Seen {
    #[default]
    Unseen,
    Sighted,
    Found,
}

/// What changed this frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Sighted(u32),
    Found(u32),
}

/// A short line on the HUD.
#[derive(Debug, Clone, PartialEq)]
pub struct Notice {
    pub text: String,
    pub found: bool,
    pub until_s: f64,
}

/// The session's discovery state over a planet's [`Discovery`] table.
pub struct DiscoveryState {
    table: Arc<Discovery>,
    seen: Vec<Seen>,
    /// Sighted and found landmark ids in the order they happened.
    order: Vec<u32>,
    cursor: usize,
    notices: Vec<Notice>,
    /// Whether the list of sighted and found landmarks is open (L).
    pub show_list: bool,
    /// Time spent in [`DiscoveryState::update`], for the BENCH-DISCOVERY line.
    update_us_sum: f64,
    update_us_max: f64,
    updates: u64,
    /// Time spent gathering the HUD's landmark markers (sum, maximum, count), from `&self`.
    hud_us: std::cell::Cell<(f64, f64, u64)>,
}

impl DiscoveryState {
    pub fn new(table: Arc<Discovery>) -> Self {
        let n = table.entries().len();
        Self {
            table,
            seen: vec![Seen::Unseen; n],
            order: Vec::new(),
            cursor: 0,
            notices: Vec::new(),
            show_list: false,
            update_us_sum: 0.0,
            update_us_max: 0.0,
            updates: 0,
            hud_us: std::cell::Cell::new((0.0, 0.0, 0)),
        }
    }

    /// Records the time the HUD spent on the landmarks this frame.
    pub fn record_hud_us(&self, us: f64) {
        let (sum, max, n) = self.hud_us.get();
        self.hud_us.set((sum + us, max.max(us), n + 1));
    }

    /// The BENCH-DISCOVERY line: the landmarks sighted and found, and the time spent on them in
    /// microseconds.
    pub fn bench_line(&self) -> BenchLine {
        let (sighted, found) = self.counts();
        let (hud_us_sum, hud_us_max, hud_updates) = self.hud_us.get();
        let mean = |sum: f64, n: u64| sum / n.max(1) as f64;
        let mut line = BenchLine::new("BENCH-DISCOVERY");
        line.push("landmarks", self.table.entries().len())
            .push("sighted", sighted)
            .push("found", found)
            .push(
                "update_us_mean",
                fixed(mean(self.update_us_sum, self.updates), 2),
            )
            .push("update_us_max", fixed(self.update_us_max, 2))
            .push("hud_us_mean", fixed(mean(hud_us_sum, hud_updates), 2))
            .push("hud_us_max", fixed(hud_us_max, 2));
        line
    }

    pub fn table(&self) -> &Discovery {
        &self.table
    }

    #[cfg(test)]
    pub fn seen(&self, id: u32) -> Seen {
        self.seen.get(id as usize).copied().unwrap_or_default()
    }

    /// Sighted and found entries in the order they happened.
    pub fn log(&self) -> impl Iterator<Item = (&DiscoveryEntry, Seen)> {
        self.order
            .iter()
            .map(|&id| (&self.table.entries()[id as usize], self.seen[id as usize]))
    }

    pub fn counts(&self) -> (usize, usize) {
        let sighted = self.seen.iter().filter(|s| **s == Seen::Sighted).count();
        let found = self.seen.iter().filter(|s| **s == Seen::Found).count();
        (sighted, found)
    }

    /// The newest notice still showing at `now_s`, with its remaining share of time.
    pub fn notice(&self, now_s: f64) -> Option<(&Notice, f64)> {
        self.notices
            .iter()
            .rev()
            .find(|n| n.until_s > now_s)
            .map(|n| (n, ((n.until_s - now_s) / NOTICE_S).clamp(0.0, 1.0)))
    }

    /// Advances the state for an eye at the body fixed `eye_m` at `now_s` session seconds.
    pub fn update(&mut self, eye_m: DVec3, atlas: &PlanetAtlas, now_s: f64) -> Vec<Event> {
        let begin = std::time::Instant::now();
        let mut events = Vec::new();
        let radius_m = self.table.radius_m();
        let air_m = self.table.atmosphere_m();
        let eye_r = eye_m.length();
        if eye_r <= 0.0 || self.seen.is_empty() {
            return events;
        }
        let eye_dir = eye_m / eye_r;
        let eye_h = eye_r - radius_m;
        let n = self.seen.len();
        let mut tests = 0;
        for step in 0..n {
            let id = (self.cursor + step) % n;
            let e = &self.table.entries()[id];
            let state = self.seen[id];
            if state == Seen::Found {
                continue;
            }
            let arc_m = radius_m * eye_dir.cross(e.dir).length().atan2(eye_dir.dot(e.dir));
            if arc_m <= e.footprint_m && eye_h <= e.top_m() + FOUND_ABOVE_TOP_M {
                self.mark(id as u32, Seen::Found, now_s);
                events.push(Event::Found(id as u32));
                continue;
            }
            if state == Seen::Sighted || tests >= SIGHT_TESTS_PER_FRAME {
                continue;
            }
            let range = e.sight_range_m(radius_m, air_m, eye_h);
            let top = e.dir * (radius_m + e.top_m());
            if eye_m.distance(top) > range {
                continue;
            }
            tests += 1;
            self.cursor = (id + 1) % n;
            if clear_sight(atlas, eye_m, e, radius_m) {
                self.mark(id as u32, Seen::Sighted, now_s);
                events.push(Event::Sighted(id as u32));
            }
        }
        let us = begin.elapsed().as_secs_f64() * 1.0e6;
        self.update_us_sum += us;
        self.update_us_max = self.update_us_max.max(us);
        self.updates += 1;
        events
    }

    fn mark(&mut self, id: u32, to: Seen, now_s: f64) {
        let i = id as usize;
        if self.seen[i] == Seen::Unseen {
            self.order.push(id);
        }
        self.seen[i] = to;
        let e = &self.table.entries()[i];
        let (text, found) = match to {
            Seen::Found => (format!("Found {}", e.name), true),
            Seen::Sighted => (format!("Sighted {}", e.name), false),
            Seen::Unseen => return,
        };
        self.notices.retain(|n| n.until_s > now_s);
        self.notices.push(Notice {
            text,
            found,
            until_s: now_s + NOTICE_S,
        });
    }
}

/// Whether a straight line from the eye to the form's top clears the atlas ground (the sea
/// counts as ground) at [`SIGHT_SAMPLES`] points, the last stretch on the form excepted. A line
/// below the horizon dips under the sea level at its middle, so the horizon needs no own test.
pub fn clear_sight(atlas: &PlanetAtlas, eye_m: DVec3, e: &DiscoveryEntry, radius_m: f64) -> bool {
    let top = e.dir * (radius_m + e.top_m().max(e.base_m.max(0.0) + 1.0));
    (1..SIGHT_SAMPLES).all(|k| {
        let t = k as f64 / SIGHT_SAMPLES as f64;
        if t > 1.0 - SIGHT_FORM_SHARE {
            return true;
        }
        let p = eye_m.lerp(top, t);
        let r = p.length();
        r - radius_m + SIGHT_TOLERANCE_M >= atlas.elevation_m(p).max(0.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vx_core::PlanetParams;

    /// On the seed placeholder atlas with a landmark written into it: unseen from the far side
    /// of the planet, sighted from within range with a clear view, found inside the footprint
    /// near the ground, and never found by a flight high over it.
    #[test]
    fn landmarks_are_sighted_in_range_and_found_inside_their_footprint() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 128,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = PlanetAtlas::build(1, &params, 4, &vx_worldgen::AtlasProgress::default());
        let table = Arc::new(Discovery::new(&atlas, &params, 1));
        assert!(!table.is_empty(), "seed 1 has monoliths");
        let e = table.ranked().next().cloned().expect("a landmark");
        let r = params.radius_m();
        let mut state = DiscoveryState::new(Arc::clone(&table));
        // The antipode.
        let far = -e.dir * (r + 100.0);
        assert!(state.update(far, &atlas, 0.0).is_empty());
        // High over it at 20 km: within range of the air and the horizon, not found.
        let high = e.dir * (r + e.top_m() + 20_000.0);
        let events = state.update(high, &atlas, 1.0);
        assert!(events.contains(&Event::Sighted(e.id)), "{events:?}");
        assert_eq!(state.seen(e.id), Seen::Sighted);
        assert_eq!(state.notice(1.5).map(|(n, _)| n.found), Some(false));
        // On the ground inside the footprint.
        let at = e.dir * (r + e.base_m.max(0.0) + 2.0);
        let events = state.update(at, &atlas, 2.0);
        assert_eq!(events, vec![Event::Found(e.id)]);
        assert_eq!(state.seen(e.id), Seen::Found);
        assert!(
            state
                .notice(2.0 + NOTICE_S - 0.1)
                .is_some_and(|(n, _)| n.found)
        );
        assert!(state.notice(2.0 + NOTICE_S + 0.1).is_none());
        // Found only once.
        assert!(state.update(at, &atlas, 3.0).is_empty());
        assert_eq!(state.log().count(), 1);
    }

    /// Over the shipped size of planet: from an orbit nothing below is sighted. On foot and in low
    /// flight a landmark is sighted from as far as along the ground.
    #[test]
    fn an_orbit_sights_nothing_and_low_flight_sights_as_far_as_ever() {
        let mut params = PlanetParams::default().with_radius_km(300.0);
        params.atlas.cells_per_face = 128;
        let atlas = PlanetAtlas::build(12, &params, 4, &vx_worldgen::AtlasProgress::default());
        let table = Arc::new(Discovery::new(&atlas, &params, 12));
        assert!(table.entries().len() > 10);
        let r = params.radius_m();
        let seen_from = |eye: DVec3, id: u32| {
            let mut state = DiscoveryState::new(Arc::clone(&table));
            // Every landmark has its turn.
            for frame in 0..table.entries().len() {
                state.update(eye, &atlas, frame as f64);
            }
            (state.seen(id), state.log().count())
        };
        let mut sighted = 0;
        for e in table.entries() {
            assert_eq!(seen_from(e.dir * (r + 40_000.0), e.id).1, 0, "{}", e.name);
            for (height_m, share) in [(2.0, 0.5), (2.0, 0.95), (2.0, 1.05), (300.0, 0.95)] {
                let base_m = e.base_m.max(0.0);
                let range = e.sight_range_m(r, table.atmosphere_m(), base_m + height_m);
                let arc_m = share * range;
                let dir = (e.dir + e.dir.any_orthonormal_vector() * (arc_m / r).tan()).normalize();
                let eye = dir * (r + atlas.elevation_m(dir).max(0.0) + height_m);
                let range = e.sight_range_m(r, table.atmosphere_m(), eye.length() - r);
                let wanted = if arc_m <= e.footprint_m {
                    Seen::Found
                } else if arc_m <= range && clear_sight(&atlas, eye, e, r) {
                    Seen::Sighted
                } else {
                    Seen::Unseen
                };
                sighted += u32::from(wanted == Seen::Sighted);
                let seen = seen_from(eye, e.id).0;
                assert_eq!(seen, wanted, "{} from {arc_m:.0} m", e.name);
            }
        }
        assert!(sighted > 10, "{sighted}");
    }

    /// Scripts read the keys and compare them between runs, so they and their order are pinned.
    #[test]
    fn the_bench_line_keeps_its_keys_in_order() {
        let mut params = PlanetParams::default();
        params.atlas.cells_per_face = 64;
        let atlas = PlanetAtlas::placeholder(1, &params);
        let state = DiscoveryState::new(Arc::new(Discovery::new(&atlas, &params, 1)));
        state.record_hud_us(3.0);
        state.record_hud_us(1.0);
        let line = state.bench_line();
        assert_eq!(line.tag(), "BENCH-DISCOVERY");
        assert_eq!(
            line.keys().collect::<Vec<_>>().join(" "),
            "landmarks sighted found update_us_mean update_us_max hud_us_mean hud_us_max"
        );
        let text = line.to_string();
        assert!(
            text.contains(" update_us_mean=0.00 update_us_max=0.00 "),
            "{text}"
        );
        assert!(
            text.ends_with(" hud_us_mean=2.00 hud_us_max=3.00"),
            "{text}"
        );
    }

    /// The line of sight test: the form is hidden from behind the horizon and visible from
    /// above.
    #[test]
    fn the_horizon_hides_a_form() {
        let params = PlanetParams::default();
        let atlas = PlanetAtlas::placeholder(1, &params);
        let r = params.radius_m();
        let e = DiscoveryEntry {
            id: 0,
            kind: vx_worldgen::LandmarkKind::Monolith,
            dir: DVec3::X,
            footprint_m: 1_000.0,
            base_m: atlas.elevation_m(DVec3::X).max(0.0),
            name: "Test Dome".into(),
            rank: 1,
            remark: vx_worldgen::Remarkability {
                rise_m: 400.0,
                depth_m: 0.0,
                relief_m: 400.0,
                surroundings_m: 0.0,
                contrast: 1.0,
                kind_count: 1,
                rarity: 1.0,
                recipe_share: 1.0,
                visibility_m: 20_000.0,
                compounds: 0,
                score: 50.0,
            },
        };
        // 200 km away along the surface at 10 m: far behind the horizon (about 25 km).
        let behind = (DVec3::X + DVec3::Z * (200_000.0 / r)).normalize();
        let low = behind * (r + atlas.elevation_m(behind).max(0.0) + 10.0);
        assert!(!clear_sight(&atlas, low, &e, r));
        let above = DVec3::X * (r + 30_000.0);
        assert!(clear_sight(&atlas, above, &e, r));
    }
}
