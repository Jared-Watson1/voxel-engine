//! Where an asset stands and where it is seen from: flat, dry, open ground near the start, the
//! sun on the side that shows, and the whole of it in the picture.

use glam::{DQuat, DVec3};
use vx_core::Pose;
use vx_engine::geometry::{radial_up, tangent_axes};
use vx_engine::ship::level_pose;
use vx_engine::ship::model::ShipModel;
use vx_worldgen::{Flora, PlanetSampler};

/// Ground this flat is good enough.
const FLAT_DEG: f64 = 3.0;
/// The search ends here.
const REACH_M: f64 = 2_500.0;
/// The mean distance of the places tried.
const SPACING_M: f64 = 20.0;
/// Of this many good places the one with the least fall under the asset is taken.
const GOOD_ENOUGH: usize = 6;
/// Tree cover, 0 to 1, that still counts as open.
const OPEN: f64 = 0.02;
/// Trees around a place or a hidden view weigh as much as this much more slope.
const HIDDEN_DEG: f64 = 4.0;
/// The view comes from this far beside the sun, so that faces differ.
const BESIDE_SUN_RAD: f64 = 0.6;
/// Eye height over the ground.
pub const EYE_M: f64 = 1.7;
/// Share of the picture the asset may fill.
const FILL: f64 = 0.85;

/// What the search asks of a planet, along unit directions.
pub trait Land {
    fn radius_m(&self) -> f64;
    /// Of the ground over the radius.
    fn height_m(&self, dir: DVec3) -> f64;
    /// Under water or on its brink.
    fn wet(&self, dir: DVec3) -> bool;
    /// Trees, 0 to 1.
    fn cover(&self, dir: DVec3) -> f64;
}

impl Land for (&PlanetSampler, &Flora) {
    fn radius_m(&self) -> f64 {
        self.0.radius_m()
    }

    fn height_m(&self, dir: DVec3) -> f64 {
        self.0.height_m(dir)
    }

    fn wet(&self, dir: DVec3) -> bool {
        let height_m = self.0.height_m(dir);
        height_m < 1.0
            || self
                .0
                .water_level_m(dir)
                .is_some_and(|w| w > height_m - 0.5)
            || self.0.river_at(dir).is_some_and(|r| r.depth_m > -0.5)
    }

    fn cover(&self, dir: DVec3) -> f64 {
        self.1.describe(self.0, dir).tree_cover
    }
}

/// The box around an asset at rest, with the soles of its legs, if it has any, as its lowest side.
#[derive(Debug, Clone, Copy)]
pub struct Bounds {
    pub low: DVec3,
    pub high: DVec3,
}

impl Bounds {
    pub fn of(model: &ShipModel) -> Self {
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

    fn middle(&self) -> DVec3 {
        0.5 * (self.low + self.high)
    }

    fn corners(&self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            let pick = |k: usize| {
                if i >> k & 1 == 0 {
                    self.low[k]
                } else {
                    self.high[k]
                }
            };
            DVec3::new(pick(0), pick(1), pick(2))
        })
    }
}

/// The view: half its width and height over the distance.
#[derive(Debug, Clone, Copy)]
pub struct Lens {
    pub half_width: f64,
    pub half_height: f64,
}

impl Lens {
    /// Whether everything in `points` is in the picture of an eye that looks at `at`.
    fn holds(&self, eye: DVec3, at: DVec3, points: &[DVec3]) -> bool {
        let ahead = (at - eye).normalize_or(DVec3::X);
        let right = ahead.cross(radial_up(eye)).normalize_or(DVec3::Y);
        let up = right.cross(ahead);
        points.iter().all(|p| {
            let v = *p - eye;
            let depth = v.dot(ahead) * FILL;
            depth > 0.0
                && v.dot(right).abs() <= depth * self.half_width
                && v.dot(up).abs() <= depth * self.half_height
        })
    }
}

/// A place for an asset, and one to see it from.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub pose: Pose,
    /// The ground under the eye.
    pub stand_m: DVec3,
    /// The middle of the asset.
    pub middle_m: DVec3,
    /// The steepest ground under it.
    pub slope_deg: f64,
    /// How much the ground falls from one side of it to the other.
    pub fall_m: f64,
    /// Neither water nor trees around it, and nothing in the way of the view.
    pub open: bool,
}

impl Site {
    /// What is wrong with it, as degrees of slope.
    fn fault_deg(&self) -> f64 {
        self.slope_deg.max(FLAT_DEG) + if self.open { 0.0 } else { HIDDEN_DEG }
    }
}

/// The search for one asset.
pub struct Search<'a, L> {
    pub land: &'a L,
    pub bounds: Bounds,
    /// To the sun at the start.
    pub sun: DVec3,
    pub lens: Lens,
}

impl<L: Land> Search<'_, L> {
    /// The best of the first good places around `start`, else the flattest, where a place in the
    /// open counts as flatter by [`HIDDEN_DEG`].
    pub fn run(&self, start: DVec3) -> Site {
        let start = radial_up(start);
        let (east, north) = tangent_axes(start);
        let count = (REACH_M / SPACING_M).powi(2) as u32;
        let mut good: Vec<Site> = Vec::new();
        let mut fallback: Option<Site> = None;
        for i in 0..count {
            // A sunflower's seeds: even, from the middle outwards.
            let turn = f64::from(i) * 2.399_963;
            let r = SPACING_M * f64::from(i).sqrt();
            let there = start * self.land.radius_m() + (east * turn.cos() + north * turn.sin()) * r;
            let least = fallback.map_or(f64::INFINITY, |s| s.fault_deg());
            let Some(site) = self.at(start, radial_up(there), least) else {
                continue;
            };
            if site.open && site.slope_deg <= FLAT_DEG {
                good.push(site);
                if good.len() == GOOD_ENOUGH {
                    break;
                }
            } else if site.fault_deg() < least {
                fallback = Some(site);
            }
        }
        let best = good
            .into_iter()
            .min_by(|a, b| a.fall_m.total_cmp(&b.fall_m));
        // Water all round: the start, whatever it is.
        best.or(fallback)
            .unwrap_or_else(|| self.stand(start, start, 0.0).0)
    }

    /// The asset at `dir`; `None` in water, or where it is too steep to matter: over
    /// [`FLAT_DEG`] and over `least_deg`, the best fallback until now, is not looked at closely.
    fn at(&self, start: DVec3, dir: DVec3, least_deg: f64) -> Option<Site> {
        if self.land.wet(dir) || self.grade_deg(dir) > 1.5 * least_deg.max(FLAT_DEG) {
            return None;
        }
        let (site, wet) = self.stand(start, dir, 0.0);
        if wet || site.slope_deg > FLAT_DEG && site.slope_deg >= least_deg {
            return None;
        }
        // The other side of the sun does as well, when something is in the way.
        [0.0, -2.0 * BESIDE_SUN_RAD, 0.5, -2.0 * BESIDE_SUN_RAD - 0.5]
            .into_iter()
            .map(|turn| self.stand(start, dir, turn).0)
            .find(|site| self.clear(site))
            .map(|site| Site { open: true, ..site })
            .or(Some(site))
    }

    /// The slope across the middle of the asset, a cheap first look. A slope between the two
    /// directions measured later is up to 1.41 times the steeper of them.
    fn grade_deg(&self, dir: DVec3) -> f64 {
        let (east, north) = tangent_axes(dir);
        let size = self.bounds.high - self.bounds.low;
        let half = 0.5 * size.x.min(size.z);
        let height = |way: DVec3| {
            let p = dir * self.land.radius_m() + way * half;
            self.land.height_m(radial_up(p))
        };
        let rise = |way: DVec3| (height(way) - height(-way)) / (2.0 * half);
        rise(east).hypot(rise(north)).atan().to_degrees()
    }

    fn ground(&self, p: DVec3) -> DVec3 {
        let dir = radial_up(p);
        dir * (self.land.radius_m() + self.land.height_m(dir))
    }

    /// The asset on the ground at `dir`, seen from beside the sun, `turn_rad` further round; and
    /// whether a part of it stands in water.
    fn stand(&self, start: DVec3, dir: DVec3, turn_rad: f64) -> (Site, bool) {
        // The sun's bearing at the start holds here too: the clock is set to the same hour.
        let (east, north) = tangent_axes(start);
        let (x, y) = (self.sun.dot(east), self.sun.dot(north));
        let (east, north) = tangent_axes(dir);
        let to_sun = (east * x + north * y).normalize_or(east);
        let from = DQuat::from_axis_angle(dir, BESIDE_SUN_RAD + turn_rad) * to_sun;
        // Seen from ahead and starboard, a little more from the side.
        let bow = DQuat::from_axis_angle(dir, 0.9) * from;

        let middle = self.bounds.middle();
        let flat = level_pose(dir * self.land.radius_m(), bow);
        let origin = flat.point_out(-middle.with_y(0.0));
        // Samples at most 3 m apart, with their neighbours the slope.
        let size = self.bounds.high - self.bounds.low;
        let n = |length: f64| (length / 3.0).ceil().clamp(2.0, 24.0) as usize;
        let (nx, nz) = (n(size.x), n(size.z));
        let mut wet = false;
        let heights: Vec<f64> = (0..=nz)
            .flat_map(|k| (0..=nx).map(move |i| (i, k)))
            .map(|(i, k)| {
                let share = DVec3::new(i as f64 / nx as f64, 0.0, k as f64 / nz as f64);
                let p = (self.bounds.low + size * share).with_y(0.0);
                let dir = radial_up(origin + flat.dir_out(p));
                wet |= (i % nx == 0 && k % nz == 0) && self.land.wet(dir);
                self.land.height_m(dir)
            })
            .collect();
        let mut rise: f64 = 0.0;
        for k in 0..=nz {
            for i in 0..=nx {
                let h = heights[k * (nx + 1) + i];
                if i < nx {
                    rise = rise.max((heights[k * (nx + 1) + i + 1] - h).abs() * nx as f64 / size.x);
                }
                if k < nz {
                    rise =
                        rise.max((heights[(k + 1) * (nx + 1) + i] - h).abs() * nz as f64 / size.z);
                }
            }
        }
        let highest = heights.iter().copied().fold(f64::MIN, f64::max);
        let lowest = heights.iter().copied().fold(f64::MAX, f64::min);

        let origin = radial_up(origin) * (self.land.radius_m() + highest - self.bounds.low.y);
        let pose = level_pose(origin, bow);
        let middle_m = pose.point_out(middle);
        let corners = self.bounds.corners().map(|c| pose.point_out(c));
        // Away until all of it is in the picture.
        let mut away = 0.5 * size.with_y(0.0).length() + 2.0;
        let eye = |away: f64| {
            let ground = self.ground(middle_m + from * away);
            ground + radial_up(ground) * EYE_M
        };
        while away < 400.0 && !self.lens.holds(eye(away), middle_m, &corners) {
            away += 1.0;
        }
        let site = Site {
            pose,
            stand_m: self.ground(middle_m + from * away),
            middle_m,
            slope_deg: rise.atan().to_degrees(),
            fall_m: highest - lowest,
            open: false,
        };
        (site, wet)
    }

    /// Whether the site is open, and the ground between it and the eye low and dry.
    fn clear(&self, site: &Site) -> bool {
        let eye = site.stand_m + radial_up(site.stand_m) * EYE_M;
        let foot = self.ground(site.middle_m);
        let between = (0..=8).map(|i| foot.lerp(site.stand_m, f64::from(i) / 8.0));
        let in_the_way = between.clone().any(|p| {
            let dir = radial_up(p);
            let share = (p - site.stand_m).length() / (foot - site.stand_m).length().max(1.0);
            // The line from the eye to the asset's foot; the grass is up to half a metre high.
            let line = eye.lerp(foot + dir * 0.5, share);
            self.land.wet(dir) || self.ground(p).length() > line.length() + 0.3
        });
        if in_the_way {
            return false;
        }
        let (east, north) = tangent_axes(radial_up(foot));
        let round = (0..8).map(|i| {
            let a = f64::from(i) * std::f64::consts::FRAC_PI_4;
            foot + (east * a.cos() + north * a.sin()) * (foot - site.stand_m).length()
        });
        between
            .step_by(2)
            .chain(round)
            .all(|p| self.land.cover(radial_up(p)) <= OPEN)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The size of an outpost on a slab.
    const OUTPOST: Bounds = Bounds {
        low: DVec3::new(-17.25, 0.0, -13.25),
        high: DVec3::new(17.25, 12.6, 13.25),
    };
    const LENS: Lens = Lens {
        half_width: 0.9,
        half_height: 0.5,
    };
    const R: f64 = 10_000.0;

    /// Slopes by the way north of the start, a lake at it and a forest to the east.
    struct Coast {
        flat_from_m: f64,
        rise: f64,
    }

    fn start() -> DVec3 {
        DVec3::new(0.6, 0.48, 0.64)
    }

    fn east_north(dir: DVec3) -> (f64, f64) {
        let (east, north) = tangent_axes(start());
        (dir.dot(east) * R, dir.dot(north) * R)
    }

    impl Land for Coast {
        fn radius_m(&self) -> f64 {
            R
        }
        fn height_m(&self, dir: DVec3) -> f64 {
            let (_, north) = east_north(dir);
            10.0 + self.rise * north.min(self.flat_from_m)
        }
        fn wet(&self, dir: DVec3) -> bool {
            let (east, north) = east_north(dir);
            east.hypot(north) < 60.0
        }
        fn cover(&self, dir: DVec3) -> f64 {
            f64::from(u8::from(east_north(dir).0 > 30.0))
        }
    }

    fn search(land: &Coast) -> Site {
        let (east, north) = tangent_axes(start());
        Search {
            land,
            bounds: OUTPOST,
            sun: (east + north * 0.2 + start() * 0.4).normalize(),
            lens: LENS,
        }
        .run(start() * R)
    }

    fn look(site: &Site) -> (DVec3, [DVec3; 8]) {
        let eye = site.stand_m + radial_up(site.stand_m) * EYE_M;
        (eye, OUTPOST.corners().map(|c| site.pose.point_out(c)))
    }

    #[test]
    fn the_asset_stands_on_flat_dry_open_ground_in_the_sun() {
        let land = Coast {
            flat_from_m: 200.0,
            rise: 0.2,
        };
        let site = search(&land);
        assert!(site.open && site.slope_deg < FLAT_DEG, "{site:?}");
        let (eye, corners) = look(&site);
        for c in corners {
            let (east, north) = east_north(radial_up(c));
            assert!(east < 30.0 && north > 200.0, "{east} {north}");
            // No corner in the ground, and none in the air over a flat plain.
            let over = c.length() - R - land.height_m(radial_up(c));
            assert!(over > -0.05 && !(0.2..=12.0).contains(&over), "{over}");
        }
        assert!(LENS.holds(eye, site.middle_m, &corners));
        // Seen from the ground, and from the side the sun is on.
        assert!((site.stand_m.length() - R - land.height_m(radial_up(eye))).abs() < 1.0e-6);
        let (east, _) = tangent_axes(start());
        assert!((eye - site.middle_m).normalize().dot(east) > 0.5);
    }

    #[test]
    fn without_flat_ground_it_takes_the_flattest() {
        // 5.7 degrees everywhere.
        let site = search(&Coast {
            flat_from_m: f64::INFINITY,
            rise: 0.1,
        });
        assert!((3.0..6.0).contains(&site.slope_deg), "{site:?}");
        assert!(site.open);
        assert!(site.pose.position_m.is_finite());
    }

    /// The shipped generator at the places the pictures were taken from. Prints for the eye.
    #[test]
    #[ignore = "builds or loads a planet"]
    fn places_on_a_real_planet() {
        use std::sync::Arc;
        use vx_worldgen::{AtlasProgress, PlanetAtlas};
        let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets");
        let text = std::fs::read_to_string(assets.join("config/system.ron")).unwrap();
        let system = vx_universe::SystemConfig::from_ron_str(&text).unwrap();
        let params = system.planet.params.with_radius_km(10.0);
        let dir = PlanetAtlas::default_cache_dir();
        let progress = AtlasProgress::default();
        let (atlas, _) = PlanetAtlas::load_or_build(dir.as_deref(), 7, &params, 4, &progress);
        let sampler = PlanetSampler::new(7, &params, 1.0, Arc::new(atlas));
        let flora = Flora::new(7, &params.flora);
        let land = (&sampler, &flora);
        for (lat, lon) in [
            (34.1277_f64, 84.7024_f64),
            (10.0, 30.0),
            (25.0, 0.0),
            (-40.0, 200.0),
        ] {
            let (lat, lon) = (lat.to_radians(), lon.to_radians());
            let dir = DVec3::new(lat.cos() * lon.cos(), lat.sin(), -lat.cos() * lon.sin());
            let hauler = vx_engine::ship::load(&assets.join("models/hauler")).unwrap();
            for bounds in [Bounds::of(&hauler), OUTPOST] {
                let begin = std::time::Instant::now();
                let (east, _) = tangent_axes(dir);
                let search = Search {
                    land: &land,
                    bounds,
                    sun: (east + dir * 0.5).normalize(),
                    lens: LENS,
                };
                let site = search.run(dir * sampler.radius_m());
                let far = site.middle_m.distance(dir * sampler.radius_m());
                println!(
                    "{:.0} m away, slope {:.1}, fall {:.2} m, open {}, eye {:.0} m off, {:.0} ms",
                    far,
                    site.slope_deg,
                    site.fall_m,
                    site.open,
                    site.middle_m.distance(site.stand_m),
                    begin.elapsed().as_secs_f64() * 1.0e3
                );
            }
        }
    }
}
