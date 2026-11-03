//! The seeded star catalogue (D43): stars fixed in the system axes, so they turn with the
//! planet's rotation in the sky.
//!
//! The catalogue is a pure function of its arguments and uses integer and f64 arithmetic only
//! (no transcendental function, no hash map, no dependence on the thread count; engineering
//! rule 2): every draw is a counter based hash of the seed, the star's index and the attempt, so
//! a star does not depend on the order the others are made in. Directions come from rejection
//! sampling in a cube, thinned by a seeded galactic plane that raises the density in a band;
//! magnitudes from a piecewise linear inverse of the count law (counts grow 3.2 times per
//! magnitude), stratified over the catalogue so every magnitude bin holds its share; temperatures
//! from a table of spectral classes; the illuminance from Pogson's law against the Sun's apparent
//! magnitude by an exact integer power ([`illuminance`]).

use glam::DVec3;

/// One star of the catalogue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Star {
    /// Unit direction towards the star in system axes.
    pub direction: DVec3,
    /// Apparent visual magnitude seen from the system.
    pub magnitude: f64,
    /// Effective temperature, for the colour ([`crate::photometry::star_rgb`]).
    pub temperature_k: f64,
}

/// Apparent visual magnitude of the Sun at 1 AU, where [`illuminance`] is 1.
pub const SUN_APPARENT_MAGNITUDE: f64 = -26.74;
/// Growth of the cumulative star count per magnitude (about `10^0.5` for a uniform population).
pub const COUNT_GROWTH_PER_MAGNITUDE: f64 = 3.2;
/// Magnitudes the count law spans below the limit; brighter draws are clamped to its end.
const MAGNITUDE_SPAN: f64 = 10.0;
/// Knots of the piecewise linear inverse per magnitude (a quarter magnitude apart).
const KNOTS_PER_MAGNITUDE: usize = 4;
/// Extra density at the centre of the galactic band: 1 + this times the density elsewhere.
const GALACTIC_CONTRAST: f64 = 2.0;
/// Half width of the galactic band as the sine of the galactic latitude (about 17.5 degrees).
const GALACTIC_HALF_WIDTH: f64 = 0.3;
/// Draws a direction may take before the last candidate is kept; the acceptance is above a
/// quarter, so the limit is never reached in practice.
const MAX_ATTEMPTS: u64 = 4096;
/// Magnitude step of [`illuminance`]: Pogson's law is evaluated at whole thousandths.
const ILLUMINANCE_STEPS_PER_MAGNITUDE: f64 = 1000.0;
/// `10^(-0.4 / 1000)`, the illuminance ratio of one thousandth of a magnitude, to f64 precision.
const ILLUMINANCE_RATIO_PER_STEP: f64 = 0.999_079_389_984_461_8;

/// Spectral classes of naked eye stars (after the class shares of the Yale Bright Star
/// Catalogue, rounded): the cumulative share and the temperature range of each, drawn uniformly
/// inside its range.
const SPECTRAL_CLASSES: [(f64, f64, f64); 7] = [
    (0.005, 30_000.0, 45_000.0),
    (0.185, 10_000.0, 30_000.0),
    (0.405, 7_500.0, 10_000.0),
    (0.545, 6_000.0, 7_500.0),
    (0.685, 5_200.0, 6_000.0),
    (0.970, 3_700.0, 5_200.0),
    (1.000, 2_400.0, 3_700.0),
];

/// Separates the catalogue's hash stream from other users of the world seed.
const STREAM: u64 = 0x5354_4152_4649_454c;
/// Star index of the draws that place the galactic pole.
const POLE_INDEX: u64 = u64::MAX;

/// Up to `count` stars no fainter than `magnitude_limit` for `seed`, the same on every machine
/// and run. Exactly `count` stars, ordered from the brightest to the faintest.
pub fn catalogue(seed: u64, count: usize, magnitude_limit: f64) -> Vec<Star> {
    let inverse = CountLawInverse::new(magnitude_limit);
    let pole = galactic_pole(seed);
    (0..count)
        .map(|index| star(seed, index as u64, count, &inverse, pole))
        .collect()
}

/// Illuminance of a star of apparent magnitude `magnitude` as a fraction of the Sun's at 1 AU,
/// `10^(-0.4 (m + 26.74))` (Pogson's law), with the magnitude rounded to a thousandth (0.05 %).
/// An integer power by repeated squaring of the ratio of one step, so plain multiplication only.
pub fn illuminance(magnitude: f64) -> f64 {
    let steps = ((magnitude - SUN_APPARENT_MAGNITUDE) * ILLUMINANCE_STEPS_PER_MAGNITUDE).round();
    // 2^26 steps are 67,000 magnitudes, far beyond any f64 result.
    let steps = steps.clamp(-67_108_864.0, 67_108_864.0);
    let power = integer_power(ILLUMINANCE_RATIO_PER_STEP, steps.abs() as u64);
    if steps < 0.0 { 1.0 / power } else { power }
}

/// The galactic pole of `seed`: the band of raised density lies about the plane normal to it.
pub fn galactic_pole(seed: u64) -> DVec3 {
    for attempt in 0..MAX_ATTEMPTS {
        if let Some(direction) = cube_direction(seed, POLE_INDEX, attempt) {
            return direction;
        }
    }
    DVec3::Y
}

fn star(seed: u64, index: u64, count: usize, inverse: &CountLawInverse, pole: DVec3) -> Star {
    // Stratified: star `index` takes the `index`-th of `count` equal slices of the cumulative
    // count, so the count law holds per bin up to one star.
    let u = (index as f64 + unit(seed, index, 0, 0)) / count.max(1) as f64;
    let magnitude = inverse.magnitude(u);
    let mut direction = DVec3::Y;
    for attempt in 0..MAX_ATTEMPTS {
        let Some(candidate) = cube_direction(seed, index, attempt) else {
            continue;
        };
        direction = candidate;
        if unit(seed, index, attempt, 4) * (1.0 + GALACTIC_CONTRAST)
            < galactic_density(candidate.dot(pole))
        {
            break;
        }
    }
    Star {
        direction,
        magnitude,
        temperature_k: temperature_k(unit(seed, index, 0, 5), unit(seed, index, 0, 6)),
    }
}

/// Relative star density at galactic latitude sine `z`: 1 outside the band, rising smoothly to
/// `1 + GALACTIC_CONTRAST` in the plane.
fn galactic_density(z: f64) -> f64 {
    let t = z / GALACTIC_HALF_WIDTH;
    if t * t >= 1.0 {
        return 1.0;
    }
    let s = 1.0 - t * t;
    1.0 + GALACTIC_CONTRAST * s * s
}

/// A uniform unit direction from one draw of a point in the cube, `None` when the point falls
/// outside the unit ball (or too near its centre to normalise well).
fn cube_direction(seed: u64, index: u64, attempt: u64) -> Option<DVec3> {
    let p = DVec3::new(
        2.0 * unit(seed, index, attempt, 1) - 1.0,
        2.0 * unit(seed, index, attempt, 2) - 1.0,
        2.0 * unit(seed, index, attempt, 3) - 1.0,
    );
    let r2 = p.length_squared();
    (r2 > 1.0e-6 && r2 <= 1.0).then(|| p / r2.sqrt())
}

/// Temperature from the class draw `class_u` and the draw `within_u` inside the class.
fn temperature_k(class_u: f64, within_u: f64) -> f64 {
    let (_, lo, hi) = SPECTRAL_CLASSES
        .iter()
        .copied()
        .find(|(share, _, _)| class_u < *share)
        .unwrap_or(SPECTRAL_CLASSES[SPECTRAL_CLASSES.len() - 1]);
    lo + (hi - lo) * within_u
}

/// The inverse of the normalised cumulative count `F(m) = 3.2^(m - limit)` on knots a quarter
/// magnitude apart, linear between them.
struct CountLawInverse {
    /// `(F, m)` at each knot, `F` increasing to 1 at the limit.
    knots: Vec<(f64, f64)>,
}

impl CountLawInverse {
    fn new(magnitude_limit: f64) -> Self {
        let per_knot = COUNT_GROWTH_PER_MAGNITUDE.sqrt().sqrt();
        debug_assert_eq!(KNOTS_PER_MAGNITUDE, 4, "per_knot is the fourth root");
        let n = MAGNITUDE_SPAN as usize * KNOTS_PER_MAGNITUDE;
        let mut knots = vec![(0.0, 0.0); n + 1];
        let mut fraction = 1.0;
        for k in (0..=n).rev() {
            let below = (n - k) as f64 / KNOTS_PER_MAGNITUDE as f64;
            knots[k] = (fraction, magnitude_limit - below);
            fraction /= per_knot;
        }
        Self { knots }
    }

    /// Magnitude at cumulative fraction `u` in `[0, 1]`; below the first knot the brightest
    /// knot's magnitude.
    fn magnitude(&self, u: f64) -> f64 {
        let first = self.knots[0];
        if u <= first.0 {
            return first.1;
        }
        let k = self
            .knots
            .partition_point(|(f, _)| *f < u)
            .min(self.knots.len() - 1);
        let (f0, m0) = self.knots[k - 1];
        let (f1, m1) = self.knots[k];
        m0 + (m1 - m0) * ((u - f0) / (f1 - f0))
    }
}

/// `base^exponent` by repeated squaring: at most two multiplications per bit.
fn integer_power(base: f64, mut exponent: u64) -> f64 {
    let mut result = 1.0;
    let mut square = base;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result *= square;
        }
        square *= square;
        exponent >>= 1;
    }
    result
}

/// SplitMix64's finaliser (Steele, Lea and Flood, "Fast Splittable Pseudorandom Number
/// Generators", OOPSLA 2014).
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A uniform draw in `[0, 1)` for one star, attempt and channel: a pure function of the four.
fn unit(seed: u64, index: u64, attempt: u64, channel: u64) -> f64 {
    let mut h = mix(seed ^ STREAM);
    h = mix(h ^ index.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    h = mix(h ^ attempt.wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ channel);
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn the_catalogue_is_the_same_on_every_call() {
        assert_eq!(catalogue(1, 6000, 6.5), catalogue(1, 6000, 6.5));
    }

    fn bits(stars: &[Star]) -> Vec<[u64; 5]> {
        stars
            .iter()
            .map(|s| {
                [
                    s.direction.x.to_bits(),
                    s.direction.y.to_bits(),
                    s.direction.z.to_bits(),
                    s.magnitude.to_bits(),
                    s.temperature_k.to_bits(),
                ]
            })
            .collect()
    }

    #[test]
    fn the_catalogue_is_bit_identical_across_threads_and_orders() {
        let whole = bits(&catalogue(7, 6000, 6.5));
        // Each thread makes a quarter of the stars, in reverse order, while the others run.
        let inverse = CountLawInverse::new(6.5);
        let pole = galactic_pole(7);
        let parts: Vec<Vec<[u64; 5]>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4u64)
                .map(|part| {
                    let inverse = &inverse;
                    scope.spawn(move || {
                        let stars: Vec<Star> = (part * 1500..(part + 1) * 1500)
                            .rev()
                            .map(|i| star(7, i, 6000, inverse, pole))
                            .collect();
                        bits(&stars)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut joined: Vec<[u64; 5]> = Vec::new();
        for mut part in parts {
            part.reverse();
            joined.extend(part);
        }
        assert_eq!(joined, whole);
        assert_ne!(bits(&catalogue(8, 6000, 6.5)), whole, "the seed matters");
    }

    #[test]
    fn the_catalogue_holds_unit_directions_within_the_limit() {
        let stars = catalogue(1, 6000, 6.5);
        assert_eq!(stars.len(), 6000);
        for star in &stars {
            assert!((star.direction.length() - 1.0).abs() < 1.0e-12);
            assert!(star.magnitude <= 6.5);
            assert!(star.temperature_k > 1000.0);
        }
        assert!(stars.windows(2).all(|w| w[0].magnitude <= w[1].magnitude));
        let brightest = stars[0].magnitude;
        assert!((-3.6..0.5).contains(&brightest), "{brightest}");
    }

    #[test]
    fn the_catalogue_works_at_the_ends_of_its_ranges() {
        assert!(catalogue(3, 0, 6.5).is_empty());
        let one = catalogue(3, 1, 6.5);
        assert_eq!(one.len(), 1);
        for (count, limit) in [(50_000, 6.5), (6000, 0.0), (6000, 10.0), (1, 0.0)] {
            let stars = catalogue(3, count, limit);
            assert_eq!(stars.len(), count);
            assert!(stars.iter().all(|s| s.magnitude <= limit
                && s.magnitude >= limit - MAGNITUDE_SPAN
                && s.direction.is_finite()
                && (s.direction.length() - 1.0).abs() < 1.0e-12));
        }
    }

    #[test]
    fn counts_grow_three_point_two_times_per_magnitude() {
        for (seed, count, limit) in [(1, 6000, 6.5), (2, 50_000, 6.5), (3, 6000, 9.0)] {
            let stars = catalogue(seed, count, limit);
            let mut bins = [0usize; 10];
            for s in &stars {
                let below = ((limit - s.magnitude).floor() as usize).min(bins.len() - 1);
                bins[below] += 1;
            }
            // Bins with at least 100 stars; the expected share of bin `k` below the limit is
            // `3.2^-k (1 - 1/3.2)`.
            let mut checked = 0;
            for (k, &n) in bins.iter().enumerate() {
                let expected = count as f64
                    * COUNT_GROWTH_PER_MAGNITUDE.powi(-(k as i32))
                    * (1.0 - 1.0 / COUNT_GROWTH_PER_MAGNITUDE);
                if expected < 100.0 {
                    continue;
                }
                checked += 1;
                let ratio = n as f64 / expected;
                eprintln!("seed {seed}, count {count}, bin {k}: {n} stars, {ratio:.4} of the law");
                assert!(
                    (ratio - 1.0).abs() < 0.1,
                    "seed {seed}, bin {k}: {n} against {expected:.0}"
                );
            }
            assert!(checked >= 3, "{checked} bins checked");
            // Consecutive bins in the same ratio.
            for k in 0..3 {
                let growth = bins[k] as f64 / bins[k + 1] as f64;
                assert!(
                    (growth / COUNT_GROWTH_PER_MAGNITUDE - 1.0).abs() < 0.1,
                    "{growth}"
                );
            }
        }
    }

    /// Equal area cells outside the galactic band: four slices uniform in the sine of the
    /// latitude per hemisphere (Archimedes) times the eight octants of longitude found by signs
    /// and one comparison, 64 cells.
    fn cell(direction: DVec3, pole: DVec3) -> Option<usize> {
        let z = direction.dot(pole);
        if z.abs() <= GALACTIC_HALF_WIDTH {
            return None;
        }
        let x_axis = pole.any_orthonormal_vector();
        let y_axis = pole.cross(x_axis);
        let (x, y) = (direction.dot(x_axis), direction.dot(y_axis));
        let octant =
            usize::from(x < 0.0) * 4 + usize::from(y < 0.0) * 2 + usize::from(x.abs() < y.abs());
        let t = (z.abs() - GALACTIC_HALF_WIDTH) / (1.0 - GALACTIC_HALF_WIDTH);
        let slice = ((t * 4.0) as usize).min(3);
        Some(usize::from(z < 0.0) * 32 + slice * 8 + octant)
    }

    #[test]
    fn the_sky_is_uniform_away_from_the_galactic_plane_and_denser_in_it() {
        for seed in [1, 2, 3] {
            let stars = catalogue(seed, 50_000, 6.5);
            let pole = galactic_pole(seed);
            let mut cells = [0usize; 64];
            let mut band = 0usize;
            for s in &stars {
                match cell(s.direction, pole) {
                    Some(c) => cells[c] += 1,
                    None => band += 1,
                }
            }
            let outside: usize = cells.iter().sum();
            let expected = outside as f64 / 64.0;
            let chi2: f64 = cells
                .iter()
                .map(|&n| (n as f64 - expected).powi(2) / expected)
                .sum();
            let share = band as f64 / stars.len() as f64;
            eprintln!("seed {seed}: chi square {chi2:.1} over 64 cells, band share {share:.3}");
            // 63 degrees of freedom: the 99.9 % quantile is about 103.4.
            assert!(chi2 < 103.4, "seed {seed}: chi square {chi2:.1}");
            // The band holds 30 % of the sphere; with the density raised it holds more, near the
            // 47 % of the profile's integral.
            assert!(
                (0.43..0.51).contains(&share),
                "seed {seed}: band share {share}"
            );
        }
    }

    #[test]
    fn temperatures_follow_the_class_table() {
        let stars = catalogue(5, 50_000, 6.5);
        let share = |lo: f64, hi: f64| {
            stars
                .iter()
                .filter(|s| (lo..hi).contains(&s.temperature_k))
                .count() as f64
                / stars.len() as f64
        };
        assert!((share(3700.0, 5200.0) - 0.285).abs() < 0.01, "K stars");
        assert!((share(10_000.0, 30_000.0) - 0.18).abs() < 0.01, "B stars");
        assert!(
            stars
                .iter()
                .all(|s| (2400.0..=45_000.0).contains(&s.temperature_k))
        );
    }

    #[test]
    fn illuminance_follows_pogsons_law() {
        assert_eq!(illuminance(SUN_APPARENT_MAGNITUDE), 1.0);
        for m in [-26.74, -12.7, -1.46, 0.0, 0.03, 1.0, 3.3, 6.5, 10.0] {
            let exact = 10f64.powf(-0.4 * (m - SUN_APPARENT_MAGNITUDE));
            let got = illuminance(m);
            assert!(
                (got / exact - 1.0).abs() < 5.0e-4,
                "{m}: {got} against {exact}"
            );
        }
        // Five magnitudes are a factor of 100.
        assert!((illuminance(1.0) / illuminance(6.0) / 100.0 - 1.0).abs() < 1.0e-9);
        assert!((illuminance(-30.0) / 10f64.powf(-0.4 * (-30.0 + 26.74)) - 1.0).abs() < 5.0e-4);
        assert!((ILLUMINANCE_RATIO_PER_STEP / 10f64.powf(-0.4e-3) - 1.0).abs() < 1.0e-15);
    }

    /// Float functions whose results may differ between platforms or libm versions, the list of
    /// the determinism scan in `vx_worldgen` (D5): the transcendentals, `powi`, `hypot`,
    /// `mul_add` and the conversions and rotation constructors that call them.
    const PLATFORM_DEPENDENT_FLOAT_CALLS: &[&str] = &[
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "exp",
        "exp2",
        "exp_m1",
        "ln",
        "ln_1p",
        "log",
        "log2",
        "log10",
        "powf",
        "powi",
        "cbrt",
        "hypot",
        "mul_add",
        "sin_cos",
        "to_radians",
        "to_degrees",
        "angle_between",
        "from_axis_angle",
        "from_rotation_x",
        "from_rotation_y",
        "from_rotation_z",
        "from_euler",
        "slerp",
    ];

    /// The listed calls on `line`, in the forms `.name(` and `path::name(`, comments excluded.
    fn float_calls_on(line: &str) -> Vec<&'static str> {
        let code = line.split("//").next().unwrap_or("");
        PLATFORM_DEPENDENT_FLOAT_CALLS
            .iter()
            .copied()
            .filter(|name| {
                code.contains(&format!(".{name}(")) || code.contains(&format!("::{name}("))
            })
            .collect()
    }

    /// The code before the file's test module.
    fn library_code(file: &str) -> String {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(file);
        let text = std::fs::read_to_string(&path).expect("a source file is readable");
        let end = text.find("#[cfg(test)]").unwrap_or(text.len());
        text[..end].to_owned()
    }

    /// The top level functions of `code` whose names start with `prefix`, each from its `fn`
    /// line to the closing brace in the first column.
    fn functions_named(code: &str, prefix: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let mut current: Option<(String, String)> = None;
        for line in code.lines() {
            if let Some((name, body)) = current.as_mut() {
                body.push_str(line);
                body.push('\n');
                if line == "}" {
                    out.push((std::mem::take(name), std::mem::take(body)));
                    current = None;
                }
                continue;
            }
            let signature = line.strip_prefix("pub ").unwrap_or(line);
            if let Some(rest) = signature.strip_prefix("fn ")
                && rest.starts_with(prefix)
            {
                let name = rest.split(['(', '<']).next().unwrap_or(rest).to_owned();
                current = Some((name, format!("{line}\n")));
            }
        }
        out
    }

    #[test]
    fn the_float_call_scan_recognises_every_form() {
        // Assembled from pieces so this file does not itself contain the forbidden text.
        let method = ["let a = x", ".sin", "();"].concat();
        let path = ["let a = f64", "::powf", "(x, y);"].concat();
        let angle = ["a", ".atan2", "(b)"].concat();
        for line in [method, path, angle] {
            assert_eq!(float_calls_on(&line).len(), 1, "{line}");
        }
        for line in [
            "let a = x.sqrt().floor().abs().round();",
            "/// exp(-x) for x >= 0",
            "fn sin_table() {}",
        ] {
            assert!(float_calls_on(line).is_empty(), "{line}");
        }
        let code = "pub fn moon_a() -> f64 {\n    1.0\n}\n\nfn star_b() {\n}\nfn moon_c() {\n}\n";
        let names: Vec<String> = functions_named(code, "moon")
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(names, ["moon_a", "moon_c"]);
    }

    #[test]
    fn no_platform_dependent_float_calls_in_the_catalogue_or_the_moon() {
        let starfield = library_code("starfield.rs");
        let moon = functions_named(&library_code("photometry.rs"), "moon");
        assert!(
            moon.iter().any(|(name, _)| name == "moon_illuminance"),
            "the moon functions are found: {:?}",
            moon.iter().map(|(n, _)| n).collect::<Vec<_>>()
        );
        let mut sources = vec![("starfield.rs".to_owned(), starfield)];
        sources.extend(
            moon.into_iter()
                .map(|(name, body)| (format!("photometry.rs {name}"), body)),
        );
        for (what, code) in sources {
            for (line_number, line) in code.lines().enumerate() {
                let calls = float_calls_on(line);
                assert!(
                    calls.is_empty(),
                    "{what}:{}: platform dependent float call {calls:?}: {}",
                    line_number + 1,
                    line.trim()
                );
            }
        }
    }
}
