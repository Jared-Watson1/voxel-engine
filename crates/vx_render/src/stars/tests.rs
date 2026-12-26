mod moon;
mod preview;

use glam::{Mat3, Vec3, Vec4};

use super::*;
use crate::FrameInput;
use crate::atmosphere::tests::{Harness, Surface, frame_input};

/// A uniform sky of `count` stars down to magnitude 6.5 under the 3.2 per magnitude count law,
/// from a small test generator (the renderer cannot reach `vx_universe`).
pub(crate) fn test_catalogue(count: usize, seed: u64) -> Vec<StarRecord> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut stars = Vec::with_capacity(count);
    while stars.len() < count {
        let p = Vec3::new(
            (2.0 * next() - 1.0) as f32,
            (2.0 * next() - 1.0) as f32,
            (2.0 * next() - 1.0) as f32,
        );
        let r2 = p.length_squared();
        if !(1.0e-4..=1.0).contains(&r2) {
            continue;
        }
        let u = next().max(1.0e-12);
        let magnitude = (6.5 + u.ln() / 3.2f64.ln()).max(-1.5);
        let warm = next();
        stars.push(StarRecord {
            direction: (p / r2.sqrt()).to_array(),
            illuminance: 10f64.powf(-0.4 * (magnitude + 26.74)) as f32,
            rgb: if warm < 0.5 {
                [1.25, 0.95, 0.7]
            } else {
                [0.85, 1.0, 1.35]
            },
        });
    }
    stars
}

fn white(direction: Vec3, illuminance: f32) -> StarRecord {
    StarRecord {
        direction: direction.normalize().to_array(),
        illuminance,
        rgb: [1.0; 3],
    }
}

/// The entry directions of the bucket at `b` in `words`.
fn bucket_entries(words: &[u32], b: usize) -> Vec<Vec3> {
    let cells = words[2] as usize;
    let word = words[4 * HEADER_QUADS + b];
    let (first, count) = ((word >> 8) as usize, (word & 255) as usize);
    let base = 4 * entries_base_quad(cells);
    (first..first + count)
        .map(|e| {
            let at = base + 4 * e;
            Vec3::from_array(std::array::from_fn(|i| f32::from_bits(words[at + i])))
        })
        .collect()
}

fn face_of(b: usize) -> usize {
    b / (FACE_CELLS * FACE_CELLS)
}

fn faces(buckets: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = buckets.iter().map(|&b| face_of(b)).collect();
    out.dedup();
    out
}

#[test]
fn faces_cells_and_margin_copies() {
    let n = FACE_CELLS;
    assert_eq!(face_uv(Vec3::NEG_Y), (3, 0.0, 0.0));
    assert_eq!(bucket(0, 0.0, 0.0, n), (n / 2) * n + n / 2);
    assert_eq!(bucket(5, -1.0, 1.0, n), 6 * n * n - n);
    // In the middle of a cell: that cell alone.
    let centre = 1.0 / n as f32;
    let middle = Vec3::new(1.0, centre, centre).normalize();
    assert_eq!(
        buckets_near(middle, n, MARGIN_RAD),
        vec![bucket(0, centre, centre, n)]
    );
    // On the edge between +X and +Y, at a corner of three faces, and two margins inside a face.
    let edge = Vec3::new(1.0, 1.0, 0.1).normalize();
    assert_eq!(faces(&buckets_near(edge, n, MARGIN_RAD)), [0, 2]);
    assert_eq!(
        faces(&buckets_near(Vec3::ONE.normalize(), n, MARGIN_RAD)),
        [0, 2, 4]
    );
    let inside = Vec3::new(1.0, (1.0 - 4.0 * MARGIN_RAD).min(1.0), 0.3).normalize();
    assert_eq!(faces(&buckets_near(inside, n, MARGIN_RAD)), [0]);
}

#[test]
fn the_cell_of_a_ray_holds_every_star_within_the_margin_once() {
    let stars = test_catalogue(2000, 3);
    let words = bucket_words(&stars, FACE_CELLS, MARGIN_RAD);
    let mut state = 0x1234_5678_u32;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32
    };
    for star in &stars {
        let d = Vec3::from_array(star.direction).normalize();
        let (e1, e2) = d.any_orthonormal_pair();
        for _ in 0..8 {
            let angle = 0.999 * MARGIN_RAD * next().sqrt();
            let phi = std::f32::consts::TAU * next();
            let ray =
                (d * angle.cos() + (e1 * phi.cos() + e2 * phi.sin()) * angle.sin()).normalize();
            let (face, u, v) = face_uv(ray);
            let b = bucket(face, u, v, FACE_CELLS);
            let held = bucket_entries(&words, b)
                .iter()
                .filter(|e| e.distance(d) < 1.0e-6)
                .count();
            assert_eq!(held, 1, "star {d}, ray {ray} at {angle} rad, bucket {b}");
        }
    }
}

#[test]
fn bucket_words_follow_the_layout() {
    let stars = test_catalogue(6000, 3);
    let words = bucket_words(&stars, FACE_CELLS, MARGIN_RAD);
    let entries = words[0] as usize;
    let buckets = 6 * FACE_CELLS * FACE_CELLS;
    assert_eq!(words[2] as usize, FACE_CELLS);
    assert_eq!(f32::from_bits(words[3]), MARGIN_RAD);
    assert_eq!(words.len(), 4 * (entries_base_quad(FACE_CELLS) + entries));
    // Bucket starts run through the entries in bucket order.
    let mut next = 0;
    for b in 0..buckets {
        let word = words[4 * HEADER_QUADS + b];
        if word & 255 > 0 {
            assert_eq!((word >> 8) as usize, next, "bucket {b}");
            next += (word & 255) as usize;
        }
    }
    assert_eq!(next, entries);
    let copies = entries as f32 / 6000.0;
    let largest = (0..buckets)
        .map(|b| words[4 * HEADER_QUADS + b] & 255)
        .max()
        .unwrap_or(0);
    let dense = bucket_words(&test_catalogue(50_000, 4), FACE_CELLS, MARGIN_RAD);
    let dense_largest = (0..buckets)
        .map(|b| dense[4 * HEADER_QUADS + b] & 255)
        .max()
        .unwrap_or(0);
    eprintln!(
        "{FACE_CELLS} cells per edge: {copies:.2} entries per star, {} KiB for 6,000 stars, \
         largest bucket {largest} (50,000 stars: {dense_largest}, {} KiB)",
        words.len() * 4 / 1024,
        dense.len() * 4 / 1024
    );
    assert!((1.0..4.0).contains(&copies), "{copies}");
    assert!(dense_largest < 64, "{dense_largest}");
    let empty = bucket_words(&[], FACE_CELLS, MARGIN_RAD);
    assert_eq!(empty[0], 0);
    assert_ne!(
        words[1], dense[1],
        "the moon's pattern seed follows the catalogue"
    );
    assert_eq!(words, bucket_words(&stars, FACE_CELLS, MARGIN_RAD));
}

/// The value of `const name: u32 = <n>u;` in `night.wgsl`.
fn wgsl_u32_const(name: &str) -> u32 {
    let prefix = format!("const {name}: u32 = ");
    let line = NIGHT_WGSL
        .lines()
        .find(|l| l.starts_with(&prefix))
        .unwrap_or_else(|| panic!("{name} in night.wgsl"));
    line[prefix.len()..]
        .trim_end_matches(';')
        .trim_end_matches('u')
        .parse()
        .expect("a u32 literal")
}

#[test]
fn the_shader_reads_the_layout_the_buckets_write() {
    assert_eq!(wgsl_u32_const("STAR_HEADER_QUADS") as usize, HEADER_QUADS);
    // The RGB9E5 exponent offset of `star_light`: the bias of 15 plus the 9 mantissa bits.
    assert!(NIGHT_WGSL.contains("i32(word >> 27u) - 24 + 127"));
    assert!(NIGHT_WGSL.contains("var<storage, read> star_buckets: array<vec4<u32>>"));
    // The bucketing runs once per catalogue on the caller's thread.
    let stars = test_catalogue(6000, 9);
    let start = std::time::Instant::now();
    let words = bucket_words(&stars, FACE_CELLS, MARGIN_RAD);
    eprintln!(
        "bucketing 6,000 stars: {:.1} ms (this build), {} entries",
        start.elapsed().as_secs_f64() * 1.0e3,
        words[0]
    );
}

/// The colour of an RGB9E5 word, as `star_light` in `night.wgsl`.
fn rgb9e5_decode(word: u32) -> [f32; 3] {
    let scale = 2.0_f32.powi((word >> 27) as i32 - 24);
    [word & 511, (word >> 9) & 511, (word >> 18) & 511].map(|m| m as f32 * scale)
}

#[test]
fn star_light_round_trips_through_rgb9e5() {
    for rgb in [
        [1.0, 1.0, 1.0],
        [16_000.0, 9_000.0, 4_000.0],
        [0.03, 0.02, 0.05],
        [1.0e-5, 0.0, 2.0e-5],
        [7.0, 7.0e-3, 0.0],
    ] {
        let back = rgb9e5_decode(rgb9e5(rgb));
        let max = rgb.iter().copied().fold(0.0_f32, f32::max);
        for (a, b) in rgb.iter().zip(back) {
            assert!(
                (a - b).abs() <= max * 2.0e-3,
                "{rgb:?} came back as {back:?}"
            );
        }
    }
    assert_eq!(rgb9e5([0.0; 3]), 0);
}

#[test]
fn stars_without_light_or_direction_are_left_out() {
    let stars = [
        white(Vec3::X * 1.0001, 1.0),
        StarRecord {
            direction: [0.0; 3],
            illuminance: 1.0,
            rgb: [1.0; 3],
        },
        StarRecord {
            direction: [f32::NAN, 0.0, 1.0],
            illuminance: 1.0,
            rgb: [1.0; 3],
        },
        white(Vec3::Y, 0.0),
    ];
    let words = bucket_words(&stars, FACE_CELLS, MARGIN_RAD);
    // The one star sits on a cell corner at the face centre: four cells.
    assert_eq!(words[0], 4);
}

/// Unit ray through the centre of pixel `(x, y)`, as the lighting forms it.
fn pixel_ray(frame: &FrameInput, width: u32, height: u32, x: u32, y: u32) -> Vec3 {
    let ndc = glam::Vec2::new(
        (x as f32 + 0.5) / width as f32 * 2.0 - 1.0,
        1.0 - (y as f32 + 0.5) / height as f32 * 2.0,
    );
    let p = frame.view_proj.inverse() * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
    (p.truncate() / p.w).normalize()
}

/// Pixel coordinates (continuous, pixel centres at a half) of body fixed direction `d`.
fn project(frame: &FrameInput, width: u32, height: u32, d: Vec3) -> glam::Vec2 {
    let clip = frame.view_proj * d.extend(0.0);
    let ndc = clip.truncate().truncate() / clip.w;
    glam::Vec2::new(
        (ndc.x + 1.0) * 0.5 * width as f32,
        (1.0 - ndc.y) * 0.5 * height as f32,
    )
}

/// The camera 50 km above a 10 km planet (its 1 km atmosphere far below the view) looking along
/// `forward` with the sun behind it: black space, no scattering, transmittance 1.
fn space_view(forward: Vec3, width: u32, height: u32) -> FrameInput<'static> {
    let forward = forward.normalize();
    frame_input(10_000.0, 50_000.0, -forward, forward, width, height)
}

fn luminance(c: [f32; 4]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Sum of luminance times solid angle over the pixels within `radius` of `centre`.
fn energy_around(
    hdr: &[[f32; 4]],
    frame: &FrameInput,
    (width, height): (u32, u32),
    centre: glam::Vec2,
    radius: i32,
) -> f32 {
    let forward = pixel_ray(frame, width, height, width / 2, height / 2);
    let focal = 0.5 * height as f32 / 30.0_f32.to_radians().tan();
    let mut sum = 0.0;
    let (cx, cy) = (centre.x as i32, centre.y as i32);
    for y in (cy - radius).max(0)..(cy + radius + 1).min(height as i32) {
        for x in (cx - radius).max(0)..(cx + radius + 1).min(width as i32) {
            let ray = pixel_ray(frame, width, height, x as u32, y as u32);
            let cos = ray.dot(forward);
            let solid_angle = cos * cos * cos / (focal * focal);
            sum += luminance(hdr[(y as u32 * width + x as u32) as usize]) * solid_angle;
        }
    }
    sum
}

#[test]
fn a_star_keeps_its_light_inside_faces_on_edges_and_at_corners() {
    let Some(mut h) = Harness::new(1280, 720) else {
        eprintln!("no GPU adapter available, skipping the star energy test");
        return;
    };
    let size = (h.width, h.height);
    let illuminance = 0.01;
    for (name, forward, directions) in [
        (
            "edge of +X and +Y",
            Vec3::new(1.0, 1.0, 0.0),
            vec![
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.25),
                Vec3::new(1.0, 0.75, -0.1),
            ],
        ),
        (
            "corner of +X, +Y and +Z",
            Vec3::ONE,
            vec![
                Vec3::ONE,
                Vec3::new(1.0, 1.0, 0.8),
                Vec3::new(1.2, 1.0, 1.0),
            ],
        ),
    ] {
        let stars: Vec<StarRecord> = directions.iter().map(|&d| white(d, illuminance)).collect();
        h.stars.set_catalogue(&h.device, &h.queue, &stars);
        let frame = space_view(forward, size.0, size.1);
        h.render(&frame, Surface::Sky);
        let hdr = h.read_hdr();
        for d in &directions {
            let at = project(&frame, size.0, size.1, d.normalize());
            let energy = energy_around(&hdr, &frame, size, at, 8);
            eprintln!(
                "{name}: star at {d} (pixel {at}): {:.4} of its light",
                energy / illuminance
            );
            assert!(
                (energy / illuminance - 1.0).abs() < 0.03,
                "{name}: star at {d}: {energy} against {illuminance}"
            );
        }
        // Away from the stars the sky is black.
        let corner = luminance(hdr[(size.1 / 2 * size.0 + 4) as usize]);
        assert!(corner < 1.0e-9, "{name}: {corner}");
    }
    // By day under the atmosphere the lookup is skipped: the sky alone.
    let stars: Vec<StarRecord> = (0..64)
        .map(|i| white(Vec3::new(1.0, 1.0 + i as f32 * 0.01, 0.0), illuminance))
        .collect();
    let day = frame_input(
        10_000.0,
        30.0,
        Vec3::new(-1.0, 0.6, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        size.0,
        size.1,
    );
    h.stars.set_catalogue(&h.device, &h.queue, &[]);
    h.render(&day, Surface::Sky);
    let sky = h.read_hdr();
    h.stars.set_catalogue(&h.device, &h.queue, &stars);
    h.render(&day, Surface::Sky);
    assert_eq!(sky, h.read_hdr(), "no star by day");
    // The empty catalogue draws nothing.
    h.stars.set_catalogue(&h.device, &h.queue, &[]);
    let frame = space_view(Vec3::ONE, size.0, size.1);
    h.render(&frame, Surface::Sky);
    assert!(h.read_hdr().iter().all(|c| luminance(*c) < 1.0e-9));
}

/// The brightest pixel of the frame, at its centre.
fn peak(hdr: &[[f32; 4]], width: u32) -> glam::Vec2 {
    let (index, _) = hdr
        .iter()
        .enumerate()
        .max_by(|a, b| luminance(*a.1).total_cmp(&luminance(*b.1)))
        .expect("pixels");
    let (x, y) = (index as u32 % width, index as u32 / width);
    glam::Vec2::new(x as f32 + 0.5, y as f32 + 0.5)
}

#[test]
fn a_star_turns_with_the_celestial_rotation() {
    let Some(mut h) = Harness::new(640, 360) else {
        eprintln!("no GPU adapter available, skipping the star rotation test");
        return;
    };
    let (w, hh) = (h.width, h.height);
    let forward = Vec3::new(0.2, 1.0, 0.3).normalize();
    let celestial = Vec3::new(0.25, 1.0, 0.1).normalize();
    h.stars
        .set_catalogue(&h.device, &h.queue, &[white(celestial, 0.01)]);
    let axis = Vec3::new(0.3, -0.5, 0.8).normalize();
    for angle_deg in [0.0_f32, 7.0, 19.0] {
        let rotation = Mat3::from_axis_angle(axis, angle_deg.to_radians());
        let mut frame = space_view(forward, w, hh);
        frame.night = NightView {
            celestial_to_body: rotation,
        };
        h.render(&frame, Surface::Sky);
        let found = peak(&h.read_hdr(), w);
        let expected = project(&frame, w, hh, rotation * celestial);
        let transposed = project(&frame, w, hh, rotation.transpose() * celestial);
        eprintln!(
            "rotation {angle_deg} deg: peak {found}, expected {expected}, transposed {transposed}"
        );
        assert!(found.distance(expected) < 1.0, "{found} against {expected}");
        if angle_deg > 0.0 {
            assert!(
                expected.distance(transposed) > 20.0,
                "the rotation is asymmetric"
            );
        }
    }
}

/// The lighting pass's time per frame, `frames` frames after five of warm up.
fn lighting_times_ms(h: &mut Harness, frame: &FrameInput, frames: usize) -> Vec<f64> {
    let mut samples = Vec::new();
    for i in 0..frames + 5 {
        let Some(timings) = h.render(frame, Surface::Sky) else {
            continue;
        };
        if i < 5 {
            continue;
        }
        if let Some((_, ms)) = timings.passes.iter().find(|(name, _)| *name == "lighting") {
            samples.push(*ms);
        }
    }
    samples
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The lighting pass with `with` and with `without` as the star buffer on alternate frames, for
/// `pairs` pairs: the median of each and the median of the per pair difference, which a load on
/// the shared GPU shifts much less than either.
fn lighting_with_and_without(
    h: &mut Harness,
    frame: &FrameInput,
    with: &mut StarBuffer,
    without: &mut StarBuffer,
    pairs: usize,
) -> (f64, f64, f64) {
    let (mut a, mut b, mut delta) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..pairs + 3 {
        std::mem::swap(&mut h.stars, without);
        let off = lighting_times_ms(h, frame, 1).first().copied();
        std::mem::swap(&mut h.stars, without);
        std::mem::swap(&mut h.stars, with);
        let on = lighting_times_ms(h, frame, 1).first().copied();
        std::mem::swap(&mut h.stars, with);
        if let (Some(off), Some(on), true) = (off, on, i >= 3) {
            a.push(off);
            b.push(on);
            delta.push(on - off);
        }
    }
    (median(a), median(b), median(delta))
}

/// The lighting pass with and without the stars over an all sky night at 1080p from the ground,
/// twice for each catalogue size, frames alternating so a load on the shared GPU shifts both
/// (D43 estimated 0.05 ms for the default catalogue).
#[test]
fn star_cost_in_the_lighting_pass_at_1080p() {
    let Some(mut h) = Harness::new(1920, 1080) else {
        eprintln!("no GPU adapter available, skipping star_cost_in_the_lighting_pass_at_1080p");
        return;
    };
    if !h.timer.supported() {
        eprintln!("no timestamp queries, skipping star_cost_in_the_lighting_pass_at_1080p");
        return;
    }
    let (w, hh) = (h.width, h.height);
    let sun = Vec3::new(0.3, -0.8, 0.2);
    let frame = frame_input(10_000.0, 30.0, sun, Vec3::new(1.0, 1.0, 0.2), w, hh);
    let mut none = StarBuffer::new(&h.device);
    for (name, count) in [("6,000", 6000), ("50,000", 50_000)] {
        let mut stars = StarBuffer::new(&h.device);
        stars.set_catalogue(&h.device, &h.queue, &test_catalogue(count, 1));
        for repeat in 1..=2 {
            let (off, on, delta) =
                lighting_with_and_without(&mut h, &frame, &mut stars, &mut none, 40);
            eprintln!(
                "lighting pass, all sky night at {w}x{hh}: no stars {off:.3} ms, {name} stars \
                 {on:.3} ms, median difference {delta:+.3} ms (repeat {repeat})"
            );
        }
    }
}
