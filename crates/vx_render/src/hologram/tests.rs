//! The pass alone over a picture given here. `VX_HOLOGRAM_PNG` names a directory for pictures of
//! a made up planet; they are PPM files, as this crate has no PNG encoder.

use super::*;
use crate::GpuTimings;
use crate::atmosphere::tests::{headless_device, wgsl_struct_layout};

/// Forest, the darkest land there is much of.
const LAND: [u8; 4] = [62, 84, 42, 255];
const SEA: [u8; 4] = [24, 60, 92, 0];
const WHITE: [u8; 3] = [255; 3];
const GREY: [u8; 3] = [128; 3];
const BLACK: [u8; 3] = [0; 3];

struct Rig {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pass: HologramPass,
    timer: GpuTimer,
}

struct Picture {
    width: u32,
    height: u32,
    pixels: Vec<[u8; 4]>,
}

impl Picture {
    fn plain((width, height): (u32, u32), [r, g, b]: [u8; 3]) -> Self {
        Self {
            width,
            height,
            pixels: vec![[r, g, b, 255]; (width * height) as usize],
        }
    }

    fn pixel(&self, x: u32, y: u32) -> [i32; 3] {
        let p = self.pixels[(y * self.width + x) as usize];
        [p[0], p[1], p[2]].map(i32::from)
    }

    fn at(&self, [x, y]: [f32; 2]) -> [i32; 3] {
        self.pixel(
            (x * self.width as f32) as u32,
            (y * self.height as f32) as u32,
        )
    }

    fn write(&self, name: &str) {
        let Ok(dir) = std::env::var("VX_HOLOGRAM_PNG") else {
            return;
        };
        let mut ppm = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        ppm.extend(self.pixels.iter().flat_map(|p| &p[..3]));
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.ppm")), ppm)
            .expect("the picture is written");
    }
}

impl Rig {
    fn new(map: &HologramMap) -> Option<Self> {
        let Some((device, queue)) = headless_device(wgpu::Features::TIMESTAMP_QUERY) else {
            eprintln!("no GPU adapter available, skipping a hologram test");
            return None;
        };
        let mut pass = HologramPass::new(&device, &queue, wgpu::TextureFormat::Rgba8UnormSrgb);
        pass.set_map(&device, &queue, map);
        let timer = GpuTimer::new(&device, &queue);
        Some(Self {
            device,
            queue,
            pass,
            timer,
        })
    }

    /// `view` over `under`, with the timings if the adapter has any.
    fn draw(
        &mut self,
        under: &Picture,
        view: Option<&HologramView>,
    ) -> (Picture, Option<GpuTimings>) {
        let (device, queue) = (&self.device, &self.queue);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("window"),
            size: wgpu::Extent3d {
                width: under.width,
                height: under.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&under.pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(under.width * 4),
                rows_per_image: None,
            },
            texture.size(),
        );
        let row = (under.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row * under.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.timer.begin_frame(device);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.pass.encode(
            device,
            queue,
            &mut encoder,
            (
                &texture.create_view(&Default::default()),
                (under.width, under.height),
            ),
            view,
            &mut self.timer,
        );
        self.timer.end_frame(&mut encoder);
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        self.timer.after_submit();
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        self.timer.poll(device);
        let data = buffer.get_mapped_range(..).expect("mapped");
        let pixels = data
            .chunks_exact(row as usize)
            .flat_map(|r| bytemuck::cast_slice::<u8, [u8; 4]>(&r[..(under.width * 4) as usize]))
            .copied()
            .collect();
        let timings = self.timer.timings().filter(|t| t.frames_old == 0);
        let picture = Picture {
            width: under.width,
            height: under.height,
            pixels,
        };
        (picture, timings)
    }
}

/// A map whose texels follow from their directions.
fn map_of(size: u32, texel: impl Fn(Vec3) -> [u8; 4]) -> HologramMap {
    let mut texels = Vec::new();
    for face in 0..6 {
        for j in 0..size {
            for i in 0..size {
                let place = |k: u32| {
                    let a = -1.0 + (k as f32 + 0.5) * 2.0 / size as f32;
                    4.0 * a / (5.0 - a.abs())
                };
                let (u, v) = (place(i), place(j));
                let major = if face % 2 == 0 { 1.0 } else { -1.0 };
                let dir = match face / 2 {
                    0 => Vec3::new(major, u, v),
                    1 => Vec3::new(v, major, u),
                    _ => Vec3::new(u, v, major),
                };
                texels.push(texel(dir.normalize()));
            }
        }
    }
    HologramMap { size, texels }
}

fn globe<'a>() -> HologramView<'a> {
    HologramView {
        centre: [0.5, 0.5],
        radius: 0.25,
        rotation: Quat::IDENTITY,
        opacity: 1.0,
        marks: &[],
        lines: &[],
    }
}

#[test]
fn a_point_behind_the_globe_is_hidden_and_one_beside_it_is_not() {
    let view = HologramView {
        centre: [0.5, 0.6],
        radius: 0.2,
        ..globe()
    };
    assert_eq!(view.project(Vec3::Z, 2.0), ([0.5, 0.6], false));
    assert!(view.project(Vec3::NEG_Z, 2.0).1);
    let (beside, hidden) = view.project(Vec3::new(1.5, 0.0, -1.0), 2.0);
    assert!((beside[0] - 0.65).abs() < 1.0e-6 && !hidden);
}

#[test]
fn the_layouts_match_the_wgsl_and_a_frame_uploads_little() {
    assert_eq!(
        wgsl_struct_layout(HOLOGRAM_WGSL, "Hologram"),
        (size_of::<HologramUniform>() as u32, vec![0, 16, 32])
    );
    assert_eq!(
        wgsl_struct_layout(HOLOGRAM_WGSL, "Entry"),
        (size_of::<Entry>() as u32, vec![0, 12, 16, 28])
    );
    // All that a frame uploads beside its marks and lines.
    assert!(size_of::<HologramUniform>() <= 64);
}

#[test]
fn it_is_round_in_every_window() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| [255; 4])) else {
        return;
    };
    for size in [(960, 540), (540, 540), (400, 700)] {
        let (shot, _) = rig.draw(&Picture::plain(size, BLACK), Some(&globe()));
        // White ground is the only thing with much red.
        let lit = |x, y| shot.pixel(x, y)[0] > 120;
        let wide = (0..size.0).filter(|&x| lit(x, size.1 / 2)).count() as f32;
        let high = (0..size.1).filter(|&y| lit(size.0 / 2, y)).count() as f32;
        let expected = 0.5 * size.1 as f32;
        assert!((wide - expected).abs() <= 2.0, "{size:?}: {wide} wide");
        assert!((high - expected).abs() <= 2.0, "{size:?}: {high} high");
    }
}

/// Land painted about a direction shows where `project` says, on every face and off its middle.
#[test]
fn the_map_lies_where_project_says() {
    let turned = Quat::from_euler(glam::EulerRot::YXZ, 0.7, 0.3, 0.1);
    let places = [
        Vec3::new(1.0, 0.4, -0.3),
        Vec3::new(-1.0, 0.4, 0.5),
        Vec3::new(0.2, 1.0, 0.5),
        Vec3::new(0.5, -1.0, 0.2),
        Vec3::new(0.3, 0.6, 1.0),
        Vec3::new(-0.6, 0.2, -1.0),
    ];
    let Some(mut rig) = Rig::new(&map_of(4, |_| SEA)) else {
        return;
    };
    for place in places.map(Vec3::normalize) {
        let map = map_of(128, |d| if d.dot(place) > 0.985 { [255; 4] } else { SEA });
        rig.pass.set_map(&rig.device, &rig.queue, &map);
        // Turned so that the place is before the globe, but not at its middle.
        let shown = Vec3::new(0.4, -0.3, 0.8).normalize();
        let view = HologramView {
            rotation: Quat::from_rotation_arc(turned * place, shown) * turned,
            ..globe()
        };
        let (at, hidden) = view.project(place, 16.0 / 9.0);
        assert!(!hidden);
        let (shot, _) = rig.draw(&Picture::plain((960, 540), BLACK), Some(&view));
        assert!(shot.at(at)[0] > 160, "{place}: {:?}", shot.at(at));
        // Nothing across the middle from it.
        let other = [1.0 - at[0], 1.0 - at[1]];
        assert!(shot.at(other)[0] < 100, "{place}: {:?}", shot.at(other));
    }
}

#[test]
fn a_mark_has_its_colour_before_the_globe_and_is_dim_behind_it() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| SEA)) else {
        return;
    };
    let rotation = Quat::from_rotation_y(0.5) * Quat::from_rotation_x(0.3);
    let shapes = [MarkShape::Dot, MarkShape::Diamond, MarkShape::Square];
    for (size, shape) in [(960, 540), (540, 540)]
        .into_iter()
        .flat_map(|s| shapes.map(|shape| (s, shape)))
    {
        let under = Picture::plain(size, BLACK);
        let aspect = size.0 as f32 / size.1 as f32;
        let before = Vec3::new(0.3, 0.4, 0.8);
        let behind = Vec3::new(-0.4, 0.3, -0.8);
        let beside = Vec3::new(1.3, 0.2, -0.6);
        let mark = |at: Vec3| HologramMark {
            at: rotation.inverse() * at,
            color: [1.0, 0.5, 0.1],
            size: 0.06,
            shape,
        };
        let marks = [mark(before), mark(behind), mark(beside)];
        let bare = HologramView {
            rotation,
            ..globe()
        };
        let view = HologramView {
            marks: &marks,
            ..bare
        };
        let (empty, _) = rig.draw(&under, Some(&bare));
        let (shot, _) = rig.draw(&under, Some(&view));
        for at in [marks[0].at, marks[2].at] {
            let (at, hidden) = view.project(at, aspect);
            assert!(!hidden);
            let seen = shot.at(at);
            for (seen, meant) in seen.into_iter().zip([255, 128, 26]) {
                assert!(
                    (seen - meant).abs() <= 6,
                    "{shape:?} {size:?}: {seen}, not {meant}"
                );
            }
        }
        let (at, hidden) = view.project(marks[1].at, aspect);
        assert!(hidden);
        let red = shot.at(at)[0];
        assert!(
            (red - empty.at(at)[0]) > 30 && red < 170,
            "{shape:?} {size:?}: {red}"
        );
    }
}

#[test]
fn land_stands_out_from_the_sea_over_any_picture() {
    let map = map_of(64, |d| if d.x > 0.0 { LAND } else { SEA });
    let Some(mut rig) = Rig::new(&map) else {
        return;
    };
    for under in [WHITE, GREY, BLACK] {
        let (shot, _) = rig.draw(&Picture::plain((960, 540), under), Some(&globe()));
        for (x, y) in [(50, 0), (60, 70), (60, -70), (90, 20)] {
            let grey = |x: i32| {
                let p = shot.pixel((480 + x) as u32, (270 + y) as u32);
                (p[0] * 2 + p[1] * 7 + p[2]) / 10
            };
            let (land, sea) = (grey(x), grey(-x));
            assert!(
                land - sea >= 40,
                "over {under:?} at {x} {y}: {land} and {sea}"
            );
        }
    }
}

#[test]
fn a_line_is_whole_and_a_dashed_one_is_not() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| SEA)) else {
        return;
    };
    let points: Vec<_> = (0..=60)
        .map(|i| Vec3::new(i as f32 / 30.0 - 1.0, 1.2, 0.0))
        .collect();
    let count = |rig: &mut Rig, lines: &[HologramLine]| {
        let view = HologramView { lines, ..globe() };
        let (shot, _) = rig.draw(&Picture::plain((1920, 1080), BLACK), Some(&view));
        let row = 540 - (1.2 * 270.0) as u32;
        (712..1208).filter(|&x| shot.pixel(x, row)[0] > 150).count()
    };
    let line = HologramLine {
        points: &points,
        color: [1.0, 0.8, 0.2],
        dashed: false,
    };
    assert_eq!(count(&mut rig, &[line]), 496);
    // A line of one point and one of none are nothing, and do not reach into the next.
    let single = HologramLine {
        points: &points[..1],
        ..line
    };
    let none = HologramLine {
        points: &[],
        ..line
    };
    let dashes = count(
        &mut rig,
        &[
            single,
            none,
            HologramLine {
                dashed: true,
                ..line
            },
        ],
    );
    assert!((200..350).contains(&dashes), "{dashes}");
    assert_eq!(count(&mut rig, &[single, none]), 0);
}

/// More points than the buffer holds at first, so it grows in the frame that draws them.
#[test]
fn a_long_line_is_drawn_to_its_end() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| SEA)) else {
        return;
    };
    let last = FIRST_ENTRIES * 2 + 40;
    let points: Vec<_> = (0..=last)
        .map(|i| Vec3::new(i as f32 / last as f32 * 2.0 - 1.0, 1.2, 0.0))
        .collect();
    let line = HologramLine {
        points: &points,
        color: [1.0, 0.8, 0.2],
        dashed: false,
    };
    let view = HologramView {
        lines: &[line],
        ..globe()
    };
    let (shot, _) = rig.draw(&Picture::plain((1920, 1080), BLACK), Some(&view));
    let row = 540 - (1.2 * 270.0) as u32;
    // The globe's radius is 270 pixels about the middle.
    let drawn = |x: u32| shot.pixel(x, row)[0] > 150;
    assert!((692..1228).all(drawn));
    assert!(!drawn(684) && !drawn(1236));
}

#[test]
fn a_line_behind_the_globe_is_dim() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| SEA)) else {
        return;
    };
    let under = Picture::plain((1920, 1080), BLACK);
    let (empty, _) = rig.draw(&under, Some(&globe()));
    // Off the graticule, before the globe and behind it.
    let mut red = |z: f32| {
        let points = [-0.5, 0.0, 0.5].map(|x| Vec3::new(x, 0.35, z));
        let line = HologramLine {
            points: &points,
            color: [1.0, 0.8, 0.2],
            dashed: false,
        };
        let view = HologramView {
            lines: &[line],
            ..globe()
        };
        let (at, hidden) = view.project(Vec3::new(0.1, 0.35, z), 16.0 / 9.0);
        assert_eq!(hidden, z < 0.0);
        let (shot, _) = rig.draw(&under, Some(&view));
        (shot.at(at)[0], empty.at(at)[0])
    };
    let ((before, _), (behind, bare)) = (red(1.0), red(-1.0));
    assert!(before > 240, "{before}");
    assert!(behind - bare > 30 && behind < 170, "{behind} over {bare}");
}

#[test]
fn a_ring_has_its_colour_on_its_band_alone() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| SEA)) else {
        return;
    };
    let ring = HologramMark {
        at: Vec3::new(1.4, 0.0, 0.5),
        color: [1.0, 0.5, 0.1],
        size: 0.1,
        shape: MarkShape::Ring,
    };
    let view = HologramView {
        marks: &[ring],
        ..globe()
    };
    let (shot, _) = rig.draw(&Picture::plain((1920, 1080), BLACK), Some(&view));
    // 27 pixels to its outer edge.
    let (x, y) = (960 + 378, 540);
    let reds: Vec<_> = (0..40).map(|r| shot.pixel(x + r, y)[0]).collect();
    let lit: Vec<_> = (0..40).filter(|&r| reds[r] > 240).collect();
    assert!((3..12).contains(&lit.len()), "{lit:?}");
    assert!(lit[0] > 13 && lit[lit.len() - 1] < 28, "{lit:?}");
    // The middle and the surroundings have only the halo.
    assert!(reds[0] < 80 && reds[35] < 100, "{reds:?}");
}

#[test]
fn away_it_encodes_nothing() {
    let Some(mut rig) = Rig::new(&map_of(8, |_| LAND)) else {
        return;
    };
    let mut under = Picture::plain((320, 180), GREY);
    for (i, p) in under.pixels.iter_mut().enumerate() {
        *p = [i as u8, (i / 7) as u8, (i / 320) as u8, 255];
    }
    let closed = HologramView {
        opacity: 0.0,
        ..globe()
    };
    for view in [None, Some(&closed)] {
        let (shot, timings) = rig.draw(&under, view);
        assert!(shot.pixels == under.pixels);
        assert!(timings.is_none_or(|t| t.pass_ms("hologram").is_none()));
    }
    let (shot, timings) = rig.draw(&under, Some(&globe()));
    assert!(shot.pixels != under.pixels);
    assert!(timings.is_none_or(|t| t.pass_ms("hologram").is_some()));
}

#[test]
fn the_buffer_grows_with_the_marks_and_a_wrong_map_is_refused() {
    let Some(mut rig) = Rig::new(&map_of(256, |_| SEA)) else {
        return;
    };
    let full = rig.pass.bytes();
    assert!(full <= vx_core::Budgets::GPU_HOLOGRAM_BYTES, "{full}");
    let marks = vec![
        HologramMark {
            at: Vec3::Z,
            color: [1.0; 3],
            size: 0.05,
            shape: MarkShape::Dot,
        };
        FIRST_ENTRIES * 3
    ];
    let view = HologramView {
        marks: &marks,
        ..globe()
    };
    let (shot, _) = rig.draw(&Picture::plain((320, 180), BLACK), Some(&view));
    assert!(shot.at([0.5, 0.5])[0] > 240);
    assert_eq!(
        rig.pass.bytes(),
        full + FIRST_ENTRIES * 3 * size_of::<Entry>()
    );
    for wrong in [
        HologramMap {
            size: 0,
            texels: vec![],
        },
        HologramMap {
            size: 4,
            texels: vec![LAND; 95],
        },
        map_of(400, |_| LAND),
    ] {
        let before = rig.pass.map.clone();
        rig.pass.set_map(&rig.device, &rig.queue, &wrong);
        assert!(before == rig.pass.map);
    }
}

/// A made up planet: continents, green belts, deserts, snow and ice.
fn made_up() -> HologramMap {
    fn hash(p: glam::IVec3) -> f32 {
        let mut h = (p.x as u32).wrapping_mul(0x9E37_79B1)
            ^ (p.y as u32).wrapping_mul(0x85EB_CA77)
            ^ (p.z as u32).wrapping_mul(0xC2B2_AE3D);
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    }
    fn noise(p: Vec3) -> f32 {
        let cell = p.floor();
        let f = p - cell;
        let f = f * f * (3.0 - 2.0 * f);
        let c = cell.as_ivec3();
        let mut sum = 0.0;
        for i in 0..8 {
            let o = glam::IVec3::new(i & 1, i >> 1 & 1, i >> 2);
            let w = o.as_vec3() * f + (1.0 - o.as_vec3()) * (1.0 - f);
            sum += w.element_product() * hash(c + o);
        }
        sum
    }
    fn hills(p: Vec3, octaves: i32) -> f32 {
        (0..octaves)
            .map(|k| noise(p * 2.0f32.powi(k) + 17.0 * k as f32) * 0.5f32.powi(k + 1))
            .sum()
    }
    map_of(256, |d| {
        let warp = Vec3::new(
            hills(d * 2.0 + 5.0, 4),
            hills(d * 2.0 + 31.0, 4),
            hills(d * 2.0 + 77.0, 4),
        );
        let height = hills(d * 1.7 + warp * 1.4 + 3.0, 8) - 0.52;
        let moist = hills(d * 3.0 + 50.0, 5);
        let cold = d.y.abs() + 0.5 * height + 0.25 * (hills(d * 6.0 + 9.0, 4) - 0.5);
        let mix = |a: Vec3, b: Vec3, t: f32| a.lerp(b, t.clamp(0.0, 1.0));
        let (color, land) = if cold > 0.93 {
            (Vec3::new(226.0, 234.0, 240.0), 255)
        } else if height > 0.0 {
            let green = Vec3::new(74.0, 98.0, 48.0);
            let dry = Vec3::new(170.0, 146.0, 98.0);
            let rock = Vec3::new(122.0, 112.0, 100.0);
            let snow = Vec3::new(230.0, 234.0, 238.0);
            let belt = ((d.y.abs() - 0.38).abs() - 0.2) * 5.0;
            let ground = mix(dry, green, (moist - 0.42) * 6.0 + belt);
            let ground = mix(ground, rock, (height - 0.12) * 9.0);
            let ground = mix(ground, snow, (height + 0.3 * d.y.abs() - 0.29) * 14.0);
            (ground, 255)
        } else {
            let shelf = Vec3::new(58.0, 122.0, 134.0);
            let deep = Vec3::new(18.0, 44.0, 84.0);
            (mix(shelf, deep, -height * 14.0), 0)
        };
        [color.x as u8, color.y as u8, color.z as u8, land]
    })
}

/// A meadow under a bright sky, a plain grey and space with stars, behind the hologram.
fn backgrounds(size: (u32, u32)) -> [(&'static str, Picture); 3] {
    let mut meadow = Picture::plain(size, WHITE);
    let mut space = Picture::plain(size, BLACK);
    for y in 0..size.1 {
        for x in 0..size.0 {
            let i = (y * size.0 + x) as usize;
            let v = y as f32 / size.1 as f32;
            let noise = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77))
                .wrapping_mul(0x2C1B_3C6D);
            let grain = (noise >> 24) as f32 / 255.0;
            let c = if v < 0.55 {
                let sky = Vec3::new(120.0, 172.0, 232.0);
                sky.lerp(Vec3::new(226.0, 236.0, 244.0), v / 0.55)
            } else {
                Vec3::new(150.0, 178.0, 84.0) * (0.75 + 0.35 * grain)
            };
            meadow.pixels[i] = [c.x as u8, c.y as u8, c.z as u8, 255];
            if noise >> 21 == 0 {
                space.pixels[i] = [200, 205, 220, 255];
            }
        }
    }
    let grey = Picture::plain(size, GREY);
    [("bright", meadow), ("grey", grey), ("black", space)]
}

/// Writes pictures of a held map as the game would show one, and prints what it costs at 1080p.
#[test]
fn pictures() {
    let Some(mut rig) = Rig::new(&made_up()) else {
        return;
    };
    let from = Vec3::new(0.35, 0.45, 0.85).normalize();
    let ship = Vec3::new(1.0, 0.0, 0.25).normalize() * 1.375;
    let ring: Vec<_> = (0..=128)
        .map(|i| {
            let a = i as f32 / 128.0 * std::f32::consts::TAU;
            Vec3::new(a.cos(), 0.0, a.sin()) * 1.375
        })
        .collect();
    let way: Vec<_> = (0..=64)
        .map(|i| {
            let t = i as f32 / 64.0;
            let height = 1.0 + 0.375 * (1.0 - (1.0 - t).powi(3));
            from.lerp(ship.normalize(), t).normalize() * height
        })
        .collect();
    let marks = [
        (from, [1.0, 0.86, 0.3], 0.05, MarkShape::Dot),
        (
            from.any_orthonormal_vector(),
            [0.55, 1.0, 0.6],
            0.05,
            MarkShape::Diamond,
        ),
        (ship, [1.0, 0.55, 0.25], 0.055, MarkShape::Square),
        (way[24], [1.0, 1.0, 1.0], 0.05, MarkShape::Ring),
        (-from, [0.55, 1.0, 0.6], 0.05, MarkShape::Diamond),
    ]
    .map(|(at, color, size, shape)| HologramMark {
        at,
        color,
        size,
        shape,
    });
    let lines = [
        HologramLine {
            points: &ring,
            color: [0.55, 0.85, 1.0],
            dashed: false,
        },
        HologramLine {
            points: &way,
            color: [1.0, 0.86, 0.3],
            dashed: true,
        },
    ];
    for (name, turn, size) in [
        ("", 0.0, (1920, 1080)),
        ("-other", 2.4, (1920, 1080)),
        ("-720", 0.0, (1280, 720)),
    ] {
        let view = HologramView {
            centre: [0.5, 0.56],
            radius: 0.24,
            rotation: Quat::from_rotation_x(0.35) * Quat::from_rotation_y(turn - 0.75),
            marks: &marks,
            lines: &lines,
            ..globe()
        };
        for (under, picture) in backgrounds(size) {
            let mut fastest = f64::INFINITY;
            for i in 0..20 {
                let (shot, timings) = rig.draw(&picture, Some(&view));
                if i == 0 {
                    shot.write(&format!("hologram-{under}{name}"));
                }
                if let Some(ms) = timings.and_then(|t| t.pass_ms("hologram")) {
                    fastest = fastest.min(ms);
                }
            }
            eprintln!("over {under}{name} at {size:?}: {fastest:.3} ms");
        }
    }
}
