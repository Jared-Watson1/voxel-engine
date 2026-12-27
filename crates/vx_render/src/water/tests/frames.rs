//! Headless frames through the renderer's own passes ([`FramePasses`]) with terrain, water level
//! maps and river strips, the water shaded inside the lighting pass (D42): where water shows,
//! that a map without water changes nothing, the view from under the water and from orbit, the
//! lighting pass times at 1080p with the water on and off, broken shaders, and preview images
//! for judging the look.

use glam::{DVec3, Vec3};
use vx_core::{Budgets, PackedVertex, VertexAttributes};

use crate::atmosphere::tests::{frame_input, headless_device};
use crate::river::tests::{placed, read_depth, strip};
use crate::{
    ChunkPlacement, FrameInput, FramePasses, GpuTimings, MaterialTextures, MeshUpload,
    RiverPlacement, TerrainPoolConfig, WaterLevelMap, WaterView,
};

/// The design default planet radius (D30); tests also run at 10 km.
const RADIUS_M: f32 = 600_000.0;
/// Debug material layers (materials.rs): 2 brown, 3 green, 4 yellow.
const BROWN: u8 = 2;
const YELLOW: u8 = 4;

pub(crate) struct Scene {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub passes: FramePasses,
    display: wgpu::Texture,
    view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

impl Scene {
    pub fn new(width: u32, height: u32) -> Option<Self> {
        let (device, queue) = headless_device(wgpu::Features::TIMESTAMP_QUERY)?;
        let format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let pools = TerrainPoolConfig {
            vertex_bytes: 4 << 20,
            index_bytes: 4 << 20,
        };
        let mut passes = FramePasses::new(&device, &queue, (width, height), pools, format);
        // Without bloom, which spreads every bright pixel a little (D41), a frame with water
        // differs from the dry frame only where water shows.
        passes.post.set_params(&vx_core::LightingParams {
            bloom_intensity: 0.0,
            ..Default::default()
        });
        let display = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("display"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = display.create_view(&Default::default());
        Some(Self {
            device,
            queue,
            passes,
            display,
            view,
            width,
            height,
        })
    }

    /// A terrain chunk of `cells` by `cells` quads covering `size_m` square from `corner` (camera
    /// relative, the render origin at the camera) along +x and +z, at the height `height(x, z)`
    /// above the corner (metres relative to the corner), with normals from the heights and the
    /// material `material(height)`.
    pub fn terrain(
        &mut self,
        corner: Vec3,
        size_m: f32,
        cells: u32,
        height: impl Fn(f32, f32) -> f32,
        material: impl Fn(f32) -> u8,
    ) {
        self.terrain_with_canopy(corner, size_m, cells, height, material, 0);
    }

    /// A flat square as [`Scene::flat`] whose vertices carry the far canopy cover `canopy`
    /// (0 to 15, D59).
    pub fn flat_canopy(&mut self, corner: Vec3, size_m: f32, material: u8, canopy: u8) {
        self.terrain_with_canopy(corner, size_m, 1, |_, _| 0.0, |_| material, canopy);
    }

    /// [`Scene::terrain`] with the far canopy cover `canopy` on every vertex.
    pub fn terrain_with_canopy(
        &mut self,
        corner: Vec3,
        size_m: f32,
        cells: u32,
        height: impl Fn(f32, f32) -> f32,
        material: impl Fn(f32) -> u8,
        canopy: u8,
    ) {
        // Packed positions hold up to 64 voxels per axis; heights are offset into that range.
        let voxel = size_m / 32.0;
        let step = size_m / cells as f32;
        let mut vertices = Vec::new();
        for j in 0..=cells {
            for i in 0..=cells {
                let (x, z) = (i as f32 * step, j as f32 * step);
                let y = height(x, z);
                let dx = height(x + 0.5 * step, z) - height(x - 0.5 * step, z);
                let dz = height(x, z + 0.5 * step) - height(x, z - 0.5 * step);
                let normal = Vec3::new(-dx, step, -dz).normalize();
                vertices.push(
                    PackedVertex::pack(&VertexAttributes {
                        position_voxels: Vec3::new(x, y + 16.0 * voxel, z) / voxel,
                        normal,
                        materials: [(material(y), 15), (0, 0), (0, 0), (0, 0)],
                    })
                    .with_canopy(canopy),
                );
            }
        }
        let row = cells + 1;
        let mut indices = Vec::new();
        for j in 0..cells {
            for i in 0..cells {
                let a = j * row + i;
                // Counter clockwise seen from +y.
                indices.extend_from_slice(&[a, a + row, a + row + 1, a, a + row + 1, a + 1]);
            }
        }
        let count = indices.len() as u32;
        self.passes
            .terrain
            .upload_mesh(
                &self.queue,
                &MeshUpload {
                    vertices: &vertices,
                    indices: &indices,
                    regular_index_count: count,
                    transition_index_counts: [0; 6],
                },
                ChunkPlacement {
                    offset_m: corner - Vec3::new(0.0, 16.0 * voxel, 0.0),
                    texture_phase_m: Vec3::ZERO,
                    variation_phase_m: Vec3::ZERO,
                    voxel_size_m: voxel,
                    transition_mask: 0,
                    visible: true,
                },
            )
            .expect("terrain upload");
    }

    /// A flat square of `size_m` with its corner at `corner`.
    pub fn flat(&mut self, corner: Vec3, size_m: f32, material: u8) {
        self.terrain(corner, size_m, 1, |_, _| 0.0, |_| material);
    }

    /// A level map without a depth limit: every wet node allows any depth.
    pub fn set_level_map(&mut self, cells: u32, level: impl Fn(u8, u32, u32) -> f32) {
        self.set_water_map(cells, level, |l| if l > -1.0e30 { 1.0e9 } else { 0.0 });
    }

    /// A level map with the depth allowance of each node from its level.
    pub fn set_water_map(
        &mut self,
        cells: u32,
        level: impl Fn(u8, u32, u32) -> f32,
        depth: impl Fn(f32) -> f32,
    ) {
        let mut layers = Vec::new();
        for face in 0..6u8 {
            for j in 0..=cells {
                for i in 0..=cells {
                    layers.push(level(face, i, j));
                }
            }
        }
        let depths: Vec<f32> = layers.iter().map(|&l| depth(l)).collect();
        self.passes.water.set_level_map(
            &self.device,
            &self.queue,
            &WaterLevelMap::new(cells, &layers, &depths),
        );
    }

    /// Renders `frames` frames (the static LUTs settle over the first two) and returns the
    /// timings of the last one that reported them.
    pub fn render(&mut self, frame: &FrameInput, frames: usize) -> Option<GpuTimings> {
        let mut timings = None;
        for _ in 0..frames {
            self.passes.timer.begin_frame(&self.device);
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.passes
                .encode(&self.device, &self.queue, &mut encoder, frame, &self.view);
            self.passes.timer.end_frame(&mut encoder);
            self.queue.submit([encoder.finish()]);
            self.passes.terrain.after_submit();
            self.passes.water.coverage.after_submit();
            self.passes.timer.after_submit();
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .expect("poll");
            self.passes.timer.poll(&self.device);
            self.passes.water.coverage.poll(&self.device);
            if let Some(t) = self.passes.timer.timings().filter(|t| t.frames_old == 0) {
                timings = Some(t);
            }
        }
        timings
    }

    /// The tonemapped frame as sRGB encoded RGB8 per pixel, row major.
    pub fn read_display(&self) -> Vec<[u8; 3]> {
        let (w, h) = (self.width, self.height);
        let bytes_per_row = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("display readback"),
            size: u64::from(bytes_per_row * h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.display.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(h),
                },
            },
            self.display.size(),
        );
        self.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let data = buffer.get_mapped_range(..).expect("mapped");
        data.chunks_exact(bytes_per_row as usize)
            .flat_map(|row| {
                row[..(w * 4) as usize]
                    .chunks_exact(4)
                    .map(|px| [px[0], px[1], px[2]])
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    pub fn pixel(&self, image: &[[u8; 3]], x: u32, y: u32) -> [u8; 3] {
        image[(y * self.width + x) as usize]
    }
}

fn enabled(frame: &FrameInput<'static>) -> FrameInput<'static> {
    FrameInput {
        water: WaterView {
            enabled: true,
            ..WaterView::default()
        },
        ships: &[],
        ship_light: None,
        panel: None,
        egui: None,
        hologram: None,
        ..*frame
    }
}

/// The camera 2 m above the sea of a planet of `radius_m`, looking 27 degrees down, with the sun
/// behind it so no glint falls on the view's centre.
fn shore_frame(radius_m: f32, width: u32, height: u32) -> FrameInput<'static> {
    frame_input(
        radius_m,
        2.0,
        Vec3::new(0.0, 0.7, 0.7),
        Vec3::new(0.0, -0.5, -1.0),
        width,
        height,
    )
}

/// The design default radius and the 10 km parameter run of the M3 work order (D30).
const RADII_M: [f32; 2] = [RADIUS_M, 10_000.0];

fn blue_over_red(c: [u8; 3]) -> bool {
    c[2] > c[0] + 10
}

fn red_over_blue(c: [u8; 3]) -> bool {
    c[0] > c[2] + 10
}

/// A brown floor 3 m under the sea level in front of the camera: no water draws it brown; a level
/// map of zeros draws water over it and the ocean to the horizon; a map without water leaves
/// every pixel as the frame without water; a map wet only on the +Y face where the gnomonic
/// coordinate along x is positive draws water on the right half only, which pins the face order,
/// the (z, x) axes of the Y faces and the row major layout in j then i; a depth allowance of 2 m
/// leaves the floor 3 m down dry and one of 4 m covers it, which pins the second channel. At both
/// radii.
#[test]
fn water_shows_where_the_level_map_holds_it_and_nowhere_else() {
    let Some(mut s) = Scene::new(160, 96) else {
        eprintln!("no GPU adapter available, skipping water_shows_where_the_level_map_holds_it");
        return;
    };
    s.flat(Vec3::new(-32.0, -5.0, -42.0), 64.0, BROWN);
    let (cx, cy) = (s.width / 2, s.height / 2);
    let cells = 8;
    for radius_m in RADII_M {
        let frame = shore_frame(radius_m, s.width, s.height);
        s.render(&frame, 3);
        let dry = s.read_display();
        let floor = s.pixel(&dry, cx, cy);
        let sky = s.pixel(&dry, cx, 2);
        assert!(
            red_over_blue(floor),
            "{radius_m} m: the floor is brown: {floor:?}"
        );
        assert!(blue_over_red(sky), "{radius_m} m: the sky is blue: {sky:?}");

        s.set_level_map(cells, |_, _, _| f32::MIN);
        s.render(&enabled(&frame), 3);
        let none = s.read_display();
        assert!(
            none == dry,
            "{radius_m} m: a map without water changes no pixel ({} differ)",
            none.iter().zip(&dry).filter(|(a, b)| a != b).count()
        );

        s.set_level_map(cells, |_, _, _| 0.0);
        s.render(&enabled(&frame), 3);
        let sea = s.read_display();
        let water = s.pixel(&sea, cx, cy);
        assert!(
            blue_over_red(water),
            "{radius_m} m: water over the floor: {water:?}"
        );
        assert_eq!(s.pixel(&sea, cx, 2), sky, "{radius_m} m: the sky is copied");
        let open = s.pixel(&sea, cx, s.height / 4);
        assert!(blue_over_red(open), "{radius_m} m: open sea: {open:?}");

        s.set_water_map(cells, |_, _, _| 0.0, |_| 2.0);
        s.render(&enabled(&frame), 3);
        let shallow = s.read_display();
        assert_eq!(
            s.pixel(&shallow, cx, cy),
            floor,
            "{radius_m} m: the floor 3 m down lies beyond a 2 m allowance"
        );
        s.set_water_map(cells, |_, _, _| 0.0, |_| 4.0);
        s.render(&enabled(&frame), 3);
        let deep = s.read_display();
        assert!(
            blue_over_red(s.pixel(&deep, cx, cy)),
            "{radius_m} m: the floor 3 m down lies within a 4 m allowance"
        );

        s.set_level_map(cells, |face, _, j| {
            if face == 2 && j > cells / 2 {
                0.0
            } else {
                f32::MIN
            }
        });
        s.render(&enabled(&frame), 3);
        let half = s.read_display();
        let left = s.pixel(&half, s.width / 4, cy);
        let right = s.pixel(&half, 3 * s.width / 4, cy);
        assert_eq!(
            left,
            s.pixel(&dry, s.width / 4, cy),
            "{radius_m} m: dry where x < 0"
        );
        assert!(
            blue_over_red(right),
            "{radius_m} m: wet where x > 0: {right:?}"
        );
    }
}

/// The level at a direction is the bilinear blend of the four nodes around it: at the pole of
/// +Y (node coordinate exactly (4, 4) on 8 cells) only node (4, 4) counts, and a quarter of a
/// cell towards +z (node coordinate (4.25, 4)) the level is three quarters of node (4, 4) and a
/// quarter of node (5, 4). The camera's own level decides whether it is under water, which the
/// frame shows, so a swapped gather component, swapped axes or wrong weights put it on the wrong
/// side.
#[test]
fn the_level_map_blends_the_nodes_around_a_direction() {
    let Some(mut s) = Scene::new(32, 32) else {
        eprintln!("no GPU adapter available, skipping the_level_map_blends_the_nodes");
        return;
    };
    s.set_level_map(8, |face, i, j| match (face, i, j) {
        (2, 4, 4) => 10.0,
        (2, 5, 4) => 30.0,
        (2, _, _) => -100.0,
        _ => f32::MIN,
    });
    let sun = Vec3::new(0.3, 0.8, 0.5);
    let forward = Vec3::new(1.0, 0.2, 0.0);
    // Grid coordinate a = 2 * 4.25 / 8 - 1 and its gnomonic coordinate 4a / (5 - |a|).
    let a = 0.0625_f64;
    let towards_z = DVec3::new(0.0, 1.0, 4.0 * a / (5.0 - a)).normalize();
    let cases = [
        ("the pole at 9.9 m", DVec3::Y, 9.9, true),
        ("the pole at 10.1 m", DVec3::Y, 10.1, false),
        ("a quarter cell along z at 14.9 m", towards_z, 14.9, true),
        ("a quarter cell along z at 15.1 m", towards_z, 15.1, false),
    ];
    for (name, dir, altitude, under) in cases {
        let mut frame = frame_input(RADIUS_M, altitude as f32, sun, forward, s.width, s.height);
        frame.planet.centre_m = (-dir * (f64::from(RADIUS_M) + altitude)).as_vec3();
        s.render(&frame, 3);
        let dry = s.read_display();
        s.render(&enabled(&frame), 3);
        let wet = s.read_display();
        let centre = (s.width / 2, s.height / 2);
        let changed = s.pixel(&wet, centre.0, centre.1) != s.pixel(&dry, centre.0, centre.1);
        assert_eq!(changed, under, "{name}: under water {under}");
    }
}

/// Under the sea the view is fogged blue towards the floor and outside Snell's window, and no
/// pixel shows the sky as it is above the water.
#[test]
fn under_water_the_view_is_fogged() {
    let Some(mut s) = Scene::new(96, 64) else {
        eprintln!("no GPU adapter available, skipping under_water_the_view_is_fogged");
        return;
    };
    s.flat(Vec3::new(-32.0, -5.0, -60.0), 64.0, BROWN);
    s.set_level_map(8, |_, _, _| 0.0);
    let frame = frame_input(
        RADIUS_M,
        -3.0,
        Vec3::new(0.3, 0.8, 0.5),
        Vec3::new(0.0, -0.2, -1.0),
        s.width,
        s.height,
    );
    s.render(&frame, 3);
    let dry = s.read_display();
    s.render(&enabled(&frame), 3);
    let wet = s.read_display();
    let (cx, cy) = (s.width / 2, s.height / 2);
    for (x, y) in [(cx, cy), (cx, 2), (2, s.height - 3)] {
        let c = s.pixel(&wet, x, y);
        assert!(blue_over_red(c), "fog at ({x}, {y}): {c:?}");
        assert_ne!(c, s.pixel(&dry, x, y), "changed at ({x}, {y})");
    }
}

/// From 1,500 km over a 600 km planet and from 100 km over a 10 km one (where the atmosphere is
/// small enough on screen for the per pixel march), with no terrain drawn, the ocean sphere is
/// the surface: the disc is blue where the map has water and the lit ground of the lighting pass
/// where it has none.
#[test]
fn from_orbit_the_ocean_is_the_sphere() {
    let Some(mut s) = Scene::new(96, 96) else {
        eprintln!("no GPU adapter available, skipping from_orbit_the_ocean_is_the_sphere");
        return;
    };
    let (cx, cy) = (s.width / 2, s.height / 2);
    for (radius_m, altitude_m) in [(RADIUS_M, 1.5e6), (10_000.0, 1.0e5)] {
        let frame = frame_input(
            radius_m,
            altitude_m,
            Vec3::new(0.3, 1.0, 0.2),
            Vec3::new(0.0, -1.0, 0.0),
            s.width,
            s.height,
        );
        s.set_level_map(8, |_, _, _| f32::MIN);
        s.render(&enabled(&frame), 3);
        let land = s.pixel(&s.read_display(), cx, cy);
        s.set_level_map(8, |_, _, _| 0.0);
        s.render(&enabled(&frame), 3);
        let image = s.read_display();
        let ocean = s.pixel(&image, cx, cy);
        assert!(
            ocean[2] > ocean[0] && ocean[2] > ocean[1],
            "{radius_m} m: the ocean seen from orbit is blue: {ocean:?} (land {land:?})"
        );
        assert_ne!(ocean, land, "{radius_m} m");
        assert_eq!(
            s.pixel(&image, 1, 1),
            [0, 0, 0],
            "{radius_m} m: space stays black"
        );
    }
}

/// A strip over the brown floor writes the river depth target where it lies and draws as water;
/// hidden, the frame is the frame without it.
#[test]
fn a_river_strip_draws_as_water() {
    let Some(mut s) = Scene::new(96, 64) else {
        eprintln!("no GPU adapter available, skipping a_river_strip_draws_as_water");
        return;
    };
    s.flat(Vec3::new(-32.0, -5.0, -42.0), 64.0, BROWN);
    s.set_level_map(8, |_, _, _| f32::MIN);
    let frame = enabled(&shore_frame(RADIUS_M, s.width, s.height));
    let (cx, cy) = (s.width / 2, s.height / 2);
    s.render(&frame, 3);
    let without = s.read_display();

    let (vertices, indices) = strip(8.0, 30.0, 6);
    let placement = placed(Vec3::new(0.0, -3.0, -4.0), 30.0, true);
    let handle = s
        .passes
        .river
        .upload_mesh(&s.device, &s.queue, &vertices, &indices, placement)
        .expect("strip");
    s.render(&frame, 3);
    assert_eq!(s.passes.river.stats().drawn_last_frame, 1);
    let depth = read_depth(&s.device, &s.queue, &s.passes.targets.river_depth);
    assert!(
        depth[(cy * s.width + cx) as usize] > 0.0,
        "strip depth written"
    );
    assert_eq!(depth[(2 * s.width + cx) as usize], 0.0, "sky stays cleared");
    let with = s.read_display();
    let river = s.pixel(&with, cx, cy);
    assert!(red_over_blue(s.pixel(&without, cx, cy)));
    assert!(
        blue_over_red(river),
        "river water over the floor: {river:?}"
    );
    assert_eq!(
        s.pixel(&with, 2, cy),
        s.pixel(&without, 2, cy),
        "beside the strip"
    );

    s.passes.river.set_placement(
        handle,
        RiverPlacement {
            visible: false,
            ..placement
        },
    );
    s.render(&frame, 2);
    assert_eq!(s.passes.river.stats().drawn_last_frame, 0);
    assert!(
        s.read_display() == without,
        "a hidden strip leaves no trace"
    );
}

/// The camera of [`shore_frame`] over a brown floor `depth_m` under a corridor 3 m below the
/// camera, 8 m wide and 30 m long, running away from the camera and carrying `water`. Returns the
/// mean colour of the 9 x 9 pixels at the centre (where the view meets the corridor about 7 m
/// away) with and without the corridor, and the scene.
fn river_scene(
    depth_m: f32,
    water: crate::river::tests::StripWater,
    fade: Option<crate::CarveFade>,
    palette: &[crate::PaletteLook],
) -> Option<([f32; 3], [f32; 3], Scene)> {
    let mut s = Scene::new(96, 64)?;
    s.flat(Vec3::new(-32.0, -3.0 - depth_m, -42.0), 64.0, BROWN);
    s.set_level_map(8, |_, _, _| f32::MIN);
    if !palette.is_empty() {
        s.passes.water.set_palette(&s.queue, palette);
    }
    let mut frame = enabled(&shore_frame(RADIUS_M, s.width, s.height));
    frame.water.carve_fade = fade;
    let mean = |s: &Scene, image: &[[u8; 3]]| {
        let mut sum = [0.0f32; 3];
        for y in s.height / 2 - 4..=s.height / 2 + 4 {
            for x in s.width / 2 - 4..=s.width / 2 + 4 {
                let p = s.pixel(image, x, y);
                for c in 0..3 {
                    sum[c] += f32::from(p[c]) / 81.0;
                }
            }
        }
        sum
    };
    s.render(&frame, 3);
    let dry = mean(&s, &s.read_display());
    let (vertices, indices) = crate::river::tests::strip_of(8.0, 30.0, 6, water);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(Vec3::new(0.0, -3.0, -1.0), 30.0, true),
        )
        .expect("corridor");
    s.render(&frame, 3);
    let wet = mean(&s, &s.read_display());
    Some((wet, dry, s))
}

fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Still water a hand deep over the floor (a backwater): the floor shows through, browner than
/// blue and no brighter than the dry floor, with no foam; at a few centimetres the surface has
/// all but thinned out (the soft edge) and the floor shows as wet ground, its dry colour darkened
/// by the wet band's share. Before D57 the shallow foam rule drew both as white.
#[test]
fn a_shallow_calm_corridor_shows_the_bed_and_no_foam() {
    use crate::river::tests::{STILL, StripWater};
    let calm = StripWater {
        speed_m_s: 0.3,
        ..STILL
    };
    let Some((wet, dry, _)) = river_scene(0.3, calm, None, &[]) else {
        eprintln!("no GPU adapter available, skipping a_shallow_calm_corridor_shows_the_bed");
        return;
    };
    eprintln!("calm 0.3 m: wet {wet:?} dry {dry:?}");
    assert!(wet[0] > wet[2] + 5.0, "the brown bed shows: {wet:?}");
    assert!(
        luminance(wet) < luminance(dry) * 1.15 + 6.0,
        "no white foam over the shallows: {wet:?} against {dry:?}"
    );
    let Some((edge, dry, _)) = river_scene(0.03, calm, None, &[]) else {
        return;
    };
    eprintln!("calm 0.03 m: wet {edge:?} dry {dry:?}");
    for c in 0..3 {
        assert!(
            edge[c] > 0.6 * dry[c] - 6.0 && edge[c] < dry[c] + 6.0,
            "a film of water at the edge is nearly clear: {edge:?} against {dry:?}"
        );
    }
    assert!(
        edge[0] > edge[2] + 20.0,
        "the edge keeps the floor's hue: {edge:?}"
    );
}

/// Fast water in a cascade over a shallow bed churns white: brighter than the bed and than calm
/// water at the same depth, and grey rather than brown.
#[test]
fn a_fast_cascade_corridor_shows_foam() {
    use crate::river::tests::{STILL, StripWater};
    let cascade = StripWater {
        speed_m_s: 3.5,
        class: 0,
        ..STILL
    };
    let Some((foam, dry, _)) = river_scene(0.3, cascade, None, &[]) else {
        eprintln!("no GPU adapter available, skipping a_fast_cascade_corridor_shows_foam");
        return;
    };
    let calm = StripWater {
        speed_m_s: 3.5,
        ..STILL
    };
    let Some((fast_meander, _, _)) = river_scene(0.3, calm, None, &[]) else {
        return;
    };
    eprintln!("cascade {foam:?}, fast meander {fast_meander:?}, dry {dry:?}");
    assert!(
        luminance(foam) > 1.5 * luminance(fast_meander) && luminance(foam) > 1.5 * luminance(dry),
        "white water: {foam:?} against {fast_meander:?} and {dry:?}"
    );
    assert!(
        foam[0] - foam[2] < 0.5 * (dry[0] - dry[2]),
        "foam is not brown: {foam:?}"
    );
}

/// The far fade (D52): a reach carved only at level 0 is gone where the octree may draw coarser
/// ground (beyond twice the fade start), a reach carved to level 3 is still drawn there, and so
/// is the level 0 reach when the octree never draws coarser voxels. The octree radius is scaled
/// down so the fade distances fall inside the test scene (the centre is about 7 m away; level 0
/// fades out between 1.6 and 3.2 m at 0.05 chunk extents, level 3 from 12.8 m).
#[test]
fn the_far_fade_removes_water_above_the_carve_level() {
    use crate::river::tests::{STILL, StripWater};
    let fade = |coarsest_voxel_m: f32| {
        Some(crate::CarveFade {
            lod_radius_chunks: 0.05,
            coarsest_voxel_m,
            valley_levels_over_channel: 0,
        })
    };
    let level = |carve_level: u8| StripWater {
        carve_level,
        ..STILL
    };
    let Some((gone, dry, s)) = river_scene(2.0, level(0), fade(8192.0), &[]) else {
        eprintln!("no GPU adapter available, skipping the_far_fade_removes_water");
        return;
    };
    assert_eq!(gone, dry, "the faded corridor leaves no trace");
    let depth = read_depth(&s.device, &s.queue, &s.passes.targets.river_depth);
    let centre = (s.height / 2 * s.width + s.width / 2) as usize;
    assert_eq!(depth[centre], 0.0, "a faded fragment writes no river depth");

    let Some((kept, dry, _)) = river_scene(2.0, level(3), fade(8192.0), &[]) else {
        return;
    };
    assert!(blue_over_red_f(kept), "a level 3 reach is drawn: {kept:?}");
    assert!(!blue_over_red_f(dry));
    let Some((never, _, _)) = river_scene(2.0, level(0), fade(1.0), &[]) else {
        return;
    };
    assert!(
        blue_over_red_f(never),
        "an octree no coarser than 1 m keeps the level 0 reach: {never:?}"
    );
    let Some((unfaded, _, _)) = river_scene(2.0, level(0), None, &[]) else {
        return;
    };
    assert_eq!(
        unfaded, kept,
        "without a fade every corridor is drawn in full"
    );
}

/// A corridor's palette entry is its look (D57): an entry of silt laden water draws the same
/// corridor browner and more opaque than clear water, entry 0 is the clear river look.
#[test]
fn a_palette_entry_gives_a_reach_its_own_water() {
    use crate::river::tests::{STILL, StripWater};
    use crate::{BodyLook, PaletteLook};
    let silt = PaletteLook {
        weight: 1.0,
        terms: BodyLook {
            absorption_shallow_per_m: Vec3::new(1.7, 1.35, 1.15),
            absorption_deep_per_m: Vec3::new(1.7, 1.35, 1.15),
            scattering: Vec3::new(0.3, 0.22, 0.12),
        },
    };
    let palette = [PaletteLook::default(), silt];
    let Some((clear, _, _)) = river_scene(2.0, STILL, None, &palette) else {
        eprintln!("no GPU adapter available, skipping a_palette_entry_gives_a_reach_its_own");
        return;
    };
    let Some((muddy, _, _)) = river_scene(
        2.0,
        StripWater {
            palette: 1,
            ..STILL
        },
        None,
        &palette,
    ) else {
        return;
    };
    eprintln!("clear {clear:?} silt {muddy:?}");
    assert!(blue_over_red_f(clear), "clear river water: {clear:?}");
    assert!(muddy[0] > muddy[2], "silt laden water is brown: {muddy:?}");
}

fn blue_over_red_f(c: [f32; 3]) -> bool {
    c[2] > c[0] + 10.0
}

/// Broken water and river shaders keep the previous pipelines and the next frame still draws
/// water; good sources, including a reload of the lighting shader the water pass includes, load.
#[test]
fn broken_water_shaders_keep_the_previous_pipelines() {
    let Some(mut s) = Scene::new(64, 48) else {
        eprintln!("no GPU adapter available, skipping broken_water_shaders_keep_the_previous");
        return;
    };
    s.flat(Vec3::new(-32.0, -5.0, -42.0), 64.0, BROWN);
    s.set_level_map(8, |_, _, _| 0.0);
    let device = s.device.clone();
    let reload =
        |s: &mut Scene, file: &str, source: &str| s.passes.reload_shader(&device, file, source);
    assert!(reload(&mut s, "water.wgsl", "fn broken(").is_err());
    let renamed = super::WATER_WGSL.replace("fn shade_water(", "fn shade_water_renamed(");
    assert!(reload(&mut s, "water.wgsl", &renamed).is_err());
    let no_pattern = super::WATER_WGSL.replace("fn wave_pattern_main(", "fn wave_pattern_gone(");
    assert!(reload(&mut s, "water.wgsl", &no_pattern).is_err());
    let bad_binding = super::WATER_WGSL.replace(
        "var level_map: texture_2d_array<f32>",
        "var level_map: texture_3d<f32>",
    );
    assert!(reload(&mut s, "water.wgsl", &bad_binding).is_err());
    assert!(reload(&mut s, "river.wgsl", "garbage").is_err());
    let renamed = crate::river::RIVER_WGSL.replace("fn vs_main(", "fn vs_renamed(");
    assert!(reload(&mut s, "river.wgsl", &renamed).is_err());

    let frame = enabled(&shore_frame(RADIUS_M, s.width, s.height));
    s.render(&frame, 3);
    let image = s.read_display();
    let centre = s.pixel(&image, s.width / 2, s.height / 2);
    assert!(
        blue_over_red(centre),
        "water after failed reloads: {centre:?}"
    );

    assert!(reload(&mut s, "water.wgsl", super::WATER_WGSL).is_ok());
    assert!(reload(&mut s, "river.wgsl", crate::river::RIVER_WGSL).is_ok());
    let lighting = crate::lighting::LIGHTING_WGSL;
    assert!(reload(&mut s, "lighting.wgsl", lighting).is_ok());
    assert!(
        reload(
            &mut s,
            "atmosphere.wgsl",
            crate::atmosphere::ATMOSPHERE_WGSL
        )
        .is_ok()
    );
    s.render(&frame, 3);
    assert_eq!(s.read_display(), image, "the same frame after good reloads");
}

/// Median and fastest time of a pass over the measured frames; the fastest is the least
/// disturbed by other work on a shared GPU.
#[derive(Debug, Clone, Copy)]
struct Times {
    median_ms: f64,
    min_ms: f64,
}

impl Times {
    fn of(mut v: Vec<f64>) -> Option<Self> {
        v.sort_by(f64::total_cmp);
        Some(Self {
            median_ms: *v.get(v.len() / 2)?,
            min_ms: v[0],
        })
    }
}

impl std::fmt::Display for Times {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:.3} (min {:.3})", self.median_ms, self.min_ms)
    }
}

struct Measurement {
    river: Option<Times>,
    lighting: Option<Times>,
}

/// Times `frames` frames submitted back to back after a warm up, as a running game submits them,
/// so the GPU clock has ramped up; timings are collected without waiting, one per readback.
fn measure(s: &mut Scene, frame: &FrameInput, frames: usize) -> Measurement {
    const WARM_UP: usize = 30;
    let mut seen: Vec<Vec<(&'static str, f64)>> = Vec::new();
    for i in 0..WARM_UP + frames {
        s.passes.timer.begin_frame(&s.device);
        let mut encoder = s.device.create_command_encoder(&Default::default());
        s.passes
            .encode(&s.device, &s.queue, &mut encoder, frame, &s.view);
        s.passes.timer.end_frame(&mut encoder);
        s.queue.submit([encoder.finish()]);
        s.passes.terrain.after_submit();
        s.passes.timer.after_submit();
        let _ = s.device.poll(wgpu::PollType::Poll);
        s.passes.timer.poll(&s.device);
        // Only timings of frames encoded in this measurement after the warm up: a readback still
        // in flight from an earlier measurement (another water setting) would otherwise count.
        if i >= WARM_UP
            && let Some(t) = s.passes.timer.timings()
            && (t.frames_old as usize) <= i - WARM_UP
            && seen.last() != Some(&t.passes)
        {
            seen.push(t.passes);
        }
    }
    // The last readbacks land after the final wait; under load they may be the only ones.
    s.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    s.passes.timer.poll(&s.device);
    if let Some(t) = s.passes.timer.timings()
        && (t.frames_old as usize) < frames
        && seen.last() != Some(&t.passes)
    {
        seen.push(t.passes);
    }
    let (mut river, mut lighting) = (Vec::new(), Vec::new());
    for passes in seen {
        let t = GpuTimings {
            passes,
            frames_old: 0,
        };
        river.extend(t.pass_ms("river depth"));
        lighting.extend(t.pass_ms("lighting"));
    }
    Measurement {
        river: Times::of(river),
        lighting: Times::of(lighting),
    }
}

fn show(t: Option<Times>) -> String {
    t.map_or("-".into(), |t| t.to_string())
}

/// A frame whose render origin is on the sea level at the north pole, with the camera at `camera`
/// relative to it (y is the altitude to within the curvature), so terrain placed relative to the
/// origin keeps its altitude whatever the camera does.
pub(crate) fn sea_frame(
    camera: Vec3,
    sun: Vec3,
    forward: Vec3,
    w: u32,
    h: u32,
) -> FrameInput<'static> {
    let mut f = enabled(&frame_input(RADIUS_M, camera.y, sun, forward, w, h));
    f.camera_offset_m = camera;
    f.planet.centre_m = -(Vec3::new(0.0, RADIUS_M, 0.0) + camera);
    f
}

/// Altitude of the test beach at `(x, z)` relative to the render origin of [`sea_frame`]: land at
/// 2 m for z > 0 sloping to 12 m under the sea at z = -160, the shore near z = -23, gentle
/// undulations, and a river channel 2.5 m deep along +z at x = 30.
fn beach_height(x: f32, z: f32) -> f32 {
    let along = (-z / 160.0).clamp(0.0, 1.0);
    let ground = 2.0 - 14.0 * along + 0.4 * (0.07 * x).sin() * (0.05 * z).cos();
    let across = (x - 30.0) / 8.0;
    let channel = 2.5 * (1.0 - across * across).max(0.0) * (z / 10.0).clamp(0.0, 1.0);
    ground - channel
}

/// The beach as four chunks of 256 m around the origin, sand under 1 m and grass above.
pub(crate) fn beach(s: &mut Scene) {
    for (cx, cz) in [(-256.0, -256.0), (0.0, -256.0), (-256.0, 0.0), (0.0, 0.0)] {
        s.terrain(
            Vec3::new(cx, 0.0, cz),
            256.0,
            64,
            move |x, z| beach_height(x + cx, z + cz),
            |h| if h > 1.0 { 3 } else { YELLOW },
        );
    }
}

/// Times the lighting pass at 1920x1080 on the 600 km planet with the water on and off (D42),
/// in the views that cost the water most and the plain ones: orbit at 1,500 and 300 km, the
/// shore with half the screen water, straight down into the sea, under water, a wide river in
/// view, the descent at 20 km and the 10 km planet from 100 km. The water's share is the
/// difference of the two medians plus the river depth pass. Prints the medians against
/// `Budgets::SKY_AND_LIGHTING_MS` and `Budgets::WATER_MS` without asserting (the machine may be
/// shared). `cargo test -p vx_render gpu_pass_times_at_1080p -- --nocapture`.
#[test]
fn gpu_pass_times_at_1080p() {
    let Some(mut s) = Scene::new(1920, 1080) else {
        eprintln!("no GPU adapter available, skipping gpu_pass_times_at_1080p");
        return;
    };
    if !s.passes.timer.supported() {
        eprintln!("no timestamp queries on this adapter, skipping gpu_pass_times_at_1080p");
        return;
    }
    let (w, h) = (s.width, s.height);
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let sun = Vec3::new(0.4, 0.6, -0.7);
    let (vertices, indices) = strip(40.0, 200.0, 40);
    let river_at = Vec3::new(0.0, 0.5, -30.0);
    let river = s
        .passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(river_at, 200.0, false),
        )
        .expect("river");
    let view = |camera: Vec3, forward: Vec3| sea_frame(camera, sun, forward, w, h);
    // The 10 km parameter run seen from 100 km: the atmosphere is under 6 degrees across, so
    // every ocean pixel takes the per pixel march. The test beach stays on the surface below.
    let mut small = enabled(&frame_input(
        10_000.0,
        1.0e5,
        sun,
        Vec3::new(0.0, -1.0, 0.0),
        w,
        h,
    ));
    small.camera_offset_m = Vec3::new(0.0, 1.0e5, 0.0);
    let scenes: [(&str, FrameInput, bool); 9] = [
        (
            "orbit 1,500 km over the ocean, disc fills the view",
            view(Vec3::new(0.0, 1.5e6, 0.0), Vec3::new(0.0, -1.0, 0.0)),
            false,
        ),
        (
            "orbit 300 km, the limb and the ocean",
            view(Vec3::new(0.0, 3.0e5, 0.0), Vec3::new(0.0, -0.6, 0.8)),
            false,
        ),
        (
            "ground: shore at 2 m, half water",
            view(Vec3::new(0.0, 3.7, 5.0), Vec3::new(0.0, -0.08, -1.0)),
            false,
        ),
        (
            "all water, straight down from 30 m",
            view(Vec3::new(0.0, 30.0, -80.0), Vec3::new(0.0, -1.0, -0.3)),
            false,
        ),
        (
            "all water, down from 300 m",
            view(Vec3::new(0.0, 300.0, -400.0), Vec3::new(0.0, -1.0, -0.5)),
            false,
        ),
        (
            "down from 20 km (descent)",
            view(Vec3::new(0.0, 2.0e4, 0.0), Vec3::new(0.0, -1.0, -0.4)),
            false,
        ),
        (
            "under water",
            view(Vec3::new(0.0, -4.0, -120.0), Vec3::new(0.0, -0.1, -1.0)),
            false,
        ),
        (
            "a 40 m river in view",
            view(Vec3::new(0.0, 6.0, 5.0), Vec3::new(0.0, -0.3, -1.0)),
            true,
        ),
        (
            "100 km over a 10 km planet of ocean (per pixel march)",
            small,
            false,
        ),
    ];
    let (mut worst_dry, mut worst_share): (f64, f64) = (0.0, 0.0);
    eprintln!(
        "lighting pass medians (and fastest frames) at {w}x{h}, 600 km planet, 64 cells per \
         face, default look, render passes exclusive; water off, water on, share:"
    );
    for (name, frame, rivers) in &scenes {
        s.passes
            .river
            .set_placement(river, placed(river_at, 200.0, *rivers));
        let dry_frame = FrameInput {
            water: WaterView {
                enabled: false,
                ..frame.water
            },
            ships: &[],
            ship_light: None,
            panel: None,
            egui: None,
            hologram: None,
            ..*frame
        };
        let dry = measure(&mut s, &dry_frame, 30);
        let wet = measure(&mut s, frame, 30);
        assert!(
            dry.lighting.is_some() && wet.lighting.is_some(),
            "the lighting pass is timed in {name}"
        );
        assert!(dry.river.is_none(), "no river depth pass without water");
        assert_eq!(
            wet.river.is_some(),
            *rivers,
            "river depth timed only with strips"
        );
        let off = dry.lighting.map_or(f64::NAN, |t| t.median_ms);
        let share = wet.lighting.map_or(f64::NAN, |t| t.median_ms) - off
            + wet.river.map_or(0.0, |t| t.median_ms);
        worst_dry = worst_dry.max(off);
        worst_share = worst_share.max(share);
        eprintln!(
            "  {name}: lighting {} off, {} on, river depth {}, water share {share:.3} ms",
            show(dry.lighting),
            show(wet.lighting),
            show(wet.river),
        );
    }
    eprintln!(
        "worst median lighting without water {worst_dry:.3} ms (the {} ms sky and lighting row \
         includes the LUTs); worst water share {worst_share:.3} ms against the {} ms budget{}",
        Budgets::SKY_AND_LIGHTING_MS,
        Budgets::WATER_MS,
        if worst_share > Budgets::WATER_MS {
            " (OVER)"
        } else {
            ""
        }
    );
}

/// Times the lighting pass for variants of the lighting module's `water.wgsl` and
/// `lighting.wgsl`, without a rebuild: `VX_SHADER_VARIANTS` lists directories (comma separated)
/// each holding either file or both, `builtin` the compiled in sources. The variants take turns
/// for three rounds, each round timing the shore at 2 m with the water off and on and a 40 m
/// river in view. `cargo test -p vx_render lighting_variant_times -- --ignored --nocapture`.
#[test]
#[ignore]
fn lighting_variant_times() {
    let Ok(list) = std::env::var("VX_SHADER_VARIANTS") else {
        eprintln!("set VX_SHADER_VARIANTS to time shader variants");
        return;
    };
    let Some(mut s) = Scene::new(1920, 1080) else {
        return;
    };
    if !s.passes.timer.supported() {
        return;
    }
    let (w, h) = (s.width, s.height);
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let sun = Vec3::new(0.4, 0.6, -0.7);
    let (vertices, indices) = strip(40.0, 200.0, 40);
    let river_at = Vec3::new(0.0, 0.5, -30.0);
    let river = s
        .passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(river_at, 200.0, false),
        )
        .expect("river");
    let shore = sea_frame(
        Vec3::new(0.0, 3.7, 5.0),
        sun,
        Vec3::new(0.0, -0.08, -1.0),
        w,
        h,
    );
    let in_view = sea_frame(
        Vec3::new(0.0, 6.0, 5.0),
        sun,
        Vec3::new(0.0, -0.3, -1.0),
        w,
        h,
    );
    let dry = FrameInput {
        water: WaterView {
            enabled: false,
            ..shore.water
        },
        ships: &[],
        ship_light: None,
        panel: None,
        egui: None,
        hologram: None,
        ..shore
    };
    let builtin = crate::lighting::LightingSources::builtin();
    let variants: Vec<&str> = list.split(',').collect();
    for round in 0..3 {
        for variant in &variants {
            let mut sources = builtin.clone();
            if *variant != "builtin" {
                for file in ["water.wgsl", "lighting.wgsl"] {
                    let path = std::path::Path::new(variant).join(file);
                    if let Ok(source) = std::fs::read_to_string(&path) {
                        sources = sources.with(file, &source).expect("a lighting module file");
                    }
                }
            }
            let lighting = s
                .passes
                .lighting
                .build(&s.device, &sources)
                .expect("the variant builds");
            let water = s.passes.water.build(&s.device, &sources).expect("pattern");
            s.passes.lighting.commit(sources, lighting);
            s.passes.water.commit(water);
            s.passes
                .river
                .set_placement(river, placed(river_at, 200.0, false));
            let off = measure(&mut s, &dry, 40).lighting;
            let on = measure(&mut s, &shore, 40).lighting;
            s.passes
                .river
                .set_placement(river, placed(river_at, 200.0, true));
            let with_river = measure(&mut s, &in_view, 40);
            eprintln!(
                "round {round} {variant}: shore off {}, shore on {}, river view {} (river pass {})",
                show(off),
                show(on),
                show(with_river.lighting),
                show(with_river.river)
            );
        }
    }
}

/// Writes preview images (binary PPM) of shore, sea and orbit views to `VX_PREVIEW_DIR`, for
/// judging the look against the art direction. `cargo test -p vx_render water_previews --
/// --ignored`; `VX_PREVIEW_ONLY` filters by name.
#[test]
#[ignore]
fn water_previews() {
    let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
        eprintln!("set VX_PREVIEW_DIR to write preview images");
        return;
    };
    let Some(mut s) = Scene::new(1280, 720) else {
        return;
    };
    let (w, h) = (s.width, s.height);
    let sand_and_grass = MaterialTextures {
        size: 4,
        layers: [
            [255, 0, 255],
            [150, 150, 145],
            [120, 80, 50],
            [86, 140, 40],
            [222, 208, 168],
            [240, 240, 245],
        ]
        .iter()
        .map(|c| c.iter().chain(&[255]).copied().cycle().take(64).collect())
        .collect(),
        // The D39 table for air, rock, soil, grass, sand and snow.
        roughness: vec![1.0, 0.8, 0.9, 0.85, 0.7, 0.55],
    };
    let prepared = sand_and_grass.prepare().expect("textures");
    s.passes
        .terrain
        .set_material_textures(&s.device, &s.queue, &prepared);
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let (vertices, indices) = strip(12.0, 120.0, 24);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(Vec3::new(30.0, 1.2, 130.0), 120.0, true),
        )
        .expect("river");
    let at = |camera: Vec3, sun: Vec3, forward: Vec3, time_s: f32| {
        let mut f = sea_frame(camera, sun, forward, w, h);
        f.water.time_s = time_s;
        f
    };
    let low_sun = Vec3::new(0.2, 0.25, -1.0);
    let noon = Vec3::new(0.3, 1.0, 0.4);
    let afternoon = Vec3::new(0.5, 0.6, -0.6);
    let views = [
        (
            "shore",
            at(
                Vec3::new(0.0, 3.7, 5.0),
                afternoon,
                Vec3::new(0.0, -0.12, -1.0),
                0.0,
            ),
        ),
        (
            "shore-glint",
            at(
                Vec3::new(0.0, 3.7, 5.0),
                low_sun,
                Vec3::new(0.0, -0.06, -1.0),
                3.0,
            ),
        ),
        (
            "shallows-down",
            at(
                Vec3::new(0.0, 14.0, -10.0),
                noon,
                Vec3::new(0.0, -0.9, -1.0),
                0.0,
            ),
        ),
        (
            "shore-high",
            at(
                Vec3::new(-40.0, 60.0, 60.0),
                noon,
                Vec3::new(0.2, -0.35, -1.0),
                0.0,
            ),
        ),
        (
            "river",
            at(
                Vec3::new(10.0, 5.0, 10.0),
                noon,
                Vec3::new(0.4, -0.25, 1.0),
                0.0,
            ),
        ),
        (
            "under-water",
            at(
                Vec3::new(0.0, -2.0, -70.0),
                noon,
                Vec3::new(0.0, 0.15, -1.0),
                0.0,
            ),
        ),
        (
            "orbit",
            at(
                Vec3::new(0.0, 1.5e6, 0.0),
                Vec3::new(0.5, 0.8, 0.3),
                Vec3::new(0.0, -1.0, 0.1),
                0.0,
            ),
        ),
        ("orbit-10km", {
            // 100 km over the 10 km parameter run, every ocean pixel marched.
            let mut f = enabled(&frame_input(
                10_000.0,
                1.0e5,
                Vec3::new(0.5, 0.8, 0.3),
                Vec3::new(0.0, -1.0, 0.1),
                w,
                h,
            ));
            f.camera_offset_m = Vec3::new(0.0, 1.0e5, 0.0);
            f
        }),
        (
            "orbit-dry",
            at(
                Vec3::new(0.0, 1.5e6, 0.0),
                Vec3::new(0.5, 0.8, 0.3),
                Vec3::new(0.0, -1.0, 0.1),
                0.0,
            ),
        ),
    ];
    let only = std::env::var("VX_PREVIEW_ONLY").ok();
    for (name, frame) in views {
        if only.as_deref().is_some_and(|o| !name.contains(o)) {
            continue;
        }
        if name.ends_with("dry") {
            s.set_level_map(64, |_, _, _| f32::MIN);
        }
        s.render(&frame, 3);
        let rgb = s.read_display();
        let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
        for px in rgb {
            ppm.extend_from_slice(&px);
        }
        let path = std::path::Path::new(&dir).join(format!("water-{name}.ppm"));
        std::fs::write(&path, ppm).expect("write preview");
        eprintln!("wrote {}", path.display());
    }
}

/// Times the lighting pass over water with parts of the water shading cut out by an early
/// return, to show where its time goes. `cargo test -p vx_render water_cost_breakdown --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn water_cost_breakdown() {
    let Some(mut s) = Scene::new(1920, 1080) else {
        return;
    };
    let (w, h) = (s.width, s.height);
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let sun = Vec3::new(0.4, 0.6, -0.7);
    let frames = [
        (
            "all water from 30 m",
            sea_frame(
                Vec3::new(0.0, 30.0, -80.0),
                sun,
                Vec3::new(0.0, -1.0, -0.3),
                w,
                h,
            ),
        ),
        (
            "orbit",
            sea_frame(
                Vec3::new(0.0, 1.5e6, 0.0),
                sun,
                Vec3::new(0.0, -1.0, 0.0),
                w,
                h,
            ),
        ),
    ];
    let base = super::super::WATER_WGSL;
    // Each cut inserts an early return after the named line.
    let cut = |after: &str, early: &str| {
        assert!(base.contains(after), "{after}");
        base.replacen(
            after,
            &format!("{after}\n    if water.params.x > -1.0 {{ {early} }}"),
            1,
        )
    };
    let variants = [
        ("baseline", base.to_owned()),
        (
            "detection only",
            cut(
                "fn shade_water(ray: vec3<f32>, hit: WaterHit, t_ground: f32, h_ground: f32) -> WaterShade {",
                "var o: WaterShade; o.surface = vec3<f32>(0.0, 0.0, 0.1); o.through = vec3<f32>(0.0); return o;",
            ),
        ),
        (
            "no waves",
            cut(
                "fn waves_at(q: vec3<f32>, distance: f32, cos_incidence: f32) -> vec4<f32> {",
                "return vec4<f32>(0.0);",
            ),
        ),
        (
            "no sky",
            cut(
                "fn sky_reflection(dir: vec3<f32>, light: SurfaceLight, fresnel: f32) -> vec3<f32> {",
                "return light.sky;",
            ),
        ),
        (
            "no surface light",
            cut(
                "fn surface_light(r: f32, up: vec3<f32>) -> SurfaceLight {",
                "var l: SurfaceLight; l.sun = vec3<f32>(1.0); l.sky = vec3<f32>(0.2); \
                 l.moon = vec3<f32>(0.0); l.moon_direction = up; return l;",
            ),
        ),
    ];
    let device = s.device.clone();
    for (name, source) in variants {
        s.passes
            .reload_shader(&device, "water.wgsl", &source)
            .expect(name);
        for (view, frame) in &frames {
            let m = measure(&mut s, frame, 20);
            eprintln!("{name}, {view}: lighting {} ms", show(m.lighting));
        }
    }
}

/// Times the lighting pass with parts of the material model of D39 cut out, with the water off
/// and on, to show where its time goes. `cargo test -p vx_render lighting_cost_breakdown --
/// --ignored --nocapture`.
#[test]
#[ignore]
fn lighting_cost_breakdown() {
    let Some(mut s) = Scene::new(1920, 1080) else {
        return;
    };
    let (w, h) = (s.width, s.height);
    beach(&mut s);
    s.set_level_map(64, |_, _, _| 0.0);
    let sun = Vec3::new(0.4, 0.6, -0.7);
    let frames = [
        (
            "all terrain or water from 30 m",
            sea_frame(
                Vec3::new(0.0, 30.0, -80.0),
                sun,
                Vec3::new(0.0, -1.0, -0.3),
                w,
                h,
            ),
        ),
        (
            "orbit",
            sea_frame(
                Vec3::new(0.0, 1.5e6, 0.0),
                sun,
                Vec3::new(0.0, -1.0, 0.0),
                w,
                h,
            ),
        ),
    ];
    let base = crate::lighting::LIGHTING_WGSL;
    let cut = |pairs: &[(&str, &str)]| {
        let mut source = base.to_owned();
        for (from, to) in pairs {
            assert!(source.contains(from), "{from}");
            source = source.replacen(from, to, 1);
        }
        source
    };
    let no_sh = (
        "out.sh = dot(sky_sh.coefficients[0].rgb,",
        "out.sh = dot(vec3<f32>(0.0),",
    );
    let no_env = (
        "        radiance += env * (env_brdf(F0_DIELECTRIC, m.roughness, n_v) * specular_occlusion(n_v, occlusion, m.roughness));",
        "",
    );
    let no_ggx = (
        "    out.specular = ggx_lobe(n, v, l, m.roughness) * fresnel_schlick(F0_DIELECTRIC, dot(v, normalize(v + l)));",
        "    out.specular = 0.0;",
    );
    let variants = [
        ("baseline", cut(&[])),
        (
            "a sky SH written",
            cut(&[(
                "out.sh = dot(sky_sh.coefficients[0].rgb, vec3<f32>(0.2126, 0.7152, 0.0722)) > SH_MIN;",
                "out.sh = frame.params.z > -1.0;",
            )]),
        ),
        ("no sky SH code", cut(&[no_sh])),
        ("no specular ambient", cut(&[no_env])),
        ("no GGX direct", cut(&[no_ggx])),
        (
            "Lambert only, no sky SH code",
            cut(&[no_sh, no_env, no_ggx]),
        ),
    ];
    let device = s.device.clone();
    for (name, source) in variants {
        s.passes
            .reload_shader(&device, "lighting.wgsl", &source)
            .expect(name);
        for (view, frame) in &frames {
            let dry_frame = FrameInput {
                water: WaterView {
                    enabled: false,
                    ..frame.water
                },
                ships: &[],
                ship_light: None,
                panel: None,
                egui: None,
                hologram: None,
                ..*frame
            };
            let dry = measure(&mut s, &dry_frame, 20);
            let wet = measure(&mut s, frame, 20);
            eprintln!(
                "{name}, {view}: lighting {} off, {} on",
                show(dry.lighting),
                show(wet.lighting)
            );
        }
    }
}

/// A corridor of `width_m` whose surface lies at `y(d)` metres above the camera at `d` metres
/// ahead (along -z), from `d0_m` to `d1_m` in `pieces` pieces, of still water that never fades,
/// counter clockwise seen from above as the river builder winds it.
fn sloped_corridor(
    width_m: f32,
    d0_m: f32,
    d1_m: f32,
    pieces: u32,
    y: impl Fn(f32) -> f32,
) -> (Vec<crate::RiverVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for k in 0..=pieces {
        let d = d0_m + (d1_m - d0_m) * k as f32 / pieces as f32;
        for x in [-0.5 * width_m, 0.5 * width_m] {
            vertices.push(crate::RiverVertex::new(
                [x, y(d), -d],
                [0.0, 0.0],
                2,
                15,
                false,
                0,
            ));
        }
    }
    for k in 0..pieces {
        let a = 2 * k;
        indices.extend_from_slice(&[a, a + 1, a + 3, a, a + 3, a + 2]);
    }
    (vertices, indices)
}

/// Pixel box `(x0, y0, x1, y1)` (inclusive) that the camera relative points project into.
fn screen_box(
    frame: &FrameInput,
    width: u32,
    height: u32,
    points: &[Vec3],
) -> (u32, u32, u32, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for p in points {
        let c = frame.view_proj * p.extend(1.0);
        let ndc = c.truncate() / c.w;
        let x = ((0.5 * ndc.x + 0.5) * width as f32) as u32;
        let y = ((0.5 - 0.5 * ndc.y) * height as f32) as u32;
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    (x0, y0, x1.min(width - 1), y1.min(height - 1))
}

/// Writes `image` as `water-<name>.ppm` into `$VX_PREVIEW_DIR` when it is set.
fn dump(s: &Scene, image: &[[u8; 3]], name: &str) {
    let Ok(dir) = std::env::var("VX_PREVIEW_DIR") else {
        return;
    };
    let mut ppm = format!("P6\n{} {}\n255\n", s.width, s.height).into_bytes();
    for px in image {
        ppm.extend_from_slice(px);
    }
    let path = std::path::Path::new(&dir).join(format!("water-{name}.ppm"));
    std::fs::write(&path, ppm).expect("write preview");
}

/// Share of the pixels in `b` where `wet` differs from `dry` by over 30 summed over the
/// channels: water seen steeply through its own body reads dark blue green rather than blue.
fn changed_in(s: &Scene, wet: &[[u8; 3]], dry: &[[u8; 3]], b: (u32, u32, u32, u32)) -> f32 {
    let mut hits = 0;
    let mut all = 0;
    for y in b.1..=b.3 {
        for x in b.0..=b.2 {
            let (w, d) = (s.pixel(wet, x, y), s.pixel(dry, x, y));
            let diff: i32 = (0..3)
                .map(|c| (i32::from(w[c]) - i32::from(d[c])).abs())
                .sum();
            all += 1;
            hits += u32::from(diff > 30);
        }
    }
    hits as f32 / all.max(1) as f32
}

/// Share of the pixels in `b` that `test` accepts.
fn share_in(
    s: &Scene,
    image: &[[u8; 3]],
    b: (u32, u32, u32, u32),
    test: fn([u8; 3]) -> bool,
) -> f32 {
    let mut hits = 0;
    let mut all = 0;
    for y in b.1..=b.3 {
        for x in b.0..=b.2 {
            all += 1;
            hits += u32::from(test(s.pixel(image, x, y)));
        }
    }
    hits as f32 / all.max(1) as f32
}

/// The camera stands on a bank 5 m over the water at its feet and looks up a steep reach (a
/// rise of 10 %), whose surface 100 m ahead lies 5 m above the camera (D52, M4.8 W). The ray
/// meets the surface from above, so the water is drawn although its level is over the camera's;
/// before M4.8 the water rejected every corridor above the camera's altitude, which hid the
/// reaches upstream of a walker.
#[test]
fn river_seen_from_below_its_level_is_drawn() {
    let Some(mut s) = Scene::new(480, 288) else {
        eprintln!("no GPU adapter available, skipping river_seen_from_below_its_level_is_drawn");
        return;
    };
    let surface = |d: f32| -5.0 + 0.1 * d;
    // Ground 2 m under the surface everywhere ahead, a plane rising with the reach.
    s.terrain(
        Vec3::new(-100.0, 0.0, -200.0),
        200.0,
        4,
        |_, z| surface(200.0 - z) - 2.0,
        |_| BROWN,
    );
    s.set_level_map(8, |_, _, _| f32::MIN);
    let frame = enabled(&frame_input(
        RADIUS_M,
        2.0,
        Vec3::new(0.0, 0.7, 0.7),
        Vec3::new(0.0, 0.0, -1.0),
        s.width,
        s.height,
    ));
    s.render(&frame, 3);
    let dry = s.read_display();
    let (vertices, indices) = sloped_corridor(30.0, 20.0, 160.0, 14, surface);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(Vec3::ZERO, 200.0, true),
        )
        .expect("corridor");
    s.render(&frame, 3);
    let wet = s.read_display();
    dump(&s, &dry, "upstream-dry");
    dump(&s, &wet, "upstream");
    let at = |d: f32, x: f32| Vec3::new(x, surface(d), -d);
    let b = screen_box(
        &frame,
        s.width,
        s.height,
        &[
            at(80.0, -9.0),
            at(80.0, 9.0),
            at(120.0, -9.0),
            at(120.0, 9.0),
        ],
    );
    assert!(b.0 < b.2 && b.1 < b.3, "the box is on screen: {b:?}");
    assert!(
        share_in(&s, &dry, b, red_over_blue) > 0.9,
        "the dry ground fills the box {b:?}"
    );
    let share = share_in(&s, &wet, b, blue_over_red);
    assert!(
        share > 0.9,
        "water covers {:.0} % of the corridor's box {b:?}",
        100.0 * share
    );
}

/// A corridor seen from beneath (a reach above the camera, its underside towards the eye) does
/// not take the pixel from a reach behind it that is seen from above: the steep reach of a fall
/// beyond keeps its water (D52, M4.8 W). Before M4.8 the nearer corridor held the river depth
/// target, was then rejected, and the reach behind it was lost.
#[test]
fn a_lower_reach_behind_a_higher_one_keeps_its_pixels() {
    let Some(mut s) = Scene::new(320, 192) else {
        eprintln!("no GPU adapter available, skipping a_lower_reach_behind_a_higher_one");
        return;
    };
    // The fall: a reach rising 45 degrees from 4 m above the camera at 40 m ahead.
    let fall = |d: f32| 4.0 + (d - 40.0);
    s.terrain(
        Vec3::new(-50.0, 0.0, -100.0),
        100.0,
        8,
        |_, z| {
            let d = 100.0 - z;
            if d < 40.0 { 0.0 } else { fall(d) - 2.0 }
        },
        |_| BROWN,
    );
    s.set_level_map(8, |_, _, _| f32::MIN);
    let frame = enabled(&frame_input(
        RADIUS_M,
        2.0,
        Vec3::new(0.0, 0.7, 0.7),
        Vec3::new(0.0, 0.35, -1.0),
        s.width,
        s.height,
    ));
    s.render(&frame, 3);
    let dry = s.read_display();
    let (fall_vertices, fall_indices) = sloped_corridor(30.0, 40.0, 70.0, 6, fall);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &fall_vertices,
            &fall_indices,
            placed(Vec3::ZERO, 100.0, true),
        )
        .expect("fall");
    s.render(&frame, 3);
    let alone = s.read_display();
    dump(&s, &alone, "fall-alone");
    let at = |d: f32, x: f32| Vec3::new(x, fall(d), -d);
    let b = screen_box(
        &frame,
        s.width,
        s.height,
        &[at(50.0, -8.0), at(50.0, 8.0), at(60.0, -8.0), at(60.0, 8.0)],
    );
    assert!(b.0 < b.2 && b.1 < b.3, "the box is on screen: {b:?}");
    let share_alone = changed_in(&s, &alone, &dry, b);
    // A flat reach 3 m over the camera from 5 to 40 m ahead, wide, seen from beneath, in front.
    let (over_vertices, over_indices) = sloped_corridor(60.0, 5.0, 40.0, 4, |_| 3.0);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &over_vertices,
            &over_indices,
            placed(Vec3::ZERO, 100.0, true),
        )
        .expect("reach overhead");
    s.render(&frame, 3);
    let both = s.read_display();
    let share_both = changed_in(&s, &both, &dry, b);
    let moved = changed_in(&s, &both, &alone, b);
    assert!(
        share_alone > 0.9 && share_both > 0.9,
        "the fall's water covers {:.0} % of its box {b:?} alone and {:.0} % behind the reach overhead",
        100.0 * share_alone,
        100.0 * share_both
    );
    assert!(
        moved < 0.02,
        "the reach overhead changes {:.0} % of the fall's pixels",
        100.0 * moved
    );
}

/// Share of the pixels of the corridor's middle (the 8 m by 30 m strip 3 m under the camera of
/// [`shore_frame`], its valley carved to level 7 and its channel to level 4) that water changes,
/// over flat ground standing `rise_m` over the water on a chunk of `ground_voxel_m` voxels.
fn water_over_ground(rise_m: f32, ground_voxel_m: f32) -> Option<(f32, u32)> {
    use crate::river::tests::{STILL, StripWater};
    let mut s = Scene::new(160, 96)?;
    let size_m = 32.0 * ground_voxel_m;
    s.flat(
        Vec3::new(-0.5 * size_m, -3.0 + rise_m, -size_m + 2.0),
        size_m,
        BROWN,
    );
    s.set_level_map(8, |_, _, _| f32::MIN);
    let mut frame = enabled(&shore_frame(RADIUS_M, s.width, s.height));
    // Far fade distances beyond the scene, so only the ground decides.
    frame.water.carve_fade = Some(crate::CarveFade {
        lod_radius_chunks: 1000.0,
        coarsest_voxel_m: 8192.0,
        valley_levels_over_channel: 3,
    });
    s.render(&frame, 3);
    let dry = s.read_display();
    let _ = s.passes.water.coverage.take();
    let water = StripWater {
        carve_level: 7,
        ..STILL
    };
    let (vertices, indices) = crate::river::tests::strip_of(8.0, 30.0, 6, water);
    s.passes
        .river
        .upload_mesh(
            &s.device,
            &s.queue,
            &vertices,
            &indices,
            placed(Vec3::new(0.0, -3.0, -1.0), 30.0, true),
        )
        .expect("corridor");
    s.render(&frame, 3);
    let wet = s.read_display();
    let counted = s
        .passes
        .water
        .coverage
        .take()
        .last()
        .map_or(0, |c| c.river_samples);
    dump(&s, &wet, &format!("coarse-{rise_m}-{ground_voxel_m}"));
    let at = |z: f32, x: f32| Vec3::new(x, -3.0, -z);
    let b = screen_box(
        &frame,
        s.width,
        s.height,
        &[at(6.0, -2.5), at(6.0, 2.5), at(20.0, -2.5), at(20.0, 2.5)],
    );
    Some((changed_in(&s, &wet, &dry, b), counted))
}

/// Ground too coarse to carve a river's channel (D52, M4.8 W): a chunk of 64 m voxels (level 6)
/// under a reach whose channel is carved only to level 4 holds its bed at the water line or
/// above it. The water is drawn over that ground, with its bed at the level and with the ground
/// a metre over the water, as it would be once the octree refines; ground of 1 m voxels, which
/// carves the channel, still hides a corridor a metre under it (a bank).
#[test]
fn water_shows_over_ground_too_coarse_to_carve_its_channel() {
    let Some((level, level_counted)) = water_over_ground(0.0, 64.0) else {
        eprintln!("no GPU adapter available, skipping water_shows_over_ground_too_coarse");
        return;
    };
    let Some((over, _)) = water_over_ground(1.0, 64.0) else {
        return;
    };
    let Some((fine, fine_counted)) = water_over_ground(1.0, 1.0) else {
        return;
    };
    // The river coverage count (`river_missing_frames`) sees what the image shows.
    assert!(level_counted > 50, "river pixels counted: {level_counted}");
    assert_eq!(fine_counted, 0, "no river pixels behind the bank");
    println!(
        "water over coarse ground at the level {:.2}, a metre over it {:.2}, fine ground a metre over it {:.2}",
        level, over, fine
    );
    assert!(
        level > 0.85 && over > 0.85,
        "the coarse ground covers the water"
    );
    assert!(fine < 0.05, "a fine bank hides the corridor under it");
}
