//! The plants a ship keeps out of itself (D91).

use glam::{DVec3, Quat};
use vx_core::LightingParams;
use vx_core::shadow::{CascadeInputs, CascadeState, fit_cascades};

use super::*;
use crate::{MAX_SHIPS, ShadowLight, ShadowMaps, ShadowView, ShipDraw, ShipHandle};

/// Where the plant's foot stands in the ship of [`ship`], and a box about it.
const FOOT: Vec3 = Vec3::new(5.0, 0.0, 2.0);
const HALF: Vec3 = Vec3::new(3.0, 1.0, 0.5);

/// A turned ship that holds the plant at `foot` at its own [`FOOT`], with one box.
fn ship(foot: Vec3, centre: Vec3, half: Vec3) -> ShipDraw {
    let turn = Quat::from_rotation_y(0.6);
    ShipDraw {
        mesh: ShipHandle(0),
        offset_m: foot - turn * FOOT,
        rotation: turn,
        pieces: Vec::new(),
        rooms: 0,
        lamps: 0.0,
        lamp_scale: 0.0,
        clear_of_plants: [(Vec3::ZERO, Vec3::ZERO), (centre, half)],
    }
}

/// A box clears the plant whose foot is inside and no other. Of more ships than the shader has
/// boxes for, in any order, the nearest keep theirs.
#[test]
fn the_nearest_ships_keep_plants_out() {
    let Some(OneBox {
        device,
        queue,
        mut passes,
        placement,
        ..
    }) = one_box()
    else {
        return;
    };
    let mut with = |ships: &[ShipDraw]| red_pixels_with(&mut passes, &device, &queue, ships);
    let foot = placement.offset_m;
    let one = |centre, half| [ship(foot, centre, half)];
    let drawn = with(&[]);
    assert!(drawn > 20);
    assert_eq!(with(&one(FOOT, HALF)), 0, "a plant stands in the ship");
    assert_eq!(with(&one(FOOT + Vec3::X * 2.9, HALF)), 0);
    assert_eq!(with(&one(FOOT + Vec3::X * 3.1, HALF)), drawn);
    assert_eq!(with(&one(FOOT + Vec3::Z * 0.6, HALF)), drawn);
    assert_eq!(with(&one(FOOT + Vec3::Y * 1.1, HALF)), drawn);
    assert_eq!(with(&one(FOOT, Vec3::ZERO)), drawn, "a box without a size");

    let row = |distance_m: f32| {
        let mut ships: Vec<ShipDraw> = (0..2 * MAX_CLEAR_BOXES)
            .map(|i| {
                let aside = Vec3::new(i as f32, 0.0, -distance_m);
                ship(foot + aside, FOOT, HALF)
            })
            .collect();
        ships.push(ship(foot, FOOT, HALF));
        ships
    };
    assert!(row(0.0).len() > MAX_SHIPS);
    assert_eq!(with(&row(200.0)), 0, "farther ships took the boxes");
    // Behind the camera, 5 m away: all of them nearer than the plant, whose ship goes without.
    assert_eq!(with(&row(-45.0)), drawn);
}

/// Instances over all draws of every view of the last frame: the main view, then the cascades.
fn instances_by_view(passes: &FramePasses, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u32> {
    let v = &passes.vegetation;
    let copy = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("draw args copy"),
        size: v.args.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&v.args, 0, &copy, 0, v.args.size());
    queue.submit([encoder.finish()]);
    copy.map_async(wgpu::MapMode::Read, .., |r| r.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let bytes = copy.get_mapped_range(..).expect("mapped");
    let draws = v.models.as_ref().expect("models").prepared.draws.len();
    let slots = (1 + v.shadow_draws.len()) * draws * ARGS_BYTES as usize;
    let args: &[Args] = bytemuck::cast_slice(&bytes[..slots]);
    args.chunks_exact(draws)
        .map(|view| view.iter().map(|a| a.instance_count).sum())
        .collect()
}

/// A plant that a ship clears throws no shadow either: it leaves the list of every cascade.
#[test]
fn a_cleared_plant_leaves_the_shadow_lists() {
    let Some(OneBox {
        device,
        queue,
        mut passes,
        placement,
        ..
    }) = one_box()
    else {
        return;
    };
    let params = LightingParams::default();
    passes.shadow.configure(
        &device,
        ShadowMaps {
            size: params.shadow_map_size,
            cascades: params.shadow_cascades,
            caster_reach_m: params.shadow_caster_reach_m as f32,
        },
    );
    let direction = DVec3::new(0.3, 0.8, 0.5).normalize();
    let camera_m = DVec3::Y * 10_030.0;
    let inputs = CascadeInputs {
        camera_m,
        forward: DVec3::NEG_Z,
        tan_half_fov_y: 30.0_f64.to_radians().tan(),
        aspect: 16.0 / 9.0,
        light_direction: direction,
        height_above_ground_m: 8.0,
        frame: 0,
    };
    let mut states = [CascadeState::default(); 4];
    let plan = fit_cascades(&inputs, &params, &mut states);
    let light = ShadowLight {
        direction: direction.as_vec3(),
        illuminance: Vec3::ONE,
    };
    let shadow = ShadowView::from_fit(light, &plan, &states, camera_m);
    assert!(shadow.is_some());
    let mut lists = |ships: &[ShipDraw]| {
        draw_ships(&mut passes, &device, &queue, ships, shadow);
        instances_by_view(&passes, &device, &queue)
    };
    let open = lists(&[]);
    assert!(open.len() > 1, "no cascade holds plants");
    assert!(
        open[0] > 0 && open[1..].iter().sum::<u32>() > 0,
        "the plant is in no list: {open:?}"
    );
    let cleared = lists(&[ship(placement.offset_m, FOOT, HALF)]);
    assert_eq!(cleared, vec![0; open.len()]);
}
