//! The scripts of automated runs that act as a player would: the walk of `--walk-test`, its course
//! along a river (`--river-walk`) and the brushes of `--edit-test`. The caller runs them on
//! measured frames only.

use glam::DVec3;
use vx_voxel::{BrushOp, Material};
use vx_worldgen::PlanetSampler;

use super::peaks::BenchPeaks;
use super::river_walk::RiverWalk;
use crate::control::camera::{FlyCamera, MoveInput};
use crate::control::player::{self, Player};
use crate::scene::PlanetScene;
use crate::scene::edits::apply_brush_along_view;

/// Frames between scripted brushes in `--edit-test`.
const EDIT_TEST_INTERVAL_FRAMES: u64 = 30;
/// `--river-walk`: frames between samples of the river function for the heading.
const RIVER_WALK_STEER_FRAMES: u64 = 6;
/// `--river-walk`: pitch of the view along the bank, degrees.
const RIVER_WALK_PITCH_DEG: f64 = -12.0;
/// `--walk-test`: sprint on alternate spans of this length, a jump pulse every few seconds.
const WALK_TEST_SPRINT_SPAN_S: f64 = 5.0;
const WALK_TEST_JUMP_EVERY_S: f64 = 3.0;
const WALK_TEST_JUMP_HOLD_S: f64 = 0.1;

/// `--walk-test`: the input `t_s` seconds into the measurement. It walks forward along the view,
/// sprinting on alternate spans and jumping every few seconds, so the walker meets real terrain
/// and chunk borders during a measurement.
pub fn scripted_walk(t_s: f64) -> MoveInput {
    MoveInput {
        forward: true,
        boost: (t_s / WALK_TEST_SPRINT_SPAN_S).floor().rem_euclid(2.0) == 1.0,
        up: t_s.rem_euclid(WALK_TEST_JUMP_EVERY_S) < WALK_TEST_JUMP_HOLD_S,
        ..Default::default()
    }
}

/// `--river-walk`: turns the view along the river, downstream along the bank, a little down so
/// the water stays in the frame. The river function is sampled every few frames; `heading` keeps
/// its answer in between.
pub fn steer_river_walk(
    walk: &mut RiverWalk,
    heading: &mut Option<DVec3>,
    sampler: &PlanetSampler,
    feet_m: DVec3,
    frame_index: u64,
    camera: &mut FlyCamera,
) {
    let feet = feet_m.normalize_or_zero();
    if heading.is_none() || frame_index.is_multiple_of(RIVER_WALK_STEER_FRAMES) {
        *heading = walk.steer(sampler, feet);
    }
    if let Some(heading) = *heading {
        let pitch = RIVER_WALK_PITCH_DEG.to_radians();
        camera.face(heading * pitch.cos() + feet * pitch.sin());
    }
}

/// `--walk-test`: adds one frame of the walk to the peaks.
pub fn record_walk(peaks: &mut BenchPeaks, scene: &PlanetScene, player: &Player, frame_index: u64) {
    let feet = player.feet().m;
    if frame_index.is_multiple_of(300) {
        tracing::info!(
            "walk test: feet {:.1} {:.1} {:.1}, speed {:.2} m/s, grounded {}, clearance {:.2} m",
            feet.x,
            feet.y,
            feet.z,
            player.speed_m_s(),
            player.grounded,
            scene.distance_m_at(feet) - player::BODY_RADIUS_M
        );
    }
    peaks.walk_start_m.get_or_insert(feet);
    peaks.walk_frames += 1;
    peaks.walk_grounded_frames += u32::from(player.grounded);
    let penetration_m = player::BODY_RADIUS_M - scene.distance_m_at(feet);
    peaks.walk_penetration_m_max = peaks.walk_penetration_m_max.max(penetration_m);
}

/// `--edit-test`: a brush along the view every few frames, counted in the peaks when it changes
/// the world.
pub fn scripted_edit(
    peaks: &mut BenchPeaks,
    scene: &mut PlanetScene,
    camera: &FlyCamera,
    radius_voxels: f64,
    frame_index: u64,
) {
    let Some((op, side)) = edit_at(frame_index) else {
        return;
    };
    if apply_brush_along_view(scene, camera, op, radius_voxels, side) > 0 {
        peaks.edits += 1;
    }
}

/// The brush of a frame and its side offset in radii: three digs deepen a crater, then one place
/// builds a rock pile two radii to the right.
fn edit_at(frame_index: u64) -> Option<(BrushOp, f64)> {
    if !frame_index.is_multiple_of(EDIT_TEST_INTERVAL_FRAMES) {
        return None;
    }
    Some(
        if (frame_index / EDIT_TEST_INTERVAL_FRAMES).is_multiple_of(4) {
            (BrushOp::Place(Material::ROCK), 2.0)
        } else {
            (BrushOp::Dig, 0.0)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_walk_sprints_on_alternate_spans_and_jumps_in_pulses() {
        let at = |t_s| {
            let input = scripted_walk(t_s);
            assert!(input.forward && !input.back && !input.down);
            (input.boost, input.up)
        };
        assert_eq!(at(0.05), (false, true));
        assert_eq!(at(1.0), (false, false));
        assert_eq!(at(5.5), (true, false));
        assert_eq!(at(6.05), (true, true));
        assert_eq!(at(10.5), (false, false));
    }

    #[test]
    fn three_digs_and_a_place_follow_each_other() {
        assert!(edit_at(29).is_none());
        let script: Vec<_> = (1..=5).filter_map(|n| edit_at(30 * n)).collect();
        let dig = (BrushOp::Dig, 0.0);
        let place = (BrushOp::Place(Material::ROCK), 2.0);
        assert_eq!(script, [dig, dig, dig, place, dig]);
    }
}
