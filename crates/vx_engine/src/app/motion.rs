//! What moves in a frame, in the one order that keeps a picture whole (D81, D86): in each fixed
//! step the ships, then the walker, then the game; after the last one the poses of the picture,
//! and last the camera, at the walker's eye in those poses, as far between its own steps.

use glam::DVec3;
use vx_core::FixedStep;

use crate::control::ViewController;
use crate::control::player::{PlayerMode, STEP_S};
use crate::scene::PlanetScene;
use crate::ship::Ships;
use crate::ship::around::Terrain;

/// The planet as a walker and a ship feel it.
pub(crate) trait Ground {
    /// Signed distance to the ground at a body fixed point.
    fn distance_m(&self, p: DVec3) -> f64;
    fn gravity_m_s2(&self) -> f64;
    /// What the ships fly over; `None` where nothing makes ground for them, and they stay put.
    fn terrain(&self) -> Option<Terrain<'_>>;
}

impl Ground for PlanetScene {
    fn distance_m(&self, p: DVec3) -> f64 {
        self.distance_m_at(p)
    }

    fn gravity_m_s2(&self) -> f64 {
        self.planet().surface_gravity_m_s2
    }

    fn terrain(&self) -> Option<Terrain<'_>> {
        Some(PlanetScene::terrain(self))
    }
}

/// What a frame moves. `ground` is `None` while there is no world.
pub(crate) struct Moving<'a> {
    pub clock: &'a mut FixedStep,
    pub view: &'a mut ViewController,
    pub ships: &'a mut Ships,
    pub ground: Option<&'a dyn Ground>,
}

/// The owner of what moves.
pub(crate) trait Mover {
    fn moving(&mut self) -> Moving<'_>;
    /// The game's part of a step, after the engine's.
    fn game_step(&mut self);
}

/// Runs the fixed steps that `dt_s` of real time covers and sets the poses of the picture. The
/// keys held at its start hold for all the steps. The walker steps in walk mode, with a world and
/// without a scripted flight; the camera of a flight and of the fly mode is the caller's.
pub(crate) fn run_steps(mover: &mut impl Mover, dt_s: f64) {
    let Moving { clock, view, .. } = mover.moving();
    let steps = clock.advance(dt_s);
    let input = view.input;
    for _ in 0..steps {
        let Moving {
            view,
            ships,
            ground,
            ..
        } = mover.moving();
        view.player.mark();
        ships.step(STEP_S, &view.player, view.camera.position.m, ground);
        if let (Some(ground), true) = (ground, walks(view)) {
            let field = |p: DVec3| ground.distance_m(p);
            let at_ship = view.aboard().is_some() || ships.beside(view.player.feet().m).is_some();
            let begin = ships.begin_span();
            view.step_walker(input, STEP_S, ground.gravity_m_s2(), ships, &field);
            // The plain walker is no cost of the ships.
            if at_ship {
                ships.spend(begin);
            }
        }
        mover.game_step();
    }
    let Moving {
        clock,
        view,
        ships,
        ground,
    } = mover.moving();
    let alpha = clock.alpha();
    ships.begin_frame(alpha);
    view.follow_lens(ships, dt_s);
    // A passenger stays with the ship while the world is built again.
    if walks(view) && (ground.is_some() || view.aboard().is_some()) {
        view.follow_ships(ships, alpha);
        view.end_picture(ships, ground, dt_s);
    }
}

fn walks(view: &ViewController) -> bool {
    view.flight.is_none() && view.player.mode == PlayerMode::Walk
}

#[cfg(test)]
mod tests {
    use vx_core::{Projection, WorldPos};

    use super::*;
    use crate::control::camera::FlyCamera;
    use crate::control::geometry::radial_up;
    use crate::control::player::{BODY_RADIUS_M, EYE_ABOVE_FEET_M, MAX_STEPS_PER_FRAME, Player};
    use crate::harness::flight::{FastFlight, Flight};
    use crate::scene::tests::scene;

    struct Rig {
        clock: FixedStep,
        view: ViewController,
        ships: Ships,
        scene: Option<PlanetScene>,
        game_steps: u32,
    }

    impl Mover for Rig {
        fn moving(&mut self) -> Moving<'_> {
            Moving {
                clock: &mut self.clock,
                view: &mut self.view,
                ships: &mut self.ships,
                ground: self.scene.as_ref().map(|s| s as &dyn Ground),
            }
        }

        fn game_step(&mut self) {
            self.game_steps += 1;
        }
    }

    /// Automated runs hold the sky at warp 0 and the walk test still walks.
    #[test]
    fn the_walker_steps_while_the_sky_is_held() {
        let mut scene = scene();
        scene.sky_mut().set_warp(0.0);
        let sky_s = scene.sky().time_s();
        let ground = scene.planet().radius_m() + scene.sampler().height_m(DVec3::Y);
        let eye = DVec3::Y * (ground + BODY_RADIUS_M + EYE_ABOVE_FEET_M);
        let position = WorldPos::body_fixed(eye);
        let projection = Projection {
            fov_y_rad: 1.0,
            aspect: 1.5,
            near_m: 0.05,
        };
        let mut walker = Player::new(PlayerMode::Walk, position);
        walker.stand_under_eye(eye, &radial_up);
        let start = walker.feet().m;
        let camera = FlyCamera::looking_at(position, eye + DVec3::X, projection);
        let mut rig = Rig {
            clock: FixedStep::new(STEP_S, MAX_STEPS_PER_FRAME),
            view: ViewController::new(camera, walker, true),
            ships: Ships::new(true),
            scene: Some(scene),
            game_steps: 0,
        };
        rig.view.input.forward = true;
        for _ in 0..60 {
            if let Some(scene) = &mut rig.scene {
                scene.advance_sky(1.0 / 60.0);
            }
            run_steps(&mut rig, 1.0 / 60.0);
        }
        assert!((119..=121).contains(&rig.game_steps), "{}", rig.game_steps);
        let walked = (rig.view.player.feet().m - start).length();
        assert!(walked > 1.0, "walked {walked} m");
        assert_eq!(rig.view.camera.position.m, rig.view.player.drawn_eye().0);

        // The clock goes on for the game while the walker does not: flying, on a scripted flight,
        // which leaves the walk mode as it is, or without a world.
        let feet = rig.view.player.feet().m;
        let sky = rig.scene.as_ref().map(PlanetScene::sky);
        assert_eq!(sky.map(crate::scene::sky::Sky::time_s), Some(sky_s));
        rig.game_steps = 0;
        rig.view.player.mode = PlayerMode::Fly;
        run_steps(&mut rig, STEP_S);
        rig.view.player.mode = PlayerMode::Walk;
        let flight = FastFlight::new(ground, DVec3::Y, DVec3::X, 300.0, 300.0, 30.0);
        rig.view.flight = Some(Flight::Fast(flight));
        run_steps(&mut rig, STEP_S);
        rig.view.flight = None;
        rig.scene = None;
        run_steps(&mut rig, STEP_S);
        assert!((2..=4).contains(&rig.game_steps), "{}", rig.game_steps);
        assert_eq!(rig.view.player.feet().m, feet);
    }
}
