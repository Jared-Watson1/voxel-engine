//! The instruments on their way to the renderer (D90). They are drawn once and not again until they
//! change, so a frame that the window does not take, minimised or without a surface, must lose
//! nothing of them.

use egui::{ClippedPrimitive, TextureId, TexturesDelta};
use vx_render::EguiFrame;

#[derive(Default)]
pub(super) struct PanelQueue {
    /// Until the renderer has drawn them.
    waiting: Option<Vec<ClippedPrimitive>>,
    /// What egui changed of its textures. It says so only once.
    textures: TexturesDelta,
    /// Textures that egui is done with, but the picture that waits may not be.
    let_go: Vec<TextureId>,
}

impl PanelQueue {
    /// Takes what a pass of egui has changed, with the picture if the game drew one.
    pub fn add(&mut self, mut textures: TexturesDelta, picture: Option<Vec<ClippedPrimitive>>) {
        let let_go = std::mem::take(&mut textures.free);
        // Textures are held back only when they are freed, not when they change. Egui clears its
        // font atlas once that is mostly full and sends it whole; a picture that waits then would
        // show wrong letters until the next one. It waits only while the window takes no frames.
        if picture.is_some() {
            self.waiting = picture;
            self.free_let_go();
        }
        self.textures.append(textures);
        self.let_go.extend(let_go);
    }

    /// The picture that they were in is gone.
    fn free_let_go(&mut self) {
        let mut gone = TexturesDelta::default();
        gone.free.extend(self.let_go.drain(..));
        self.textures.append(gone);
    }

    /// What the renderer gets this frame. It takes the textures even if it then skips the frame.
    pub fn frame(&mut self) -> Option<EguiFrame<'_>> {
        let primitives = self.waiting.as_ref()?;
        Some(EguiFrame {
            primitives,
            textures_delta: std::mem::take(&mut self.textures),
            pixels_per_point: 1.0,
        })
    }

    /// The renderer has drawn the picture.
    pub fn presented(&mut self) {
        self.waiting = None;
        self.free_let_go();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use egui::epaint::Primitive;
    use egui::{Color32, ColorImage, Context, LayerId, Rect, TextureHandle, vec2};

    use super::*;

    /// Which textures the renderer holds. It takes and frees them in every frame, and draws in those
    /// that are not skipped.
    #[derive(Default)]
    struct Held(HashSet<TextureId>);

    impl Held {
        /// The textures of the picture drawn, if there was one.
        fn frame(&mut self, queue: &mut PanelQueue, skipped: bool) -> Option<Vec<TextureId>> {
            let ui = queue.frame()?;
            let mut textures = ui.textures_delta;
            self.0.extend(textures.set.drain().map(|(id, _)| id));
            let used = ui.primitives.iter().filter_map(|p| match &p.primitive {
                Primitive::Mesh(mesh) => Some(mesh.texture_id),
                Primitive::Callback(_) => None,
            });
            let used: Vec<TextureId> = used.collect();
            if !skipped {
                for id in &used {
                    assert!(self.0.contains(id), "{id:?} is not there");
                }
            }
            for id in textures.free.drain() {
                self.0.remove(&id);
            }
            if skipped {
                return None;
            }
            queue.presented();
            Some(used)
        }
    }

    fn planet(ctx: &Context) -> TextureHandle {
        let image = ColorImage::filled([4, 4], Color32::GREEN);
        ctx.load_texture("planet", image, egui::TextureOptions::LINEAR)
    }

    /// A pass of egui that draws a text and the planet, or that draws nothing.
    fn pass(ctx: &Context, queue: &mut PanelQueue, planet: Option<&TextureHandle>) {
        let out = ctx.run_pass(egui::RawInput::default(), |ctx| {
            if let Some(planet) = planet {
                let painter = ctx.layer_painter(LayerId::background());
                let rect = Rect::from_min_size(egui::Pos2::ZERO, vec2(50.0, 50.0));
                painter.debug_rect(rect, Color32::RED, "72 KM");
                let all = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                painter.image(planet.id(), rect, all, Color32::WHITE);
            }
        });
        let picture = planet.map(|_| ctx.tessellate(out.shapes, 1.0));
        queue.add(out.textures_delta, picture);
    }

    #[test]
    fn skipped_frames_keep_the_picture_and_its_textures() {
        let (ctx, mut queue, mut held) =
            (Context::default(), PanelQueue::default(), Held::default());
        let image = planet(&ctx);
        pass(&ctx, &mut queue, Some(&image));
        for _ in 0..100 {
            assert_eq!(held.frame(&mut queue, true), None);
            // The game draws nothing new meanwhile.
            pass(&ctx, &mut queue, None);
        }
        let drawn = held.frame(&mut queue, false).unwrap();
        assert!(drawn.contains(&image.id()) && drawn.contains(&TextureId::default()));
        assert_eq!(held.frame(&mut queue, false), None, "it is drawn once");
    }

    #[test]
    fn a_picture_that_waits_keeps_a_texture_that_the_game_let_go() {
        for skipped_before in [false, true] {
            let ctx = Context::default();
            let (mut queue, mut held) = (PanelQueue::default(), Held::default());
            let image = planet(&ctx);
            let id = image.id();
            pass(&ctx, &mut queue, Some(&image));
            if skipped_before {
                held.frame(&mut queue, true);
            }
            drop(image);
            pass(&ctx, &mut queue, None);
            held.frame(&mut queue, true);
            assert!(held.frame(&mut queue, false).unwrap().contains(&id));
            // It goes with the picture after.
            let next = planet(&ctx);
            pass(&ctx, &mut queue, Some(&next));
            held.frame(&mut queue, false).unwrap();
            assert!(!held.0.contains(&id) && held.0.contains(&next.id()));
        }
    }

    #[test]
    fn the_newest_of_several_pictures_is_drawn() {
        let (ctx, mut queue, mut held) =
            (Context::default(), PanelQueue::default(), Held::default());
        let first = planet(&ctx);
        pass(&ctx, &mut queue, Some(&first));
        held.frame(&mut queue, true);
        let old = first.id();
        drop(first);
        let second = planet(&ctx);
        pass(&ctx, &mut queue, Some(&second));
        held.frame(&mut queue, true);
        let drawn = held.frame(&mut queue, false).unwrap();
        assert!(drawn.contains(&second.id()) && !drawn.contains(&old));
        // The first one is let go in the end.
        for _ in 0..2 {
            pass(&ctx, &mut queue, Some(&second));
            held.frame(&mut queue, false).unwrap();
        }
        assert!(!held.0.contains(&old));
    }
}
