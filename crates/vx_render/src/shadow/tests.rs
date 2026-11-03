use super::*;
use crate::atmosphere::tests::wgsl_struct_layout;
use crate::lighting::lighting_source;
use crate::terrain::TERRAIN_WGSL;

const SHARED_BEGIN: &str = "// BEGIN vertex decoding and secondary position";
const SHARED_END: &str = "// END vertex decoding and secondary position";

fn shared_section(source: &str) -> &str {
    let begin = source.find(SHARED_BEGIN).expect("BEGIN marker");
    let end = source.find(SHARED_END).expect("END marker");
    &source[begin..end]
}

#[test]
fn shadow_uniform_layout_matches_the_wgsl() {
    let (size, offsets) = wgsl_struct_layout(&lighting_source(), "Shadow");
    assert_eq!(size as usize, size_of::<ShadowUniform>());
    assert_eq!(
        offsets,
        [
            std::mem::offset_of!(ShadowUniform, view_proj),
            std::mem::offset_of!(ShadowUniform, cascades),
            std::mem::offset_of!(ShadowUniform, light_direction),
            std::mem::offset_of!(ShadowUniform, light_illuminance),
            std::mem::offset_of!(ShadowUniform, count),
            std::mem::offset_of!(ShadowUniform, fade),
            std::mem::offset_of!(ShadowUniform, layers),
            std::mem::offset_of!(ShadowUniform, padding),
        ]
        .map(|o| o as u32)
    );
}

/// The depth pass places casters with the terrain's own vertex code (D22, D23), and its copies
/// of the terrain structs keep their layouts.
#[test]
fn the_depth_shader_shares_the_terrain_vertex_section_and_structs() {
    assert_eq!(
        shared_section(SHADOW_WGSL),
        shared_section(TERRAIN_WGSL),
        "the BEGIN to END section of shadow.wgsl is a copy of terrain.wgsl's"
    );
    for name in ["Frame", "PackedVertex", "ChunkEntry"] {
        assert_eq!(
            wgsl_struct_layout(SHADOW_WGSL, name),
            wgsl_struct_layout(TERRAIN_WGSL, name),
            "{name}"
        );
    }
    let (size, offsets) = wgsl_struct_layout(SHADOW_WGSL, "PassView");
    assert_eq!(size as usize, size_of::<PassView>());
    assert_eq!(offsets, [0]);
    assert!(PASS_VIEW_STRIDE as usize >= size_of::<PassView>());
}

#[test]
fn no_shadow_view_means_no_cascades() {
    assert_eq!(ShadowUniform::new(None, 0, Mat4::IDENTITY).count, 0);
    let view = ShadowView {
        light: ShadowLight {
            direction: Vec3::Y,
            illuminance: Vec3::ONE,
        },
        cascades: [ShadowCascade {
            texel_m: 0.02,
            split_far_m: 20.0,
            ..ShadowCascade::default()
        }; 4],
        count: 7,
        fade: 1.0,
    };
    let u = ShadowUniform::new(Some(&view), 0x3210, Mat4::IDENTITY);
    assert_eq!(u.count, 4, "clamped to the array");
    assert_eq!(u.cascades[0][..2], [0.02, 20.0]);
    assert_eq!(u.layers, 0x3210);
}

#[test]
fn the_array_holds_a_back_layer_for_the_far_cascade() {
    let shape = |cascades| ShadowMaps {
        size: 2048,
        cascades,
        caster_reach_m: 4000.0,
    };
    assert_eq!(shape(0).layers(), 0);
    assert_eq!(shape(1).layers(), 1);
    assert_eq!(shape(2).layers(), 3);
    assert_eq!(shape(3).layers(), 4);
    assert_eq!(shape(4).layers(), 5);
    assert_eq!(shape(3).bytes(), 33_554_432, "D37's 33.6 MB");
}

#[test]
fn the_pancake_remap_puts_the_near_plane_a_margin_in_front() {
    let remap = pancake_remap();
    let depth = |z: f32| {
        let c = remap * Vec4::new(0.0, 0.0, z, 1.0);
        c.z / c.w
    };
    assert!((depth(-PANCAKE_MARGIN) - 0.0).abs() < 1.0e-6);
    assert!((depth(1.0) - 1.0).abs() < 1.0e-6);
    let flip = reverse_z_flip();
    let c = flip * Vec4::new(0.0, 0.0, 0.25, 1.0);
    assert!(
        (c.z / c.w - 0.75).abs() < 1.0e-6,
        "reverse-Z near becomes 0"
    );
}
