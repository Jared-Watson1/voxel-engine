//! Whether the numbers of a sheet can be used (D83). The names are looked up in [`super::asset`]
//! and the places read in [`super::sheet`]; here is everything that has a sign or a limit.

use std::ops::RangeInclusive;

use super::model::{Motion, PaintKind, ShipModel};

/// Strongest glow that a vertex holds.
const MAX_GLOW: f32 = 3.9;
/// No force, mass, spring or speed of a ship comes near.
const MOST: f64 = 1e12;
const SOME: RangeInclusive<f64> = 1e-9..=MOST;
const NOT_NEGATIVE: RangeInclusive<f64> = 0.0..=MOST;
const FULL_TURNS: RangeInclusive<f64> = -100.0..=100.0;

struct Numbers(Vec<String>);

impl Numbers {
    /// NaN is in no range.
    fn within(&mut self, what: &str, value: impl Into<f64>, range: RangeInclusive<f64>) {
        let value = value.into();
        if range.contains(&value) {
            return;
        }
        let should = if range == SOME {
            "over 0".into()
        } else if range == NOT_NEGATIVE {
            "0 or more".into()
        } else {
            format!("from {} to {}", range.start(), range.end())
        };
        self.0
            .push(format!("{what} is {value}. It has to be {should}"));
    }
}

/// One line for each number that is out of its range.
pub(super) fn check(model: &ShipModel) -> Result<(), String> {
    let mut n = Numbers(Vec::new());
    let grids = std::iter::once(("the hull", &model.hull.grid))
        .chain(model.parts.iter().map(|p| (p.name.as_str(), &p.grid)));
    for (name, grid) in grids {
        for paint in &grid.paints {
            let [r, g, b] = paint.rgb;
            let of = |what| format!("paint #{r:02x}{g:02x}{b:02x} of {name}: its {what}");
            match paint.kind {
                PaintKind::Solid { roughness } => n.within(&of("roughness"), roughness, 0.0..=1.0),
                PaintKind::Glass { opacity } => n.within(&of("opacity"), opacity, 0.0..=1.0),
                PaintKind::Glow { strength } | PaintKind::Lamp { strength } => {
                    n.within(&of("strength"), strength, 0.0..=f64::from(MAX_GLOW));
                }
            }
        }
    }
    for (set, lamps) in [("lamps", &model.lamps), ("low_lamps", &model.low_lamps)] {
        for (i, lamp) in lamps.iter().enumerate() {
            let of = |what| format!("{set}, number {}: {what}", i + 1);
            for c in lamp.colour {
                n.within(&of("a part of its colour"), c, 0.0..=1000.0);
            }
            n.within(&of("strength"), lamp.strength, 0.0..=1000.0);
            n.within(&of("reach"), lamp.reach_m, 0.001..=1000.0);
        }
    }
    for seat in &model.seats {
        if let Some(view_rad) = seat.view_rad {
            let of = format!("seat \"{}\": view_deg", seat.name);
            n.within(&of, view_rad.to_degrees(), 20.0..=120.0);
        }
    }
    for piece in &model.pieces {
        for (_, motion) in &piece.motions {
            let of = |what| format!("piece \"{}\": {what}", piece.name);
            match *motion {
                Motion::Slide { .. } => {}
                Motion::Turn {
                    from_rad, to_rad, ..
                } => {
                    n.within(&of("from_deg in radians"), from_rad, FULL_TURNS);
                    n.within(&of("to_deg in radians"), to_rad, FULL_TURNS);
                }
                Motion::Show { above } => n.within(&of("above"), above, 0.0..=1.0),
            }
        }
    }
    for door in &model.doors {
        let of = |what| format!("door \"{}\": {what}", door.name);
        n.within(&of("open_s"), door.open_s, 0.0..=3600.0);
        if let Some(ramp) = &door.ramp {
            n.within(&of("the ramp's width_m"), ramp.width_m, SOME);
        }
    }
    for (i, spot) in model.spots.iter().enumerate() {
        n.within(
            &format!("spots, number {}: reach_m", i + 1),
            spot.reach_m,
            SOME,
        );
    }
    for (i, screen) in model.screens.iter().enumerate() {
        for v in screen.uv {
            n.within(
                &format!("screens, number {}: a number of uv", i + 1),
                v,
                0.0..=1.0,
            );
        }
    }
    physics(model, &mut n);
    if n.0.is_empty() {
        Ok(())
    } else {
        Err(n.0.join("\n"))
    }
}

fn physics(model: &ShipModel, n: &mut Numbers) {
    let p = &model.physics;
    n.within("physics: dry_mass_kg", p.dry_mass_kg, SOME);
    n.within(
        "physics: the least of inertia_half",
        p.inertia_half_m.min_element(),
        SOME,
    );
    for (i, t) in p.thrusters.iter().enumerate() {
        let of = |what| format!("thruster number {}: {what}", i + 1);
        n.within(&of("max_n"), t.max_n, NOT_NEGATIVE);
        n.within(&of("response_s"), t.response_s, NOT_NEGATIVE);
        if let Some(s) = &t.swing {
            n.within(&of("min_deg in radians"), s.min_rad, FULL_TURNS);
            n.within(&of("max_deg over min_deg"), s.max_rad - s.min_rad, SOME);
            n.within(&of("max_deg in radians"), s.max_rad, FULL_TURNS);
            if let Some(most) = s.steered_max_rad {
                n.within(
                    &of("steered_max_deg over max_deg"),
                    most - s.max_rad,
                    NOT_NEGATIVE,
                );
                n.within(&of("steered_max_deg in radians"), most, FULL_TURNS);
            }
            n.within(&of("rate_deg_s"), s.rate_rad_s, NOT_NEGATIVE);
        }
    }
    for (i, l) in p.legs.iter().enumerate() {
        let of = |what| format!("leg number {}: {what}", i + 1);
        n.within(&of("length_m"), l.length_m, SOME);
        n.within(
            &of("travel_m over length_m"),
            l.travel_m / l.length_m,
            0.0..=1.0,
        );
        n.within(&of("spring_n_m"), l.spring_n_m, SOME);
        n.within(&of("damping_n_s_m"), l.damping_n_s_m, NOT_NEGATIVE);
        n.within(&of("foot_radius_m"), l.foot_radius_m, SOME);
        n.within(&of("friction"), l.friction, NOT_NEGATIVE);
        n.within(&of("deploy_s"), l.deploy_s, NOT_NEGATIVE);
    }
    let a = &p.air;
    for (axis, area) in ["x", "y", "z"].into_iter().zip(a.drag_area_m2.to_array()) {
        n.within(&format!("air: {axis} of drag_area_m2"), area, NOT_NEGATIVE);
    }
    n.within("air: lift_area_m2", a.lift_area_m2, NOT_NEGATIVE);
    n.within(
        "air: spin_damping_n_m_s",
        a.spin_damping_n_m_s,
        NOT_NEGATIVE,
    );
    n.within("tank: capacity_kg", p.tank.capacity_kg, NOT_NEGATIVE);
    n.within("tank: burn_kg_n_s", p.tank.burn_kg_n_s, NOT_NEGATIVE);
    n.within("tank: reserve_thrust", p.tank.reserve_thrust, 0.0..=1.0);
    let h = &p.handling;
    for (what, value) in [
        ("cruise_m_s", h.cruise_m_s),
        ("boost_m_s", h.boost_m_s),
        ("hover_m_s", h.hover_m_s),
        ("hover_below_m", h.hover_below_m),
        ("climb_m_s", h.climb_m_s),
        ("accel_m_s2", h.accel_m_s2),
        ("turn_rad_s", h.turn_rad_s),
        ("lean_rad", h.lean_rad),
        ("hard_landing_m_s", h.hard_landing_m_s),
    ] {
        n.within(&format!("handling: {what}"), value, NOT_NEGATIVE);
    }
    if let Some(fast) = &h.fast {
        n.within("handling, fast: accel_m_s2", fast.accel_m_s2, SOME);
        n.within("handling, fast: top_m_s", fast.top_m_s, SOME);
    }
}
