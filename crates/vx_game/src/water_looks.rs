//! The look of each body of water (D57) from what the atlas says it carries: the river look
//! palette the corridor vertices index, the one lake look and the sea's look, converted from
//! `vx_worldgen::hydro` optics into the renderer's terms (the renderer does not see the atlas).
//!
//! A body's water is clear water moved towards four presets (sediment, glacial flour, tannin,
//! algae) by the weights of its [`WaterMix`] (`WaterMix::optics`). The renderer's terms of a
//! preset are physical: the bed fades and the water's own colour builds up with the extinction
//! (absorption plus the turbidity's scattering per metre), and the colour is the preset's
//! scattering albedo. Clear water keeps the look the art direction tuned for its kind
//! ([`BodyLook::river`] for rivers, the sea's [`WaterLook`] terms for lakes), so a body's look is
//! that clear look times `1 - W` plus the weighted preset looks, `W` the sum of the weights. The
//! sea is one constant body: its tuned look moved by the difference of `sea_optics` from
//! [`WaterOptics::SEA`] (none on the planets built so far).
//!
//! River mixes vary along each course, so the palette is cut from the mixes of the rivers' atlas
//! points (a corridor section takes the mix of its segment's first point, so these are every mix
//! a corridor vertex can carry, each point counted once) by median cut (deterministic: points
//! sorted by their packed mix) into at most 255 entries, entry 0 kept for clear water; a mix maps
//! to the entry of its own box. Lakes share one look (the
//! level map carries no lake id): the area weighted mean of the lakes' weights, recovered from
//! `PlanetAtlas::lake_optics` by least squares over the preset differences.

use glam::Vec3;
use vx_render::{BodyLook, PaletteLook, WATER_PALETTE_SIZE, WaterLook};
use vx_worldgen::{PlanetAtlas, WaterMix, WaterOptics};

/// The four presets in the order of the weights of a [`WaterMix`].
const PRESETS: [WaterOptics; 4] = [
    WaterOptics::SEDIMENT,
    WaterOptics::GLACIAL,
    WaterOptics::TANNIN,
    WaterOptics::ALGAE,
];

/// The renderer's terms of a body with the optics `o`: the bed fades and the own colour builds up
/// with the extinction, the colour is the scattering albedo.
fn physical(o: &WaterOptics) -> BodyLook {
    let extinction = Vec3::from(o.absorption_per_m) + Vec3::splat(o.turbidity_per_m);
    BodyLook {
        absorption_shallow_per_m: extinction,
        absorption_deep_per_m: extinction,
        scattering: Vec3::from(o.scattering),
    }
}

/// The weights of a mix as `WaterMix::optics` applies them: bytes over 255, scaled down together
/// when they add to more than 1.
fn weights(mix: WaterMix) -> [f32; 4] {
    let w = [mix.sediment, mix.glacial, mix.tannin, mix.algae].map(|b| f32::from(b) / 255.0);
    let sum: f32 = w.iter().sum();
    if sum > 1.0 { w.map(|x| x / sum) } else { w }
}

/// The palette entry of a body with the preset weights `w`.
fn palette_look(w: [f32; 4]) -> PaletteLook {
    let mut look = PaletteLook::default();
    for (weight, preset) in w.iter().zip(&PRESETS) {
        let p = physical(preset);
        look.weight += weight;
        look.terms.absorption_shallow_per_m += p.absorption_shallow_per_m * *weight;
        look.terms.absorption_deep_per_m += p.absorption_deep_per_m * *weight;
        look.terms.scattering += p.scattering * *weight;
    }
    look.weight = look.weight.min(1.0);
    look
}

/// The look of a body with the preset weights `w` over the clear look `clear`.
fn blended(clear: &BodyLook, w: [f32; 4]) -> BodyLook {
    let entry = palette_look(w);
    let keep = 1.0 - entry.weight;
    BodyLook {
        absorption_shallow_per_m: clear.absorption_shallow_per_m * keep
            + entry.terms.absorption_shallow_per_m,
        absorption_deep_per_m: clear.absorption_deep_per_m * keep
            + entry.terms.absorption_deep_per_m,
        scattering: clear.scattering * keep + entry.terms.scattering,
    }
}

/// The seven optical values of `o` as one vector, for the least squares fit.
fn optics_vector(o: &WaterOptics) -> [f64; 7] {
    let a = o.absorption_per_m.map(f64::from);
    let s = o.scattering.map(f64::from);
    [
        a[0],
        a[1],
        a[2],
        s[0],
        s[1],
        s[2],
        f64::from(o.turbidity_per_m),
    ]
}

/// The preset weights whose blend from [`WaterOptics::CLEAR`] comes nearest to `o` (least
/// squares over the seven optical values), clamped to be non negative and to add to at most 1.
fn weights_of(o: &WaterOptics) -> [f32; 4] {
    let clear = optics_vector(&WaterOptics::CLEAR);
    let columns: [[f64; 7]; 4] = PRESETS.map(|p| {
        let v = optics_vector(&p);
        std::array::from_fn(|k| v[k] - clear[k])
    });
    let target = optics_vector(o);
    let rhs: [f64; 4] =
        std::array::from_fn(|i| (0..7).map(|k| columns[i][k] * (target[k] - clear[k])).sum());
    let mut m: [[f64; 5]; 4] = std::array::from_fn(|i| {
        let mut row = [0.0; 5];
        for (j, value) in row.iter_mut().take(4).enumerate() {
            *value = (0..7).map(|k| columns[i][k] * columns[j][k]).sum();
        }
        row[4] = rhs[i];
        row
    });
    // Gaussian elimination with partial pivoting; the presets are independent, so the normal
    // matrix is well conditioned.
    for col in 0..4 {
        let pivot = (col..4)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .unwrap_or(col);
        m.swap(col, pivot);
        if m[col][col].abs() < 1e-12 {
            return [0.0; 4];
        }
        let pivot_row = m[col];
        for (row, r) in m.iter_mut().enumerate() {
            if row != col {
                let f = r[col] / pivot_row[col];
                for (x, p) in r.iter_mut().zip(pivot_row).skip(col) {
                    *x -= f * p;
                }
            }
        }
    }
    let w: [f32; 4] = std::array::from_fn(|i| (m[i][4] / m[i][i]).max(0.0) as f32);
    let sum: f32 = w.iter().sum();
    if sum > 1.0 { w.map(|x| x / sum) } else { w }
}

fn pack(mix: WaterMix) -> u32 {
    u32::from_le_bytes([mix.sediment, mix.glacial, mix.tannin, mix.algae])
}

fn unpack(key: u32) -> [u8; 4] {
    key.to_le_bytes()
}

/// Splits the points (packed mix, count) into at most `boxes` boxes by median cut: repeatedly
/// the box with the widest range along any weight is split along that weight at the median of
/// its counts. Returns the box of each point.
fn median_cut(points: &[(u32, u32)], boxes: usize) -> Vec<usize> {
    struct Cell {
        members: Vec<usize>,
        /// Widest range along one weight and that weight.
        spread: (u8, usize),
    }
    let spread = |members: &[usize]| -> (u8, usize) {
        let mut best = (0u8, 0usize);
        for axis in 0..4 {
            let values = members.iter().map(|&m| unpack(points[m].0)[axis]);
            let (lo, hi) = values.fold((u8::MAX, 0u8), |(lo, hi), v| (lo.min(v), hi.max(v)));
            let range = hi.saturating_sub(lo);
            if range > best.0 {
                best = (range, axis);
            }
        }
        best
    };
    let all: Vec<usize> = (0..points.len()).collect();
    let mut cells = vec![Cell {
        spread: spread(&all),
        members: all,
    }];
    while cells.len() < boxes {
        let Some(widest) = (0..cells.len())
            .filter(|&c| cells[c].spread.0 > 0)
            .max_by(|&a, &b| cells[a].spread.0.cmp(&cells[b].spread.0).then(b.cmp(&a)))
        else {
            break;
        };
        let axis = cells[widest].spread.1;
        let mut members = std::mem::take(&mut cells[widest].members);
        members.sort_by_key(|&m| (unpack(points[m].0)[axis], points[m].0));
        let total: u64 = members.iter().map(|&m| u64::from(points[m].1)).sum();
        let mut running = 0u64;
        let mut split = members.len() / 2;
        for (i, &m) in members.iter().enumerate() {
            running += u64::from(points[m].1);
            if 2 * running >= total {
                split = i + 1;
                break;
            }
        }
        // Both halves non empty, and the split between two different values of the weight so
        // the halves' ranges shrink.
        split = split.clamp(1, members.len() - 1);
        let value = |i: usize| unpack(points[members[i]].0)[axis];
        while split < members.len() - 1 && value(split) == value(split - 1) {
            split += 1;
        }
        while split > 1 && value(split) == value(split - 1) {
            split -= 1;
        }
        let upper = members.split_off(split);
        cells[widest] = Cell {
            spread: spread(&members),
            members,
        };
        cells.push(Cell {
            spread: spread(&upper),
            members: upper,
        });
    }
    let mut of_point = vec![0; points.len()];
    for (c, cell) in cells.iter().enumerate() {
        for &m in &cell.members {
            of_point[m] = c;
        }
    }
    of_point
}

/// The looks of a planet's water bodies for the renderer.
#[derive(Debug, Clone)]
pub struct WaterLooks {
    /// The river look palette, entry 0 clear water.
    palette: Vec<PaletteLook>,
    /// Every mix the palette was cut from, packed and sorted, with its entry.
    entries: Vec<(u32, u8)>,
    /// The mix each entry stands for (the count weighted mean of its box).
    centres: Vec<[u8; 4]>,
    lake: BodyLook,
    /// The preset weights of the one lake look (sediment, glacial flour, tannin, algae).
    lake_weights: [f32; 4],
    sea: WaterLook,
    /// Largest and count weighted mean difference of one weight between a corridor vertex's mix
    /// and its entry's centre, in 255ths.
    error: (u8, f64),
}

impl WaterLooks {
    /// Clear water everywhere: every river reads entry 0, the lakes and the sea keep today's
    /// tuned looks.
    #[cfg(test)]
    pub fn clear() -> Self {
        let sea = WaterLook::default();
        Self {
            palette: vec![PaletteLook::default()],
            entries: Vec::new(),
            centres: vec![[0; 4]],
            lake: BodyLook::of(&sea),
            lake_weights: [0.0; 4],
            sea,
            error: (0, 0.0),
        }
    }

    /// The looks of the planet of `atlas`, with the palette cut from the mixes of the first
    /// points of its river segments. Milliseconds: build it off the main thread.
    pub fn new(atlas: &PlanetAtlas) -> Self {
        // Runs of equal mixes first (neighbouring points of a river mostly share theirs), then
        // sorted and merged.
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for key in atlas
            .rivers()
            .iter()
            .enumerate()
            .flat_map(|(river, r)| {
                (0..r.points.len().saturating_sub(1)).map(move |point| (river, point))
            })
            .map(|(river, point)| pack(atlas.river_water_mix(river, point)))
        {
            match runs.last_mut() {
                Some((k, count)) if *k == key => *count += 1,
                _ => runs.push((key, 1)),
            }
        }
        runs.sort_unstable();
        let mut points: Vec<(u32, u32)> = Vec::new();
        for (key, n) in runs {
            match points.last_mut() {
                Some((k, count)) if *k == key => *count += n,
                _ => points.push((key, n)),
            }
        }
        // Clear water keeps entry 0 exactly; the rest is cut into the other entries.
        let tinted: Vec<(u32, u32)> = points.iter().copied().filter(|p| p.0 != 0).collect();
        let boxes = median_cut(&tinted, WATER_PALETTE_SIZE - 1);
        let box_count = boxes.iter().max().map_or(0, |b| b + 1);
        let mut sums = vec![([0u64; 4], 0u64); box_count];
        for (point, &b) in tinted.iter().zip(&boxes) {
            let mix = unpack(point.0);
            for (sum, &value) in sums[b].0.iter_mut().zip(&mix) {
                *sum += u64::from(value) * u64::from(point.1);
            }
            sums[b].1 += u64::from(point.1);
        }
        let mut centres = vec![[0u8; 4]];
        centres.extend(
            sums.iter().map(|(sum, count)| {
                sum.map(|s| ((s + count / 2) / (*count).max(1)).min(255) as u8)
            }),
        );
        let palette: Vec<PaletteLook> = centres
            .iter()
            .map(|c| {
                palette_look(weights(WaterMix {
                    sediment: c[0],
                    glacial: c[1],
                    tannin: c[2],
                    algae: c[3],
                }))
            })
            .collect();
        let mut entries: Vec<(u32, u8)> = Vec::with_capacity(points.len());
        let mut boxes = boxes.iter();
        let (mut worst, mut total, mut count) = (0u8, 0u64, 0u64);
        for &(key, n) in &points {
            let entry = if key == 0 {
                0
            } else {
                boxes.next().map_or(0, |b| b + 1) as u8
            };
            let error = unpack(key)
                .iter()
                .zip(&centres[usize::from(entry)])
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            worst = worst.max(error);
            total += u64::from(error) * u64::from(n);
            count += u64::from(n);
            entries.push((key, entry));
        }

        // One look for every lake: the area weighted mean of their weights.
        let mut lake_weights = [0.0f64; 4];
        let mut area = 0.0f64;
        for (id, lake) in atlas.lake_table().iter().enumerate() {
            let w = weights_of(&atlas.lake_optics(id as u32));
            let a = f64::from(lake.area_m2.max(0.0));
            for (sum, x) in lake_weights.iter_mut().zip(w) {
                *sum += a * f64::from(x);
            }
            area += a;
        }
        let lake_weights = lake_weights.map(|s| if area > 0.0 { (s / area) as f32 } else { 0.0 });
        let mut sea = WaterLook::default();
        let tuned = BodyLook::of(&sea);
        let lake = blended(&tuned, lake_weights);
        let (now, reference) = (physical(&atlas.sea_optics()), physical(&WaterOptics::SEA));
        sea.absorption_shallow_per_m = (sea.absorption_shallow_per_m
            + now.absorption_shallow_per_m
            - reference.absorption_shallow_per_m)
            .max(Vec3::ZERO);
        sea.absorption_deep_per_m = (sea.absorption_deep_per_m + now.absorption_deep_per_m
            - reference.absorption_deep_per_m)
            .max(Vec3::ZERO);
        sea.scattering = (sea.scattering + now.scattering - reference.scattering).max(Vec3::ZERO);
        Self {
            palette,
            entries,
            centres,
            lake,
            lake_weights,
            sea,
            error: (worst, total as f64 / count.max(1) as f64),
        }
    }

    /// The palette entry of a corridor vertex with `mix`: the entry of its box for a mix the
    /// palette was cut from, else the entry of the nearest centre.
    pub fn palette_index(&self, mix: WaterMix) -> u8 {
        let key = pack(mix);
        if key == 0 {
            return 0;
        }
        if let Ok(i) = self.entries.binary_search_by_key(&key, |e| e.0) {
            return self.entries[i].1;
        }
        let m = unpack(key);
        let distance = |c: &[u8; 4]| -> u32 {
            m.iter()
                .zip(c)
                .map(|(a, b)| u32::from(a.abs_diff(*b)).pow(2))
                .sum()
        };
        (0..self.centres.len())
            .min_by_key(|&i| (distance(&self.centres[i]), i))
            .unwrap_or(0) as u8
    }

    /// The river look palette, entry 0 clear water, at most [`WATER_PALETTE_SIZE`] entries.
    pub fn palette(&self) -> &[PaletteLook] {
        &self.palette
    }

    /// Largest and count weighted mean difference of one weight between a corridor vertex's mix
    /// and the centre of its palette entry, in 255ths.
    pub fn quantisation_error(&self) -> (u8, f64) {
        self.error
    }

    /// The preset weights of the one lake look: sediment, glacial flour, tannin and algae.
    pub fn lake_weights(&self) -> [f32; 4] {
        self.lake_weights
    }

    /// Hands the looks to the renderer.
    pub fn install(&self, renderer: &mut vx_render::Renderer) {
        renderer.set_water_palette(&self.palette);
        renderer.set_lake_look(&self.lake);
        renderer.set_water_look(&self.sea);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mix(s: u8, g: u8, t: u8, a: u8) -> WaterMix {
        WaterMix {
            sediment: s,
            glacial: g,
            tannin: t,
            algae: a,
        }
    }

    /// A preset alone is its physical look; clear water is the tuned clear look; between the two
    /// the look moves continuously.
    #[test]
    fn a_body_look_blends_the_tuned_clear_look_towards_the_presets() {
        let clear = BodyLook::river();
        assert_eq!(blended(&clear, [0.0; 4]), clear);
        let glacial = blended(&clear, weights(mix(0, 255, 0, 0)));
        assert_eq!(glacial, physical(&WaterOptics::GLACIAL));
        // Glacial flour: a pale turquoise much brighter in green and blue than clear water.
        assert!(glacial.scattering.y > 2.0 * clear.scattering.y);
        let half = blended(&clear, weights(mix(0, 128, 0, 0)));
        let mid = (clear.scattering + glacial.scattering) * 0.5;
        assert!((half.scattering - mid).abs().max_element() < 0.01);
        // Silt: a turbid brown, the bed gone within a metre or two.
        let silt = blended(&clear, weights(mix(255, 0, 0, 0)));
        assert!(silt.scattering.x > silt.scattering.z);
        assert!(silt.absorption_shallow_per_m.min_element() > 1.0);
        // Over-full mixes are scaled down together, as `WaterMix::optics` does.
        let full = palette_look(weights(mix(255, 255, 255, 255)));
        assert!((full.weight - 1.0).abs() < 1e-6);
    }

    #[test]
    fn preset_weights_are_recovered_from_optics() {
        for m in [
            mix(0, 0, 0, 0),
            mix(255, 0, 0, 0),
            mix(0, 90, 0, 40),
            mix(30, 0, 200, 0),
            mix(200, 200, 200, 200),
        ] {
            let want = weights(m);
            let got = weights_of(&m.optics());
            for (a, b) in want.iter().zip(got) {
                assert!((a - b).abs() < 1e-3, "{m:?}: {want:?} vs {got:?}");
            }
        }
    }

    #[test]
    fn the_median_cut_is_deterministic_and_bounded() {
        // A ramp of sediment along a river and a glacial patch, counts uneven.
        let mut points: Vec<(u32, u32)> = (1..=200u32)
            .map(|s| (pack(mix(s as u8, 0, 0, 10)), 1 + s % 7))
            .chain((0..40u32).map(|g| (pack(mix(0, 100 + g as u8, 0, 0)), 3)))
            .collect();
        points.sort_unstable();
        let a = median_cut(&points, 16);
        assert_eq!(a, median_cut(&points, 16));
        let boxes = a.iter().max().unwrap() + 1;
        assert_eq!(boxes, 16);
        // Every box holds neighbouring values: the widest box along sediment spans few values.
        for b in 0..boxes {
            let values: Vec<u8> = points
                .iter()
                .zip(&a)
                .filter(|(_, x)| **x == b)
                .map(|(p, _)| unpack(p.0)[0])
                .collect();
            let (lo, hi) = (values.iter().min().unwrap(), values.iter().max().unwrap());
            assert!(hi - lo <= 40, "box {b} spans {lo} to {hi}");
        }
        // Fewer distinct points than boxes: one box each.
        let few = &points[..5];
        let c = median_cut(few, 16);
        assert_eq!(c.iter().max().unwrap() + 1, 5);
    }

    #[test]
    fn clear_looks_keep_the_tuned_lake_and_sea() {
        let looks = WaterLooks::clear();
        assert_eq!(looks.palette_index(mix(0, 0, 0, 0)), 0);
        assert_eq!(looks.palette_index(mix(9, 9, 9, 9)), 0);
        assert_eq!(looks.lake, BodyLook::of(&WaterLook::default()));
        assert_eq!(looks.sea, WaterLook::default());
        assert_eq!(looks.palette().len(), 1);
    }
}
