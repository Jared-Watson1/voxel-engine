//! Rock columns (D67): the strata of a geological province, which the terrain pass colours rock,
//! red rock and scree with (`rock_tint(dir, depth_below_surface_m)` in
//! `assets/shaders/terrain.wgsl`, mirrored here by [`RockColumn::tint`]) and which the landmark
//! recipes read for hardness and jointing ([`RockColumn::stratum_at`]).
//!
//! A column is 3 to [`MAX_ROCK_BANDS`] bands from a datum down, repeating with depth, each of one
//! [`RockFamily`] with its thickness, hardness, joint spacing and colour; the bands dip along one
//! axis and fold gently along another. `geology` draws a column per province from its tectonic
//! setting and age (M4.8 phase 1, [`RockColumn::for_setting`]); [`RockColumn::for_planet`] is the
//! phase 0 stub of one seeded column per planet, kept for tools and tests.
//!
//! Columns are pure functions of the seed (D5) and only colour pixels and guide recipes: the
//! sampler's voxel materials do not read them.

use glam::DVec3;

use crate::seed::{STREAM_ROCK, derive_seed64, splitmix64};

/// Most bands a column holds (the size of the shader's array).
pub const MAX_ROCK_BANDS: usize = 6;
/// Fewest bands a column holds.
const MIN_ROCK_BANDS: usize = 3;
/// Band thickness range of the planet stub, metres: a few metres of shale to a massive
/// sandstone, drawn with the square of a uniform value so thin beds outnumber thick ones. Tuning
/// without a measured source.
const THICKNESS_RANGE_M: (f64, f64) = (2.0, 36.0);
/// Fold amplitude and wavelength ranges, metres: strata rise and fall by up to tens of metres
/// over a few kilometres, so a long cliff does not read as a ruled line.
const WARP_RANGE_M: (f64, f64) = (6.0, 24.0);
const WARP_WAVELENGTH_RANGE_M: (f64, f64) = (1500.0, 4000.0);
/// Half width of the soft edge between two bands, metres.
const EDGE_M: f64 = 0.6;
/// Brightness jitter of a band around its family's colour, as a share of the linear albedo.
const BRIGHTNESS_JITTER: f64 = 0.15;
/// Hardness jitter of a band around its family's hardness.
const HARDNESS_JITTER: f64 = 0.08;
/// The planet stub's colours as linear albedo (D63: natural colours), from sRGB: pale grey
/// limestone (168 162 150), mid grey (134 128 120), dark shale (94 89 84), buff sandstone (182
/// 160 124), tan (160 128 94), rust red sandstone (150 100 72), brown mudstone (124 104 88),
/// green grey (118 120 106), cream (196 184 158), mauve brown (138 112 98). Tuning against the art
/// direction's references without a measured source.
const FAMILIES: [[f64; 3]; 10] = [
    [0.3916, 0.3613, 0.3050],
    [0.2384, 0.2159, 0.1878],
    [0.1119, 0.0999, 0.0887],
    [0.4678, 0.3515, 0.2016],
    [0.3515, 0.2159, 0.1119],
    [0.3050, 0.1274, 0.0648],
    [0.2016, 0.1384, 0.0976],
    [0.1812, 0.1878, 0.1441],
    [0.5520, 0.4793, 0.3419],
    [0.2542, 0.1620, 0.1221],
];
/// The family of each stub colour of [`FAMILIES`].
const STUB_FAMILIES: [RockFamily; 10] = [
    RockFamily::Limestone,
    RockFamily::Gneiss,
    RockFamily::Shale,
    RockFamily::Sandstone,
    RockFamily::Sandstone,
    RockFamily::RedSandstone,
    RockFamily::Mudstone,
    RockFamily::Schist,
    RockFamily::Quartzite,
    RockFamily::Mudstone,
];
/// Families a planet stub draws its bands from.
const PLANET_FAMILIES: usize = 4;

/// Rock families (D67): what a stratum is made of. The `u8` value is stored in the atlas file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum RockFamily {
    /// Coarse crystalline intrusive rock: hard, massive, widely jointed (shields, plutons, domes).
    Granite = 0,
    /// Banded metamorphic rock of old cratons and deep orogens.
    Gneiss,
    /// Foliated metamorphic rock: middling hardness, splits along its foliation.
    Schist,
    /// Metamorphosed sandstone: the hardest common rock, pale.
    Quartzite,
    /// Buff to tan sandstone: middling, blocky joints; the caprock of mesas.
    Sandstone,
    /// Iron stained red sandstone (arkose, redbeds).
    RedSandstone,
    /// Pale grey limestone: middling, dissolves (karst).
    Limestone,
    /// Dark, soft, thin bedded shale: weathers to slopes under cliffs.
    Shale,
    /// Brown mudstone and siltstone: soft.
    Mudstone,
    /// Pebbly conglomerate of rift and foreland basins.
    Conglomerate,
    /// Dark lava flows: hard, columnar joints.
    Basalt,
    /// Grey arc lava.
    Andesite,
    /// Pale volcanic ash rock: soft, erodes into hoodoos.
    Tuff,
    /// Metamorphosed limestone, white.
    Marble,
    /// Gypsum and salt of closed basins: the softest.
    Evaporite,
}

impl RockFamily {
    /// Number of families.
    pub const COUNT: usize = 15;
    /// Every family in id order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Granite,
        Self::Gneiss,
        Self::Schist,
        Self::Quartzite,
        Self::Sandstone,
        Self::RedSandstone,
        Self::Limestone,
        Self::Shale,
        Self::Mudstone,
        Self::Conglomerate,
        Self::Basalt,
        Self::Andesite,
        Self::Tuff,
        Self::Marble,
        Self::Evaporite,
    ];

    /// The family stored as `v`, `None` for an unknown value.
    pub fn from_u8(v: u8) -> Option<Self> {
        Self::ALL.get(usize::from(v)).copied()
    }

    /// Mean linear albedo, from sRGB: granite 178 164 152, gneiss 146 140 132, schist 112 110
    /// 102, quartzite 204 196 182, sandstone 182 160 124, red sandstone 150 100 72, limestone 168
    /// 162 150, shale 94 89 84, mudstone 124 104 88, conglomerate 138 120 100, basalt 66 64 62,
    /// andesite 116 110 104, tuff 196 184 150, marble 214 208 198, evaporite 222 208 192. Tuned
    /// against the art direction's references (D63) without a measured source.
    pub fn colour(self) -> [f64; 3] {
        match self {
            Self::Granite => [0.4452, 0.3712, 0.3140],
            Self::Gneiss => [0.2874, 0.2623, 0.2307],
            Self::Schist => [0.1620, 0.1559, 0.1329],
            Self::Quartzite => [0.6038, 0.5520, 0.4678],
            Self::Sandstone => [0.4678, 0.3515, 0.2016],
            Self::RedSandstone => [0.3050, 0.1274, 0.0648],
            Self::Limestone => [0.3916, 0.3613, 0.3050],
            Self::Shale => [0.1119, 0.0999, 0.0887],
            Self::Mudstone => [0.2016, 0.1384, 0.0976],
            Self::Conglomerate => [0.2542, 0.1878, 0.1274],
            Self::Basalt => [0.0545, 0.0513, 0.0482],
            Self::Andesite => [0.1746, 0.1559, 0.1384],
            Self::Tuff => [0.5520, 0.4793, 0.3050],
            Self::Marble => [0.6724, 0.6308, 0.5647],
            Self::Evaporite => [0.7305, 0.6308, 0.5271],
        }
    }

    /// Resistance to erosion, 0 (salt) to 1 (quartzite): the relative weathering resistance of
    /// the common rocks after the usual geomorphology orderings, not a measured strength.
    pub fn hardness(self) -> f64 {
        match self {
            Self::Granite => 0.9,
            Self::Gneiss => 0.85,
            Self::Schist => 0.6,
            Self::Quartzite => 0.95,
            Self::Sandstone => 0.6,
            Self::RedSandstone => 0.55,
            Self::Limestone => 0.6,
            Self::Shale => 0.25,
            Self::Mudstone => 0.3,
            Self::Conglomerate => 0.55,
            Self::Basalt => 0.8,
            Self::Andesite => 0.75,
            Self::Tuff => 0.35,
            Self::Marble => 0.65,
            Self::Evaporite => 0.15,
        }
    }

    /// Range of the spacing of the joints that cut the family, metres: close in thin bedded and
    /// foliated rock, wide in massive granite and sandstone (bornhardts and tors need wide
    /// joints). Order of magnitude values without a measured source.
    pub fn joint_range_m(self) -> (f64, f64) {
        match self {
            Self::Granite => (6.0, 40.0),
            Self::Gneiss => (3.0, 20.0),
            Self::Schist => (1.0, 6.0),
            Self::Quartzite => (2.0, 12.0),
            Self::Sandstone | Self::RedSandstone => (3.0, 25.0),
            Self::Limestone => (2.0, 15.0),
            Self::Shale => (0.3, 2.0),
            Self::Mudstone => (0.5, 3.0),
            Self::Conglomerate => (2.0, 10.0),
            Self::Basalt => (1.0, 4.0),
            Self::Andesite => (1.5, 8.0),
            Self::Tuff => (2.0, 10.0),
            Self::Marble => (2.0, 12.0),
            Self::Evaporite => (1.0, 5.0),
        }
    }

    /// Lower case name for tools and logs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Granite => "granite",
            Self::Gneiss => "gneiss",
            Self::Schist => "schist",
            Self::Quartzite => "quartzite",
            Self::Sandstone => "sandstone",
            Self::RedSandstone => "red sandstone",
            Self::Limestone => "limestone",
            Self::Shale => "shale",
            Self::Mudstone => "mudstone",
            Self::Conglomerate => "conglomerate",
            Self::Basalt => "basalt",
            Self::Andesite => "andesite",
            Self::Tuff => "tuff",
            Self::Marble => "marble",
            Self::Evaporite => "evaporite",
        }
    }
}

/// One band of the column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockBand {
    /// Thickness, metres.
    pub thickness_m: f64,
    /// Linear albedo.
    pub colour: [f32; 3],
    /// What the band is made of.
    pub family: RockFamily,
    /// Resistance to erosion, 0 to 1 (the family's, varied per band).
    pub hardness: f32,
    /// Spacing of the joints that cut the band, metres.
    pub joint_spacing_m: f32,
}

/// The shape of a column drawn by [`RockColumn::for_setting`]: which families in what
/// proportion, how thick the bands are and how steeply they dip. `geology` holds one per
/// province kind.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColumnRecipe {
    /// Families with their relative weights.
    pub(crate) families: &'static [(RockFamily, f64)],
    /// Band thickness range, metres (drawn with the square of a uniform value).
    pub(crate) thickness_m: (f64, f64),
    /// Dip range as a slope.
    pub(crate) dip: (f64, f64),
    /// Factor on the fold amplitude.
    pub(crate) fold: f64,
}

/// A small seeded generator: iterated splitmix64.
pub(crate) struct Draw(pub(crate) u64);

impl Draw {
    /// Uniform in [0, 1).
    pub(crate) fn unit(&mut self) -> f64 {
        self.0 = splitmix64(self.0);
        (self.0 >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in [lo, hi).
    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// A weighted pick from `items`.
    pub(crate) fn pick<T: Copy>(&mut self, items: &[(T, f64)]) -> T {
        let total: f64 = items.iter().map(|i| i.1).sum();
        let mut x = self.unit() * total;
        for &(item, w) in items {
            if x < w {
                return item;
            }
            x -= w;
        }
        items[items.len() - 1].0
    }

    /// A uniformly distributed unit vector (rejection from the cube).
    pub(crate) fn direction(&mut self) -> DVec3 {
        loop {
            let v = DVec3::new(
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
                self.range(-1.0, 1.0),
            );
            let l2 = v.length_squared();
            if l2 > 0.01 && l2 <= 1.0 {
                return v / l2.sqrt();
            }
        }
    }
}

/// A rock column: bands from the datum down, repeating, dipping along one axis and folded along
/// another.
#[derive(Debug, Clone, PartialEq)]
pub struct RockColumn {
    /// 3 to [`MAX_ROCK_BANDS`] bands, the first below the datum.
    pub bands: Vec<RockBand>,
    /// Radius of the datum the depth is measured from, metres: the mean radius plus the
    /// province's datum elevation (the mean radius in the planet stub).
    pub datum_radius_m: f64,
    /// Dip of the strata as a slope (rise over run): the depth of a band changes by `dip` metres
    /// per metre along `dip_axis`. 0 for flat lying strata.
    pub dip: f64,
    /// Unit axis in the body fixed frame along which the strata dip.
    pub dip_axis: DVec3,
    /// Fold amplitude, metres.
    pub warp_m: f64,
    /// Fold wavelength along `warp_axis`, metres.
    pub warp_wavelength_m: f64,
    /// Unit axis of the fold in the body fixed frame.
    pub warp_axis: DVec3,
    /// Half width of the soft edge between bands, metres.
    pub edge_m: f64,
}

impl RockColumn {
    /// The phase 0 stub: one column for the whole planet of `seed` with mean radius `radius_m`.
    pub fn for_planet(seed: u64, radius_m: f64) -> Self {
        let mut h = derive_seed64(seed, STREAM_ROCK);
        let mut next = || {
            h = splitmix64(h);
            (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
        };
        // A planet's families: a seeded pick of four distinct ones.
        let mut families: Vec<usize> = (0..FAMILIES.len()).collect();
        for i in 0..PLANET_FAMILIES {
            let j =
                i + ((next() * (FAMILIES.len() - i) as f64) as usize).min(FAMILIES.len() - i - 1);
            families.swap(i, j);
        }
        families.truncate(PLANET_FAMILIES);
        let count = MIN_ROCK_BANDS
            + ((next() * (MAX_ROCK_BANDS - MIN_ROCK_BANDS + 1) as f64) as usize)
                .min(MAX_ROCK_BANDS - MIN_ROCK_BANDS);
        let mut bands: Vec<RockBand> = Vec::with_capacity(count);
        let mut last = usize::MAX;
        for _ in 0..count {
            // Neighbouring bands differ in family, so every band edge shows.
            let mut f = families[((next() * PLANET_FAMILIES as f64) as usize).min(3)];
            if f == last {
                f = families[(families.iter().position(|&x| x == f).unwrap_or(0) + 1) % 4];
            }
            last = f;
            let brightness = 1.0 + BRIGHTNESS_JITTER * (2.0 * next() - 1.0);
            let u = next();
            let thickness =
                THICKNESS_RANGE_M.0 + (THICKNESS_RANGE_M.1 - THICKNESS_RANGE_M.0) * u * u;
            let family = STUB_FAMILIES[f];
            bands.push(RockBand {
                thickness_m: thickness,
                colour: FAMILIES[f].map(|c| (c * brightness).min(1.0) as f32),
                family,
                hardness: family.hardness() as f32,
                joint_spacing_m: family.joint_range_m().0 as f32,
            });
        }
        // The cycle wraps from the last band to the first: keep them apart too.
        if count > 1 && bands[count - 1].colour == bands[0].colour {
            bands[count - 1].colour = bands[count - 1].colour.map(|c| c * 0.8);
        }
        let axis = DVec3::new(2.0 * next() - 1.0, 2.0 * next() - 1.0, 2.0 * next() - 1.0);
        Self {
            bands,
            datum_radius_m: radius_m,
            dip: 0.0,
            dip_axis: DVec3::X,
            warp_m: WARP_RANGE_M.0 + (WARP_RANGE_M.1 - WARP_RANGE_M.0) * next(),
            warp_wavelength_m: WARP_WAVELENGTH_RANGE_M.0
                + (WARP_WAVELENGTH_RANGE_M.1 - WARP_WAVELENGTH_RANGE_M.0) * next(),
            warp_axis: axis.normalize_or(DVec3::Y),
            edge_m: EDGE_M,
        }
    }

    /// A column drawn from `recipe` with the generator `draw`, its datum at `datum_radius_m`:
    /// 3 to [`MAX_ROCK_BANDS`] bands of distinct neighbouring families, thicknesses, hardness
    /// and joint spacing jittered per band, a dip in the recipe's range along a seeded axis
    /// tangent at `centre`, and a fold.
    pub(crate) fn for_setting(
        recipe: &ColumnRecipe,
        draw: &mut Draw,
        datum_radius_m: f64,
        centre: DVec3,
    ) -> Self {
        let count = MIN_ROCK_BANDS
            + ((draw.unit() * (MAX_ROCK_BANDS - MIN_ROCK_BANDS + 1) as f64) as usize)
                .min(MAX_ROCK_BANDS - MIN_ROCK_BANDS);
        // Recipes list each family once.
        let distinct = recipe.families.len();
        let mut bands: Vec<RockBand> = Vec::with_capacity(count);
        for k in 0..count {
            let mut family = draw.pick(recipe.families);
            // Neighbouring bands (the last wraps to the first) differ in family where the recipe
            // allows it, so every band edge shows.
            for _ in 0..8 {
                let clash_prev = k > 0 && bands[k - 1].family == family;
                let clash_first = k + 1 == count && count > 1 && bands[0].family == family;
                if distinct < 2 || !(clash_prev || clash_first) {
                    break;
                }
                family = draw.pick(recipe.families);
            }
            let brightness = 1.0 + BRIGHTNESS_JITTER * (2.0 * draw.unit() - 1.0);
            let u = draw.unit();
            let (t0, t1) = recipe.thickness_m;
            let (j0, j1) = family.joint_range_m();
            bands.push(RockBand {
                thickness_m: t0 + (t1 - t0) * u * u,
                colour: family
                    .colour()
                    .map(|c| (c * brightness).clamp(0.0, 1.0) as f32),
                family,
                hardness: (family.hardness() + HARDNESS_JITTER * (2.0 * draw.unit() - 1.0))
                    .clamp(0.0, 1.0) as f32,
                joint_spacing_m: draw.range(j0, j1) as f32,
            });
        }
        // Two equal neighbours (a single family recipe) still show an edge by brightness.
        for k in 1..count {
            if bands[k].colour == bands[k - 1].colour {
                bands[k].colour = bands[k].colour.map(|c| c * 0.85);
            }
        }
        let tangent = |v: DVec3| (v - centre * centre.dot(v)).normalize_or(DVec3::X);
        let dip_axis = tangent(draw.direction());
        let warp_axis = tangent(draw.direction());
        let dip = draw.range(recipe.dip.0, recipe.dip.1);
        Self {
            bands,
            datum_radius_m,
            dip,
            dip_axis,
            warp_m: recipe.fold * draw.range(WARP_RANGE_M.0, WARP_RANGE_M.1),
            warp_wavelength_m: draw.range(WARP_WAVELENGTH_RANGE_M.0, WARP_WAVELENGTH_RANGE_M.1),
            warp_axis,
            edge_m: EDGE_M,
        }
    }

    /// The depth over which the bands repeat, metres.
    pub fn cycle_m(&self) -> f64 {
        self.bands.iter().map(|b| b.thickness_m).sum()
    }

    /// The depth within the cycle (0 to [`RockColumn::cycle_m`]) of the strata at unit
    /// direction `dir` and `depth_below_datum_m` below the datum, after the dip and the fold.
    pub fn cycle_depth_m(&self, dir: DVec3, depth_below_datum_m: f64) -> f64 {
        let cycle = self.cycle_m();
        if cycle <= 0.0 {
            return 0.0;
        }
        let u = dir.dot(self.warp_axis) * self.datum_radius_m / self.warp_wavelength_m;
        let tri = ((u - u.floor()) * 2.0 - 1.0).abs();
        let fold = tri * tri * (3.0 - 2.0 * tri) * 2.0 - 1.0;
        let tilt = self.dip * self.datum_radius_m * dir.dot(self.dip_axis);
        let d = depth_below_datum_m + self.warp_m * fold + tilt;
        d - (d / cycle).floor() * cycle
    }

    /// The band at unit direction `dir` and `depth_below_datum_m` below the datum (the dip and
    /// the fold applied), for recipes that ask which rock a form cuts. `None` without bands.
    pub fn stratum_at(&self, dir: DVec3, depth_below_datum_m: f64) -> Option<&RockBand> {
        let x = self.cycle_depth_m(dir, depth_below_datum_m);
        let mut top = 0.0;
        for b in &self.bands {
            if x < top + b.thickness_m {
                return Some(b);
            }
            top += b.thickness_m;
        }
        self.bands.last()
    }

    /// The thickness weighted mean hardness of the bands, 0 to 1.
    pub fn mean_hardness(&self) -> f64 {
        let cycle = self.cycle_m();
        if cycle <= 0.0 {
            return 0.0;
        }
        self.bands
            .iter()
            .map(|b| f64::from(b.hardness) * b.thickness_m)
            .sum::<f64>()
            / cycle
    }

    /// The hardest band.
    pub fn hardest(&self) -> Option<&RockBand> {
        self.bands.iter().fold(None, |best: Option<&RockBand>, b| {
            if best.is_none_or(|x| b.hardness > x.hardness) {
                Some(b)
            } else {
                best
            }
        })
    }

    /// The linear rock colour at unit body fixed direction `dir` and `depth_below_surface_m`
    /// below the datum: the band holding the dipped and folded depth, blended with its neighbour
    /// over the soft edge. The f64 mirror of `rock_tint` in `terrain.wgsl` (which runs in f32).
    pub fn tint(&self, dir: DVec3, depth_below_surface_m: f64) -> [f32; 3] {
        let n = self.bands.len();
        if n == 0 {
            return [0.0; 3];
        }
        let x = self.cycle_depth_m(dir, depth_below_surface_m);
        let mut top = 0.0;
        let mut k = n - 1;
        for (i, b) in self.bands.iter().enumerate() {
            if x < top + b.thickness_m {
                k = i;
                break;
            }
            top += b.thickness_m;
        }
        let bottom = top + self.bands[k].thickness_m;
        let previous = self.bands[(k + n - 1) % n].colour;
        let following = self.bands[(k + 1) % n].colour;
        let own = self.bands[k].colour;
        let into = smoothstep(-self.edge_m, self.edge_m, x - top);
        let out = smoothstep(-self.edge_m, self.edge_m, x - bottom);
        std::array::from_fn(|c| {
            let v = previous[c] + (own[c] - previous[c]) * into as f32;
            v + (following[c] - v) * out as f32
        })
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_are_seeded_and_in_range() {
        let a = RockColumn::for_planet(1, 600_000.0);
        assert_eq!(a, RockColumn::for_planet(1, 600_000.0));
        let mut differ = 0;
        for seed in 0..64u64 {
            let c = RockColumn::for_planet(seed, 600_000.0);
            assert!((MIN_ROCK_BANDS..=MAX_ROCK_BANDS).contains(&c.bands.len()));
            for (i, b) in c.bands.iter().enumerate() {
                assert!((THICKNESS_RANGE_M.0..=THICKNESS_RANGE_M.1).contains(&b.thickness_m));
                assert!(b.colour.iter().all(|&v| (0.0..=1.0).contains(&v)));
                assert_ne!(b.colour, c.bands[(i + 1) % c.bands.len()].colour, "{seed}");
            }
            assert!((c.warp_axis.length() - 1.0).abs() < 1e-12);
            differ += usize::from(c.bands != a.bands);
        }
        assert!(differ > 60, "{differ}");
    }

    /// The tint repeats with the cycle, is continuous in the depth (no step over a centimetre
    /// larger than the soft edge allows) and shows every band of the column.
    #[test]
    fn the_tint_is_banded_continuous_and_periodic() {
        let c = RockColumn::for_planet(7, 600_000.0);
        let dir = DVec3::new(0.3, 0.8, -0.2).normalize();
        let cycle = c.cycle_m();
        let mut worst = 0.0f32;
        let mut last = c.tint(dir, -50.0);
        let mut seen = vec![false; c.bands.len()];
        for k in 1..=40_000 {
            let d = -50.0 + 0.01 * f64::from(k);
            let t = c.tint(dir, d);
            for (i, b) in c.bands.iter().enumerate() {
                seen[i] |= (0..3).all(|j| (t[j] - b.colour[j]).abs() < 1e-6);
            }
            worst = worst.max((0..3).map(|i| (t[i] - last[i]).abs()).fold(0.0, f32::max));
            last = t;
            let again = c.tint(dir, d + cycle);
            assert!((0..3).all(|i| (again[i] - t[i]).abs() < 1e-4), "{d}");
        }
        assert!(worst < 0.03, "largest step over 1 cm {worst}");
        assert!(seen.iter().all(|&s| s), "{seen:?}");
    }

    /// The fold moves the bands along the surface: the colour at a fixed depth changes over a
    /// few kilometres.
    #[test]
    fn the_fold_moves_the_bands_along_the_surface() {
        let c = RockColumn::for_planet(3, 600_000.0);
        let up = DVec3::Y;
        let east = DVec3::X;
        let at = |m: f64| (up * c.datum_radius_m + east * m).normalize();
        let base = c.tint(at(0.0), 10.0);
        let shifted: Vec<[f32; 3]> = (0..100)
            .map(|k| c.tint(at(100.0 * f64::from(k)), 10.0))
            .collect();
        assert!(shifted.iter().any(|t| *t != base));
    }

    /// A drawn column has the recipe's families, thicknesses and dip, neighbouring bands of
    /// different families, and the stratum lookup agrees with the tint's band.
    #[test]
    fn a_drawn_column_follows_its_recipe() {
        const FAMS: &[(RockFamily, f64)] = &[
            (RockFamily::Sandstone, 2.0),
            (RockFamily::Shale, 2.0),
            (RockFamily::Limestone, 1.0),
        ];
        let recipe = ColumnRecipe {
            families: FAMS,
            thickness_m: (4.0, 40.0),
            dip: (0.0, 0.05),
            fold: 0.5,
        };
        let centre = DVec3::new(0.2, 0.9, 0.3).normalize();
        for seed in 0..32u64 {
            let c = RockColumn::for_setting(&recipe, &mut Draw(seed), 600_100.0, centre);
            assert!((MIN_ROCK_BANDS..=MAX_ROCK_BANDS).contains(&c.bands.len()));
            assert!((0.0..=0.05).contains(&c.dip));
            assert!(c.dip_axis.dot(centre).abs() < 1e-9);
            for (i, b) in c.bands.iter().enumerate() {
                assert!(FAMS.iter().any(|f| f.0 == b.family));
                assert!((4.0..=40.0).contains(&b.thickness_m));
                assert!((0.0..=1.0).contains(&b.hardness));
                let (j0, j1) = b.family.joint_range_m();
                assert!((j0 as f32..=j1 as f32).contains(&b.joint_spacing_m));
                if i > 0 {
                    assert_ne!(b.family, c.bands[i - 1].family, "{seed}");
                }
            }
            let d = 17.0;
            let band = c.stratum_at(centre, d).copied();
            let x = c.cycle_depth_m(centre, d);
            let mut top = 0.0;
            let own = c
                .bands
                .iter()
                .find(|b| {
                    let hit = x < top + b.thickness_m;
                    top += b.thickness_m;
                    hit
                })
                .copied();
            assert_eq!(band, own);
            assert!((0.0..=1.0).contains(&c.mean_hardness()));
        }
    }
}
