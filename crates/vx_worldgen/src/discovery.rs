//! Discovery (D70): how remarkable each landmark is, what it is called, and from how far it can
//! be seen.
//!
//! [`Discovery::new`] reads the placed landmarks of an atlas ([`crate::LandmarkTable`]) and
//! derives per landmark a [`Remarkability`] (the form's rise or depth, its size against the
//! relief around it, the rarity of its kind on this planet, the distance it can be seen from,
//! and the landmarks or water it shares its ground with), a seeded [`landmark_name`] and the
//! rank of its score among all landmarks of the planet. Every kind is handled through the
//! [`crate::Recipe`] trait and [`LandmarkKind`], so a newly registered recipe just appears.
//!
//! Names hash the planet seed, the kind and the landmark's quantised position, never its score
//! or rank, so a rescoring keeps every name; a landmark is renamed only when it moves (D70). The
//! planet's syllable inventory comes from its seed, so two planets speak differently.
//!
//! Everything here is integer hashing, arithmetic and `sqrt` (D5): the scores and names are bit
//! identical on every machine. Saturations are rational (`x / (x + k)`) rather than logarithms.

use glam::DVec3;
use vx_core::PlanetParams;

use crate::PlanetAtlas;
use crate::landmark::{Landmark, LandmarkKind};
use crate::seed::{derive_seed64, splitmix64};

/// Seed stream of the planet's name syllables and the landmark names (D70).
const STREAM_NAMES: u64 = 0xD0;

/// Eye height of the observer the per landmark visibility distance is quoted for, metres.
pub const OBSERVER_EYE_M: f64 = 2.0;
/// Contrast threshold of Koschmieder's law for the meteorological range: `ln(1 / 0.02)`.
const KOSCHMIEDER: f64 = 3.912;
/// `1 / tan` of the smallest angle a form must subtend to be told apart from the ground
/// (0.2 degrees, about twice the eye's resolving power under haze).
pub const INV_TAN_MIN_ANGLE: f64 = 286.477;
/// Least visibility distance, metres: a form can always be seen from its own edge.
const MIN_VISIBILITY_M: f64 = 200.0;

/// Ring around a landmark over which the relief of its surroundings is measured: from this many
/// footprints out, with at least the minimum width.
const RING_INNER_FOOTPRINTS: f64 = 1.5;
const RING_OUTER_FOOTPRINTS: f64 = 4.0;
const RING_MIN_OUTER_M: f64 = 12_000.0;
/// Two landmarks whose footprints come within this factor of touching form a compound.
const COMPOUND_REACH: f64 = 1.25;
/// A river of at least this Strahler order inside a footprint makes a compound with water.
const COMPOUND_RIVER_STRAHLER: u8 = 4;
/// Most compounds counted per landmark.
const MAX_COMPOUNDS: u8 = 3;

/// Half saturations of the score terms: the relief (m) and the visibility (m) at which a term
/// reaches one half.
const RELIEF_HALF_M: f64 = 300.0;
const VISIBILITY_HALF_M: f64 = 30_000.0;
/// Weights of the score terms (sum 1) and the bonus per compound, on a 0 to 100 scale.
const W_RELIEF: f64 = 0.30;
const W_CONTRAST: f64 = 0.20;
const W_RARITY: f64 = 0.20;
const W_VISIBILITY: f64 = 0.20;
const W_RECIPE: f64 = 0.10;
const COMPOUND_BONUS: f64 = 0.08;

/// Unit vectors at 30 degree steps (exact constants: `sqrt(3) / 2` is spelled out).
const SQRT3_2: f64 = 0.866_025_403_784_438_6;
const RING_DIRS: [(f64, f64); 12] = [
    (1.0, 0.0),
    (SQRT3_2, 0.5),
    (0.5, SQRT3_2),
    (0.0, 1.0),
    (-0.5, SQRT3_2),
    (-SQRT3_2, 0.5),
    (-1.0, 0.0),
    (-SQRT3_2, -0.5),
    (-0.5, -SQRT3_2),
    (0.0, -1.0),
    (0.5, -SQRT3_2),
    (SQRT3_2, -0.5),
];

/// The parts of a landmark's remarkability (D70).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Remarkability {
    /// Highest metres the form rises over its base (its height term, or the top of its
    /// overhanging solid).
    pub rise_m: f64,
    /// Deepest metres the form cuts below its base.
    pub depth_m: f64,
    /// The larger of the two: the form's prominence or depth.
    pub relief_m: f64,
    /// Spread of the atlas elevation in a ring around the footprint (90th minus 10th
    /// percentile), metres: the relief the form stands out from.
    pub surroundings_m: f64,
    /// `relief / (relief + surroundings)`, 0 to 1.
    pub contrast: f64,
    /// Landmarks of the same kind on the planet, this one included.
    pub kind_count: u32,
    /// `1 / sqrt(kind_count)`, 0 to 1.
    pub rarity: f64,
    /// Share of the same kind with a lower recipe score, 0 to 1 (1 for a lone landmark).
    pub recipe_share: f64,
    /// Distance from which an observer at [`OBSERVER_EYE_M`] on the surrounding ground can see
    /// it, metres: the least of the horizon, the atmosphere's range and the angle it subtends.
    pub visibility_m: f64,
    /// Other landmarks touching its footprint, plus one for a lake and one for a large river
    /// inside it, at most [`MAX_COMPOUNDS`].
    pub compounds: u8,
    /// The score, 0 to about 124.
    pub score: f32,
}

/// One landmark as discovery sees it.
#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveryEntry {
    /// Index in the atlas's [`crate::LandmarkTable::landmarks`].
    pub id: u32,
    /// Its recipe.
    pub kind: LandmarkKind,
    /// Unit direction of its centre, body fixed frame.
    pub dir: DVec3,
    /// Radius of its footprint, metres.
    pub footprint_m: f64,
    /// Atlas elevation of its base above the sea level, metres.
    pub base_m: f64,
    /// Its name.
    pub name: String,
    /// 1 for the most remarkable landmark of the planet.
    pub rank: u32,
    /// Its remarkability.
    pub remark: Remarkability,
}

impl DiscoveryEntry {
    /// Elevation of the form's highest point above the sea level, metres.
    pub fn top_m(&self) -> f64 {
        self.base_m + self.remark.rise_m
    }

    /// Distance from which an observer with the eye `eye_m` above the planet's mean radius
    /// can see the form (D70), metres, on a planet of radius `radius_m` with the atmospheric
    /// range `atmosphere_m` ([`visibility_range_m`]). Raised eyes see over the horizon further,
    /// and into depressions from further away.
    pub fn sight_range_m(&self, radius_m: f64, atmosphere_m: f64, eye_m: f64) -> f64 {
        sight_range_m(
            radius_m,
            atmosphere_m,
            eye_m,
            self.base_m,
            self.remark.rise_m,
            self.remark.depth_m,
            self.footprint_m,
        )
    }
}

/// The remarkability, names and ranks of every landmark of a planet (D70).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Discovery {
    entries: Vec<DiscoveryEntry>,
    ranked: Vec<u32>,
    atmosphere_m: f64,
    radius_m: f64,
}

impl Discovery {
    /// Scores, names and ranks the landmarks of `atlas` (built for `params` and the world seed
    /// `seed`). A pure function of its inputs; about a millisecond per hundred landmarks.
    pub fn new(atlas: &PlanetAtlas, params: &PlanetParams, seed: u64) -> Self {
        let landmarks = atlas.landmarks().landmarks();
        let radius_m = atlas.radius_m();
        let atmosphere_m = visibility_range_m(params);
        let mut kind_count = [0u32; 256];
        for l in landmarks {
            kind_count[l.kind as usize] += 1;
        }
        let syllables = Syllables::new(seed);
        let mut names: Vec<String> = Vec::with_capacity(landmarks.len());
        let mut entries: Vec<DiscoveryEntry> = landmarks
            .iter()
            .map(|l| {
                let (rise_m, depth_m) = form_extent_m(l, radius_m);
                let relief_m = rise_m.max(depth_m);
                let surroundings_m = surroundings_m(atlas, l, radius_m);
                let contrast = relief_m / (relief_m + surroundings_m).max(1.0);
                let count = kind_count[l.kind as usize];
                let rarity = 1.0 / f64::from(count.max(1)).sqrt();
                let same: Vec<&Landmark> = landmarks.iter().filter(|o| o.kind == l.kind).collect();
                let recipe_share = if same.len() <= 1 {
                    1.0
                } else {
                    let lower = same.iter().filter(|o| o.score < l.score).count();
                    lower as f64 / (same.len() - 1) as f64
                };
                let visibility_m = sight_range_m(
                    radius_m,
                    atmosphere_m,
                    f64::from(l.base_m).max(0.0) + OBSERVER_EYE_M,
                    f64::from(l.base_m),
                    rise_m,
                    depth_m,
                    l.footprint_m,
                );
                let compounds = compounds(atlas, landmarks, l, radius_m);
                let score = 100.0
                    * (W_RELIEF * relief_m / (relief_m + RELIEF_HALF_M)
                        + W_CONTRAST * contrast
                        + W_RARITY * rarity
                        + W_VISIBILITY * visibility_m / (visibility_m + VISIBILITY_HALF_M)
                        + W_RECIPE * recipe_share
                        + COMPOUND_BONUS * f64::from(compounds));
                let name = unique_name(&syllables, seed, l, &names);
                names.push(name.clone());
                DiscoveryEntry {
                    id: l.id,
                    kind: l.kind,
                    dir: l.dir,
                    footprint_m: l.footprint_m,
                    base_m: f64::from(l.base_m),
                    name,
                    rank: 0,
                    remark: Remarkability {
                        rise_m,
                        depth_m,
                        relief_m,
                        surroundings_m,
                        contrast,
                        kind_count: count,
                        rarity,
                        recipe_share,
                        visibility_m,
                        compounds,
                        score: score as f32,
                    },
                }
            })
            .collect();
        let mut ranked: Vec<u32> = (0..entries.len() as u32).collect();
        ranked.sort_by(|&a, &b| {
            let (ea, eb) = (&entries[a as usize], &entries[b as usize]);
            eb.remark
                .score
                .total_cmp(&ea.remark.score)
                .then(ea.id.cmp(&eb.id))
        });
        for (k, &i) in ranked.iter().enumerate() {
            entries[i as usize].rank = k as u32 + 1;
        }
        Self {
            entries,
            ranked,
            atmosphere_m,
            radius_m,
        }
    }

    /// Every entry, indexed by the landmark id.
    pub fn entries(&self) -> &[DiscoveryEntry] {
        &self.entries
    }

    /// The entries from the most remarkable down.
    pub fn ranked(&self) -> impl Iterator<Item = &DiscoveryEntry> {
        self.ranked.iter().map(|&i| &self.entries[i as usize])
    }

    /// Whether the planet has no landmark.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The atmosphere's meteorological range at the sea level, metres.
    pub fn atmosphere_m(&self) -> f64 {
        self.atmosphere_m
    }

    /// Planet mean radius, metres.
    pub fn radius_m(&self) -> f64 {
        self.radius_m
    }
}

/// The meteorological range of a planet's air at the sea level (Koschmieder, `3.912 / beta`),
/// metres: `beta` the extinction coefficient at the green wavelength from the Rayleigh
/// scattering and the Mie scattering and absorption, each its zenith optical depth over its
/// density scale height (D44). About 74 km at the design defaults.
pub fn visibility_range_m(params: &PlanetParams) -> f64 {
    let a = &params.atmosphere;
    let height_m = a.height_fraction * params.radius_m();
    let rayleigh_h = (a.rayleigh_scale_height_fraction * height_m).max(1.0);
    let mie_h = (a.mie_scale_height_fraction * height_m).max(1.0);
    let beta = a.rayleigh_optical_depth[1] / rayleigh_h
        + (a.mie_scattering_optical_depth + a.mie_absorption_optical_depth) * a.mie_tint[1] / mie_h;
    if beta > 0.0 {
        KOSCHMIEDER / beta
    } else {
        f64::INFINITY
    }
}

/// Distance to the horizon of an eye `h_m` above a sphere of radius `radius_m`, metres.
pub fn horizon_m(radius_m: f64, h_m: f64) -> f64 {
    let h = h_m.max(0.0);
    (2.0 * radius_m * h + h * h).sqrt()
}

/// Distance from which a form can be seen: the least of the geometric horizon (the eye at
/// `eye_m` and the form's top at `base_m + rise_m` above the mean radius, with the ground under
/// it never lower than the sea), the atmosphere's range, and the distance at which the form
/// subtends the least angle. A depression shows by its width foreshortened by the eye's
/// height over it (`2 footprint eye / d` for an eye `eye` above it at distance `d`).
pub fn sight_range_m(
    radius_m: f64,
    atmosphere_m: f64,
    eye_m: f64,
    base_m: f64,
    rise_m: f64,
    depth_m: f64,
    footprint_m: f64,
) -> f64 {
    let ground = base_m.max(0.0);
    let top = ground + rise_m.max(0.0);
    let horizon = horizon_m(radius_m, eye_m) + horizon_m(radius_m, top);
    let angular_rise = rise_m.max(0.0) * INV_TAN_MIN_ANGLE;
    let over = (eye_m - ground).max(OBSERVER_EYE_M);
    let angular_depth = if depth_m > 0.0 {
        (2.0 * footprint_m * over * INV_TAN_MIN_ANGLE).sqrt()
    } else {
        0.0
    };
    horizon
        .min(atmosphere_m)
        .min(angular_rise.max(angular_depth))
        .max(MIN_VISIBILITY_M.min(footprint_m))
        .max(0.0)
}

/// Highest rise and deepest cut of the form over its base: the recipe's height term sampled on
/// rings across the footprint (the ground at the base), and the top of its signed distance
/// bounds.
fn form_extent_m(l: &Landmark, radius_m: f64) -> (f64, f64) {
    let Some(recipe) = l.kind.recipe() else {
        return (0.0, 0.0);
    };
    let (east, north) = l.frame();
    let ground = f64::from(l.base_m);
    let mut rise: f64 = 0.0;
    let mut depth: f64 = 0.0;
    let mut sample = |dir: DVec3| {
        let at = l.term_point(dir, radius_m, ground);
        let h = recipe.height_term(l, &at);
        if h.is_finite() {
            rise = rise.max(h);
            depth = depth.max(-h);
        }
    };
    sample(l.dir);
    for k in 1..=10 {
        let r = l.footprint_m * f64::from(k) / 11.0;
        for &(c, s) in &RING_DIRS {
            sample((l.dir * radius_m + (east * c + north * s) * r).normalize());
        }
    }
    let (lo, hi) = recipe.height_bounds_m(l);
    let mut rise = rise.clamp(0.0, hi.max(0.0));
    let depth = depth.clamp(0.0, (-lo).max(0.0));
    if let Some(b) = recipe.sdf_bounds(l) {
        rise = rise.max(b.centre.z + b.radius_m);
    }
    (rise, depth)
}

/// Relief of the ring around a footprint on the atlas elevation: the 90th minus the 10th
/// percentile of samples on three circles.
fn surroundings_m(atlas: &PlanetAtlas, l: &Landmark, radius_m: f64) -> f64 {
    let (east, north) = l.frame();
    let inner = l.footprint_m * RING_INNER_FOOTPRINTS;
    let outer = (l.footprint_m * RING_OUTER_FOOTPRINTS).max(RING_MIN_OUTER_M);
    let mut heights: Vec<f64> = Vec::with_capacity(36);
    for k in 0..3 {
        let r = inner + (outer - inner) * f64::from(k) * 0.5;
        for &(c, s) in &RING_DIRS {
            let dir = (l.dir * radius_m + (east * c + north * s) * r).normalize();
            heights.push(atlas.elevation_m(dir).max(0.0));
        }
    }
    heights.sort_by(f64::total_cmp);
    let n = heights.len();
    heights[n * 9 / 10] - heights[n / 10]
}

/// Other landmarks whose footprints come within [`COMPOUND_REACH`] of touching this one's.
fn touching(all: &[Landmark], l: &Landmark, radius_m: f64) -> u8 {
    all.iter()
        .filter(|o| {
            o.id != l.id
                && (o.dir - l.dir).length() * radius_m
                    <= COMPOUND_REACH * (o.footprint_m + l.footprint_m)
        })
        .count()
        .min(usize::from(MAX_COMPOUNDS)) as u8
}

/// Other landmarks touching the footprint, a lake inside it, a large river through it.
fn compounds(atlas: &PlanetAtlas, all: &[Landmark], l: &Landmark, radius_m: f64) -> u8 {
    let mut count = touching(all, l, radius_m);
    let (east, north) = l.frame();
    let mut lake = false;
    let mut river = false;
    let mut probe = |dir: DVec3| {
        let h = atlas.hydro_sample(dir);
        lake |= h.lake.is_some();
        river |= h.strahler >= COMPOUND_RIVER_STRAHLER;
    };
    probe(l.dir);
    for frac in [0.4, 0.8] {
        for &(c, s) in &RING_DIRS {
            probe((l.dir * radius_m + (east * c + north * s) * (l.footprint_m * frac)).normalize());
        }
    }
    count += u8::from(lake) + u8::from(river);
    count.min(MAX_COMPOUNDS)
}

/// The syllable inventory of a planet: onsets, vowels and codas drawn from fixed pools by the
/// seed, and how often a syllable closes.
#[derive(Debug, Clone)]
struct Syllables {
    onsets: Vec<&'static str>,
    vowels: Vec<&'static str>,
    codas: Vec<&'static str>,
    /// Out of 256: the chance a syllable takes a coda.
    coda_chance: u64,
    /// Out of 256: the chance a root has three syllables rather than two.
    long_chance: u64,
}

const ONSETS: [&str; 30] = [
    "b", "d", "f", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "th", "sh", "kh",
    "br", "dr", "kr", "tr", "gr", "vr", "st", "sk", "y", "w", "ch", "j",
];
const VOWELS: [&str; 13] = [
    "a", "e", "i", "o", "u", "a", "e", "o", "ae", "ei", "ou", "ia", "au",
];
const CODAS: [&str; 11] = ["n", "r", "l", "s", "th", "k", "m", "rn", "nd", "sh", "x"];
/// Codas a syllable inside a root may take.
const SOFT_CODAS: [&str; 5] = ["n", "r", "l", "s", "m"];
/// Longest root in letters.
const MAX_ROOT_LETTERS: usize = 9;

impl Syllables {
    fn new(seed: u64) -> Self {
        let mut h = derive_seed64(seed, STREAM_NAMES);
        let mut next = || {
            h = splitmix64(h);
            h
        };
        let mut pick = |pool: &[&'static str], count: usize| -> Vec<&'static str> {
            let mut out: Vec<&'static str> = Vec::with_capacity(count);
            while out.len() < count {
                let s = pool[(next() % pool.len() as u64) as usize];
                if !out.contains(&s) {
                    out.push(s);
                }
            }
            out
        };
        let onsets = pick(&ONSETS, 10);
        let vowels = pick(&VOWELS, 5);
        let codas = pick(&CODAS, 4);
        let coda_chance = 48 + next() % 96;
        let long_chance = 32 + next() % 96;
        Self {
            onsets,
            vowels,
            codas,
            coda_chance,
            long_chance,
        }
    }

    /// A capitalised root of two or three syllables from the hash `h`: a middle syllable closes
    /// only on a soft consonant, the last on one of the planet's codas, and a root longer than
    /// [`MAX_ROOT_LETTERS`] is drawn again from the next hash.
    fn root(&self, mut h: u64) -> String {
        let mut next = || {
            h = splitmix64(h);
            h
        };
        let mut word = String::new();
        for _attempt in 0..8 {
            word.clear();
            let count = if next() % 256 < self.long_chance {
                3
            } else {
                2
            };
            for k in 0..count {
                // A root may open on a vowel; later syllables always take an onset so vowels do
                // not pile up.
                if k > 0 || next() % 4 != 0 {
                    word.push_str(self.onsets[(next() % self.onsets.len() as u64) as usize]);
                }
                word.push_str(self.vowels[(next() % self.vowels.len() as u64) as usize]);
                if k + 1 == count {
                    if next() % 256 < self.coda_chance {
                        word.push_str(self.codas[(next() % self.codas.len() as u64) as usize]);
                    }
                } else if next() % 256 < self.coda_chance / 3 {
                    word.push_str(SOFT_CODAS[(next() % SOFT_CODAS.len() as u64) as usize]);
                }
            }
            if word.len() <= MAX_ROOT_LETTERS {
                break;
            }
        }
        let mut chars = word.chars();
        match chars.next() {
            Some(first) => first.to_uppercase().chain(chars).collect(),
            None => word,
        }
    }
}

/// How a descriptive word joins the root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Form {
    /// "Velan Falls".
    After,
    /// "Mount Velan".
    Before,
    /// "Gate of Velan".
    Of,
}

/// The descriptive words of a kind (D70). Every reserved kind has words; a kind added later
/// falls back on its own name.
fn kind_words(kind: LandmarkKind) -> &'static [(&'static str, Form)] {
    use Form::{After, Before, Of};
    #[allow(unreachable_patterns)]
    match kind {
        LandmarkKind::Canyon => &[
            ("Gorge", After),
            ("Canyon", After),
            ("Chasm", After),
            ("Rift of", Of),
        ],
        LandmarkKind::Mesa => &[
            ("Mesa", After),
            ("Buttes", After),
            ("Tablelands", After),
            ("Pillars", After),
        ],
        LandmarkKind::Falls => &[
            ("Falls", After),
            ("Cascades", After),
            ("Veil", After),
            ("Falls of", Of),
        ],
        LandmarkKind::Volcano => &[
            ("Mount", Before),
            ("Caldera", After),
            ("Cone", After),
            ("Fire Mountain", After),
        ],
        LandmarkKind::Crater => &[
            ("Crater", After),
            ("Bowl", After),
            ("Ring", After),
            ("Crater of", Of),
        ],
        LandmarkKind::Glacial => &[
            ("Fjord", After),
            ("Horn", After),
            ("Cirque", After),
            ("Ice Valley", After),
        ],
        LandmarkKind::Karst => &[
            ("Towers", After),
            ("Stone Forest", After),
            ("Spires", After),
            ("Sinks", After),
        ],
        LandmarkKind::Monolith => &[
            ("Dome", After),
            ("Rock", After),
            ("Tor", After),
            ("Monolith", After),
        ],
        LandmarkKind::SeaCliff => &[
            ("Cliffs", After),
            ("Stacks", After),
            ("Head", After),
            ("Bluffs", After),
        ],
        LandmarkKind::Arch => &[
            ("Arch", After),
            ("Gate of", Of),
            ("Window", After),
            ("Bridge", After),
        ],
        LandmarkKind::SaltFlat => &[
            ("Salt Flat", After),
            ("Pan", After),
            ("Playa", After),
            ("Salt Flats", After),
        ],
        LandmarkKind::Dunes => &[
            ("Dunes", After),
            ("Sand Sea", After),
            ("Erg", After),
            ("Dune Ridges", After),
        ],
        _ => &[],
    }
}

/// The hash a landmark's name is drawn from: the planet seed, the kind and the position
/// quantised to about 1e-5 of the radius (9 m at 600 km), never the score.
fn name_hash(seed: u64, kind: LandmarkKind, dir: DVec3, salt: u64) -> u64 {
    let q = |x: f64| (x * 65_536.0).round() as i64 as u64;
    let mut h = derive_seed64(seed, STREAM_NAMES ^ (u64::from(kind as u8) << 8));
    for v in [q(dir.x), q(dir.y), q(dir.z), salt] {
        h = splitmix64(h ^ v);
    }
    h
}

/// The name of a landmark of `kind` at `dir` on the planet of `seed` (D70): a root of the
/// planet's syllables and a word of the kind. `salt` 0 is the first choice; a planet that
/// already holds the name asks again with the next salt.
pub fn landmark_name(seed: u64, kind: LandmarkKind, dir: DVec3, salt: u64) -> String {
    let syllables = Syllables::new(seed);
    name_with(&syllables, seed, kind, dir, salt)
}

fn name_with(
    syllables: &Syllables,
    seed: u64,
    kind: LandmarkKind,
    dir: DVec3,
    salt: u64,
) -> String {
    let h = name_hash(seed, kind, dir, salt);
    let root = syllables.root(h);
    let words = kind_words(kind);
    if words.is_empty() {
        let mut chars = kind.name().chars();
        let word: String = match chars.next() {
            Some(first) => first.to_uppercase().chain(chars).collect(),
            None => String::new(),
        };
        return format!("{root} {word}");
    }
    let (word, form) = words[(splitmix64(h ^ 0x5bd1) % words.len() as u64) as usize];
    match form {
        Form::After => format!("{root} {word}"),
        Form::Before => format!("{word} {root}"),
        Form::Of => format!("{word} {root}"),
    }
}

/// The landmark's name, salted until it differs from every name given before it (in id order).
fn unique_name(syllables: &Syllables, seed: u64, l: &Landmark, taken: &[String]) -> String {
    let mut salt = 0;
    loop {
        let name = name_with(syllables, seed, l.kind, l.dir, salt);
        if salt >= 16 || !taken.contains(&name) {
            return name;
        }
        salt += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::landmark::LandmarkParams;

    fn lm(id: u32, kind: LandmarkKind, dir: DVec3, score: f32) -> Landmark {
        Landmark {
            id,
            kind,
            dir: dir.normalize(),
            footprint_m: 2_000.0,
            base_m: 100.0,
            score,
            params: LandmarkParams::default(),
        }
    }

    /// Every reserved kind has descriptive words, and every name is a capitalised root plus a
    /// word of the kind, of plain letters and spaces.
    #[test]
    fn every_kind_gets_a_name_of_its_words() {
        for kind in LandmarkKind::ALL {
            let words = kind_words(kind);
            assert!(!words.is_empty(), "{kind:?} has no words");
            for k in 0..40u32 {
                let dir = DVec3::new(1.0, f64::from(k) * 0.01, 0.3);
                let name = landmark_name(7, kind, dir, 0);
                assert!(
                    words
                        .iter()
                        .any(|(w, _)| name.starts_with(w) || name.ends_with(w)),
                    "{name} does not use a word of {kind:?}"
                );
                assert!(name.chars().all(|c| c.is_ascii_alphabetic() || c == ' '));
                assert!(name.chars().next().is_some_and(|c| c.is_ascii_uppercase()));
                assert!(name.len() <= 32, "{name}");
            }
        }
    }

    /// Names depend on the seed, the kind and the position only: a different score keeps the
    /// name, a different planet seed or a moved landmark changes it.
    #[test]
    fn names_are_stable_under_rescoring_and_differ_between_planets() {
        let dir = DVec3::new(0.3, 0.5, 0.8).normalize();
        let a = lm(0, LandmarkKind::Monolith, dir, 1.0);
        let b = lm(0, LandmarkKind::Monolith, dir, 9.0);
        let s = Syllables::new(1);
        assert_eq!(unique_name(&s, 1, &a, &[]), unique_name(&s, 1, &b, &[]));
        let names_1: Vec<String> = (0..32)
            .map(|k| landmark_name(1, LandmarkKind::Falls, dir + DVec3::X * f64::from(k), 0))
            .collect();
        let names_2: Vec<String> = (0..32)
            .map(|k| landmark_name(2, LandmarkKind::Falls, dir + DVec3::X * f64::from(k), 0))
            .collect();
        assert_ne!(names_1, names_2);
        let distinct: std::collections::BTreeSet<&String> = names_1.iter().collect();
        assert!(distinct.len() >= 28, "{names_1:?}");
        // A position change under the quantum keeps the name.
        let nudged = (dir + DVec3::splat(1.0e-9)).normalize();
        assert_eq!(
            landmark_name(1, LandmarkKind::Arch, dir, 0),
            landmark_name(1, LandmarkKind::Arch, nudged, 0)
        );
    }

    /// The planet's sea level range is tens of kilometres at the defaults; a 450 m form is seen
    /// from about the horizon (25 km at 600 km), a thick hazy air cuts the range.
    #[test]
    fn sight_ranges_follow_the_horizon_and_the_air() {
        let params = PlanetParams::default();
        let air = visibility_range_m(&params);
        assert!((50_000.0..120_000.0).contains(&air), "{air}");
        let r = params.radius_m();
        let d = sight_range_m(r, air, 2.0, 0.0, 450.0, 0.0, 2_000.0);
        assert!((22_000.0..28_000.0).contains(&d), "{d}");
        // From 3 km up the horizon no longer limits it; the air does.
        let high = sight_range_m(r, air, 3_000.0, 0.0, 450.0, 0.0, 2_000.0);
        assert!(high > 2.0 * d && high <= air, "{high}");
        // Thick air.
        let hazy = sight_range_m(r, 11_000.0, 3_000.0, 0.0, 450.0, 0.0, 2_000.0);
        assert!((hazy - 11_000.0).abs() < 1.0);
        // A depression with no rim shows from closer on the ground than from the air.
        let pit_ground = sight_range_m(r, air, 2.0, 0.0, 0.0, 300.0, 3_000.0);
        let pit_air = sight_range_m(r, air, 2_000.0, 0.0, 0.0, 300.0, 3_000.0);
        assert!(pit_ground < 5_000.0 && pit_air > 4.0 * pit_ground);
    }

    /// On a built atlas: every landmark is scored and named, ranks are a permutation ordered by
    /// the score, two builds agree bit for bit, names are unique.
    #[test]
    fn discovery_ranks_and_names_the_seed_atlas() {
        let params = PlanetParams {
            atlas: vx_core::AtlasParams {
                cells_per_face: 128,
                ..vx_core::AtlasParams::default()
            },
            ..PlanetParams::default()
        };
        let atlas = PlanetAtlas::build(1, &params, 4, &crate::AtlasProgress::default());
        let a = Discovery::new(&atlas, &params, 1);
        let b = Discovery::new(&atlas, &params, 1);
        assert_eq!(a, b);
        assert_eq!(a.entries().len(), atlas.landmarks().landmarks().len());
        assert!(!a.is_empty());
        let ranks: Vec<u32> = a.ranked().map(|e| e.rank).collect();
        assert_eq!(ranks, (1..=a.entries().len() as u32).collect::<Vec<_>>());
        let scores: Vec<f32> = a.ranked().map(|e| e.remark.score).collect();
        assert!(scores.windows(2).all(|w| w[0] >= w[1]));
        let names: std::collections::BTreeSet<&str> =
            a.entries().iter().map(|e| e.name.as_str()).collect();
        assert_eq!(names.len(), a.entries().len());
        for e in a.entries() {
            assert!(e.remark.score.is_finite() && e.remark.score > 0.0);
            assert!(e.remark.relief_m > 0.0, "{} has no relief", e.name);
            assert!(e.remark.visibility_m >= 200.0);
            assert!((0.0..=1.0).contains(&e.remark.contrast));
        }
        // Another planet seed renames the same table.
        let c = Discovery::new(&atlas, &params, 2);
        assert_ne!(a.entries()[0].name, c.entries()[0].name);
    }

    /// Two footprints touching each other make a compound; a lone one does not.
    #[test]
    fn touching_footprints_make_a_compound() {
        let params = PlanetParams::default();
        let r = params.radius_m();
        let near = DVec3::new(1.0, 0.0, 0.0);
        let beside = (near * r + DVec3::Y * 4_500.0).normalize();
        let table = [
            lm(0, LandmarkKind::Monolith, near, 1.0),
            lm(1, LandmarkKind::Arch, beside, 1.0),
            lm(2, LandmarkKind::Arch, DVec3::Y, 1.0),
        ];
        assert_eq!(touching(&table, &table[0], r), 1);
        assert_eq!(touching(&table, &table[1], r), 1);
        assert_eq!(touching(&table, &table[2], r), 0);
        let atlas = PlanetAtlas::placeholder(1, &params);
        assert!(compounds(&atlas, &table, &table[0], r) >= 1);
    }
}
