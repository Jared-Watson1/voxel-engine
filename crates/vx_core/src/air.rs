//! The local air (D60): what the climate, the ground, the water and the time of day at the camera
//! make of the visibility, the valley fog, the clouds and the grading. Pure functions of an
//! [`AirSite`] and the [`AirParams`]; the game samples the site from the planet atlas, eases the
//! result in real time ([`Air::eased`]) and hands it to the renderer. Nothing here touches the
//! world: the air only changes how the world is drawn.

use std::ops::RangeInclusive;

use serde::{Deserialize, Serialize};

use crate::config::{ConfigError, check, check_order};

/// Koschmieder's constant: the optical depth at which a black object against the horizon falls to
/// the 2 % contrast an eye resolves, `ln(1 / 0.02)`.
pub const KOSCHMIEDER: f64 = 3.912;

/// Extinction per metre at which the visibility is `visibility_km`, `3.912 / V` (Koschmieder 1924).
pub fn extinction_per_m(visibility_km: f64) -> f64 {
    KOSCHMIEDER / (visibility_km.max(1.0e-3) * 1000.0)
}

/// Tuning of the local air (D60), part of [`crate::LightingParams`]. Every field carries its
/// design default and supported range; [`AirParams::validate`] checks them.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AirParams {
    /// Visibility of clear air in kilometres. The planet's own aerosols (`AtmosphereParams`) are
    /// the clear state, so only the extinction beyond this visibility's is added to them and clear
    /// air draws the planet's atmosphere unchanged. Design default 40. Range
    /// [`AirParams::CLEAR_RANGE_KM`].
    pub clear_visibility_km: f64,
    /// Visibility of hazy air. Design default 10. Range [`AirParams::HAZE_RANGE_KM`], under
    /// `clear_visibility_km`.
    pub haze_visibility_km: f64,
    /// Visibility of the muggiest or dustiest air. Design default 4. Range
    /// [`AirParams::DENSE_RANGE_KM`], under `haze_visibility_km`.
    pub dense_visibility_km: f64,
    /// Visibility at the bottom of the thickest valley fog. Design default 0.4. Range
    /// [`AirParams::FOG_RANGE_KM`].
    pub fog_visibility_km: f64,
    /// Height over which the valley fog thins by a factor e. Design default 40 m. Range
    /// [`AirParams::FOG_HEIGHT_RANGE_M`].
    pub fog_height_m: f64,
    /// Local solar hours after sunrise (06:00) by which the fog has burned off. Design default
    /// 2.5. Range [`AirParams::FOG_BURN_OFF_RANGE_H`].
    pub fog_burn_off_h: f64,
    /// Whether the clouds are drawn as a layer with moving shadows; false keeps only their mean
    /// effect on the light, without a texture lookup. Design default true; `Low` turns it off
    /// (`QualityPreset`).
    pub cloud_layer: bool,
    /// Factor on the cloud cover the climate gives. Design default 1. Range
    /// [`AirParams::CLOUD_AMOUNT_RANGE`]; 0 clears the sky everywhere.
    pub cloud_amount: f64,
    /// Height of the cloud base above the ground in saturated air; dry air lifts it to three
    /// times this. Design default 900 m. Range [`AirParams::CLOUD_HEIGHT_RANGE_M`].
    pub cloud_height_m: f64,
    /// Size of the largest cloud shapes. Design default 3,000 m. Range
    /// [`AirParams::CLOUD_SCALE_RANGE_M`].
    pub cloud_scale_m: f64,
    /// Speed at which the clouds drift on simulation time. Design default 12 m/s. Range
    /// [`AirParams::CLOUD_WIND_RANGE_M_S`].
    pub cloud_wind_m_s: f64,
    /// Share of the sun's direct light a thick cloud blocks. Design default 0.9. Range
    /// [`AirParams::SHARE_RANGE`].
    pub cloud_shadow: f64,
    /// Warm shift of the white balance in dry dusty air: the gain added to red and taken from
    /// blue. Design default 0.05. Range [`AirParams::BALANCE_RANGE`].
    pub dry_warmth: f64,
    /// Cool shift of the white balance under a closed cloud deck and in fog, as `dry_warmth` the
    /// other way. Design default 0.02. Range [`AirParams::BALANCE_RANGE`].
    pub overcast_coolness: f64,
    /// Exposure bias by day under a closed cloud deck in stops: the exposure meters the bright
    /// half of the view, which is the deck, and would draw it mid grey over a black ground.
    /// Design default 1.4. Range [`AirParams::BIAS_RANGE_EV`].
    pub overcast_bias_ev: f64,
    /// Exposure bias by day in the thickest fog in stops, for the same reason: fog is bright and
    /// what stands in it readable. Design default 1.2. Range [`AirParams::BIAS_RANGE_EV`].
    pub fog_bias_ev: f64,
    /// Exposure bias in the densest haze in stops, so a white sky does not darken the ground.
    /// Design default 1.3. Range [`AirParams::BIAS_RANGE_EV`].
    pub haze_bias_ev: f64,
    /// Time constant in seconds with which the air follows its target, in real time. Design
    /// default 20. Range [`AirParams::EASE_RANGE_S`].
    pub ease_s: f64,
    /// Heights above the ground between which the local air hands over to the planet's own, so
    /// none of it reaches orbit. Design default 8,000 and 40,000 m. Each in
    /// [`AirParams::FADE_RANGE_M`], the first below the second.
    pub fade_m: [f64; 2],
}

impl Default for AirParams {
    fn default() -> Self {
        Self {
            clear_visibility_km: 40.0,
            haze_visibility_km: 10.0,
            dense_visibility_km: 4.0,
            fog_visibility_km: 0.4,
            fog_height_m: 40.0,
            fog_burn_off_h: 2.5,
            cloud_layer: true,
            cloud_amount: 1.0,
            cloud_height_m: 900.0,
            cloud_scale_m: 3000.0,
            cloud_wind_m_s: 12.0,
            cloud_shadow: 0.9,
            dry_warmth: 0.05,
            overcast_coolness: 0.02,
            overcast_bias_ev: 1.4,
            fog_bias_ev: 1.2,
            haze_bias_ev: 1.3,
            ease_s: 20.0,
            fade_m: [8000.0, 40_000.0],
        }
    }
}

impl AirParams {
    /// Supported range of `clear_visibility_km`.
    pub const CLEAR_RANGE_KM: RangeInclusive<f64> = 20.0..=300.0;
    /// Supported range of `haze_visibility_km`.
    pub const HAZE_RANGE_KM: RangeInclusive<f64> = 5.0..=100.0;
    /// Supported range of `dense_visibility_km`.
    pub const DENSE_RANGE_KM: RangeInclusive<f64> = 1.0..=50.0;
    /// Supported range of `fog_visibility_km`.
    pub const FOG_RANGE_KM: RangeInclusive<f64> = 0.05..=1.0;
    /// Supported range of `fog_height_m`.
    pub const FOG_HEIGHT_RANGE_M: RangeInclusive<f64> = 5.0..=500.0;
    /// Supported range of `fog_burn_off_h`.
    pub const FOG_BURN_OFF_RANGE_H: RangeInclusive<f64> = 0.5..=6.0;
    /// Supported range of `cloud_amount`.
    pub const CLOUD_AMOUNT_RANGE: RangeInclusive<f64> = 0.0..=4.0;
    /// Supported range of `cloud_height_m`.
    pub const CLOUD_HEIGHT_RANGE_M: RangeInclusive<f64> = 200.0..=5000.0;
    /// Supported range of `cloud_scale_m`.
    pub const CLOUD_SCALE_RANGE_M: RangeInclusive<f64> = 500.0..=20_000.0;
    /// Supported range of `cloud_wind_m_s`.
    pub const CLOUD_WIND_RANGE_M_S: RangeInclusive<f64> = 0.0..=100.0;
    /// Supported range of `cloud_shadow`.
    pub const SHARE_RANGE: RangeInclusive<f64> = 0.0..=1.0;
    /// Supported range of `dry_warmth` and `overcast_coolness`.
    pub const BALANCE_RANGE: RangeInclusive<f64> = 0.0..=0.3;
    /// Supported range of `overcast_bias_ev`, `fog_bias_ev` and `haze_bias_ev`.
    pub const BIAS_RANGE_EV: RangeInclusive<f64> = -2.0..=2.0;
    /// Supported range of `ease_s`; 0 follows at once.
    pub const EASE_RANGE_S: RangeInclusive<f64> = 0.0..=300.0;
    /// Supported range of each of `fade_m`.
    pub const FADE_RANGE_M: RangeInclusive<f64> = 1000.0..=200_000.0;

    /// Checks every field against its supported range and the orderings the fields document.
    pub fn validate(&self) -> Result<(), ConfigError> {
        for (field, value, range) in [
            (
                "lighting.air.clear_visibility_km",
                self.clear_visibility_km,
                Self::CLEAR_RANGE_KM,
            ),
            (
                "lighting.air.haze_visibility_km",
                self.haze_visibility_km,
                Self::HAZE_RANGE_KM,
            ),
            (
                "lighting.air.dense_visibility_km",
                self.dense_visibility_km,
                Self::DENSE_RANGE_KM,
            ),
            (
                "lighting.air.fog_visibility_km",
                self.fog_visibility_km,
                Self::FOG_RANGE_KM,
            ),
            (
                "lighting.air.fog_height_m",
                self.fog_height_m,
                Self::FOG_HEIGHT_RANGE_M,
            ),
            (
                "lighting.air.fog_burn_off_h",
                self.fog_burn_off_h,
                Self::FOG_BURN_OFF_RANGE_H,
            ),
            (
                "lighting.air.cloud_amount",
                self.cloud_amount,
                Self::CLOUD_AMOUNT_RANGE,
            ),
            (
                "lighting.air.cloud_height_m",
                self.cloud_height_m,
                Self::CLOUD_HEIGHT_RANGE_M,
            ),
            (
                "lighting.air.cloud_scale_m",
                self.cloud_scale_m,
                Self::CLOUD_SCALE_RANGE_M,
            ),
            (
                "lighting.air.cloud_wind_m_s",
                self.cloud_wind_m_s,
                Self::CLOUD_WIND_RANGE_M_S,
            ),
            (
                "lighting.air.cloud_shadow",
                self.cloud_shadow,
                Self::SHARE_RANGE,
            ),
            (
                "lighting.air.dry_warmth",
                self.dry_warmth,
                Self::BALANCE_RANGE,
            ),
            (
                "lighting.air.overcast_coolness",
                self.overcast_coolness,
                Self::BALANCE_RANGE,
            ),
            (
                "lighting.air.overcast_bias_ev",
                self.overcast_bias_ev,
                Self::BIAS_RANGE_EV,
            ),
            (
                "lighting.air.fog_bias_ev",
                self.fog_bias_ev,
                Self::BIAS_RANGE_EV,
            ),
            (
                "lighting.air.haze_bias_ev",
                self.haze_bias_ev,
                Self::BIAS_RANGE_EV,
            ),
            ("lighting.air.ease_s", self.ease_s, Self::EASE_RANGE_S),
            ("lighting.air.fade_m", self.fade_m[0], Self::FADE_RANGE_M),
            ("lighting.air.fade_m", self.fade_m[1], Self::FADE_RANGE_M),
        ] {
            check(field, value, &range)?;
        }
        check_order(
            "lighting.air.haze_visibility_km",
            self.haze_visibility_km,
            self.clear_visibility_km,
            true,
        )?;
        check_order(
            "lighting.air.dense_visibility_km",
            self.dense_visibility_km,
            self.haze_visibility_km,
            true,
        )?;
        check_order("lighting.air.fade_m", self.fade_m[0], self.fade_m[1], true)
    }

    /// Share of the local air at `height_m` above the ground: 1 up to the first of `fade_m`, 0
    /// from the second on.
    pub fn local_share(&self, height_m: f64) -> f64 {
        1.0 - smoothstep(self.fade_m[0], self.fade_m[1], height_m)
    }
}

/// What the air at one place and time follows from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirSite {
    /// Annual mean temperature at the ground in degrees Celsius.
    pub temperature_c: f64,
    /// Climate moisture, 0 (dry) to 1 (saturated).
    pub moisture: f64,
    /// Annual precipitation in metres.
    pub precipitation_m: f64,
    /// Altitude of the ground (or the water over it) above the mean radius.
    pub ground_m: f64,
    /// Height of that ground above the nearest drainage, 0 on a valley floor and on water.
    pub drainage_height_m: f64,
    /// 0 far from water to 1 on it or beside a large river.
    pub water: f64,
    /// Local solar time as a fraction of a day: 0 midnight, 0.25 sunrise at the equinox, 0.5
    /// noon.
    pub solar_time: f64,
}

/// A named state of the air: forced by `--weather`, and the nearest name of a computed state in
/// the overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weather {
    /// The planet's own atmosphere without fog or clouds.
    Clear,
    /// Hazy air (`AirParams::haze_visibility_km`) under a few clouds.
    Haze,
    /// The thickest valley fog under a thin veil of cloud.
    Fog,
    /// A closed cloud deck.
    Overcast,
}

impl Weather {
    /// Every state.
    pub const ALL: [Self; 4] = [Self::Clear, Self::Haze, Self::Fog, Self::Overcast];

    /// The lower case name used by `--weather` and the overlay.
    pub fn name(self) -> &'static str {
        match self {
            Self::Clear => "clear",
            Self::Haze => "haze",
            Self::Fog => "fog",
            Self::Overcast => "overcast",
        }
    }

    /// The state of a name, any case.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|w| w.name().eq_ignore_ascii_case(name))
    }
}

/// The air at the camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Air {
    /// Visibility at the ground, without the valley fog.
    pub visibility_km: f64,
    /// Valley fog, 0 none to 1 the thickest; see [`Air::fog_density_per_m`].
    pub fog: f64,
    /// Altitude of the ground (or the water over it) the rest rises from, above the mean radius.
    pub ground_m: f64,
    /// Altitude of the bottom of the fog above the mean radius, the valley floor.
    pub fog_base_m: f64,
    /// Share of the sky the clouds cover, 0 to 1.
    pub cloud_cover: f64,
    /// Altitude of the cloud layer above the mean radius.
    pub cloud_base_m: f64,
    /// Shift of the white balance: positive warm, negative cool; see [`Air::white_balance`].
    pub warmth: f64,
    /// Stops the haze adds to the exposure; the whole bias is [`Air::exposure_bias_ev`].
    pub haze_bias_ev: f64,
}

/// Local solar time of sunrise and the hours of a day; the model knows the equinox day only.
const SUNRISE_H: f64 = 6.0;
const DAY_H: f64 = 24.0;
/// The night has cooled the ground enough for fog between these local solar hours, the first on the
/// evening before.
const FOG_FORMS_H: [f64; 2] = [21.0, 28.0];
/// Annual mean temperatures over which nights turn too warm for valley fog.
const FOG_TEMPERATURE_C: [f64; 2] = [10.0, 20.0];
/// Damp (moisture plus the nearness of water) over which fog forms.
const FOG_DAMP: [f64; 2] = [0.5, 0.95];
/// What low ground and water add to the moisture, and the height above the drainage over which low
/// ground stops counting.
const LOW_GROUND_DAMP: f64 = 0.25;
const LOW_GROUND_M: f64 = 30.0;
const WATER_DAMP: f64 = 0.25;
/// Muggy air: the moisture and the temperature over which it turns hazy. A cool coast stays clear.
const HUMID_MOISTURE: [f64; 2] = [0.5, 0.95];
const HUMID_TEMPERATURE_C: [f64; 2] = [21.0, 29.0];
/// Dusty air: the moisture under which and the temperature over which it turns hazy.
const DUSTY_MOISTURE: [f64; 2] = [0.33, 0.2];
const DUSTY_TEMPERATURE_C: [f64; 2] = [14.0, 28.0];
/// Convective clouds: their largest cover, the moisture that gives it and the hours of the day they
/// grow and dissolve over.
const CUMULUS_COVER: f64 = 0.35;
const CUMULUS_MOISTURE: [f64; 2] = [0.25, 0.8];
const CUMULUS_GROWS_H: [f64; 2] = [7.5, 12.0];
const CUMULUS_FADES_H: [f64; 2] = [16.0, 20.0];
/// Stratus of cool wet climates, at any hour.
const STRATUS_COVER: f64 = 0.6;
const STRATUS_MOISTURE: [f64; 2] = [0.55, 1.0];
const STRATUS_TEMPERATURE_C: [f64; 2] = [4.0, 14.0];
/// Clouds banked against windward slopes, whose precipitation exceeds the open sea's 2.1 m.
const WINDWARD_COVER: f64 = 0.8;
const WINDWARD_PRECIPITATION_M: [f64; 2] = [2.2, 2.9];

/// Hermite step from 0 at `from` to 1 at `to`; `from` over `to` steps down.
fn smoothstep(from: f64, to: f64, x: f64) -> f64 {
    let t = ((x - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn step(edges: [f64; 2], x: f64) -> f64 {
    smoothstep(edges[0], edges[1], x)
}

/// `a` to `b` by `t` along a geometric scale.
fn mix_log(a: f64, b: f64, t: f64) -> f64 {
    (a.ln() + (b.ln() - a.ln()) * t).exp()
}

/// How far a night's cooling has fog standing at the local solar hour `h`: rising from the evening
/// to before sunrise, then burning off by `burn_off_h` after it.
fn fog_hours(h: f64, burn_off_h: f64) -> f64 {
    // Hours on the axis from noon to noon, so the night is one interval.
    let h = if h < 0.5 * DAY_H { h + DAY_H } else { h };
    let sunrise = SUNRISE_H + DAY_H;
    step(FOG_FORMS_H, h) * smoothstep(sunrise + burn_off_h, sunrise, h)
}

impl Air {
    /// The air `site` has under `params` (D60). Continuous in every field of the site.
    pub fn at(site: &AirSite, params: &AirParams) -> Self {
        let h = site.solar_time.rem_euclid(1.0) * DAY_H;
        let humid =
            step(HUMID_MOISTURE, site.moisture) * step(HUMID_TEMPERATURE_C, site.temperature_c);
        let dusty =
            step(DUSTY_MOISTURE, site.moisture) * step(DUSTY_TEMPERATURE_C, site.temperature_c);
        let haze = humid.max(dusty);
        let low = (-site.drainage_height_m.max(0.0) / LOW_GROUND_M).exp();
        let damp = site.moisture + LOW_GROUND_DAMP * low + WATER_DAMP * site.water;
        let fog = step(FOG_DAMP, damp)
            * (1.0 - step(FOG_TEMPERATURE_C, site.temperature_c))
            * fog_hours(h, params.fog_burn_off_h);
        let cumulus = CUMULUS_COVER
            * step(CUMULUS_MOISTURE, site.moisture)
            * step(CUMULUS_GROWS_H, h)
            * (1.0 - step(CUMULUS_FADES_H, h));
        let stratus = STRATUS_COVER
            * step(STRATUS_MOISTURE, site.moisture)
            * (1.0 - step(STRATUS_TEMPERATURE_C, site.temperature_c));
        let windward = WINDWARD_COVER * step(WINDWARD_PRECIPITATION_M, site.precipitation_m);
        // Independent layers: the clear share of each multiplies.
        let clear = (1.0 - cumulus) * (1.0 - stratus) * (1.0 - windward);
        let cover = ((1.0 - clear) * params.cloud_amount).clamp(0.0, 1.0);
        Self::assemble(site, params, haze, dusty, fog, cover)
    }

    /// The state `weather` forced at `site` whatever its climate and hour, for screenshots and
    /// tests.
    pub fn forced(weather: Weather, site: &AirSite, params: &AirParams) -> Self {
        let (haze, fog, cover) = match weather {
            Weather::Clear => (0.0, 0.0, 0.0),
            Weather::Haze => (0.5, 0.0, 0.2),
            Weather::Fog => (0.3, 1.0, 0.25),
            Weather::Overcast => (0.25, 0.0, 1.0),
        };
        Self::assemble(site, params, haze, 0.0, fog, cover)
    }

    /// `haze` 0 is clear, 0.5 hazy and 1 dense air; `dusty` the share of it that is dry dust.
    fn assemble(
        site: &AirSite,
        params: &AirParams,
        haze: f64,
        dusty: f64,
        fog: f64,
        cover: f64,
    ) -> Self {
        let visibility_km = if haze < 0.5 {
            mix_log(
                params.clear_visibility_km,
                params.haze_visibility_km,
                2.0 * haze,
            )
        } else {
            mix_log(
                params.haze_visibility_km,
                params.dense_visibility_km,
                2.0 * haze - 1.0,
            )
        };
        let overcast = Self::overcast_of(cover);
        Self {
            visibility_km,
            fog,
            ground_m: site.ground_m,
            fog_base_m: site.ground_m - site.drainage_height_m.max(0.0),
            cloud_cover: cover,
            // The condensation level rises as the air dries.
            cloud_base_m: site.ground_m
                + params.cloud_height_m * (3.0 - 2.0 * site.moisture.clamp(0.0, 1.0)),
            warmth: params.dry_warmth * dusty - params.overcast_coolness * overcast.max(0.5 * fog),
            haze_bias_ev: params.haze_bias_ev * haze * (1.0 - overcast),
        }
    }

    /// How closed the deck of a cloud cover is: 0 while blue sky still lights the ground between
    /// the clouds, 1 under a full deck.
    fn overcast_of(cover: f64) -> f64 {
        smoothstep(0.45, 0.95, cover)
    }

    /// How closed the cloud deck is, 0 to 1.
    pub fn overcast(&self) -> f64 {
        Self::overcast_of(self.cloud_cover)
    }

    /// Exposure bias in stops with the share `day`, 0 to 1, of what the deck and the fog add by
    /// day alone. Their part follows from the cover and the fog drawn, so it never runs ahead of
    /// them while the weather eases.
    pub fn exposure_bias_ev(&self, params: &AirParams, day: f64) -> f64 {
        self.haze_bias_ev
            + day * (params.overcast_bias_ev * self.overcast() + params.fog_bias_ev * self.fog)
    }

    /// Extinction per metre of the aerosols beyond the planet's own at the ground (D60): Koschmieder
    /// of the visibility less that of clear air, 0 in clear air.
    pub fn haze_per_m(&self, params: &AirParams) -> f64 {
        (extinction_per_m(self.visibility_km) - extinction_per_m(params.clear_visibility_km))
            .max(0.0)
    }

    /// Extinction per metre of the valley fog at its bottom. The square of the amount, so fog thins
    /// evenly to the eye as it forms and burns off.
    pub fn fog_density_per_m(&self, params: &AirParams) -> f64 {
        self.fog * self.fog * extinction_per_m(params.fog_visibility_km)
    }

    /// Per channel gains of the white balance, at an unchanged luminance of a grey.
    pub fn white_balance(&self) -> [f64; 3] {
        let gains = [1.0 + self.warmth, 1.0, 1.0 - self.warmth];
        let luminance = 0.2126 * gains[0] + 0.7152 * gains[1] + 0.0722 * gains[2];
        gains.map(|g| g / luminance)
    }

    /// The air `dt_s` seconds of real time later on its way to `target` with time constant
    /// `ease_s` (at once for 0): exponential, so it never overshoots or steps and does not depend on
    /// the frame rate.
    pub fn eased(&self, target: &Self, dt_s: f64, ease_s: f64) -> Self {
        let t = if ease_s > 0.0 {
            1.0 - (-dt_s.max(0.0) / ease_s).exp()
        } else {
            1.0
        };
        let mix = |a: f64, b: f64| a + (b - a) * t;
        Self {
            visibility_km: mix_log(self.visibility_km, target.visibility_km, t),
            fog: mix(self.fog, target.fog),
            ground_m: mix(self.ground_m, target.ground_m),
            fog_base_m: mix(self.fog_base_m, target.fog_base_m),
            cloud_cover: mix(self.cloud_cover, target.cloud_cover),
            cloud_base_m: mix(self.cloud_base_m, target.cloud_base_m),
            warmth: mix(self.warmth, target.warmth),
            haze_bias_ev: mix(self.haze_bias_ev, target.haze_bias_ev),
        }
    }

    /// The nearest named state, for the overlay: fog before cloud before haze.
    pub fn weather(&self, params: &AirParams) -> Weather {
        if self.fog > 0.3 {
            Weather::Fog
        } else if self.cloud_cover > 0.7 {
            Weather::Overcast
        } else if self.visibility_km
            < (params.clear_visibility_km * params.haze_visibility_km).sqrt()
        {
            Weather::Haze
        } else {
            Weather::Clear
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A boreal valley floor beside a river, at sunrise.
    const VALLEY: AirSite = AirSite {
        temperature_c: 6.0,
        moisture: 0.71,
        precipitation_m: 1.1,
        ground_m: 121.0,
        drainage_height_m: 1.0,
        water: 0.8,
        solar_time: 0.25,
    };
    /// The default start: a warm temperate wet coast (seed 1), at its start hour.
    const SPAWN: AirSite = AirSite {
        temperature_c: 20.4,
        moisture: 0.97,
        precipitation_m: 2.13,
        ground_m: 5.0,
        drainage_height_m: 5.0,
        water: 0.5,
        solar_time: 0.3,
    };

    fn at_hour(site: AirSite, hour: f64) -> AirSite {
        AirSite {
            solar_time: hour / 24.0,
            ..site
        }
    }

    #[test]
    fn koschmieder_turns_visibility_into_extinction() {
        assert!((extinction_per_m(40.0) - 9.78e-5).abs() < 1.0e-9);
        assert!((extinction_per_m(1.0) - 3.912e-3).abs() < 1.0e-12);
        assert!(extinction_per_m(0.0).is_finite());
    }

    #[test]
    fn the_start_keeps_the_clear_look() {
        let p = AirParams::default();
        let air = Air::at(&SPAWN, &p);
        assert_eq!(air.weather(&p), Weather::Clear);
        assert!(
            air.haze_per_m(&p) < 0.01 * extinction_per_m(40.0),
            "{air:?}"
        );
        assert!(
            air.fog_density_per_m(&p) < 0.02 * extinction_per_m(40.0),
            "{air:?}"
        );
        assert!(air.cloud_cover < 1.0e-9, "{air:?}");
        assert!(air.warmth.abs() < 1.0e-3 && air.exposure_bias_ev(&p, 1.0).abs() < 0.01);
        // A fair day: some cloud at noon, never a deck.
        let noon = Air::at(&at_hour(SPAWN, 13.0), &p);
        assert!(
            noon.cloud_cover > 0.2 && noon.cloud_cover < 0.45,
            "{noon:?}"
        );
        assert_eq!(noon.overcast(), 0.0);
    }

    #[test]
    fn fog_pools_in_cold_valleys_overnight_and_burns_off() {
        let p = AirParams::default();
        let dawn = Air::at(&VALLEY, &p);
        assert!(dawn.fog > 0.9, "{dawn:?}");
        assert_eq!(dawn.weather(&p), Weather::Fog);
        assert_eq!(dawn.fog_base_m, 120.0);
        let mut last = dawn.fog;
        for quarter in 1..=10 {
            let fog = Air::at(&at_hour(VALLEY, 6.0 + 0.25 * f64::from(quarter)), &p).fog;
            assert!(fog < last, "burning off at {quarter}");
            last = fog;
        }
        assert_eq!(last, 0.0);
        assert_eq!(Air::at(&at_hour(VALLEY, 15.0), &p).fog, 0.0);
        assert!(Air::at(&at_hour(VALLEY, 0.0), &p).fog > 0.1);
        // Neither a warm night, a dry plain nor a dry ridge has it.
        for site in [
            AirSite {
                temperature_c: 26.0,
                ..VALLEY
            },
            AirSite {
                moisture: 0.2,
                water: 0.0,
                ..VALLEY
            },
            AirSite {
                moisture: 0.45,
                water: 0.0,
                drainage_height_m: 300.0,
                ..VALLEY
            },
        ] {
            assert!(Air::at(&site, &p).fog < 1.0e-9, "{site:?}");
        }
        // From the ridge the fog still lies on the valley floor below.
        let ridge = AirSite {
            ground_m: 421.0,
            drainage_height_m: 301.0,
            ..VALLEY
        };
        assert_eq!(Air::at(&ridge, &p).fog_base_m, 120.0);
    }

    #[test]
    fn muggy_and_dusty_air_is_hazy_and_dust_is_warm() {
        let p = AirParams::default();
        let jungle = AirSite {
            temperature_c: 29.0,
            moisture: 0.95,
            ..SPAWN
        };
        assert!((Air::at(&jungle, &p).visibility_km - 4.0).abs() < 1.0e-6);
        let desert = AirSite {
            temperature_c: 29.0,
            moisture: 0.2,
            precipitation_m: 0.2,
            water: 0.0,
            drainage_height_m: 80.0,
            ..SPAWN
        };
        let dust = Air::at(&desert, &p);
        assert!((dust.visibility_km - 4.0).abs() < 1.0e-6, "{dust:?}");
        assert!(dust.warmth > 0.04 && dust.white_balance()[0] > dust.white_balance()[2]);
        let windward = AirSite {
            precipitation_m: 3.0,
            ..SPAWN
        };
        let deck = Air::at(&windward, &p);
        assert!(deck.overcast() > 0.5 && deck.warmth < 0.0, "{deck:?}");
    }

    #[test]
    fn a_grey_keeps_its_luminance_through_the_white_balance() {
        for warmth in [-0.3, -0.05, 0.0, 0.05, 0.3] {
            let air = Air {
                warmth,
                ..Air::at(&SPAWN, &AirParams::default())
            };
            let g = air.white_balance();
            let y = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
            assert!((y - 1.0).abs() < 1.0e-12 && g.iter().all(|x| *x > 0.0));
        }
    }

    #[test]
    fn forced_states_carry_their_names() {
        let p = AirParams::default();
        for weather in Weather::ALL {
            assert_eq!(
                Weather::from_name(&weather.name().to_uppercase()),
                Some(weather)
            );
            assert_eq!(Air::forced(weather, &SPAWN, &p).weather(&p), weather);
        }
        assert_eq!(Weather::from_name("rain"), None);
        let clear = Air::forced(Weather::Clear, &VALLEY, &p);
        assert_eq!(
            (clear.haze_per_m(&p), clear.fog_density_per_m(&p)),
            (0.0, 0.0)
        );
        assert_eq!((clear.cloud_cover, clear.haze_bias_ev), (0.0, 0.0));
        assert_eq!(clear.white_balance(), [1.0; 3]);
    }

    /// The largest change of any output, each as a share of its span.
    fn change(a: &Air, b: &Air) -> f64 {
        [
            (a.visibility_km / b.visibility_km).ln() / 3.0,
            a.fog - b.fog,
            a.cloud_cover - b.cloud_cover,
            (a.cloud_base_m - b.cloud_base_m) / 2000.0,
            (a.warmth - b.warmth) / 0.1,
            (a.haze_bias_ev - b.haze_bias_ev) / 2.0,
        ]
        .into_iter()
        .fold(0.0, |m, x| m.max(x.abs()))
    }

    #[test]
    fn the_air_has_no_step_in_any_input() {
        let p = AirParams::default();
        const N: u32 = 2000;
        for base in [VALLEY, SPAWN] {
            let sweeps: [(&str, &dyn Fn(f64) -> AirSite); 6] = [
                ("time", &|t| AirSite {
                    solar_time: t,
                    ..base
                }),
                ("temperature", &|t| AirSite {
                    temperature_c: -40.0 + 80.0 * t,
                    ..base
                }),
                ("moisture", &|t| AirSite {
                    moisture: t,
                    ..base
                }),
                ("precipitation", &|t| AirSite {
                    precipitation_m: 5.0 * t,
                    ..base
                }),
                ("drainage", &|t| AirSite {
                    drainage_height_m: 500.0 * t,
                    ..base
                }),
                ("water", &|t| AirSite { water: t, ..base }),
            ];
            for (name, site) in sweeps {
                // From the end back to the start for the time, which wraps.
                let mut last = Air::at(&site(0.0), &p);
                for i in 1..=N {
                    let air = Air::at(&site(f64::from(i) / f64::from(N)), &p);
                    assert!(
                        change(&air, &last) < 0.02,
                        "{name} at {i}: {last:?} {air:?}"
                    );
                    last = air;
                }
            }
        }
    }

    #[test]
    fn easing_never_steps_and_ignores_the_frame_rate() {
        let p = AirParams::default();
        let (from, to) = (
            Air::forced(Weather::Clear, &VALLEY, &p),
            Air::forced(Weather::Fog, &VALLEY, &p),
        );
        let run = |frames: u32, dt: f64| {
            let mut air = from;
            for _ in 0..frames {
                let next = air.eased(&to, dt, p.ease_s);
                assert!(change(&next, &air) <= 1.01 * dt / p.ease_s);
                air = next;
            }
            air
        };
        let (fast, slow) = (run(1200, 1.0 / 60.0), run(400, 0.05));
        assert!(change(&fast, &slow) < 1.0e-9);
        assert!((fast.fog - (1.0 - (-1.0f64).exp())).abs() < 1.0e-9);
        assert_eq!(from.eased(&to, 0.0, p.ease_s).fog, 0.0);
        assert_eq!(from.eased(&to, 0.0, 0.0).fog, 1.0);
    }

    /// While a deck closes or opens the picture brightens no further than the deck is drawn, and
    /// at night not at all (D60).
    #[test]
    fn the_bias_keeps_step_with_the_deck_as_the_weather_eases() {
        for overcast_bias_ev in [
            *AirParams::BIAS_RANGE_EV.start(),
            1.4,
            *AirParams::BIAS_RANGE_EV.end(),
        ] {
            let p = AirParams {
                overcast_bias_ev,
                ..AirParams::default()
            };
            let clear = Air::forced(Weather::Clear, &VALLEY, &p);
            let deck = Air::forced(Weather::Overcast, &VALLEY, &p);
            for (from, to) in [(clear, deck), (deck, clear)] {
                let mut air = from;
                for _ in 0..200 {
                    air = air.eased(&to, 0.5, p.ease_s);
                    assert_eq!(air.exposure_bias_ev(&p, 0.0), 0.0);
                    let day = air.exposure_bias_ev(&p, 1.0);
                    assert!((day - overcast_bias_ev * air.overcast()).abs() < 1.0e-9);
                }
            }
        }
    }

    #[test]
    fn the_local_air_ends_below_orbit() {
        let p = AirParams::default();
        assert_eq!(p.local_share(2.0), 1.0);
        assert_eq!(p.local_share(p.fade_m[0]), 1.0);
        assert_eq!(p.local_share(p.fade_m[1]), 0.0);
        assert!((0.4..0.6).contains(&p.local_share(24_000.0)));
    }

    /// Every field at both ends of its range validates and gives finite air in range (rule 11).
    #[test]
    fn both_ends_of_every_range_give_sound_air() {
        let d = AirParams::default();
        let ends = |r: RangeInclusive<f64>| [*r.start(), *r.end()];
        let mut all = Vec::new();
        for i in 0..2 {
            // The visibilities and the fade move together to keep their order.
            all.push(AirParams {
                clear_visibility_km: ends(AirParams::CLEAR_RANGE_KM)[i],
                haze_visibility_km: ends(AirParams::HAZE_RANGE_KM)[i],
                dense_visibility_km: ends(AirParams::DENSE_RANGE_KM)[i],
                ..d
            });
            all.push(AirParams {
                fog_visibility_km: ends(AirParams::FOG_RANGE_KM)[i],
                ..d
            });
            all.push(AirParams {
                fog_height_m: ends(AirParams::FOG_HEIGHT_RANGE_M)[i],
                ..d
            });
            all.push(AirParams {
                fog_burn_off_h: ends(AirParams::FOG_BURN_OFF_RANGE_H)[i],
                ..d
            });
            all.push(AirParams {
                cloud_amount: ends(AirParams::CLOUD_AMOUNT_RANGE)[i],
                ..d
            });
            all.push(AirParams {
                cloud_height_m: ends(AirParams::CLOUD_HEIGHT_RANGE_M)[i],
                ..d
            });
            all.push(AirParams {
                cloud_scale_m: ends(AirParams::CLOUD_SCALE_RANGE_M)[i],
                ..d
            });
            all.push(AirParams {
                cloud_wind_m_s: ends(AirParams::CLOUD_WIND_RANGE_M_S)[i],
                ..d
            });
            all.push(AirParams {
                cloud_shadow: ends(AirParams::SHARE_RANGE)[i],
                ..d
            });
            all.push(AirParams {
                dry_warmth: ends(AirParams::BALANCE_RANGE)[i],
                ..d
            });
            all.push(AirParams {
                overcast_coolness: ends(AirParams::BALANCE_RANGE)[i],
                ..d
            });
            all.push(AirParams {
                overcast_bias_ev: ends(AirParams::BIAS_RANGE_EV)[i],
                ..d
            });
            all.push(AirParams {
                fog_bias_ev: ends(AirParams::BIAS_RANGE_EV)[i],
                ..d
            });
            all.push(AirParams {
                haze_bias_ev: ends(AirParams::BIAS_RANGE_EV)[i],
                ..d
            });
            all.push(AirParams {
                ease_s: ends(AirParams::EASE_RANGE_S)[i],
                ..d
            });
        }
        all.push(AirParams {
            fade_m: [1000.0, 1001.0],
            ..d
        });
        all.push(AirParams {
            fade_m: [199_999.0, 200_000.0],
            ..d
        });
        for p in all {
            p.validate().unwrap_or_else(|e| panic!("{p:?}: {e}"));
            for site in [VALLEY, SPAWN] {
                let mut states = vec![Air::at(&site, &p)];
                states.extend(Weather::ALL.map(|w| Air::forced(w, &site, &p)));
                for air in states {
                    assert!((0.0..=1.0).contains(&air.cloud_cover), "{air:?}");
                    assert!((0.0..=1.0).contains(&air.fog), "{air:?}");
                    assert!(air.visibility_km <= p.clear_visibility_km + 1.0e-6);
                    assert!(air.visibility_km >= p.dense_visibility_km - 1.0e-6);
                    assert!(air.haze_per_m(&p).is_finite() && air.fog_density_per_m(&p) <= 0.08);
                    assert!(air.cloud_base_m > site.ground_m);
                    assert!(air.white_balance().iter().all(|g| *g > 0.0));
                }
            }
        }
    }

    #[test]
    fn values_out_of_range_or_order_are_refused() {
        let d = AirParams::default();
        for bad in [
            AirParams {
                clear_visibility_km: 10.0,
                ..d
            },
            AirParams {
                haze_visibility_km: 60.0,
                ..d
            },
            AirParams {
                dense_visibility_km: 12.0,
                ..d
            },
            AirParams {
                fog_visibility_km: 2.0,
                ..d
            },
            AirParams {
                cloud_shadow: 1.5,
                ..d
            },
            AirParams {
                ease_s: f64::NAN,
                ..d
            },
            AirParams {
                fade_m: [9000.0, 9000.0],
                ..d
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
    }
}
