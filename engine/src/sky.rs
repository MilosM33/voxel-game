//! Sun and moon paths, physically-based atmosphere transmittance, sky lighting
//! and automatic exposure for the day/night cycle.
//!
//! Everything drawn follows the sun's and moon's directions, never the clock
//! hour directly, so a game that sets `sun_dir` by hand gets matching sky,
//! light colour, shade and exposure.

use std::f32::consts::{FRAC_PI_3, PI, TAU};

use glam::Vec3;

/// Earth radius in metres, matching the atmosphere constants in `shader.wgsl`.
const PLANET_RADIUS: f32 = 6_360_000.0;
/// Top of the atmosphere in metres above the planet's centre.
const ATMOSPHERE_RADIUS: f32 = 6_460_000.0;
/// Camera altitude in metres above ground (treated as near ground regardless of voxel height).
const VIEW_ALTITUDE: f32 = 200.0;

const RAYLEIGH_SCALE: f32 = 8_000.0;
const MIE_SCALE: f32 = 1_200.0;
const RAYLEIGH_SCATTER: Vec3 = Vec3::new(5.802e-6, 13.558e-6, 33.1e-6);
const MIE_EXTINCTION: Vec3 = Vec3::splat(5.800e-6);
const OZONE_ABSORB: Vec3 = Vec3::new(0.650e-6, 1.881e-6, 0.085e-6);

/// Solar illuminance above the atmosphere (HDR linear units).
const SUN_INTENSITY: f32 = 22.0;
/// Moonlight illuminance at zenith (HDR linear units, paired with night auto-exposure).
const MOON_INTENSITY: f32 = 0.28;
/// Subtle cool tint of moonlight.
const MOON_TINT: Vec3 = Vec3::new(0.60, 0.76, 1.0);

/// Sun arc tilt from the horizon at noon (60 degrees).
const SUN_TILT: f32 = FRAC_PI_3;
/// Moon arc tilt from the horizon (52 degrees), slightly different from the sun.
const MOON_TILT: f32 = 52.0 * PI / 180.0;
/// Small phase offset so the moon is not strictly antipodal to the sun.
const MOON_OFFSET: f32 = 0.18;

/// Computes unit directions towards the sun and moon for `hours` in 0..24.
///
/// Sunrise (y = 0) is at 6:00 in -X, noon is at 12:00 peaking at 60° tilted
/// towards +Z, sunset (y = 0) is at 18:00 in +X, and midnight is at 0:00.
/// Late-afternoon sun therefore comes from +X/+Z, raking through the Wreck Yard barn.
pub fn sun_and_moon_dirs(hours: f32) -> (Vec3, Vec3) {
    let h = hours.rem_euclid(24.0);
    let angle = (h - 6.0) / 24.0 * TAU;
    let (sa, ca) = angle.sin_cos();
    let (st, ct) = SUN_TILT.sin_cos();
    let sun = Vec3::new(-ca, sa * st, sa * ct).normalize();

    let moon_angle = angle + PI + MOON_OFFSET;
    let (ma, mca) = moon_angle.sin_cos();
    let (mt, mct) = MOON_TILT.sin_cos();
    let moon = Vec3::new(-mca, ma * mt, -ma * mct).normalize();

    (sun, moon)
}

/// Ray-sphere intersection distance for a ray starting at `origin` in unit direction `dir`
/// against a sphere of `radius` centred at the origin. Returns the furthest positive hit.
fn ray_sphere_exit(origin: Vec3, dir: Vec3, radius: f32) -> f32 {
    let b = origin.dot(dir);
    let c = origin.dot(origin) - radius * radius;
    let disc = (b * b - c).max(0.0);
    -b + disc.sqrt()
}

/// Fraction of sunlight surviving through the atmosphere along unit direction `dir`
/// from `VIEW_ALTITUDE` to space.
pub fn atmosphere_transmittance(dir: Vec3) -> Vec3 {
    if dir.y < -0.05 {
        return Vec3::ZERO;
    }
    let origin = Vec3::new(0.0, PLANET_RADIUS + VIEW_ALTITUDE, 0.0);
    let dist = ray_sphere_exit(origin, dir, ATMOSPHERE_RADIUS);
    const STEPS: usize = 16;
    let step = dist / STEPS as f32;
    let mut od_r = 0.0f32;
    let mut od_m = 0.0f32;
    let mut od_o = 0.0f32;
    for i in 0..STEPS {
        let t = (i as f32 + 0.5) * step;
        let alt = ((origin + dir * t).length() - PLANET_RADIUS).max(0.0);
        od_r += (-alt / RAYLEIGH_SCALE).exp() * step;
        od_m += (-alt / MIE_SCALE).exp() * step;
        od_o += (1.0 - (alt - 25_000.0).abs() / 15_000.0).max(0.0) * step;
    }
    let tau = RAYLEIGH_SCATTER * od_r + MIE_EXTINCTION * od_m + OZONE_ABSORB * od_o;
    Vec3::new((-tau.x).exp(), (-tau.y).exp(), (-tau.z).exp())
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Derived lighting state for one frame, computed solely from `sun_dir`, `moon_dir`
/// and `user_exposure`.
#[derive(Clone, Copy, Debug)]
pub struct Lighting {
    /// Unit direction towards whichever light casts shadows and beams right now.
    pub light_dir: Vec3,
    /// Direction used for the shadow map camera (clamped slightly above horizon).
    pub shadow_dir: Vec3,
    /// Direct light colour and intensity in linear HDR.
    pub light_color: Vec3,
    /// Sky fill light from overhead (linear HDR).
    pub ambient_sky: Vec3,
    /// Bounced fill light from the ground (linear HDR).
    pub ambient_ground: Vec3,
    /// Sun transmittance to ground, used for the sun disc and Mie glow.
    pub sun_transmittance: Vec3,
    /// Final exposure multiplier (automatic * user).
    pub exposure: f32,
    /// 0 in full day, 1 at deep night; controls stars and night sky floor.
    pub night_factor: f32,
}

impl Lighting {
    pub fn compute(sun_dir: Vec3, moon_dir: Vec3, user_exposure: f32) -> Self {
        let sun = sun_dir.try_normalize().unwrap_or(Vec3::Y);
        let moon = moon_dir.try_normalize().unwrap_or(-sun);

        let sun_trans = atmosphere_transmittance(sun);
        let sun_fade = smoothstep(0.0, 0.06, sun.y);
        let moon_fade = smoothstep(0.0, -0.06, sun.y) * smoothstep(0.0, 0.08, moon.y);

        let (light_dir, light_color) = if sun.y > 0.0 {
            (sun, sun_trans * SUN_INTENSITY * sun_fade)
        } else {
            (moon, MOON_TINT * MOON_INTENSITY * moon_fade)
        };

        // Keep the shadow projection above the horizon so the ortho box stays well-conditioned.
        let shadow_dir = if light_dir.y < 0.08 {
            Vec3::new(light_dir.x, 0.08, light_dir.z).normalize()
        } else {
            light_dir
        };

        // Day/twilight/night blend driven purely by sun height.
        let day = smoothstep(-0.04, 0.28, sun.y);
        let twilight = smoothstep(-0.14, 0.02, sun.y) * (1.0 - smoothstep(0.02, 0.25, sun.y));
        let night_factor = 1.0 - smoothstep(-0.12, 0.03, sun.y);

        // Sky hemisphere fill in linear HDR.
        let day_sky = Vec3::new(1.35, 2.05, 3.60) * (0.35 + 0.65 * smoothstep(0.0, 0.65, sun.y));
        let twilight_sky = Vec3::new(1.45, 0.78, 0.62) * twilight;
        let night_sky = Vec3::new(0.045, 0.075, 0.16) * (0.45 + 0.55 * moon_fade);
        let ambient_sky = day_sky * day + twilight_sky + night_sky * (1.0 - day * 0.85);

        let day_ground = Vec3::new(0.85, 0.90, 0.75) * (0.25 + 0.75 * smoothstep(0.0, 0.6, sun.y));
        let twilight_ground = Vec3::new(0.70, 0.36, 0.22) * twilight;
        let night_ground = Vec3::new(0.020, 0.030, 0.060) * (0.45 + 0.55 * moon_fade);
        let ambient_ground = day_ground * day + twilight_ground + night_ground * (1.0 - day * 0.85);

        // Smooth auto-exposure: pull bright noon down, lift midnight into a readable film night.
        // Interpolate in log space so perceived brightness shifts evenly through dusk.
        let noon_exp = 0.14f32;
        let sunset_exp = 0.34f32;
        let night_exp = 1.25f32;
        let auto_exp = if sun.y >= 0.0 {
            let t = smoothstep(0.0, 0.45, sun.y);
            (sunset_exp.ln() * (1.0 - t) + noon_exp.ln() * t).exp()
        } else {
            let t = smoothstep(0.0, -0.16, sun.y);
            (sunset_exp.ln() * (1.0 - t) + night_exp.ln() * t).exp()
        };

        Self {
            light_dir,
            shadow_dir,
            light_color,
            ambient_sky,
            ambient_ground,
            sun_transmittance: sun_trans,
            exposure: auto_exp * user_exposure.max(0.01),
            night_factor,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sun_and_moon_positions_match_hours() {
        let (sun_noon, moon_noon) = sun_and_moon_dirs(12.0);
        assert!(sun_noon.y > 0.85, "sun should be high at noon: {sun_noon}");
        assert!(moon_noon.y < -0.5, "moon should be below horizon at noon: {moon_noon}");

        let (sun_rise, _) = sun_and_moon_dirs(6.0);
        assert!(sun_rise.y.abs() < 1e-5, "sun on horizon at 6:00: {sun_rise}");

        let (sun_set, _) = sun_and_moon_dirs(18.0);
        assert!(sun_set.y.abs() < 1e-5, "sun on horizon at 18:00: {sun_set}");
        assert!(sun_set.x > 0.99, "sun sets in +X for Wreck Yard barn: {sun_set}");

        let (sun_mid, moon_mid) = sun_and_moon_dirs(0.0);
        assert!(sun_mid.y < -0.85, "sun below horizon at midnight: {sun_mid}");
        assert!(moon_mid.y > 0.65, "moon high at midnight: {moon_mid}");

        // Wrapping at 24 hours.
        let (a, ma) = sun_and_moon_dirs(27.5);
        let (b, mb) = sun_and_moon_dirs(3.5);
        assert!(a.distance(b) < 1e-5 && ma.distance(mb) < 1e-5);
        let (c, _) = sun_and_moon_dirs(-6.0);
        let (d, _) = sun_and_moon_dirs(18.0);
        assert!(c.distance(d) < 1e-5);
    }

    #[test]
    fn transmittance_reddens_near_horizon() {
        let high = atmosphere_transmittance(Vec3::new(0.0, 0.85, 0.5).normalize());
        let low = atmosphere_transmittance(Vec3::new(0.99, 0.05, 0.0).normalize());
        assert!(high.x > 0.7 && high.z > 0.5, "noon transmittance {high}");
        assert!(low.x > low.z * 2.5, "sunset should be strongly reddened: {low}");
    }

    #[test]
    fn handover_at_horizon_has_zero_direct_light() {
        let (sun, moon) = sun_and_moon_dirs(18.0);
        let l = Lighting::compute(sun, moon, 1.0);
        assert!(l.light_color.length() < 1e-4, "direct light should be near zero at handover: {:?}", l.light_color);
    }
}
