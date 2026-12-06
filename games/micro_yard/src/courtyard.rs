//! Builds the Micro Yard countryside.
//!
//! The worked farm — road, tractor, wheat, birches, fence, farmhouse, and the
//! outer fields — is the same 4096-wide yard as before. Around it, the authored
//! hills and woods stay as they were. Past that square the same country is
//! generated: rolling hills, lanes, wheat, birch and pine, and farmhouses.
//!
//! Ground is 256 × 16 × 256 chunks = 8192 × 512 × 8192 voxels.

use std::sync::OnceLock;

use voxel_engine::{IVec3, Vec3, Voxel, World};

use crate::country;
use crate::palette::*;

/// World size in 32^3 chunks: 8192 x 512 x 8192 voxels.
pub const WORLD_CHUNKS: IVec3 = IVec3::new(256, 16, 256);
pub const BASE_FLOOR: i32 = 24;

/// Side of the world in voxels.
pub const WORLD_SIZE: i32 = country::AUTHORED + 2 * country::BAND;
/// The worked yard, kept as it was.
pub const YARD: i32 = 4096;
/// New country on each side of the yard. A multiple of the chunk size, so the
/// farm still starts on a chunk boundary.
pub const MARGIN: i32 = (WORLD_SIZE - YARD) / 2;
/// Where the worked yard sits inside the authored countryside. The generated
/// band is outside that countryside, so this offset does not move the farm
/// relative to the hills.
const YARD_IN_COUNTRY: i32 = (country::AUTHORED - YARD) / 2;

/// Opening of the yard, inside yard-local coordinates. Terrain there is unchanged.
const HERO: i32 = 1280;

fn to_yard(x: i32, z: i32) -> (i32, i32) {
    (x - MARGIN, z - MARGIN)
}

struct Plot {
    x: i32,
    z: i32,
    w: i32,
    d: i32,
}

struct Rect {
    x0: i32,
    x1: i32,
    z0: i32,
    z1: i32,
}

/// Gently curving two-track. `along_z` runs north–south (center is an x);
/// otherwise the track runs east–west (center is a z).
struct Track {
    along_z: bool,
    base: f32,
    amp: f32,
    freq: f32,
    phase: f32,
    t0: i32,
    t1: i32,
}

const TRACKS: &[Track] = &[
    // Original lane, carried the full length of the enlarged map.
    Track {
        along_z: true,
        base: 415.0,
        amp: 18.0,
        freq: 0.0065,
        phase: 0.0,
        t0: -1300,
        t1: 5300,
    },
    // East–west lane through the new fields.
    Track {
        along_z: false,
        base: 1860.0,
        amp: 22.0,
        freq: 0.0042,
        phase: 0.6,
        t0: -1100,
        t1: 5200,
    },
    // Second north–south lane on the east side.
    Track {
        along_z: true,
        base: 2620.0,
        amp: 26.0,
        freq: 0.0036,
        phase: 1.1,
        t0: -1200,
        t1: 5100,
    },
    // Southern lane.
    Track {
        along_z: false,
        base: 3180.0,
        amp: 16.0,
        freq: 0.0055,
        phase: 0.3,
        t0: -1100,
        t1: 5100,
    },
];

/// Half-timbered farmhouses. The first is the original west farmstead.
const HOUSES: &[Plot] = &[
    Plot {
        x: 72,
        z: 410,
        w: 170,
        d: 140,
    },
    Plot {
        x: 1280,
        z: 700,
        w: 170,
        d: 140,
    },
    Plot {
        x: 1100,
        z: 1980,
        w: 170,
        d: 140,
    },
    // On the flat pasture. The fence breaks around it; x=72 is the west ridge,
    // and a level pad there cuts through the eight-voxel crust.
    Plot {
        x: 160,
        z: 2200,
        w: 170,
        d: 140,
    },
    Plot {
        x: 1400,
        z: 3360,
        w: 170,
        d: 140,
    },
    Plot {
        x: 3000,
        z: 1980,
        w: 170,
        d: 140,
    },
    Plot {
        x: 3680,
        z: 1200,
        w: 170,
        d: 140,
    },
];

const FIELDS: &[Rect] = &[
    // Hero wheat, west edge still meets the scythe and the tractor.
    Rect {
        x0: 636,
        x1: 1244,
        z0: 280,
        z1: 1220,
    },
    Rect {
        x0: 1500,
        x1: 2400,
        z0: 360,
        z1: 1600,
    },
    Rect {
        x0: 700,
        x1: 2400,
        z0: 2160,
        z1: 3000,
    },
    Rect {
        x0: 2900,
        x1: 3520,
        z0: 400,
        z1: 1650,
    },
    Rect {
        x0: 2900,
        x1: 3600,
        z0: 2200,
        z1: 3000,
    },
    Rect {
        x0: 1900,
        x1: 3400,
        z0: 3620,
        z1: 3780,
    },
];

/// North–south rail fences: (x, z0, z1), broken where a lane crosses.
const FENCES_NS: &[(i32, i32, i32)] = &[
    // Broken around the farmhouse at (160, 2200). Its roof reaches z 2188..2352.
    (285, 220, 2152),
    (285, 2400, 3080),
    (285, 3320, 3900),
    (2490, 400, 1680),
    (2490, 2020, 3000),
    // Stops north of the south wheat strip (z starts at 3620).
    (2490, 3360, 3528),
];

/// East–west rail fences: (z, x0, x1).
const FENCES_EW: &[(i32, i32, i32)] = &[
    (1720, 500, 2420),
    (1720, 2800, 3800),
    (3040, 600, 2420),
    (3040, 2800, 3600),
];

/// Ground height at world `(x, z)`.
///
/// Inside the worked yard this is the old height field, including the flat
/// pad under the tractor and the wheat. Outside it, the yard's edge height
/// eases into the surrounding hills.
#[inline]
pub fn terrain_y(x: i32, z: i32) -> i32 {
    if let Some((ax, az)) = generated_pad(x, z) {
        return unflattened(ax, az);
    }
    unflattened(x, z)
}

/// Ground height before a generated house pad is levelled.
fn unflattened(x: i32, z: i32) -> i32 {
    let (lx, lz) = to_yard(x, z);
    // Level the pad under each new farmhouse; the original house keeps the old ground.
    let (sx, sz) = plot_anchor(lx, lz).unwrap_or((lx, lz));
    BASE_FLOOR + relief(sx, sz).round().max(0.0) as i32
}

/// Yard-local height. `x` and `z` may fall outside the yard; the blend then
/// hands over to the hills.
fn relief(x: i32, z: i32) -> f32 {
    let farm = farm_relief(x.clamp(0, YARD - 1), z.clamp(0, YARD - 1));
    let out = past_yard(x).max(past_yard(z));
    if out <= 0.0 {
        return farm;
    }
    let t = smoothstep(out / 420.0);
    let cx = x + YARD_IN_COUNTRY;
    let cz = z + YARD_IN_COUNTRY;
    farm * (1.0 - t) + blended_country(cx, cz) * t
}

/// Authored hills inside the old map, then the same rolls continued past it.
fn blended_country(cx: i32, cz: i32) -> f32 {
    let out = country::past_authored(cx).max(country::past_authored(cz));
    if out == 0 {
        return wild_relief(cx as f32, cz as f32);
    }
    let edge = wild_relief(
        cx.clamp(0, country::AUTHORED - 1) as f32,
        cz.clamp(0, country::AUTHORED - 1) as f32,
    );
    let far = beyond_relief(cx as f32, cz as f32);
    let t = smoothstep(out as f32 / 520.0);
    edge * (1.0 - t) + far * t
}

fn past_yard(v: i32) -> f32 {
    if v < 0 {
        (-v) as f32
    } else if v >= YARD {
        (v - (YARD - 1)) as f32
    } else {
        0.0
    }
}

/// Hills around the farm: long rolls, a ridge to the north, a rise to the
/// south-east, and higher ground at the map's rim. `x` and `z` are world voxels.
fn wild_relief(x: f32, z: f32) -> f32 {
    let span = country::AUTHORED as f32;
    let roll = 34.0 * (x * 0.00105).sin() * (z * 0.00097).cos()
        + 24.0 * (x * 0.00215 + 0.6).cos() * (z * 0.0019).sin()
        + 14.0 * (x * 0.0044 + 1.2).sin() * (z * 0.0038).cos();
    let nx = (x / span).clamp(0.0, 1.0);
    let nz = (z / span).clamp(0.0, 1.0);
    let edge = nx.min(1.0 - nx).min(nz.min(1.0 - nz));
    let rim = (1.0 - (edge * 4.2).clamp(0.0, 1.0)).powi(2)
        * (70.0 + 18.0 * (x * 0.0027).sin() + 12.0 * (z * 0.0022).cos());
    // Forested ridge north of the farm. Taller than the player, so the rise
    // reads as a hill from the saddle rather than a swell underfoot.
    let across = (z - 820.0) / 520.0;
    let along = ((x - 3600.0) / 1800.0).clamp(-1.2, 1.2);
    let north = 130.0 * (1.0 - across * across).max(0.0) * (0.7 + 0.3 * along.cos());
    let dx = (x - 6200.0) / 860.0;
    let dz = (z - 6100.0) / 860.0;
    let southeast = 145.0 * (1.0 - dx * dx - dz * dz).max(0.0);
    (8.0 + roll + rim + north + southeast).max(0.0)
}

/// Hills past the authored map. The long rolls are the ones under the woods
/// already there; the domes are the same shape as the south-east hill.
fn beyond_relief(x: f32, z: f32) -> f32 {
    let roll = 34.0 * (x * 0.00105).sin() * (z * 0.00097).cos()
        + 24.0 * (x * 0.00215 + 0.6).cos() * (z * 0.0019).sin()
        + 14.0 * (x * 0.0044 + 1.2).sin() * (z * 0.0038).cos();
    let hills = dome(x, z, -250.0, 2400.0, 420.0, 88.0)
        + dome(x, z, country::AUTHORED as f32 + 250.0, 4600.0, 440.0, 96.0)
        + dome(x, z, 2800.0, -250.0, 400.0, 80.0)
        + dome(x, z, 5200.0, country::AUTHORED as f32 + 250.0, 430.0, 92.0);
    (8.0 + roll + hills).max(0.0)
}

fn dome(x: f32, z: f32, cx: f32, cz: f32, radius: f32, height: f32) -> f32 {
    let dx = (x - cx) / radius;
    let dz = (z - cz) / radius;
    height * (1.0 - dx * dx - dz * dz).max(0.0)
}

fn farm_relief(x: i32, z: i32) -> f32 {
    let xf = x as f32;
    let zf = z as f32;
    // Flat in the main foreground road, tractor & wheat zone; gently rising hills in the north & far edges.
    let north = ((290.0 - zf) / 290.0).clamp(0.0, 1.0);
    let west = ((210.0 - xf) / 210.0).clamp(0.0, 1.0);
    let hill_n =
        north * north * (46.0 + 18.0 * (xf * 0.008).sin() + 10.0 * (xf * 0.019 + 1.1).cos());
    let hill_w = west * west * (24.0 + 10.0 * (zf * 0.009).cos());
    let undul = if z < 360 || x < 230 {
        3.0 * (xf * 0.015).sin() * (zf * 0.015).cos()
    } else {
        0.0
    };

    // Same kind of ridges along the new north, east and south rims.
    // The extra north ridge and the pasture roll ease in past the old yard,
    // so the ground does not step at x = 1280 or z = 1280.
    let blend = 520.0;
    let into_east = smoothstep((xf - HERO as f32) / blend);
    let into_south = smoothstep((zf - HERO as f32) / blend);
    let n = ((460.0 - zf) / 460.0).clamp(0.0, 1.0);
    let hill_far_n =
        n * n * (44.0 + 16.0 * (xf * 0.006).cos() + 8.0 * (xf * 0.013 + 0.4).sin()) * into_east;
    let east = ((xf - 3320.0) / 780.0).clamp(0.0, 1.0);
    let south = ((zf - 3480.0) / 620.0).clamp(0.0, 1.0);
    let hill_e = east * east * (40.0 + 14.0 * (zf * 0.0052).sin() + 8.0 * (zf * 0.011).cos());
    let hill_s = south * south * (34.0 + 12.0 * (xf * 0.0046).cos());
    let roll = into_east.max(into_south)
        * (4.5 * (xf * 0.0033).sin() * (zf * 0.0029).cos()
            + 2.5 * (xf * 0.0077 + 0.8).cos() * (zf * 0.0068).sin());

    hill_n + hill_w + undul + hill_far_n + hill_e + hill_s + roll
}

/// Flattened ground under a new farmhouse, if `(x, z)` lies on its pad.
fn plot_anchor(x: i32, z: i32) -> Option<(i32, i32)> {
    HOUSES
        .iter()
        .skip(1)
        .find(|h| x >= h.x - 8 && x < h.x + h.w + 8 && z >= h.z - 8 && z < h.z + h.d + 8)
        .map(|h| (h.x + h.w / 2, h.z + h.d / 2))
}

fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance to the nearest lane, plus whether this cell is a rut or the grassy center strip.
/// A rut reports the offset of its own lane, so a crossing does not shade it with the other road.
fn road_at(x: i32, z: i32) -> (f32, bool, bool) {
    let cx = x - country::BAND;
    let cz = z - country::BAND;
    if !country::in_authored(cx, cz) {
        return country::road(cx, cz);
    }
    authored_road(x, z)
}

fn authored_road(x: i32, z: i32) -> (f32, bool, bool) {
    let (x, z) = to_yard(x, z);
    let wob = (hsh(x / 6, 0, z / 6, 1) - 0.5) * 8.0;
    let mut cross: f32 = 10_000.0;
    let mut best = f32::MAX;
    let mut rut_cross: f32 = 10_000.0;
    let mut best_rut = f32::MAX;
    let mut rut = false;
    let mut center = false;
    for t in TRACKS {
        let (along, perp) = if t.along_z {
            (z, x as f32)
        } else {
            (x, z as f32)
        };
        if along <= t.t0 || along >= t.t1 {
            continue;
        }
        let signed = perp - (t.base + t.amp * (along as f32 * t.freq + t.phase).sin());
        let abs = signed.abs();
        let this_rut =
            (signed + 48.0).abs() + wob * 0.45 < 16.0 || (signed - 48.0).abs() + wob * 0.45 < 16.0;
        if this_rut && abs < best_rut {
            best_rut = abs;
            rut_cross = signed;
            rut = true;
        }
        if abs < 34.0 {
            center = true;
        }
        if abs < best {
            best = abs;
            cross = signed;
        }
    }
    if rut {
        cross = rut_cross;
    }
    (cross, rut, center)
}

fn in_field(x: i32, z: i32) -> bool {
    if country::is_wheat(x, z) {
        return true;
    }
    let (x, z) = to_yard(x, z);
    FIELDS
        .iter()
        .any(|f| x >= f.x0 && x < f.x1 && z >= f.z0 && z < f.z1)
}

fn near_field(x: i32, z: i32, pad: i32) -> bool {
    let (x, z) = to_yard(x, z);
    FIELDS
        .iter()
        .any(|f| x >= f.x0 - pad && x < f.x1 + pad && z >= f.z0 - pad && z < f.z1 + pad)
}

fn near_house(x: i32, z: i32, pad: i32) -> bool {
    if pads()
        .iter()
        .any(|h| x >= h.x - pad && x < h.x + h.w + pad && z >= h.z - pad && z < h.z + h.d + pad)
    {
        return true;
    }
    let (x, z) = to_yard(x, z);
    HOUSES
        .iter()
        .any(|h| x >= h.x - pad && x < h.x + h.w + pad && z >= h.z - pad && z < h.z + h.d + pad)
}

/// Player spawn on the grassy verge looking directly at the sculpted red tractor,
/// birch tree, dirt tracks, wildflowers, and golden wheat field.
pub fn player_start() -> Vec3 {
    let x = 510 + MARGIN;
    let z = 925 + MARGIN;
    let y = terrain_y(x, z) as f32;
    Vec3::new(x as f32, y + 52.01, z as f32)
}

/// Where the drivable tractor starts (ground contact centre), facing south (+Z, yaw = PI).
pub fn tractor_start() -> Vec3 {
    let x = 560 + MARGIN;
    let z = 725 + MARGIN;
    Vec3::new(x as f32, terrain_y(x, z) as f32, z as f32)
}

#[inline]
fn hsh(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut n = (x.wrapping_mul(374761393) as u32)
        ^ (y.wrapping_mul(668265263) as u32)
        ^ (z.wrapping_mul(2147483647) as u32)
        ^ seed.wrapping_mul(1274126177);
    n = (n ^ (n >> 13)).wrapping_mul(1274126177);
    ((n ^ (n >> 16)) & 0x00ff_ffff) as f32 / 16_777_216.0
}

#[inline]
fn pick(cols: &[Voxel], v: f32) -> Voxel {
    cols[((v * cols.len() as f32) as usize).min(cols.len() - 1)]
}

fn fill_box(world: &mut World, x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32, v: Voxel) {
    for y in y0..y1 {
        for z in z0..z1 {
            for x in x0..x1 {
                world.set(IVec3::new(x, y, z), v);
            }
        }
    }
}

fn paint_box(
    world: &mut World,
    x0: i32,
    x1: i32,
    y0: i32,
    y1: i32,
    z0: i32,
    z1: i32,
    mut f: impl FnMut(i32, i32, i32) -> Option<Voxel>,
) {
    for y in y0..y1 {
        for z in z0..z1 {
            for x in x0..x1 {
                if let Some(v) = f(x, y, z) {
                    world.set(IVec3::new(x, y, z), v);
                }
            }
        }
    }
}

fn fill_capsule(world: &mut World, a: Vec3, b: Vec3, r: f32, cols: &[Voxel], seed: u32) {
    let ab = b - a;
    let l2 = ab.length_squared().max(1e-4);
    let r2 = r * r;
    let min = a.min(b) - Vec3::splat(r + 1.0);
    let max = a.max(b) + Vec3::splat(r + 1.0);
    for y in (min.y.floor() as i32)..=(max.y.ceil() as i32) {
        for z in (min.z.floor() as i32)..=(max.z.ceil() as i32) {
            for x in (min.x.floor() as i32)..=(max.x.ceil() as i32) {
                let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5);
                let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
                if (p - (a + ab * t)).length_squared() <= r2 {
                    world.set(
                        IVec3::new(x, y, z),
                        pick(cols, hsh(x / 2, y / 2, z / 2, seed)),
                    );
                }
            }
        }
    }
}

fn build_terrain(world: &mut World) {
    let s = world.size();
    let grasses = [GRASS1, GRASS2, GRASS3, GRASS4, GRASS5, MOSS1, MOSS2];
    let muds = [MUD1, MUD2, DIRT1, DIRT2, DIRT3, SAND1];

    for z in 0..s.z {
        for x in 0..s.x {
            let top = terrain_y(x, z);
            // Solid thin crust (skips allocating unseen deep underground chunks under hills!)
            let crust_lo = (top - 8).max(0);
            for y in crust_lo..(top - 2) {
                world.set(IVec3::new(x, y, z), if y < 14 { BEDROCK } else { DIRT2 });
            }

            let (dx_road, in_rut, in_road_center) = road_at(x, z);

            if in_rut {
                // Recessed muddy tire track with pebbles, dark mud & sandy edges
                let n = hsh(x / 2, 0, z / 2, 2);
                let edge = ((dx_road.abs() - 48.0).abs()) > 10.0;
                let v = if hsh(x, 0, z, 3) < 0.045 {
                    pick(&[PEBBLE1, PEBBLE2], n)
                } else if edge {
                    pick(&[DIRT1, DIRT3, SAND1, DIRT2], n)
                } else {
                    pick(&muds, n)
                };
                world.set(IVec3::new(x, top - 2, z), v);
                // Only occasional dirt clods on top-1 so the rut is visibly recessed by 1-2 voxels
                if edge || hsh(x, 1, z, 4) < 0.22 {
                    world.set(IVec3::new(x, top - 1, z), v);
                }
            } else {
                // Rich multi-tone grass ground
                let g_base = pick(&grasses, hsh(x / 4, 0, z / 4, 5));
                let g_fine = pick(&grasses, hsh(x, 0, z, 6));
                let v = if hsh(x, 2, z, 7) < 0.45 {
                    g_fine
                } else {
                    g_base
                };
                world.set(IVec3::new(x, top - 2, z), DIRT1);
                world.set(IVec3::new(x, top - 1, z), v);

                // Grass tufts & wildflowers (skip under tractor footprint, cottage footprints and wheat).
                // The north strip of the worked yard stays clear, as before; the new country does not.
                let (lx, lz) = to_yard(x, z);
                let near_tractor = (490..=635).contains(&lx) && (620..=820).contains(&lz);
                let near_spawn = (lx - 510).abs() <= 24 && (lz - 925).abs() <= 24;
                let yard_north = (0..=220).contains(&lz) && (0..YARD).contains(&lx);
                if !near_tractor
                    && !near_spawn
                    && !in_field(x, z)
                    && !near_house(x, z, 6)
                    && !yard_north
                {
                    let is_verge =
                        dx_road > 60.0 && dx_road < 215.0 || dx_road < -62.0 && dx_road > -130.0;
                    let tuft_chance = if in_road_center {
                        0.26
                    } else if is_verge {
                        0.32
                    } else {
                        0.12
                    };
                    if (x % 2 == 0) && (z % 2 == 0) && hsh(x, 3, z, 8) < tuft_chance {
                        let h = 2 + (hsh(x, 4, z, 9) * if is_verge { 9.0 } else { 6.0 }) as i32;
                        // Consistent per-blade color lets greedy meshing merge the whole blade into 4 quads
                        let gc = pick(&[GRASS1, GRASS2, GRASS3, GRASS4, GRASS5], hsh(x, 4, z, 10));
                        for dy in 0..h {
                            world.set(IVec3::new(x, top + dy, z), gc);
                        }
                        // Poppies, blue cornflowers, dandelions & daisies on the verges & road strip!
                        let fl_r = hsh(x, 5, z, 11);
                        let fl_prob = if is_verge {
                            0.14
                        } else if in_road_center {
                            0.045
                        } else {
                            0.012
                        };
                        if fl_r < fl_prob {
                            let col = if fl_r < fl_prob * 0.48 {
                                pick(&[POPPY1, POPPY2], hsh(x, 6, z, 12))
                            } else if fl_r < fl_prob * 0.78 {
                                pick(&[CORNFLOWER1, CORNFLOWER2], hsh(x, 6, z, 13))
                            } else if fl_r < fl_prob * 0.90 {
                                DANDELION
                            } else {
                                DAISY
                            };
                            world.set(IVec3::new(x, top + h, z), col);
                            world.set(IVec3::new(x + 1, top + h, z), col);
                            world.set(IVec3::new(x, top + h, z + 1), col);
                            if h > 5 {
                                world.set(IVec3::new(x, top + h + 1, z), col);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Detailed botanical wheat field: each strand is topologically independent (spaced so
/// neighbors don't touch) with a slender stem, arching flag leaves, and a braided/tapered
/// drooping golden wheat ear — so every individual strand can be cut and toppled on its own.
fn build_wheat_field(world: &mut World, x0: i32, x1: i32, z0: i32, z1: i32) {
    for z in (z0..z1).step_by(6) {
        for x in (x0..x1).step_by(6) {
            let jx = (hsh(x, 0, z, 20) * 2.0) as i32;
            let jz = (hsh(x, 1, z, 21) * 2.0) as i32;
            let sx = x + jx;
            let sz = z + jz;
            if sx >= x1 - 4 || sz >= z1 - 4 {
                continue;
            }
            let (cross, rut, _) = road_at(sx, sz);
            if rut || cross.abs() < 150.0 || near_house(sx, sz, 18) {
                continue;
            }
            let edge_dist = sx - x0;
            if edge_dist < 14 && hsh(sx, 2, sz, 22) > (edge_dist as f32 / 14.0) {
                continue;
            }
            if hsh(sx, 3, sz, 23) > 0.88 {
                continue;
            }
            let base = terrain_y(sx, sz);
            // Tall, chest-to-shoulder high wheat strands (56..86 voxels)
            let h = 56 + (hsh(sx, 4, sz, 24) * 30.0) as i32;
            let dir_x = if hsh(sx, 5, sz, 25) < 0.5 { 1 } else { -1 };
            let dir_z = if hsh(sx, 6, sz, 26) < 0.5 { 1 } else { -1 };

            let stem_col = pick(&[WHEAT_STEM1, WHEAT_STEM2, WHEAT_DARK], hsh(sx, 7, sz, 27));
            let leaf_col = pick(&[WHEAT_STEM2, WHEAT_LEAF, WHEAT_STEM1], hsh(sx, 8, sz, 28));
            let ear_a = pick(&[WHEAT_GOLD1, WHEAT_GOLD2], hsh(sx, 9, sz, 29));
            let ear_b = pick(&[WHEAT_GOLD3, WHEAT_GOLD1], hsh(sx, 10, sz, 30));

            // 1. Slender 1-cube stem (6-connected with a gentle arch at upper third)
            let bend_y = h - 24;
            for dy in 0..=bend_y {
                world.set(IVec3::new(sx, base + dy, sz), stem_col);
            }
            // Two delicate arching flag leaves sprouting at ~42% and ~62% height
            let leaf_y = (h * 42) / 100;
            world.set(IVec3::new(sx - dir_x, base + leaf_y, sz), leaf_col);
            world.set(IVec3::new(sx - dir_x, base + leaf_y - 1, sz), leaf_col);
            world.set(IVec3::new(sx - dir_x * 2, base + leaf_y - 1, sz), leaf_col);
            world.set(IVec3::new(sx - dir_x * 2, base + leaf_y - 2, sz), leaf_col);

            let leaf2_y = (h * 60) / 100;
            world.set(IVec3::new(sx, base + leaf2_y, sz + dir_z), leaf_col);
            world.set(IVec3::new(sx, base + leaf2_y - 1, sz + dir_z), leaf_col);
            world.set(IVec3::new(sx, base + leaf2_y - 1, sz + dir_z * 2), leaf_col);

            // 2. Taller, fuller braided & tapered drooping golden wheat ear
            let ex = sx + dir_x;
            world.set(IVec3::new(ex, base + bend_y, sz), stem_col); // 6-connected step
            for dy in (bend_y + 1)..(h - 4) {
                world.set(IVec3::new(ex, base + dy, sz), ear_a);
                let k = dy - bend_y;
                if k % 3 == 1 {
                    world.set(IVec3::new(ex + dir_x, base + dy, sz), ear_b);
                } else if k % 3 == 2 {
                    world.set(IVec3::new(ex, base + dy, sz + dir_z), ear_b);
                }
            }
            // Drooping golden tip / awn curling gracefully over
            world.set(IVec3::new(ex, base + h - 4, sz), ear_b);
            world.set(IVec3::new(ex + dir_x, base + h - 4, sz), ear_a);
            world.set(IVec3::new(ex + dir_x, base + h - 5, sz), ear_a);
            world.set(IVec3::new(ex + dir_x * 2, base + h - 5, sz), ear_b);

            // Red poppies & blue cornflowers peeking along the west wheat border!
            if edge_dist < 28 && hsh(sx, 11, sz, 31) < 0.20 {
                let fh = 18 + (hsh(sx, 12, sz, 32) * 14.0) as i32;
                let fx = sx - 2;
                for dy in 0..fh {
                    world.set(IVec3::new(fx, base + dy, sz), FLOWER_STEM);
                }
                let fl = if hsh(sx, 13, sz, 33) < 0.62 {
                    POPPY1
                } else {
                    CORNFLOWER1
                };
                for dx in -1..=1 {
                    for dz in -1..=1 {
                        world.set(IVec3::new(fx + dx, base + fh, sz + dz), fl);
                    }
                }
            }
        }
    }
}

/// Tall, slender white birch tree with horizontal dark bark knots and an airy, drooping, lacy canopy.
fn build_birch_tree(world: &mut World, cx: i32, cz: i32, height: i32, seed: u32) {
    let base = terrain_y(cx, cz);
    let lean_x = (hsh(cx, 0, cz, seed) - 0.5) * 14.0;
    let lean_z = (hsh(cx, 1, cz, seed) - 0.5) * 14.0;

    // Slender white trunk with horizontal dark lenticel knots & mossy base
    for dy in 0..height {
        let t = dy as f32 / height as f32;
        let r = (7.5 * (1.0 - t * 0.65)
            + if dy < 14 {
                (14 - dy) as f32 * 0.35
            } else {
                0.0
            })
        .max(2.2);
        let tx = cx as f32 + lean_x * t * t;
        let tz = cz as f32 + lean_z * t * t;
        let r_i = r.ceil() as i32;
        for dz in -r_i..=r_i {
            for dx in -r_i..=r_i {
                if (dx as f32).hypot(dz as f32) <= r {
                    let vx = tx as i32 + dx;
                    let vz = tz as i32 + dz;
                    let col = if dy < 10 && hsh(vx, dy, vz, seed + 1) < 0.35 {
                        MOSS1
                    } else if (dy % 9 == 0 || dy % 13 == 0)
                        && hsh(vx / 3, dy / 2, vz / 3, seed + 2) < 0.38
                    {
                        BIRCH_KNOT
                    } else {
                        pick(
                            &[BIRCH_W1, BIRCH_W1, BIRCH_W2],
                            hsh(vx / 2, dy / 4, vz / 2, seed + 3),
                        )
                    };
                    world.set(IVec3::new(vx, base + dy, vz), col);
                }
            }
        }
    }

    // Airy, drooping, lacy birch leaf clusters (lots of gaps so sky shines through!)
    let leaves = [LEAF1, LEAF2, LEAF3, LEAF4, LEAF5];
    let n_clusters = 14;
    for i in 0..n_clusters {
        let t = 0.42 + (i as f32 / n_clusters as f32) * 0.58;
        let ang = i as f32 * 2.39996 + hsh(cx, i, cz, seed + 4) * 2.0;
        let spread = (1.0 - (t - 0.68).abs() * 1.4).clamp(0.25, 1.0) * (height as f32 * 0.30);
        let kx = (cx as f32 + lean_x * t * t + ang.cos() * spread) as i32;
        let ky = base + (height as f32 * t) as i32;
        let kz = (cz as f32 + lean_z * t * t + ang.sin() * spread) as i32;
        let rx = 26 + (hsh(kx, ky, kz, seed + 5) * 14.0) as i32;
        let ry = 22 + (hsh(kx, ky, kz, seed + 6) * 12.0) as i32;

        // Delicate white sub-branch reaching into cluster
        fill_capsule(
            world,
            Vec3::new(
                cx as f32 + lean_x * t * t,
                (ky - 8) as f32,
                cz as f32 + lean_z * t * t,
            ),
            Vec3::new(kx as f32, ky as f32, kz as f32),
            1.6,
            &[BIRCH_W2, BIRCH_KNOT],
            seed + 10 + i as u32,
        );

        paint_box(
            world,
            kx - rx,
            kx + rx,
            ky - ry - 10,
            ky + ry,
            kz - rx,
            kz + rx,
            |x, y, z| {
                let dx = (x - kx) as f32 / rx as f32;
                let dy = (y - ky) as f32 / ry as f32;
                let dz = (z - kz) as f32 / rx as f32;
                let d2 = dx * dx + dy * dy + dz * dz;
                // Lacy perforated foliage + drooping vertical leaf strands!
                let strand = hsh(x / 2, 0, z / 2, seed + 20 + i as u32);
                let in_crown = d2 <= 0.85 && hsh(x / 2, y / 2, z / 2, seed + 30 + i as u32) < 0.42;
                let droop = dx * dx + dz * dz < 0.72
                    && y < ky
                    && y > ky - ry - (strand * 14.0) as i32
                    && strand < 0.28
                    && hsh(x, y / 2, z, seed + 40) < 0.55;
                if in_crown || droop {
                    let top_bias = if dy > 0.2 { 0.7 } else { 0.3 };
                    let s = (hsh(x / 2, y / 2, z / 2, seed + 50) * 0.7 + top_bias * 0.3)
                        .clamp(0.0, 0.999);
                    Some(pick(&leaves, s))
                } else {
                    None
                }
            },
        );
    }
}

/// Distant hill conifer/oak trees for the rolling horizon treeline.
fn build_pine_tree(world: &mut World, cx: i32, cz: i32, height: i32, seed: u32) {
    let base = terrain_y(cx, cz);
    fill_capsule(
        world,
        Vec3::new(cx as f32, base as f32, cz as f32),
        Vec3::new(cx as f32, (base + height - 20) as f32, cz as f32),
        5.0,
        &[BARK1, BARK2, BARK3],
        seed,
    );
    let pines = [PINE1, PINE2, PINE3, LEAF3];
    for dy in (height / 4)..height {
        let t = (dy - height / 4) as f32 / (height * 3 / 4) as f32;
        let tier = 1.0 + 0.22 * ((dy as f32 * 0.24).sin());
        let r = ((1.0 - t) * (height as f32 * 0.24) * tier).max(2.0) as i32;
        for dz in -r..=r {
            for dx in -r..=r {
                if dx * dx + dz * dz <= r * r && hsh(cx + dx, dy / 2, cz + dz, seed + 5) < 0.65 {
                    world.set(
                        IVec3::new(cx + dx, base + dy, cz + dz),
                        pick(&pines, hsh((cx + dx) / 2, dy / 2, (cz + dz) / 2, seed + 6)),
                    );
                }
            }
        }
    }
}

fn try_tree(world: &mut World, x: i32, z: i32, pine: bool) {
    if x < 70 || z < 70 || x > WORLD_SIZE - 70 || z > WORLD_SIZE - 70 {
        return;
    }
    // The opening yard keeps its hand-placed trees.
    let (lx, lz) = to_yard(x, z);
    if (0..1320).contains(&lx) && (0..1320).contains(&lz) {
        return;
    }
    if near_field(x, z, 70) || near_house(x, z, 190) {
        return;
    }
    let (cross, rut, _) = road_at(x, z);
    if rut || cross.abs() < 150.0 {
        return;
    }
    let seed = 300 + (hsh(x, 9, z, 216) * 5000.0) as u32;
    let h = 155 + (hsh(x, 3, z, 217) * 35.0) as i32;
    if pine {
        build_pine_tree(world, x, z, h, seed);
    } else {
        build_birch_tree(world, x, z, h + 20, seed);
    }
}

/// Birches beside the new farmsteads, and a pine / birch treeline on the new rims.
fn place_expanded_trees(world: &mut World) {
    for x in (1460..3600).step_by(250) {
        let z = 130 + (hsh(x, 0, 3, 210) * 70.0) as i32;
        try_tree(world, x + MARGIN, z + MARGIN, true);
    }
    for z in (260..3700).step_by(270) {
        let x = 3840 + ((hsh(4, 0, z, 211) - 0.5) * 90.0) as i32;
        try_tree(world, x + MARGIN, z + MARGIN, hsh(x, 1, z, 212) < 0.72);
    }
    for x in (360..3700).step_by(280) {
        let z = 3920 + ((hsh(x, 5, 6, 213) - 0.5) * 50.0) as i32;
        try_tree(world, x + MARGIN, z + MARGIN, hsh(x, 2, z, 214) < 0.6);
    }
    for z in (1500..3300).step_by(360) {
        let x = 130 + (hsh(0, z, 1, 215) * 40.0) as i32;
        try_tree(world, x + MARGIN, z + MARGIN, true);
    }
    // Birch groves in the pastures between the new fields. Unsafe spots are skipped.
    for &(x, z) in &[
        (1340, 430),
        (1360, 1140),
        (860, 2080),
        (1560, 2040),
        (200, 1860),
        (250, 2580),
        (1020, 3520),
        (1240, 3700),
        (2840, 2080),
        (3560, 2060),
        (3300, 3480),
        (2100, 1720),
        (2480, 1400),
        (1700, 2100),
        (2600, 900),
        (2200, 3400),
    ] {
        try_tree(world, x + MARGIN, z + MARGIN, false);
    }
}

/// A stand of trees on the authored hills. Coordinates are on that map,
/// before the generated band shifts it in from the world origin.
struct Grove {
    x: i32,
    z: i32,
    radius: i32,
    step: i32,
    /// Share of the stand that is pine. The rest are birch.
    pine: f32,
}

/// Woods on the hills around the farm. Each stand is tight enough that the
/// crowns meet, and clear of the worked yard.
const GROVES: &[Grove] = &[
    // North ridge, in view from the farm.
    Grove {
        x: 3600,
        z: 780,
        radius: 460,
        step: 108,
        pine: 0.82,
    },
    // North-west corner wood.
    Grove {
        x: 820,
        z: 860,
        radius: 340,
        step: 112,
        pine: 0.88,
    },
    // West hillside.
    Grove {
        x: 700,
        z: 3400,
        radius: 400,
        step: 116,
        pine: 0.7,
    },
    // East hill.
    Grove {
        x: 6480,
        z: 2800,
        radius: 420,
        step: 118,
        pine: 0.8,
    },
    // South-east hill.
    Grove {
        x: 6200,
        z: 6180,
        radius: 480,
        step: 120,
        pine: 0.76,
    },
    // South wood, mostly birch.
    Grove {
        x: 2900,
        z: 6520,
        radius: 360,
        step: 114,
        pine: 0.35,
    },
];

fn place_forest_tree(world: &mut World, x: i32, z: i32, pine: bool) {
    if x < 120 || z < 120 || x > WORLD_SIZE - 120 || z > WORLD_SIZE - 120 {
        return;
    }
    let (lx, lz) = to_yard(x, z);
    // The worked yard keeps its fields, lanes and the trees already placed.
    if (-60..YARD + 60).contains(&lx) && (-60..YARD + 60).contains(&lz) {
        return;
    }
    let (cross, rut, _) = road_at(x, z);
    if rut || cross.abs() < 130.0 {
        return;
    }
    let base = terrain_y(x, z);
    let room = world.size().y - base - 16;
    if room < 90 {
        return;
    }
    let seed = 800 + (hsh(x, 4, z, 419) * 4000.0) as u32;
    let h = (118 + (hsh(x, 5, z, 420) * 42.0) as i32).min(room);
    if pine {
        build_pine_tree(world, x, z, h, seed);
    } else {
        build_birch_tree(world, x, z, h + 12, seed);
    }
}

fn place_forests(world: &mut World) {
    // The generated band shifts the authored map, and the hills with it.
    // The jitter stays on the old coordinates, so each stand keeps its shape.
    let shift = country::BAND;
    for g in GROVES {
        let mut x = g.x - g.radius;
        while x <= g.x + g.radius {
            let mut z = g.z - g.radius;
            while z <= g.z + g.radius {
                let dx = x - g.x;
                let dz = z - g.z;
                if dx * dx + dz * dz <= g.radius * g.radius {
                    let jx = ((hsh(x, 0, z, 401) - 0.5) * 40.0) as i32;
                    let jz = ((hsh(x, 1, z, 402) - 0.5) * 40.0) as i32;
                    let pine = hsh(x, 2, z, 403) < g.pine;
                    place_forest_tree(world, x + jx + shift, z + jz + shift, pine);
                }
                z += g.step;
            }
            x += g.step;
        }
    }
}

/// Weathered wooden rail fence running along the west side of a dirt lane (constant x).
fn build_rail_fence(world: &mut World, x: i32, z0: i32, z1: i32) {
    let woods = [WOOD1, WOOD2, WOOD3, WOOD4];
    for z in (z0..=z1).step_by(84) {
        let base = terrain_y(x, z);
        // Sturdy weathered post (8x8x52) with mossy base
        paint_box(
            world,
            x - 4,
            x + 4,
            base,
            base + 52,
            z - 4,
            z + 4,
            |px, py, pz| {
                if py < base + 8 && hsh(px, py, pz, 70) < 0.4 {
                    Some(MOSS1)
                } else {
                    Some(pick(
                        &[TIMBER1, TIMBER2, WOOD2, WOOD4],
                        hsh(px / 2, py / 6, pz / 2, 71),
                    ))
                }
            },
        );
        // Two horizontal rails spanning to the next post
        if z + 84 <= z1 {
            let next_base = terrain_y(x, z + 84);
            for &ry in &[20, 38] {
                for rz in (z + 4)..(z + 80) {
                    let frac = (rz - z) as f32 / 84.0;
                    let y0 = base + ry + ((next_base - base) as f32 * frac) as i32;
                    for dy in 0..6 {
                        for dx in -2..=2 {
                            world.set(
                                IVec3::new(x + dx, y0 + dy, rz),
                                pick(&woods, hsh((x + dx) / 2, (y0 + dy) / 2, rz / 12, 72)),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Same rail fence running east–west (constant z).
fn build_rail_fence_across(world: &mut World, z: i32, x0: i32, x1: i32) {
    let woods = [WOOD1, WOOD2, WOOD3, WOOD4];
    for x in (x0..=x1).step_by(84) {
        let base = terrain_y(x, z);
        paint_box(
            world,
            x - 4,
            x + 4,
            base,
            base + 52,
            z - 4,
            z + 4,
            |px, py, pz| {
                if py < base + 8 && hsh(px, py, pz, 70) < 0.4 {
                    Some(MOSS1)
                } else {
                    Some(pick(
                        &[TIMBER1, TIMBER2, WOOD2, WOOD4],
                        hsh(px / 2, py / 6, pz / 2, 71),
                    ))
                }
            },
        );
        if x + 84 <= x1 {
            let next_base = terrain_y(x + 84, z);
            for &ry in &[20, 38] {
                for rx in (x + 4)..(x + 80) {
                    let frac = (rx - x) as f32 / 84.0;
                    let y0 = base + ry + ((next_base - base) as f32 * frac) as i32;
                    for dy in 0..6 {
                        for dz in -2..=2 {
                            world.set(
                                IVec3::new(rx, y0 + dy, z + dz),
                                pick(&woods, hsh(rx / 12, (y0 + dy) / 2, (z + dz) / 2, 72)),
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Compact weathered half-timbered farmhouse tucked on a farmstead.
fn build_farmhouse(world: &mut World, x0: i32, z0: i32) {
    let (w, d, h) = (170, 140, 128);
    let base = terrain_y(x0 + w / 2, z0 + d / 2);
    // Stone plinth
    paint_box(
        world,
        x0 - 2,
        x0 + w + 2,
        base - 4,
        base + 24,
        z0 - 2,
        z0 + d + 2,
        |x, y, z| {
            let shell = x < x0 + 12 || x >= x0 + w - 12 || z < z0 + 12 || z >= z0 + d - 12;
            shell.then_some(pick(
                &[STONE1, STONE2, STONE3, MORTAR],
                hsh(x / 16, y / 8, z / 16, 80),
            ))
        },
    );
    // Half-timbered plaster walls
    paint_box(
        world,
        x0,
        x0 + w,
        base + 24,
        base + h,
        z0,
        z0 + d,
        |x, y, z| {
            let shell = x < x0 + 10 || x >= x0 + w - 10 || z < z0 + 10 || z >= z0 + d - 10;
            if !shell {
                return None;
            }
            let beam = y < base + 32 || y >= base + h - 8 || (x - x0) % 54 < 8 || (z - z0) % 46 < 8;
            Some(if beam {
                pick(&[TIMBER1, TIMBER2], hsh(x / 4, y / 4, z / 4, 81))
            } else {
                pick(
                    &[PLASTER1, PLASTER2, PLASTER3],
                    hsh(x / 12, y / 12, z / 12, 82),
                )
            })
        },
    );
    // East-facing windows with green shutters
    for wz in [z0 + 36, z0 + 96] {
        fill_box(
            world,
            x0 + w - 10,
            x0 + w,
            base + 56,
            base + 96,
            wz - 16,
            wz + 16,
            GLASS1,
        );
        fill_box(
            world,
            x0 + w - 2,
            x0 + w + 2,
            base + 56,
            base + 96,
            wz - 28,
            wz - 17,
            SHUTTER1,
        );
        fill_box(
            world,
            x0 + w - 2,
            x0 + w + 2,
            base + 56,
            base + 96,
            wz + 17,
            wz + 28,
            SHUTTER2,
        );
    }
    // Terracotta pitched roof
    for z in (z0 - 12)..=(z0 + d + 12) {
        let dist = (z - (z0 + d / 2)).abs();
        let ry = base + h + 68 - (dist * 68 / (d / 2 + 12));
        for x in (x0 - 12)..=(x0 + w + 12) {
            let col = pick(&[TILE1, TILE2, TILE3], hsh(x / 8, 0, z / 10, 83));
            for dy in 0..5 {
                world.set(IVec3::new(x, ry + dy, z), col);
            }
        }
    }
}

struct Pad {
    x: i32,
    z: i32,
    w: i32,
    d: i32,
}

fn pads() -> &'static [Pad] {
    static PADS: OnceLock<Vec<Pad>> = OnceLock::new();
    PADS.get_or_init(choose_pads)
}

fn choose_pads() -> Vec<Pad> {
    let mut out = Vec::new();
    for choices in country::house_choices() {
        let mut best: Option<(i32, (i32, i32))> = None;
        for (x, z) in choices {
            let gap = pad_gap(x, z);
            if gap <= 8 && best.as_ref().map_or(true, |(g, _)| gap < *g) {
                best = Some((gap, (x, z)));
            }
        }
        if let Some((_, (x, z))) = best {
            out.push(Pad {
                x,
                z,
                w: country::HOUSE_W,
                d: country::HOUSE_D,
            });
        }
    }
    out
}

/// Rise from the level pad to the ground just outside it.
fn pad_gap(x0: i32, z0: i32) -> i32 {
    let w = country::HOUSE_W;
    let d = country::HOUSE_D;
    let base = unflattened(x0 + w / 2, z0 + d / 2);
    let mut worst = 0;
    for x in (x0 - 9)..=(x0 + w + 8) {
        worst = worst.max((unflattened(x, z0 - 9) - base).abs());
        worst = worst.max((unflattened(x, z0 + d + 8) - base).abs());
    }
    for z in (z0 - 8)..(z0 + d + 8) {
        worst = worst.max((unflattened(x0 - 9, z) - base).abs());
        worst = worst.max((unflattened(x0 + w + 8, z) - base).abs());
    }
    worst
}

fn generated_pad(x: i32, z: i32) -> Option<(i32, i32)> {
    pads()
        .iter()
        .find(|h| x >= h.x - 8 && x < h.x + h.w + 8 && z >= h.z - 8 && z < h.z + h.d + 8)
        .map(|h| (h.x + h.w / 2, h.z + h.d / 2))
}

fn place_generated(world: &mut World) {
    for tree in country::trees() {
        let base = terrain_y(tree.x, tree.z);
        let room = world.size().y - base - 16;
        if room < 90 {
            continue;
        }
        let seed = 900 + (hsh(tree.x, 4, tree.z, 419) * 4000.0) as u32;
        let h = (112 + (hsh(tree.x, 5, tree.z, 420) * 36.0) as i32).min(room);
        if tree.pine {
            build_pine_tree(world, tree.x, tree.z, h, seed);
        } else {
            build_birch_tree(world, tree.x, tree.z, h + 12, seed);
        }
    }
    for field in country::fields() {
        build_wheat_field(world, field.x0, field.x1, field.z0, field.z1);
    }
    for fence in country::fences() {
        if fence.to - fence.from < 90 {
            continue;
        }
        if fence.along_z {
            build_rail_fence(world, fence.fixed, fence.from, fence.to);
        } else {
            build_rail_fence_across(world, fence.fixed, fence.from, fence.to);
        }
    }
    for house in pads() {
        build_farmhouse(world, house.x, house.z);
    }
}

pub fn build(world: &mut World) {
    build_terrain(world);
    for f in FIELDS {
        build_wheat_field(
            world,
            f.x0 + MARGIN,
            f.x1 + MARGIN,
            f.z0 + MARGIN,
            f.z1 + MARGIN,
        );
    }
    for &(x, z0, z1) in FENCES_NS {
        build_rail_fence(world, x + MARGIN, z0 + MARGIN, z1 + MARGIN);
    }
    for &(z, x0, x1) in FENCES_EW {
        build_rail_fence_across(world, z + MARGIN, x0 + MARGIN, x1 + MARGIN);
    }
    for h in HOUSES {
        build_farmhouse(world, h.x + MARGIN, h.z + MARGIN);
    }

    // Tall slender white birches right behind the tractor & framing the scene (like the reference!)
    build_birch_tree(world, 475 + MARGIN, 485 + MARGIN, 195, 101);
    build_birch_tree(world, 445 + MARGIN, 455 + MARGIN, 165, 102);
    build_birch_tree(world, 315 + MARGIN, 345 + MARGIN, 185, 103);
    build_birch_tree(world, 880 + MARGIN, 210 + MARGIN, 175, 104);
    build_birch_tree(world, 1065 + MARGIN, 185 + MARGIN, 190, 105);
    build_birch_tree(world, 185 + MARGIN, 220 + MARGIN, 170, 106);

    // Rolling-hill distant treeline (pines & birches across the northern ridge & far west)
    for &(tx, tz, h, seed, is_pine) in &[
        (95, 145, 155, 110, true),
        (240, 130, 165, 111, false),
        (370, 140, 150, 112, true),
        (540, 135, 160, 113, true),
        (695, 145, 175, 114, true),
        (740, 155, 155, 115, true),
        (970, 140, 165, 116, false),
        (1160, 150, 170, 117, true),
        (1210, 210, 155, 118, true),
        (110, 740, 165, 119, false),
        (95, 920, 160, 120, true),
    ] {
        let (tx, tz) = (tx + MARGIN, tz + MARGIN);
        if is_pine {
            build_pine_tree(world, tx, tz, h, seed);
        } else {
            build_birch_tree(world, tx, tz, h, seed);
        }
    }

    place_expanded_trees(world);
    place_forests(world);
    place_generated(world);
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::Palette;

    #[test]
    fn map_covers_at_least_ten_times_the_old_yard() {
        let chunks = WORLD_CHUNKS.x as i64 * WORLD_CHUNKS.z as i64;
        let old = 40i64 * 40;
        assert!(
            chunks >= old * 10,
            "ground chunks {chunks} are under 10x {old}"
        );
        assert_eq!(WORLD_SIZE, WORLD_CHUNKS.x * 32);
        let side = WORLD_CHUNKS.x * 32;
        assert!(
            side as i64 * side as i64 >= 4096 * 4096 * 2,
            "playable area {side} is not substantially past the 4096 yard"
        );
        assert!(
            MARGIN >= 1024,
            "the new country around the farm is too thin"
        );
        assert_eq!(terrain_y(560 + MARGIN, 725 + MARGIN), BASE_FLOOR);
        assert_eq!(terrain_y(510 + MARGIN, 925 + MARGIN), BASE_FLOOR);
        assert!(terrain_y(400 + MARGIN, 40 + MARGIN) > BASE_FLOOR + 20);
        assert!(
            terrain_y(4000 + MARGIN, 200 + MARGIN) > BASE_FLOOR + 15,
            "east-north rim should rise"
        );
        assert!(
            terrain_y(4000 + MARGIN, 4000 + MARGIN) > BASE_FLOOR + 20,
            "far corner of the yard should rise"
        );
        let ridge = country::BAND;
        assert!(
            terrain_y(3600 + ridge, 780 + ridge) > BASE_FLOOR + 30,
            "the north ridge should stand above the farm"
        );
        assert!(
            terrain_y(6200 + ridge, 6100 + ridge) > BASE_FLOOR + 30,
            "the south-east hill should stand above the farm"
        );
        let peak = terrain_y(3600 + ridge, 780 + ridge).max(terrain_y(6200 + ridge, 6100 + ridge));
        assert!(
            peak + 180 < WORLD_CHUNKS.y * 32,
            "a tree on the highest new hill would leave the world"
        );
    }

    #[test]
    fn rural_world_builds_with_sparse_chunks_and_clear_spawn() {
        let mut p = Palette::new();
        setup_palette(&mut p);
        let mut w = World::new(WORLD_CHUNKS);
        build(&mut w);
        // Old yard stayed under 9_000 chunks. The enlarged map is sparse the same way
        // (thin crust, not a solid cube) and much bigger.
        let chunks = w.allocated_chunks();
        // Thin crust, same as the 4096 yard, plus the hills, the woods, and the
        // generated country around them.
        assert!((80_000..220_000).contains(&chunks), "chunks={chunks}");
        // Empty slices are not stored, so a chunk costs less than a solid 32³ even
        // with its occupancy mask. A dense cube per chunk would not fit under this.
        let dense = chunks.saturating_mul(32 * 32 * 32);
        let bytes = w.stored_bytes();
        assert!(
            bytes < dense,
            "voxel storage {bytes} bytes should stay under one dense chunk per allocated chunk ({dense})"
        );
        let wheat = (680..760).any(|x| {
            (660..760).any(|z| {
                let wx = x + MARGIN;
                let wz = z + MARGIN;
                let y = terrain_y(wx, wz);
                (40..100).any(|dy| {
                    matches!(
                        w.get(IVec3::new(wx, y + dy, wz)),
                        WHEAT_STEM1 | WHEAT_STEM2 | WHEAT_GOLD1 | WHEAT_GOLD2 | WHEAT_GOLD3
                    )
                })
            })
        });
        assert!(wheat, "the hero wheat field is missing");
        let mut woods = 0;
        for z in (520 + country::BAND..1040 + country::BAND).step_by(6) {
            for x in (3200 + country::BAND..4000 + country::BAND).step_by(6) {
                let y = terrain_y(x, z) + 36;
                let v = w.get(IVec3::new(x, y, z));
                if matches!(
                    v,
                    BARK1 | BARK2 | BARK3 | PINE1 | PINE2 | PINE3 | BIRCH_W1 | LEAF1
                ) {
                    woods += 1;
                }
            }
        }
        assert!(
            woods > 40,
            "north forest is too thin, solid samples={woods}"
        );
        assert!(
            band_contains(&w, |v| {
                matches!(v, WHEAT_STEM1 | WHEAT_GOLD1 | WHEAT_GOLD2 | WHEAT_GOLD3)
            }),
            "the generated wheat is missing"
        );
        assert!(
            band_contains(&w, |v| matches!(
                v,
                PINE1 | PINE2 | PINE3 | BIRCH_W1 | BARK1
            )),
            "the generated woods are missing"
        );
        assert!(
            !pads().is_empty(),
            "a generated farmhouse should stand where the slope can hold it"
        );
        let half = Vec3::new(14.0, 52.0, 14.0);
        assert!(!voxel_engine::overlaps_solid(&w, player_start(), half));
        assert!(voxel_engine::overlaps_solid(
            &w,
            player_start() - Vec3::Y * 2.0,
            half
        ));
        let size = w.size();
        assert!(size.x as i64 * size.z as i64 >= 1280 * 1280 * 10);
    }

    #[test]
    fn fences_stay_outside_houses_and_wheat() {
        for h in HOUSES {
            let x0 = h.x - 12;
            let x1 = h.x + h.w + 12;
            let z0 = h.z - 12;
            let z1 = h.z + h.d + 12;
            for &(x, fz0, fz1) in FENCES_NS {
                let cuts = (x - 4) < x1 && (x + 4) > x0 && (fz0 - 4) < z1 && (fz1 + 4) > z0;
                assert!(
                    !cuts,
                    "north-south fence at x={x} cuts the house at ({}, {})",
                    h.x, h.z
                );
            }
            for &(z, fx0, fx1) in FENCES_EW {
                let cuts = (z - 4) < z1 && (z + 4) > z0 && (fx0 - 4) < x1 && (fx1 + 4) > x0;
                assert!(
                    !cuts,
                    "east-west fence at z={z} cuts the house at ({}, {})",
                    h.x, h.z
                );
            }
        }
        for f in FIELDS {
            for &(x, z0, z1) in FENCES_NS {
                let cuts = x >= f.x0 && x < f.x1 && z1 > f.z0 && z0 < f.z1;
                assert!(
                    !cuts,
                    "fence x={x} runs through wheat ({}, {})-({}, {})",
                    f.x0, f.z0, f.x1, f.z1
                );
            }
            for &(z, x0, x1) in FENCES_EW {
                let cuts = z >= f.z0 && z < f.z1 && x1 > f.x0 && x0 < f.x1;
                assert!(!cuts, "fence z={z} runs through wheat");
            }
        }
    }

    /// A level pad must stay within the eight-voxel crust of the hillside around it,
    /// and the step up off the pad must stay within the player's step height.
    #[test]
    fn farmhouse_pads_stay_within_the_crust() {
        const CRUST: i32 = 8;
        for h in HOUSES.iter().skip(1) {
            let pad = terrain_y(h.x + MARGIN + h.w / 2, h.z + MARGIN + h.d / 2);
            for z in (h.z - 9)..(h.z + h.d + 9) {
                for x in (h.x - 9)..(h.x + h.w + 9) {
                    let gap = (terrain_y(x + MARGIN, z + MARGIN) - pad).abs();
                    assert!(
                        gap <= CRUST,
                        "house ({}, {}) opens a {gap}-voxel gap at ({x}, {z})",
                        h.x,
                        h.z
                    );
                }
            }
        }
    }

    #[test]
    fn new_ground_eases_out_of_the_old_yard() {
        let hero = MARGIN + HERO;
        for z in (MARGIN..MARGIN + YARD).step_by(32) {
            let step = (terrain_y(hero - 1, z) - terrain_y(hero, z)).abs();
            assert!(step <= 1, "cliff on x={hero} at z={z}");
            let step_z = (terrain_y(z, hero - 1) - terrain_y(z, hero)).abs();
            assert!(step_z <= 1, "cliff on z={hero} at x={z}");
        }
        for i in hero..(hero + 560) {
            for at in [40, 200, 900, 1400, 2200, 3600] {
                let at = at + MARGIN;
                assert!(
                    (terrain_y(i, at) - terrain_y(i - 1, at)).abs() <= 2,
                    "steep east slope at ({i}, {at})"
                );
                assert!(
                    (terrain_y(at, i) - terrain_y(at, i - 1)).abs() <= 2,
                    "steep south slope at ({at}, {i})"
                );
            }
        }
        // The new hills meet the yard without a step.
        for x in (80..WORLD_SIZE - 80).step_by(48) {
            let north = (terrain_y(x, MARGIN) - terrain_y(x, MARGIN - 1)).abs();
            assert!(north <= 2, "cliff leaving the yard north at x={x}");
            let south = (terrain_y(x, MARGIN + YARD) - terrain_y(x, MARGIN + YARD - 1)).abs();
            assert!(south <= 2, "cliff leaving the yard south at x={x}");
            let west = (terrain_y(MARGIN, x) - terrain_y(MARGIN - 1, x)).abs();
            assert!(west <= 2, "cliff leaving the yard west at z={x}");
            let east = (terrain_y(MARGIN + YARD, x) - terrain_y(MARGIN + YARD - 1, x)).abs();
            assert!(east <= 2, "cliff leaving the yard east at z={x}");
        }
    }

    #[test]
    fn rut_shading_uses_the_lane_the_rut_belongs_to() {
        let mut ruts = 0;
        for z in (1600 + MARGIN)..(2200 + MARGIN) {
            for x in (2400 + MARGIN)..(2900 + MARGIN) {
                let (cross, rut, _) = road_at(x, z);
                if rut {
                    ruts += 1;
                    let off = (cross.abs() - 48.0).abs();
                    assert!(off < 20.0, "rut at ({x}, {z}) shaded with offset {cross}");
                }
            }
        }
        assert!(
            ruts > 100,
            "expected the east crossing to have ruts, found {ruts}"
        );
    }

    /// The hills and the farm keep the heights they had before the generated band
    /// was added around them. `legacy_height` is that older field, in the old
    /// world coordinates.
    #[test]
    fn authored_heights_stay_put() {
        for z in (0..country::AUTHORED).step_by(48) {
            for x in (0..country::AUTHORED).step_by(48) {
                let got = terrain_y(x + country::BAND, z + country::BAND);
                let expect = legacy_height(x, z);
                assert_eq!(got, expect, "authored height moved at ({x}, {z})");
            }
        }
    }

    #[test]
    fn generated_ground_eases_off_the_hills() {
        let edge = country::BAND;
        for i in (0..country::AUTHORED).step_by(16) {
            let along = i + country::BAND;
            for (a, b) in [
                (edge - 1, edge),
                (edge + country::AUTHORED - 1, edge + country::AUTHORED),
            ] {
                let step_x = (terrain_y(a, along) - terrain_y(b, along)).abs();
                assert!(
                    step_x <= 2,
                    "cliff leaving the hills at x={a}/{b}, z={along}"
                );
                let step_z = (terrain_y(along, a) - terrain_y(along, b)).abs();
                assert!(
                    step_z <= 2,
                    "cliff leaving the hills at z={a}/{b}, x={along}"
                );
            }
        }
        let mut low = i32::MAX;
        let mut high = 0;
        for z in (40..WORLD_SIZE - 40).step_by(64) {
            let h = terrain_y(180, z);
            low = low.min(h);
            high = high.max(h);
        }
        assert!(
            high > BASE_FLOOR + 30,
            "the new west country should rise into hills"
        );
        assert!(
            high - low > 20,
            "the new country should keep rolling, high {high} low {low}"
        );
    }

    fn legacy_height(world_x: i32, world_z: i32) -> i32 {
        const OLD_MARGIN: i32 = 1536;
        let lx = world_x - OLD_MARGIN;
        let lz = world_z - OLD_MARGIN;
        let (sx, sz) = plot_anchor(lx, lz).unwrap_or((lx, lz));
        let farm = farm_relief(sx.clamp(0, YARD - 1), sz.clamp(0, YARD - 1));
        let out = past_yard(sx).max(past_yard(sz));
        let h = if out <= 0.0 {
            farm
        } else {
            let t = smoothstep(out / 420.0);
            farm * (1.0 - t) + wild_relief((sx + OLD_MARGIN) as f32, (sz + OLD_MARGIN) as f32) * t
        };
        BASE_FLOOR + h.round().max(0.0) as i32
    }

    fn band_contains(world: &World, pred: impl Fn(Voxel) -> bool) -> bool {
        let bands = [0..country::BAND, (WORLD_SIZE - country::BAND)..WORLD_SIZE];
        for x_range in bands.clone() {
            for x in x_range.step_by(12) {
                for z in (0..WORLD_SIZE).step_by(12) {
                    if column_has(world, x, z, &pred) {
                        return true;
                    }
                }
            }
        }
        for z_range in bands {
            for z in z_range.step_by(12) {
                for x in (country::BAND..WORLD_SIZE - country::BAND).step_by(12) {
                    if column_has(world, x, z, &pred) {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn column_has(world: &World, x: i32, z: i32, pred: &impl Fn(Voxel) -> bool) -> bool {
        let y = terrain_y(x, z);
        (16..140)
            .step_by(8)
            .any(|dy| pred(world.get(IVec3::new(x, y + dy, z))))
    }
}
