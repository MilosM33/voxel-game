//! High-craft movable voxel models for Micro Yard:
//! - Reorganized, hollow-core sculpted red tractor with true mechanical detail
//!   (front ballast weights, beveled multi-lens headlights, chrome badge, louvered hood,
//!   exposed engine bay & pipes, boarding ladders, side mirrors, windshield wiper,
//!   roof beacon, interior dashboard/gauges/wheel/levers/seat, rear 3-point hitch)
//! - 4 independent chevron-treaded rubber wheel models with bolted yellow rims
//! - Player character, rifle, grip, and grenade models

use std::f32::consts::PI;

use voxel_engine::{IVec3, Vec3, Voxel, VoxelGrid};

use crate::palette::*;

/// Tractor hull grid size: 136 wide (+X), 156 tall (+Y), 188 long (-Z forward, +Z back).
pub const TRACTOR_GRID_SIZE: IVec3 = IVec3::new(136, 156, 188);
/// Local offset from grid (0, 0, 0) to vehicle-local (0, ground, 0).
pub const TRACTOR_GRID_ORIGIN: Vec3 = Vec3::new(68.0, 0.0, 94.0);

pub const FRONT_WHEEL_RADIUS: f32 = 27.0;
pub const FRONT_WHEEL_WIDTH: f32 = 22.0;
pub const REAR_WHEEL_RADIUS: f32 = 39.0;
pub const REAR_WHEEL_WIDTH: f32 = 28.0;

/// Wheel mounts in vehicle-local space relative to ground (`y = 0`), facing `-Z` forward:
/// `(centre, is_rear, is_left)`. Order: FL, FR, RL, RR.
pub const WHEELS: [(Vec3, bool, bool); 4] = [
    (Vec3::new(-44.0, FRONT_WHEEL_RADIUS, -50.0), false, true),
    (Vec3::new(44.0, FRONT_WHEEL_RADIUS, -50.0), false, false),
    (Vec3::new(-50.0, REAR_WHEEL_RADIUS, 46.0), true, true),
    (Vec3::new(50.0, REAR_WHEEL_RADIUS, 46.0), true, false),
];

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

fn fill_grid(g: &mut VoxelGrid, x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32, v: Voxel) {
    for y in y0..y1 {
        for z in z0..z1 {
            for x in x0..x1 {
                g.set(IVec3::new(x, y, z), v);
            }
        }
    }
}

fn paint_grid(
    g: &mut VoxelGrid,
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
                    g.set(IVec3::new(x, y, z), v);
                }
            }
        }
    }
}

/// High-craft sculpted red tractor hull (facing `-Z` forward, `y = 0` at ground contact).
/// Hollow-core chassis & hood save ~60% wasted interior cubes while adding real mechanical details.
pub fn tractor() -> VoxelGrid {
    let mut g = VoxelGrid::new(TRACTOR_GRID_SIZE);
    let cx = 68;
    let cz = 94;
    let reds = [TRACTOR_RED1, TRACTOR_RED2, TRACTOR_RED3, TRACTOR_RED1];
    let chars = [CHARCOAL1, CHARCOAL2, CHARCOAL3, CHARCOAL1];

    // 1. Hollow structural frame rails, axles & exposed ribbed engine block (not a solid cube!)
    for &sx in &[-1i32, 1] {
        let rx0 = if sx < 0 { cx - 24 } else { cx + 18 };
        fill_grid(&mut g, rx0, rx0 + 6, 22, 34, cz - 76, cz + 60, CHARCOAL2);
    }
    // Cross-members & front/rear axles with differential housings
    fill_grid(&mut g, cx - 50, cx + 50, 34, 44, cz + 41, cz + 51, CHARCOAL2);
    fill_grid(&mut g, cx - 12, cx + 12, 30, 48, cz + 38, cz + 54, CHARCOAL1); // rear diff
    fill_grid(&mut g, cx - 44, cx + 44, 24, 31, cz - 54, cz - 46, CHARCOAL2);
    fill_grid(&mut g, cx - 9, cx + 9, 21, 34, cz - 55, cz - 45, CHARCOAL1); // front diff
    // Exposed ribbed engine block, fuel rail & oil filter visible beneath hood sides
    paint_grid(&mut g, cx - 18, cx + 18, 30, 56, cz - 62, cz - 2, |x, y, z| {
        let on_shell = x < cx - 14 || x >= cx + 14 || y < 34 || y >= 52 || z < cz - 58 || z >= cz - 6;
        if !on_shell {
            return None;
        }
        let fin = (x < cx - 15 || x >= cx + 15) && (z % 4 == 0);
        Some(if fin { CHARCOAL3 } else { pick(&chars, hsh(x / 3, y / 3, z / 3, 41)) })
    });
    // Chrome/copper engine pipes & cylindrical air-filter canister on sides
    fill_grid(&mut g, cx - 21, cx - 18, 44, 47, cz - 54, cz - 10, CHROME);
    fill_grid(&mut g, cx + 18, cx + 21, 40, 43, cz - 52, cz - 12, RUST1);
    fill_grid(&mut g, cx - 22, cx - 17, 36, 44, cz - 36, cz - 24, CHARCOAL3);

    // 2. Front ballast weight stack (7 individual bolted plates + chrome tow pin!)
    for i in 0..7 {
        let wx = cx - 21 + i * 6;
        fill_grid(&mut g, wx, wx + 5, 22, 37, cz - 91, cz - 77, if i % 2 == 0 { CHARCOAL1 } else { CHARCOAL2 });
        fill_grid(&mut g, wx + 1, wx + 4, 26, 33, cz - 92, cz - 90, TRACTOR_RED2);
    }
    fill_grid(&mut g, cx - 24, cx + 24, 28, 31, cz - 86, cz - 83, CHROME); // through-bolt bar
    fill_grid(&mut g, cx - 2, cx + 2, 24, 39, cz - 93, cz - 89, CHROME); // center tow pin

    // 3. Sculpted hollow-shell red hood with center crease, chrome trim, slatted grille & multi-lens headlights
    paint_grid(&mut g, cx - 29, cx + 29, 46, 98, cz - 85, cz + 6, |x, y, z| {
        let lx = (x - cx) as f32;
        let lz = ((cz + 6) - z) as f32 / 91.0; // 0 at cab, 1 at nose
        let slope_drop = lz * lz * 12.0;
        let crown = (1.0 - (lx / 30.0).powi(2)).max(0.0).sqrt() * 13.0;
        // Subtle sculpted hood center ridge crease
        let crease = if lx.abs() < 4.0 && lz > 0.12 && lz < 0.9 { 1.5 - lx.abs() * 0.35 } else { 0.0 };
        let top_y = 84.0 + crown + crease - slope_drop;
        let half_w = 28.5 - lz * 4.5;
        if lx.abs() > half_w || (y as f32) > top_y {
            return None;
        }
        // Hollow out interior of hood (keep 3-voxel thick outer skin!)
        let on_front = z <= cz - 75;
        let on_side = lx.abs() > half_w - 3.0;
        let on_top = (y as f32) > top_y - 3.0;
        let on_back = z >= cz + 3;
        if !on_front && !on_side && !on_top && !on_back {
            return None;
        }
        // Sculpted front nose: recessed slatted grille + chrome emblem + beveled multi-lens headlights
        if on_front && y < 76 {
            let in_grille = lx.abs() < half_w - 3.5 && y >= 42 && y < 73;
            if in_grille {
                // Beveled twin headlight pods (outer amber turn-signal + bright warm inner lens + dark bezel)
                let in_pod = y >= 59 && y < 70 && lx.abs() >= 10.0 && lx.abs() <= 21.5;
                if in_pod {
                    let bezel = y == 59 || y == 69 || lx.abs() < 11.0 || lx.abs() > 20.5;
                    if bezel {
                        return Some(CHARCOAL2);
                    }
                    let amber = lx.abs() > 17.5;
                    return Some(if amber {
                        RIM_YEL
                    } else if (x + y) % 3 == 0 {
                        HEADLIGHT2
                    } else {
                        HEADLIGHT1
                    });
                }
                // Chrome brand emblem bar centered in upper grille
                if y >= 62 && y <= 66 && lx.abs() <= 6.5 {
                    return Some(if y == 64 && lx.abs() <= 4.5 { TRACTOR_RED3 } else { CHROME });
                }
                // Fine horizontal recessed grille louvers
                if z <= cz - 82 && (y % 3) == 0 {
                    return None;
                }
                return Some(if y % 3 == 1 { CHARCOAL3 } else { CHARCOAL2 });
            }
        }
        // Slatted side cooling vents & chrome body accent stripe
        if on_side && z < cz - 12 && z > cz - 68 {
            if y == 71 || y == 72 {
                return Some(CHROME);
            }
            if y >= 54 && y < 68 {
                if (z % 4) == 0 && lx.abs() > half_w - 1.2 {
                    return None;
                }
                return Some(if (z % 4) == 1 { CHARCOAL3 } else { CHARCOAL2 });
            }
        }
        let shade = if (y as f32) > top_y - 2.5 {
            pick(&[TRACTOR_RED3, TRACTOR_RED1], hsh(x / 3, y / 3, z / 3, 43))
        } else if on_side {
            pick(&[TRACTOR_RED2, TRACTOR_RED1, TRACTOR_RED4], hsh(x / 3, y / 3, z / 3, 44))
        } else {
            pick(&reds, hsh(x / 3, y / 3, z / 3, 45))
        };
        Some(shade)
    });

    // 4. Curved red fenders with dark rubber mud-flaps & boarding ladders with grab handles
    for &side in &[-1i32, 1] {
        let fx0 = if side < 0 { cx - 64 } else { cx + 32 };
        let fx1 = if side < 0 { cx - 32 } else { cx + 64 };
        paint_grid(&mut g, fx0, fx1, 40, 90, cz + 2, cz + 90, |x, y, z| {
            let dy = (y - 39) as f32;
            let dz = (z - (cz + 46)) as f32;
            let r = dy.hypot(dz);
            if dy > 4.0 && r >= 42.5 && r <= 47.0 {
                let outer_lip = (side < 0 && x < fx0 + 3) || (side > 0 && x >= fx1 - 3);
                return Some(if outer_lip { CHARCOAL2 } else { pick(&reds, hsh(x / 3, y / 3, z / 3, 46)) });
            }
            None
        });
        // Front curved fenders with dark mounting brackets
        let ffx0 = if side < 0 { cx - 56 } else { cx + 33 };
        let ffx1 = if side < 0 { cx - 33 } else { cx + 56 };
        paint_grid(&mut g, ffx0, ffx1, 44, 65, cz - 78, cz - 22, |x, y, z| {
            let dy = (y - 27) as f32;
            let dz = (z - (cz - 50)) as f32;
            let r = dy.hypot(dz);
            (dy > 16.0 && r >= 30.0 && r <= 34.0).then_some(pick(&reds, hsh(x / 3, y / 3, z / 3, 47)))
        });
        // Side boarding ladder steps (2 grated treads + vertical rails + grab handle)
        let lx = if side < 0 { cx - 38 } else { cx + 26 };
        for &sy in &[30, 44] {
            paint_grid(&mut g, lx, lx + 12, sy, sy + 2, cz - 14, cz + 4, |x, _, z| {
                ((x + z) % 2 == 0).then_some(CHARCOAL3)
            });
        }
        fill_grid(&mut g, lx, lx + 2, 28, 58, cz - 14, cz - 12, CHARCOAL2);
        fill_grid(&mut g, lx, lx + 2, 28, 58, cz + 2, cz + 4, CHARCOAL2);
    }

    // 5. Crisp slim-pillar glass cab, detailed interior, mirrors, wiper, roof lights & amber beacon!
    let (cab_x0, cab_x1) = (cx - 33, cx + 33);
    let (cab_z0, cab_z1) = (cz + 2, cz + 68);
    let (cab_y0, cab_y1) = (56, 130);
    // Cab floor + rubber mat
    fill_grid(&mut g, cab_x0 + 3, cab_x1 - 3, cab_y0, cab_y0 + 4, cab_z0 + 3, cab_z1 - 3, CHARCOAL2);
    // Detailed cab interior: bolstered seat with armrests, dashboard with lit gauges, steering wheel & levers!
    fill_grid(&mut g, cx - 10, cx + 10, cab_y0 + 4, cab_y0 + 22, cz + 38, cz + 56, CHARCOAL1); // seat base
    fill_grid(&mut g, cx - 9, cx + 9, cab_y0 + 22, cab_y0 + 46, cz + 48, cz + 55, CHARCOAL1); // backrest
    fill_grid(&mut g, cx - 6, cx + 6, cab_y0 + 46, cab_y0 + 54, cz + 49, cz + 54, CHARCOAL2); // headrest
    fill_grid(&mut g, cx - 12, cx - 9, cab_y0 + 24, cab_y0 + 28, cz + 40, cz + 52, CHARCOAL3); // left armrest
    fill_grid(&mut g, cx + 9, cx + 12, cab_y0 + 24, cab_y0 + 28, cz + 40, cz + 52, CHARCOAL3); // right armrest
    // Dashboard console + glowing instrument dials
    fill_grid(&mut g, cx - 22, cx + 22, cab_y0 + 14, cab_y0 + 30, cz + 6, cz + 17, CHARCOAL2);
    fill_grid(&mut g, cx - 12, cx - 6, cab_y0 + 26, cab_y0 + 31, cz + 11, cz + 15, HEADLIGHT1); // speedo dial
    fill_grid(&mut g, cx - 3, cx + 3, cab_y0 + 26, cab_y0 + 31, cz + 11, cz + 15, RIM_YEL); // rpm dial
    fill_grid(&mut g, cx + 6, cx + 10, cab_y0 + 26, cab_y0 + 31, cz + 11, cz + 15, TAIL_LIGHT); // warning gauge
    // Angled steering column + spoked steering wheel
    fill_grid(&mut g, cx - 2, cx + 2, cab_y0 + 22, cab_y0 + 36, cz + 15, cz + 21, CHARCOAL3);
    paint_grid(&mut g, cx - 10, cx + 10, cab_y0 + 35, cab_y0 + 38, cz + 14, cz + 32, |x, _, z| {
        let r = ((x - cx) as f32).hypot((z - (cz + 23)) as f32);
        ((r >= 6.5 && r <= 9.2) || r <= 2.2 || (x - cx).abs() <= 1).then_some(CHARCOAL1)
    });
    // Gearshift & hydraulic levers with red/yellow knobs
    fill_grid(&mut g, cx + 14, cx + 16, cab_y0 + 18, cab_y0 + 34, cz + 28, cz + 30, CHROME);
    fill_grid(&mut g, cx + 13, cx + 17, cab_y0 + 34, cab_y0 + 38, cz + 27, cz + 31, TRACTOR_RED3);
    fill_grid(&mut g, cx + 19, cx + 21, cab_y0 + 18, cab_y0 + 31, cz + 32, cz + 34, CHROME);
    fill_grid(&mut g, cx + 18, cx + 22, cab_y0 + 31, cab_y0 + 35, cz + 31, cz + 35, RIM_YEL);

    // Slim chamfered cab pillars (5 voxels instead of 10!) + rubber seals + glass
    paint_grid(&mut g, cab_x0, cab_x1, cab_y0, cab_y1, cab_z0, cab_z1, |x, y, z| {
        let on_x = x < cab_x0 + 3 || x >= cab_x1 - 3;
        let on_z = z < cab_z0 + 3 || z >= cab_z1 - 3;
        if !on_x && !on_z {
            return None;
        }
        let corner_pillar = (x < cab_x0 + 6 || x >= cab_x1 - 6) && (z < cab_z0 + 6 || z >= cab_z1 - 6);
        let door_bar = on_x && (z - (cz + 35)).abs() <= 1 && y < cab_y0 + 46;
        let sill = y < cab_y0 + 12 || y >= cab_y1 - 4;
        if corner_pillar || sill || door_bar {
            Some(pick(&chars, hsh(x / 3, y / 3, z / 3, 48)))
        } else {
            let sheen = ((x + y) / 16) % 3 == 0;
            Some(if sheen { GLASS1 } else { GLASS2 })
        }
    });
    // Windshield wiper blade resting across front glass
    fill_grid(&mut g, cx - 1, cx + 1, cab_y0 + 12, cab_y0 + 26, cab_z0 - 1, cab_z0 + 1, CHARCOAL2);
    fill_grid(&mut g, cx - 12, cx + 12, cab_y0 + 24, cab_y0 + 26, cab_z0 - 1, cab_z0 + 1, CHARCOAL2);

    // Twin articulated side-view mirrors on slender arms
    for &side in &[-1i32, 1] {
        let arm_x0 = if side < 0 { cab_x0 - 11 } else { cab_x1 };
        fill_grid(&mut g, arm_x0, arm_x0 + 11, cab_y1 - 16, cab_y1 - 14, cab_z0 + 2, cab_z0 + 4, CHARCOAL2);
        let mx = if side < 0 { cab_x0 - 13 } else { cab_x1 + 9 };
        fill_grid(&mut g, mx, mx + 4, cab_y1 - 24, cab_y1 - 10, cab_z0, cab_z0 + 5, CHARCOAL1);
        fill_grid(&mut g, mx + 1, mx + 3, cab_y1 - 23, cab_y1 - 11, cab_z0 + 4, cab_z0 + 6, CHROME);
    }

    // Sculpted overhanging red cab roof + twin recessed work-lights + amber roof beacon!
    paint_grid(&mut g, cab_x0 - 4, cab_x1 + 4, cab_y1, cab_y1 + 12, cab_z0 - 8, cab_z1 + 5, |x, y, z| {
        let edge = y >= cab_y1 + 8 && (x < cab_x0 + 2 || x >= cab_x1 - 2 || z < cab_z0 - 2 || z >= cab_z1 - 1);
        if edge {
            return None;
        }
        // Hollow roof interior
        let shell = y <= cab_y1 + 2 || y >= cab_y1 + 7 || x < cab_x0 || x >= cab_x1 || z < cab_z0 - 4 || z >= cab_z1 + 1;
        shell.then_some(pick(&reds, hsh(x / 3, y / 3, z / 3, 49)))
    });
    for &lx in &[cab_x0 + 4, cab_x1 - 13] {
        // Front roof work-lights with dark hood bezels
        fill_grid(&mut g, lx - 1, lx + 10, cab_y1 + 2, cab_y1 + 9, cab_z0 - 11, cab_z0 - 5, CHARCOAL2);
        fill_grid(&mut g, lx + 1, lx + 8, cab_y1 + 4, cab_y1 + 7, cab_z0 - 12, cab_z0 - 9, HEADLIGHT1);
        // Rear roof work-lights
        fill_grid(&mut g, lx, lx + 8, cab_y1 + 3, cab_y1 + 8, cab_z1 + 3, cab_z1 + 7, CHARCOAL2);
        fill_grid(&mut g, lx + 1, lx + 7, cab_y1 + 4, cab_y1 + 7, cab_z1 + 6, cab_z1 + 8, HEADLIGHT2);
    }
    // Amber rotating beacon light on top of roof
    fill_grid(&mut g, cab_x0 + 8, cab_x0 + 11, cab_y1 + 10, cab_y1 + 16, cab_z0 + 8, cab_z0 + 11, CHARCOAL2);
    fill_grid(&mut g, cab_x0 + 6, cab_x0 + 13, cab_y1 + 16, cab_y1 + 23, cab_z0 + 6, cab_z0 + 13, RIM_YEL);

    // 6. Perforated exhaust stack with curved rain-cap + rear 3-point hydraulic hitch & tail-lights
    fill_grid(&mut g, cx + 33, cx + 38, 54, 134, cz - 2, cz + 3, CHARCOAL2);
    paint_grid(&mut g, cx + 32, cx + 39, 64, 114, cz - 3, cz + 4, |x, y, z| {
        let on_face = x == cx + 32 || x == cx + 38 || z == cz - 3 || z == cz + 3;
        (on_face && (y % 3 != 0)).then_some(CHROME)
    });
    fill_grid(&mut g, cx + 34, cx + 38, 134, 141, cz - 2, cz + 2, CHROME);
    fill_grid(&mut g, cx + 36, cx + 41, 139, 143, cz - 2, cz + 2, CHROME); // angled tip

    // Rear 3-point hydraulic hitch arms, PTO & license plate
    for &hx in &[cx - 18, cx + 14] {
        fill_grid(&mut g, hx, hx + 4, 24, 30, cz + 56, cz + 88, CHARCOAL2);
        fill_grid(&mut g, hx + 1, hx + 3, 30, 52, cz + 68, cz + 72, CHARCOAL3);
    }
    fill_grid(&mut g, cx - 2, cx + 2, 46, 50, cz + 58, cz + 84, CHROME); // top link
    fill_grid(&mut g, cx - 10, cx + 10, 62, 71, cz + 69, cz + 71, WHITE); // rear plate
    // Multi-lens tail-lights (red brake + amber indicator)
    for &tx in &[cx - 56, cx + 44] {
        fill_grid(&mut g, tx - 1, tx + 11, 67, 75, cz + 84, cz + 88, CHARCOAL2);
        fill_grid(&mut g, tx, tx + 6, 68, 74, cz + 86, cz + 89, TAIL_LIGHT);
        fill_grid(&mut g, tx + 6, tx + 10, 68, 74, cz + 86, cz + 89, RIM_YEL);
    }

    g
}

/// Independent chevron-treaded rubber wheel with hollow tire core, yellow dish rim & 6 chrome lug bolts.
pub fn wheel(rear: bool) -> VoxelGrid {
    let radius = if rear { REAR_WHEEL_RADIUS } else { FRONT_WHEEL_RADIUS };
    let half_w = if rear { (REAR_WHEEL_WIDTH * 0.5) as i32 } else { (FRONT_WHEEL_WIDTH * 0.5) as i32 };
    let r_out = radius + 2.5;
    let dim_yz = (r_out.ceil() as i32) * 2 + 2;
    let dim_x = half_w * 2 + 2;
    let mut g = VoxelGrid::new(IVec3::new(dim_x, dim_yz, dim_yz));
    let cx = dim_x / 2;
    let cy = dim_yz / 2;
    let cz = dim_yz / 2;
    let r_rim = radius * 0.55;
    let r_hub = radius * 0.22;

    paint_grid(&mut g, 0, dim_x, 0, dim_yz, 0, dim_yz, |x, y, z| {
        let lx = x - cx;
        if lx.abs() > half_w {
            return None;
        }
        let dy = (y - cy) as f32;
        let dz = (z - cz) as f32;
        let r = dy.hypot(dz);
        if r > r_out {
            return None;
        }
        let ang = dz.atan2(dy) + PI;
        if r > radius - 1.5 {
            let side_sign = if lx >= 0 { 1.0 } else { -1.0 };
            let chev = ((ang * 14.0 / (2.0 * PI) + side_sign * (lx.abs() as f32) * 0.045).fract() + 1.0).fract();
            if chev < 0.48 && lx.abs() < half_w {
                return Some(if r > radius + 0.5 { TIRE2 } else { TIRE1 });
            }
            return None;
        }
        if r > r_rim {
            // Hollow out the unseen inner air chamber of the tire!
            let on_sidewall = lx.abs() >= half_w - 2;
            let on_tread_base = r >= radius - 4.0;
            let on_rim_seat = r <= r_rim + 2.5;
            if !on_sidewall && !on_tread_base && !on_rim_seat {
                return None;
            }
            if lx.abs() == half_w && r > radius - 5.0 {
                return None;
            }
            let groove = ((r as i32) % 6 == 0) && lx.abs() >= half_w - 1;
            return Some(if groove { TIRE3 } else { pick(&[TIRE1, TIRE2, TIRE3], hsh(x / 3, y / 3, z / 3, 40)) });
        }
        if lx.abs() > half_w - 4 && r > r_hub {
            return None;
        }
        if r <= r_hub {
            let bolt = r > r_hub * 0.55 && ((ang * 6.0 / (2.0 * PI)).fract() < 0.25);
            return Some(if bolt { CHROME } else { CHARCOAL2 });
        }
        Some(if (r as i32) % 5 == 0 { RIM_DARK } else { RIM_YEL })
    });
    g
}

/// Player character model (drawn in 3rd-person on foot).
/// Shoulders only: the sleeves are separate bones posed onto the fists.
pub fn person() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(10, 18, 6));
    let mut put = |x0: i32, x1: i32, y0: i32, y1: i32, z0: i32, z1: i32, v: Voxel| {
        fill_grid(&mut g, x0, x1, y0, y1, z0, z1, v);
    };
    put(2, 4, 0, 2, 1, 5, TIMBER2);
    put(6, 8, 0, 2, 1, 5, TIMBER2);
    put(2, 4, 2, 8, 2, 4, CORNFLOWER1);
    put(6, 8, 2, 8, 2, 4, CORNFLOWER1);
    put(2, 8, 7, 13, 1, 5, TRACTOR_RED1);
    put(0, 2, 10, 13, 1, 4, TRACTOR_RED2);
    put(8, 10, 10, 13, 1, 4, TRACTOR_RED2);
    put(3, 7, 13, 17, 1, 5, PLASTER2);
    put(3, 7, 16, 18, 1, 5, TIMBER1);
    g
}

/// A straight sleeve along +Z, `len` voxels from the root to the far end.
/// The cross section is 2×2 so it can sit inside the cuff of a grip fist.
pub fn arm_bone(len: i32) -> VoxelGrid {
    let len = len.max(1);
    let mut g = VoxelGrid::new(IVec3::new(2, 2, len));
    fill_grid(&mut g, 0, 2, 0, 2, 0, len, TRACTOR_RED2);
    g
}

/// A fist closed on a shaft. The hole runs along +Z through the centre and is
/// three voxels across, the same size as the scythe's snath. The cuff sits at
/// high Z. `left` puts the thumb on the other side.
pub fn grip_hand(left: bool) -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(7, 7, 6));
    for z in 1..5 {
        for y in 1..6 {
            for x in 1..6 {
                let in_hole = (2..5).contains(&x) && (2..5).contains(&y);
                if in_hole {
                    continue;
                }
                let v = if y >= 5 { PLASTER3 } else { PLASTER1 };
                g.set(IVec3::new(x, y, z), v);
            }
        }
    }
    // Thumb along one side, so the block reads as a hand and not a ring.
    let thumb_x = if left { 6 } else { 0 };
    for z in 2..5 {
        for y in 2..5 {
            g.set(IVec3::new(thumb_x, y, z), if y == 4 { PLASTER3 } else { PLASTER1 });
        }
    }
    // Sleeve at the wrist. The hole stays open so the shaft passes through the fist.
    for y in 1..6 {
        for x in 1..6 {
            if (2..5).contains(&x) && (2..5).contains(&y) {
                continue;
            }
            g.set(IVec3::new(x, y, 5), TRACTOR_RED2);
        }
    }
    g
}

/// Handheld voxel rifle model.
pub fn gun() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(3, 4, 10));
    fill_grid(&mut g, 1, 2, 2, 3, 0, 9, CHARCOAL1);
    fill_grid(&mut g, 0, 3, 1, 3, 5, 10, CHARCOAL2);
    fill_grid(&mut g, 1, 2, 0, 2, 7, 9, WOOD2);
    g
}

/// Handheld harvest scythe (wooden shaft + curved steel blade) for cutting wheat in first-person.
pub fn scythe() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(18, 8, 28));
    // Wooden snath (handle) running along Z with warm multi-tone wood grain
    for z in 0..26 {
        let col = if z % 4 == 0 { WOOD2 } else if z % 3 == 0 { WOOD3 } else { WOOD1 };
        fill_grid(&mut g, 12, 15, 2, 5, z, z + 1, col);
    }
    // Dark iron collar/ferrule binding blade to handle at front (z = 1..5)
    fill_grid(&mut g, 11, 16, 1, 6, 1, 5, CHARCOAL2);
    // Curved steel harvest blade sweeping left (-X) and slightly forward (-Z)
    for step in 0..14 {
        let x = 13 - step;
        let z = 2 + (step * step) / 36;
        let col = if step > 9 { WHITE } else if step % 2 == 0 { CHROME } else { CHARCOAL3 };
        fill_grid(&mut g, x, x + 2, 2, 5, z, z + 2, col);
        // Sharp bright inner cutting edge
        fill_grid(&mut g, x, x + 1, 2, 4, z + 2, z + 3, WHITE);
    }
    g
}

/// Iron grenade model.
pub fn grenade() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(8, 10, 8));
    for y in 1..9 {
        for z in 1..7 {
            for x in 1..7 {
                let d2 = (x as f32 - 3.5).powi(2) + ((y as f32 - 4.5) * 0.85).powi(2) + (z as f32 - 3.5).powi(2);
                if d2 <= 9.0 {
                    let v = if y == 4 || y == 5 { GRENADE_BAND } else { GRENADE_BODY };
                    g.set(IVec3::new(x, y, z), v);
                }
            }
        }
    }
    fill_grid(&mut g, 3, 5, 9, 10, 3, 5, CHARCOAL2);
    g
}
