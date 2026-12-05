//! Builds the yard: flat ground with a barn, brick walls, a fence, a water tower,
//! trees, crates and one steel post. Everything is made of single cubes.

use voxel_engine::{IVec3, Palette, Vec3, Voxel, World, EMPTY, UNBREAKABLE};

pub const GRASS: [Voxel; 3] = [1, 2, 3];
pub const DIRT: Voxel = 4;
pub const STONE: Voxel = 5;
pub const PLANK: Voxel = 6;
pub const PLANK_DARK: Voxel = 7;
pub const BRICK: Voxel = 8;
pub const BRICK_DARK: Voxel = 9;
pub const MORTAR: Voxel = 10;
pub const ROOF: Voxel = 11;
pub const ROOF_DARK: Voxel = 12;
pub const STEEL: Voxel = 14;
pub const LEAF: Voxel = 15;
pub const LEAF_DARK: Voxel = 16;
pub const TRUNK: Voxel = 17;
pub const HAY: Voxel = 18;
pub const HAY_DARK: Voxel = 19;
pub const CRATE: Voxel = 20;
pub const CRATE_EDGE: Voxel = 21;
pub const TANK: Voxel = 22;
pub const TANK_BAND: Voxel = 23;

/// World size in chunks: 384 x 96 x 384 cubes.
pub const WORLD_CHUNKS: IVec3 = IVec3::new(12, 3, 12);
/// Height of the top layer of ground cubes.
pub const GROUND_TOP: i32 = 16;
/// First layer above the ground, where things stand.
pub const FLOOR: i32 = GROUND_TOP + 1;

/// What breaks what: bullets and the tractor break up to 2, grenades up to 3.
pub const SOFT: u8 = 1;
pub const HARD: u8 = 2;
pub const GROUND: u8 = 3;

/// Where the tank of the water tower starts, for tests.
pub const TANK_BOTTOM: i32 = FLOOR + 38;

pub fn setup_palette(p: &mut Palette) {
    for (v, rgb) in [(GRASS[0], [96, 168, 78]), (GRASS[1], [86, 158, 72]), (GRASS[2], [108, 176, 84])] {
        p.set(v, rgb, GROUND);
    }
    p.set(DIRT, [142, 108, 72], GROUND);
    p.set(STONE, [120, 120, 126], GROUND);
    // The ground holds structures up and never falls itself.
    for v in [GRASS[0], GRASS[1], GRASS[2], DIRT, STONE] {
        p.set_anchor(v, true);
    }
    p.set(PLANK, [176, 122, 74], SOFT);
    p.set(PLANK_DARK, [150, 100, 60], SOFT);
    p.set(BRICK, [178, 84, 62], HARD);
    p.set(BRICK_DARK, [156, 70, 54], HARD);
    p.set(MORTAR, [206, 198, 184], HARD);
    p.set(ROOF, [168, 60, 52], SOFT);
    p.set(ROOF_DARK, [140, 48, 44], SOFT);
    p.set(STEEL, [70, 78, 92], UNBREAKABLE);
    p.set(LEAF, [62, 140, 62], SOFT);
    p.set(LEAF_DARK, [50, 120, 56], SOFT);
    p.set(TRUNK, [104, 76, 50], SOFT);
    p.set(HAY, [226, 196, 96], SOFT);
    p.set(HAY_DARK, [202, 170, 78], SOFT);
    p.set(CRATE, [190, 150, 96], SOFT);
    p.set(CRATE_EDGE, [132, 98, 58], SOFT);
    p.set(TANK, [228, 230, 232], HARD);
    p.set(TANK_BAND, [70, 120, 190], HARD);
}

/// Where the player starts (centre of their collision box) and where the tractor is parked.
pub fn player_start() -> Vec3 {
    Vec3::new(192.5, FLOOR as f32 + 9.01, 250.5)
}

pub fn tractor_start() -> Vec3 {
    Vec3::new(270.0, FLOOR as f32, 240.0)
}

/// Repeatable pseudo-random number in 0..1.
fn hash(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Sets every cube of a box (corners included) to what `pick` says; `EMPTY` clears.
fn fill(world: &mut World, min: IVec3, max: IVec3, pick: impl Fn(IVec3) -> Voxel) {
    for y in min.y..=max.y {
        for z in min.z..=max.z {
            for x in min.x..=max.x {
                let p = IVec3::new(x, y, z);
                world.set(p, pick(p));
            }
        }
    }
}

fn v(x: i32, y: i32, z: i32) -> IVec3 {
    IVec3::new(x, y, z)
}

/// Fills an empty world with the yard.
pub fn build(world: &mut World) {
    ground(world);
    barn(world);
    brick_walls(world);
    fence(world);
    water_tower(world, 90, 150);
    for (x, z) in [(60, 290), (120, 316), (252, 304), (322, 120), (40, 100), (284, 60), (336, 300)] {
        tree(world, x, z);
    }
    for (x, z) in [(232, 150), (242, 152), (236, 158), (120, 200), (160, 280), (300, 170)] {
        crate_box(world, v(x, FLOOR, z));
    }
    crate_box(world, v(236, FLOOR + 8, 152));
    // The one thing nothing can break.
    fill(world, v(300, FLOOR, 250), v(303, FLOOR + 23, 253), |_| STEEL);
}

fn ground(world: &mut World) {
    let size = world.size();
    fill(world, v(0, 0, 0), v(size.x - 1, GROUND_TOP, size.z - 1), |p| {
        if p.y < GROUND_TOP - 4 {
            STONE
        } else if p.y < GROUND_TOP {
            DIRT
        } else if (p.x - 192).abs() < 11 && p.z > 150 && hash(p.x, 0, p.z) > 0.2 {
            DIRT // a worn track up to the barn door
        } else {
            // Patches of three greens, so the ground reads as pixel art, not a flat fill.
            GRASS[(hash(p.x / 3, 1, p.z / 3) * 3.0) as usize % 3]
        }
    });
}

fn barn(world: &mut World) {
    let (x0, x1, z0, z1) = (150, 213, 110, 159);
    let (base, top) = (FLOOR, FLOOR + 29);
    let board = |p: IVec3| {
        if p.y == base || p.y == top || (p.x + p.z) / 3 % 2 == 0 {
            PLANK_DARK
        } else {
            PLANK
        }
    };
    // Four walls, two cubes thick.
    fill(world, v(x0, base, z0), v(x1, top, z0 + 1), board);
    fill(world, v(x0, base, z1 - 1), v(x1, top, z1), board);
    fill(world, v(x0, base, z0), v(x0 + 1, top, z1), board);
    fill(world, v(x1 - 1, base, z0), v(x1, top, z1), board);
    // Pitched roof with its ridge running front to back, overhanging by two cubes,
    // and the triangles of wall under it at both ends.
    for x in (x0 - 2)..=(x1 + 2) {
        let from_edge = (x - (x0 - 2)).min((x1 + 2) - x);
        let height = top + from_edge / 2;
        // Missing slats on the sunny side let shafts of light into the barn.
        let gap = |z: i32| (188..=206).contains(&x) && ((124..=128).contains(&z) || (133..=135).contains(&z) || (140..=144).contains(&z));
        fill(world, v(x, height, z0 - 2), v(x, height + 1, z1 + 2), |p| {
            if gap(p.z) {
                EMPTY
            } else if (p.z / 3 + p.y) % 2 == 0 {
                ROOF
            } else {
                ROOF_DARK
            }
        });
        if (x0..=x1).contains(&x) && height > top + 1 {
            fill(world, v(x, top + 1, z0), v(x, height - 1, z0 + 1), board);
            fill(world, v(x, top + 1, z1 - 1), v(x, height - 1, z1), board);
        }
    }
    // Door at the front, windows in the sides.
    fill(world, v(172, base, z1 - 1), v(191, base + 21, z1), |_| EMPTY);
    fill(world, v(x0, base + 11, 126), v(x0 + 1, base + 19, 135), |_| EMPTY);
    fill(world, v(x1 - 1, base + 11, 126), v(x1, base + 19, 135), |_| EMPTY);
    // Hay inside.
    let hay = |p: IVec3| if p.y % 4 == 0 || p.z % 6 == 0 { HAY_DARK } else { HAY };
    fill(world, v(154, base, 114), v(169, base + 7, 127), hay);
    fill(world, v(154, base + 8, 114), v(165, base + 13, 123), hay);
    fill(world, v(196, base, 114), v(209, base + 7, 123), hay);
}

fn brick_walls(world: &mut World) {
    let brick = |along: i32, y: i32| {
        let row = (y - FLOOR) / 3;
        if (y - FLOOR) % 3 == 2 || (along + row % 2 * 4) % 8 == 0 {
            MORTAR
        } else if hash(along / 8 + row % 2, row, 7) > 0.5 {
            BRICK
        } else {
            BRICK_DARK
        }
    };
    fill(world, v(240, FLOOR, 200), v(329, FLOOR + 19, 202), |p| brick(p.x, p.y));
    fill(world, v(327, FLOOR, 203), v(329, FLOOR + 19, 262), |p| brick(p.z, p.y));
}

fn fence(world: &mut World) {
    for x in 60..=140 {
        if x % 10 == 0 {
            fill(world, v(x, FLOOR, 236), v(x + 1, FLOOR + 11, 237), |_| TRUNK);
        }
        for rail in [FLOOR + 4, FLOOR + 5, FLOOR + 9, FLOOR + 10] {
            world.set(v(x, rail, 236), PLANK);
        }
    }
}

fn water_tower(world: &mut World, cx: i32, cz: i32) {
    let deck = TANK_BOTTOM - 2;
    // Four wooden legs with a ring of braces half way up.
    for (dx, dz) in [(-10, -10), (8, -10), (-10, 8), (8, 8)] {
        fill(world, v(cx + dx, FLOOR, cz + dz), v(cx + dx + 2, deck - 1, cz + dz + 2), |_| TRUNK);
    }
    let mid = FLOOR + 17;
    for (a, b) in [(v(-10, 0, -10), v(10, 1, -9)), (v(-10, 0, 9), v(10, 1, 10)), (v(-10, 0, -10), v(-9, 1, 10)), (v(9, 0, -10), v(10, 1, 10))] {
        fill(world, v(cx + a.x, mid + a.y, cz + a.z), v(cx + b.x, mid + b.y, cz + b.z), |_| PLANK_DARK);
    }
    fill(world, v(cx - 13, deck, cz - 13), v(cx + 12, deck + 1, cz + 12), |_| PLANK);
    // A hollow round tank with a blue band and a pointed roof.
    let around = |p: IVec3| Vec3::new(p.x as f32 + 0.5 - cx as f32, 0.0, p.z as f32 + 0.5 - cz as f32).length();
    let (bottom, top) = (TANK_BOTTOM, TANK_BOTTOM + 17);
    fill(world, v(cx - 12, bottom, cz - 12), v(cx + 12, top, cz + 12), |p| {
        let r = around(p);
        let shell = r <= 12.0 && (r > 10.0 || p.y == bottom || p.y == top);
        match (shell, (bottom + 7..=bottom + 9).contains(&p.y)) {
            (false, _) => EMPTY,
            (true, true) => TANK_BAND,
            (true, false) => TANK,
        }
    });
    for layer in 0..6 {
        let y = top + 1 + layer;
        let radius = 12.0 - layer as f32 * 2.0;
        fill(world, v(cx - 12, y, cz - 12), v(cx + 12, y, cz + 12), |p| {
            if around(p) <= radius {
                ROOF
            } else {
                EMPTY
            }
        });
    }
}

fn tree(world: &mut World, cx: i32, cz: i32) {
    fill(world, v(cx - 2, FLOOR, cz - 2), v(cx + 1, FLOOR + 22, cz + 1), |_| TRUNK);
    let centre = Vec3::new(cx as f32, FLOOR as f32 + 28.0, cz as f32);
    fill(world, v(cx - 11, FLOOR + 17, cz - 11), v(cx + 10, FLOOR + 39, cz + 10), |p| {
        let from_centre = (p.as_vec3() + 0.5 - centre) * Vec3::new(1.0, 1.15, 1.0);
        if from_centre.length() > 10.5 {
            // keep the trunk where it pokes into the box
            if (cx - 2..=cx + 1).contains(&p.x) && (cz - 2..=cz + 1).contains(&p.z) && p.y <= FLOOR + 22 {
                TRUNK
            } else {
                EMPTY
            }
        } else if hash(p.x / 2, p.y / 2, p.z / 2) > 0.45 {
            LEAF
        } else {
            LEAF_DARK
        }
    });
}

fn crate_box(world: &mut World, min: IVec3) {
    fill(world, min, min + 7, |p| {
        let d = p - min;
        let on_edge = [d.x, d.y, d.z].iter().filter(|&&c| c == 0 || c == 7).count() >= 2;
        if on_edge {
            CRATE_EDGE
        } else {
            CRATE
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::find_detached;

    fn yard() -> (World, Palette) {
        let mut palette = Palette::new();
        setup_palette(&mut palette);
        let mut world = World::new(WORLD_CHUNKS);
        build(&mut world);
        (world, palette)
    }

    fn count(world: &World, wanted: &[Voxel]) -> usize {
        let s = world.size();
        let mut n = 0;
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    n += wanted.contains(&world.get(v(x, y, z))) as usize;
                }
            }
        }
        n
    }

    #[test]
    fn everything_in_the_yard_is_made_of_many_cubes() {
        let (w, _) = yard();
        assert!(count(&w, &[PLANK, PLANK_DARK]) > 10_000, "barn");
        assert!(count(&w, &[BRICK, BRICK_DARK, MORTAR]) > 5_000, "walls");
        assert!(count(&w, &[TANK, TANK_BAND]) > 1_500, "water tank");
        assert!(count(&w, &[LEAF, LEAF_DARK]) > 20_000, "trees");
        assert!(count(&w, &[ROOF, ROOF_DARK]) > 5_000, "roof");
        assert_eq!(count(&w, &[STEEL]), 4 * 4 * 24);
    }

    #[test]
    fn nothing_is_loose_to_begin_with() {
        let (w, p) = yard();
        let s = w.size();
        let mut seeds = Vec::new();
        for y in FLOOR..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    if (x + y + z) % 3 == 0 && w.is_solid(v(x, y, z)) {
                        seeds.push(v(x, y, z));
                    }
                }
            }
        }
        assert!(seeds.len() > 10_000);
        let loose = find_detached(&w, &p, &seeds, 60_000);
        assert!(loose.is_empty(), "{} loose parts, first at {:?}", loose.len(), loose[0][0]);
    }

    #[test]
    fn the_barn_can_be_walked_into_and_lets_light_in() {
        let (w, _) = yard();
        // door
        assert!(!w.is_solid(v(180, FLOOR + 5, 159)) && !w.is_solid(v(180, FLOOR + 5, 158)));
        // inside, in front of the door
        assert!(!w.is_solid(v(180, FLOOR + 5, 140)));
        // a gap in the roof above the floor
        let roof_hits = (FLOOR + 29..96).filter(|&y| w.is_solid(v(196, y, 127))).count();
        assert_eq!(roof_hits, 0);
        assert!((FLOOR + 29..96).any(|y| w.is_solid(v(196, y, 131))));
    }

    #[test]
    fn start_positions_are_clear() {
        let (w, _) = yard();
        let half = Vec3::new(2.5, 9.0, 2.5);
        assert!(!voxel_engine::overlaps_solid(&w, player_start(), half));
        assert!(voxel_engine::overlaps_solid(&w, player_start() - Vec3::Y * 0.2, half));
        let t = tractor_start();
        assert!(!voxel_engine::overlaps_solid(&w, t + Vec3::Y * 15.5, Vec3::new(24.0, 15.0, 24.0)));
    }

    #[test]
    fn the_same_yard_every_time() {
        let (a, _) = yard();
        let (b, _) = yard();
        let s = a.size();
        for y in (0..s.y).step_by(3) {
            for z in (0..s.z).step_by(3) {
                for x in (0..s.x).step_by(3) {
                    assert_eq!(a.get(v(x, y, z)), b.get(v(x, y, z)));
                }
            }
        }
    }
}
