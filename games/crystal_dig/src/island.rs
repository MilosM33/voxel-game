//! Builds the floating island: grass over earth over rock, with crystals buried inside.

use voxel_engine::{IVec3, Palette, Vec3, Voxel, World, UNBREAKABLE};

pub const GRASS: Voxel = 1;
pub const DIRT: Voxel = 2;
/// Too hard to dig by hand; bombs break it.
pub const ROCK: Voxel = 3;
/// Nothing breaks it.
pub const BEDROCK: Voxel = 4;
pub const CRYSTAL: Voxel = 5;
/// Pale patch on the surface straight above a buried crystal.
pub const MARKER: Voxel = 6;

/// Crystals hidden in every island.
pub const CRYSTALS: usize = 12;
/// How many of them sit sealed in rock, out of reach of digging alone.
const DEEP_CRYSTALS: usize = 7;
/// Crystals are kept at least this far apart, so each needs its own trip.
const CRYSTAL_SPACING: i32 = 9;

/// Half-size of the player's collision box.
pub const PLAYER_HALF: Vec3 = Vec3::new(0.3, 0.9, 0.3);

pub fn setup_palette(palette: &mut Palette) {
    palette.set(GRASS, [88, 168, 72], 1);
    palette.set(DIRT, [134, 96, 62], 1);
    palette.set(ROCK, [118, 122, 132], 3);
    palette.set(BEDROCK, [46, 46, 56], UNBREAKABLE);
    palette.set(CRYSTAL, [80, 225, 240], 1);
    palette.set(MARKER, [214, 196, 240], 1);
}

/// Repeatable pseudo-random number in 0..1.
fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343)
        ^ (y as u32).wrapping_mul(0xd816_3841)
        ^ (z as u32).wrapping_mul(0xcb1a_b31f)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Smooth 2D noise in 0..1: random values on a grid, blended between grid points.
fn noise(x: f32, z: f32, seed: u32) -> f32 {
    let (x0, z0) = (x.floor(), z.floor());
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (tx, tz) = (smooth(x - x0), smooth(z - z0));
    let at = |dx: i32, dz: i32| hash(x0 as i32 + dx, 0, z0 as i32 + dz, seed);
    let near = at(0, 0) + (at(1, 0) - at(0, 0)) * tx;
    let far = at(0, 1) + (at(1, 1) - at(0, 1)) * tx;
    near + (far - near) * tz
}

/// Fills an empty world with an island and returns where the player should stand
/// (the centre of their collision box).
pub fn generate(world: &mut World, seed: u32) -> Vec3 {
    let size = world.size();
    let centre = Vec3::new(size.x as f32 * 0.5, 0.0, size.z as f32 * 0.5);
    let half_width = size.x.min(size.z) as f32 * 0.5;
    let surface = size.y as f32 * 0.625;
    // Height of the top voxel and thickness of the earth layer per column; -1 where there is no land.
    let mut tops = vec![-1i32; (size.x * size.z) as usize];
    let mut earth = vec![0i32; (size.x * size.z) as usize];
    let column = |x: i32, z: i32| (x + z * size.x) as usize;

    for z in 0..size.z {
        for x in 0..size.x {
            let (fx, fz) = (x as f32, z as f32);
            let from_centre = Vec3::new(fx + 0.5, 0.0, fz + 0.5).distance(centre);
            // A wobbly coastline that always stays 4 voxels inside the world.
            let radius = half_width - 10.0 + 6.0 * noise(fx / 12.0, fz / 12.0, seed);
            let d = from_centre / radius;
            if d >= 1.0 {
                continue;
            }
            let hills = 9.0 * noise(fx / 20.0, fz / 20.0, seed + 1) + 3.0 * noise(fx / 7.0, fz / 7.0, seed + 2);
            let top = (surface + hills * (1.0 - d * d)) as i32;
            // The underside tapers to a point below the middle.
            let depth = 3.0 + surface * 0.75 * (1.0 - d).powf(0.7) + 4.0 * noise(fx / 9.0, fz / 9.0, seed + 3);
            let bottom = ((surface - depth) as i32).max(1);
            let earth_depth = 3 + (5.0 * noise(fx / 10.0, fz / 10.0, seed + 4)) as i32;
            for y in bottom..=top {
                let voxel = if y == top {
                    GRASS
                } else if y >= top - earth_depth {
                    DIRT
                } else {
                    ROCK
                };
                world.set(IVec3::new(x, y, z), voxel);
            }
            tops[column(x, z)] = top;
            earth[column(x, z)] = earth_depth;
        }
    }

    // An unbreakable heart, so the island can never be blasted away completely.
    let heart = Vec3::new(centre.x, surface * 0.6, centre.z);
    let core = heart.floor().as_ivec3();
    for y in -4..=4 {
        for z in -4..=4 {
            for x in -4..=4 {
                let p = core + IVec3::new(x, y, z);
                if world.is_solid(p) && (p.as_vec3() + 0.5).distance(heart) <= 4.0 {
                    world.set(p, BEDROCK);
                }
            }
        }
    }

    place_crystals(world, seed, &tops, &earth);

    let (cx, cz) = (size.x / 2, size.z / 2);
    let ground = tops[column(cx, cz)];
    Vec3::new(cx as f32 + 0.5, (ground + 1) as f32 + PLAYER_HALF.y + 0.01, cz as f32 + 0.5)
}

fn place_crystals(world: &mut World, seed: u32, tops: &[i32], earth: &[i32]) {
    const SIDES: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
    let size = world.size();
    let mut placed: Vec<IVec3> = Vec::new();
    let mut deep = 0;
    // Try random columns until every crystal has a home. The limit only guards against a
    // world too small to hold them.
    for attempt in 0..200_000 {
        if placed.len() == CRYSTALS {
            break;
        }
        let pick = |salt: i32| hash(attempt, salt, 0, seed ^ 0x00c0_ffee);
        let x = 8 + (pick(0) * (size.x - 16) as f32) as i32;
        let z = 8 + (pick(1) * (size.z - 16) as f32) as i32;
        let col = (x + z * size.x) as usize;
        let (top, earth_depth) = (tops[col], earth[col]);
        if top < 0 || placed.iter().any(|c| (c.x - x).abs().max((c.z - z).abs()) < CRYSTAL_SPACING) {
            continue;
        }
        let shallow = placed.len() - deep;
        let want_deep = deep < DEEP_CRYSTALS && (shallow >= CRYSTALS - DEEP_CRYSTALS || attempt % 2 == 0);
        let p = if want_deep {
            // One or two voxels of rock above it: a bomb in the bottom of a dug shaft reaches it.
            IVec3::new(x, top - earth_depth - 2 - (pick(2) * 2.0) as i32, z)
        } else {
            IVec3::new(x, top - 1 - (pick(3) * (earth_depth - 1) as f32) as i32, z)
        };
        let fits = if want_deep {
            world.get(p) == ROCK && SIDES.iter().all(|&s| world.get(p + s) == ROCK)
        } else {
            world.get(p) == DIRT && SIDES.iter().all(|&s| world.is_solid(p + s))
        };
        if !fits {
            continue;
        }
        world.set(p, CRYSTAL);
        world.set(IVec3::new(x, top, z), MARKER);
        placed.push(p);
        deep += want_deep as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::overlaps_solid;

    const NEIGHBOURS: [IVec3; 6] =
        [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];

    fn island(seed: u32) -> (World, Vec3) {
        let mut w = World::new(IVec3::new(3, 2, 3));
        let spawn = generate(&mut w, seed);
        (w, spawn)
    }

    fn all_voxels(w: &World) -> impl Iterator<Item = IVec3> {
        let s = w.size();
        (0..s.y).flat_map(move |y| (0..s.z).flat_map(move |z| (0..s.x).map(move |x| IVec3::new(x, y, z))))
    }

    fn crystals(w: &World) -> Vec<IVec3> {
        all_voxels(w).filter(|&p| w.get(p) == CRYSTAL).collect()
    }

    #[test]
    fn generates_exact_crystal_count() {
        for seed in [1, 2, 3, 99] {
            assert_eq!(crystals(&island(seed).0).len(), CRYSTALS, "seed {seed}");
        }
    }

    #[test]
    fn crystals_are_buried() {
        let (w, _) = island(1);
        for c in crystals(&w) {
            assert!(NEIGHBOURS.iter().all(|&n| w.is_solid(c + n)), "crystal {c} is exposed");
        }
    }

    #[test]
    fn some_crystals_need_bombs() {
        let (w, _) = island(1);
        let deep = crystals(&w)
            .into_iter()
            .filter(|&c| NEIGHBOURS.iter().all(|&n| matches!(w.get(c + n), ROCK | BEDROCK | CRYSTAL)))
            .count();
        assert!(deep >= 3, "only {deep} crystals are sealed in rock");
    }

    #[test]
    fn every_crystal_has_a_marker_on_the_surface_above() {
        let (w, _) = island(1);
        for c in crystals(&w) {
            let top = (0..w.size().y).rev().find(|&y| w.is_solid(IVec3::new(c.x, y, c.z))).unwrap();
            assert_eq!(w.get(IVec3::new(c.x, top, c.z)), MARKER);
            assert!(top > c.y);
        }
    }

    #[test]
    fn spawn_is_free_and_on_ground() {
        let (w, spawn) = island(1);
        assert!(!overlaps_solid(&w, spawn, PLAYER_HALF));
        assert!(overlaps_solid(&w, spawn - Vec3::Y * 0.2, PLAYER_HALF));
    }

    #[test]
    fn deterministic() {
        let (a, _) = island(1);
        let (b, _) = island(1);
        let (c, _) = island(2);
        assert!(all_voxels(&a).all(|p| a.get(p) == b.get(p)));
        assert!(all_voxels(&a).any(|p| a.get(p) != c.get(p)));
    }

    #[test]
    fn island_floats() {
        let (w, _) = island(1);
        let s = w.size();
        for p in all_voxels(&w) {
            let edge = p.x < 4 || p.z < 4 || p.x >= s.x - 4 || p.z >= s.z - 4 || p.y == 0;
            assert!(!edge || !w.is_solid(p), "solid voxel at the world edge: {p}");
        }
        assert!(all_voxels(&w).filter(|&p| w.is_solid(p)).count() > 20_000);
    }
}
