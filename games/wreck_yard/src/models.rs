//! The things that move, each built cube by cube: the tractor, the person, the gun
//! and the grenade.

use voxel_engine::{IVec3, Palette, Voxel, VoxelGrid};

const BODY: Voxel = 30;
const BODY_DARK: Voxel = 31;
const TYRE: Voxel = 32;
const HUB: Voxel = 33;
const GLASS: Voxel = 34;
const METAL: Voxel = 35;
const LAMP: Voxel = 36;
const SKIN: Voxel = 40;
const SHIRT: Voxel = 41;
const TROUSERS: Voxel = 42;
const HAIR: Voxel = 43;
const BOOTS: Voxel = 44;
const GUNMETAL: Voxel = 45;
const GRIP: Voxel = 46;
const SHELL: Voxel = 47;
const SHELL_BAND: Voxel = 48;

pub fn setup_palette(p: &mut Palette) {
    // Hardness 2: bullets, grenades and collisions can all knock cubes off these.
    for (v, rgb) in [
        (BODY, [52, 142, 70]),
        (BODY_DARK, [38, 110, 54]),
        (TYRE, [34, 34, 38]),
        (HUB, [236, 196, 60]),
        (GLASS, [150, 206, 232]),
        (METAL, [128, 132, 140]),
        (LAMP, [250, 236, 150]),
        (SKIN, [236, 190, 150]),
        (SHIRT, [206, 70, 58]),
        (TROUSERS, [52, 70, 128]),
        (HAIR, [70, 46, 30]),
        (BOOTS, [48, 38, 34]),
        (GUNMETAL, [56, 58, 66]),
        (GRIP, [120, 84, 52]),
        (SHELL, [58, 84, 60]),
        (SHELL_BAND, [230, 190, 60]),
    ] {
        p.set(v, rgb, 2);
    }
}

fn fill(g: &mut VoxelGrid, x: std::ops::RangeInclusive<i32>, y: std::ops::RangeInclusive<i32>, z: std::ops::RangeInclusive<i32>, v: Voxel) {
    for yy in y {
        for zz in z.clone() {
            for xx in x.clone() {
                g.set(IVec3::new(xx, yy, zz), v);
            }
        }
    }
}

/// A wheel standing in the YZ plane: black tyre with tread lugs, yellow hub with
/// grey spokes, so it can be seen turning.
fn wheel(g: &mut VoxelGrid, x: std::ops::RangeInclusive<i32>, centre_y: i32, centre_z: i32, radius: i32) {
    for y in (centre_y - radius)..=(centre_y + radius) {
        for z in (centre_z - radius)..=(centre_z + radius) {
            let (dy, dz) = ((y - centre_y) as f32, (z - centre_z) as f32);
            let r = (dy * dy + dz * dz).sqrt();
            if r > radius as f32 + 0.3 {
                continue;
            }
            // Eight slices around the axle; every other one carries a tread lug.
            let slice = ((dy.atan2(dz) / std::f32::consts::TAU + 1.0) * 8.0) as i32 % 2;
            let rim = r > radius as f32 - 0.8;
            if rim && slice == 1 {
                continue;
            }
            let v = if r > radius as f32 - 3.0 {
                TYRE
            } else if dy.abs() < 1.0 || dz.abs() < 1.0 {
                METAL
            } else {
                HUB
            };
            for xx in x.clone() {
                g.set(IVec3::new(xx, y, z), v);
            }
        }
    }
}

/// One of the two big back wheels, on its own so that it can turn. The axle runs along X
/// through the middle of the grid.
pub fn rear_wheel() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(6, 19, 19));
    wheel(&mut g, 0..=5, 9, 9, 9);
    g
}

/// One of the two small front wheels.
pub fn front_wheel() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(4, 11, 11));
    wheel(&mut g, 0..=3, 5, 5, 5);
    g
}

/// Where the wheels sit, measured from the middle of the tractor's underside:
/// (centre of the wheel, is it a big back wheel).
pub const WHEELS: [(voxel_engine::Vec3, bool); 4] = [
    (voxel_engine::Vec3::new(-8.0, 5.5, -14.5), false),
    (voxel_engine::Vec3::new(8.0, 5.5, -14.5), false),
    (voxel_engine::Vec3::new(-10.0, 9.5, 11.5), true),
    (voxel_engine::Vec3::new(10.0, 9.5, 11.5), true),
];

/// Tractor size in cubes: 26 wide, 30 tall, 46 long. It faces -Z.
pub const TRACTOR_SIZE: IVec3 = IVec3::new(26, 30, 46);

/// The tractor without its wheels, which are separate models that roll and steer.
pub fn tractor_body() -> VoxelGrid {
    let mut g = VoxelGrid::new(TRACTOR_SIZE);
    // Frame and engine cover.
    fill(&mut g, 7..=18, 6..=11, 2..=43, BODY_DARK);
    fill(&mut g, 8..=17, 12..=19, 2..=23, BODY);
    fill(&mut g, 9..=16, 13..=18, 1..=1, METAL); // grille
    fill(&mut g, 8..=9, 16..=17, 1..=1, LAMP);
    fill(&mut g, 16..=17, 16..=17, 1..=1, LAMP);
    fill(&mut g, 15..=16, 20..=27, 6..=7, METAL); // exhaust
    // Cab: floor, corner posts, glass, roof.
    fill(&mut g, 6..=19, 12..=12, 24..=42, BODY_DARK);
    fill(&mut g, 6..=19, 13..=18, 24..=42, BODY);
    fill(&mut g, 7..=18, 13..=18, 25..=41, 0);
    fill(&mut g, 6..=19, 19..=27, 24..=42, GLASS);
    fill(&mut g, 7..=18, 19..=27, 25..=41, 0);
    for (x, z) in [(6, 24), (19, 24), (6, 42), (19, 42)] {
        fill(&mut g, x..=x, 13..=28, z..=z, BODY);
    }
    fill(&mut g, 5..=20, 28..=29, 23..=43, BODY_DARK);
    fill(&mut g, 10..=15, 13..=17, 34..=38, METAL); // seat
    // Mudguards over the big wheels.
    fill(&mut g, 0..=5, 19..=20, 25..=44, BODY);
    fill(&mut g, 20..=25, 19..=20, 25..=44, BODY);
    fill(&mut g, 6..=19, 8..=10, 33..=35, METAL); // back axle
    fill(&mut g, 6..=19, 4..=6, 7..=9, METAL); // front axle
    g
}

/// A person 18 cubes tall, facing -Z.
pub fn person() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(8, 18, 4));
    fill(&mut g, 2..=3, 0..=1, 0..=3, BOOTS);
    fill(&mut g, 4..=5, 0..=1, 0..=3, BOOTS);
    fill(&mut g, 2..=5, 2..=7, 1..=3, TROUSERS);
    fill(&mut g, 2..=5, 8..=12, 1..=3, SHIRT);
    fill(&mut g, 0..=1, 9..=12, 1..=3, SHIRT); // sleeves
    fill(&mut g, 6..=7, 9..=12, 1..=3, SHIRT);
    fill(&mut g, 0..=1, 6..=8, 1..=3, SKIN); // hands
    fill(&mut g, 6..=7, 6..=8, 1..=3, SKIN);
    fill(&mut g, 2..=5, 13..=16, 0..=3, SKIN); // head
    fill(&mut g, 2..=5, 17..=17, 0..=3, HAIR);
    fill(&mut g, 2..=5, 14..=16, 3..=3, HAIR);
    g.set(IVec3::new(2, 15, 0), BOOTS); // eyes
    g.set(IVec3::new(5, 15, 0), BOOTS);
    g
}

/// A stubby rifle pointing along -Z.
pub fn gun() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(2, 4, 12));
    fill(&mut g, 0..=1, 2..=3, 4..=11, GUNMETAL); // body
    fill(&mut g, 0..=1, 3..=3, 0..=3, GUNMETAL); // barrel
    fill(&mut g, 0..=1, 0..=1, 8..=9, GRIP);
    fill(&mut g, 0..=1, 1..=1, 10..=11, GRIP); // stock
    g
}

pub fn grenade() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(2, 3, 2));
    fill(&mut g, 0..=1, 0..=1, 0..=1, SHELL);
    fill(&mut g, 0..=1, 2..=2, 0..=1, SHELL_BAND);
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_built_from_many_cubes() {
        let tractor = tractor_body().solid_count() + 2 * rear_wheel().solid_count() + 2 * front_wheel().solid_count();
        assert!(tractor > 4_000, "{tractor}");
        assert!(person().solid_count() > 200);
        assert!(gun().solid_count() > 30);
    }

    #[test]
    fn the_cab_is_hollow_and_the_wheels_are_separate() {
        let t = tractor_body();
        assert_eq!(t.get(IVec3::new(12, 22, 30)), 0, "cab interior");
        assert_eq!(t.get(IVec3::new(6, 22, 30)), GLASS);
        assert_eq!(t.get(IVec3::new(2, 0, 34)), 0, "no wheel baked into the body");
        // Wheels are round, touch the bottom of their grid, and are not the same all
        // the way round, so turning shows.
        for w in [rear_wheel(), front_wheel()] {
            let (mid, top) = (w.size.z / 2, w.size.y - 1);
            assert_ne!(w.get(IVec3::new(0, 0, mid)), 0);
            assert_eq!(w.get(IVec3::new(0, 0, 0)), 0, "corner of a round wheel");
            assert_eq!(w.get(IVec3::new(0, mid, mid)), METAL);
            assert_eq!(w.get(IVec3::new(0, mid + 1, mid + 1)), HUB);
            assert_ne!(w.get(IVec3::new(0, top, mid)), w.get(IVec3::new(0, top - 1, mid + 4)), "tread");
        }
    }
}
