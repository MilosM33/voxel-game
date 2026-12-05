//! Unified colour and durability palette for the farm world, HD tractor, and player models.

use voxel_engine::{Palette, Voxel, UNBREAKABLE};

/// Hardness levels: bullets break up to 2, grenades and tractor rams up to 3.
pub const SOFT: u8 = 1;
pub const HARD: u8 = 2;
pub const GROUND: u8 = 3;

// Tractor materials (1..=15)
pub const RED: Voxel = 1;
pub const DARKRED: Voxel = 2;
pub const TIRE: Voxel = 3;
pub const RIM: Voxel = 4;
pub const HUB: Voxel = 5;
pub const STEEL: Voxel = 6;
pub const DARK: Voxel = 7;
pub const BLACK: Voxel = 8;
pub const GLASS: Voxel = 9;
pub const WHITE: Voxel = 10;
pub const LIGHT: Voxel = 11;
pub const ORANGE: Voxel = 12;
pub const TAIL: Voxel = 13;
pub const SEAT: Voxel = 14;
pub const CHROME: Voxel = 15;

// Farm world terrain & architecture (16..=80)
pub const GRASS1: Voxel = 16;
pub const GRASS2: Voxel = 17;
pub const GRASS3: Voxel = 18;
pub const GRASS_DRY: Voxel = 19;
pub const DIRT1: Voxel = 20;
pub const DIRT2: Voxel = 21;
pub const DIRT3: Voxel = 22;
pub const SOIL1: Voxel = 23;
pub const SOIL2: Voxel = 24;
pub const SOIL3: Voxel = 25;
pub const STONE1: Voxel = 26;
pub const STONE2: Voxel = 27;
pub const STONE3: Voxel = 28;
pub const MOSS: Voxel = 29;
pub const PLASTER: Voxel = 30;
pub const PLASTER2: Voxel = 31;
pub const TIMBER: Voxel = 32;
pub const WOOD1: Voxel = 33;
pub const WOOD2: Voxel = 34;
pub const WOOD3: Voxel = 35;
pub const ROOF1: Voxel = 36;
pub const ROOF2: Voxel = 37;
pub const ROOF3: Voxel = 38;
pub const BRICK1: Voxel = 39;
pub const BRICK2: Voxel = 40;
pub const MORTAR: Voxel = 41;
pub const SHUTTER: Voxel = 42;
pub const SHUTTER2: Voxel = 43;
pub const BARN1: Voxel = 44;
pub const BARN2: Voxel = 45;
pub const BARN3: Voxel = 46;
pub const SLATE1: Voxel = 47;
pub const SLATE2: Voxel = 48;
pub const SLATE3: Voxel = 49;
pub const METAL: Voxel = 50;
pub const METAL2: Voxel = 51;
pub const BARK1: Voxel = 52;
pub const BARK2: Voxel = 53;
pub const BIRCH: Voxel = 54;
pub const PINE1: Voxel = 55;
pub const PINE2: Voxel = 56;
pub const PINE3: Voxel = 57;
pub const LEAF1: Voxel = 58;
pub const LEAF2: Voxel = 59;
pub const LEAF3: Voxel = 60;
pub const LEAF_Y: Voxel = 61;
pub const WHEAT1: Voxel = 62;
pub const WHEAT2: Voxel = 63;
pub const WHEAT3: Voxel = 64;
pub const HAY: Voxel = 65;
pub const CABBAGE1: Voxel = 66;
pub const CABBAGE2: Voxel = 67;
pub const PUMPKIN: Voxel = 68;
pub const PUMPKIN2: Voxel = 69;
pub const WATER: Voxel = 70;
pub const WATER2: Voxel = 71;
pub const SAND: Voxel = 72;
pub const FLOWER_R: Voxel = 73;
pub const FLOWER_Y: Voxel = 74;
pub const FLOWER_W: Voxel = 75;
pub const FLOWER_P: Voxel = 76;
pub const CLOUD: Voxel = 77;
pub const CLOUD2: Voxel = 78;
pub const CLOTH: Voxel = 79;
pub const SKIN: Voxel = 80;
pub const BEDROCK: Voxel = 81;

// Player, gun, grenade & unbreakable (90..=99)
pub const PLAYER_SKIN: Voxel = 90;
pub const SHIRT: Voxel = 91;
pub const TROUSERS: Voxel = 92;
pub const HAIR: Voxel = 93;
pub const BOOTS: Voxel = 94;
pub const GUNMETAL: Voxel = 95;
pub const GRIP: Voxel = 96;
pub const SHELL: Voxel = 97;
pub const SHELL_BAND: Voxel = 98;
pub const UNBREAKABLE_STEEL: Voxel = 99;

// Extra architectural, interior, farmyard & nature detail materials (100..=121)
pub const COPPER: Voxel = 100;
pub const COPPER_PATINA: Voxel = 101;
pub const RUST1: Voxel = 102;
pub const RUST2: Voxel = 103;
pub const TERRACOTTA: Voxel = 104;
pub const TERRACOTTA2: Voxel = 105;
pub const FABRIC_R: Voxel = 106;
pub const FABRIC_B: Voxel = 107;
pub const FABRIC_W: Voxel = 108;
pub const FABRIC_G: Voxel = 109;
pub const WOOD_DARK: Voxel = 110;
pub const WOOD_PALE: Voxel = 111;
pub const LANTERN_GLOW: Voxel = 112;
pub const COAL: Voxel = 113;
pub const EMBER: Voxel = 114;
pub const SUNFLOWER: Voxel = 115;
pub const SUNFLOWER_CENTER: Voxel = 116;
pub const LAVENDER: Voxel = 117;
pub const BERRY: Voxel = 118;
pub const COBBLE1: Voxel = 119;
pub const COBBLE2: Voxel = 120;
pub const TARP_BLUE: Voxel = 121;

/// Converts linear RGB (as used in Blender's Principled BSDF) to display-ready sRGB bytes.
fn srgb(r: f32, g: f32, b: f32) -> [u8; 3] {
    let ch = |c: f32| -> u8 {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.2) - 0.055 };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    [ch(r), ch(g), ch(b)]
}

pub fn setup_palette(p: &mut Palette) {
    // Tractor materials (hardness 2: bullets, grenades, collisions can chip them)
    let tractor: &[(Voxel, (f32, f32, f32), u8)] = &[
        (RED, (0.78, 0.10, 0.08), HARD),
        (DARKRED, (0.45, 0.05, 0.04), HARD),
        (TIRE, (0.06, 0.06, 0.07), HARD),
        (RIM, (0.95, 0.74, 0.12), HARD),
        (HUB, (0.60, 0.45, 0.08), HARD),
        (STEEL, (0.25, 0.26, 0.28), HARD),
        (DARK, (0.11, 0.11, 0.12), HARD),
        (BLACK, (0.03, 0.03, 0.04), HARD),
        (GLASS, (0.45, 0.75, 0.92), SOFT),
        (WHITE, (0.92, 0.92, 0.90), SOFT),
        (LIGHT, (1.00, 0.90, 0.40), HARD),
        (ORANGE, (1.00, 0.45, 0.05), HARD),
        (TAIL, (0.90, 0.05, 0.05), HARD),
        (SEAT, (0.16, 0.15, 0.17), HARD),
        (CHROME, (0.70, 0.72, 0.75), HARD),
    ];
    for &(v, (r, g, b), h) in tractor {
        p.set(v, srgb(r, g, b), h);
    }

    // Ground & anchor materials
    let ground: &[(Voxel, (f32, f32, f32))] = &[
        (GRASS1, (0.30, 0.52, 0.18)),
        (GRASS2, (0.36, 0.60, 0.22)),
        (GRASS3, (0.24, 0.44, 0.15)),
        (GRASS_DRY, (0.55, 0.60, 0.25)),
        (DIRT1, (0.42, 0.30, 0.18)),
        (DIRT2, (0.36, 0.25, 0.15)),
        (DIRT3, (0.50, 0.37, 0.23)),
        (SOIL1, (0.28, 0.18, 0.10)),
        (SOIL2, (0.21, 0.13, 0.07)),
        (SOIL3, (0.33, 0.22, 0.13)),
        (SAND, (0.76, 0.68, 0.48)),
        (WATER, (0.16, 0.40, 0.60)),
        (WATER2, (0.22, 0.48, 0.68)),
        (BEDROCK, (0.32, 0.32, 0.35)),
    ];
    for &(v, (r, g, b)) in ground {
        p.set(v, srgb(r, g, b), GROUND);
        p.set_anchor(v, true);
    }

    // Structures, props, foliage, crops
    let world_mats: &[(Voxel, (f32, f32, f32), u8)] = &[
        (STONE1, (0.50, 0.50, 0.50), HARD),
        (STONE2, (0.40, 0.40, 0.42), HARD),
        (STONE3, (0.60, 0.59, 0.56), HARD),
        (MOSS, (0.30, 0.42, 0.18), SOFT),
        (PLASTER, (0.90, 0.86, 0.74), SOFT),
        (PLASTER2, (0.85, 0.80, 0.68), SOFT),
        (TIMBER, (0.26, 0.16, 0.08), SOFT),
        (WOOD1, (0.50, 0.33, 0.18), SOFT),
        (WOOD2, (0.42, 0.27, 0.14), SOFT),
        (WOOD3, (0.60, 0.42, 0.24), SOFT),
        (ROOF1, (0.62, 0.22, 0.14), SOFT),
        (ROOF2, (0.50, 0.16, 0.10), SOFT),
        (ROOF3, (0.70, 0.29, 0.18), SOFT),
        (BRICK1, (0.60, 0.25, 0.18), HARD),
        (BRICK2, (0.50, 0.20, 0.15), HARD),
        (MORTAR, (0.75, 0.72, 0.66), HARD),
        (SHUTTER, (0.16, 0.38, 0.22), SOFT),
        (SHUTTER2, (0.12, 0.30, 0.17), SOFT),
        (BARN1, (0.62, 0.11, 0.08), SOFT),
        (BARN2, (0.50, 0.08, 0.06), SOFT),
        (BARN3, (0.68, 0.15, 0.10), SOFT),
        (SLATE1, (0.25, 0.26, 0.30), HARD),
        (SLATE2, (0.19, 0.20, 0.24), HARD),
        (SLATE3, (0.30, 0.32, 0.36), HARD),
        (METAL, (0.66, 0.68, 0.70), HARD),
        (METAL2, (0.54, 0.56, 0.60), HARD),
        (BARK1, (0.30, 0.20, 0.12), SOFT),
        (BARK2, (0.23, 0.15, 0.09), SOFT),
        (BIRCH, (0.88, 0.87, 0.82), SOFT),
        (PINE1, (0.10, 0.30, 0.14), SOFT),
        (PINE2, (0.13, 0.36, 0.17), SOFT),
        (PINE3, (0.07, 0.23, 0.11), SOFT),
        (LEAF1, (0.22, 0.48, 0.14), SOFT),
        (LEAF2, (0.28, 0.56, 0.18), SOFT),
        (LEAF3, (0.17, 0.40, 0.12), SOFT),
        (LEAF_Y, (0.55, 0.62, 0.18), SOFT),
        (WHEAT1, (0.85, 0.70, 0.25), SOFT),
        (WHEAT2, (0.75, 0.60, 0.20), SOFT),
        (WHEAT3, (0.93, 0.81, 0.36), SOFT),
        (HAY, (0.80, 0.68, 0.30), SOFT),
        (CABBAGE1, (0.35, 0.62, 0.25), SOFT),
        (CABBAGE2, (0.52, 0.74, 0.36), SOFT),
        (PUMPKIN, (0.92, 0.48, 0.08), SOFT),
        (PUMPKIN2, (0.80, 0.38, 0.06), SOFT),
        (FLOWER_R, (0.85, 0.12, 0.15), SOFT),
        (FLOWER_Y, (0.98, 0.85, 0.15), SOFT),
        (FLOWER_W, (0.96, 0.96, 0.94), SOFT),
        (FLOWER_P, (0.75, 0.35, 0.75), SOFT),
        (CLOUD, (0.97, 0.97, 0.98), SOFT),
        (CLOUD2, (0.90, 0.92, 0.95), SOFT),
        (CLOTH, (0.20, 0.30, 0.60), SOFT),
        (SKIN, (0.86, 0.72, 0.48), SOFT),
    ];
    for &(v, (r, g, b), h) in world_mats {
        p.set(v, srgb(r, g, b), h);
    }

    // Player, gun, grenade
    for (v, rgb) in [
        (PLAYER_SKIN, [236, 190, 150]),
        (SHIRT, [206, 70, 58]),
        (TROUSERS, [52, 70, 128]),
        (HAIR, [70, 46, 30]),
        (BOOTS, [48, 38, 34]),
        (GUNMETAL, [56, 58, 66]),
        (GRIP, [120, 84, 52]),
        (SHELL, [58, 84, 60]),
        (SHELL_BAND, [230, 190, 60]),
    ] {
        p.set(v, rgb, HARD);
    }
    p.set(UNBREAKABLE_STEEL, [70, 78, 92], UNBREAKABLE);

    // Extra detail materials
    let detail_mats: &[(Voxel, (f32, f32, f32), u8)] = &[
        (COPPER, (0.72, 0.36, 0.18), HARD),
        (COPPER_PATINA, (0.28, 0.56, 0.48), HARD),
        (RUST1, (0.48, 0.20, 0.10), HARD),
        (RUST2, (0.36, 0.14, 0.08), HARD),
        (TERRACOTTA, (0.74, 0.34, 0.18), SOFT),
        (TERRACOTTA2, (0.60, 0.26, 0.14), SOFT),
        (FABRIC_R, (0.76, 0.16, 0.16), SOFT),
        (FABRIC_B, (0.18, 0.34, 0.66), SOFT),
        (FABRIC_W, (0.94, 0.92, 0.86), SOFT),
        (FABRIC_G, (0.22, 0.52, 0.28), SOFT),
        (WOOD_DARK, (0.20, 0.12, 0.06), SOFT),
        (WOOD_PALE, (0.72, 0.56, 0.36), SOFT),
        (LANTERN_GLOW, (1.00, 0.86, 0.32), SOFT),
        (COAL, (0.07, 0.07, 0.08), HARD),
        (EMBER, (0.98, 0.36, 0.06), SOFT),
        (SUNFLOWER, (0.98, 0.80, 0.10), SOFT),
        (SUNFLOWER_CENTER, (0.18, 0.10, 0.05), SOFT),
        (LAVENDER, (0.48, 0.30, 0.72), SOFT),
        (BERRY, (0.75, 0.10, 0.20), SOFT),
        (COBBLE1, (0.52, 0.50, 0.46), GROUND),
        (COBBLE2, (0.42, 0.40, 0.38), GROUND),
        (TARP_BLUE, (0.12, 0.36, 0.74), SOFT),
    ];
    for &(v, (r, g, b), h) in detail_mats {
        p.set(v, srgb(r, g, b), h);
    }
    p.set_anchor(COBBLE1, true);
    p.set_anchor(COBBLE2, true);
}
