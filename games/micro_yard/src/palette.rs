//! Rich multi-tone material palette for Micro Yard (high-detail rural farm world).
//! Every material family has 3-5 tonal variations so no surface looks flat or monotone.

use voxel_engine::{Palette, Voxel};

/// Wheat, flowers and crops: the scythe and the mower cut these and nothing else, and
/// the tractor rolls through them (they are passable).
pub const PLANT: u8 = 1;
/// Wood, plaster, leaves and bark: bullets chip it, the tractor rams through it.
pub const SOFT: u8 = 2;
pub const HARD: u8 = 3;
pub const GROUND: u8 = 4;

// Ground & anchor materials (1..=20)
pub const BEDROCK: Voxel = 1;
pub const MUD1: Voxel = 2;
pub const MUD2: Voxel = 3;
pub const DIRT1: Voxel = 4;
pub const DIRT2: Voxel = 5;
pub const DIRT3: Voxel = 6;
pub const SAND1: Voxel = 7;
pub const PEBBLE1: Voxel = 8;
pub const PEBBLE2: Voxel = 9;
pub const GRASS1: Voxel = 10;
pub const GRASS2: Voxel = 11;
pub const GRASS3: Voxel = 12;
pub const GRASS4: Voxel = 13;
pub const GRASS5: Voxel = 14;
pub const MOSS1: Voxel = 15;
pub const MOSS2: Voxel = 16;
pub const COBBLE1: Voxel = 17;
pub const COBBLE2: Voxel = 18;
pub const COBBLE3: Voxel = 19;
pub const WATER: Voxel = 20;

// Wheat & wildflowers (21..=35)
pub const WHEAT_STEM1: Voxel = 21;
pub const WHEAT_STEM2: Voxel = 22;
pub const WHEAT_GOLD1: Voxel = 23;
pub const WHEAT_GOLD2: Voxel = 24;
pub const WHEAT_GOLD3: Voxel = 25;
pub const WHEAT_DARK: Voxel = 26;
pub const POPPY1: Voxel = 27;
pub const POPPY2: Voxel = 28;
pub const CORNFLOWER1: Voxel = 29;
pub const CORNFLOWER2: Voxel = 30;
pub const DANDELION: Voxel = 31;
pub const DAISY: Voxel = 32;
/// Green wheat leaves and flower stems. They look like grass but are plants: grass is
/// the ground, and ground never falls or gets mown.
pub const WHEAT_LEAF: Voxel = 33;
pub const FLOWER_STEM: Voxel = 34;

// Tractor materials (36..=55)
pub const TRACTOR_RED1: Voxel = 36;
pub const TRACTOR_RED2: Voxel = 37;
pub const TRACTOR_RED3: Voxel = 38;
pub const TRACTOR_RED4: Voxel = 39;
pub const CHARCOAL1: Voxel = 40;
pub const CHARCOAL2: Voxel = 41;
pub const CHARCOAL3: Voxel = 42;
pub const TIRE1: Voxel = 43;
pub const TIRE2: Voxel = 44;
pub const TIRE3: Voxel = 45;
pub const RIM_YEL: Voxel = 46;
pub const RIM_DARK: Voxel = 47;
pub const GLASS1: Voxel = 48;
pub const GLASS2: Voxel = 49;
pub const HEADLIGHT1: Voxel = 50;
pub const HEADLIGHT2: Voxel = 51;
pub const CHROME: Voxel = 52;
pub const TAIL_LIGHT: Voxel = 53;

// Trees, bark & multi-tone foliage (56..=72)
pub const BIRCH_W1: Voxel = 56;
pub const BIRCH_W2: Voxel = 57;
pub const BIRCH_KNOT: Voxel = 58;
pub const BARK1: Voxel = 59;
pub const BARK2: Voxel = 60;
pub const BARK3: Voxel = 61;
pub const LEAF1: Voxel = 62;
pub const LEAF2: Voxel = 63;
pub const LEAF3: Voxel = 64;
pub const LEAF4: Voxel = 65;
pub const LEAF5: Voxel = 66;
pub const PINE1: Voxel = 67;
pub const PINE2: Voxel = 68;
pub const PINE3: Voxel = 69;

// Wood, architecture & props (73..=99)
pub const WOOD1: Voxel = 73;
pub const WOOD2: Voxel = 74;
pub const WOOD3: Voxel = 75;
pub const WOOD4: Voxel = 76;
pub const TIMBER1: Voxel = 77;
pub const TIMBER2: Voxel = 78;
pub const PLASTER1: Voxel = 79;
pub const PLASTER2: Voxel = 80;
pub const PLASTER3: Voxel = 81;
pub const STONE1: Voxel = 82;
pub const STONE2: Voxel = 83;
pub const STONE3: Voxel = 84;
pub const MORTAR: Voxel = 85;
pub const BRICK1: Voxel = 86;
pub const BRICK2: Voxel = 87;
pub const BRICK3: Voxel = 88;
pub const TILE1: Voxel = 89;
pub const TILE2: Voxel = 90;
pub const TILE3: Voxel = 91;
pub const SHUTTER1: Voxel = 92;
pub const SHUTTER2: Voxel = 93;
pub const RUST1: Voxel = 94;
pub const RUST2: Voxel = 95;
pub const COPPER_PATINA: Voxel = 96;
pub const WHITE: Voxel = 97;
pub const GRENADE_BODY: Voxel = 98;
pub const GRENADE_BAND: Voxel = 99;

// Planted crops (100..=116). Tilled earth stays put under a scythe; the plants do not.
pub const TILLED: Voxel = 100;
pub const SEED_BROWN: Voxel = 101;
pub const SPROUT: Voxel = 102;
pub const CROP_LEAF: Voxel = 103;
pub const CROP_LEAF_DARK: Voxel = 104;
pub const CROP_STEM: Voxel = 105;
pub const WHEAT_EAR_A: Voxel = 106;
pub const WHEAT_EAR_B: Voxel = 107;
pub const PUMPKIN_A: Voxel = 108;
pub const PUMPKIN_B: Voxel = 109;
pub const PUMPKIN_STEM: Voxel = 110;
pub const TOMATO_RED: Voxel = 111;
pub const TOMATO_GREEN: Voxel = 112;
pub const POTATO: Voxel = 113;
pub const POTATO_FLOWER: Voxel = 114;
pub const CABBAGE_IN: Voxel = 115;
pub const CABBAGE_OUT: Voxel = 116;
/// First and last voxel that belongs to a planted crop (not the tilled soil under it).
pub const CROP_VOXEL_FIRST: Voxel = SEED_BROWN;
pub const CROP_VOXEL_LAST: Voxel = CABBAGE_OUT;

pub fn setup_palette(p: &mut Palette) {
    let anchors: &[(Voxel, [u8; 3])] = &[
        (BEDROCK, [78, 80, 86]),
        (MUD1, [74, 52, 34]),
        (MUD2, [58, 40, 26]),
        (DIRT1, [112, 82, 54]),
        (DIRT2, [92, 66, 42]),
        (DIRT3, [132, 98, 66]),
        (SAND1, [154, 124, 86]),
        (PEBBLE1, [136, 132, 124]),
        (PEBBLE2, [104, 100, 94]),
        (GRASS1, [74, 124, 42]),
        (GRASS2, [92, 146, 52]),
        (GRASS3, [58, 102, 34]),
        (GRASS4, [114, 162, 58]),
        (GRASS5, [48, 86, 28]),
        (MOSS1, [66, 106, 38]),
        (MOSS2, [84, 122, 46]),
        (COBBLE1, [142, 138, 130]),
        (COBBLE2, [118, 114, 108]),
        (COBBLE3, [160, 154, 144]),
        (WATER, [52, 122, 174]),
    ];
    for &(v, rgb) in anchors {
        p.set(v, rgb, GROUND);
        p.set_anchor(v, true);
    }

    let mats: &[(Voxel, [u8; 3], u8)] = &[
        // Wheat & flowers
        (WHEAT_STEM1, [196, 166, 74], PLANT),
        (WHEAT_STEM2, [168, 138, 56], PLANT),
        (WHEAT_GOLD1, [232, 194, 72], PLANT),
        (WHEAT_GOLD2, [246, 214, 92], PLANT),
        (WHEAT_GOLD3, [212, 170, 58], PLANT),
        (WHEAT_DARK, [144, 112, 42], PLANT),
        (POPPY1, [224, 34, 34], PLANT),
        (POPPY2, [186, 24, 28], PLANT),
        (CORNFLOWER1, [54, 92, 224], PLANT),
        (CORNFLOWER2, [84, 124, 244], PLANT),
        (DANDELION, [248, 214, 44], PLANT),
        (DAISY, [246, 246, 240], PLANT),
        // Tractor (multi-tone red, dark charcoal, treaded rubber, glass, bright lights)
        (TRACTOR_RED1, [218, 42, 32], HARD),
        (TRACTOR_RED2, [188, 30, 24], HARD),
        (TRACTOR_RED3, [236, 58, 42], HARD),
        (TRACTOR_RED4, [148, 22, 18], HARD),
        (CHARCOAL1, [56, 54, 52], HARD),
        (CHARCOAL2, [40, 38, 38], HARD),
        (CHARCOAL3, [76, 74, 72], HARD),
        (TIRE1, [34, 34, 36], HARD),
        (TIRE2, [48, 46, 46], HARD),
        (TIRE3, [24, 24, 26], HARD),
        (RIM_YEL, [224, 182, 48], HARD),
        (RIM_DARK, [164, 128, 34], HARD),
        (GLASS1, [168, 218, 232], SOFT),
        (GLASS2, [142, 198, 218], SOFT),
        (HEADLIGHT1, [252, 248, 224], SOFT),
        (HEADLIGHT2, [228, 224, 200], SOFT),
        (CHROME, [196, 202, 208], HARD),
        (TAIL_LIGHT, [228, 28, 24], SOFT),
        // Trees & foliage
        (BIRCH_W1, [232, 230, 222], SOFT),
        (BIRCH_W2, [206, 202, 192], SOFT),
        (BIRCH_KNOT, [52, 48, 44], SOFT),
        (BARK1, [96, 68, 44], SOFT),
        (BARK2, [72, 50, 32], SOFT),
        (BARK3, [118, 86, 58], SOFT),
        (LEAF1, [74, 134, 44], SOFT),
        (LEAF2, [104, 162, 54], SOFT),
        (LEAF3, [52, 104, 34], SOFT),
        (LEAF4, [138, 178, 62], SOFT),
        (LEAF5, [40, 82, 26], SOFT),
        (PINE1, [42, 86, 44], SOFT),
        (PINE2, [56, 104, 52], SOFT),
        (PINE3, [30, 66, 34], SOFT),
        // Wood, architecture & props
        (WOOD1, [148, 102, 62], SOFT),
        (WOOD2, [122, 82, 48], SOFT),
        (WOOD3, [172, 124, 78], SOFT),
        (WOOD4, [98, 64, 38], SOFT),
        (TIMBER1, [82, 52, 30], SOFT),
        (TIMBER2, [60, 38, 22], SOFT),
        (PLASTER1, [234, 226, 206], SOFT),
        (PLASTER2, [218, 208, 186], SOFT),
        (PLASTER3, [202, 190, 168], SOFT),
        (STONE1, [146, 142, 134], HARD),
        (STONE2, [118, 114, 110], HARD),
        (STONE3, [170, 166, 156], HARD),
        (MORTAR, [194, 188, 176], HARD),
        (BRICK1, [168, 72, 52], HARD),
        (BRICK2, [142, 58, 42], HARD),
        (BRICK3, [186, 86, 62], HARD),
        (TILE1, [178, 74, 48], SOFT),
        (TILE2, [148, 58, 38], SOFT),
        (TILE3, [198, 92, 58], SOFT),
        (SHUTTER1, [48, 112, 70], SOFT),
        (SHUTTER2, [36, 88, 54], SOFT),
        (RUST1, [136, 64, 38], HARD),
        (RUST2, [102, 46, 28], HARD),
        (COPPER_PATINA, [76, 148, 128], HARD),
        (WHITE, [242, 240, 234], SOFT),
        (GRENADE_BODY, [62, 86, 60], HARD),
        (GRENADE_BAND, [234, 192, 62], HARD),
        // Planted crops
        (SEED_BROWN, [124, 82, 42], PLANT),
        (SPROUT, [150, 196, 64], PLANT),
        (CROP_LEAF, [72, 154, 46], PLANT),
        (CROP_LEAF_DARK, [44, 108, 34], PLANT),
        (CROP_STEM, [96, 142, 48], PLANT),
        (WHEAT_EAR_A, [236, 198, 72], PLANT),
        (WHEAT_EAR_B, [208, 164, 48], PLANT),
        (PUMPKIN_A, [232, 118, 28], PLANT),
        (PUMPKIN_B, [190, 82, 18], PLANT),
        (PUMPKIN_STEM, [68, 118, 38], PLANT),
        (TOMATO_RED, [214, 42, 32], PLANT),
        (TOMATO_GREEN, [154, 174, 52], PLANT),
        (POTATO, [176, 138, 84], PLANT),
        (POTATO_FLOWER, [232, 214, 236], PLANT),
        (CABBAGE_IN, [190, 214, 112], PLANT),
        (CABBAGE_OUT, [62, 128, 46], PLANT),
    ];
    for &(v, rgb, h) in mats {
        p.set(v, rgb, h);
    }
    // Plants: cut by the scythe and the mower, rolled through by the tractor.
    let plants = (WHEAT_STEM1..=FLOWER_STEM).chain(CROP_VOXEL_FIRST..=CROP_VOXEL_LAST);
    for v in plants {
        let rgb = match v {
            WHEAT_LEAF => [114, 162, 58],
            FLOWER_STEM => [58, 102, 34],
            _ => {
                let c = p.color(v);
                c.map(|f| (f * 255.0).round() as u8)
            }
        };
        p.set(v, rgb, PLANT);
        p.set_passable(v, true);
    }
    // Tilled soil is ground: a scythe cuts the plant and leaves the bed.
    p.set(TILLED, [98, 68, 40], GROUND);
    p.set_anchor(TILLED, true);
    // Wind. Leaves, wheat, flowers and crops sway. Grass blades share a voxel
    // with the meadow, so they sway only while they stand alone.
    let wind = (WHEAT_STEM1..=FLOWER_STEM)
        .chain(LEAF1..=PINE3)
        .chain(CROP_VOXEL_FIRST..=CROP_VOXEL_LAST);
    for v in wind {
        p.set_sway(v, true);
    }
    for v in GRASS1..=GRASS5 {
        p.set_sway_if_thin(v, true);
    }
}
