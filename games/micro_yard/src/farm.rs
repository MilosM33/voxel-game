//! Crops you can harvest, plant, and watch grow.
//!
//! Cutting wild wheat (or a mature plant) puts seeds and food in the pouch. Planting a
//! seed tills a square of soil and leaves a sprout. Sprouts advance through three more
//! stages on their own until they can be harvested again. Wheat, pumpkin, tomato,
//! potato and cabbage each have their own shape and colour.

use std::collections::HashSet;

use voxel_engine::{find_detached, IVec3, Palette, Voxel, World, EMPTY};

use crate::palette::*;

/// Spacing between plant centres, wide enough that a mature pumpkin does not touch the next one.
pub const CELL: i32 = 20;
const ERASE_R: i32 = 9;
/// How far a wild wheat ear or leaf sticks out past its stem. The bed clears this
/// fringe too, or the tip stays in the air when the stem is taken.
const OVERHANG: i32 = 4;
const MAX_ABOVE: i32 = 96;
/// How many plants may change shape in one tick, so a whole field ripening at once
/// does not rebuild the world in a single frame.
const RESTAMPS_PER_TICK: usize = 4;
/// Wild wheat voxels that add up to one bundle of grain and one seed.
pub const WHEAT_PER_BUNDLE: u32 = 40;

pub const STAGES: u8 = 4;
pub const MATURE: u8 = STAGES - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Crop {
    Wheat = 0,
    Pumpkin = 1,
    Tomato = 2,
    Potato = 3,
    Cabbage = 4,
}

impl Crop {
    pub const ALL: [Crop; 5] = [Crop::Wheat, Crop::Pumpkin, Crop::Tomato, Crop::Potato, Crop::Cabbage];

    pub fn from_index(i: usize) -> Crop {
        Self::ALL[i % Self::ALL.len()]
    }

    pub fn name(self) -> &'static str {
        match self {
            Crop::Wheat => "wheat",
            Crop::Pumpkin => "pumpkin",
            Crop::Tomato => "tomato",
            Crop::Potato => "potato",
            Crop::Cabbage => "cabbage",
        }
    }

    /// Seconds between growth stages. The last stage stays until it is cut.
    pub fn stage_seconds(self) -> f32 {
        match self {
            Crop::Wheat => 6.0,
            Crop::Pumpkin => 11.0,
            Crop::Tomato => 8.0,
            Crop::Potato => 7.0,
            Crop::Cabbage => 9.0,
        }
    }

    /// What a ripe plant gives: seeds to plant again, and food for the barn.
    fn mature_yield(self) -> (u32, u32) {
        match self {
            Crop::Wheat => (2, 2),
            Crop::Pumpkin => (2, 1),
            Crop::Tomato => (2, 3),
            Crop::Potato => (3, 2),
            Crop::Cabbage => (2, 1),
        }
    }
}

#[derive(Clone, Copy)]
struct Plot {
    kind: Crop,
    stage: u8,
    age: f32,
    x: i32,
    z: i32,
    soil_y: i32,
}

/// What the player has done on the farm since the game last asked: the raw events
/// behind the achievements. Unlike the pouch, nothing here is rounded up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Wheat cubes cut, wild or planted. [`WHEAT_PER_BUNDLE`] of them make one wheat.
    pub wheat_cubes: u32,
    /// Seeds put in the ground.
    pub planted: u32,
    /// Ripe plants harvested, one count per [`Crop`].
    pub harvested: [u32; 5],
}

pub struct Farm {
    plots: std::collections::HashMap<(i32, i32), Plot>,
    /// Seeds ready to plant, one count per [`Crop`].
    pub seeds: [u32; 5],
    /// Food already harvested, one count per [`Crop`].
    pub produce: [u32; 5],
    pub selected: Crop,
    /// Bumps whenever the pouch or a plant changes, so the window title can refresh.
    pub revision: u32,
    /// Voxels cleared to make the last bed. The game settles these so a cut stalk falls.
    cleared: Vec<(IVec3, Voxel)>,
    tally: Tally,
    /// Wild wheat voxels cut so far that have not yet made up a whole bundle.
    wheat_bits: u32,
}

impl Farm {
    pub fn new() -> Self {
        Self {
            plots: std::collections::HashMap::new(),
            // A small starting pouch, so pumpkin, tomato, potato and cabbage can go in
            // before the first wheat is cut. Cutting the field fills the wheat pouch.
            seeds: [4, 4, 4, 4, 4],
            produce: [0; 5],
            selected: Crop::Wheat,
            revision: 0,
            cleared: Vec::new(),
            tally: Tally::default(),
            wheat_bits: 0,
        }
    }

    pub fn select(&mut self, crop: Crop) {
        if self.selected != crop {
            self.selected = crop;
            self.touch();
        }
    }

    /// Hands over what happened since the last call and starts counting afresh.
    pub fn take_tally(&mut self) -> Tally {
        std::mem::take(&mut self.tally)
    }

    pub fn plot_count(&self) -> usize {
        self.plots.len()
    }

    /// One line for the window title.
    pub fn hud(&self) -> String {
        let s = &self.seeds;
        let p = &self.produce;
        format!(
            "plant {} [F, 3-7]  seeds W{} Pu{} To{} Po{} Ca{}  barn W{} Pu{} To{} Po{} Ca{}  growing {}",
            self.selected.name(),
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            self.plots.len()
        )
    }

    /// Plants the selected seed on the soil voxel the player is looking at.
    /// The sprout is centred on that soil's farm square.
    pub fn try_plant(&mut self, world: &mut World, soil: IVec3) -> bool {
        self.cleared.clear();
        if self.seeds[self.selected as usize] == 0 {
            return false;
        }
        if !is_soil(world.get(soil)) {
            return false;
        }
        let cell = cell_of(soil.x, soil.z);
        if self.plots.contains_key(&cell) {
            return false;
        }
        let (x, z) = cell_center(cell);
        let Some(soil_y) = soil_top(world, x, z, soil.y) else {
            return false;
        };
        if !column_is_open(world, x, z, soil_y) {
            return false;
        }
        let (wheat, cleared) = clear_soft(world, x, z, soil_y);
        self.cleared = cleared;
        self.note_wild_wheat(wheat);
        till(world, x, z, soil_y);
        self.seeds[self.selected as usize] -= 1;
        self.tally.planted += 1;
        let plot = Plot { kind: self.selected, stage: 0, age: 0.0, x, z, soil_y };
        stamp(world, &plot);
        self.plots.insert(cell, plot);
        self.touch();
        true
    }

    /// Turns cut voxels into a harvest. A planted square that lost any of its voxels
    /// is taken whole: ripe plants fill the barn and return seeds, young ones give the
    /// seed back. Loose wheat in the field becomes grain and wheat seeds.
    pub fn collect(&mut self, world: &mut World, removed: &[(IVec3, Voxel)]) {
        if removed.is_empty() {
            return;
        }
        let mut wild = 0u32;
        let mut hit: HashSet<(i32, i32)> = HashSet::new();
        for &(p, v) in removed {
            if is_wild_wheat(v) {
                wild += 1;
            }
            if is_crop_voxel(v) {
                hit.insert(cell_of(p.x, p.z));
            }
        }
        let mut changed = self.note_wild_wheat(wild);
        let cells: Vec<(i32, i32)> = hit.into_iter().filter(|c| self.plots.contains_key(c)).collect();
        for cell in cells {
            let Some(plot) = self.plots.remove(&cell) else { continue };
            if plot.stage >= MATURE {
                let (seeds, food) = plot.kind.mature_yield();
                self.seeds[plot.kind as usize] += seeds;
                self.produce[plot.kind as usize] += food;
                self.tally.harvested[plot.kind as usize] += 1;
                if plot.kind == Crop::Wheat {
                    // A ripe wheat plant counts as the grain it gives.
                    self.tally.wheat_cubes += food * WHEAT_PER_BUNDLE;
                }
            } else {
                self.seeds[plot.kind as usize] += 1;
            }
            clear_crop(world, plot.x, plot.z, plot.soil_y);
            changed = true;
        }
        if changed {
            self.touch();
        }
    }

    /// Voxels removed to open the last bed. Settling them drops anything the cut left unsupported.
    pub fn take_cleared(&mut self) -> Vec<(IVec3, Voxel)> {
        std::mem::take(&mut self.cleared)
    }

    /// Removes a plant that the blast has already cut loose, before `settle` can turn the
    /// top into a loose chunk. A ripe top is big enough to land later and be written
    /// back into the world with no plot. A nick that is still holding onto the ground
    /// is left alone. The returned voxels should burst as debris; they are not a harvest.
    pub fn shred_detached(
        &mut self,
        world: &mut World,
        palette: &Palette,
        removed: &[(IVec3, Voxel)],
    ) -> Vec<(IVec3, Voxel)> {
        if self.plots.is_empty() {
            return Vec::new();
        }
        take_detached(world, palette, removed, is_crop_voxel)
    }

    /// Finishes a blade's cut. Whatever the blade left hanging, an ear beside a cut stem
    /// or a flower on a cut stalk, comes off with it. Add the returned voxels to the cut
    /// before `collect`, so they are harvested instead of falling as loose pieces.
    pub fn reap_detached(
        &mut self,
        world: &mut World,
        palette: &Palette,
        removed: &[(IVec3, Voxel)],
    ) -> Vec<(IVec3, Voxel)> {
        take_detached(world, palette, removed, is_reapable)
    }

    /// Drops a square whose plant a bullet or a blast erased. Call this after `settle`:
    /// a stem cut leaves the top in place until physics takes it, and a ripe plot with
    /// nothing left to cut would block the square forever. A nick that leaves part of
    /// the plant standing keeps the plot. Nothing is added to the pouch.
    pub fn release(&mut self, world: &World, removed: &[(IVec3, Voxel)]) {
        if removed.is_empty() {
            return;
        }
        let mut hit = HashSet::new();
        for &(p, v) in removed {
            if is_crop_voxel(v) {
                hit.insert(cell_of(p.x, p.z));
            }
        }
        let mut changed = false;
        for cell in hit {
            let Some(plot) = self.plots.get(&cell).copied() else { continue };
            if crop_top(world, plot.x, plot.z, plot.soil_y) > plot.soil_y {
                continue;
            }
            self.plots.remove(&cell);
            changed = true;
        }
        if changed {
            self.touch();
        }
    }

    /// Advances every growing plant. At most a few of them change shape this tick.
    pub fn grow(&mut self, world: &mut World, dt: f32) {
        if dt <= 0.0 || self.plots.is_empty() {
            return;
        }
        let mut due = Vec::new();
        for (cell, plot) in &mut self.plots {
            if plot.stage >= MATURE {
                continue;
            }
            plot.age += dt;
            if plot.age >= plot.kind.stage_seconds() {
                due.push(*cell);
            }
        }
        let mut restamped = 0;
        for cell in due {
            if restamped >= RESTAMPS_PER_TICK {
                break;
            }
            let Some(plot) = self.plots.get_mut(&cell) else { continue };
            if plot.stage >= MATURE || plot.age < plot.kind.stage_seconds() {
                continue;
            }
            plot.age -= plot.kind.stage_seconds();
            plot.stage += 1;
            let snap = *plot;
            restamped += 1;
            clear_crop(world, snap.x, snap.z, snap.soil_y);
            stamp(world, &snap);
        }
        if restamped > 0 {
            self.touch();
        }
    }

    fn note_wild_wheat(&mut self, voxels: u32) -> bool {
        if voxels == 0 {
            return false;
        }
        self.tally.wheat_cubes += voxels;
        // Kept by the voxel, so a mower taking a few voxels a tick earns the same
        // as one swing through the same wheat.
        self.wheat_bits += voxels;
        let bundles = self.wheat_bits / WHEAT_PER_BUNDLE;
        self.wheat_bits %= WHEAT_PER_BUNDLE;
        self.seeds[Crop::Wheat as usize] += bundles;
        self.produce[Crop::Wheat as usize] += bundles;
        bundles > 0
    }

    fn touch(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }
}

impl Default for Farm {
    fn default() -> Self {
        Self::new()
    }
}

/// Removes the voxels chosen by `take` from every part that `removed` has cut loose
/// from the ground. Anything else in such a part is left for the collapse.
fn take_detached(
    world: &mut World,
    palette: &Palette,
    removed: &[(IVec3, Voxel)],
    take: fn(Voxel) -> bool,
) -> Vec<(IVec3, Voxel)> {
    const SIDES: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
    // Only a part that holds one of these voxels next to the cut can lose any.
    let seeds: Vec<IVec3> = removed
        .iter()
        .flat_map(|&(p, _)| SIDES.map(|s| p + s))
        .filter(|&p| world.get(p) != EMPTY)
        .collect();
    if !seeds.iter().any(|&p| take(world.get(p))) && !removed.iter().any(|&(_, v)| take(v)) {
        return Vec::new();
    }
    let mut taken = Vec::new();
    for part in find_detached(world, palette, &seeds, 250_000) {
        for p in part {
            let v = world.get(p);
            if take(v) {
                taken.push((p, v));
                world.set(p, EMPTY);
            }
        }
    }
    taken
}

pub fn cell_of(x: i32, z: i32) -> (i32, i32) {
    (x.div_euclid(CELL), z.div_euclid(CELL))
}

fn cell_center(cell: (i32, i32)) -> (i32, i32) {
    (cell.0 * CELL + CELL / 2, cell.1 * CELL + CELL / 2)
}

fn is_soil(v: Voxel) -> bool {
    matches!(
        v,
        MUD1 | MUD2 | DIRT1 | DIRT2 | DIRT3 | SAND1 | GRASS1 | GRASS2 | GRASS3 | GRASS4 | GRASS5 | MOSS1 | MOSS2 | TILLED
    )
}

fn is_wild_wheat(v: Voxel) -> bool {
    matches!(v, WHEAT_STEM1 | WHEAT_STEM2 | WHEAT_GOLD1 | WHEAT_GOLD2 | WHEAT_GOLD3 | WHEAT_DARK)
}

fn is_flower(v: Voxel) -> bool {
    matches!(v, POPPY1 | POPPY2 | CORNFLOWER1 | CORNFLOWER2 | DANDELION | DAISY)
}

/// Wild wheat and the ears of planted wheat: what flies as golden chaff when cut.
pub fn is_wheat(v: Voxel) -> bool {
    is_wild_wheat(v) || matches!(v, WHEAT_EAR_A | WHEAT_EAR_B)
}

/// What a blade takes: wheat, flowers and planted crops.
fn is_reapable(v: Voxel) -> bool {
    is_wild_wheat(v) || is_flower(v) || is_crop_voxel(v)
}

fn is_crop_voxel(v: Voxel) -> bool {
    (CROP_VOXEL_FIRST..=CROP_VOXEL_LAST).contains(&v)
}

/// Grass tufts, flowers, wild wheat and planted crops. These can be cleared to make a bed.
fn is_soft_plant(v: Voxel) -> bool {
    matches!(v, GRASS1 | GRASS2 | GRASS3 | GRASS4 | GRASS5 | WHEAT_STEM1..=DAISY) || is_crop_voxel(v)
}

fn is_cover(v: Voxel) -> bool {
    matches!(v, GRASS1 | GRASS2 | GRASS3 | GRASS4 | GRASS5 | MOSS1 | MOSS2)
}

/// The ground voxel a plant should sit on: the grass (or tilled earth) at the top of the
/// soil, not a dirt layer buried under it and not a grass tuft floating above it.
fn soil_top(world: &World, x: i32, z: i32, near_y: i32) -> Option<i32> {
    let mut y = near_y + 4;
    let floor = near_y - 8;
    while y >= floor && !is_soil(world.get(IVec3::new(x, y, z))) {
        y -= 1;
    }
    if y < floor {
        return None;
    }
    let high = y;
    while y > floor && is_soil(world.get(IVec3::new(x, y - 1, z))) {
        y -= 1;
    }
    let low = y;
    for y in (low..=high).rev() {
        let below = world.get(IVec3::new(x, y - 1, z));
        if is_soil(below) && !is_cover(below) {
            return Some(y);
        }
    }
    Some(high)
}

/// True when the square has room for a plant: nothing solid above the soil except
/// grass, flowers, wheat or another crop we are allowed to clear.
fn column_is_open(world: &World, x: i32, z: i32, soil_y: i32) -> bool {
    for dz in -ERASE_R..=ERASE_R {
        for dx in -ERASE_R..=ERASE_R {
            for y in (soil_y + 1)..(soil_y + 1 + 28) {
                let v = world.get(IVec3::new(x + dx, y, z + dz));
                if v != EMPTY && !is_soft_plant(v) && !is_soil(v) {
                    return false;
                }
            }
        }
    }
    true
}

fn clear_soft(world: &mut World, x: i32, z: i32, soil_y: i32) -> (u32, Vec<(IVec3, Voxel)>) {
    let mut wheat = 0u32;
    let mut removed = Vec::new();
    let reach = ERASE_R + OVERHANG;
    let y0 = soil_y + 1;
    let y1 = soil_y + 1 + MAX_ABOVE;
    for dz in -reach..=reach {
        for dx in -reach..=reach {
            let inner = dx.abs() <= ERASE_R && dz.abs() <= ERASE_R;
            // Bottom to top, so a tuft whose support was just cleared is seen as airborne.
            for y in y0..y1 {
                let p = IVec3::new(x + dx, y, z + dz);
                let v = world.get(p);
                let drop = if inner {
                    is_soft_plant(v)
                } else {
                    // The fringe only takes wheat, flowers, and leaves that are not the ground.
                    is_wild_wheat(v) || is_flower(v) || (is_cover(v) && !is_soil(world.get(p - IVec3::Y)))
                };
                if !drop {
                    continue;
                }
                if is_wild_wheat(v) {
                    wheat += 1;
                }
                removed.push((p, v));
                world.set(p, EMPTY);
            }
        }
    }
    (wheat, removed)
}

fn clear_crop(world: &mut World, x: i32, z: i32, soil_y: i32) {
    for dz in -ERASE_R..=ERASE_R {
        for dx in -ERASE_R..=ERASE_R {
            for y in (soil_y + 1)..(soil_y + 1 + MAX_ABOVE) {
                let p = IVec3::new(x + dx, y, z + dz);
                if is_crop_voxel(world.get(p)) {
                    world.set(p, EMPTY);
                }
            }
        }
    }
}

fn till(world: &mut World, x: i32, z: i32, soil_y: i32) {
    for dz in -2..=2 {
        for dx in -2..=2 {
            let p = IVec3::new(x + dx, soil_y, z + dz);
            if is_soil(world.get(p)) {
                world.set(p, TILLED);
            }
        }
    }
}

fn put(world: &mut World, x: i32, y: i32, z: i32, v: Voxel) {
    let p = IVec3::new(x, y, z);
    let here = world.get(p);
    // Leaves and fruit stay out of the hillside. Overwriting dirt and then harvesting
    // it would leave a hole; grass is soil too, so the slope's surface is kept.
    if here != EMPTY && (is_soil(here) || !is_soft_plant(here)) {
        return;
    }
    world.set(p, v);
}

fn stem(world: &mut World, x: i32, z: i32, y0: i32, y1: i32, v: Voxel) {
    for y in y0..y1 {
        put(world, x, y, z, v);
    }
}

fn disc(world: &mut World, x: i32, z: i32, y: i32, r: i32, v: Voxel) {
    for dz in -r..=r {
        for dx in -r..=r {
            if dx * dx + dz * dz <= r * r {
                put(world, x + dx, y, z + dz, v);
            }
        }
    }
}

fn ball(world: &mut World, cx: i32, cy: i32, cz: i32, rx: i32, ry: i32, rz: i32, a: Voxel, b: Voxel) {
    let (rx, ry, rz) = (rx.max(1), ry.max(1), rz.max(1));
    for y in -ry..=ry {
        for z in -rz..=rz {
            for x in -rx..=rx {
                let nx = x as f32 / rx as f32;
                let ny = y as f32 / ry as f32;
                let nz = z as f32 / rz as f32;
                if nx * nx + ny * ny + nz * nz <= 1.0 {
                    let stripe = ((x + z).rem_euclid(3) == 0).then_some(b).unwrap_or(a);
                    put(world, cx + x, cy + y, cz + z, stripe);
                }
            }
        }
    }
}

fn stamp(world: &mut World, plot: &Plot) {
    let (x, z, y) = (plot.x, plot.z, plot.soil_y + 1);
    match (plot.kind, plot.stage) {
        (_, 0) => {
            // A seed in the tilled square, with one green tip.
            disc(world, x, z, y, 1, SEED_BROWN);
            put(world, x, y + 1, z, SPROUT);
            put(world, x, y + 2, z, SPROUT);
        }
        (Crop::Wheat, 1) => stem(world, x, z, y, y + 16, CROP_STEM),
        (Crop::Wheat, 2) => {
            stem(world, x, z, y, y + 36, CROP_STEM);
            put(world, x - 1, y + 14, z, CROP_LEAF);
            put(world, x - 2, y + 14, z, CROP_LEAF_DARK);
            put(world, x, y + 22, z + 1, CROP_LEAF);
            put(world, x, y + 22, z + 2, CROP_LEAF);
        }
        (Crop::Wheat, _) => {
            stem(world, x, z, y, y + 52, CROP_STEM);
            put(world, x - 1, y + 20, z, CROP_LEAF);
            put(world, x - 2, y + 20, z, CROP_LEAF_DARK);
            put(world, x, y + 32, z + 1, CROP_LEAF);
            put(world, x + 1, y + 48, z, CROP_STEM);
            for dy in 49..64 {
                put(world, x + 1, y + dy, z, WHEAT_EAR_A);
                if dy % 3 == 0 {
                    put(world, x + 2, y + dy, z, WHEAT_EAR_B);
                }
            }
            put(world, x + 2, y + 64, z, WHEAT_EAR_B);
        }
        (Crop::Pumpkin, 1) => {
            disc(world, x, z, y, 3, CROP_LEAF);
            put(world, x, y + 1, z, SPROUT);
        }
        (Crop::Pumpkin, 2) => {
            disc(world, x, z, y, 5, CROP_LEAF_DARK);
            disc(world, x, z, y + 1, 3, CROP_LEAF);
            ball(world, x, y + 4, z, 3, 2, 3, PUMPKIN_A, PUMPKIN_B);
        }
        (Crop::Pumpkin, _) => {
            disc(world, x, z, y, 7, CROP_LEAF);
            disc(world, x + 3, z - 2, y + 1, 2, CROP_LEAF_DARK);
            ball(world, x, y + 6, z, 6, 5, 6, PUMPKIN_A, PUMPKIN_B);
            stem(world, x, z, y + 11, y + 16, PUMPKIN_STEM);
        }
        (Crop::Tomato, 1) => {
            stem(world, x, z, y, y + 10, CROP_STEM);
            disc(world, x, z, y + 6, 2, CROP_LEAF);
        }
        (Crop::Tomato, 2) => {
            stem(world, x, z, y, y + 16, CROP_STEM);
            ball(world, x, y + 12, z, 4, 5, 4, CROP_LEAF, CROP_LEAF_DARK);
            ball(world, x + 2, y + 10, z, 1, 1, 1, TOMATO_GREEN, TOMATO_GREEN);
            ball(world, x - 2, y + 11, z + 1, 1, 1, 1, TOMATO_GREEN, TOMATO_GREEN);
        }
        (Crop::Tomato, _) => {
            stem(world, x, z, y, y + 18, CROP_STEM);
            ball(world, x, y + 16, z, 5, 6, 5, CROP_LEAF, CROP_LEAF_DARK);
            ball(world, x + 3, y + 14, z - 1, 2, 2, 2, TOMATO_RED, TOMATO_RED);
            ball(world, x - 3, y + 15, z + 1, 2, 2, 2, TOMATO_RED, TOMATO_RED);
            ball(world, x, y + 18, z + 3, 2, 2, 2, TOMATO_RED, TOMATO_GREEN);
            ball(world, x + 1, y + 12, z - 3, 1, 1, 1, TOMATO_GREEN, TOMATO_GREEN);
        }
        (Crop::Potato, 1) => {
            disc(world, x, z, y, 2, CROP_LEAF);
            put(world, x, y + 2, z, CROP_STEM);
        }
        (Crop::Potato, 2) => {
            disc(world, x, z, y, 4, CROP_LEAF_DARK);
            ball(world, x, y + 4, z, 3, 3, 3, CROP_LEAF, CROP_LEAF_DARK);
        }
        (Crop::Potato, _) => {
            disc(world, x, z, y, 4, CROP_LEAF);
            ball(world, x, y + 5, z, 4, 3, 4, CROP_LEAF, CROP_LEAF_DARK);
            put(world, x, y + 8, z, POTATO_FLOWER);
            put(world, x + 1, y + 8, z, POTATO_FLOWER);
            ball(world, x + 3, y + 1, z, 2, 1, 2, POTATO, POTATO);
            ball(world, x - 3, y + 1, z + 1, 2, 1, 1, POTATO, POTATO);
            ball(world, x, y + 1, z - 3, 1, 1, 2, POTATO, POTATO);
        }
        (Crop::Cabbage, 1) => disc(world, x, z, y, 2, CROP_LEAF),
        (Crop::Cabbage, 2) => {
            disc(world, x, z, y, 4, CROP_LEAF_DARK);
            ball(world, x, y + 3, z, 3, 2, 3, CROP_LEAF, CABBAGE_OUT);
        }
        (Crop::Cabbage, _) => {
            disc(world, x, z, y, 5, CROP_LEAF_DARK);
            ball(world, x, y + 5, z, 5, 4, 5, CABBAGE_OUT, CROP_LEAF_DARK);
            ball(world, x, y + 6, z, 3, 3, 3, CABBAGE_IN, CABBAGE_IN);
        }
    }
}

/// Highest planted-crop voxel above `soil_y` near `(x, z)`, or `soil_y` when the square is bare.
pub fn crop_top(world: &World, x: i32, z: i32, soil_y: i32) -> i32 {
    let mut top = soil_y;
    for y in (soil_y + 1)..(soil_y + 1 + MAX_ABOVE) {
        for dz in -ERASE_R..=ERASE_R {
            for dx in -ERASE_R..=ERASE_R {
                if is_crop_voxel(world.get(IVec3::new(x + dx, y, z + dz))) {
                    top = y;
                }
            }
        }
    }
    top
}

pub fn has_voxel(world: &World, x: i32, z: i32, soil_y: i32, v: Voxel) -> bool {
    for y in (soil_y + 1)..(soil_y + 1 + MAX_ABOVE) {
        for dz in -ERASE_R..=ERASE_R {
            for dx in -ERASE_R..=ERASE_R {
                if world.get(IVec3::new(x + dx, y, z + dz)) == v {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::IVec3;

    fn bed() -> (World, IVec3) {
        let mut world = World::new(IVec3::new(4, 2, 4));
        let soil = IVec3::new(40, 4, 40);
        for z in 10..120 {
            for x in 10..120 {
                world.set(IVec3::new(x, 4, z), GRASS1);
                world.set(IVec3::new(x, 3, z), DIRT1);
            }
        }
        (world, soil)
    }

    /// Plants snap to the middle of their square, which may not be the voxel that was clicked.
    fn plot_at(soil: IVec3) -> (i32, i32) {
        cell_center(cell_of(soil.x, soil.z))
    }

    #[test]
    fn planting_spends_a_seed_and_leaves_a_sprout() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        let before = farm.seeds[Crop::Wheat as usize];
        assert!(farm.try_plant(&mut world, soil));
        assert_eq!(farm.seeds[Crop::Wheat as usize], before - 1);
        assert_eq!(farm.plot_count(), 1);
        let (x, z) = plot_at(soil);
        assert!(has_voxel(&world, x, z, soil.y, SPROUT));
        assert_eq!(world.get(IVec3::new(x, soil.y, z)), TILLED);
        assert!(!farm.try_plant(&mut world, soil), "the square is already planted");
    }

    #[test]
    fn an_empty_pouch_cannot_plant() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        farm.seeds = [0; 5];
        assert!(!farm.try_plant(&mut world, soil));
        assert_eq!(farm.plot_count(), 0);
    }

    #[test]
    fn stone_and_tree_trunks_are_not_a_field() {
        let (mut world, soil) = bed();
        world.set(soil, STONE1);
        let mut farm = Farm::new();
        assert!(!farm.try_plant(&mut world, soil));

        let (mut world, soil) = bed();
        let (x, z) = plot_at(soil);
        world.set(IVec3::new(x, soil.y + 6, z), BIRCH_W1);
        assert!(!farm.try_plant(&mut world, soil));
    }

    #[test]
    fn seeds_grow_until_they_can_be_harvested() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        farm.select(Crop::Wheat);
        assert!(farm.try_plant(&mut world, soil));
        let (x, z) = plot_at(soil);
        let sprout = crop_top(&world, x, z, soil.y);
        farm.grow(&mut world, 6.1);
        let young = crop_top(&world, x, z, soil.y);
        assert!(young > sprout, "sprout {sprout} should be taller once it grows, got {young}");
        farm.grow(&mut world, 6.1);
        farm.grow(&mut world, 6.1);
        let ripe = crop_top(&world, x, z, soil.y);
        assert!(ripe > young);
        assert!(has_voxel(&world, x, z, soil.y, WHEAT_EAR_A));

        let seeds_before = farm.seeds[Crop::Wheat as usize];
        // Cut one voxel of the ear. The whole plant comes in.
        let ear = (soil.y + 1..soil.y + MAX_ABOVE)
            .flat_map(|y| {
                (-ERASE_R..=ERASE_R).flat_map(move |dz| {
                    (-ERASE_R..=ERASE_R).map(move |dx| IVec3::new(x + dx, y, z + dz))
                })
            })
            .find(|&p| world.get(p) == WHEAT_EAR_A)
            .expect("ripe wheat has an ear");
        farm.collect(&mut world, &[(ear, WHEAT_EAR_A)]);
        assert_eq!(farm.plot_count(), 0);
        assert!(farm.produce[Crop::Wheat as usize] >= 2);
        assert!(farm.seeds[Crop::Wheat as usize] > seeds_before);
        assert_eq!(crop_top(&world, x, z, soil.y), soil.y, "the ripe plant is gone");
        assert_eq!(world.get(IVec3::new(x, soil.y, z)), TILLED, "the bed stays for the next seed");
    }

    #[test]
    fn cutting_a_sprout_gives_the_seed_back_and_no_food() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        farm.seeds[Crop::Pumpkin as usize] = 1;
        farm.select(Crop::Pumpkin);
        assert!(farm.try_plant(&mut world, soil));
        assert_eq!(farm.seeds[Crop::Pumpkin as usize], 0);
        let (x, z) = plot_at(soil);
        let tip = IVec3::new(x, soil.y + 2, z);
        assert_eq!(world.get(tip), SPROUT);
        farm.collect(&mut world, &[(tip, SPROUT)]);
        assert_eq!(farm.seeds[Crop::Pumpkin as usize], 1);
        assert_eq!(farm.produce[Crop::Pumpkin as usize], 0);
        assert_eq!(farm.plot_count(), 0);
    }

    #[test]
    fn each_crop_ripens_into_its_own_colours() {
        let expect = [
            (Crop::Wheat, WHEAT_EAR_A),
            (Crop::Pumpkin, PUMPKIN_A),
            (Crop::Tomato, TOMATO_RED),
            (Crop::Potato, POTATO),
            (Crop::Cabbage, CABBAGE_IN),
        ];
        for (i, (crop, marker)) in expect.into_iter().enumerate() {
            let (mut world, soil) = bed();
            let soil = soil + IVec3::new(i as i32, 0, 0);
            let mut farm = Farm::new();
            farm.select(crop);
            assert!(farm.try_plant(&mut world, soil), "{}", crop.name());
            let step = crop.stage_seconds() + 0.05;
            farm.grow(&mut world, step);
            farm.grow(&mut world, step);
            farm.grow(&mut world, step);
            let (x, z) = plot_at(soil);
            assert!(has_voxel(&world, x, z, soil.y, marker), "{} never grew a {marker}", crop.name());
        }
    }

    #[test]
    fn cutting_wild_wheat_fills_the_pouch() {
        let (mut world, soil) = bed();
        // A whole strand, as tall as the field grows them.
        for y in 1..70 {
            world.set(IVec3::new(soil.x, soil.y + y, soil.z), WHEAT_GOLD1);
        }
        let mut farm = Farm::new();
        let before_seeds = farm.seeds[Crop::Wheat as usize];
        let before_grain = farm.produce[Crop::Wheat as usize];
        let removed: Vec<_> = (1..70).map(|y| (IVec3::new(soil.x, soil.y + y, soil.z), WHEAT_GOLD1)).collect();
        farm.collect(&mut world, &removed);
        assert!(farm.seeds[Crop::Wheat as usize] > before_seeds);
        assert!(farm.produce[Crop::Wheat as usize] > before_grain);
    }

    #[test]
    fn a_blast_frees_an_erased_plant_and_a_nick_does_not() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        farm.select(Crop::Pumpkin);
        let seeds = farm.seeds[Crop::Pumpkin as usize];
        assert!(farm.try_plant(&mut world, soil));
        let (x, z) = plot_at(soil);
        let tip = IVec3::new(x, soil.y + 2, z);
        let tip_v = world.get(tip);
        world.set(tip, EMPTY);
        farm.release(&world, &[(tip, tip_v)]);
        assert_eq!(farm.plot_count(), 1, "a nicked plant still occupies its square");

        let mut gone = Vec::new();
        for y in (soil.y + 1)..(soil.y + 20) {
            for dz in -ERASE_R..=ERASE_R {
                for dx in -ERASE_R..=ERASE_R {
                    let p = IVec3::new(x + dx, y, z + dz);
                    let v = world.get(p);
                    if is_crop_voxel(v) {
                        gone.push((p, v));
                        world.set(p, EMPTY);
                    }
                }
            }
        }
        farm.release(&world, &gone);
        assert_eq!(farm.plot_count(), 0);
        assert_eq!(farm.seeds[Crop::Pumpkin as usize], seeds - 1, "a blast does not refund the seed");
        assert_eq!(farm.produce[Crop::Pumpkin as usize], 0);
        assert!(farm.try_plant(&mut world, soil), "the square can be planted again");
    }

    #[test]
    fn a_plant_does_not_dig_a_hole_in_a_slope() {
        let (mut world, soil) = bed();
        let (x, z) = plot_at(soil);
        let step = IVec3::new(x + 3, soil.y + 1, z);
        world.set(step, DIRT1);
        world.set(step + IVec3::Y, GRASS1);
        let mut farm = Farm::new();
        farm.select(Crop::Pumpkin);
        assert!(farm.try_plant(&mut world, soil));
        farm.grow(&mut world, 12.0);
        assert_eq!(world.get(step), DIRT1, "the leaf disc must not replace the hillside");
        let leaf = (soil.y + 1..soil.y + 20)
            .flat_map(|y| {
                (-ERASE_R..=ERASE_R).flat_map(move |dz| {
                    (-ERASE_R..=ERASE_R).map(move |dx| IVec3::new(x + dx, y, z + dz))
                })
            })
            .find(|&p| is_crop_voxel(world.get(p)))
            .expect("the pumpkin grew a leaf");
        let leaf_v = world.get(leaf);
        farm.collect(&mut world, &[(leaf, leaf_v)]);
        assert_eq!(world.get(step), DIRT1, "harvesting must not leave a hole");
    }

    #[test]
    fn planting_takes_the_wheat_ear_that_sticks_out_of_the_bed() {
        let (mut world, soil) = bed();
        let (x, z) = plot_at(soil);
        for dy in 0..24 {
            world.set(IVec3::new(x + 8, soil.y + 1 + dy, z), WHEAT_STEM1);
        }
        let ear = IVec3::new(x + 11, soil.y + 20, z);
        world.set(ear - IVec3::X, WHEAT_GOLD1);
        world.set(ear, WHEAT_GOLD1);
        let leaf = IVec3::new(x + 11, soil.y + 12, z);
        world.set(leaf, GRASS4);
        let ground = IVec3::new(x + 11, soil.y, z);
        let mut farm = Farm::new();
        assert!(farm.try_plant(&mut world, soil));
        assert_eq!(world.get(ear), EMPTY, "the ear past the bed is cleared");
        assert_eq!(world.get(leaf), EMPTY, "a leaf with nothing under it is cleared");
        assert_eq!(world.get(ground), GRASS1, "the fringe does not peel the ground");
    }

    #[test]
    fn two_squares_grow_without_wiping_each_other_out() {
        let (mut world, soil) = bed();
        let mut farm = Farm::new();
        farm.select(Crop::Cabbage);
        assert!(farm.try_plant(&mut world, soil));
        let other = soil + IVec3::new(CELL, 0, 0);
        farm.select(Crop::Tomato);
        assert!(farm.try_plant(&mut world, other));
        farm.grow(&mut world, 20.0);
        farm.grow(&mut world, 20.0);
        farm.grow(&mut world, 20.0);
        let (cx, cz) = plot_at(soil);
        let (tx, tz) = plot_at(other);
        assert!(has_voxel(&world, cx, cz, soil.y, CABBAGE_OUT) || has_voxel(&world, cx, cz, soil.y, CABBAGE_IN));
        assert!(has_voxel(&world, tx, tz, other.y, TOMATO_RED));
        assert_eq!(farm.plot_count(), 2);
    }
}
