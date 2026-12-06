//! Chickens and cows. Wheat queues a production cycle; the cycle lays an egg or gives milk.
//!
//! This module does not know about coins, the market, or the screen. Egg and milk prices
//! live with the market. A feed spends wheat only, and buying an animal is someone else's
//! coins: [`Herd::add`] just makes room for one more.
//!
use voxel_engine::{IVec3, Voxel, VoxelGrid, World};

use crate::palette::*;

/// Grass west of the tractor, in front of the hero wheat. `(x, z)`; the game supplies `y`.
/// The pen moved with the farm when the countryside grew around it.
pub const CHICKEN_SLOTS: [(i32, i32); 6] = [
    (470 + crate::courtyard::MARGIN, 800 + crate::courtyard::MARGIN),
    (500 + crate::courtyard::MARGIN, 790 + crate::courtyard::MARGIN),
    (445 + crate::courtyard::MARGIN, 830 + crate::courtyard::MARGIN),
    (520 + crate::courtyard::MARGIN, 820 + crate::courtyard::MARGIN),
    (455 + crate::courtyard::MARGIN, 760 + crate::courtyard::MARGIN),
    (490 + crate::courtyard::MARGIN, 850 + crate::courtyard::MARGIN),
];

/// A cow needs more verge than a chicken. Same coordinates: `(x, z)`.
pub const COW_SLOTS: [(i32, i32); 3] = [
    (400 + crate::courtyard::MARGIN, 780 + crate::courtyard::MARGIN),
    (380 + crate::courtyard::MARGIN, 840 + crate::courtyard::MARGIN),
    (420 + crate::courtyard::MARGIN, 900 + crate::courtyard::MARGIN),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnimalKind {
    Chicken,
    Cow,
}

/// One animal. `queued` is seconds of production still waiting to finish.
/// `held` is eggs or milk sitting on the animal until the player takes them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Animal {
    pub kind: AnimalKind,
    pub queued: f32,
    pub held: u32,
}

/// What a tick finished. The count is how many of that product landed this tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HerdEvent {
    Laid(u32),
    Milked(u32),
}

#[derive(Clone, Debug)]
pub struct Herd {
    /// Insertion order. The chicken from [`Herd::new`] is first and was not bought.
    pub animals: Vec<Animal>,
    pub eggs: u32,
    pub milk: u32,
    /// Successful feeds, one per animal fed, not per wheat spent.
    pub fed_total: u32,
    /// Animals added with [`Herd::add`]. The starting chicken is not counted.
    pub bought: u32,
    /// Times a nest filled to its cap. Gathering does not take this back.
    pub nests_filled: u32,
}

impl Herd {
    /// One hungry chicken, an empty basket, and nothing bought or fed.
    pub fn new() -> Self {
        Self {
            animals: vec![Animal {
                kind: AnimalKind::Chicken,
                queued: 0.0,
                held: 0,
            }],
            eggs: 0,
            milk: 0,
            fed_total: 0,
            bought: 0,
            nests_filled: 0,
        }
    }

    pub fn chickens(&self) -> usize {
        self.count(AnimalKind::Chicken)
    }

    pub fn cows(&self) -> usize {
        self.count(AnimalKind::Cow)
    }

    /// Animals of that kind with no production queued.
    pub fn hungry_chickens(&self) -> usize {
        self.hungry(AnimalKind::Chicken)
    }

    pub fn hungry_cows(&self) -> usize {
        self.hungry(AnimalKind::Cow)
    }

    /// Feeds one animal of `kind` that still has queue room, the one with the least
    /// time already queued (the earlier one, when they match). Spends [`feed_cost`] wheat.
    pub fn feed(&mut self, kind: AnimalKind, wheat: &mut u32) -> Result<(), String> {
        let mut choice: Option<usize> = None;
        let mut seen = false;
        for (i, animal) in self.animals.iter().enumerate() {
            if animal.kind != kind {
                continue;
            }
            seen = true;
            if !has_queue_room(animal.queued, kind) {
                continue;
            }
            let take = choice.is_none_or(|j| animal.queued < self.animals[j].queued);
            if take {
                choice = Some(i);
            }
        }
        if !seen {
            return Err(match kind {
                AnimalKind::Chicken => "NO CHICKEN TO FEED",
                AnimalKind::Cow => "NO COW TO FEED",
            }
            .into());
        }
        let Some(i) = choice else {
            return Err(match kind {
                AnimalKind::Chicken => "THIS CHICKEN IS FULL",
                AnimalKind::Cow => "THIS COW IS FULL",
            }
            .into());
        };
        let cost = feed_cost(kind);
        if *wheat < cost {
            return Err("NO WHEAT TO FEED IT".into());
        }
        *wheat -= cost;
        self.animals[i].queued += cycle_seconds(kind);
        self.fed_total += 1;
        Ok(())
    }

    /// Advances every queue by `dt` seconds. A finished cycle sits on the animal
    /// until [`gather`](Self::gather). A full nest pauses the queue, so wheat already
    /// fed is not lost. An empty queue produces nothing.
    pub fn tick(&mut self, dt: f32) -> Vec<HerdEvent> {
        let mut laid = 0u32;
        let mut milked = 0u32;
        if dt > 0.0 {
            for animal in &mut self.animals {
                let cap = nest_cap(animal.kind);
                let room = cap.saturating_sub(animal.held);
                let before = animal.held;
                let n = take_products(&mut animal.queued, dt, cycle_seconds(animal.kind), room);
                animal.held += n;
                if animal.kind == AnimalKind::Chicken && before < cap && animal.held >= cap {
                    self.nests_filled += 1;
                }
                match animal.kind {
                    AnimalKind::Chicken => laid += n,
                    AnimalKind::Cow => milked += n,
                }
            }
        }
        let mut events = Vec::new();
        if laid > 0 {
            events.push(HerdEvent::Laid(laid));
        }
        if milked > 0 {
            events.push(HerdEvent::Milked(milked));
        }
        events
    }

    /// The animal index of the `nth` animal of `kind`, in pen order.
    pub fn index_of(&self, kind: AnimalKind, nth: usize) -> Option<usize> {
        self.animals.iter().enumerate().filter(|(_, a)| a.kind == kind).nth(nth).map(|(i, _)| i)
    }

    /// Eggs or milk waiting on that animal. Zero when the index is missing.
    pub fn held_at(&self, index: usize) -> u32 {
        self.animals.get(index).map(|a| a.held).unwrap_or(0)
    }

    /// Moves everything that animal is holding into the barn piles (`eggs` / `milk`).
    pub fn gather(&mut self, index: usize) -> Result<u32, String> {
        let Some(animal) = self.animals.get_mut(index) else {
            return Err("NOTHING TO GATHER".into());
        };
        if animal.held == 0 {
            return Err("NOTHING TO GATHER".into());
        }
        let n = animal.held;
        let kind = animal.kind;
        animal.held = 0;
        match kind {
            AnimalKind::Chicken => self.eggs += n,
            AnimalKind::Cow => self.milk += n,
        }
        Ok(n)
    }

    /// Appends one animal under the slot cap. Does not spend coins.
    pub fn add(&mut self, kind: AnimalKind) -> Result<(), String> {
        if self.count(kind) >= cap(kind) {
            return Err(match kind {
                AnimalKind::Chicken => "NO ROOM FOR ANOTHER CHICKEN",
                AnimalKind::Cow => "NO ROOM FOR ANOTHER COW",
            }
            .into());
        }
        self.animals.push(Animal { kind, queued: 0.0, held: 0 });
        self.bought += 1;
        Ok(())
    }

    fn count(&self, kind: AnimalKind) -> usize {
        self.animals.iter().filter(|a| a.kind == kind).count()
    }

    fn hungry(&self, kind: AnimalKind) -> usize {
        self.animals
            .iter()
            .filter(|a| a.kind == kind && a.queued == 0.0)
            .count()
    }
}

/// Coins to buy one. The herd does not spend them. The market keeps the price the
/// player actually pays; this stays as the herd's own figure.
#[allow(dead_code)]
pub fn cost(kind: AnimalKind) -> u32 {
    match kind {
        AnimalKind::Chicken => 25,
        AnimalKind::Cow => 80,
    }
}

/// Wheat one feed takes from the barn.
pub fn feed_cost(kind: AnimalKind) -> u32 {
    match kind {
        AnimalKind::Chicken => 1,
        AnimalKind::Cow => 4,
    }
}

/// Seconds from a feed to the egg or the milk it pays for.
pub fn cycle_seconds(kind: AnimalKind) -> f32 {
    match kind {
        AnimalKind::Chicken => 8.0,
        AnimalKind::Cow => 14.0,
    }
}

fn queue_cycles(kind: AnimalKind) -> u32 {
    match kind {
        AnimalKind::Chicken => 3,
        AnimalKind::Cow => 2,
    }
}

fn cap(kind: AnimalKind) -> usize {
    match kind {
        AnimalKind::Chicken => CHICKEN_SLOTS.len(),
        AnimalKind::Cow => COW_SLOTS.len(),
    }
}

fn queue_limit(kind: AnimalKind) -> f32 {
    cycle_seconds(kind) * queue_cycles(kind) as f32
}

/// Eggs or pails one animal will hold before it stops producing.
fn nest_cap(kind: AnimalKind) -> u32 {
    match kind {
        AnimalKind::Chicken => 3,
        AnimalKind::Cow => 2,
    }
}

fn has_queue_room(queued: f32, kind: AnimalKind) -> bool {
    queued + cycle_seconds(kind) <= queue_limit(kind) + 1e-3
}

/// Seconds of queued work small enough to treat as empty.
const TIME_EPS: f32 = 1e-4;

/// Finishes a product whenever a cycle's remaining time runs out, up to `room` products.
/// `room` of 0 pauses the queue: queued time stays put. Queued time is packed in whole
/// cycles, so a partial cycle is the front of the queue.
fn take_products(queued: &mut f32, dt: f32, cycle: f32, room: u32) -> u32 {
    if room == 0 || *queued <= TIME_EPS || dt <= TIME_EPS || cycle <= TIME_EPS {
        return 0;
    }
    let mut left = dt;
    let mut n = 0u32;
    let guard = ((*queued / cycle).ceil() as u32).saturating_add(1).min(room);
    for _ in 0..guard {
        if *queued <= TIME_EPS || left <= TIME_EPS || n >= room {
            break;
        }
        let rem = *queued % cycle;
        // An exact multiple means a full cycle is still ahead, not a product already due.
        let until = if rem <= TIME_EPS { cycle } else { rem }.min(*queued);
        if left + TIME_EPS >= until {
            *queued -= until;
            left -= until;
            if *queued <= TIME_EPS {
                *queued = 0.0;
            }
            n += 1;
        } else {
            *queued -= left;
            if *queued <= TIME_EPS {
                *queued = 0.0;
            }
            break;
        }
    }
    n
}

/// Three wood posts around the first chicken, clear of the tractor and the wheat.
pub fn stamp_pen(world: &mut World) {
    let posts = [
        (430 + crate::courtyard::MARGIN, 780 + crate::courtyard::MARGIN),
        (430 + crate::courtyard::MARGIN, 830 + crate::courtyard::MARGIN),
        (510 + crate::courtyard::MARGIN, 830 + crate::courtyard::MARGIN),
    ];
    for (x, z) in posts {
        let y = crate::courtyard::terrain_y(x, z);
        for dy in 1..24 {
            world.set(IVec3::new(x, y + dy, z), WOOD1);
            world.set(IVec3::new(x + 1, y + dy, z), WOOD3);
            world.set(IVec3::new(x, y + dy, z + 1), WOOD2);
        }
        world.set(IVec3::new(x, y + 24, z), WOOD4);
        world.set(IVec3::new(x + 1, y + 24, z), WOOD4);
        world.set(IVec3::new(x, y + 24, z + 1), WOOD4);
    }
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

/// A white hen, about 20 voxels tall: body, head, beak, comb, and two legs.
pub fn chicken_model() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(16, 20, 18));
    let mut put = |x0, x1, y0, y1, z0, z1, v: Voxel| {
        fill_grid(&mut g, x0, x1, y0, y1, z0, z1, v);
    };
    // Body and wings. The beak points toward -Z.
    put(3, 14, 6, 12, 6, 15, BIRCH_W1);
    put(4, 13, 6, 8, 7, 14, BIRCH_W2);
    put(2, 4, 7, 11, 7, 13, BIRCH_W2);
    put(13, 15, 7, 11, 7, 13, BIRCH_W2);
    put(5, 12, 9, 14, 14, 18, BIRCH_W1);
    put(6, 11, 12, 16, 16, 18, BIRCH_W2);
    // Neck, head, comb, wattle, beak.
    put(6, 11, 11, 14, 5, 9, BIRCH_W1);
    put(5, 12, 13, 18, 2, 8, BIRCH_W1);
    put(7, 10, 17, 20, 3, 7, TRACTOR_RED1);
    put(7, 10, 12, 14, 2, 4, TRACTOR_RED1);
    put(7, 10, 14, 16, 0, 2, WHEAT_GOLD1);
    // Legs and feet.
    put(5, 7, 1, 6, 9, 11, CHARCOAL2);
    put(10, 12, 1, 6, 9, 11, CHARCOAL2);
    put(4, 8, 0, 1, 8, 12, TIRE1);
    put(9, 13, 0, 1, 8, 12, TIRE1);
    drop(put);
    g.set(IVec3::new(6, 16, 2), CHARCOAL1);
    g.set(IVec3::new(10, 16, 2), CHARCOAL1);
    g
}

/// A white cow with charcoal spots, larger than the hen: body, head, four legs, snout.
pub fn cow_model() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(22, 24, 36));
    let mut put = |x0, x1, y0, y1, z0, z1, v: Voxel| {
        fill_grid(&mut g, x0, x1, y0, y1, z0, z1, v);
    };
    // Four legs, hooves, then the barrel of the body. The nose points toward -Z.
    put(3, 7, 2, 10, 8, 12, BIRCH_W1);
    put(15, 19, 2, 10, 8, 12, BIRCH_W1);
    put(3, 7, 2, 10, 22, 26, BIRCH_W1);
    put(15, 19, 2, 10, 22, 26, BIRCH_W1);
    put(3, 7, 0, 2, 8, 12, TIRE1);
    put(15, 19, 0, 2, 8, 12, TIRE1);
    put(3, 7, 0, 2, 22, 26, TIRE1);
    put(15, 19, 0, 2, 22, 26, TIRE1);
    put(2, 20, 9, 18, 7, 28, BIRCH_W1);
    put(4, 18, 9, 12, 10, 26, BIRCH_W2);
    put(4, 9, 14, 18, 12, 17, CHARCOAL1);
    put(12, 17, 13, 17, 19, 24, CHARCOAL2);
    // Neck, head, ears, horns, snout.
    put(6, 16, 12, 19, 4, 8, BIRCH_W1);
    put(5, 17, 14, 22, 2, 8, BIRCH_W1);
    put(2, 5, 18, 21, 3, 6, BIRCH_W2);
    put(17, 21, 18, 21, 3, 6, BIRCH_W2);
    put(5, 7, 21, 24, 4, 6, WHEAT_GOLD1);
    put(15, 17, 21, 24, 4, 6, WHEAT_GOLD1);
    put(7, 15, 14, 18, 0, 3, WHEAT_GOLD1);
    // Tail, tuft, and udder.
    put(10, 13, 13, 18, 27, 33, BIRCH_W2);
    put(9, 14, 11, 16, 32, 36, CHARCOAL1);
    put(8, 14, 6, 10, 16, 21, WHEAT_GOLD1);
    drop(put);
    g.set(IVec3::new(8, 15, 0), CHARCOAL1);
    g.set(IVec3::new(13, 15, 0), CHARCOAL1);
    g.set(IVec3::new(7, 19, 2), CHARCOAL2);
    g.set(IVec3::new(14, 19, 2), CHARCOAL2);
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_herd_has_one_hungry_chicken() {
        let herd = Herd::new();
        assert_eq!(herd.chickens(), 1);
        assert_eq!(herd.cows(), 0);
        assert_eq!(herd.hungry_chickens(), 1);
        assert_eq!(herd.hungry_cows(), 0);
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.milk, 0);
        assert_eq!(herd.fed_total, 0);
        assert_eq!(herd.bought, 0);
        assert_eq!(herd.animals[0].queued, 0.0);
        let m = crate::courtyard::MARGIN;
        assert_eq!(
            CHICKEN_SLOTS,
            [
                (470 + m, 800 + m),
                (500 + m, 790 + m),
                (445 + m, 830 + m),
                (520 + m, 820 + m),
                (455 + m, 760 + m),
                (490 + m, 850 + m)
            ]
        );
        assert_eq!(COW_SLOTS, [(400 + m, 780 + m), (380 + m, 840 + m), (420 + m, 900 + m)]);
    }

    #[test]
    fn feeding_a_chicken_lays_one_egg_after_a_cycle() {
        let mut herd = Herd::new();
        let mut wheat = 1u32;
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert_eq!(wheat, 0);
        assert_eq!(herd.fed_total, 1);
        assert_eq!(herd.hungry_chickens(), 0);
        assert_eq!(herd.animals[0].queued, cycle_seconds(AnimalKind::Chicken));
        let events = herd.tick(8.0);
        assert_eq!(events, vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.animals[0].held, 1);
        assert_eq!(herd.eggs, 0, "the egg stays in the nest until it is taken");
        assert_eq!(herd.gather(0).unwrap(), 1);
        assert_eq!(herd.eggs, 1);
        assert_eq!(herd.animals[0].held, 0);
        assert_eq!(herd.milk, 0);
        assert_eq!(herd.animals[0].queued, 0.0);
        assert_eq!(herd.hungry_chickens(), 1);
        assert!(herd.tick(8.0).is_empty());
        assert_eq!(herd.eggs, 1);
    }

    #[test]
    fn a_partial_cycle_carries_and_extra_time_does_not_lay_more() {
        let mut herd = Herd::new();
        let mut wheat = 1u32;
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert!(herd.tick(3.0).is_empty());
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.animals[0].queued, 5.0);
        assert_eq!(herd.tick(5.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.animals[0].queued, 0.0);
        assert_eq!(herd.animals[0].held, 1);
        assert_eq!(herd.eggs, 0);

        let mut wheat = 1u32;
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert_eq!(herd.tick(100.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.animals[0].held, 2);
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.animals[0].queued, 0.0);
    }

    #[test]
    fn feeding_with_no_wheat_changes_nothing() {
        let mut herd = Herd::new();
        let mut wheat = 0u32;
        let err = herd.feed(AnimalKind::Chicken, &mut wheat).unwrap_err();
        assert_eq!(err, "NO WHEAT TO FEED IT");
        assert_eq!(wheat, 0);
        assert_eq!(herd.fed_total, 0);
        assert_eq!(herd.animals[0].queued, 0.0);
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.hungry_chickens(), 1);
    }

    #[test]
    fn a_chicken_queues_three_cycles_and_no_more() {
        let mut herd = Herd::new();
        let mut wheat = 10u32;
        for _ in 0..3 {
            herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        }
        assert_eq!(wheat, 7);
        assert_eq!(herd.fed_total, 3);
        assert_eq!(herd.animals[0].queued, 24.0);
        let err = herd.feed(AnimalKind::Chicken, &mut wheat).unwrap_err();
        assert_eq!(err, "THIS CHICKEN IS FULL");
        assert_eq!(wheat, 7);
        assert_eq!(herd.fed_total, 3);
        assert_eq!(herd.tick(8.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.tick(8.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.tick(8.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.animals[0].held, 3);
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.nests_filled, 1);
        assert_eq!(herd.animals[0].queued, 0.0);
        assert!(herd.tick(8.0).is_empty());
    }

    #[test]
    fn a_full_nest_pauses_the_next_egg_until_it_is_taken() {
        let mut herd = Herd::new();
        let mut wheat = 10u32;
        for _ in 0..3 {
            herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        }
        herd.tick(24.0);
        assert_eq!(herd.animals[0].held, 3);
        assert_eq!(herd.nests_filled, 1);
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert!(herd.tick(8.0).is_empty(), "a full nest does not take the next egg");
        assert!(herd.animals[0].queued > 7.0, "the feed is still queued");
        assert_eq!(herd.gather(0).unwrap(), 3);
        assert_eq!(herd.eggs, 3);
        assert_eq!(herd.tick(8.0), vec![HerdEvent::Laid(1)]);
        assert_eq!(herd.animals[0].held, 1);
        assert_eq!(herd.nests_filled, 1, "gathering does not fill the nest again");
    }

    #[test]
    fn feed_picks_the_least_queued_animal() {
        let mut herd = Herd::new();
        herd.add(AnimalKind::Chicken).unwrap();
        let mut wheat = 4u32;
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert_eq!(herd.animals[0].queued, 8.0);
        assert_eq!(herd.animals[1].queued, 0.0);
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert_eq!(herd.animals[0].queued, 8.0);
        assert_eq!(herd.animals[1].queued, 8.0);
        herd.feed(AnimalKind::Chicken, &mut wheat).unwrap();
        assert_eq!(herd.animals[0].queued, 16.0);
        assert_eq!(herd.animals[1].queued, 8.0);
        assert_eq!(herd.tick(8.0), vec![HerdEvent::Laid(2)]);
        assert_eq!(herd.animals[0].queued, 8.0);
        assert_eq!(herd.animals[1].queued, 0.0);
    }

    #[test]
    fn a_cow_eats_four_wheat_and_gives_one_milk() {
        let mut herd = Herd::new();
        let mut wheat = 4u32;
        assert_eq!(
            herd.feed(AnimalKind::Cow, &mut wheat).unwrap_err(),
            "NO COW TO FEED"
        );
        assert_eq!(wheat, 4);
        herd.add(AnimalKind::Cow).unwrap();
        assert_eq!(herd.bought, 1);
        assert_eq!(herd.cows(), 1);
        assert_eq!(herd.hungry_cows(), 1);
        wheat = 3;
        assert_eq!(
            herd.feed(AnimalKind::Cow, &mut wheat).unwrap_err(),
            "NO WHEAT TO FEED IT"
        );
        assert_eq!(wheat, 3);
        assert_eq!(herd.fed_total, 0);
        wheat = 4;
        herd.feed(AnimalKind::Cow, &mut wheat).unwrap();
        assert_eq!(wheat, 0);
        assert_eq!(feed_cost(AnimalKind::Cow), 4);
        assert_eq!(herd.tick(14.0), vec![HerdEvent::Milked(1)]);
        let cow = herd.index_of(AnimalKind::Cow, 0).unwrap();
        assert_eq!(herd.held_at(cow), 1);
        assert_eq!(herd.milk, 0);
        assert_eq!(herd.gather(cow).unwrap(), 1);
        assert_eq!(herd.milk, 1);
        assert_eq!(herd.eggs, 0);
        assert_eq!(herd.hungry_cows(), 1);
        assert!(herd.tick(14.0).is_empty());
    }

    #[test]
    fn a_cow_queues_two_cycles_and_the_yard_holds_three() {
        let mut herd = Herd::new();
        herd.add(AnimalKind::Cow).unwrap();
        let mut wheat = 20u32;
        herd.feed(AnimalKind::Cow, &mut wheat).unwrap();
        herd.feed(AnimalKind::Cow, &mut wheat).unwrap();
        assert_eq!(wheat, 12);
        assert_eq!(
            herd.feed(AnimalKind::Cow, &mut wheat).unwrap_err(),
            "THIS COW IS FULL"
        );
        assert_eq!(wheat, 12);
        assert_eq!(herd.tick(14.0), vec![HerdEvent::Milked(1)]);
        assert_eq!(herd.tick(14.0), vec![HerdEvent::Milked(1)]);
        assert_eq!(herd.held_at(herd.index_of(AnimalKind::Cow, 0).unwrap()), 2);
        assert_eq!(herd.milk, 0);
        assert_eq!(herd.nests_filled, 0, "a cow's pail is not the chicken nest");
        for _ in 0..2 {
            herd.add(AnimalKind::Cow).unwrap();
        }
        assert_eq!(herd.cows(), 3);
        assert_eq!(herd.bought, 3);
        assert_eq!(
            herd.add(AnimalKind::Cow).unwrap_err(),
            "NO ROOM FOR ANOTHER COW"
        );
        assert_eq!(herd.cows(), 3);
        assert_eq!(herd.bought, 3);
        assert_eq!(cost(AnimalKind::Chicken), 25);
        assert_eq!(cost(AnimalKind::Cow), 80);
        assert_eq!(cycle_seconds(AnimalKind::Cow), 14.0);
    }

    #[test]
    fn five_added_chickens_fill_the_yard_and_the_sixth_does_not() {
        let mut herd = Herd::new();
        for _ in 0..5 {
            herd.add(AnimalKind::Chicken).unwrap();
        }
        assert_eq!(herd.chickens(), 6);
        assert_eq!(herd.bought, 5);
        assert_eq!(herd.hungry_chickens(), 6);
        assert_eq!(
            herd.add(AnimalKind::Chicken).unwrap_err(),
            "NO ROOM FOR ANOTHER CHICKEN"
        );
        assert_eq!(herd.chickens(), 6);
        assert_eq!(herd.bought, 5);
        assert_eq!(feed_cost(AnimalKind::Chicken), 1);
        assert_eq!(cycle_seconds(AnimalKind::Chicken), 8.0);
    }

    #[test]
    fn animal_models_are_solid_and_the_cow_is_larger() {
        let chicken = chicken_model();
        let cow = cow_model();
        assert!(
            chicken.solid_count() > 40,
            "chicken {}",
            chicken.solid_count()
        );
        assert!(cow.solid_count() > 40, "cow {}", cow.solid_count());
        assert!(
            (16..=20).contains(&chicken.size.y),
            "chicken height {}",
            chicken.size.y
        );
        assert!(cow.size.y > chicken.size.y);
        assert!(cow.solid_count() > chicken.solid_count());
    }
}
