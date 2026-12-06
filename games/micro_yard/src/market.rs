//! What the harvest is for: orders that pay coins, and things to spend the coins on.
//!
//! Three orders are open at a time. An order is delivered by itself the moment the barn
//! holds enough, and a new one takes its place. Coins buy seeds of the crops that do
//! not grow wild, and upgrades that make the farm faster. A short guide walks a new
//! player through the first harvest.

use crate::farm::{Crop, FarmEvent};

/// Seeds in one bag from the market.
pub const SEED_BAG: u32 = 5;
/// The price of the trophy that ends the game's long goal.
pub const TROPHY_COST: u32 = 1500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Order {
    pub crop: Crop,
    pub amount: u32,
    pub reward: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upgrade {
    Fertiliser = 0,
    WideScythe = 1,
    SeedDrill = 2,
    RichHarvest = 3,
}

impl Upgrade {
    pub const ALL: [Upgrade; 4] = [Upgrade::Fertiliser, Upgrade::WideScythe, Upgrade::SeedDrill, Upgrade::RichHarvest];

    pub fn name(self) -> &'static str {
        match self {
            Upgrade::Fertiliser => "FERTILISER",
            Upgrade::WideScythe => "WIDE SCYTHE",
            Upgrade::SeedDrill => "SEED DRILL",
            Upgrade::RichHarvest => "RICH HARVEST",
        }
    }

    pub fn effect(self) -> &'static str {
        match self {
            Upgrade::Fertiliser => "PLANTS GROW FASTER",
            Upgrade::WideScythe => "ONE SWING CUTS WIDER",
            Upgrade::SeedDrill => "F PLANTS A WHOLE PATCH",
            Upgrade::RichHarvest => "+1 FOOD PER RIPE PLANT",
        }
    }

    /// What each level costs; the length is the highest level.
    fn costs(self) -> &'static [u32] {
        match self {
            Upgrade::Fertiliser => &[40, 90, 180],
            Upgrade::WideScythe => &[50, 120],
            Upgrade::SeedDrill => &[120, 300],
            Upgrade::RichHarvest => &[80, 200],
        }
    }
}

/// One line of the market: what a number key buys.
#[derive(Clone, Debug, PartialEq)]
pub struct ShopItem {
    pub name: String,
    pub detail: String,
    /// `None` when there is nothing left to buy on this line.
    pub cost: Option<u32>,
}

/// The crops whose seeds the market sells, in the order of its first lines. Wheat is
/// not one of them: its seeds come from the fields.
pub const SEEDS_SOLD: [Crop; 4] = [Crop::Tomato, Crop::Potato, Crop::Cabbage, Crop::Pumpkin];

fn bag_cost(crop: Crop) -> u32 {
    match crop {
        Crop::Wheat => 5,
        Crop::Tomato | Crop::Potato => 20,
        Crop::Cabbage => 25,
        Crop::Pumpkin => 30,
    }
}

/// Coins one unit of food brings in an order.
fn unit_price(crop: Crop) -> u32 {
    match crop {
        Crop::Wheat => 1,
        Crop::Tomato => 6,
        Crop::Potato => 8,
        Crop::Cabbage => 16,
        Crop::Pumpkin => 20,
    }
}

/// The first steps of a new farmer, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    CutWheat,
    Plant,
    Harvest,
    Deliver,
    Buy,
    Trophy,
    Done,
}

impl Step {
    pub fn text(self) -> &'static str {
        match self {
            Step::CutWheat => "CUT WILD WHEAT: HOLD THE LEFT MOUSE BUTTON",
            Step::Plant => "LOOK AT THE GROUND AND PRESS F TO PLANT A SEED",
            Step::Harvest => "WAIT FOR A PLANT TO RIPEN, THEN CUT IT",
            Step::Deliver => "FILL AN ORDER: HARVEST WHAT IT ASKS FOR",
            Step::Buy => "PRESS TAB AND SPEND YOUR COINS AT THE MARKET",
            Step::Trophy => "EARN 1500 COINS FOR THE FARM OF THE YEAR TROPHY",
            Step::Done => "FARM OF THE YEAR! KEEP GROWING",
        }
    }
}

pub struct Market {
    pub coins: u32,
    pub orders: [Order; 3],
    /// Orders delivered so far.
    pub delivered: u32,
    levels: [u8; 4],
    pub trophy: bool,
    wheat_orders: u32,
    crop_orders: u32,
    rng: u32,
    did: [bool; 5],
}

impl Market {
    pub fn new() -> Self {
        let mut market = Self {
            coins: 0,
            orders: [Order { crop: Crop::Wheat, amount: 0, reward: 0 }; 3],
            delivered: 0,
            levels: [0; 4],
            trophy: false,
            wheat_orders: 0,
            crop_orders: 0,
            rng: 0x9e37_79b9,
            did: [false; 5],
        };
        for slot in 0..3 {
            market.orders[slot] = market.next_order(slot);
        }
        market
    }

    pub fn level(&self, upgrade: Upgrade) -> u8 {
        self.levels[upgrade as usize]
    }

    /// How fast plants grow with the fertiliser bought so far.
    pub fn growth_rate(&self) -> f32 {
        1.0 + 0.4 * self.level(Upgrade::Fertiliser) as f32
    }

    /// Squares around the one under the crosshair that the seed drill plants too.
    pub fn plant_reach(&self) -> i32 {
        self.level(Upgrade::SeedDrill) as i32
    }

    fn roll(&mut self, n: u32) -> u32 {
        // xorshift: the same orders in every game, which keeps the first minutes fair.
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng % n
    }

    /// The top order always asks for wheat, which grows wild, so there is always a way
    /// to earn the first coins. The other two ask for a planted crop, a different one each.
    fn next_order(&mut self, slot: usize) -> Order {
        if slot == 0 {
            let k = self.wheat_orders;
            self.wheat_orders += 1;
            let amount = (12.0 * 1.45f32.powi(k as i32)).min(3000.0) as u32;
            return Order { crop: Crop::Wheat, amount, reward: 10 + 6 * k };
        }
        let other = self.orders[3 - slot].crop;
        let crop = loop {
            let crop = SEEDS_SOLD[self.roll(4) as usize];
            if crop != other {
                break crop;
            }
        };
        let amount = (2 + self.crop_orders / 2 + self.roll(2)).min(14);
        self.crop_orders += 1;
        Order { crop, amount, reward: amount * unit_price(crop) }
    }

    /// Delivers every order the barn can fill, takes the food out of `produce` and
    /// pays for it. Returns the orders delivered.
    pub fn deliver(&mut self, produce: &mut [u32; 5]) -> Vec<Order> {
        let mut done = Vec::new();
        for slot in 0..3 {
            let order = self.orders[slot];
            if produce[order.crop as usize] < order.amount {
                continue;
            }
            produce[order.crop as usize] -= order.amount;
            self.coins += order.reward;
            self.delivered += 1;
            self.did[3] = true;
            done.push(order);
            self.orders[slot] = self.next_order(slot);
        }
        done
    }

    /// The lines of the market, in the order of the number keys 1 to 9.
    pub fn items(&self) -> Vec<ShopItem> {
        let mut items: Vec<ShopItem> = SEEDS_SOLD
            .iter()
            .map(|&crop| ShopItem {
                name: format!("{} SEEDS X{SEED_BAG}", crop.name().to_uppercase()),
                detail: format!("SELLS FOR {} A PIECE", unit_price(crop)),
                cost: Some(bag_cost(crop)),
            })
            .collect();
        for upgrade in Upgrade::ALL {
            let level = self.level(upgrade) as usize;
            let costs = upgrade.costs();
            items.push(ShopItem {
                name: format!("{} {}/{}", upgrade.name(), level, costs.len()),
                detail: upgrade.effect().into(),
                cost: costs.get(level).copied(),
            });
        }
        items.push(ShopItem {
            name: "FARM OF THE YEAR TROPHY".into(),
            detail: "THE BEST FARM IN THE VALLEY".into(),
            cost: (!self.trophy).then_some(TROPHY_COST),
        });
        items
    }

    /// Buys line `index` of [`items`](Self::items). Seeds go into `seeds`. Returns what
    /// to tell the player either way.
    pub fn buy(&mut self, index: usize, seeds: &mut [u32; 5]) -> Result<String, String> {
        let items = self.items();
        let Some(item) = items.get(index) else {
            return Err("NOTHING ON THAT KEY".into());
        };
        let Some(cost) = item.cost else {
            return Err(format!("{} IS ALREADY THE BEST", item.name));
        };
        if self.coins < cost {
            return Err(format!("{} MORE COINS NEEDED", cost - self.coins));
        }
        self.coins -= cost;
        self.did[4] = true;
        if let Some(&crop) = SEEDS_SOLD.get(index) {
            seeds[crop as usize] += SEED_BAG;
            return Ok(format!("+{SEED_BAG} {} SEEDS", crop.name().to_uppercase()));
        }
        if let Some(&upgrade) = Upgrade::ALL.get(index - SEEDS_SOLD.len()) {
            self.levels[upgrade as usize] += 1;
            return Ok(format!("{}: {}", upgrade.name(), upgrade.effect()));
        }
        self.trophy = true;
        Ok("FARM OF THE YEAR!".into())
    }

    /// Lets the guide see what the player has done on the farm.
    pub fn note(&mut self, event: &FarmEvent) {
        match event {
            FarmEvent::WildWheat(_) => self.did[0] = true,
            FarmEvent::Planted { .. } => self.did[1] = true,
            FarmEvent::Harvest { .. } => self.did[2] = true,
            FarmEvent::Uprooted(_) => {}
        }
    }

    /// What the player should try next.
    pub fn step(&self) -> Step {
        const STEPS: [Step; 5] = [Step::CutWheat, Step::Plant, Step::Harvest, Step::Deliver, Step::Buy];
        match self.did.iter().position(|done| !done) {
            Some(i) => STEPS[i],
            None if self.trophy => Step::Done,
            None => Step::Trophy,
        }
    }
}

impl Default for Market {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_orders_are_wheat_and_two_different_crops() {
        let m = Market::new();
        assert_eq!(m.orders[0], Order { crop: Crop::Wheat, amount: 12, reward: 10 });
        assert_ne!(m.orders[1].crop, Crop::Wheat);
        assert_ne!(m.orders[2].crop, Crop::Wheat);
        assert_ne!(m.orders[1].crop, m.orders[2].crop);
        assert!(m.orders[1].amount >= 2 && m.orders[1].reward >= 12);
    }

    #[test]
    fn a_full_barn_delivers_an_order_and_gets_a_bigger_one() {
        let mut m = Market::new();
        let mut produce = [0u32; 5];
        produce[Crop::Wheat as usize] = 11;
        assert!(m.deliver(&mut produce).is_empty(), "one bundle short");
        produce[Crop::Wheat as usize] = 15;
        let done = m.deliver(&mut produce);
        assert_eq!(done.len(), 1);
        assert_eq!(produce[Crop::Wheat as usize], 3, "the order takes what it asked for");
        assert_eq!((m.coins, m.delivered), (10, 1));
        assert_eq!(m.orders[0].crop, Crop::Wheat);
        assert!(m.orders[0].amount > 12 && m.orders[0].reward > 10);
    }

    #[test]
    fn coins_buy_seeds_and_upgrades_until_they_run_out() {
        let mut m = Market::new();
        let mut seeds = [0u32; 5];
        assert!(m.buy(0, &mut seeds).is_err(), "no coins yet");
        m.coins = 60;
        assert_eq!(m.buy(0, &mut seeds).unwrap(), "+5 TOMATO SEEDS");
        assert_eq!((m.coins, seeds[Crop::Tomato as usize]), (40, 5));
        // Line 5 is the first upgrade.
        assert!(m.buy(4, &mut seeds).is_ok());
        assert_eq!((m.coins, m.level(Upgrade::Fertiliser)), (0, 1));
        assert!((m.growth_rate() - 1.4).abs() < 1e-6);
        assert!(m.buy(4, &mut seeds).is_err());
        assert!(m.buy(99, &mut seeds).is_err());
    }

    #[test]
    fn an_upgrade_stops_at_its_last_level() {
        let mut m = Market::new();
        m.coins = 10_000;
        let mut seeds = [0u32; 5];
        let drill = SEEDS_SOLD.len() + Upgrade::SeedDrill as usize;
        assert!(m.buy(drill, &mut seeds).is_ok());
        assert!(m.buy(drill, &mut seeds).is_ok());
        assert_eq!(m.plant_reach(), 2);
        assert!(m.buy(drill, &mut seeds).is_err());
        assert_eq!(m.items()[drill].cost, None);
        // The trophy can be bought once.
        let trophy = m.items().len() - 1;
        assert!(m.buy(trophy, &mut seeds).is_ok());
        assert!(m.trophy && m.buy(trophy, &mut seeds).is_err());
    }

    #[test]
    fn the_guide_moves_on_as_each_thing_is_done() {
        let mut m = Market::new();
        assert_eq!(m.step(), Step::CutWheat);
        // Planting first does not skip the wheat step.
        m.note(&FarmEvent::Planted { crop: Crop::Tomato, count: 1 });
        assert_eq!(m.step(), Step::CutWheat);
        m.note(&FarmEvent::WildWheat(3));
        assert_eq!(m.step(), Step::Harvest);
        m.note(&FarmEvent::Harvest { crop: Crop::Tomato, seeds: 2, food: 3 });
        assert_eq!(m.step(), Step::Deliver);
        let mut produce = [100u32; 5];
        assert!(!m.deliver(&mut produce).is_empty());
        assert_eq!(m.step(), Step::Buy);
        let mut seeds = [0u32; 5];
        m.coins += 100;
        m.buy(0, &mut seeds).unwrap();
        assert_eq!(m.step(), Step::Trophy);
    }

    #[test]
    fn orders_never_ask_for_more_than_a_field_can_give() {
        let mut m = Market::new();
        let mut produce = [u32::MAX / 2; 5];
        for _ in 0..200 {
            m.deliver(&mut produce);
        }
        assert!(m.orders[0].amount <= 3000);
        assert!(m.orders[1].amount <= 14 && m.orders[2].amount <= 14);
    }
}
