//! What the harvest is for: selling the barn for coins, and things to spend them on.
//!
//! Wheat in the barn is not money until it is sold. Eggs and milk sell the same way,
//! one whole stack at a time. Coins buy seeds, upgrades, chickens, cows, and at the
//! end the Farm of the Year trophy. `deliver` still fills an order by itself so older
//! callers keep working; those coins are not the loop the guide teaches.
//! A short guide walks a new player from the first wheat to the trophy.

use crate::farm::{Crop, FarmEvent};

/// Seeds in one bag from the market.
pub const SEED_BAG: u32 = 5;
/// The price of the trophy that ends the game's long goal.
pub const TROPHY_COST: u32 = 1500;
/// Coins for one egg.
pub const EGG_PRICE: u32 = 6;
/// Coins for one unit of milk.
pub const MILK_PRICE: u32 = 18;
const CHICKEN_COST: u32 = 25;
const COW_COST: u32 = 80;
/// Bought chickens. The pen holds 6 and already has one, so 5 can be bought.
const CHICKEN_CAP: u32 = 5;
const COW_CAP: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Order {
    pub crop: Crop,
    pub amount: u32,
    pub reward: u32,
}

/// One completed sale: how many units left the barn, and the coins they paid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sale {
    pub amount: u32,
    pub coins: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Upgrade {
    Fertiliser = 0,
    WideScythe = 1,
    SeedDrill = 2,
    RichHarvest = 3,
}

impl Upgrade {
    pub const ALL: [Upgrade; 4] = [
        Upgrade::Fertiliser,
        Upgrade::WideScythe,
        Upgrade::SeedDrill,
        Upgrade::RichHarvest,
    ];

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

/// One line of the sell page: a whole stack and what it pays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SellLine {
    pub key: u32,
    pub name: String,
    pub held: u32,
    pub each: u32,
    pub payout: u32,
}

/// The market opens on Sell. `X` switches the page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarketPage {
    Sell,
    Buy,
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

/// Coins one unit sells for. Wheat orders keep their own reward and do not use this.
fn unit_price(crop: Crop) -> u32 {
    match crop {
        Crop::Wheat => 2,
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
    Sell,
    Feed,
    Gather,
    Plant,
    Buy,
    Trophy,
    Done,
}

impl Step {
    pub fn text(self) -> &'static str {
        match self {
            Step::CutWheat => "CUT WILD WHEAT. IT STAYS IN THE BARN",
            Step::Sell => "PRESS TAB AND SELL WHEAT FOR COINS",
            Step::Feed => "LOOK AT THE CHICKEN AND PRESS F TO FEED IT",
            Step::Gather => "PRESS F ON THE CHICKEN TO TAKE THE EGG",
            Step::Plant => "LOOK AT THE GROUND AND PRESS F TO PLANT A SEED",
            Step::Buy => "PRESS TAB, THEN X, AND SPEND COINS",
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
    /// [wild wheat, planted, harvest, delivered, bought]. Harvest and delivery no
    /// longer move the guide; `step` reads wild wheat, planted, and the purchase.
    did: [bool; 5],
    /// Wheat sold through [`sell_crop`](Self::sell_crop), in units.
    pub wheat_sold: u32,
    /// Successful sales. The guide leaves the sell step once this is above zero.
    pub sales: u32,
    /// Chickens bought. The yard's first chicken is not one of these.
    pub chickens_owned: u32,
    /// Cows bought.
    pub cows_owned: u32,
    fed: bool,
    gathered: bool,
    page: MarketPage,
}

/// The buyer on the sell page. `reward` is more than selling that pile at the spot price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Offer {
    pub crop: Crop,
    pub amount: u32,
    pub reward: u32,
    pub spot: u32,
}

impl Market {
    pub fn new() -> Self {
        let mut market = Self {
            coins: 0,
            orders: [Order {
                crop: Crop::Wheat,
                amount: 0,
                reward: 0,
            }; 3],
            delivered: 0,
            levels: [0; 4],
            trophy: false,
            wheat_orders: 0,
            crop_orders: 0,
            rng: 0x9e37_79b9,
            did: [false; 5],
            wheat_sold: 0,
            sales: 0,
            chickens_owned: 0,
            cows_owned: 0,
            fed: false,
            gathered: false,
            page: MarketPage::Sell,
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
            return Order {
                crop: Crop::Wheat,
                amount,
                reward: 10 + 6 * k,
            };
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
        Order {
            crop,
            amount,
            reward: amount * unit_price(crop),
        }
    }

    /// Delivers every order the barn can fill, takes the food out of `produce` and
    /// pays for it. Returns the orders delivered. The game no longer calls this:
    /// coins come from [`sell_crop`](Self::sell_crop) and [`sell_stack`](Self::sell_stack).
    #[cfg_attr(not(test), allow(dead_code))]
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

    /// Buy-page lines. Seeds and upgrades keep their old indices. A chicken and a
    /// cow follow them, and the trophy stays last.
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
            name: "CHICKEN".into(),
            detail: "EATS 1 WHEAT, LAYS EGGS".into(),
            cost: (self.chickens_owned < CHICKEN_CAP).then_some(CHICKEN_COST),
        });
        items.push(ShopItem {
            name: "COW".into(),
            detail: "EATS 4 WHEAT, GIVES MILK".into(),
            cost: (self.cows_owned < COW_CAP).then_some(COW_COST),
        });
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
        if index == SEEDS_SOLD.len() + Upgrade::ALL.len() {
            self.chickens_owned += 1;
            return Ok("BOUGHT A CHICKEN".into());
        }
        if index == SEEDS_SOLD.len() + Upgrade::ALL.len() + 1 {
            self.cows_owned += 1;
            return Ok("BOUGHT A COW".into());
        }
        self.trophy = true;
        Ok("FARM OF THE YEAR!".into())
    }

    /// What the buyer will pay for a set amount. Half again the spot price.
    pub fn offer(&self) -> Offer {
        let order = self.orders[0];
        let spot = order.amount * unit_price(order.crop);
        Offer {
            crop: order.crop,
            amount: order.amount,
            reward: spot * 3 / 2,
            spot,
        }
    }

    /// Sells exactly the buyer's amount, at the premium, and asks for a bigger order.
    pub fn fill_offer(&mut self, produce: &mut [u32; 5]) -> Result<Sale, String> {
        let offer = self.offer();
        let have = produce[offer.crop as usize];
        if have < offer.amount {
            let name = offer.crop.name().to_uppercase();
            return Err(format!("NEED {} MORE {name}", offer.amount - have));
        }
        produce[offer.crop as usize] -= offer.amount;
        self.coins += offer.reward;
        if offer.crop == Crop::Wheat {
            self.wheat_sold += offer.amount;
        }
        self.sales += 1;
        self.orders[0] = self.next_order(0);
        Ok(Sale { amount: offer.amount, coins: offer.reward })
    }

    /// Sells every unit of `crop` in the barn at the spot price.
    pub fn sell_crop(&mut self, crop: Crop, produce: &mut [u32; 5]) -> Result<Sale, String> {
        let amount = produce[crop as usize];
        if amount == 0 {
            return Err(format!("NO {} TO SELL", crop.name().to_uppercase()));
        }
        let coins = amount * unit_price(crop);
        self.coins += coins;
        produce[crop as usize] = 0;
        if crop == Crop::Wheat {
            self.wheat_sold += amount;
        }
        self.sales += 1;
        Ok(Sale { amount, coins })
    }

    /// Sells a whole stack of eggs, milk, or anything else priced per unit.
    pub fn sell_stack(&mut self, have: &mut u32, price: u32) -> Result<Sale, String> {
        let amount = *have;
        if amount == 0 {
            return Err("NOTHING TO SELL".into());
        }
        let coins = amount * price;
        self.coins += coins;
        *have = 0;
        self.sales += 1;
        Ok(Sale { amount, coins })
    }

    /// Sell page, keys 1 to 7: wheat, pumpkin, tomato, potato, cabbage, eggs, milk.
    pub fn sell_lines(&self, produce: &[u32; 5], eggs: u32, milk: u32) -> Vec<SellLine> {
        let mut lines: Vec<SellLine> = Crop::ALL
            .iter()
            .enumerate()
            .map(|(i, &crop)| {
                let held = produce[crop as usize];
                let each = unit_price(crop);
                SellLine {
                    key: i as u32 + 1,
                    name: crop.name().to_uppercase(),
                    held,
                    each,
                    payout: held * each,
                }
            })
            .collect();
        lines.push(SellLine {
            key: 6,
            name: "EGGS".into(),
            held: eggs,
            each: EGG_PRICE,
            payout: eggs * EGG_PRICE,
        });
        lines.push(SellLine {
            key: 7,
            name: "MILK".into(),
            held: milk,
            each: MILK_PRICE,
            payout: milk * MILK_PRICE,
        });
        lines
    }

    pub fn page(&self) -> MarketPage {
        self.page
    }

    pub fn toggle_page(&mut self) {
        self.page = match self.page {
            MarketPage::Sell => MarketPage::Buy,
            MarketPage::Buy => MarketPage::Sell,
        };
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

    /// Records a successful feed so the guide can leave that step.
    pub fn note_fed(&mut self) {
        self.fed = true;
    }

    /// Records taking eggs or milk off an animal.
    pub fn note_gathered(&mut self) {
        self.gathered = true;
    }

    /// What the player should try next.
    pub fn step(&self) -> Step {
        if !self.did[0] {
            Step::CutWheat
        } else if self.sales == 0 {
            Step::Sell
        } else if !self.fed {
            Step::Feed
        } else if !self.gathered {
            Step::Gather
        } else if !self.did[1] {
            Step::Plant
        } else if !self.did[4] {
            Step::Buy
        } else if self.trophy {
            Step::Done
        } else {
            Step::Trophy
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
        assert_eq!(
            m.orders[0],
            Order {
                crop: Crop::Wheat,
                amount: 12,
                reward: 10
            }
        );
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
        assert_eq!(
            produce[Crop::Wheat as usize],
            3,
            "the order takes what it asked for"
        );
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
        assert_eq!(
            Step::CutWheat.text(),
            "CUT WILD WHEAT. IT STAYS IN THE BARN"
        );
        assert_eq!(Step::Sell.text(), "PRESS TAB AND SELL WHEAT FOR COINS");
        assert_eq!(
            Step::Feed.text(),
            "LOOK AT THE CHICKEN AND PRESS F TO FEED IT"
        );
        assert_eq!(
            Step::Gather.text(),
            "PRESS F ON THE CHICKEN TO TAKE THE EGG"
        );
        assert_eq!(
            Step::Plant.text(),
            "LOOK AT THE GROUND AND PRESS F TO PLANT A SEED"
        );
        assert_eq!(Step::Buy.text(), "PRESS TAB, THEN X, AND SPEND COINS");
        assert_eq!(
            Step::Trophy.text(),
            "EARN 1500 COINS FOR THE FARM OF THE YEAR TROPHY"
        );
        assert_eq!(Step::Done.text(), "FARM OF THE YEAR! KEEP GROWING");

        let mut early = Market::new();
        assert_eq!(early.step(), Step::CutWheat);
        // Planting first does not skip the wheat step.
        early.note(&FarmEvent::Planted {
            crop: Crop::Tomato,
            count: 1,
        });
        assert_eq!(early.step(), Step::CutWheat);

        let mut m = Market::new();
        assert_eq!(m.step(), Step::CutWheat);
        m.note(&FarmEvent::WildWheat(3));
        assert_eq!(m.step(), Step::Sell);
        // A harvest is not a step, and filling an order does not move the guide.
        m.note(&FarmEvent::Harvest {
            crop: Crop::Wheat,
            seeds: 1,
            food: 2,
        });
        let mut produce = [0u32; 5];
        produce[Crop::Wheat as usize] = 12;
        assert!(!m.deliver(&mut produce).is_empty());
        assert_eq!(m.step(), Step::Sell);
        produce[Crop::Wheat as usize] = 12;
        m.sell_crop(Crop::Wheat, &mut produce).unwrap();
        assert_eq!(m.step(), Step::Feed);
        m.note_fed();
        assert_eq!(m.step(), Step::Gather);
        m.note_gathered();
        assert_eq!(m.step(), Step::Plant);
        m.note(&FarmEvent::Planted {
            crop: Crop::Tomato,
            count: 1,
        });
        assert_eq!(m.step(), Step::Buy);
        let mut seeds = [0u32; 5];
        m.buy(0, &mut seeds).unwrap();
        assert_eq!(m.step(), Step::Trophy);
        m.coins = TROPHY_COST;
        let trophy = m.items().len() - 1;
        m.buy(trophy, &mut seeds).unwrap();
        assert_eq!(m.step(), Step::Done);
    }

    #[test]
    fn selling_wheat_pays_two_each_and_empties_that_crop() {
        let mut m = Market::new();
        let mut produce = [0u32; 5];
        produce[Crop::Wheat as usize] = 12;
        assert_eq!(
            m.sell_crop(Crop::Wheat, &mut produce).unwrap(),
            Sale {
                amount: 12,
                coins: 24
            }
        );
        assert_eq!(m.coins, 24);
        assert_eq!(produce[Crop::Wheat as usize], 0);
        assert_eq!(m.wheat_sold, 12);
        assert_eq!(m.sales, 1);
        assert_eq!(
            m.sell_crop(Crop::Wheat, &mut produce).unwrap_err(),
            "NO WHEAT TO SELL"
        );
        assert_eq!(m.coins, 24);
        assert_eq!(m.wheat_sold, 12);
        assert_eq!(m.sales, 1);
    }

    #[test]
    fn selling_an_empty_crop_errors() {
        let mut m = Market::new();
        let mut produce = [0u32; 5];
        assert_eq!(
            m.sell_crop(Crop::Tomato, &mut produce).unwrap_err(),
            "NO TOMATO TO SELL"
        );
        assert_eq!(m.coins, 0);
        assert_eq!(m.sales, 0);
        assert_eq!(m.wheat_sold, 0);
    }

    #[test]
    fn sell_stack_sells_eggs_at_the_egg_price() {
        let mut m = Market::new();
        let mut eggs = 3u32;
        assert_eq!(
            m.sell_stack(&mut eggs, EGG_PRICE).unwrap(),
            Sale {
                amount: 3,
                coins: 18
            }
        );
        assert_eq!(m.coins, 18);
        assert_eq!(eggs, 0);
        assert_eq!(m.wheat_sold, 0);
        assert_eq!(m.sales, 1);
        assert_eq!(
            m.sell_stack(&mut eggs, EGG_PRICE).unwrap_err(),
            "NOTHING TO SELL"
        );
        assert_eq!(m.coins, 18);
    }

    #[test]
    fn chicken_and_cow_lines_come_before_the_trophy() {
        let mut m = Market::new();
        let chicken = SEEDS_SOLD.len() + 4;
        let cow = chicken + 1;
        let items = m.items();
        let trophy = items.len() - 1;
        assert!(cow < trophy);
        assert!(items[0].name.starts_with("TOMATO"));
        assert!(items[SEEDS_SOLD.len()].name.starts_with("FERTILISER"));
        assert_eq!(items[chicken].name, "CHICKEN");
        assert_eq!(items[chicken].detail, "EATS 1 WHEAT, LAYS EGGS");
        assert_eq!(items[chicken].cost, Some(25));
        assert_eq!(items[cow].name, "COW");
        assert_eq!(items[cow].detail, "EATS 4 WHEAT, GIVES MILK");
        assert_eq!(items[cow].cost, Some(80));
        assert_eq!(items[trophy].cost, Some(TROPHY_COST));

        m.coins = 25;
        let mut seeds = [0u32; 5];
        assert_eq!(m.buy(chicken, &mut seeds).unwrap(), "BOUGHT A CHICKEN");
        assert_eq!(m.chickens_owned, 1);
        assert_eq!(m.coins, 0);
        assert_eq!(m.cows_owned, 0);
        assert_eq!(seeds, [0u32; 5]);

        m.coins = 25 * 4 + 80;
        for _ in 0..4 {
            m.buy(chicken, &mut seeds).unwrap();
        }
        assert_eq!(m.chickens_owned, 5);
        assert_eq!(m.items()[chicken].cost, None);
        assert!(m.buy(chicken, &mut seeds).is_err());
        assert_eq!(m.chickens_owned, 5);

        assert_eq!(m.buy(cow, &mut seeds).unwrap(), "BOUGHT A COW");
        assert_eq!(m.cows_owned, 1);
        assert_eq!(m.coins, 0);
        m.coins = 80 * 2;
        m.buy(cow, &mut seeds).unwrap();
        m.buy(cow, &mut seeds).unwrap();
        assert_eq!(m.cows_owned, 3);
        assert_eq!(m.items()[cow].cost, None);
        assert!(m.buy(cow, &mut seeds).is_err());
        assert_eq!(m.cows_owned, 3);
        assert!(!m.trophy);
        assert_eq!(m.items().len() - 1, trophy);
    }

    #[test]
    fn the_sell_page_lists_crops_then_eggs_then_milk() {
        let m = Market::new();
        let mut produce = [0u32; 5];
        produce[Crop::Wheat as usize] = 12;
        produce[Crop::Pumpkin as usize] = 2;
        produce[Crop::Tomato as usize] = 1;
        produce[Crop::Potato as usize] = 1;
        produce[Crop::Cabbage as usize] = 1;
        let lines = m.sell_lines(&produce, 3, 1);
        let names: Vec<&str> = lines.iter().map(|line| line.name.as_str()).collect();
        assert_eq!(
            names,
            ["WHEAT", "PUMPKIN", "TOMATO", "POTATO", "CABBAGE", "EGGS", "MILK"]
        );
        assert_eq!(
            lines.iter().map(|line| line.key).collect::<Vec<_>>(),
            vec![1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!((lines[0].held, lines[0].each, lines[0].payout), (12, 2, 24));
        assert_eq!((lines[1].held, lines[1].each, lines[1].payout), (2, 20, 40));
        assert_eq!((lines[2].each, lines[3].each, lines[4].each), (6, 8, 16));
        assert_eq!(
            (lines[5].held, lines[5].each, lines[5].payout),
            (3, EGG_PRICE, 18)
        );
        assert_eq!(
            (lines[6].held, lines[6].each, lines[6].payout),
            (1, MILK_PRICE, 18)
        );
    }

    #[test]
    fn the_market_opens_on_the_sell_page() {
        let mut m = Market::new();
        assert_eq!(m.page(), MarketPage::Sell);
        m.toggle_page();
        assert_eq!(m.page(), MarketPage::Buy);
        m.toggle_page();
        assert_eq!(m.page(), MarketPage::Sell);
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

    #[test]
    fn the_buyer_pays_half_again_the_spot_price_for_a_set_amount() {
        let mut m = Market::new();
        let mut produce = [0u32; 5];
        let offer = m.offer();
        assert_eq!(offer.crop, Crop::Wheat);
        assert_eq!(offer.amount, 12);
        assert_eq!(offer.spot, 24);
        assert_eq!(offer.reward, 36);
        produce[Crop::Wheat as usize] = 11;
        assert_eq!(m.fill_offer(&mut produce).unwrap_err(), "NEED 1 MORE WHEAT");
        assert_eq!(m.coins, 0);
        produce[Crop::Wheat as usize] = 20;
        assert_eq!(
            m.fill_offer(&mut produce).unwrap(),
            Sale { amount: 12, coins: 36 }
        );
        assert_eq!(produce[Crop::Wheat as usize], 8);
        assert_eq!(m.coins, 36);
        assert_eq!(m.wheat_sold, 12);
        assert!(m.offer().amount > 12);
        assert!(m.offer().reward > m.offer().spot);
    }
}
