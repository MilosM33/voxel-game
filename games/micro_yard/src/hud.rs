//! Everything Micro Yard writes on the screen: the goal, coins and orders, the tool
//! and seed bar, what the crosshair points at, short messages, the market and the help.

use voxel_engine::{raycast, Align, Engine, Ui, UiPos, Vec3};

use crate::farm::{Crop, FarmEvent, PlantBlock};
use crate::{MicroYard, Tool, ENTER_REACH, PLANT_REACH};

const WHITE: [f32; 3] = [0.96, 0.95, 0.90];
const DIM: [f32; 3] = [0.66, 0.68, 0.70];
const GOLD: [f32; 3] = [1.0, 0.82, 0.30];
const GREEN: [f32; 3] = [0.56, 0.92, 0.46];
const RED: [f32; 3] = [1.0, 0.48, 0.42];
const PANEL: [f32; 3] = [0.05, 0.06, 0.08];
const PANEL_ALPHA: f32 = 0.66;
/// Seconds a message stays up.
const TOAST_TIME: f32 = 3.2;
const MAX_TOASTS: usize = 4;

/// The colour a crop is shown with on the screen.
pub fn crop_color(crop: Crop) -> [f32; 3] {
    match crop {
        Crop::Wheat => [0.94, 0.79, 0.26],
        Crop::Pumpkin => [0.96, 0.52, 0.12],
        Crop::Tomato => [0.92, 0.24, 0.18],
        Crop::Potato => [0.78, 0.63, 0.42],
        Crop::Cabbage => [0.62, 0.86, 0.52],
    }
}

/// Messages of one kind add up in one line while it is on screen: mowing a field
/// shows one growing "+WHEAT" rather than a line per stalk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Wheat,
    Harvest(Crop),
    Planted(Crop),
    Note,
}

pub struct Toast {
    kind: ToastKind,
    /// What has added up: seeds or plants, and food.
    count: (u32, u32),
    pub text: String,
    color: [f32; 3],
    left: f32,
}

/// What the crosshair points at, as one line under it.
pub struct Prompt {
    pub text: String,
    pub color: [f32; 3],
}

impl MicroYard {
    /// A one-off message.
    pub(crate) fn say(&mut self, text: impl Into<String>, color: [f32; 3]) {
        self.toasts.push(Toast { kind: ToastKind::Note, count: (0, 0), text: text.into(), color, left: TOAST_TIME });
        if self.toasts.len() > MAX_TOASTS {
            self.toasts.remove(0);
        }
    }

    fn say_sum(&mut self, kind: ToastKind, add: (u32, u32), color: [f32; 3], text: impl Fn((u32, u32)) -> String) {
        if let Some(t) = self.toasts.iter_mut().find(|t| t.kind == kind) {
            t.count = (t.count.0 + add.0, t.count.1 + add.1);
            t.text = text(t.count);
            t.left = TOAST_TIME;
            return;
        }
        self.toasts.push(Toast { kind, count: add, text: text(add), color, left: TOAST_TIME });
        if self.toasts.len() > MAX_TOASTS {
            self.toasts.remove(0);
        }
    }

    /// Turns what happened on the farm into messages, and lets the guide see it.
    pub(crate) fn report(&mut self, events: &[FarmEvent]) {
        for event in events {
            self.market.note(event);
            match *event {
                FarmEvent::WildWheat(n) => self.say_sum(ToastKind::Wheat, (n, n), crop_color(Crop::Wheat), |(s, f)| {
                    format!("+{f} WHEAT  +{s} WHEAT SEEDS")
                }),
                FarmEvent::Harvest { crop, seeds, food } => {
                    let name = crop.name().to_uppercase();
                    self.say_sum(ToastKind::Harvest(crop), (seeds, food), crop_color(crop), |(s, f)| {
                        format!("+{f} {name}  +{s} SEEDS")
                    })
                }
                FarmEvent::Uprooted(crop) => {
                    self.say(format!("{} WAS NOT RIPE: SEED BACK", crop.name().to_uppercase()), DIM)
                }
                FarmEvent::Planted { crop, count } => {
                    let name = crop.name().to_uppercase();
                    self.say_sum(ToastKind::Planted(crop), (count, 0), GREEN, |(n, _)| format!("PLANTED {n} {name}"))
                }
            }
        }
    }

    pub(crate) fn age_toasts(&mut self, dt: f32) {
        for t in &mut self.toasts {
            t.left -= dt;
        }
        self.toasts.retain(|t| t.left > 0.0);
    }

    /// What pressing a key would do to the thing under the crosshair.
    pub(crate) fn prompt(&self, engine: &Engine) -> Option<Prompt> {
        if self.driving {
            return None;
        }
        if let Some((kind, index)) = self.animal_aimed(engine) {
            let held = self.herd.held_at(index);
            if held > 0 {
                let name = match kind {
                    crate::animals::AnimalKind::Chicken => "EGGS",
                    crate::animals::AnimalKind::Cow => "MILK",
                };
                return Some(Prompt { text: format!("F: TAKE {held} {name}"), color: GOLD });
            }
            let cost = crate::animals::feed_cost(kind);
            let name = match kind {
                crate::animals::AnimalKind::Chicken => "CHICKEN",
                crate::animals::AnimalKind::Cow => "COW",
            };
            let have = self.farm.produce[Crop::Wheat as usize];
            let text = format!("F: FEED THIS {name} ({cost} WHEAT, {have} IN BARN)");
            let color = if have >= cost { GREEN } else { RED };
            return Some(Prompt { text, color });
        }
        let cam = engine.camera;
        let slack = (cam.pos - self.player.pos).length();
        let hit = raycast(&engine.world, cam.pos, cam.forward(), PLANT_REACH * 2.0 + slack);
        if let Some(hit) = hit {
            if let Some(plot) = self.farm.plot_info(hit.voxel.x, hit.voxel.z) {
                let name = plot.crop.name().to_uppercase();
                return Some(if plot.ripe {
                    Prompt { text: format!("{name} IS RIPE: CUT IT WITH THE SCYTHE"), color: GOLD }
                } else {
                    Prompt { text: format!("{name} GROWING {}%", (plot.progress * 100.0) as u32), color: WHITE }
                });
            }
            let apart = hit.voxel.as_vec3() - self.player.pos;
            let in_reach = apart.x * apart.x + apart.z * apart.z <= PLANT_REACH * PLANT_REACH;
            if hit.normal.y > 0 && in_reach {
                let seed = self.farm.selected;
                let name = seed.name().to_uppercase();
                match self.farm.plant_check(&engine.world, hit.voxel) {
                    Ok(_) => {
                        let left = self.farm.seeds[seed as usize];
                        return Some(Prompt { text: format!("F: PLANT {name}  ({left} SEEDS)"), color: GREEN });
                    }
                    Err(PlantBlock::NoSeeds) => {
                        let how = if seed == Crop::Wheat { "CUT WILD WHEAT" } else { "TAB: BUY AT THE MARKET" };
                        return Some(Prompt { text: format!("NO {name} SEEDS - {how}"), color: RED });
                    }
                    Err(_) => {}
                }
            }
        }
        let apart = (self.player.pos - self.tractor.pos) * Vec3::new(1.0, 0.0, 1.0);
        (apart.length() <= ENTER_REACH).then(|| Prompt { text: "E: DRIVE THE TRACTOR".into(), color: WHITE })
    }

    /// Fills `engine.ui` with this tick's screen.
    pub(crate) fn draw_hud(&self, engine: &mut Engine) {
        let prompt = self.prompt(engine);
        let ui = &mut engine.ui;
        ui.clear();
        self.draw_goal(ui);
        self.draw_ledger(ui);
        self.draw_bar(ui);
        // Messages stack under the goal.
        for (i, t) in self.toasts.iter().rev().enumerate() {
            ui.text_shadowed(UiPos::new(0.5, 0.0, 0.0, 66.0 + i as f32 * 24.0), 2.0, t.color, Align::Center, &t.text);
        }
        if let Some(p) = prompt {
            ui.text_shadowed(UiPos::new(0.5, 0.5, 0.0, 34.0), 2.0, p.color, Align::Center, &p.text);
        }
        if self.driving {
            let keys = "W A S D: DRIVE AND MOW   SPACE: BRAKE   E: GET OUT";
            ui.text_shadowed(UiPos::new(0.5, 1.0, 0.0, -96.0), 2.0, WHITE, Align::Center, keys);
        }
        ui.text_shadowed(UiPos::new(1.0, 1.0, -16.0, -24.0), 1.5, DIM, Align::Right, "TAB: SELL WHEAT   H: HELP");
        if self.show_market {
            self.draw_market(ui);
        } else if self.show_help {
            draw_help(ui);
        }
    }

    /// The next thing to do, across the top.
    fn draw_goal(&self, ui: &mut Ui) {
        let text = format!("GOAL: {}", self.market.step().text());
        let width = Ui::text_width(&text, 2.0) + 28.0;
        ui.rect(UiPos::new(0.5, 0.0, -width * 0.5, 22.0), width, 30.0, PANEL, PANEL_ALPHA);
        ui.text(UiPos::new(0.5, 0.0, 0.0, 30.0), 2.0, GREEN, Align::Center, &text);
    }

    /// Coins, the barn, the pen and the field, top left. Nothing here is money until it is sold.
    fn draw_ledger(&self, ui: &mut Ui) {
        let at = UiPos::new(0.0, 0.0, 16.0, 58.0);
        ui.rect(at, 430.0, 214.0, PANEL, PANEL_ALPHA);
        ui.text(at.moved(12.0, 8.0), 3.0, GOLD, Align::Left, &format!("{} COINS", self.market.coins));
        let wheat = self.farm.produce[Crop::Wheat as usize];
        let pumpkin = self.farm.produce[Crop::Pumpkin as usize];
        let tomato = self.farm.produce[Crop::Tomato as usize];
        let potato = self.farm.produce[Crop::Potato as usize];
        let cabbage = self.farm.produce[Crop::Cabbage as usize];
        // Two short columns. The right one starts past the longest left label.
        ui.text(at.moved(12.0, 42.0), 2.0, crop_color(Crop::Wheat), Align::Left, &format!("WHEAT {wheat}"));
        ui.text(at.moved(230.0, 42.0), 2.0, WHITE, Align::Left, &format!("EGGS {}", self.herd.eggs));
        ui.text(at.moved(12.0, 66.0), 2.0, crop_color(Crop::Pumpkin), Align::Left, &format!("PUMPKIN {pumpkin}"));
        ui.text(at.moved(230.0, 66.0), 2.0, WHITE, Align::Left, &format!("MILK {}", self.herd.milk));
        ui.text(at.moved(12.0, 90.0), 2.0, crop_color(Crop::Tomato), Align::Left, &format!("TOMATO {tomato}"));
        ui.text(at.moved(230.0, 90.0), 2.0, crop_color(Crop::Potato), Align::Left, &format!("POTATO {potato}"));
        ui.text(at.moved(12.0, 114.0), 2.0, crop_color(Crop::Cabbage), Align::Left, &format!("CABBAGE {cabbage}"));
        let chicks = self.herd.chickens();
        let hungry_chicks = self.herd.hungry_chickens();
        ui.text(
            at.moved(12.0, 142.0),
            2.0,
            WHITE,
            Align::Left,
            &format!("CHICKENS {chicks}   HUNGRY {hungry_chicks}"),
        );
        let cows = self.herd.cows();
        let hungry_cows = self.herd.hungry_cows();
        ui.text(at.moved(12.0, 166.0), 2.0, WHITE, Align::Left, &format!("COWS {cows}   HUNGRY {hungry_cows}"));
        let (growing, ripe) = self.farm.counts();
        let field = format!("FIELD: {growing} GROWING  {ripe} RIPE");
        ui.text(at.moved(12.0, 190.0), 2.0, if ripe > 0 { GOLD } else { DIM }, Align::Left, &field);
    }

    /// The two tools and the five seeds with their number keys, along the bottom.
    fn draw_bar(&self, ui: &mut Ui) {
        const SLOT: (f32, f32) = (96.0, 54.0);
        const GAP: f32 = 6.0;
        let total = 7.0 * SLOT.0 + 6.0 * GAP;
        for i in 0..7 {
            let at = UiPos::new(0.5, 1.0, -total * 0.5 + i as f32 * (SLOT.0 + GAP), -SLOT.1 - 16.0);
            let (name, count, tint, chosen) = match i {
                0 => ("SCYTHE".to_string(), None, WHITE, self.tool == Tool::Scythe),
                1 => ("RIFLE".to_string(), None, WHITE, self.tool == Tool::Rifle),
                _ => {
                    let crop = Crop::from_index(i - 2);
                    let count = self.farm.seeds[crop as usize];
                    (crop.name().to_uppercase(), Some(count), crop_color(crop), self.farm.selected == crop)
                }
            };
            if chosen {
                ui.rect(at.moved(-3.0, -3.0), SLOT.0 + 6.0, SLOT.1 + 6.0, if i < 2 { GOLD } else { GREEN }, 1.0);
            }
            ui.rect(at, SLOT.0, SLOT.1, PANEL, if chosen { 0.92 } else { PANEL_ALPHA });
            ui.text(at.moved(6.0, 6.0), 2.0, GOLD, Align::Left, &(i + 1).to_string());
            let empty = count == Some(0);
            if let Some(count) = count {
                ui.text(at.moved(SLOT.0 - 6.0, 6.0), 2.0, if empty { RED } else { WHITE }, Align::Right, &count.to_string());
            }
            ui.text(at.moved(SLOT.0 * 0.5, 34.0), 1.5, if empty { DIM } else { tint }, Align::Center, &name);
        }
        let hint = "1-2 TOOL   3-7 SEED   F PLANT";
        ui.text_shadowed(UiPos::new(0.5, 1.0, 0.0, -SLOT.1 - 36.0), 1.5, DIM, Align::Center, hint);
    }

    /// The market: sell what the barn holds, or spend coins. `X` switches the page.
    fn draw_market(&self, ui: &mut Ui) {
        match self.market.page() {
            crate::market::MarketPage::Sell => self.draw_sell(ui),
            crate::market::MarketPage::Buy => self.draw_buy(ui),
        }
    }

    fn draw_sell(&self, ui: &mut Ui) {
        let lines = self.market.sell_lines(&self.farm.produce, self.herd.eggs, self.herd.milk);
        let offer = self.market.offer();
        let (w, h) = (700.0, 118.0 + (lines.len() as f32 + 1.0) * 40.0);
        let at = UiPos::new(0.5, 0.5, -w * 0.5, -h * 0.5);
        ui.rect(at.moved(-3.0, -3.0), w + 6.0, h + 6.0, GOLD, 1.0);
        ui.rect(at, w, h, PANEL, 0.96);
        ui.text(at.moved(20.0, 16.0), 3.0, GOLD, Align::Left, "SELL");
        ui.text(at.moved(w - 20.0, 16.0), 3.0, GOLD, Align::Right, &format!("{} COINS", self.market.coins));
        ui.text(at.moved(20.0, 50.0), 1.5, DIM, Align::Left, "WHEAT IS NOT MONEY UNTIL YOU SELL IT");
        for line in &lines {
            let y = 76.0 + (line.key - 1) as f32 * 40.0;
            let have = line.held > 0;
            ui.text(at.moved(20.0, y), 2.0, GOLD, Align::Left, &line.key.to_string());
            ui.text(at.moved(48.0, y), 2.0, if have { WHITE } else { DIM }, Align::Left, &line.name);
            let detail = format!("{} HELD, {} EACH", line.held, line.each);
            ui.text(at.moved(48.0, y + 18.0), 1.5, DIM, Align::Left, &detail);
            let pay = if have { format!("+{} COINS", line.payout) } else { "NOTHING".into() };
            ui.text(at.moved(w - 20.0, y), 2.0, if have { GOLD } else { DIM }, Align::Right, &pay);
        }
        let y = 76.0 + lines.len() as f32 * 40.0;
        let name = offer.crop.name().to_uppercase();
        ui.text(at.moved(20.0, y), 2.0, GOLD, Align::Left, "8");
        ui.text(at.moved(48.0, y), 2.0, WHITE, Align::Left, &format!("{name} ORDER"));
        ui.text(
            at.moved(48.0, y + 18.0),
            1.5,
            DIM,
            Align::Left,
            &format!("{} FOR THE BUYER, SPOT PAYS {}", offer.amount, offer.spot),
        );
        ui.text(at.moved(w - 20.0, y), 2.0, GOLD, Align::Right, &format!("+{} COINS", offer.reward));
        ui.text(
            at.moved(w * 0.5, h - 26.0),
            2.0,
            WHITE,
            Align::Center,
            "1-7 SELL THE STACK    8 FILLS THE ORDER    X: BUY",
        );
    }

    /// What the number keys buy.
    fn draw_buy(&self, ui: &mut Ui) {
        let items = self.market.items();
        let (w, h) = (700.0, 118.0 + items.len() as f32 * 40.0);
        let at = UiPos::new(0.5, 0.5, -w * 0.5, -h * 0.5);
        ui.rect(at.moved(-3.0, -3.0), w + 6.0, h + 6.0, GOLD, 1.0);
        ui.rect(at, w, h, PANEL, 0.96);
        ui.text(at.moved(20.0, 16.0), 3.0, GOLD, Align::Left, "MARKET");
        ui.text(at.moved(w - 20.0, 16.0), 3.0, GOLD, Align::Right, &format!("{} COINS", self.market.coins));
        let barn: Vec<String> = Crop::ALL
            .iter()
            .map(|&c| format!("{} {}", c.name().to_uppercase(), self.farm.produce[c as usize]))
            .collect();
        ui.text(at.moved(20.0, 50.0), 1.5, DIM, Align::Left, &format!("BARN: {}", barn.join("  ")));
        const KEYS: [&str; 11] = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-"];
        for (i, item) in items.iter().enumerate() {
            let y = 76.0 + i as f32 * 40.0;
            let can = item.cost.is_some_and(|c| c <= self.market.coins);
            let color = if can { WHITE } else { DIM };
            ui.text(at.moved(20.0, y), 2.0, GOLD, Align::Left, KEYS[i]);
            ui.text(at.moved(48.0, y), 2.0, color, Align::Left, &item.name);
            ui.text(at.moved(48.0, y + 18.0), 1.5, DIM, Align::Left, &item.detail);
            match item.cost {
                Some(cost) => {
                    let color = if can { GOLD } else { RED };
                    ui.text(at.moved(w - 20.0, y), 2.0, color, Align::Right, &format!("{cost} COINS"))
                }
                None => ui.text(at.moved(w - 20.0, y), 2.0, GREEN, Align::Right, "DONE"),
            }
        }
        let foot = "1-9, 0 AND - BUY     X: SELL     TAB TO CLOSE";
        ui.text(at.moved(w * 0.5, h - 26.0), 2.0, WHITE, Align::Center, foot);
    }
}

fn draw_help(ui: &mut Ui) {
    const LINES: [(&str, &str); 13] = [
        ("MOUSE", "LOOK AROUND"),
        ("W A S D, SPACE", "WALK, JUMP"),
        ("LEFT MOUSE", "SWING THE SCYTHE / FIRE THE RIFLE"),
        ("1, 2 OR Q", "SCYTHE, RIFLE"),
        ("3 4 5 6 7", "PICK A SEED"),
        ("F", "PLANT A SEED, OR FEED AN ANIMAL"),
        ("E", "CLIMB INTO OR OUT OF THE TRACTOR"),
        ("TAB, X", "MARKET: SELL, THEN BUY"),
        ("J", "ACHIEVEMENTS"),
        ("RIGHT MOUSE OR G", "THROW A GRENADE"),
        ("V", "FIRST / THIRD PERSON"),
        ("[ ]  T", "TIME OF DAY, STOP THE CLOCK"),
        ("R", "START A NEW FARM"),
    ];
    let (w, h) = (700.0, 150.0 + LINES.len() as f32 * 24.0);
    let at = UiPos::new(0.5, 0.5, -w * 0.5, -h * 0.5);
    ui.rect(at, w, h, PANEL, 0.94);
    ui.text(at.moved(20.0, 16.0), 3.0, GOLD, Align::Left, "HOW TO FARM");
    let how = [
        "CUT WILD WHEAT. IT STAYS IN THE BARN UNTIL YOU SELL IT.",
        "FEED WHEAT TO A CHICKEN. PRESS F AGAIN TO TAKE THE EGG.",
        "KEY 8 SELLS A SET AMOUNT TO THE BUYER FOR MORE.",
    ];
    for (i, line) in how.iter().enumerate() {
        ui.text(at.moved(20.0, 50.0 + i as f32 * 18.0), 1.5, WHITE, Align::Left, line);
    }
    for (i, (key, what)) in LINES.iter().enumerate() {
        let y = 116.0 + i as f32 * 24.0;
        ui.text(at.moved(20.0, y), 2.0, GOLD, Align::Left, key);
        ui.text(at.moved(250.0, y), 2.0, WHITE, Align::Left, what);
    }
    ui.text(at.moved(w * 0.5, h - 22.0), 1.5, DIM, Align::Center, "H TO CLOSE");
}

/// Golden flecks that rise off ripe plants near `eye`, so they can be found in a field.
pub fn sparkle_ripe(game: &MicroYard, engine: &mut Engine, eye: Vec3, tick: u32) {
    const REACH: f32 = 1100.0;
    let mut shown = 0;
    for (i, spot) in game.farm.ripe_spots().enumerate() {
        let at = spot.as_vec3();
        if at.distance_squared(eye) > REACH * REACH {
            continue;
        }
        shown += 1;
        if shown > 48 {
            break;
        }
        // A different fleck for every plant and tick, without a random number generator.
        let n = (i as u32).wrapping_mul(2654435761).wrapping_add(tick.wrapping_mul(40503));
        let a = (n % 628) as f32 * 0.01;
        // Thrown up from beside the plant: gravity brings each fleck down again, so
        // a ripe plant stands in a small fountain of them.
        let rise = 4.0 + (n / 628 % 16) as f32;
        let pos = at + Vec3::new(a.cos() * 11.0, rise, a.sin() * 11.0);
        engine.debris.spawn_timed(pos, Vec3::new(0.0, 250.0, 0.0), [1.0, 0.9, 0.4], 0.65);
    }
}
