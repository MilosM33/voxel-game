# Micro Yard: a reason to play

Date: 2026-12-06.

## What is wrong

Cutting wheat fills the barn, and the barn delivers orders by itself. Coins arrive
with no decision. Wheat has no other use, so the only loop is "cut more, get paid,
buy a faster way to cut more." Wreck Yard and Crystal Dig are separate toys and are
not part of this loop; they can leave the workspace.

## The loop

Wheat in the barn is not money. Money exists only after an explicit sale.

1. Cut wild wheat. Bundles go to the barn. Coins stay at 0.
2. Open the market (`Tab`) on the sell page and sell wheat. That is the only way a
   crop becomes coins.
3. Or keep the wheat and feed it to animals. A fed chicken lays eggs. A fed cow gives
   milk. Eggs and milk sell for more than the wheat they cost, but they take time and
   the animal must be fed again.
4. Spend coins on seeds, a chicken, a cow, the existing upgrades, and in the end the
   Farm of the Year trophy.

The choice, every time the barn has wheat: sell it now, or feed it and sell eggs or
milk later.

## Prices

| Good | Coins each | Notes |
|---|---|---|
| Wheat | 2 | Was 1 inside orders. Spot price is now the real price. |
| Tomato | 6 | Unchanged. |
| Potato | 8 | Unchanged. |
| Cabbage | 16 | Unchanged. |
| Pumpkin | 20 | Unchanged. |
| Egg | 6 | Costs 1 wheat (2 coins) and about 8 seconds. |
| Milk | 18 | Costs 4 wheat (8 coins) and about 14 seconds. |

Chicken costs 25 coins, at most 6. Cow costs 80 coins, at most 3. The trophy stays 1500.

One feed fills one production cycle and can queue up to 3 cycles on a chicken and 2
on a cow. An animal with an empty queue produces nothing. Feeding spends wheat from
`farm.produce[Wheat]` and nothing else.

## What the player sees

The market has two pages, switched with `X` while it is open. It opens on Sell.

Sell page, keys `1`–`7`, each sells the whole stack:

1. Wheat
2. Pumpkin
3. Tomato
4. Potato
5. Cabbage
6. Eggs
7. Milk

A line shows how many you hold and what the stack pays. An empty stack does not sell.

Buy page, same keys as today for the first nine lines, then two more:

- `1`–`4` seed bags (tomato, potato, cabbage, pumpkin)
- `5`–`8` fertiliser, wide scythe, seed drill, rich harvest
- `9` chicken
- `0` cow
- `-` trophy

Buying a chicken or a cow spends coins and adds one animal. Indices of seeds and
upgrades stay where the existing market tests look for them. The trophy stays the
last line of `items()`.

The left ledger no longer lists auto-orders. It shows coins, barn crops, eggs, milk,
and how many chickens and cows are hungry.

The goal across the top walks through: cut wheat, sell it, feed the chicken, plant,
buy something, earn the trophy.

Near an animal, the crosshair says `F: FEED THIS CHICKEN (1 WHEAT)` or the cow line
with 4 wheat. `F` still plants when the crosshair is on soil. Looking at an animal
wins over planting.

The yard starts with one hungry chicken standing west of the tractor, between the
player (about 510, 925) and the tractor (about 560, 725), so it is in view on the
walk toward the field. Further chickens and cows use fixed slots on that grass, not
in the wheat (the hero field starts at x = 636).

## Animals

New module `games/micro_yard/src/animals.rs`. It does not know about the market or the
HUD.

- `AnimalKind::{Chicken, Cow}`
- `Herd` starts with one chicken, no eggs, no milk.
- `tick(dt)` advances fed animals and returns laid eggs or milk.
- `feed(kind, wheat: &mut u32)` spends wheat or returns an error string.
- `add(kind)` appends an animal if under the cap.
- `chicken_model()` and `cow_model()` return voxel grids built from the existing
  palette (birch white, charcoal, tractor red, wheat gold). No new voxel types.
- Slots are `(x, z)` constants. The game places models on `terrain_y`.

Suggested slots, all on the verge west of the tractor:

- Chickens: (470, 800), (500, 790), (445, 830), (520, 820), (455, 760), (490, 850)
- Cows: (400, 780), (380, 840), (420, 900)

## Achievements

The panel holds 16 rows at 1280×720. The list stays at 16. Keep the four the tests
name (`first_cut`, `behind_the_wheel`, `settling_in`, `reaper`) and the early farm
goals. Drop Harvest King, Bare Fields, Full Barn, Mower and Wrecker — they only ask
you to cut or smash more cubes. Keep reporting `tractor_mowed` and `cubes_wrecked`
so those tests still pass; they just have no achievement on them.

| Id | Title | Stat |
|---|---|---|
| first_cut | First Cut | `wheat_cubes_cut` ≥ 1 |
| behind_the_wheel | Behind the Wheel | `tractor_entered` ≥ 1 |
| green_thumb | Green Thumb | `seeds_planted` ≥ 1 |
| first_harvest | First Harvest | `plants_harvested` ≥ 1 |
| settling_in | Settling In | `play_seconds` ≥ 300 |
| field_hand | Field Hand | `wheat_cubes_cut` ≥ 100 wheat |
| reaper | Reaper | `wheat_cubes_cut` ≥ 1000 wheat |
| sower | Sower | `seeds_planted` ≥ 50 |
| one_of_each | One of Each | `crop_kinds_harvested` ≥ 5 |
| first_sale | First Sale | `wheat_sold` ≥ 1 |
| grain_merchant | Grain Merchant | `wheat_sold` ≥ 100 |
| stockman | Stockman | `animals_bought` ≥ 1 |
| fed | Fed | `animals_fed` ≥ 1 |
| egg_basket | Egg Basket | `eggs_laid` ≥ 20 |
| dairy | Dairy | `milk_got` ≥ 10 |
| old_hand | Old Hand | `play_seconds` ≥ 3600 |

Descriptions use the screen font only: capitals, digits, space and `. , : / - ' ! %`.

## Guide steps

`Step` becomes: CutWheat, Sell, Feed, Plant, Buy, Trophy, Done.

- CutWheat: the first wild-wheat event.
- Sell: the first sale of any crop.
- Feed: the first successful feed.
- Plant: the first seed planted.
- Buy: the first market purchase (seeds, upgrade, animal or trophy).
- Trophy: trophy bought.

`Market::deliver` stays in the file until the game stops calling it, so the crate
keeps compiling mid-change. The game must stop calling it. Coins from `deliver` are
not the economy anymore. New sales go through `sell_crop` and `sell_stack`, which are
the only functions that add coins besides nothing — `buy` only spends them.

## Other games

Remove `games/wreck_yard` and `games/crystal_dig`. The workspace glob picks up
`games/*`, so deleting the crates is enough for Cargo. Update the README so Micro
Yard is the game. Leave `docs/superpowers/specs` and the older plans; they are the
history of the engine.

## Who edits what

Work is split so three changes do not touch the same files.

1. **Animals.** Create `games/micro_yard/src/animals.rs` only, and add `mod animals;`
   in `games/micro_yard/src/main.rs`. No other edit in `main.rs`.
2. **Market.** Edit `games/micro_yard/src/market.rs` only. Add the sell API, set the
   wheat spot price to 2, append chicken and cow buy lines before the trophy, add the
   sell page data, extend the guide. Do not change `deliver`'s behaviour. Do not edit
   `main.rs` or `hud.rs`.
3. **Remove games.** Delete the two crates and update `README.md` only.

The integrator then wires `main.rs` and `hud.rs`: stop auto-delivery, key handling,
animal models, prompts, the ledger, achievements, and the tests in `main.rs` that
still expect an order to pay itself (`the_screen_follows_planting_harvest_and_orders`).

## Follow-up, after the first loop landed

Eggs and milk stay on the animal until the player takes them with `F`. A chicken nest
holds 3 and a cow's pail holds 2. A full nest pauses the queue, so a feed is not lost.
The sell page's `8` key fills the wheat buyer for half again the spot price, and only
for the amount asked. The guide adds a gather step. Full Nest replaces Sower, because
the panel still holds 16 rows. Three wood posts mark the first chicken's spot.

## Tests that must end green

- `cargo test -p micro_yard --lib` is not a lib; tests live in the binary:
  `cargo test -p micro_yard`
- Market unit tests for sell: selling wheat adds coins and empties that crop; selling
  an empty stack fails; buying still fails with no coins; chicken and cow lines have
  the costs above; trophy is still last and still once.
- Herd unit tests: the first chicken eats 1 wheat and lays an egg after 8 seconds;
  with no wheat, feeding fails and the barn is unchanged; a cow eats 4; caps hold;
  both models contain cubes.
- Existing achievement tests keep `first_cut`, `behind_the_wheel`, `settling_in`,
  `reaper`, and the list length stays ≤ 16.
- `the_screen_follows_planting_harvest_and_orders` is rewritten: wheat in the barn
  does not change coins until `sell_crop`.
