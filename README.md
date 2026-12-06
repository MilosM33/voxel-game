# Voxel engine

A small voxel engine in Rust for simple games where everything is built from small
cubes and everything breaks: shoot a wall and a hole appears, drive through it and it
comes apart, cut the legs off a tower and it falls over. Physically-based sky, day/night
cycle, sun and moon shadows, and HDR volumetric light shafts. Three demo games. Draws with
`wgpu` (Metal on macOS, Vulkan or DirectX elsewhere).

## Run

```sh
cargo run --release -p micro_yard           # harvest wheat, plant crops, drive the tractor
cargo run --release -p wreck_yard           # farm yard to shoot, blow up and drive through
cargo run --release -p crystal_dig          # dig for crystals in a floating island
cargo run --release -p voxel_engine --example flat   # a flat field to fly over and blast
cargo test --workspace
```

## Micro Yard

A farm you can work, with something to work towards. The goal at the top of the screen
says what to do next; the panel on the left shows your coins and three open orders.

1. **Cut wild wheat** with the scythe (hold the left mouse button). Every bundle is one
   wheat for the barn and one wheat seed.
2. **Plant**: pick a seed with `3`–`7`, look at open ground and press `F`. The line under
   the crosshair says what `F` will do, or why it cannot.
3. **Wait**: a plant ripens in 20 to 35 seconds. Look at it to see how far it is. Ripe
   plants throw up golden sparks.
4. **Harvest**: cut a ripe plant for food and more seeds than you planted. The tractor
   mows and harvests everything it drives over.
5. **Orders** are delivered by themselves as soon as the barn holds enough, and pay coins.
6. **Market** (`Tab`): coins buy seed bags and upgrades — fertiliser, a wider scythe, a
   seed drill that plants a whole patch at once, a richer harvest — and in the end the
   Farm of the Year trophy.

| Input | Action |
|---|---|
| Click | Grab the mouse (Escape lets go) |
| Mouse, W A S D, Space | Look, walk, jump |
| Hold left button | Swing the scythe, or fire the rifle |
| `1` `2` or Q | Scythe, rifle |
| `3`–`7` | Pick a seed: wheat, pumpkin, tomato, potato, cabbage |
| F | Plant the seed where you look |
| E | Climb into the tractor when next to it, or out |
| Tab | Open or close the market; `1`–`9` buy while it is open |
| J | Open or close the achievements |
| H | Help |
| Right button or G | Throw a grenade |
| V | First or third person |
| `[` / `]`, T | Rewind / fast-forward time of day, stop the clock |
| R | Start a new farm |

The yard is 4096 cubes on a side and all of it is on screen: full detail around the
camera, low-detail terrain from there to the far fence.

Press `J` to see the achievements: quick ones such as cutting your first wheat or
climbing into the tractor, and long hauls such as cutting 100 000 wheat or playing for an
hour. One wheat is 40 wheat cubes. A banner shows when one unlocks. Progress is kept in
`achievements.txt` in your user data folder (`~/Library/Application Support/micro_yard`
on macOS, `%APPDATA%\micro_yard` on Windows, `~/.local/share/micro_yard` on Linux) and
survives restarts and `R`; delete the file to start over.

## Wreck Yard

A farm yard: a barn, brick walls, a fence, a water tower on legs, trees, crates and a
tractor, each built from thousands of small cubes. Bullets chip wood and brick, a
grenade also digs into the ground, and the tractor goes through wood and brick if it
has a run-up. Anything cut loose from the ground falls and tumbles. The steel post
breaks nothing. The window title counts the cubes wrecked.

| Input | Action |
|---|---|
| Click | Grab the mouse (Escape lets go) |
| Mouse | Look |
| W A S D | Walk; in the tractor: drive and steer |
| Space | Jump |
| Hold left button | Shoot |
| Right button or G | Throw a grenade |
| E | Climb into the tractor when next to it, or out |
| R | Rebuild the yard |
| `[` / `]` | Rewind / fast-forward time of day |
| T | Pause or resume the day/night clock |

## Crystal Dig

Twelve crystals are buried in a floating island. Pale patches on the grass mark where.
Dig and blast down to them before the three minutes run out. Earth can be dug by hand;
rock needs a bomb, and you have ten. Progress is shown in the window title.

| Input | Action |
|---|---|
| Click | Grab the mouse (Escape lets go) |
| Mouse | Look |
| W A S D | Move |
| Space | Jump |
| Hold left button | Dig what the crosshair points at |
| Right button or E | Throw a bomb |
| R | New island |
| `[` / `]` | Rewind / fast-forward time of day |
| T | Pause or resume the day/night clock |

## Layout

- `engine/` — the `voxel_engine` library.
  - `world.rs` — voxels in 32×32×32 chunks; `set`, `dig`, `carve_sphere`, `carve_box`, `carve_oriented_box` (for rams), `fill_sphere`.
  - `palette.rs` — a colour and a hardness per voxel type; anchor types hold structures up.
  - `mesher.rs` — voxels to triangles, flat areas merged into large faces, with darkened corners.
  - `physics.rs`, `raycast.rs` — collision and picking against the voxel grid.
  - `debris.rs` — cubes that fly out of destroyed terrain.
  - `model.rs` — a movable object made of cubes (a vehicle, a person, a gun).
  - `collapse.rs` — finds parts no longer connected to the ground.
  - `rigid.rs` — broken-off parts as tumbling solid chunks.
  - `engine.rs` — `Engine`, the `Game` trait, models, `settle`, day/night clock.
  - `achievements.rs`, `font.rs` — goals a game declares, their save file, banner and panel; the 5×7 screen font.
  - `sky.rs` — sun and moon paths, atmosphere transmittance, sky lighting and auto-exposure.
  - `renderer.rs`, `shader.wgsl`, `app.rs` — drawing (shadows, sky LUT, HDR beams, overlay) and the window loop.
  - `far.rs` — low-detail terrain for the distance: one small mesh per 128×128 column of the world, in cells of 4 and of 8 cubes.
  - `ui.rs` — panels and pixel text drawn over the picture (`engine.ui`).
- `games/micro_yard/`, `games/wreck_yard/`, `games/crystal_dig/` — the demo games.
- `docs/superpowers/` — the design and the build plan.

## Writing a game

Add a crate under `games/` that depends on `voxel_engine`, and implement `Game`:

```rust
use voxel_engine::{run, Config, Engine, Game, IVec3, MouseButton, raycast};

struct MyGame;

impl Game for MyGame {
    fn init(&mut self, engine: &mut Engine) {
        engine.palette.set(1, [90, 170, 80], 1);          // voxel 1: green, hardness 1
        for x in 0..64 {
            for z in 0..64 {
                engine.world.set(IVec3::new(x, 0, z), 1);
            }
        }
        engine.camera.pos = [32.0, 6.0, 40.0].into();
    }

    fn update(&mut self, engine: &mut Engine, _dt: f32) {      // 60 times a second
        if engine.input.mouse_pressed(MouseButton::Left) {
            let cam = engine.camera;
            if let Some(hit) = raycast(&engine.world, cam.pos, cam.forward(), 50.0) {
                let centre = hit.voxel.as_vec3() + 0.5;
                let removed = engine.world.carve_sphere(centre, 3.0, 1, &engine.palette);
                engine.debris.burst(&removed, centre, 8.0, &engine.palette);
                engine.settle(&removed);                       // what lost its support falls
            }
        }
    }
}

fn main() {
    run(Config::default(), MyGame);
}
```

The engine draws the world, models (`engine.add_model`) and debris itself. A voxel breaks
when the `power` of a dig or blast is at least its hardness; hardness `UNBREAKABLE` never breaks.
The frames-per-second number in the top-left corner is on by default; set `engine.show_fps = false` to hide it.

- **Falling parts.** After removing cubes, call `engine.settle(&removed)`. Whatever is no
  longer connected to the ground (the bottom layer, or a voxel type marked with
  `palette.set_anchor`) breaks off, tumbles as one solid chunk, and becomes part of the
  world again where it comes to rest. Without the call, parts stay hanging.
- **Objects.** `engine.add_model(&grid)` places a `VoxelGrid` in the world; move it with
  `set_model_transform`, hit it with `raycast_models`, knock cubes off with
  `carve_model_sphere`.
- **Light & sky.** `engine.set_time_of_day(hours)` moves `engine.sun_dir` and
  `engine.moon_dir` (0..24; sunrise at 6, noon at 12, sunset at 18); setting
  `engine.day_length` to real seconds per day runs the clock automatically.
  `engine.clouds` (0..1), `engine.exposure`, `engine.ambient`, `engine.haze` and
  `engine.haze_range` control clouds, brightness, sky fill and volumetric light shafts.

- **Distance.** Full-detail terrain is kept within `MESH_LOAD_CHUNKS` (36 chunks) of the
  camera. Past that the world is drawn from low-detail tiles that take a few thousand
  triangles each and no voxel memory, so set `camera.far` and `fog_start` as far as the
  map goes. Edits far from the camera show up in their tile a frame or two later.
- **Screen.** Clear `engine.ui` and fill it again in `update`: `ui.rect` for a panel,
  `ui.text` for a line of pixel text. Positions are in units of 1/720 of the screen
  height, measured from an anchor such as `UiPos::new(0.5, 1.0, 0.0, -40.0)` (the middle
  of the bottom edge, 40 units up).
- **Achievements.** Declare them in `init` and report what the player does; the engine
  unlocks them, shows a banner, and opens the list on `Tab` (`engine.achievements.key`; Micro Yard moves it to `J`).
  Seconds played are counted for you under `achievements::PLAY_SECONDS`.

  ```rust
  engine.achievements.define(Achievement::new("digger", "Digger", "Dig 500 cubes", "dug", 500.0));
  engine.achievements.add("dug", removed.len() as f64);     // in update
  ```

  Progress is kept between runs only if the game names a folder for it by implementing
  `Game::save_name` (`Some("my_game")`). The panel has no scrolling: 16 rows fit a
  1280×720 window. Text on screen is capitals, digits and `. , : / - ' ! %`.

Game rules can be tested without a window: build an `Engine` with `Engine::new`, call your
`update`, and check the world. `voxel_engine::snapshot` renders a picture offscreen.
