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

A farm you can work. The scythe cuts wild wheat into grain and seeds. Press `F` to plant
the selected seed on soil (`3` wheat, `4` pumpkin, `5` tomato, `6` potato, `7` cabbage).
Sprouts grow through three stages until they are ripe, and cutting a ripe plant returns
seeds plus food. The tractor mows and harvests as it drives. Land outside the view is
not drawn, and the far plane sits past the whole farm so the treeline stays sharp.

Press `Tab` to see the achievements: quick ones such as cutting your first wheat or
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
- `games/wreck_yard/`, `games/crystal_dig/` — the demo games.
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

- **Achievements.** Declare them in `init` and report what the player does; the engine
  unlocks them, shows a banner, and opens the list on `Tab` (`engine.achievements.key`).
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
