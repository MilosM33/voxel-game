# Voxel engine

A small voxel engine in Rust for simple games, built around destructible terrain,
with one demo game. Draws with `wgpu` (Metal on macOS, Vulkan or DirectX elsewhere).

## Run

```sh
cargo run --release -p crystal_dig          # the demo game
cargo run --release -p voxel_engine --example flat   # a flat field to fly over and blast
cargo test --workspace
```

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

## Layout

- `engine/` — the `voxel_engine` library.
  - `world.rs` — voxels in 16×16×16 chunks; `set`, `dig`, `carve_sphere`, `carve_box`, `fill_sphere`.
  - `palette.rs` — a colour and a hardness per voxel type.
  - `mesher.rs` — voxels to triangles, with darkened corners.
  - `physics.rs`, `raycast.rs` — collision and picking against the voxel grid.
  - `debris.rs` — cubes that fly out of destroyed terrain.
  - `engine.rs` — `Engine`, the `Game` trait, models.
  - `renderer.rs`, `shader.wgsl`, `app.rs` — drawing and the window loop.
- `games/crystal_dig/` — the demo game.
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
Terrain left hanging after a blast stays where it is.

Game rules can be tested without a window: build an `Engine` with `Engine::new`, call your
`update`, and check the world. `voxel_engine::snapshot` renders a picture offscreen.
