# Voxel engine for simple games — design

Date: 2026-12-05

## Intent

A small 3D voxel engine that simple games can be built on, built mostly around **destructible terrain**: the world is made to be dug, blasted and rebuilt while the game runs. Plus one small original demo game that proves it works. "Simple" is the point: a person should be able to read the whole engine in an afternoon and write a new game in one file.

## Goals

- Render a voxel world and voxel-built characters/objects in real time in a native desktop window.
- Give a game everything it needs for basic play: game loop, input, camera, gravity and collision, picking a voxel under the cursor, changing voxels at runtime.
- Destroying terrain is cheap and looks good: carving a hole of any size causes no visible hitch, and broken voxels fly off as debris.
- A game is one Rust module implementing a small `Game` trait (`init`, `update`).
- One playable demo game ships with it.

## Non-goals

- Textures, shadows, transparency, water.
- Structural collapse: terrain left floating after a blast stays where it is.
- Infinite or streamed worlds; worlds are a fixed size set by the game.
- Voxel editor, save/load, multiplayer, audio, touch controls.
- Running in the browser; no web server (Nette is not used in this project).

## Anti-goals

- Becoming a wrapper around a large 3D library.
- Pulling in a game framework (Bevy and the like); only windowing, GPU access and maths come from crates.
- Recreating any existing game; the demo is original.

## Approaches

1. **Native Rust with `wgpu` (chosen by the user).** Desktop app; draws through Metal on macOS, Vulkan/DirectX elsewhere. Future-proof and fast; more setup code than OpenGL.
2. **Native Rust with OpenGL (`glow`).** Simpler API, but OpenGL is deprecated and frozen at 4.1 on macOS.
3. **Rust compiled to WebAssembly with WebGL2.** Keeps the browser and Nette, but adds a build step and browser glue for little gain.
4. **Plain JavaScript on WebGL2 served by Nette.** The original proposal; set aside when the user chose Rust.

## Decisions (all Claude's calls unless noted)

- **Purpose: simple games, with destructible terrain as the main feature** (user's decisions).
- **Stack:** Rust (edition 2021), `wgpu` for drawing, `winit` for the window and input, `glam` for maths, `bytemuck` for vertex data, `pollster` to start wgpu. Nothing else at runtime.
- **Layout:** one Cargo workspace.
  - `engine/` — library crate `voxel_engine`.
  - `games/crystal_dig/` — binary crate for the demo game; each further game is another crate here.
  - Tests live beside the code they test (`#[cfg(test)]`).
- **Engine modules:**
  - `loop` — fixed 60 Hz update, render every animation frame.
  - `renderer` — wgpu, one WGSL shader for terrain and models: per-vertex colour, one directional light, baked corner darkening (ambient occlusion), distance fog, sky colour.
  - `world` — voxels stored as palette indices (0 = empty) in 16×16×16 chunks; `get`/`set`, plus `carveSphere`/`fillSphere`/`carveBox` for bulk edits that report which voxels were removed. Changed chunks, and neighbours when the edit touches a chunk border, are re-meshed, at most a few per frame so a big blast never stalls the game.
  - `debris` — short-lived small cubes thrown from destroyed voxels in their colours, with gravity and a simple bounce; drawn in one batch and capped in number.
  - `mesher` — turns a voxel grid into triangles, skipping hidden faces. Used for both world chunks and models.
  - `model` — a small voxel grid with position, rotation and scale, for characters and pickups.
  - `physics` — box-versus-voxel collision with gravity, jumping and an "on ground" flag.
  - `raycast` — voxel under the cursor or in front of the camera, with the face hit.
  - `camera` — follow (third person) and first-person modes.
  - `input` — keyboard and mouse, pointer lock.
  - `palette` — up to 255 colours per game.
- **Game interface:** `trait Game { fn init(&mut self, engine: &mut Engine); fn update(&mut self, engine: &mut Engine, dt: f32); }`, started with `voxel_engine::run(game)`. The engine draws the world and all models itself; a game only changes state.
- **Voxel durability:** each palette entry may carry a hardness, so a game can have soft earth, hard rock and unbreakable bedrock.
- **Demo game:** a small character on a generated floating island digs and blasts its way to crystals buried inside the rock, against a timer. Click to dig the voxel being looked at; throw a bomb to carve out a crater; hard rock needs bombs, and bombs are limited. Third-person camera, falling off the island respawns. Crystals, bombs and time are shown in the window title (the engine has no text drawing), plus a crosshair.
- **Tests:** `cargo test` for the logic that has no graphics: mesher, physics, raycast, world (including carving and which chunks get marked for re-meshing). Rendering is checked by running the demo.
- **Git:** the folder is not a repository yet; one will be created when building starts.

## Left to the builder

- Exact shader, mesh vertex layout, and whether the mesher merges faces.
- Island generation details and demo tuning.
- Crate versions and wgpu surface/depth setup.
