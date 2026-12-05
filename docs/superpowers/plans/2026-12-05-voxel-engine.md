# Voxel Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A small native Rust voxel engine centred on destructible terrain, with one original demo game (`crystal_dig`).

**Architecture:** A Cargo workspace with a library crate `voxel_engine` and one binary crate per game. All game logic that has no graphics (world, mesher, edits, raycast, physics, debris) is pure Rust with unit tests; a thin wgpu/winit layer draws it and feeds input. A game implements the `Game` trait and only changes state; the engine draws.

**Tech Stack:** Rust 2021, `wgpu`, `winit`, `glam`, `bytemuck`, `pollster`.

**Spec:** `docs/superpowers/specs/2026-12-05-voxel-engine-design.md`

## Global Constraints

- Runtime crates are exactly: `wgpu`, `winit`, `glam`, `bytemuck` (with `derive`), `pollster`. Add each with `cargo add` (latest release) and write against the API of the version that resolves; read its source/docs in `~/.cargo/registry` rather than relying on memory.
- No game framework, no text/UI crate, no `rand` crate (use the seeded hash in Task 8).
- Chunks are 16×16×16. Voxel `0` is empty. A palette holds up to 255 colours.
- Fixed update at 60 Hz; at most 5 updates per rendered frame.
- At most 4 chunks are re-meshed per frame.
- Terrain left floating after a blast stays where it is.
- The demo is original; it must not copy an existing game's name, look or levels.
- Coordinates: +Y is up; a voxel at integer `p` occupies `[p, p+1)`.

## Review Focus

1. Edits or reads outside the world (blast at the island edge, dig at the world top): must be ignored/return empty, never panic.
2. A blast crossing a chunk border: both chunks must redraw, with no stale faces left on the neighbour.
3. A body whose ground is removed, or that ends up inside solid voxels (spawn, `fill_sphere`): must fall / be pushed out, never tunnel or get stuck forever.
4. A very long frame (window dragged, laptop woke up): must not cause a burst of hundreds of updates or a body falling through the floor.
5. Window minimised or resized to zero size: must not panic; rendering resumes when the size is non-zero.

---

## File Structure

```
Cargo.toml                         workspace
engine/Cargo.toml
engine/src/lib.rs                  re-exports, Game trait, run()
engine/src/palette.rs              colours + hardness
engine/src/world.rs                chunk storage, get/set, dirty tracking, bulk edits
engine/src/mesher.rs               voxels -> Mesh (face culling + corner darkening)
engine/src/raycast.rs              voxel ray traversal
engine/src/physics.rs              Body, box-vs-voxel collision
engine/src/debris.rs               debris particles (simulation only)
engine/src/model.rs                VoxelGrid, Transform
engine/src/camera.rs               Camera, follow helper
engine/src/input.rs                Input state
engine/src/renderer.rs             wgpu device, pipeline, chunk/model/debris buffers
engine/src/shader.wgsl
engine/src/app.rs                  winit event loop, fixed timestep, Engine
games/crystal_dig/Cargo.toml
games/crystal_dig/src/main.rs      game loop glue, controls, win/lose
games/crystal_dig/src/island.rs    island generation
```

---

### Task 1: Workspace, palette and world storage

**Files:**
- Create: `Cargo.toml`, `.gitignore` (`/target`), `engine/Cargo.toml`, `engine/src/lib.rs`, `engine/src/palette.rs`, `engine/src/world.rs`

**Interfaces:**
- Produces:
  - `pub type Voxel = u8; pub const EMPTY: Voxel = 0; pub const CHUNK: i32 = 16;`
  - `pub const UNBREAKABLE: u8 = 255;`
  - `Palette::new() -> Palette`; `set(&mut self, v: Voxel, rgb: [u8; 3], hardness: u8)`; `color(&self, v: Voxel) -> [f32; 3]` (0..1); `hardness(&self, v: Voxel) -> u8` (default 1)
  - `World::new(size_chunks: IVec3) -> World`; `size(&self) -> IVec3` (voxels); `size_chunks(&self) -> IVec3`; `in_bounds(&self, p: IVec3) -> bool`; `get(&self, p: IVec3) -> Voxel` (`EMPTY` outside); `set(&mut self, p: IVec3, v: Voxel) -> bool` (false and no change outside); `is_solid(&self, p: IVec3) -> bool`; `take_dirty(&mut self, max: usize) -> Vec<IVec3>` (chunk coordinates, each returned once); `dirty_count(&self) -> usize`

- [ ] **Step 1:** `git init`; create the workspace (`members = ["engine", "games/*"]`, `resolver = "2"`), the `voxel_engine` lib crate, `cargo add glam`.
- [ ] **Step 2: Write failing tests** in `world.rs` / `palette.rs`:
  - `get_outside_is_empty`: `World::new(IVec3::new(2,1,1))`, `get((-1,0,0))`, `get((32,0,0))`, `get((0,16,0))` all `EMPTY`; `size() == (32,16,16)`.
  - `set_outside_is_ignored`: `set((-1,0,0), 3) == false`, `dirty_count() == 0`.
  - `set_then_get`: `set((5,6,7), 9) == true`, `get((5,6,7)) == 9`.
  - `new_world_is_all_dirty`: `World::new((2,1,1)).dirty_count() == 2`.
  - `set_marks_own_chunk_dirty`: drain dirty, `set((5,5,5),1)`, `take_dirty(10) == [(0,0,0)]`, then `take_dirty(10)` is empty.
  - `set_on_border_marks_neighbour`: drain, `set((15,5,5),1)` → dirty set is `{(0,0,0),(1,0,0)}`; `set((16,5,5),1)` → same two.
  - `set_same_value_not_dirty`: drain, `set((5,5,5), EMPTY)` → `dirty_count() == 0`.
  - `take_dirty_respects_max`: world `(3,1,1)`, `take_dirty(2).len() == 2`, `dirty_count() == 1`.
  - `palette_defaults_and_set`: `hardness(7) == 1`; after `set(7, [255,0,0], 3)`: `color(7) == [1.0,0.0,0.0]`, `hardness(7) == 3`.
- [ ] **Step 3:** Run `cargo test -p voxel_engine` — expect compile failure.
- [ ] **Step 4:** Implement. One `Vec<Voxel>` per chunk; dirty chunks in a `VecDeque` plus a per-chunk flag so each is queued once.
- [ ] **Step 5:** `cargo test -p voxel_engine` passes; commit.

### Task 2: Mesher

**Files:**
- Create: `engine/src/mesher.rs`, `engine/src/model.rs`

**Interfaces:**
- Consumes: `World::get`, `Palette::color`.
- Produces:
  - `#[repr(C)] #[derive(Clone, Copy, Pod, Zeroable)] pub struct Vertex { pub pos: [f32; 3], pub normal: [f32; 3], pub color: [f32; 3] }`
  - `pub struct Mesh { pub vertices: Vec<Vertex>, pub indices: Vec<u32> }`
  - `pub fn mesh_region(sample: impl Fn(IVec3) -> Voxel, min: IVec3, size: IVec3, palette: &Palette) -> Mesh` — vertex positions are relative to `min`; `sample` is called for neighbours outside the region.
  - `pub fn mesh_chunk(world: &World, chunk: IVec3, palette: &Palette) -> Mesh`
  - `VoxelGrid::new(size: IVec3) -> VoxelGrid`; `get(&self, p: IVec3) -> Voxel` (`EMPTY` outside); `set(&mut self, p: IVec3, v: Voxel)`; `pub size: IVec3`
  - `pub fn mesh_grid(grid: &VoxelGrid, palette: &Palette) -> Mesh`
  - `#[derive(Clone, Copy)] pub struct Transform { pub pos: Vec3, pub yaw: f32, pub scale: f32 }` — `pos` is where the grid's bottom-centre sits.

- [ ] **Step 1:** `cargo add bytemuck --features derive`. Write failing tests:
  - `single_voxel_has_six_faces`: one voxel → 24 vertices, 36 indices.
  - `empty_region_is_empty`.
  - `adjacent_voxels_hide_shared_face`: two voxels side by side → 10 faces (40 vertices).
  - `chunk_border_face_hidden_by_neighbour_chunk`: world `(2,1,1)`, voxels at `(15,0,0)` and `(16,0,0)`; `mesh_chunk(chunk (0,0,0))` has 5 faces.
  - `faces_wind_outward`: for every triangle of a single voxel, `cross(b-a, c-a)` points the same way as the vertex normal.
  - `corner_is_darkened`: voxel at `(0,0,0)` with another at `(1,1,0)`; on the +Y face of the first, the two vertices with `x == 1` are darker than the two with `x == 0`; with no neighbour all four are equal.
  - `colour_comes_from_palette`: palette entry `[255,0,0]` → every vertex has `color[0] > color[1]`.
- [ ] **Step 2:** Run, expect failure.
- [ ] **Step 3:** Implement. One quad per visible face (no face merging). Corner darkening: for each face vertex look at the two edge neighbours and the corner neighbour in the layer the face looks into; level = 3 if both edges solid, else `edge1 + edge2 + corner` solid count; brightness = `[1.0, 0.8, 0.65, 0.5][level]` multiplied into the colour. Flip the quad's diagonal when `level[0]+level[2] > level[1]+level[3]` so shading stays symmetric.
- [ ] **Step 4:** Tests pass; commit.

### Task 3: Bulk edits

**Files:**
- Modify: `engine/src/world.rs`

**Interfaces:**
- Produces (methods on `World`):
  - `carve_sphere(&mut self, center: Vec3, radius: f32, power: u8, palette: &Palette) -> Vec<(IVec3, Voxel)>` — removes every solid voxel whose centre (`p + 0.5`) is within `radius` and whose hardness is `<= power` and not `UNBREAKABLE`; returns what it removed.
  - `carve_box(&mut self, min: IVec3, max: IVec3, power: u8, palette: &Palette) -> Vec<(IVec3, Voxel)>` — `max` inclusive, same hardness rule.
  - `fill_sphere(&mut self, center: Vec3, radius: f32, v: Voxel) -> usize` — fills only empty voxels, returns count.
  - `dig(&mut self, p: IVec3, power: u8, palette: &Palette) -> Option<Voxel>` — single voxel, same hardness rule.

- [ ] **Step 1: Failing tests:**
  - `carve_sphere_removes_and_reports`: world `(2,2,2)` filled with voxel 1; `carve_sphere((16,16,16), 3.0, 1, ..)`; returned count equals the number of voxels that changed to `EMPTY`; `get((16,16,16)) == EMPTY`; `get((16,16,20)) == 1`.
  - `carve_respects_hardness`: palette voxel 2 hardness 3, voxel 3 hardness `UNBREAKABLE`; `power 1` removes neither; `power 3` removes 2 but not 3; `power 255` still does not remove 3.
  - `carve_at_world_edge_does_not_panic`: `carve_sphere((0,0,0), 5.0, ..)` and `carve_sphere((-100,-100,-100), 5.0, ..)` (second returns empty).
  - `carve_across_border_dirties_all_touched_chunks`: drain; `carve_sphere((16,8,8), 2.0, ..)` → dirty contains `(0,0,0)` and `(1,0,0)`.
  - `fill_sphere_only_fills_empty`: put voxel 5 at centre, `fill_sphere(.., 2.0, 1)`; centre still 5; returned count == number of new voxels.
  - `carve_box_inclusive`: `carve_box((1,1,1),(2,2,2), ..)` removes 8.
  - `dig_returns_removed_voxel`: `Some(1)`, then `None` on the now-empty voxel; `None` for an unbreakable voxel.
- [ ] **Step 2–4:** Fail, implement (clamp the iterated box to the world), pass, commit.

### Task 4: Raycast

**Files:**
- Create: `engine/src/raycast.rs`

**Interfaces:**
- Produces: `pub struct Hit { pub voxel: IVec3, pub normal: IVec3, pub distance: f32 }`; `pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<Hit>` — `dir` need not be normalised; `normal` is the face entered (`IVec3::ZERO` if `origin` is already inside a solid voxel, with `distance == 0.0`).

- [ ] **Step 1: Failing tests:**
  - `hits_first_voxel_along_axis`: voxel at `(5,0,0)`, ray from `(0.5,0.5,0.5)` along `+X` → `voxel (5,0,0)`, `normal (-1,0,0)`, `distance ≈ 4.5`.
  - `misses_beyond_max_dist`: same with `max_dist 3.0` → `None`.
  - `diagonal_ray_reports_entered_face`: voxel at `(3,3,0)`, ray from `(0.5,0.2,0.5)` direction `(1,1,0)` → hit with normal `(-1,0,0)`.
  - `start_inside_solid`: → `distance 0.0`, `normal ZERO`.
  - `zero_direction_is_none`.
  - `ray_leaving_world_is_none`.
- [ ] **Step 2–4:** Fail, implement grid traversal (Amanatides–Woo), pass, commit.

### Task 5: Physics

**Files:**
- Create: `engine/src/physics.rs`

**Interfaces:**
- Produces:
  - `pub struct Body { pub pos: Vec3, pub half: Vec3, pub vel: Vec3, pub on_ground: bool }` — `pos` is the box centre.
  - `Body::new(pos: Vec3, half: Vec3) -> Body`
  - `pub fn overlaps_solid(world: &World, pos: Vec3, half: Vec3) -> bool`
  - `pub fn step_body(world: &World, body: &mut Body, gravity: f32, dt: f32)` — adds `gravity` (negative = down) to `vel.y`, moves one axis at a time, zeroes the velocity on the blocked axis, sets `on_ground` when blocked moving down.

- [ ] **Step 1: Failing tests** (floor = world `(2,2,2)` with `y == 0` layer solid; body half `(0.3,0.9,0.3)`):
  - `falls_and_lands`: start at `y = 5`, 300 steps of `1/60` with gravity `-30` → `on_ground`, `pos.y ≈ 1.9` (±0.01), `vel.y == 0`.
  - `walks_into_wall_and_stops`: wall at `x == 10`; body on floor with `vel.x = 5` for 300 steps → `pos.x ≤ 9.7 + 0.001`, `vel.x == 0`.
  - `fast_fall_does_not_tunnel`: `vel.y = -500`, one step of `1/60` from `y = 5` → `pos.y ≥ 1.9 - 0.001`.
  - `ground_removed_then_falls`: land, `world.set` the floor voxels under the body to `EMPTY`, step → `on_ground == false` and `pos.y` decreases.
  - `stuck_body_is_pushed_up`: body centred inside a solid 4×4×4 block, 120 steps → `!overlaps_solid(..)`.
  - `outside_world_falls_freely`: body beside the world never reports `on_ground`.
- [ ] **Step 2:** Fail.
- [ ] **Step 3:** Implement. Per axis, split the move into sub-moves of at most 0.4 voxel so nothing tunnels; on overlap, snap to the voxel boundary. If the body overlaps solid at the start of a step, move it up by 0.1 per step instead of integrating.
- [ ] **Step 4:** Pass; commit.

### Task 6: Debris

**Files:**
- Create: `engine/src/debris.rs`

**Interfaces:**
- Produces:
  - `pub struct Particle { pub pos: Vec3, pub vel: Vec3, pub color: [f32; 3], pub life: f32 }`
  - `pub const DEBRIS_SIZE: f32 = 0.25; pub const DEBRIS_LIFE: f32 = 1.5;`
  - `Debris::new(cap: usize) -> Debris`; `spawn(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3])`; `burst(&mut self, removed: &[(IVec3, Voxel)], origin: Vec3, speed: f32, palette: &Palette)` — one particle per removed voxel, thrown away from `origin` with some upward bias and a deterministic per-voxel variation; `update(&mut self, world: &World, gravity: f32, dt: f32)`; `particles(&self) -> &[Particle]`; `len(&self) -> usize`

- [ ] **Step 1: Failing tests:**
  - `cap_drops_oldest`: cap 3, spawn 5 → `len() == 3` and the remaining positions are those of the last three.
  - `particles_expire`: spawn 1, update for 1.6 s total → `len() == 0`.
  - `bounces_on_solid`: particle above a solid floor falling → after enough updates `pos.y >= 1.0` at all times and `vel.y` has been positive at least once.
  - `burst_one_per_voxel_and_moves_away`: burst of 4 voxels on the `+X` side of `origin` → 4 particles, each `vel.x > 0`.
  - `burst_respects_cap`: cap 10, burst of 100 → `len() == 10`.
- [ ] **Step 2–4:** Fail, implement (bounce: if the next position is solid, reverse the larger velocity component ×0.4 and keep the position), pass, commit.

### Task 7: Window, renderer, camera, input, engine loop

**Files:**
- Create: `engine/src/camera.rs`, `engine/src/input.rs`, `engine/src/renderer.rs`, `engine/src/shader.wgsl`, `engine/src/app.rs`
- Modify: `engine/src/lib.rs`

**Interfaces:**
- Consumes: everything from Tasks 1–6.
- Produces:
  - `Camera { pub pos: Vec3, pub yaw: f32, pub pitch: f32, pub fov_y: f32, pub near: f32, pub far: f32 }`; `Camera::default()` (fov 60°, near 0.1, far 300); `forward(&self) -> Vec3` (yaw 0 looks along −Z, positive pitch looks up); `view_proj(&self, aspect: f32) -> Mat4` (right-handed, depth 0..1); `follow(&mut self, world: &World, target: Vec3, distance: f32)` — places the camera `distance` behind `target` along `-forward()`, shortened to just in front of the first solid voxel in the way.
  - `Input`: `key_down(&self, KeyCode) -> bool`, `key_pressed(&self, KeyCode) -> bool` (this update only), `mouse_down(&self, MouseButton) -> bool`, `mouse_pressed(&self, MouseButton) -> bool`, `mouse_delta(&self) -> Vec2`, `captured(&self) -> bool`; crate-internal `end_update(&mut self)` clears pressed flags and the delta. `KeyCode` and `MouseButton` are re-exported from winit.
  - `pub struct ModelId(u32)`
  - `Engine { pub world: World, pub palette: Palette, pub camera: Camera, pub input: Input, pub debris: Debris, pub sky: [f32; 3], pub gravity: f32 }` with `add_model(&mut self, grid: &VoxelGrid) -> ModelId`, `set_model_transform(&mut self, id: ModelId, t: Transform)`, `set_model_visible(&mut self, id: ModelId, visible: bool)`, `remove_model(&mut self, id: ModelId)`, `set_title(&mut self, title: &str)`, `quit(&mut self)`.
  - `pub trait Game { fn init(&mut self, engine: &mut Engine); fn update(&mut self, engine: &mut Engine, dt: f32); }`
  - `pub struct Config { pub title: String, pub world_chunks: IVec3, pub debris_cap: usize }`
  - `pub fn run(config: Config, game: impl Game + 'static)`
  - `pub fn ticks_for_frame(accumulator: &mut f32, frame_dt: f32) -> u32` — adds `frame_dt`, returns how many 1/60 s updates to run (max 5) and leaves the remainder; when the cap is hit the leftover is discarded.

- [ ] **Step 1:** `cargo add wgpu winit pollster`. **Failing tests** (no GPU needed):
  - `camera_forward_default_is_minus_z`; `camera_pitch_up_raises_forward_y`.
  - `view_proj_puts_point_ahead_inside_clip`: point 10 ahead of the camera → clip `w > 0`, `|x/w| < 1`, `|y/w| < 1`, `0 < z/w < 1`.
  - `follow_shortens_when_blocked`: solid wall 2 voxels behind the target → camera–target distance `< 2.5` with requested 8; with no wall it is `8 ± 0.01`.
  - `ticks_normal_frame`: accumulator 0, `1/60 + ε` → 1.
  - `ticks_capped_after_long_frame`: `frame_dt 2.0` → 5 and `accumulator < 1/60`.
  - `input_pressed_only_once`: press → `key_pressed` true; after `end_update` false while `key_down` stays true.
- [ ] **Step 2:** Fail.
- [ ] **Step 3:** Implement camera, input, `ticks_for_frame`; tests pass.
- [ ] **Step 4:** Implement the renderer and app:
  - One render pipeline, depth buffer, back-face culling. Shader input = `Vertex`; uniforms = `view_proj`, model matrix, sun direction, sky colour, fog start/end. Lighting = `colour × (0.45 + 0.55 × max(dot(n, sun), 0))`, then mixed toward the sky colour by distance (fog from 60% to 100% of `camera.far`).
  - Each frame: `world.take_dirty(4)` → `mesh_chunk` → replace that chunk's vertex/index buffers (drop buffers of now-empty chunks). Draw chunks, visible models (mesh built once in `add_model`, origin at the grid's bottom-centre), then debris as one vertex buffer rebuilt each frame (a `DEBRIS_SIZE` cube per particle).
  - A small crosshair: draw a tiny quad at the screen centre (reuse the pipeline with identity matrices, depth test off or drawn last at near depth).
  - Event loop: left click captures the mouse (hidden + locked, falling back to confined); Escape releases it; mouse motion only counts while captured. Resize reconfigures the surface; skip rendering while width or height is 0. Recover from a lost/outdated surface by reconfiguring.
  - On start, mesh all initial chunks before the first frame so the world does not pop in.
- [ ] **Step 5:** Add `engine/examples/flat.rs`: 4×2×4 chunks, flat ground at `y < 8`, camera above looking down at an angle, left click carves a radius-3 sphere at the voxel under the crosshair with a debris burst. Run `cargo run -p voxel_engine --example flat`; expected: a window with lit ground and fog; clicking leaves craters with flying debris; resizing and minimising do not crash.
- [ ] **Step 6:** `cargo test -p voxel_engine` passes; commit.

### Task 8: Demo game `crystal_dig`

**Files:**
- Create: `games/crystal_dig/Cargo.toml`, `games/crystal_dig/src/main.rs`, `games/crystal_dig/src/island.rs`

**Interfaces:**
- Consumes: the public `voxel_engine` API.
- Produces: `island::generate(world: &mut World, seed: u32) -> Vec3` (player spawn, centre of a body standing on the surface); voxel constants `GRASS = 1` (hardness 1), `DIRT = 2` (1), `ROCK = 3` (3), `BEDROCK = 4` (`UNBREAKABLE`), `CRYSTAL = 5` (1); `island::setup_palette(&mut Palette)`; `island::CRYSTALS: usize = 12`.

Game values: world 6×4×6 chunks; dig power 1, reach 5; bombs: 10, fuse 2.0 s, radius 3.5, power 3, thrown at 14 units/s along the view direction; timer 180 s; player half-extents `(0.3, 0.9, 0.3)`, walk speed 6, jump speed 9, gravity −25; camera follow distance 7, target = player centre + 1.0 up.

Controls: WASD move (relative to camera yaw), Space jump, mouse look, left button dig, right button or E throw bomb, R restart, Escape release mouse.

Rules: a crystal is collected when its voxel is removed by digging or a blast. All 12 → win. Timer at 0 → lose. Falling below `y = -20` respawns at the spawn point. After win/lose the world keeps running but digging/bombs are disabled until R. Window title shows `Crystal Dig — crystals 3/12 — bombs 7 — 2:41`, or `You win! Press R` / `Time's up! Press R`.

- [ ] **Step 1: Failing tests** in `island.rs`:
  - `generates_exact_crystal_count`: `generate` on a 6×4×6 world, seed 1 → exactly 12 `CRYSTAL` voxels; same for seeds 2 and 3.
  - `crystals_are_buried`: every crystal has all 6 neighbours solid.
  - `some_crystals_need_bombs`: at least 3 crystals have only `ROCK`/`BEDROCK`/`CRYSTAL` neighbours.
  - `spawn_is_free_and_on_ground`: `!overlaps_solid(world, spawn, half)` and `overlaps_solid(world, spawn - (0, 0.2, 0), half)`.
  - `deterministic`: two worlds with the same seed are voxel-for-voxel equal; seeds 1 and 2 differ.
  - `island_floats`: the bottom voxel layer `y == 0` and the outer 4 voxels on every side are empty.
- [ ] **Step 2:** Fail.
- [ ] **Step 3:** Implement `island.rs`. Random numbers: `fn hash(x: i32, y: i32, z: i32, seed: u32) -> f32` (integer hash → 0..1) and bilinear value noise built on it. Shape: top surface height from two octaves of noise around `y ≈ 44`, fading with distance from the centre; underside is an inverted cone/bowl with noise so the island tapers to a point around `y ≈ 8`. Top layer `GRASS`, next 3 `DIRT`, the rest `ROCK`, with a small `BEDROCK` core. Crystals: walk candidate positions in hash order and place where all 6 neighbours are solid until 12 are placed, at least 3 of them deep in rock.
- [ ] **Step 4:** Implement `main.rs`: player = `Body` + a small voxel-built character model (about 6×9×4 voxels) turned to face its movement direction; bombs = `Body` + a 2×2×2 model each; on fuse end `carve_sphere` + `debris.burst`; count `CRYSTAL` in the removed list. Use palette indices above 5 for the character and bomb.
- [ ] **Step 5:** `cargo test --workspace` passes; `cargo run -p crystal_dig --release` — expected: island visible, character walks and jumps, digging removes soft voxels only, bombs crater rock, title counts crystals, R restarts.
- [ ] **Step 6:** Add `README.md` (how to run, controls, how to start a new game crate from the `Game` trait); commit.
