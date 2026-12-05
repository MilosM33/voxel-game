# Fine Voxels, Breakable Objects, Volumetric Light — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Small-cube worlds with breakable objects, falling detached pieces, sun shadows and light shafts, plus a new demo game.

**Architecture:** Same split as before: GPU-free, unit-tested logic in `engine/src/*`; `renderer.rs` draws it. New: models get GPU meshes placed by a per-instance matrix; a shadow pass and a full-screen haze pass are added around the main pass.

**Tech Stack:** unchanged (Rust, wgpu 31, winit 0.30, glam, bytemuck, pollster).

**Spec:** `docs/superpowers/specs/2026-12-05-fine-voxels-design.md`

## Global Constraints

- No new crates.
- `CHUNK` = 32. Voxel 0 is empty. +Y up. One unit = one cube.
- Detached-part search limit: 60,000 cubes. Parts under 8 cubes become debris. A loose chunk uses at most 256 contact points, is baked into the world after 0.5 s nearly still or 12 s alive.
- At most 4 chunks re-meshed per frame; 60 Hz fixed update.
- Crystal Dig's tests must keep passing (its world becomes 3×2×3 chunks).
- Sandbox: use `CARGO_HOME=$PWD/target/cargo-home`; GPU tests and git commits run outside the sandbox.

## Review Focus

1. A shot at the base of a tall structure: the part above must fall, not hang; the ground must never fall.
2. Many shots per second into a big building: the detached-part check must not stall the game.
3. A loose chunk on uneven ground, wedged in a hole, spinning fast, or falling out of the world: must end (come to rest and be baked, or be removed); never gain energy, tunnel through the ground, or panic.
4. Rays and carves on turned, scaled objects: the hit cube must be the one under the crosshair.
5. Vehicle against unbreakable or ground cubes: stops, never digs into the ground or tunnels.

---

### Task 1: Chunk size 32, greedy mesher, anchors, debris options
- `world.rs`: `CHUNK = 32` (shifts/masks derived from it). Tests updated to the new size.
- `palette.rs`: `set_anchor(v, bool)`, `is_anchor(v) -> bool` (default false).
- `mesher.rs`: `mesh_region` samples once into a padded array, then merges faces: a face cell's key is `(voxel, uniform darkening level)`; cells whose four corner levels differ are emitted alone. Tests: a filled 8×8×1 slab top is 1 quad (4 vertices); two colours side by side are 2 quads; existing winding/darkening/border tests still pass; total covered area equals the number of visible faces.
- `debris.rs`: `Debris::size` (default 0.25) public field; `spawn_timed(pos, vel, color, life)`.

### Task 2: Step-up physics and general raycast
- `physics.rs`: `Body::step_height: f32` (default 0). When a horizontal move is blocked and the body is on the ground (or was last step), retry the move raised by up to `step_height` if that spot is free. Tests: walks up a 1-high ledge with `step_height 1.5`; does not climb a 3-high wall; with 0 behaves as before.
- `raycast.rs`: `raycast_grid(solid: impl Fn(IVec3) -> bool, size: IVec3, origin, dir, max_dist) -> Option<Hit>` clips the ray to the box `[0, size)` first; `raycast` delegates to it. Test: ray starting far outside a small grid hits the right voxel and face.

### Task 3: Editable models with GPU meshes
- `engine.rs`: models keep `grid`, `version`; `model_grid(id) -> Option<&VoxelGrid>`, `edit_model(id, impl FnOnce(&mut VoxelGrid))` (bumps version, re-meshes), `model_transform(id)`, `raycast_models(origin, dir, max) -> Option<ModelHit { id, voxel: IVec3, normal: IVec3, distance, point: Vec3 }>`, `carve_model_sphere(id, world_centre, radius, power) -> Vec<(Vec3 /*world pos*/, Voxel)>`. `dynamic_mesh()` now holds only debris and crosshair. `pub(crate) fn models_for_draw()` yields `(id, version, &Mesh, Mat4)`.
- `debris.rs`: `burst_at(&[(Vec3, Voxel)], origin, speed, palette)` for world-space positions.
- `renderer.rs` + `shader.wgsl`: per-instance model matrix (4×vec4, instance step); chunks, debris and crosshair draw with an identity instance; each visible model draws its cached GPU mesh (rebuilt when its version changes; dropped when the model is gone).
- Tests: ray hits a turned, scaled model at the expected cube; carving removes cubes and bumps version; snapshot shows a model at its transform (pixel test).

### Task 4: Detached parts become tumbling chunks
- New `engine/src/collapse.rs`: `find_detached(world, palette, seeds: &[IVec3], limit: usize) -> Vec<Vec<IVec3>>` — for each solid seed not yet visited, depth-first search preferring downward; a part is supported if it reaches an anchor cube, the bottom layer `y == 0`, or exceeds `limit`.
- New `engine/src/rigid.rs`: `RigidBody { grid: VoxelGrid, pos: Vec3 /*centre of mass, world*/, rot: Quat, vel: Vec3, spin: Vec3, .. }`; `RigidBody::from_voxels(&[(IVec3, Voxel)]) -> RigidBody` (mass = cube count, inertia summed from cubes, contact points = up to 256 surface cubes incl. the bounding corners); `matrix() -> Mat4` (grid coordinates to world); `step(&mut self, world, gravity, dt) -> bool /*touching*/` (sub-steps of at most 0.5 cube of travel; for each contact point inside a solid cube: normal towards the nearest empty neighbour, impulse with restitution 0.15 and friction 0.6, push-out); `at_rest(&self) -> bool`; `bake(&self, world: &mut World) -> usize` (for every world cell in the body's bounds whose centre maps into a solid body cube and is empty, set it).
- `engine.rs`: models are placed by a `Mat4` (`set_model_matrix`; `set_model_transform` stays as a convenience). `Engine::settle(removed: &[(IVec3, Voxel)])` finds parts next to removed cubes, cuts them out of the world; under 8 cubes → debris, else a `RigidBody` with a model. `Engine::update_chunks(dt)` (called by the loop each tick; public for tests) steps them, bakes those at rest or older than 12 s, removes those below `y = -64`. `Engine::loose_chunks() -> usize`.
- Tests: `find_detached` — pillar with its base cut detaches, ground (anchor) never does, a part over the limit stays, visited cubes are bounded. Rigid — a cube dropped on flat ground never has a contact point more than 0.6 below the surface, comes to rest and is baked with its cube count within 15%; a tall pillar given a small push ends lying down (long axis nearly horizontal); speed and spin stay bounded for 10 s on a staircase; a body dropped outside the world is removed. Engine — shooting out a pillar's base produces one loose chunk and the world loses those cubes; after 15 s there are no loose chunks.

### Task 5: Shadows and volumetric light
- `engine.rs`: `pub sun_dir: Vec3` (towards the sun), `pub haze: f32` (0 = off), `pub ambient: f32`.
- `renderer.rs`: shadow pass (depth-only, orthographic light matrix fitted to the world's bounding box) → main pass into an offscreen colour texture with shadow lookups (3×3 soft edge) → haze pass to the final target: march 32 steps from the camera to the scene depth, sum sunlight where the shadow map says the air is lit, fade the scene by the haze passed through.
- Tests (GPU, skip without one): ground behind a pillar is darker than ground beside it; with `haze = 0` and `haze > 0` the pictures differ, and inside a dark box with a hole in the sun-facing wall the shaft region is brighter than the region beside it.

### Task 6: Ramming box
- `world.rs`: `carve_oriented_box(centre: Vec3, half: Vec3, yaw: f32, power: u8, palette) -> RamResult { removed: Vec<(IVec3, Voxel)>, blocked: usize }` — every cube with its centre inside the turned box: breakable ones are removed, others counted as blocked. Tests: axis-aligned and 45° boxes remove the expected cubes; unbreakable cubes are counted and stay.

### Task 7: Demo game Wreck Yard
- `games/wreck_yard/`: `yard.rs` (palette, ground, barn, walls, fence, water tower, trees, crates; all deterministic), `models.rs` (tractor, gun, person), `main.rs` (on-foot and driving modes, gun, grenades, title with wrecked count, R to rebuild).
- Tests: yard has every structure standing on anchors (nothing detaches at start); shooting out the water tower's legs makes the tank fall; the tractor driven at a brick wall goes through and slows, driven at the steel post stops; entering and leaving the tractor; title text; pictures saved for a person to look at.
- Crystal Dig config updated to 3×2×3 chunks; README updated.
