//! What a game talks to: the world, camera, input, debris and models.
//! Nothing in here touches the GPU, so games can be tested without a window.

use std::collections::HashMap;

use glam::{IVec3, Mat4, Vec3};

use crate::achievements::Achievements;
use crate::camera::Camera;
use crate::debris::Debris;
use crate::input::Input;
use crate::mesher::{append_box, mesh_grid, Mesh, Vertex};
use crate::model::{Transform, VoxelGrid};
use crate::palette::Palette;
use crate::collapse::find_detached;
use crate::raycast::raycast_grid;
use crate::rigid::RigidBody;
use crate::sky::sun_and_moon_dirs;
use crate::ui::Ui;
use crate::world::{Voxel, World, EMPTY};

/// Length of one game update in seconds (60 per second).
pub const TICK: f32 = 1.0 / 60.0;
/// Most updates run for one drawn frame; beyond this the game slows down instead of spiralling.
const MAX_TICKS_PER_FRAME: u32 = 5;

/// How many updates to run for a frame that took `frame_dt` seconds.
/// `accumulator` carries the leftover time between frames.
pub fn ticks_for_frame(accumulator: &mut f32, frame_dt: f32) -> u32 {
    if frame_dt.is_finite() && frame_dt > 0.0 {
        *accumulator += frame_dt;
    }
    let ticks = (*accumulator / TICK) as u32;
    if ticks > MAX_TICKS_PER_FRAME {
        *accumulator = 0.0;
        MAX_TICKS_PER_FRAME
    } else {
        *accumulator -= ticks as f32 * TICK;
        ticks
    }
}

/// Measures drawn frames per second, averaged over about half a second so the
/// number holds still long enough to read.
#[derive(Default)]
pub(crate) struct FpsMeter {
    frames: u32,
    time: f32,
    fps: f32,
}

impl FpsMeter {
    /// How long frames are counted before the number is refreshed, in seconds.
    const WINDOW: f32 = 0.5;

    /// Call once per drawn frame with the seconds since the previous one.
    /// Returns the latest measurement (0 until the first half second is over).
    pub(crate) fn frame(&mut self, frame_dt: f32) -> f32 {
        if frame_dt.is_finite() && frame_dt > 0.0 {
            self.frames += 1;
            self.time += frame_dt;
        }
        if self.time >= Self::WINDOW {
            self.fps = self.frames as f32 / self.time;
            self.frames = 0;
            self.time = 0.0;
        }
        self.fps
    }
}

/// The digits 0-9 as 3x5 pictures: five rows from the top, three bits each, left bit first.
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b001, 0b001, 0b001],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];
/// Columns from one digit to the next: three for the digit and one empty.
const DIGIT_PITCH: u32 = 4;

/// The lit cells, as (column, row) from the top left, that spell `fps` as a whole
/// number without leading zeros. Anything above 999 is shown as 999.
pub fn fps_cells(fps: f32) -> Vec<(u32, u32)> {
    // `as` turns NaN and negatives into 0.
    let number = (fps.round() as u32).min(999);
    let mut cells = Vec::new();
    for (i, digit) in number.to_string().bytes().enumerate() {
        for (row, bits) in DIGITS[(digit - b'0') as usize].into_iter().enumerate() {
            for col in 0..3 {
                if bits & (0b100 >> col) != 0 {
                    cells.push((i as u32 * DIGIT_PITCH + col, row as u32));
                }
            }
        }
    }
    cells
}

/// A game. The engine draws the world, models and debris; a game only changes them.
pub trait Game {
    /// Called once before the window opens: set up the palette, build the world, add models.
    fn init(&mut self, engine: &mut Engine);
    /// Called 60 times a second with `dt == TICK`.
    fn update(&mut self, engine: &mut Engine, dt: f32);
    /// The folder name, under the user's data directory, where achievement progress
    /// is kept between runs. `None`, the default, keeps nothing on disk.
    fn save_name(&self) -> Option<&str> {
        None
    }
}

pub struct Config {
    pub title: String,
    /// World size in 16-voxel chunks.
    pub world_chunks: IVec3,
    /// Most debris pieces alive at once.
    pub debris_cap: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self { title: "Voxel game".into(), world_chunks: IVec3::new(4, 4, 4), debris_cap: 2000 }
    }
}

/// Largest connected part that can break loose; bigger ones stay where they are.
const DETACH_LIMIT: usize = 250_000;
/// Loose parts smaller than this just turn into debris.
const MIN_CHUNK_CUBES: usize = 32;
/// Most loose chunks simulated at once; beyond this the oldest is settled early.
pub const MAX_LOOSE_CHUNKS: usize = 24;
/// Seconds after which a chunk is settled wherever it is.
const MAX_CHUNK_AGE: f32 = 12.0;
/// Chunks that fall this far below the world are gone.
const CHUNK_FLOOR: f32 = -64.0;

/// A part of the world that has broken off and is tumbling.
struct LooseChunk {
    body: RigidBody,
    model: ModelId,
}

/// Handle to a model added with [`Engine::add_model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelId(u32);

struct Model {
    grid: VoxelGrid,
    mesh: Mesh,
    solid_count: usize,
    /// Goes up every time the cubes change, so the renderer knows to rebuild its copy.
    version: u64,
    /// Grid coordinates to world coordinates.
    matrix: Mat4,
    visible: bool,
}

/// What the renderer needs to draw one model.
pub(crate) struct ModelDraw<'a> {
    pub id: u32,
    pub version: u64,
    pub mesh: &'a Mesh,
    pub matrix: Mat4,
}

/// Where a ray met a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelHit {
    pub id: ModelId,
    /// The cube that was hit, in the model's own grid.
    pub voxel: IVec3,
    /// The face it was hit on, in the model's own grid.
    pub normal: IVec3,
    /// Distance along the ray, in world units.
    pub distance: f32,
    /// Where the ray met the cube, in the world.
    pub point: Vec3,
}

/// How far from [`Engine::sway_focus`] leaves, wheat and other swaying plants
/// still move, in voxels. Past this they stay still, so a large map does not
/// animate every plant that is only drawn in the distance.
pub const SWAY_RADIUS: f32 = 256.0;

pub struct Engine {
    pub world: World,
    pub palette: Palette,
    pub camera: Camera,
    pub input: Input,
    pub debris: Debris,
    /// Downward pull applied to debris; games usually pass the same value to `step_body`.
    pub gravity: f32,
    /// Direction towards the sun. Shadows, sky and light colour all follow this.
    pub sun_dir: Vec3,
    /// Direction towards the moon. Takes over casting shadows and beams after sunset.
    pub moon_dir: Vec3,
    /// Time of day in hours, 0..24. Use [`Engine::set_time_of_day`] to update the sun and moon.
    pub time_of_day: f32,
    /// Real seconds for a full 24-hour day. 0 stops the clock.
    pub day_length: f32,
    /// Cloud cover in 0..1; 0 is a clear sky.
    pub clouds: f32,
    /// Brightness multiplier on top of automatic exposure.
    pub exposure: f32,
    /// Amount of sky fill light that reaches surfaces in shadow, 0..1.
    pub ambient: f32,
    /// How hazy the air is: 0 is clear; values above 0 produce sunlit beams through gaps.
    pub haze: f32,
    /// How far the haze reaches: it thins out with distance from the eye and is all
    /// but gone at four times this. A short range with thick haze gives strong beams
    /// nearby without fogging out the distance.
    pub haze_range: f32,
    /// Distance at which the horizon fog starts to fade the world into the sky.
    /// `0` starts it at 60% of the camera's far plane. Set it near `camera.far` to
    /// keep a large farm sharp all the way to the treeline.
    pub fog_start: f32,
    /// Where swaying plants bend around. Games set this to the player each frame,
    /// or to the vehicle while it is being driven. `None` uses the camera.
    pub sway_focus: Option<Vec3>,
    /// Plants farther than this, in voxels, stay still. The wind eases off over
    /// the outer quarter of the radius. See [`SWAY_RADIUS`].
    pub sway_radius: f32,
    /// Whether to draw a small cross at the centre of the screen.
    pub crosshair: bool,
    /// Whether to draw the frames-per-second number in the top-left corner of the screen.
    pub show_fps: bool,
    /// Panels and text drawn over the picture. A game clears and refills it in `update`.
    pub ui: Ui,
    /// Goals the game has declared, the counters behind them, and their panel.
    pub achievements: Achievements,
    fps: f32,
    rendered_chunk_voxels: usize,
    /// Seconds elapsed in `step_effects`, used to drift clouds smoothly.
    pub(crate) elapsed: f32,
    models: HashMap<u32, Model>,
    chunks: Vec<LooseChunk>,
    next_model: u32,
    next_version: u64,
    pub(crate) full_remesh: bool,
    pub(crate) pending_title: Option<String>,
    shown_title: String,
    pub(crate) quit: bool,
}

impl Engine {
    pub fn new(config: &Config) -> Self {
        let time_of_day = 10.0;
        let (sun_dir, moon_dir) = sun_and_moon_dirs(time_of_day);
        Self {
            world: World::new(config.world_chunks),
            palette: Palette::new(),
            camera: Camera::default(),
            input: Input::default(),
            debris: Debris::new(config.debris_cap),
            gravity: -25.0,
            sun_dir,
            moon_dir,
            time_of_day,
            day_length: 0.0,
            clouds: 0.35,
            exposure: 1.0,
            ambient: 0.4,
            haze: 0.0,
            haze_range: 200.0,
            fog_start: 0.0,
            sway_focus: None,
            sway_radius: SWAY_RADIUS,
            crosshair: true,
            show_fps: true,
            ui: Ui::default(),
            achievements: Achievements::default(),
            fps: 0.0,
            rendered_chunk_voxels: 0,
            elapsed: 0.0,
            models: HashMap::new(),
            chunks: Vec::new(),
            next_model: 0,
            next_version: 0,
            full_remesh: false,
            pending_title: None,
            shown_title: String::new(),
            quit: false,
        }
    }

    /// Sets the clock to `hours` (wrapping into 0..24) and updates `sun_dir` and `moon_dir`.
    pub fn set_time_of_day(&mut self, hours: f32) {
        let h = if hours.is_finite() { hours.rem_euclid(24.0) } else { 0.0 };
        self.time_of_day = h;
        let (sun, moon) = sun_and_moon_dirs(h);
        self.sun_dir = sun;
        self.moon_dir = moon;
    }

    /// Adds a model built from `grid`, coloured with the palette as it is now.
    /// It keeps its own copy of the cubes, which can be changed later with `edit_model`.
    pub fn add_model(&mut self, grid: &VoxelGrid) -> ModelId {
        let id = self.next_model;
        self.next_model += 1;
        self.next_version += 1;
        self.models.insert(
            id,
            Model {
                grid: grid.clone(),
                mesh: mesh_grid(grid, &self.palette),
                solid_count: grid.solid_count(),
                version: self.next_version,
                matrix: Transform::default().matrix(grid.size),
                visible: true,
            },
        );
        ModelId(id)
    }

    /// Stands the model upright at a position: see [`Transform`].
    pub fn set_model_transform(&mut self, id: ModelId, transform: Transform) {
        if let Some(m) = self.models.get_mut(&id.0) {
            m.matrix = transform.matrix(m.grid.size);
        }
    }

    /// Places the model freely: `matrix` takes grid coordinates (one unit per cube,
    /// origin at the grid's corner) to world coordinates. Rotation, even scale and
    /// movement only.
    pub fn set_model_matrix(&mut self, id: ModelId, matrix: Mat4) {
        if let Some(m) = self.models.get_mut(&id.0) {
            m.matrix = matrix;
        }
    }

    pub fn model_matrix(&self, id: ModelId) -> Option<Mat4> {
        self.models.get(&id.0).map(|m| m.matrix)
    }

    pub fn model_grid(&self, id: ModelId) -> Option<&VoxelGrid> {
        self.models.get(&id.0).map(|m| &m.grid)
    }

    /// Changes a model's cubes and rebuilds its mesh.
    pub fn edit_model(&mut self, id: ModelId, edit: impl FnOnce(&mut VoxelGrid)) {
        if let Some(m) = self.models.get_mut(&id.0) {
            edit(&mut m.grid);
            m.solid_count = m.grid.solid_count();
            m.mesh = mesh_grid(&m.grid, &self.palette);
            self.next_version += 1;
            m.version = self.next_version;
        }
    }

    pub fn set_model_visible(&mut self, id: ModelId, visible: bool) {
        if let Some(m) = self.models.get_mut(&id.0) {
            m.visible = visible;
        }
    }

    pub fn remove_model(&mut self, id: ModelId) {
        self.models.remove(&id.0);
    }

    /// The first visible model a ray meets, and which of its cubes. Models in `skip`
    /// are passed through (the shooter's own body and gun, say).
    pub fn raycast_models(&self, origin: Vec3, dir: Vec3, max_dist: f32, skip: &[ModelId]) -> Option<ModelHit> {
        let dir = dir.try_normalize()?;
        let mut best: Option<ModelHit> = None;
        for (&id, model) in self.models.iter().filter(|(_, m)| m.visible) {
            if skip.contains(&ModelId(id)) {
                continue;
            }
            // Work in the model's own grid, where the cubes are axis-aligned.
            let to_grid = model.matrix.inverse();
            let local_dir = to_grid.transform_vector3(dir);
            let stretch = local_dir.length(); // grid units per world unit
            if !(stretch > 0.0) || !stretch.is_finite() {
                continue;
            }
            let reach = best.map_or(max_dist, |b| b.distance);
            let hit = raycast_grid(
                |p| model.grid.get(p) != EMPTY,
                model.grid.size,
                to_grid.transform_point3(origin),
                local_dir,
                reach * stretch,
            );
            if let Some(hit) = hit {
                let distance = hit.distance / stretch;
                best = Some(ModelHit {
                    id: ModelId(id),
                    voxel: hit.voxel,
                    normal: hit.normal,
                    distance,
                    point: origin + dir * distance,
                });
            }
        }
        best
    }

    /// Knocks a ball-shaped hole out of a model. `centre` and `radius` are in world units.
    /// Cubes harder than `power` survive. Returns the world position and type of every
    /// cube removed, ready for `Debris::burst_at`.
    pub fn carve_model_sphere(
        &mut self,
        id: ModelId,
        centre: Vec3,
        radius: f32,
        power: u8,
    ) -> Vec<(Vec3, Voxel)> {
        let Some(model) = self.models.get_mut(&id.0) else {
            return Vec::new();
        };
        let to_grid = model.matrix.inverse();
        let stretch = to_grid.transform_vector3(Vec3::X).length();
        let local = to_grid.transform_point3(centre);
        let r = radius * stretch;
        if !local.is_finite() || !(r > 0.0) || !r.is_finite() {
            return Vec::new();
        }
        let lo = (local - r).floor().max(Vec3::ZERO).as_ivec3();
        let hi = (local + r).ceil().min(model.grid.size.as_vec3()).as_ivec3();
        let mut removed = Vec::new();
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let p = IVec3::new(x, y, z);
                    let cube_centre = p.as_vec3() + 0.5;
                    let voxel = model.grid.get(p);
                    if voxel != EMPTY
                        && cube_centre.distance_squared(local) <= r * r
                        && self.palette.breakable(voxel, power)
                    {
                        model.grid.set(p, EMPTY);
                        removed.push((model.matrix.transform_point3(cube_centre), voxel));
                    }
                }
            }
        }
        if removed.is_empty() {
            return removed;
        }
        model.solid_count -= removed.len();
        let remaining = model.solid_count;
        if remaining < MIN_CHUNK_CUBES {
            if let Some(chunk_idx) = self.chunks.iter().position(|c| c.model == id) {
                let chunk = self.chunks.remove(chunk_idx);
                self.burst_chunk(chunk);
                return removed;
            }
        }
        if let Some(model) = self.models.get_mut(&id.0) {
            model.mesh = mesh_grid(&model.grid, &self.palette);
            self.next_version += 1;
            model.version = self.next_version;
        }
        removed
    }

    /// Call after removing cubes from the world, with what was removed. Structure next
    /// to the hole that is no longer connected to the ground breaks off: small bits
    /// become debris, larger parts become chunks that tumble and roll, and are written
    /// back into the world once they come to rest.
    pub fn settle(&mut self, removed: &[(IVec3, Voxel)]) {
        const SIDES: [IVec3; 6] = [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z];
        let seeds: Vec<IVec3> = removed.iter().flat_map(|&(p, _)| SIDES.map(|s| p + s)).collect();
        for part in find_detached(&self.world, &self.palette, &seeds, DETACH_LIMIT) {
            let cubes: Vec<(IVec3, Voxel)> = part.iter().map(|&p| (p, self.world.get(p))).collect();
            for &(p, _) in &cubes {
                self.world.set(p, EMPTY);
            }
            if cubes.len() < MIN_CHUNK_CUBES {
                let middle = cubes.iter().map(|&(p, _)| p.as_vec3() + 0.5).sum::<Vec3>() / cubes.len() as f32;
                self.debris.burst(&cubes, middle - Vec3::Y, 3.0, &self.palette);
                continue;
            }
            let (body, grid) = RigidBody::from_voxels(&cubes);
            let model = self.add_model(&grid);
            self.set_model_matrix(model, body.matrix());
            self.chunks.push(LooseChunk { body, model });
            if self.chunks.len() > MAX_LOOSE_CHUNKS {
                let oldest = self.chunks.remove(0);
                if oldest.body.at_rest() {
                    self.bake_chunk(oldest);
                } else {
                    self.burst_chunk(oldest);
                }
            }
        }
    }

    /// How many broken-off chunks are tumbling right now.
    pub fn loose_chunks(&self) -> usize {
        self.chunks.len()
    }

    /// Advances debris, loose chunks, cloud drift and the day/night clock.
    /// The game loop calls this after every update; tests that run a game without a window
    /// call it themselves.
    pub fn step_effects(&mut self, dt: f32) {
        let toggle = self.input.key_pressed(self.achievements.key);
        self.achievements.step(dt, toggle);
        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt;
            if self.day_length > 0.0 {
                self.set_time_of_day(self.time_of_day + dt * 24.0 / self.day_length);
            }
        }
        self.debris.update(&self.world, self.gravity, dt);
        let mut i = 0;
        while i < self.chunks.len() {
            let chunk = &mut self.chunks[i];
            chunk.body.step(&self.world, self.gravity, dt);
            let (model, matrix) = (chunk.model, chunk.body.matrix());
            let (resting, old, gone) =
                (chunk.body.at_rest(), chunk.body.age > MAX_CHUNK_AGE, chunk.body.pos.y < CHUNK_FLOOR);
            if gone {
                let chunk = self.chunks.remove(i);
                self.remove_model(chunk.model);
            } else if resting {
                let chunk = self.chunks.remove(i);
                self.bake_chunk(chunk);
            } else if old {
                let chunk = self.chunks.remove(i);
                self.burst_chunk(chunk);
            } else {
                self.set_model_matrix(model, matrix);
                i += 1;
            }
        }
    }

    /// Writes a chunk back into the world where it lies and stops simulating it.
    fn bake_chunk(&mut self, chunk: LooseChunk) {
        if let Some(model) = self.models.remove(&chunk.model.0) {
            chunk.body.bake(&model.grid, &mut self.world);
        }
    }

    /// Removes a chunk's model and bursts its solid voxels into debris instead of baking mid-air.
    fn burst_chunk(&mut self, chunk: LooseChunk) {
        let Some(model) = self.models.remove(&chunk.model.0) else {
            return;
        };
        let matrix = chunk.body.matrix();
        let size = model.grid.size;
        let mut cubes = Vec::new();
        for y in 0..size.y {
            for z in 0..size.z {
                for x in 0..size.x {
                    let p = IVec3::new(x, y, z);
                    let voxel = model.grid.get(p);
                    if voxel != EMPTY {
                        cubes.push((matrix.transform_point3(p.as_vec3() + 0.5), voxel));
                    }
                }
            }
        }
        if !cubes.is_empty() {
            self.debris.burst_at(&cubes, chunk.body.pos - Vec3::Y, 3.0, &self.palette);
        }
    }

    pub(crate) fn has_model(&self, id: u32) -> bool {
        self.models.contains_key(&id)
    }

    pub(crate) fn models_for_draw(&self) -> impl Iterator<Item = ModelDraw<'_>> {
        self.models.iter().filter(|(_, m)| m.visible).map(|(&id, m)| ModelDraw {
            id,
            version: m.version,
            mesh: &m.mesh,
            matrix: m.matrix,
        })
    }

    /// Swaps in a whole new world (a new level, a restart) and redraws all of it on the
    /// next frame, instead of a few chunks at a time as for ordinary edits.
    /// Wreckage still falling in the old world and its debris are dropped, not carried over.
    /// Prefer this to assigning `world` directly.
    pub fn replace_world(&mut self, world: World) {
        for chunk in std::mem::take(&mut self.chunks) {
            self.models.remove(&chunk.model.0);
        }
        self.debris.clear();
        self.world = world;
        self.rendered_chunk_voxels = 0;
        self.full_remesh = true;
    }

    /// Whether a whole-world redraw is waiting for the next frame.
    pub fn full_remesh_requested(&self) -> bool {
        self.full_remesh
    }

    pub fn set_title(&mut self, title: &str) {
        if self.shown_title == title {
            return;
        }
        self.shown_title.clear();
        self.shown_title.push_str(title);
        self.pending_title = Some(self.shown_title.clone());
    }

    /// Closes the window after this update.
    pub fn quit(&mut self) {
        self.quit = true;
    }

    /// Frames drawn per second, measured by the window loop over the last half second.
    pub fn fps(&self) -> f32 {
        self.fps
    }

    pub(crate) fn set_fps(&mut self, fps: f32) {
        self.fps = fps;
    }

    /// Total solid voxels in the world plus all visible models.
    pub fn total_solid_voxels(&self) -> usize {
        self.world.solid_count()
            + self.models.values().filter(|m| m.visible).map(|m| m.solid_count).sum::<usize>()
    }

    /// Exposed (rendered) voxels across meshed world chunks plus all visible models.
    pub fn rendered_voxels(&self) -> usize {
        self.rendered_chunk_voxels
            + self.models.values().filter(|m| m.visible).map(|m| m.mesh.rendered_voxels).sum::<usize>()
    }

    pub(crate) fn set_rendered_chunk_voxels(&mut self, count: usize) {
        self.rendered_chunk_voxels = count;
    }

    /// Debris cubes that change every frame, drawn inside the lit HDR scene pass.
    pub(crate) fn debris_mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for p in self.debris.particles() {
            append_box(&mut mesh, p.pos, self.debris.size, p.color);
        }
        mesh
    }

    /// Screen-aligned HUD elements (crosshair and FPS counter), drawn after tone mapping
    /// so they keep their authored colours at any hour.
    pub(crate) fn overlay_mesh(&self, width: u32, height: u32) -> Mesh {
        let mut mesh = Mesh::default();
        if self.crosshair {
            self.append_crosshair(&mut mesh);
        }
        self.append_ui(&mut mesh, width, height);
        if self.show_fps {
            self.append_fps(&mut mesh, width, height);
        }
        self.append_achievements(&mut mesh, width, height);
        mesh
    }

    /// The game's panels and text, one rectangle each. A see-through one carries how
    /// much it lets through in its normal's x, which only the overlay pass reads.
    fn append_ui(&self, mesh: &mut Mesh, width: u32, height: u32) {
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        // One pixel as a fraction of half the view height.
        let pixel = 2.0 / h;
        for q in self.ui.quads(width, height) {
            let centre = (((q.min.0 + q.max.0) * 0.5 - w * 0.5) * pixel, (h * 0.5 - (q.min.1 + q.max.1) * 0.5) * pixel);
            let half = ((q.max.0 - q.min.0) * 0.5 * pixel, (q.max.1 - q.min.1) * 0.5 * pixel);
            let first = mesh.vertices.len();
            self.append_overlay(mesh, centre, half, q.color);
            for v in &mut mesh.vertices[first..] {
                v.normal[0] = 1.0 - q.alpha;
            }
        }
    }

    /// The small things that change every frame, as one mesh in world coordinates:
    /// debris, the crosshair and the FPS number. Terrain and models have meshes of
    /// their own. `width` and `height` are the size of the picture in pixels.
    pub fn dynamic_mesh(&self, width: u32, height: u32) -> Mesh {
        let mut mesh = self.debris_mesh();
        if self.crosshair {
            self.append_crosshair(&mut mesh);
        }
        if self.show_fps {
            self.append_fps(&mut mesh, width, height);
        }
        mesh
    }

    /// A flat rectangle just in front of the camera, for things drawn onto the screen.
    /// `x` and `y` are its centre and `w` and `h` its half size, as fractions of half
    /// the view height: (0, 0) is the centre of the screen and y = 1 its top edge.
    /// The vertices carry a zero normal, which the shader draws unlit and unfogged.
    fn append_overlay(&self, mesh: &mut Mesh, (x, y): (f32, f32), (w, h): (f32, f32), color: [f32; 3]) {
        let cam = &self.camera;
        let forward = cam.forward();
        let right = cam.right();
        let up = right.cross(forward);
        let dist = cam.near * 4.0;
        let unit = dist * (cam.fov_y * 0.5).tan();
        let centre = cam.pos + forward * dist + (right * x + up * y) * unit;
        let first = mesh.vertices.len() as u32;
        for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            mesh.vertices.push(Vertex {
                pos: (centre + (right * (w * sx) + up * (h * sy)) * unit).to_array(),
                normal: [0.0; 3],
                color,
            });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }

    /// The achievement banner and panel, when either is showing.
    fn append_achievements(&self, mesh: &mut Mesh, width: u32, height: u32) {
        let (w, h) = (width.max(1) as f32, height.max(1) as f32);
        let pixel = 2.0 / h;
        for r in self.achievements.overlay_rects(width, height) {
            let centre = ((r.x + r.w * 0.5 - w * 0.5) * pixel, (h * 0.5 - r.y - r.h * 0.5) * pixel);
            self.append_overlay(mesh, centre, (r.w * 0.5 * pixel, r.h * 0.5 * pixel), r.color);
        }
    }

    /// A small white plus sign at the centre of the screen.
    fn append_crosshair(&self, mesh: &mut Mesh) {
        let (long, thin) = (0.022, 0.003);
        for size in [(long, thin), (thin, long)] {
            self.append_overlay(mesh, (0.0, 0.0), size, [1.0; 3]);
        }
    }

    /// The FPS number in pale yellow in the top-left corner, one square per lit cell.
    /// Cells are a whole number of pixels so the digits stay crisp at any window size.
    fn append_fps(&self, mesh: &mut Mesh, width: u32, height: u32) {
        let (width, height) = (width.max(1) as f32, height.max(1) as f32);
        let cell = (height / 180.0).round().max(1.0);
        let margin = cell * 3.0;
        // One pixel as a fraction of half the view height.
        let pixel = 2.0 / height;
        for (col, row) in fps_cells(self.fps) {
            let x = margin + (col as f32 + 0.5) * cell;
            let y = margin + (row as f32 + 0.5) * cell;
            let centre = ((x - width * 0.5) * pixel, (height * 0.5 - y) * pixel);
            let half = cell * 0.5 * pixel;
            self.append_overlay(mesh, centre, (half, half), [1.0, 0.95, 0.55]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> Engine {
        let mut e = Engine::new(&Config::default());
        e.crosshair = false;
        e.show_fps = false;
        e
    }

    fn unit_model() -> VoxelGrid {
        let mut g = VoxelGrid::new(IVec3::new(2, 2, 2));
        g.set(IVec3::ZERO, 1);
        g
    }

    #[test]
    fn ticks_normal_frame() {
        let mut acc = 0.0;
        assert_eq!(ticks_for_frame(&mut acc, TICK + 1e-4), 1);
        assert!(acc < TICK);
    }

    #[test]
    fn ticks_carry_remainder() {
        let mut acc = 0.0;
        assert_eq!(ticks_for_frame(&mut acc, TICK * 0.6), 0);
        assert_eq!(ticks_for_frame(&mut acc, TICK * 0.6), 1);
    }

    #[test]
    fn ticks_capped_after_long_frame() {
        let mut acc = 0.0;
        assert_eq!(ticks_for_frame(&mut acc, 2.0), 5);
        assert!(acc < TICK);
        assert_eq!(ticks_for_frame(&mut acc, f32::NAN), 0);
        assert_eq!(ticks_for_frame(&mut acc, -1.0), 0);
    }

    #[test]
    fn fps_meter_averages_over_half_a_second() {
        let mut meter = FpsMeter::default();
        // Nothing to show until the first half second has been counted.
        for _ in 0..29 {
            assert_eq!(meter.frame(1.0 / 60.0), 0.0);
        }
        for _ in 0..3 {
            meter.frame(1.0 / 60.0);
        }
        assert!((meter.frame(1.0 / 60.0) - 60.0).abs() < 0.5);
        // One slow frame does not move the number; it only counts in the next average.
        assert!((meter.frame(0.1) - 60.0).abs() < 0.5);
        let mut fps = 0.0;
        for _ in 0..40 {
            fps = meter.frame(0.1);
        }
        assert!((fps - 10.0).abs() < 0.1, "fps {fps}");
        // Broken frame times are ignored.
        assert_eq!(meter.frame(f32::NAN), fps);
        assert_eq!(meter.frame(-1.0), fps);
    }

    /// The picture `fps_cells` makes, as text: '#' for a lit cell.
    fn spelled(fps: f32) -> Vec<String> {
        let cells = fps_cells(fps);
        let width = cells.iter().map(|c| c.0 + 1).max().unwrap();
        (0..5).map(|row| (0..width).map(|col| if cells.contains(&(col, row)) { '#' } else { '.' }).collect()).collect()
    }

    #[test]
    fn fps_digits_are_laid_out_left_to_right() {
        assert_eq!(spelled(0.0), ["###", "#.#", "#.#", "#.#", "###"]);
        assert_eq!(spelled(7.0), ["###", "..#", "..#", "..#", "..#"]);
        assert_eq!(spelled(60.0), ["###.###", "#...#.#", "###.#.#", "#.#.#.#", "###.###"]);
        assert_eq!(spelled(144.0), [".#..#.#.#.#", "##..#.#.#.#", ".#..###.###", ".#....#...#", "###...#...#"]);
        // Rounded to the nearest whole number, and never more than three digits.
        assert_eq!(fps_cells(59.6), fps_cells(60.0));
        assert_eq!(fps_cells(1000.0), fps_cells(999.0));
        assert_eq!(fps_cells(1e9), fps_cells(999.0));
        assert_eq!(fps_cells(f32::NAN), fps_cells(0.0));
        assert_eq!(fps_cells(-5.0), fps_cells(0.0));
        // No cell is listed twice.
        let mut cells = fps_cells(888.0);
        let count = cells.len();
        cells.sort();
        cells.dedup();
        assert_eq!((count, cells.len()), (39, 39));
    }

    #[test]
    fn fps_number_sits_in_the_top_left_corner_at_any_shape_of_window() {
        let mut e = engine();
        e.show_fps = true;
        e.set_fps(144.0);
        e.camera.pos = Vec3::new(1.0, 2.0, 3.0);
        e.camera.yaw = 1.0;
        e.camera.pitch = -0.4;
        assert_eq!(e.fps(), 144.0);
        for (w, h) in [(1280, 720), (720, 1280), (2560, 1080), (128, 128)] {
            let m = e.dynamic_mesh(w, h);
            assert_eq!(m.vertices.len(), fps_cells(144.0).len() * 4);
            let view_proj = e.camera.view_proj(w as f32 / h as f32);
            let cell = (h as f32 / 180.0).round().max(1.0);
            let (mut left, mut top) = (f32::MAX, f32::MAX);
            for v in &m.vertices {
                assert_eq!(v.normal, [0.0; 3]);
                let clip = view_proj * Vec3::from(v.pos).extend(1.0);
                assert!(clip.w > e.camera.near);
                // Where the corner lands, in pixels from the top left.
                let x = (clip.x / clip.w * 0.5 + 0.5) * w as f32;
                let y = (0.5 - clip.y / clip.w * 0.5) * h as f32;
                // On the cell grid, three cells in from the corner, 11 cells wide and 5 high.
                assert!((x / cell - (x / cell).round()).abs() < 0.02, "{w}x{h}: x {x}");
                assert!((y / cell - (y / cell).round()).abs() < 0.02, "{w}x{h}: y {y}");
                assert!(x < cell * 14.1 && y < cell * 8.1, "{w}x{h}: {x}, {y}");
                left = left.min(x);
                top = top.min(y);
            }
            assert!((left - cell * 3.0).abs() < 0.05 && (top - cell * 3.0).abs() < 0.05, "{w}x{h}: {left}, {top}");
        }
        e.show_fps = false;
        assert!(e.dynamic_mesh(1280, 720).vertices.is_empty());
    }

    #[test]
    fn tab_opens_the_achievement_panel_only_when_a_game_has_achievements() {
        use crate::achievements::Achievement;
        use crate::input::KeyCode;
        let mut e = engine();
        e.crosshair = false;
        let press_tab = |e: &mut Engine| {
            e.input.on_key(KeyCode::Tab, true);
            e.step_effects(TICK);
            e.input.end_update();
            e.input.on_key(KeyCode::Tab, false);
        };
        press_tab(&mut e);
        assert!(!e.achievements.open && e.overlay_mesh(1280, 720).vertices.is_empty());

        e.achievements.define(Achievement::new("first", "First", "Do it once", "things", 1.0));
        e.step_effects(TICK);
        assert!(e.overlay_mesh(1280, 720).vertices.is_empty(), "drawn while closed");
        press_tab(&mut e);
        let m = e.overlay_mesh(1280, 720);
        assert!(m.vertices.len() > 400, "the panel is missing");
        // Unlit quads in front of the camera, all inside the picture.
        let view_proj = e.camera.view_proj(1280.0 / 720.0);
        for v in &m.vertices {
            assert_eq!(v.normal, [0.0; 3]);
            let clip = view_proj * Vec3::from(v.pos).extend(1.0);
            assert!(clip.x.abs() <= clip.w * 1.0001 && clip.y.abs() <= clip.w * 1.0001);
        }
        // Holding the key does not flicker the panel; a second press closes it.
        e.step_effects(TICK);
        assert!(e.achievements.open);
        press_tab(&mut e);
        assert!(e.overlay_mesh(1280, 720).vertices.is_empty());
        // A banner shows without the panel.
        e.achievements.add("things", 1.0);
        assert!(!e.overlay_mesh(1280, 720).vertices.is_empty());
        assert!(e.achievements.get(crate::achievements::PLAY_SECONDS) > 0.0);
    }

    #[test]
    fn empty_scene_draws_nothing_dynamic() {
        assert!(engine().dynamic_mesh(1280, 720).vertices.is_empty());
    }

    fn drawn(e: &Engine) -> Vec<(u64, usize, Mat4)> {
        e.models_for_draw().map(|m| (m.version, m.mesh.vertices.len(), m.matrix)).collect()
    }

    #[test]
    fn model_is_drawn_at_its_transform() {
        let mut e = engine();
        let id = e.add_model(&unit_model());
        e.set_model_transform(id, Transform { pos: Vec3::new(10.0, 5.0, 10.0), yaw: 0.0, scale: 0.5 });
        let d = drawn(&e);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].1, 24);
        // 2x2x2 grid at scale 0.5, bottom-centre at pos: grid corner (0,0,0) lands at (9.5, 5, 9.5)
        assert!(d[0].2.transform_point3(Vec3::ZERO).distance(Vec3::new(9.5, 5.0, 9.5)) < 1e-5);
        assert!(d[0].2.transform_point3(Vec3::ONE).distance(Vec3::new(10.0, 5.5, 10.0)) < 1e-5);
        // models are no longer part of the per-frame mesh
        assert!(e.dynamic_mesh(1280, 720).vertices.is_empty());
    }

    #[test]
    fn hidden_and_removed_models_are_not_drawn() {
        let mut e = engine();
        let a = e.add_model(&unit_model());
        let b = e.add_model(&unit_model());
        e.set_model_visible(a, false);
        assert_eq!(drawn(&e).len(), 1);
        e.remove_model(b);
        assert!(drawn(&e).is_empty());
        e.remove_model(b); // twice is harmless
        e.set_model_transform(b, Transform::default()); // stale id is ignored
        assert!(e.model_grid(b).is_none());
    }

    #[test]
    fn editing_a_model_rebuilds_its_mesh_and_bumps_its_version() {
        let mut e = engine();
        let id = e.add_model(&unit_model());
        let before = drawn(&e)[0];
        e.edit_model(id, |g| g.set(IVec3::new(1, 1, 1), 1));
        let after = drawn(&e)[0];
        assert!(after.0 > before.0);
        assert_eq!(after.1, 48);
        assert_eq!(e.model_grid(id).unwrap().get(IVec3::new(1, 1, 1)), 1);
    }

    /// A 4x4x4 solid block, each cube half a unit, turned a quarter turn, standing at (20, 0, 20).
    fn turned_block(e: &mut Engine) -> ModelId {
        let mut g = VoxelGrid::new(IVec3::splat(4));
        for i in 0..64 {
            g.set(IVec3::new(i % 4, (i / 4) % 4, i / 16), 1);
        }
        let id = e.add_model(&g);
        e.set_model_transform(
            id,
            Transform { pos: Vec3::new(20.0, 0.0, 20.0), yaw: std::f32::consts::FRAC_PI_2, scale: 0.5 },
        );
        id
    }

    #[test]
    fn ray_hits_the_cube_under_it_on_a_turned_scaled_model() {
        let mut e = engine();
        let id = turned_block(&mut e);
        // The block spans x 19..21, y 0..2, z 19..21. Shoot along +X at height 1.75, z = 19.25.
        let hit = e.raycast_models(Vec3::new(10.0, 1.75, 19.25), Vec3::X * 2.0, 100.0, &[]).unwrap();
        assert_eq!(hit.id, id);
        assert!((hit.distance - 9.0).abs() < 1e-3, "distance {}", hit.distance);
        assert!(hit.point.distance(Vec3::new(19.0, 1.75, 19.25)) < 1e-3);
        // Which grid cube is that? The quarter turn maps grid +Z onto world +X... check through the matrix.
        let centre = e.model_matrix(id).unwrap().transform_point3(hit.voxel.as_vec3() + 0.5);
        assert!(centre.distance(Vec3::new(19.25, 1.75, 19.25)) < 1e-3, "cube centre {centre}");
        // Rays that miss, or stop short, hit nothing.
        assert!(e.raycast_models(Vec3::new(10.0, 5.0, 19.25), Vec3::X, 100.0, &[]).is_none());
        assert!(e.raycast_models(Vec3::new(10.0, 1.75, 19.25), Vec3::X, 8.0, &[]).is_none());
        assert!(e.raycast_models(Vec3::new(10.0, 1.75, 19.25), Vec3::X, 100.0, &[id]).is_none());
        e.set_model_visible(id, false);
        assert!(e.raycast_models(Vec3::new(10.0, 1.75, 19.25), Vec3::X, 100.0, &[]).is_none());
    }

    #[test]
    fn carving_a_model_removes_cubes_and_reports_where_they_were() {
        let mut e = engine();
        let id = turned_block(&mut e);
        let version = drawn(&e)[0].0;
        // A ball of radius 0.6 around the corner cube found above takes that cube and some neighbours.
        let removed = e.carve_model_sphere(id, Vec3::new(19.25, 1.75, 19.25), 0.6, 1);
        assert!(removed.len() >= 4 && removed.len() < 64, "{} removed", removed.len());
        assert!(removed.iter().all(|&(p, v)| v == 1 && p.distance(Vec3::new(19.25, 1.75, 19.25)) <= 0.6));
        assert_eq!(e.model_grid(id).unwrap().solid_count(), 64 - removed.len());
        assert!(drawn(&e)[0].0 > version);
        // The same shot now passes through the hole and hits further in.
        let hit = e.raycast_models(Vec3::new(10.0, 1.75, 19.25), Vec3::X, 100.0, &[]).unwrap();
        assert!(hit.distance > 9.4);
    }

    #[test]
    fn carving_respects_hardness_and_stale_ids() {
        let mut e = engine();
        e.palette.set(1, [0; 3], 3);
        let id = turned_block(&mut e);
        assert!(e.carve_model_sphere(id, Vec3::new(20.0, 1.0, 20.0), 5.0, 2).is_empty());
        e.remove_model(id);
        assert!(e.carve_model_sphere(id, Vec3::new(20.0, 1.0, 20.0), 5.0, 9).is_empty());
    }

    #[test]
    fn debris_is_drawn_as_cubes() {
        let mut e = engine();
        e.debris.spawn(Vec3::ONE, Vec3::ZERO, [1.0, 0.0, 0.0]);
        e.debris.spawn(Vec3::ONE, Vec3::ZERO, [1.0, 0.0, 0.0]);
        let m = e.dynamic_mesh(1280, 720);
        assert_eq!((m.vertices.len(), m.indices.len()), (48, 72));
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
    }

    #[test]
    fn crosshair_sits_in_front_of_camera_and_is_unlit() {
        let mut e = engine();
        e.crosshair = true;
        e.camera.pos = Vec3::new(1.0, 2.0, 3.0);
        e.camera.yaw = 1.0;
        let m = e.dynamic_mesh(1280, 720);
        assert!(!m.vertices.is_empty());
        for v in &m.vertices {
            let to = Vec3::from(v.pos) - e.camera.pos;
            assert!(to.dot(e.camera.forward()) > e.camera.near);
            assert_eq!(v.normal, [0.0; 3]);
        }
    }

    #[test]
    fn replacing_the_world_asks_for_a_full_redraw() {
        let mut e = engine();
        assert!(!e.full_remesh_requested());
        let mut w = World::new(IVec3::new(1, 1, 1));
        w.set(IVec3::ZERO, 7);
        e.replace_world(w);
        assert!(e.full_remesh_requested());
        assert_eq!(e.world.get(IVec3::ZERO), 7);
    }

    const GROUND: Voxel = 1;
    const WOOD: Voxel = 2;

    /// Ground with a 4x4 wooden pillar on it, 20 high.
    fn pillar_engine() -> Engine {
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(2, 2, 2), ..Config::default() });
        e.crosshair = false;
        e.gravity = -60.0;
        e.palette.set_anchor(GROUND, true);
        for z in 0..64 {
            for x in 0..64 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), GROUND);
                }
            }
        }
        for y in 4..24 {
            for z in 30..34 {
                for x in 30..34 {
                    e.world.set(IVec3::new(x, y, z), WOOD);
                }
            }
        }
        e
    }

    fn count(e: &Engine, voxel: Voxel) -> usize {
        let s = e.world.size();
        let mut n = 0;
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    n += (e.world.get(IVec3::new(x, y, z)) == voxel) as usize;
                }
            }
        }
        n
    }

    #[test]
    fn cutting_a_pillars_base_turns_the_rest_into_one_loose_chunk() {
        let mut e = pillar_engine();
        let removed = e.world.carve_box(IVec3::new(30, 4, 30), IVec3::new(33, 5, 33), 1, &e.palette);
        assert_eq!(removed.len(), 32);
        e.settle(&removed);
        assert_eq!(e.loose_chunks(), 1);
        assert_eq!(count(&e, WOOD), 0);
        assert_eq!(count(&e, GROUND), 64 * 64 * 4);
        assert_eq!(e.models_for_draw().count(), 1);
    }

    #[test]
    fn loose_chunks_end_up_back_in_the_world() {
        let mut e = pillar_engine();
        let removed = e.world.carve_box(IVec3::new(30, 4, 30), IVec3::new(33, 5, 33), 1, &e.palette);
        e.settle(&removed);
        for _ in 0..(15 * 60) {
            e.step_effects(TICK);
        }
        assert_eq!(e.loose_chunks(), 0);
        assert_eq!(e.models_for_draw().count(), 0);
        let wood = count(&e, WOOD) as f32;
        assert!((wood - 288.0).abs() < 288.0 * 0.15, "{wood} cubes of wood came back, 288 fell");
    }

    #[test]
    fn crumbs_become_debris_instead_of_chunks() {
        let mut e = pillar_engine();
        // Leave only a 1x1x3 stub hanging at the top.
        e.world.carve_box(IVec3::new(30, 4, 30), IVec3::new(33, 20, 33), 1, &e.palette);
        e.world.carve_box(IVec3::new(31, 21, 30), IVec3::new(33, 23, 33), 1, &e.palette);
        let removed = e.world.carve_box(IVec3::new(30, 21, 31), IVec3::new(30, 23, 33), 1, &e.palette);
        e.settle(&removed);
        assert_eq!(e.loose_chunks(), 0);
        assert_eq!(count(&e, WOOD), 0);
        assert_eq!(e.debris.len(), 3);
    }

    #[test]
    fn a_chunk_that_falls_out_of_the_world_is_dropped() {
        let mut e = pillar_engine();
        // Remove the ground under the pillar all the way down, so it falls into the void... then
        // drop it over the edge instead: move the pillar's cubes outside the ground.
        for z in 0..64 {
            for x in 0..64 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), EMPTY);
                }
            }
        }
        e.settle(&[(IVec3::new(30, 3, 30), GROUND)]);
        assert_eq!(e.loose_chunks(), 1);
        for _ in 0..(5 * 60) {
            e.step_effects(TICK);
        }
        assert_eq!(e.loose_chunks(), 0);
        assert_eq!(count(&e, WOOD), 0);
    }

    #[test]
    fn too_many_chunks_at_once_are_baked_early_rather_than_piling_up() {
        let mut e = pillar_engine();
        for i in 0..40 {
            let x = (i % 8) * 6 + 2;
            let z = (i / 8) * 6 + 2;
            let mut removed = Vec::new();
            for y in 30..38 {
                for dz in 0..2 {
                    for dx in 0..2 {
                        e.world.set(IVec3::new(x + dx, y, z + dz), WOOD);
                    }
                }
            }
            removed.push((IVec3::new(x, 29, z), WOOD));
            e.settle(&removed);
        }
        assert!(e.loose_chunks() <= MAX_LOOSE_CHUNKS);
        assert!(e.loose_chunks() > 0);
    }

    #[test]
    fn set_time_of_day_places_sun_and_moon_and_wraps() {
        let mut e = engine();
        e.set_time_of_day(12.0);
        assert_eq!(e.time_of_day, 12.0);
        assert!(e.sun_dir.y > 0.85, "sun at noon: {}", e.sun_dir);
        assert!(e.moon_dir.y < -0.5, "moon at noon: {}", e.moon_dir);

        e.set_time_of_day(6.0);
        assert!(e.sun_dir.y.abs() < 1e-5, "sun at 6:00: {}", e.sun_dir);

        e.set_time_of_day(18.0);
        assert!(e.sun_dir.y.abs() < 1e-5, "sun at 18:00: {}", e.sun_dir);

        e.set_time_of_day(0.0);
        assert!(e.sun_dir.y < -0.85, "sun at midnight: {}", e.sun_dir);
        assert!(e.moon_dir.y > 0.65, "moon at midnight: {}", e.moon_dir);

        e.set_time_of_day(26.5);
        assert!((e.time_of_day - 2.5).abs() < 1e-5);
        e.set_time_of_day(-1.0);
        assert!((e.time_of_day - 23.0).abs() < 1e-5);
    }

    #[test]
    fn clock_advances_in_step_effects_only_when_day_length_is_positive() {
        let mut e = engine();
        e.set_time_of_day(10.0);
        assert_eq!(e.day_length, 0.0);
        for _ in 0..60 {
            e.step_effects(TICK);
        }
        assert_eq!(e.time_of_day, 10.0);

        e.day_length = 240.0; // 1 hour per 10 seconds
        let sun_before = e.sun_dir;
        for _ in 0..60 {
            e.step_effects(TICK); // 1 second -> +0.1 hours
        }
        assert!((e.time_of_day - 10.1).abs() < 1e-4, "time {}", e.time_of_day);
        assert!(e.sun_dir.distance(sun_before) > 1e-3);

        // Wraps past 24:00 cleanly.
        e.set_time_of_day(23.95);
        for _ in 0..60 {
            e.step_effects(TICK);
        }
        assert!((e.time_of_day - 0.05).abs() < 1e-4, "wrapped {}", e.time_of_day);
    }
}
