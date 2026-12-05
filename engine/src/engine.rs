//! What a game talks to: the world, camera, input, debris and models.
//! Nothing in here touches the GPU, so games can be tested without a window.

use std::collections::HashMap;

use glam::IVec3;

use crate::camera::Camera;
use crate::debris::{Debris, DEBRIS_SIZE};
use crate::input::Input;
use crate::mesher::{append_box, append_transformed, mesh_grid, Mesh, Vertex};
use crate::model::{Transform, VoxelGrid};
use crate::palette::Palette;
use crate::world::World;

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

/// A game. The engine draws the world, models and debris; a game only changes them.
pub trait Game {
    /// Called once before the window opens: set up the palette, build the world, add models.
    fn init(&mut self, engine: &mut Engine);
    /// Called 60 times a second with `dt == TICK`.
    fn update(&mut self, engine: &mut Engine, dt: f32);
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

/// Handle to a model added with [`Engine::add_model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelId(u32);

struct Model {
    mesh: Mesh,
    size: IVec3,
    transform: Transform,
    visible: bool,
}

pub struct Engine {
    pub world: World,
    pub palette: Palette,
    pub camera: Camera,
    pub input: Input,
    pub debris: Debris,
    /// Sky colour; distant terrain fades into it.
    pub sky: [f32; 3],
    /// Downward pull applied to debris; games usually pass the same value to `step_body`.
    pub gravity: f32,
    /// Whether to draw a small cross at the centre of the screen.
    pub crosshair: bool,
    models: HashMap<u32, Model>,
    next_model: u32,
    pub(crate) full_remesh: bool,
    pub(crate) pending_title: Option<String>,
    pub(crate) quit: bool,
}

impl Engine {
    pub fn new(config: &Config) -> Self {
        Self {
            world: World::new(config.world_chunks),
            palette: Palette::new(),
            camera: Camera::default(),
            input: Input::default(),
            debris: Debris::new(config.debris_cap),
            sky: [0.55, 0.75, 0.95],
            gravity: -25.0,
            crosshair: true,
            models: HashMap::new(),
            next_model: 0,
            full_remesh: false,
            pending_title: None,
            quit: false,
        }
    }

    /// Adds a model built from `grid`, coloured with the palette as it is now.
    pub fn add_model(&mut self, grid: &VoxelGrid) -> ModelId {
        let id = self.next_model;
        self.next_model += 1;
        self.models.insert(
            id,
            Model {
                mesh: mesh_grid(grid, &self.palette),
                size: grid.size,
                transform: Transform::default(),
                visible: true,
            },
        );
        ModelId(id)
    }

    pub fn set_model_transform(&mut self, id: ModelId, transform: Transform) {
        if let Some(m) = self.models.get_mut(&id.0) {
            m.transform = transform;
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

    /// Swaps in a whole new world (a new level, a restart) and redraws all of it on the
    /// next frame, instead of a few chunks at a time as for ordinary edits.
    /// Prefer this to assigning `world` directly.
    pub fn replace_world(&mut self, world: World) {
        self.world = world;
        self.full_remesh = true;
    }

    /// Whether a whole-world redraw is waiting for the next frame.
    pub fn full_remesh_requested(&self) -> bool {
        self.full_remesh
    }

    pub fn set_title(&mut self, title: &str) {
        self.pending_title = Some(title.to_owned());
    }

    /// Closes the window after this update.
    pub fn quit(&mut self) {
        self.quit = true;
    }

    /// Everything that moves, as one mesh in world coordinates: models, debris, crosshair.
    /// Rebuilt every frame; terrain is drawn separately from per-chunk meshes.
    pub fn dynamic_mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for model in self.models.values().filter(|m| m.visible) {
            append_transformed(&mut mesh, &model.mesh, model.transform.matrix(model.size));
        }
        for p in self.debris.particles() {
            append_box(&mut mesh, p.pos, DEBRIS_SIZE, p.color);
        }
        if self.crosshair {
            self.append_crosshair(&mut mesh);
        }
        mesh
    }

    /// A small white plus sign floating just in front of the camera.
    /// Its vertices carry a zero normal, which the shader draws unlit and unfogged.
    fn append_crosshair(&self, mesh: &mut Mesh) {
        let cam = &self.camera;
        let forward = cam.forward();
        let right = cam.right();
        let up = right.cross(forward);
        let dist = cam.near * 4.0;
        let centre = cam.pos + forward * dist;
        // Sizes are fractions of the view height at that distance.
        let unit = dist * (cam.fov_y * 0.5).tan();
        let (long, thin) = (unit * 0.022, unit * 0.003);
        for (w, h) in [(long, thin), (thin, long)] {
            let first = mesh.vertices.len() as u32;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                mesh.vertices.push(Vertex {
                    pos: (centre + right * (w * sx) + up * (h * sy)).to_array(),
                    normal: [0.0; 3],
                    color: [1.0; 3],
                });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn engine() -> Engine {
        let mut e = Engine::new(&Config::default());
        e.crosshair = false;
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
    fn empty_scene_draws_nothing_dynamic() {
        assert!(engine().dynamic_mesh().vertices.is_empty());
    }

    #[test]
    fn model_is_drawn_at_its_transform() {
        let mut e = engine();
        let id = e.add_model(&unit_model());
        e.set_model_transform(id, Transform { pos: Vec3::new(10.0, 5.0, 10.0), yaw: 0.0, scale: 0.5 });
        let m = e.dynamic_mesh();
        assert_eq!(m.vertices.len(), 24);
        // 2x2x2 grid at scale 0.5, bottom-centre at pos: the single voxel spans x 9.5..10, y 5..5.5
        let xs = m.vertices.iter().map(|v| v.pos[0]);
        let ys = m.vertices.iter().map(|v| v.pos[1]);
        assert_eq!(xs.clone().fold(f32::MAX, f32::min), 9.5);
        assert_eq!(xs.fold(f32::MIN, f32::max), 10.0);
        assert_eq!(ys.clone().fold(f32::MAX, f32::min), 5.0);
        assert_eq!(ys.fold(f32::MIN, f32::max), 5.5);
    }

    #[test]
    fn hidden_and_removed_models_are_not_drawn() {
        let mut e = engine();
        let a = e.add_model(&unit_model());
        let b = e.add_model(&unit_model());
        e.set_model_visible(a, false);
        assert_eq!(e.dynamic_mesh().vertices.len(), 24);
        e.remove_model(b);
        assert!(e.dynamic_mesh().vertices.is_empty());
        e.remove_model(b); // twice is harmless
        e.set_model_transform(b, Transform::default()); // stale id is ignored
    }

    #[test]
    fn debris_is_drawn_as_cubes() {
        let mut e = engine();
        e.debris.spawn(Vec3::ONE, Vec3::ZERO, [1.0, 0.0, 0.0]);
        e.debris.spawn(Vec3::ONE, Vec3::ZERO, [1.0, 0.0, 0.0]);
        let m = e.dynamic_mesh();
        assert_eq!((m.vertices.len(), m.indices.len()), (48, 72));
        assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
    }

    #[test]
    fn crosshair_sits_in_front_of_camera_and_is_unlit() {
        let mut e = engine();
        e.crosshair = true;
        e.camera.pos = Vec3::new(1.0, 2.0, 3.0);
        e.camera.yaw = 1.0;
        let m = e.dynamic_mesh();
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
}
