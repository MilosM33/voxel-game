//! Loose chunks of the world as rigid bodies: they fall, hit the ground, tip over and
//! roll, and can be written back into the world once they lie still.
//!
//! A chunk collides with the world only, at a limited set of points on its surface.

use std::collections::HashMap;

use glam::{IVec3, Mat3, Mat4, Quat, Vec3};

use crate::model::VoxelGrid;
use crate::world::{Voxel, World, EMPTY};

/// Most surface points tested against the world per body.
const MAX_CONTACT_POINTS: usize = 256;
/// Furthest any point of a body moves in one sub-step, in cubes.
const MAX_SUBSTEP_TRAVEL: f32 = 0.5;
const MAX_SUBSTEPS: usize = 8;
/// How much speed survives a hard bounce.
const RESTITUTION: f32 = 0.15;
/// Impacts slower than this do not bounce at all, so bodies can settle.
const BOUNCE_SPEED: f32 = 4.0;
const FRICTION: f32 = 0.6;
/// Below these a body touching the world counts as lying still.
const STILL_SPEED: f32 = 1.5;
const STILL_SPIN: f32 = 0.6;
/// Seconds of lying still before a body is at rest.
const REST_TIME: f32 = 0.5;
const MAX_SPEED: f32 = 200.0;
const MAX_SPIN: f32 = 20.0;

pub struct RigidBody {
    /// Centre of mass, in the world.
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    /// Turning speed around each world axis, radians per second.
    pub spin: Vec3,
    /// Seconds since it broke loose.
    pub age: f32,
    /// Centre of mass in the body's own grid coordinates.
    centre: Vec3,
    mass: f32,
    /// Resistance to turning, inverted, in the body's own axes.
    inv_inertia: Mat3,
    /// Surface points tested against the world, relative to the centre of mass.
    points: Vec<Vec3>,
    /// Distance from the centre of mass to the furthest point.
    radius: f32,
    still_for: f32,
}

impl RigidBody {
    /// Builds a body from world cubes (position and type), standing exactly where they were.
    /// Returns the body and its cubes as a grid, for drawing and for `bake`.
    pub fn from_voxels(cubes: &[(IVec3, Voxel)]) -> (RigidBody, VoxelGrid) {
        assert!(!cubes.is_empty(), "a body needs at least one cube");
        let min = cubes.iter().fold(IVec3::MAX, |m, &(p, _)| m.min(p));
        let max = cubes.iter().fold(IVec3::MIN, |m, &(p, _)| m.max(p));
        let mut grid = VoxelGrid::new(max - min + 1);
        let mut sum = Vec3::ZERO;
        for &(p, v) in cubes {
            grid.set(p - min, v);
            sum += (p - min).as_vec3() + 0.5;
        }
        let mass = cubes.len() as f32;
        let centre = sum / mass;

        // Each cube is a unit mass: its own turning resistance plus that of its offset.
        let mut inertia = Mat3::ZERO;
        for &(p, _) in cubes {
            let r = (p - min).as_vec3() + 0.5 - centre;
            let d = r.length_squared() + 1.0 / 6.0;
            inertia += Mat3::from_cols(
                Vec3::new(d - r.x * r.x, -r.x * r.y, -r.x * r.z),
                Vec3::new(-r.y * r.x, d - r.y * r.y, -r.y * r.z),
                Vec3::new(-r.z * r.x, -r.z * r.y, d - r.z * r.z),
            );
        }

        let points: Vec<Vec3> = surface_corners(&grid).into_iter().map(|c| c.as_vec3() - centre).collect();
        let radius = points.iter().fold(0.0f32, |r, p| r.max(p.length()));
        let body = RigidBody {
            pos: min.as_vec3() + centre,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            spin: Vec3::ZERO,
            age: 0.0,
            centre,
            mass,
            inv_inertia: inertia.inverse(),
            points,
            radius,
            still_for: 0.0,
        };
        (body, grid)
    }

    pub fn mass(&self) -> f32 {
        self.mass
    }

    /// Takes the body's grid coordinates to world coordinates.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos) * Mat4::from_translation(-self.centre)
    }

    /// The surface points tested against the world, where they are now.
    pub fn contact_points(&self) -> impl Iterator<Item = Vec3> + '_ {
        self.points.iter().map(|&p| self.pos + self.rot * p)
    }

    /// Whether the body has lain still long enough to stop simulating it.
    pub fn at_rest(&self) -> bool {
        self.still_for >= REST_TIME
    }

    /// Advances the body by `dt` seconds. Returns whether it touched the world.
    pub fn step(&mut self, world: &World, gravity: f32, dt: f32) -> bool {
        if !(dt > 0.0) || !self.pos.is_finite() {
            return false;
        }
        self.age += dt;
        let fastest = self.vel.length() + self.spin.length() * self.radius + gravity.abs() * dt;
        let substeps = ((fastest * dt / MAX_SUBSTEP_TRAVEL).ceil() as usize).clamp(1, MAX_SUBSTEPS);
        let h = dt / substeps as f32;
        let mut touched = false;
        for _ in 0..substeps {
            touched |= self.substep(world, gravity, h);
        }
        if touched {
            // Rubbing against the ground wears motion away; this is what ends a roll.
            self.vel *= 1.0 - (0.8 * dt).min(1.0);
            self.spin *= 1.0 - (2.0 * dt).min(1.0);
        }
        self.vel = self.vel.clamp_length_max(MAX_SPEED);
        self.spin = self.spin.clamp_length_max(MAX_SPIN);
        if touched && self.vel.length() < STILL_SPEED && self.spin.length() < STILL_SPIN {
            self.still_for += dt;
        } else {
            self.still_for = 0.0;
        }
        touched
    }

    fn substep(&mut self, world: &World, gravity: f32, h: f32) -> bool {
        self.vel.y += gravity * h;
        self.pos += self.vel * h;
        self.rot = (Quat::from_scaled_axis(self.spin * h) * self.rot).normalize();

        // Points now inside solid cubes: (offset from centre of mass, way out, depth).
        let mut contacts: Vec<(Vec3, Vec3, f32)> = Vec::new();
        for &local in &self.points {
            let r = self.rot * local;
            let p = self.pos + r;
            let cell = p.floor().as_ivec3();
            if !world.is_solid(cell) {
                continue;
            }
            // The way out is through the nearest face that has air behind it.
            let inside = p - cell.as_vec3();
            let mut best: Option<(Vec3, f32)> = None;
            for (axis, dir) in [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)] {
                let mut side = IVec3::ZERO;
                side[axis] = dir;
                if world.is_solid(cell + side) {
                    continue;
                }
                let depth = if dir > 0 { 1.0 - inside[axis] } else { inside[axis] };
                if best.map_or(true, |(_, d)| depth < d) {
                    best = Some((side.as_vec3(), depth));
                }
            }
            // Buried with no air next to it: head up.
            let (normal, depth) = best.unwrap_or((Vec3::Y, 1.0));
            contacts.push((r, normal, depth));
        }
        if contacts.is_empty() {
            return false;
        }

        let turn = Mat3::from_quat(self.rot);
        let inv_inertia = turn * self.inv_inertia * turn.transpose();
        let inv_mass = 1.0 / self.mass;
        for _ in 0..4 {
            for &(r, n, _) in &contacts {
                let point_vel = self.vel + self.spin.cross(r);
                let approach = point_vel.dot(n);
                if approach >= 0.0 {
                    continue;
                }
                // Stop (or bounce) the point along the way out.
                let bounce = if approach < -BOUNCE_SPEED { RESTITUTION } else { 0.0 };
                let resist = inv_mass + (inv_inertia * r.cross(n)).cross(r).dot(n);
                let push = -(1.0 + bounce) * approach / resist;
                self.apply_impulse(inv_inertia, r, n * push);

                // Friction: slow the point's sideways slide, no harder than the grip allows.
                let point_vel = self.vel + self.spin.cross(r);
                let slide = point_vel - n * point_vel.dot(n);
                if let Some(along) = slide.try_normalize() {
                    let resist = inv_mass + (inv_inertia * r.cross(along)).cross(r).dot(along);
                    let grip = (slide.length() / resist).min(FRICTION * push);
                    self.apply_impulse(inv_inertia, r, -along * grip);
                }
            }
        }
        // Lift the body most of the way out of the deepest overlap.
        let &(_, normal, depth) =
            contacts.iter().max_by(|a, b| a.2.total_cmp(&b.2)).expect("contacts is not empty");
        self.pos += normal * depth * 0.6;
        true
    }

    fn apply_impulse(&mut self, inv_inertia: Mat3, r: Vec3, impulse: Vec3) {
        self.vel += impulse / self.mass;
        self.spin += inv_inertia * r.cross(impulse);
    }

    /// Writes the body's cubes (`grid`, as returned by `from_voxels` or since edited)
    /// into the empty cells of the world it currently covers. Returns how many were set.
    pub fn bake(&self, grid: &VoxelGrid, world: &mut World) -> usize {
        let to_world = self.matrix();
        let to_grid = to_world.inverse();
        // The world-space box around the turned grid.
        let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
        for i in 0..8 {
            let corner = IVec3::new(i & 1, (i >> 1) & 1, i >> 2) * grid.size;
            let p = to_world.transform_point3(corner.as_vec3());
            lo = lo.min(p);
            hi = hi.max(p);
        }
        if !lo.is_finite() || !hi.is_finite() {
            return 0;
        }
        let lo = lo.floor().as_ivec3().max(IVec3::ZERO);
        let hi = hi.ceil().as_ivec3().min(world.size());
        let mut written = 0;
        for y in lo.y..hi.y {
            for z in lo.z..hi.z {
                for x in lo.x..hi.x {
                    let cell = IVec3::new(x, y, z);
                    let voxel = grid.get(to_grid.transform_point3(cell.as_vec3() + 0.5).floor().as_ivec3());
                    if voxel != EMPTY && world.get(cell) == EMPTY {
                        world.set(cell, voxel);
                        written += 1;
                    }
                }
            }
        }
        written
    }
}

/// Corner points of the grid's cubes that lie on its surface, sharpest first, thinned
/// out to at most `MAX_CONTACT_POINTS`. The outermost corners are always kept.
fn surface_corners(grid: &VoxelGrid) -> Vec<IVec3> {
    // For every cube corner, how many of the 8 cubes around it are solid.
    let mut around: HashMap<IVec3, u8> = HashMap::new();
    for y in 0..grid.size.y {
        for z in 0..grid.size.z {
            for x in 0..grid.size.x {
                let p = IVec3::new(x, y, z);
                if grid.get(p) == EMPTY {
                    continue;
                }
                for i in 0..8 {
                    *around.entry(p + IVec3::new(i & 1, (i >> 1) & 1, i >> 2)).or_insert(0) += 1;
                }
            }
        }
    }
    let mut corners: Vec<(u8, IVec3)> =
        around.into_iter().filter(|&(_, n)| n < 8).map(|(p, n)| (n, p)).collect();
    // A stable order, so the same chunk always behaves the same way.
    corners.sort_by_key(|&(n, p)| (n, p.y, p.z, p.x));
    if corners.len() <= MAX_CONTACT_POINTS {
        return corners.into_iter().map(|(_, p)| p).collect();
    }
    // Keep the corner furthest out in each of the 8 diagonal directions...
    let mut kept: Vec<IVec3> = Vec::new();
    for i in 0..8 {
        let dir = IVec3::new(i & 1, (i >> 1) & 1, i >> 2) * 2 - 1;
        let far = corners.iter().map(|&(_, p)| p).max_by_key(|p| p.dot(dir)).expect("corners is not empty");
        if !kept.contains(&far) {
            kept.push(far);
        }
    }
    // ...and an even spread of the rest, sharp corners first.
    let room = MAX_CONTACT_POINTS - kept.len();
    let stride = corners.len() as f32 / room as f32;
    for i in 0..room {
        let p = corners[(i as f32 * stride) as usize].1;
        if !kept.contains(&p) {
            kept.push(p);
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 60.0;
    const G: f32 = -60.0;

    /// Solid up to y = 3.
    fn floor_world() -> World {
        let mut w = World::new(IVec3::new(2, 1, 2));
        for z in 0..64 {
            for x in 0..64 {
                for y in 0..4 {
                    w.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        w
    }

    fn block(min: IVec3, size: IVec3) -> Vec<(IVec3, Voxel)> {
        let mut cubes = Vec::new();
        for y in 0..size.y {
            for z in 0..size.z {
                for x in 0..size.x {
                    cubes.push((min + IVec3::new(x, y, z), 2));
                }
            }
        }
        cubes
    }

    fn lowest_point(body: &RigidBody) -> f32 {
        body.contact_points().map(|p| p.y).fold(f32::MAX, f32::min)
    }

    #[test]
    fn built_from_cubes_it_sits_exactly_where_they_were() {
        let (body, grid) = RigidBody::from_voxels(&block(IVec3::new(10, 20, 30), IVec3::new(2, 3, 4)));
        assert_eq!(grid.size, IVec3::new(2, 3, 4));
        assert_eq!(grid.solid_count(), 24);
        assert!(body.pos.distance(Vec3::new(11.0, 21.5, 32.0)) < 1e-5);
        // grid corner (0,0,0) maps back to the block's corner
        assert!(body.matrix().transform_point3(Vec3::ZERO).distance(Vec3::new(10.0, 20.0, 30.0)) < 1e-5);
        assert_eq!(body.mass(), 24.0);
    }

    #[test]
    fn dropped_block_lands_without_sinking_in_and_comes_to_rest() {
        let w = floor_world();
        let (mut body, _) = RigidBody::from_voxels(&block(IVec3::new(30, 20, 30), IVec3::splat(4)));
        body.spin = Vec3::new(1.0, 0.3, 0.5);
        let mut rested = false;
        for _ in 0..600 {
            body.step(&w, G, DT);
            assert!(lowest_point(&body) > 4.0 - 0.6, "sank to {}", lowest_point(&body));
            rested |= body.at_rest();
        }
        assert!(rested, "still moving: vel {} spin {}", body.vel, body.spin);
        assert!(body.pos.y < 8.0);
    }

    #[test]
    fn baking_writes_the_block_back_into_the_world() {
        let mut w = floor_world();
        let (mut body, grid) = RigidBody::from_voxels(&block(IVec3::new(30, 20, 30), IVec3::splat(4)));
        body.spin = Vec3::new(1.0, 0.3, 0.5);
        for _ in 0..600 {
            body.step(&w, G, DT);
        }
        let written = body.bake(&grid, &mut w);
        assert!((54..=74).contains(&written), "{written} cubes written for 64");
        let s = w.size();
        let mut found = 0;
        for y in 4..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    found += (w.get(IVec3::new(x, y, z)) == 2) as usize;
                }
            }
        }
        assert_eq!(found, written);
    }

    #[test]
    fn pushed_pillar_falls_over() {
        let w = floor_world();
        let (mut body, _) = RigidBody::from_voxels(&block(IVec3::new(30, 4, 30), IVec3::new(2, 20, 2)));
        body.pos.y += 0.05;
        body.spin = Vec3::new(0.0, 0.0, 0.8);
        for _ in 0..600 {
            body.step(&w, G, DT);
        }
        let long_axis = body.rot * Vec3::Y;
        assert!(long_axis.y.abs() < 0.5, "still upright: {long_axis}");
        assert!(lowest_point(&body) > 4.0 - 0.6);
    }

    #[test]
    fn stays_sane_on_a_staircase() {
        let mut w = floor_world();
        for step in 0..8 {
            for z in 0..64 {
                for x in (step * 4)..64 {
                    w.set(IVec3::new(x, 4 + step, z), 1);
                }
            }
        }
        let (mut body, _) = RigidBody::from_voxels(&block(IVec3::new(40, 25, 30), IVec3::new(5, 3, 2)));
        body.spin = Vec3::new(3.0, 1.0, -2.0);
        body.vel = Vec3::new(-20.0, 0.0, 0.0);
        for _ in 0..600 {
            body.step(&w, G, DT);
            assert!(body.pos.is_finite() && body.vel.length() < 250.0 && body.spin.length() < 25.0);
            assert!(body.pos.y > 3.0, "fell through the floor: {}", body.pos);
        }
    }

    #[test]
    fn falls_freely_outside_the_world() {
        let w = floor_world();
        let (mut body, _) = RigidBody::from_voxels(&block(IVec3::new(-50, 20, -50), IVec3::splat(3)));
        for _ in 0..300 {
            assert!(!body.step(&w, G, DT));
        }
        assert!(body.pos.y < -64.0 && !body.at_rest());
    }

    #[test]
    fn big_bodies_keep_a_bounded_number_of_contact_points() {
        let (body, _) = RigidBody::from_voxels(&block(IVec3::ZERO, IVec3::new(30, 10, 30)));
        let n = body.contact_points().count();
        assert!(n <= 256 && n >= 64, "{n} points");
        // the eight outer corners are always among them
        let has = |c: Vec3| body.contact_points().any(|p| p.distance(c) < 1e-4);
        assert!(has(Vec3::ZERO) && has(Vec3::new(30.0, 10.0, 30.0)) && has(Vec3::new(30.0, 0.0, 0.0)));
    }
}
