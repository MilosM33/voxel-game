//! Finds the first solid voxel along a ray, for digging, aiming and camera checks.

use glam::{IVec3, Vec3};

use crate::world::World;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The solid voxel that was hit.
    pub voxel: IVec3,
    /// The face the ray came in through; `voxel + normal` is the empty voxel in front of it.
    /// Zero when the ray started inside a solid voxel.
    pub normal: IVec3,
    pub distance: f32,
}

/// Finds the first solid voxel of the world along a ray. `dir` need not be normalised.
pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<Hit> {
    raycast_grid(|p| world.is_solid(p), world.size(), origin, dir, max_dist)
}

/// The same for any block of voxels occupying `[0, size)`, such as a model's grid
/// (with the ray given in the grid's own coordinates). `solid` is only asked about
/// voxels inside the block. Walks the grid one voxel boundary at a time.
pub fn raycast_grid(
    solid: impl Fn(IVec3) -> bool,
    size: IVec3,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
) -> Option<Hit> {
    let dir = dir.try_normalize()?;
    if !origin.is_finite() || max_dist.is_nan() {
        return None;
    }
    // Skip ahead to where the ray enters the block, if it starts outside.
    let (mut enter, mut leave) = (0.0f32, f32::INFINITY);
    let mut enter_axis = None;
    for a in 0..3 {
        let (lo, hi) = (0.0, size[a] as f32);
        if dir[a] == 0.0 {
            if origin[a] < lo || origin[a] >= hi {
                return None;
            }
            continue;
        }
        let (t1, t2) = ((lo - origin[a]) / dir[a], (hi - origin[a]) / dir[a]);
        let (near, far) = (t1.min(t2), t1.max(t2));
        if near > enter {
            enter = near;
            enter_axis = Some(a);
        }
        leave = leave.min(far);
    }
    if enter > leave || enter > max_dist {
        return None;
    }
    let inside = |v: IVec3| v.cmpge(IVec3::ZERO).all() && v.cmplt(size).all();
    let start = origin + dir * enter;
    let mut voxel = (start + dir * 1e-4).floor().as_ivec3().clamp(IVec3::ZERO, size - 1);
    if solid(voxel) {
        let mut normal = IVec3::ZERO;
        if let Some(a) = enter_axis {
            normal[a] = -(dir[a].signum() as i32);
        }
        return Some(Hit { voxel, normal, distance: enter });
    }
    let step = dir.signum().as_ivec3();
    let mut t_max = [0.0f32; 3];
    let mut t_delta = [0.0f32; 3];
    for a in 0..3 {
        if dir[a] == 0.0 {
            t_max[a] = f32::INFINITY;
            t_delta[a] = f32::INFINITY;
        } else {
            let next_boundary = voxel[a] as f32 + if dir[a] > 0.0 { 1.0 } else { 0.0 };
            t_max[a] = enter + (next_boundary - start[a]) / dir[a];
            t_delta[a] = 1.0 / dir[a].abs();
        }
    }
    loop {
        let a = (0..3).min_by(|&i, &j| t_max[i].total_cmp(&t_max[j])).unwrap();
        let distance = t_max[a];
        voxel[a] += step[a];
        if distance > max_dist || !inside(voxel) {
            return None;
        }
        t_max[a] += t_delta[a];
        if solid(voxel) {
            let mut normal = IVec3::ZERO;
            normal[a] = -step[a];
            return Some(Hit { voxel, normal, distance });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_with(p: IVec3) -> World {
        let mut w = World::new(IVec3::new(1, 1, 1));
        w.set(p, 1);
        w
    }

    #[test]
    fn hits_first_voxel_along_axis() {
        let w = world_with(IVec3::new(5, 0, 0));
        let h = raycast(&w, Vec3::splat(0.5), Vec3::X * 3.0, 100.0).unwrap();
        assert_eq!(h.voxel, IVec3::new(5, 0, 0));
        assert_eq!(h.normal, IVec3::NEG_X);
        assert!((h.distance - 4.5).abs() < 1e-4);
    }

    #[test]
    fn misses_beyond_max_dist() {
        let w = world_with(IVec3::new(5, 0, 0));
        assert!(raycast(&w, Vec3::splat(0.5), Vec3::X, 3.0).is_none());
    }

    #[test]
    fn diagonal_ray_reports_entered_face() {
        let w = world_with(IVec3::new(3, 3, 0));
        let h = raycast(&w, Vec3::new(0.2, 0.5, 0.5), Vec3::new(1.0, 1.0, 0.0), 100.0).unwrap();
        assert_eq!(h.voxel, IVec3::new(3, 3, 0));
        assert_eq!(h.normal, IVec3::NEG_X);
    }

    #[test]
    fn start_inside_solid() {
        let w = world_with(IVec3::new(5, 0, 0));
        let h = raycast(&w, Vec3::new(5.5, 0.5, 0.5), Vec3::X, 10.0).unwrap();
        assert_eq!((h.distance, h.normal), (0.0, IVec3::ZERO));
    }

    #[test]
    fn zero_direction_is_none() {
        let w = world_with(IVec3::new(0, 0, 0));
        assert!(raycast(&w, Vec3::new(5.5, 0.5, 0.5), Vec3::ZERO, 10.0).is_none());
        assert!(raycast(&w, Vec3::splat(f32::NAN), Vec3::X, 10.0).is_none());
    }

    #[test]
    fn ray_leaving_world_is_none() {
        let w = world_with(IVec3::new(5, 0, 0));
        assert!(raycast(&w, Vec3::splat(0.5), Vec3::NEG_X, f32::INFINITY).is_none());
    }

    #[test]
    fn grid_ray_from_far_outside_hits_the_near_face() {
        let solid = |p: IVec3| p == IVec3::new(2, 1, 3);
        let size = IVec3::new(4, 4, 4);
        let h = raycast_grid(solid, size, Vec3::new(2.5, 1.5, -20.0), Vec3::Z, 100.0).unwrap();
        assert_eq!((h.voxel, h.normal), (IVec3::new(2, 1, 3), IVec3::NEG_Z));
        assert!((h.distance - 23.0).abs() < 1e-3);
        // a voxel on the surface of the grid, hit from outside, reports the face it was entered by
        let edge = |p: IVec3| p == IVec3::new(3, 0, 0);
        let h = raycast_grid(edge, size, Vec3::new(9.5, 0.5, 0.5), Vec3::NEG_X, 100.0).unwrap();
        assert_eq!((h.voxel, h.normal), (IVec3::new(3, 0, 0), IVec3::X));
        assert!((h.distance - 5.5).abs() < 1e-3);
    }

    #[test]
    fn grid_ray_that_misses_the_box_is_none() {
        let size = IVec3::new(4, 4, 4);
        assert!(raycast_grid(|_| true, size, Vec3::new(10.0, 10.0, -5.0), Vec3::Z, 100.0).is_none());
        assert!(raycast_grid(|_| true, size, Vec3::new(2.0, 2.0, -5.0), Vec3::NEG_Z, 100.0).is_none());
        assert!(raycast_grid(|_| true, size, Vec3::new(2.0, 2.0, -5.0), Vec3::Z, 3.0).is_none());
    }

    #[test]
    fn ray_from_outside_enters_world() {
        let w = world_with(IVec3::new(0, 5, 5));
        let h = raycast(&w, Vec3::new(-10.5, 5.5, 5.5), Vec3::X, 100.0).unwrap();
        assert_eq!(h.voxel, IVec3::new(0, 5, 5));
    }
}
