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

/// Walks the voxel grid along the ray, one voxel boundary at a time.
/// `dir` need not be normalised.
pub fn raycast(world: &World, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<Hit> {
    let dir = dir.try_normalize()?;
    if !origin.is_finite() || max_dist.is_nan() {
        return None;
    }
    // Nothing solid exists outside the world, so there is no point walking further
    // than the world is wide plus the distance needed to reach it.
    let reach = world.size().as_vec3().length() + origin.abs().max_element() + 2.0;
    let max_dist = max_dist.min(reach);

    let mut voxel = origin.floor().as_ivec3();
    if world.is_solid(voxel) {
        return Some(Hit { voxel, normal: IVec3::ZERO, distance: 0.0 });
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
            t_max[a] = (next_boundary - origin[a]) / dir[a];
            t_delta[a] = 1.0 / dir[a].abs();
        }
    }
    loop {
        let a = (0..3).min_by(|&i, &j| t_max[i].total_cmp(&t_max[j])).unwrap();
        let distance = t_max[a];
        if distance > max_dist {
            return None;
        }
        voxel[a] += step[a];
        t_max[a] += t_delta[a];
        if world.is_solid(voxel) {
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
    fn ray_from_outside_enters_world() {
        let w = world_with(IVec3::new(0, 5, 5));
        let h = raycast(&w, Vec3::new(-10.5, 5.5, 5.5), Vec3::X, 100.0).unwrap();
        assert_eq!(h.voxel, IVec3::new(0, 5, 5));
    }
}
