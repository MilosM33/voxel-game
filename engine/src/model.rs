//! Small free-standing voxel grids for characters, pickups and props.

use glam::{IVec3, Mat4, Vec3};

use crate::world::{Voxel, EMPTY};

#[derive(Clone)]
pub struct VoxelGrid {
    pub size: IVec3,
    data: Vec<Voxel>,
}

impl VoxelGrid {
    pub fn new(size: IVec3) -> Self {
        assert!(size.min_element() > 0, "grid size must be positive");
        Self { size, data: vec![EMPTY; (size.x * size.y * size.z) as usize] }
    }

    fn index(&self, p: IVec3) -> Option<usize> {
        if p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size).all() {
            Some((p.x + self.size.x * (p.z + self.size.z * p.y)) as usize)
        } else {
            None
        }
    }

    /// The voxel at `p`; `EMPTY` outside the grid.
    pub fn get(&self, p: IVec3) -> Voxel {
        self.index(p).map_or(EMPTY, |i| self.data[i])
    }

    /// How many cubes are not empty.
    pub fn solid_count(&self) -> usize {
        self.data.iter().filter(|&&v| v != EMPTY).count()
    }

    /// Sets the voxel at `p`; ignored outside the grid.
    pub fn set(&mut self, p: IVec3, v: Voxel) {
        if let Some(i) = self.index(p) {
            self.data[i] = v;
        }
    }
}

/// Where a model stands. `pos` is where the grid's bottom-centre sits,
/// `yaw` turns it around the vertical axis, `scale` is the size of one model voxel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub pos: Vec3,
    pub yaw: f32,
    pub scale: f32,
}

impl Default for Transform {
    fn default() -> Self {
        Self { pos: Vec3::ZERO, yaw: 0.0, scale: 1.0 }
    }
}

impl Transform {
    /// Matrix taking grid coordinates to world coordinates.
    pub fn matrix(&self, grid_size: IVec3) -> Mat4 {
        let centre = Vec3::new(grid_size.x as f32 * 0.5, 0.0, grid_size.z as f32 * 0.5);
        Mat4::from_translation(self.pos)
            * Mat4::from_rotation_y(self.yaw)
            * Mat4::from_scale(Vec3::splat(self.scale))
            * Mat4::from_translation(-centre)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_get_set_and_outside() {
        let mut g = VoxelGrid::new(IVec3::new(2, 3, 4));
        g.set(IVec3::new(1, 2, 3), 7);
        assert_eq!(g.get(IVec3::new(1, 2, 3)), 7);
        assert_eq!(g.get(IVec3::new(2, 0, 0)), EMPTY);
        assert_eq!(g.get(IVec3::new(0, -1, 0)), EMPTY);
        g.set(IVec3::new(9, 9, 9), 1); // ignored, must not panic
    }
}
