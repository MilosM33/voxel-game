//! A simple yaw/pitch camera. +Y is up; with yaw 0 it looks along -Z.

// Right-handed view space; clip-space depth 0..1 with Y up, which is what wgpu expects.
use glam::camera::rh::{proj, view};
use glam::{Mat4, Vec3};

use crate::raycast::raycast;
use crate::world::World;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub pos: Vec3,
    /// Radians around the vertical axis; positive turns left.
    pub yaw: f32,
    /// Radians above the horizon; positive looks up.
    pub pitch: f32,
    /// Vertical field of view in radians.
    pub fov_y: f32,
    pub near: f32,
    /// View distance; fog hides the world before this.
    pub far: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { pos: Vec3::ZERO, yaw: 0.0, pitch: 0.0, fov_y: 60f32.to_radians(), near: 0.1, far: 300.0 }
    }
}

impl Camera {
    const MAX_PITCH: f32 = 1.55;

    /// Unit vector the camera looks along.
    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(-sy * cp, sp, -cy * cp)
    }

    /// `forward()` flattened onto the ground: the direction "W" should walk.
    pub fn flat_forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    /// Unit vector to the camera's right, always level.
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    /// Turns the camera, keeping it from flipping over the top.
    pub fn look(&mut self, d_yaw: f32, d_pitch: f32) {
        self.yaw = (self.yaw + d_yaw) % std::f32::consts::TAU;
        self.pitch = (self.pitch + d_pitch).clamp(-Self::MAX_PITCH, Self::MAX_PITCH);
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        proj::directx::perspective(self.fov_y, aspect.max(0.01), self.near, self.far)
            * view::look_to_mat4(self.pos, self.forward(), Vec3::Y)
    }

    /// Third-person placement: `distance` behind `target` along the view direction,
    /// pulled in so terrain never sits between the camera and the target.
    pub fn follow(&mut self, world: &World, target: Vec3, distance: f32) {
        let back = -self.forward();
        let free = match raycast(world, target, back, distance) {
            Some(hit) => (hit.distance - 0.3).max(0.0),
            None => distance,
        };
        self.pos = target + back * free;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{IVec3, Vec4};

    #[test]
    fn camera_forward_default_is_minus_z() {
        assert!(Camera::default().forward().distance(Vec3::NEG_Z) < 1e-6);
    }

    #[test]
    fn camera_pitch_up_raises_forward_y() {
        let c = Camera { pitch: 0.5, ..Camera::default() };
        assert!(c.forward().y > 0.4);
    }

    #[test]
    fn positive_yaw_turns_left() {
        let c = Camera { yaw: std::f32::consts::FRAC_PI_2, ..Camera::default() };
        assert!(c.forward().distance(Vec3::NEG_X) < 1e-6);
        assert!(c.right().distance(Vec3::NEG_Z) < 1e-6);
    }

    #[test]
    fn look_clamps_pitch() {
        let mut c = Camera::default();
        c.look(0.0, 100.0);
        assert!(c.pitch < std::f32::consts::FRAC_PI_2);
        assert!(c.forward().y < 1.0);
    }

    #[test]
    fn view_proj_puts_point_ahead_inside_clip() {
        let c = Camera { pos: Vec3::new(3.0, 4.0, 5.0), yaw: 0.7, pitch: -0.3, ..Camera::default() };
        let p = c.pos + c.forward() * 10.0;
        let clip = c.view_proj(16.0 / 9.0) * Vec4::new(p.x, p.y, p.z, 1.0);
        assert!(clip.w > 0.0);
        let ndc = clip / clip.w;
        assert!(ndc.x.abs() < 1e-3 && ndc.y.abs() < 1e-3, "{ndc}");
        assert!(ndc.z > 0.0 && ndc.z < 1.0);
    }

    #[test]
    fn follow_shortens_when_blocked() {
        let target = Vec3::new(8.5, 8.5, 8.5);
        let mut open = World::new(IVec3::new(2, 1, 2));
        let mut c = Camera::default(); // looks along -Z, so it sits on the +Z side
        c.follow(&open, target, 8.0);
        assert!((c.pos.distance(target) - 8.0).abs() < 0.01);
        assert!(c.pos.z > target.z);

        for y in 0..16 {
            for x in 0..32 {
                open.set(IVec3::new(x, y, 11), 1);
            }
        }
        c.follow(&open, target, 8.0);
        assert!(c.pos.distance(target) < 2.5);
        assert!(!open.is_solid(c.pos.floor().as_ivec3()));
    }
}
