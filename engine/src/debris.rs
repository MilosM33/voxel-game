//! Little cubes thrown out of destroyed terrain. Purely for looks: they bounce
//! off the world but nothing collides with them.

use glam::{IVec3, Vec3};

use crate::palette::Palette;
use crate::world::{Voxel, World};

/// Default edge length of one debris cube.
pub const DEBRIS_SIZE: f32 = 0.25;
/// Seconds a piece of debris lives.
pub const DEBRIS_LIFE: f32 = 1.5;
const BOUNCE: f32 = 0.4;

#[derive(Clone, Copy, Debug)]
pub struct Particle {
    pub pos: Vec3,
    pub vel: Vec3,
    pub color: [f32; 3],
    /// Seconds left.
    pub life: f32,
}

pub struct Debris {
    /// Edge length of the cubes when drawn.
    pub size: f32,
    cap: usize,
    particles: Vec<Particle>,
}

/// Repeatable pseudo-random number in 0..1 for a voxel position.
fn hash01(p: IVec3, salt: u32) -> f32 {
    let mut h = (p.x as u32).wrapping_mul(0x8da6_b343)
        ^ (p.y as u32).wrapping_mul(0xd816_3841)
        ^ (p.z as u32).wrapping_mul(0xcb1a_b31f)
        ^ salt.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

impl Debris {
    /// `cap` is the most particles alive at once; the oldest are dropped first.
    pub fn new(cap: usize) -> Self {
        Self { size: DEBRIS_SIZE, cap, particles: Vec::new() }
    }

    fn make_room(&mut self, incoming: usize) {
        let over = (self.particles.len() + incoming).saturating_sub(self.cap);
        self.particles.drain(..over.min(self.particles.len()));
    }

    pub fn spawn(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3]) {
        self.spawn_timed(pos, vel, color, DEBRIS_LIFE);
    }

    /// Like `spawn`, with its own lifetime in seconds (sparks, tracers, dust).
    pub fn spawn_timed(&mut self, pos: Vec3, vel: Vec3, color: [f32; 3], life: f32) {
        if self.cap == 0 {
            return;
        }
        self.make_room(1);
        self.particles.push(Particle { pos, vel, color, life });
    }

    /// Throws one piece per removed voxel away from `origin`, in the voxel's colour.
    /// Feed it what `World::carve_sphere` and friends return.
    pub fn burst(&mut self, removed: &[(IVec3, Voxel)], origin: Vec3, speed: f32, palette: &Palette) {
        let removed = &removed[removed.len().saturating_sub(self.cap)..];
        let at: Vec<(Vec3, Voxel)> = removed.iter().map(|&(p, v)| (p.as_vec3() + 0.5, v)).collect();
        self.burst_at(&at, origin, speed, palette);
    }

    /// The same for pieces given by world position, as `Engine::carve_model_sphere` returns.
    pub fn burst_at(&mut self, removed: &[(Vec3, Voxel)], origin: Vec3, speed: f32, palette: &Palette) {
        let removed = &removed[removed.len().saturating_sub(self.cap)..];
        self.make_room(removed.len());
        for &(centre, voxel) in removed {
            let key = (centre * 4.0).floor().as_ivec3();
            let away = (centre - origin).try_normalize().unwrap_or(Vec3::Y);
            let jitter = Vec3::new(hash01(key, 1), hash01(key, 2), hash01(key, 3)) - 0.5;
            let vel = (away + jitter * 0.6 + Vec3::Y * 0.5) * speed * (0.5 + hash01(key, 4));
            self.particles.push(Particle { pos: centre, vel, color: palette.color(voxel), life: DEBRIS_LIFE });
        }
    }

    pub fn update(&mut self, world: &World, gravity: f32, dt: f32) {
        for p in &mut self.particles {
            p.life -= dt;
            p.vel.y += gravity * dt;
            let next = p.pos + p.vel * dt;
            if world.is_solid(next.floor().as_ivec3()) {
                // Bounce off whatever it was mostly heading into, losing energy.
                let a = p.vel.abs();
                let axis = if a.y >= a.x && a.y >= a.z { 1 } else if a.x >= a.z { 0 } else { 2 };
                p.vel[axis] = -p.vel[axis] * BOUNCE;
                p.vel *= 0.8;
            } else {
                p.pos = next;
            }
        }
        self.particles.retain(|p| p.life > 0.0 && p.pos.is_finite());
    }

    /// Removes every particle at once.
    pub fn clear(&mut self) {
        self.particles.clear();
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    pub fn len(&self) -> usize {
        self.particles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.particles.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor_world() -> World {
        let mut w = World::new(IVec3::new(1, 1, 1));
        for z in 0..16 {
            for x in 0..16 {
                w.set(IVec3::new(x, 0, z), 1);
            }
        }
        w
    }

    #[test]
    fn cap_drops_oldest() {
        let mut d = Debris::new(3);
        for i in 0..5 {
            d.spawn(Vec3::splat(i as f32), Vec3::ZERO, [1.0; 3]);
        }
        let xs: Vec<f32> = d.particles().iter().map(|p| p.pos.x).collect();
        assert_eq!(xs, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn zero_cap_holds_nothing() {
        let mut d = Debris::new(0);
        d.spawn(Vec3::ZERO, Vec3::ZERO, [1.0; 3]);
        d.burst(&[(IVec3::ZERO, 1)], Vec3::ZERO, 5.0, &Palette::new());
        assert_eq!(d.len(), 0);
    }

    #[test]
    fn particles_expire() {
        let w = World::new(IVec3::new(1, 1, 1));
        let mut d = Debris::new(10);
        d.spawn(Vec3::splat(8.0), Vec3::ZERO, [1.0; 3]);
        for _ in 0..90 {
            d.update(&w, 0.0, 1.0 / 60.0);
        }
        assert_eq!(d.len(), 1);
        for _ in 0..6 {
            d.update(&w, 0.0, 1.0 / 60.0);
        }
        assert_eq!(d.len(), 0);
    }

    #[test]
    fn timed_particles_live_as_long_as_asked() {
        let w = World::new(IVec3::new(1, 1, 1));
        let mut d = Debris::new(10);
        d.spawn_timed(Vec3::splat(8.0), Vec3::ZERO, [1.0; 3], 0.05);
        d.update(&w, 0.0, 0.04);
        assert_eq!(d.len(), 1);
        d.update(&w, 0.0, 0.04);
        assert_eq!(d.len(), 0);
        assert_eq!(d.size, 0.25);
    }

    #[test]
    fn bounces_on_solid() {
        let w = floor_world();
        let mut d = Debris::new(10);
        d.spawn(Vec3::new(5.5, 3.0, 5.5), Vec3::ZERO, [1.0; 3]);
        let mut went_up = false;
        for _ in 0..80 {
            d.update(&w, -25.0, 1.0 / 60.0);
            let p = d.particles()[0];
            assert!(p.pos.y >= 1.0);
            went_up |= p.vel.y > 0.0;
        }
        assert!(went_up);
    }

    #[test]
    fn burst_one_per_voxel_and_moves_away() {
        let mut pal = Palette::new();
        pal.set(1, [255, 0, 0], 1);
        let removed: Vec<(IVec3, Voxel)> = (2..6).map(|x| (IVec3::new(x, 0, 0), 1)).collect();
        let mut d = Debris::new(100);
        d.burst(&removed, Vec3::new(0.0, 0.5, 0.5), 8.0, &pal);
        assert_eq!(d.len(), 4);
        assert!(d.particles().iter().all(|p| p.vel.x > 0.0 && p.color == [1.0, 0.0, 0.0]));
    }

    #[test]
    fn burst_at_takes_world_positions() {
        let mut pal = Palette::new();
        pal.set(2, [0, 255, 0], 1);
        let mut d = Debris::new(100);
        d.burst_at(&[(Vec3::new(3.25, 1.0, 0.0), 2), (Vec3::new(4.5, 1.0, 0.0), 2)], Vec3::new(0.0, 1.0, 0.0), 6.0, &pal);
        assert_eq!(d.len(), 2);
        assert_eq!(d.particles()[0].pos, Vec3::new(3.25, 1.0, 0.0));
        assert!(d.particles().iter().all(|p| p.vel.x > 0.0 && p.color == [0.0, 1.0, 0.0]));
    }

    #[test]
    fn burst_respects_cap() {
        let removed: Vec<(IVec3, Voxel)> = (0..100).map(|x| (IVec3::new(x, 0, 0), 1)).collect();
        let mut d = Debris::new(10);
        d.burst(&removed, Vec3::ZERO, 8.0, &Palette::new());
        assert_eq!(d.len(), 10);
    }
}
