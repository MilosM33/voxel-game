//! Box-versus-voxel collision: enough for characters, bombs and crates.

use glam::{IVec3, Vec3};

use crate::world::World;

/// Gap kept between a body and the voxel face it rests against.
const SKIN: f32 = 1e-3;
/// Longest move made in one go; shorter than a voxel so nothing is skipped over.
const MAX_SUBSTEP: f32 = 0.4;
/// Total distance a body may travel per axis in one step; guards against absurd frame times.
const MAX_TRAVEL: f32 = 64.0;

/// An upright box that moves and collides. `pos` is its centre, `half` its half-size.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pos: Vec3,
    pub half: Vec3,
    pub vel: Vec3,
    pub on_ground: bool,
    /// Height of ledge the body walks up without jumping; 0 for none.
    pub step_height: f32,
}

impl Body {
    pub fn new(pos: Vec3, half: Vec3) -> Self {
        Self { pos, half, vel: Vec3::ZERO, on_ground: false, step_height: 0.0 }
    }
}

/// Whether a box at `pos` would intersect any solid voxel. Touching faces do not count.
pub fn overlaps_solid(world: &World, pos: Vec3, half: Vec3) -> bool {
    if !pos.is_finite() {
        return false;
    }
    let size = world.size();
    let lo = (pos - half).floor().as_ivec3().max(IVec3::ZERO);
    let hi = ((pos + half).ceil().as_ivec3() - IVec3::ONE).min(size - IVec3::ONE);
    for y in lo.y..=hi.y {
        for z in lo.z..=hi.z {
            for x in lo.x..=hi.x {
                if world.is_solid(IVec3::new(x, y, z)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Moves a body along one axis until done or blocked. Returns whether it was blocked.
fn move_axis(world: &World, body: &mut Body, axis: usize, travel: f32) -> bool {
    let mut remaining = travel;
    while remaining != 0.0 {
        let step = remaining.clamp(-MAX_SUBSTEP, MAX_SUBSTEP);
        remaining -= step;
        let mut next = body.pos;
        next[axis] += step;
        if !overlaps_solid(world, next, body.half) {
            body.pos = next;
            continue;
        }
        // Blocked: rest against the face of the voxel the leading side ran into.
        body.pos[axis] = if step > 0.0 {
            (next[axis] + body.half[axis]).floor() - body.half[axis] - SKIN
        } else {
            (next[axis] - body.half[axis]).floor() + 1.0 + body.half[axis] + SKIN
        };
        return true;
    }
    false
}

/// Advances a body by `dt` seconds under `gravity` (negative pulls down).
/// Moves one axis at a time and stops dead against solid voxels, except that a
/// body standing on the ground climbs ledges no higher than its `step_height`.
pub fn step_body(world: &World, body: &mut Body, gravity: f32, dt: f32) {
    if !(dt > 0.0) || !body.pos.is_finite() || !body.vel.is_finite() {
        return;
    }
    // Buried (terrain was filled in around it, or a bad spawn): float up until free.
    if overlaps_solid(world, body.pos, body.half) {
        body.pos.y += 0.1;
        body.vel = Vec3::ZERO;
        body.on_ground = true;
        return;
    }
    let was_on_ground = body.on_ground;
    body.vel.y += gravity * dt;
    body.on_ground = false;
    let travel = (body.vel * dt).clamp(Vec3::splat(-MAX_TRAVEL), Vec3::splat(MAX_TRAVEL));
    for axis in [0, 2] {
        let start = body.pos;
        if !move_axis(world, body, axis, travel[axis]) {
            continue;
        }
        // Blocked. Try the same move from one step higher, then settle back down.
        if was_on_ground && body.step_height > 0.0 {
            let mut raised = *body;
            raised.pos = start + Vec3::Y * body.step_height;
            if !overlaps_solid(world, raised.pos, raised.half) {
                let blocked_again = move_axis(world, &mut raised, axis, travel[axis]);
                let gained = (raised.pos[axis] - body.pos[axis]) * travel[axis].signum();
                if gained > SKIN * 2.0 {
                    move_axis(world, &mut raised, 1, -body.step_height);
                    body.pos = raised.pos;
                    if blocked_again {
                        body.vel[axis] = 0.0;
                    }
                    continue;
                }
            }
        }
        body.vel[axis] = 0.0;
    }
    if move_axis(world, body, 1, travel.y) {
        if travel.y < 0.0 {
            body.on_ground = true;
        }
        body.vel.y = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: Vec3 = Vec3::new(0.3, 0.9, 0.3);
    const DT: f32 = 1.0 / 60.0;

    fn floor_world() -> World {
        let mut w = World::new(IVec3::new(2, 2, 2));
        for z in 0..32 {
            for x in 0..32 {
                w.set(IVec3::new(x, 0, z), 1);
            }
        }
        w
    }

    fn landed(w: &World) -> Body {
        let mut b = Body::new(Vec3::new(5.5, 5.0, 5.5), HALF);
        for _ in 0..300 {
            step_body(w, &mut b, -30.0, DT);
        }
        b
    }

    #[test]
    fn falls_and_lands() {
        let b = landed(&floor_world());
        assert!(b.on_ground);
        assert!((b.pos.y - 1.9).abs() < 0.01, "y = {}", b.pos.y);
        assert_eq!(b.vel.y, 0.0);
    }

    #[test]
    fn walks_into_wall_and_stops() {
        let mut w = floor_world();
        for z in 0..32 {
            for y in 1..5 {
                w.set(IVec3::new(10, y, z), 1);
            }
        }
        let mut b = landed(&w);
        for _ in 0..300 {
            b.vel.x = 5.0;
            step_body(&w, &mut b, -30.0, DT);
        }
        assert!(b.pos.x <= 9.701 && b.pos.x > 9.6, "x = {}", b.pos.x);
        assert_eq!(b.vel.x, 0.0);
    }

    #[test]
    fn fast_fall_does_not_tunnel() {
        let w = floor_world();
        let mut b = Body::new(Vec3::new(5.5, 5.0, 5.5), HALF);
        b.vel.y = -500.0;
        step_body(&w, &mut b, -30.0, DT);
        assert!(b.pos.y >= 1.899, "y = {}", b.pos.y);
    }

    #[test]
    fn long_step_does_not_tunnel() {
        let w = floor_world();
        let mut b = Body::new(Vec3::new(5.5, 5.0, 5.5), HALF);
        step_body(&w, &mut b, -30.0, 10.0);
        assert!(b.pos.y >= 1.899, "y = {}", b.pos.y);
    }

    #[test]
    fn ground_removed_then_falls() {
        let mut w = floor_world();
        let mut b = landed(&w);
        let y = b.pos.y;
        for z in 4..7 {
            for x in 4..7 {
                w.set(IVec3::new(x, 0, z), 0);
            }
        }
        step_body(&w, &mut b, -30.0, DT);
        step_body(&w, &mut b, -30.0, DT);
        assert!(!b.on_ground);
        assert!(b.pos.y < y);
    }

    #[test]
    fn stuck_body_is_pushed_up() {
        let mut w = World::new(IVec3::new(1, 1, 1));
        for y in 4..8 {
            for z in 4..8 {
                for x in 4..8 {
                    w.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        let mut b = Body::new(Vec3::new(6.0, 6.0, 6.0), HALF);
        assert!(overlaps_solid(&w, b.pos, b.half));
        for _ in 0..120 {
            step_body(&w, &mut b, -30.0, DT);
        }
        assert!(!overlaps_solid(&w, b.pos, b.half));
        assert!(b.on_ground);
    }

    #[test]
    fn outside_world_falls_freely() {
        let w = floor_world();
        let mut b = Body::new(Vec3::new(-5.0, 5.0, 5.0), HALF);
        for _ in 0..100 {
            step_body(&w, &mut b, -30.0, DT);
            assert!(!b.on_ground);
        }
        assert!(b.pos.y < 0.0);
    }

    /// Floor with a raised area from x = 10 on, `height` cubes high.
    fn ledge_world(height: i32) -> World {
        let mut w = floor_world();
        for z in 0..32 {
            for x in 10..32 {
                for y in 1..=height {
                    w.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        w
    }

    fn walk_east(w: &World, step_height: f32) -> Body {
        let mut b = landed(w);
        b.step_height = step_height;
        for _ in 0..120 {
            b.vel.x = 5.0;
            step_body(w, &mut b, -30.0, DT);
        }
        b
    }

    #[test]
    fn steps_up_a_low_ledge() {
        let b = walk_east(&ledge_world(1), 1.5);
        assert!(b.pos.x > 12.0, "x = {}", b.pos.x);
        assert!((b.pos.y - 2.9).abs() < 0.01, "y = {}", b.pos.y);
        assert!(b.on_ground);
    }

    #[test]
    fn does_not_climb_a_wall_taller_than_its_step() {
        let b = walk_east(&ledge_world(3), 1.5);
        assert!(b.pos.x <= 9.701, "x = {}", b.pos.x);
        assert!((b.pos.y - 1.9).abs() < 0.01);
    }

    #[test]
    fn without_step_height_a_ledge_blocks() {
        let b = walk_east(&ledge_world(1), 0.0);
        assert!(b.pos.x <= 9.701, "x = {}", b.pos.x);
    }

    #[test]
    fn does_not_step_up_in_mid_air() {
        let w = ledge_world(1);
        let mut b = Body::new(Vec3::new(9.0, 2.5, 5.5), HALF);
        b.step_height = 1.5;
        b.vel.x = 5.0;
        step_body(&w, &mut b, 0.0, 0.2);
        assert!(b.pos.x <= 9.701, "x = {}", b.pos.x);
    }

    #[test]
    fn touching_faces_do_not_overlap() {
        let w = floor_world();
        assert!(!overlaps_solid(&w, Vec3::new(5.5, 1.9, 5.5), HALF));
        assert!(overlaps_solid(&w, Vec3::new(5.5, 1.89, 5.5), HALF));
    }
}
