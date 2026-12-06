//! A drivable vehicle as a real rigid body: a hull box that collides with the voxel
//! world, standing on sprung wheels that find the ground under their whole footprint.
//!
//! Vehicle-local axes: -Z forward, +X right, +Y up; the body origin is the centre of
//! the hull box and also the centre of mass. Nothing here touches the GPU.

use glam::{IVec3, Mat3, Mat4, Quat, Vec3};

use crate::palette::Palette;
use crate::world::{Voxel, World, EMPTY};

/// Physics sub-steps per `step` call.
const SUBSTEPS: usize = 4;
/// Spring stiffness per unit of carried mass (the square of the bounce frequency in
/// rad/s). Each wheel's spring is preloaded with the weight it carries, so the vehicle
/// stands level with every suspension exactly at its `rest` length.
const SPRING_RATE: f32 = 81.0;
/// Damping ratio of the suspension (1 = critically damped).
const SPRING_DAMPING: f32 = 0.9;
/// Hardest a spring pushes, as extra compression beyond full travel.
const SPRING_MAX_TRAVELS: f32 = 2.0;
/// Spacing of the ground probes under a wheel, and how far past the tread they look
/// (the vehicle moves between the probing and the last sub-step of a tick).
const PROBE_SPACING: f32 = 0.7;
const PROBE_MARGIN: f32 = 1.0;
/// How fast a wheel drops when the ground falls away, units/s. Compression is instant.
const EXTEND_RATE: f32 = 60.0;
/// Part of a bottomed-out wheel's overlap pushed out per sub-step, and the most per sub-step.
const STOP_PUSH: f32 = 0.3;
const STOP_PUSH_MAX: f32 = 0.25;
/// Tyre forces act this far (0..1) down from the centre of mass toward the ground:
/// the vehicle behaves as if its weight sat low, so it leans little and does not roll over.
const ROLL_INFLUENCE: f32 = 0.3;
/// Sideways grip, as a friction coefficient.
const MU_SIDE: f32 = 1.2;
/// Most drive force a wheel can put down, as a friction coefficient.
const MU_DRIVE: f32 = 1.0;
/// Brakes, and the hold at standstill.
const MU_BRAKE: f32 = 0.9;
/// Rolling resistance with the throttle released.
const MU_COAST: f32 = 0.4;
/// Slower than this with no throttle, the wheels lock and hold the vehicle.
const HOLD_SPEED: f32 = 2.0;
/// How sharply drive force fades as the target speed is reached, per second.
const DRIVE_GAIN: f32 = 8.0;
/// Steered wheels turn this fast, radians/s.
const STEER_RATE: f32 = 2.5;
/// Hull against the world.
const HULL_FRICTION: f32 = 0.5;
/// Spacing of the hull's contact points.
const HULL_SPACING: f32 = 1.0;
const HULL_PUSH: f32 = 0.9;
const ANGULAR_DAMPING: f32 = 0.5;
/// Extra damping per second while it lies on its hull with no wheel on the ground.
const HULL_SLIDE_DAMPING: f32 = 1.0;
const HULL_ROCK_DAMPING: f32 = 3.0;
const MAX_SPEED: f32 = 150.0;
const MAX_SPIN: f32 = 6.0;
/// Below these, touching the world with nothing to do, the vehicle falls asleep.
const SLEEP_SPEED: f32 = 0.4;
const SLEEP_SPIN: f32 = 0.06;
const SLEEP_TIME: f32 = 0.35;
/// Asleep, it looks every this many ticks whether the ground under it has changed.
const SLEEP_CHECK: u32 = 4;
/// How deep behind a leading hull face cubes are broken.
const RAM_DEPTH: f32 = 2.0;
/// How squarely a hull face must meet the direction of travel to break things.
const RAM_FACING: f32 = 0.5;
/// Things lower than this above the level the wheels stand on are driven over, not broken.
const RAM_STEP: f32 = 2.0;

#[derive(Clone, Copy, Debug)]
pub struct WheelSpec {
    /// Where the suspension attaches, in body-local space.
    pub mount: Vec3,
    pub radius: f32,
    /// Tread width, for ground sampling.
    pub width: f32,
    /// Suspension length standing still on flat ground (mount to wheel centre, along local -Y).
    pub rest: f32,
    /// How far it can compress or extend from `rest`.
    pub travel: f32,
    pub driven: bool,
    pub steers: bool,
}

#[derive(Clone, Debug)]
pub struct VehicleSpec {
    /// Half-size of the collision hull box, centred on the body origin.
    pub half: Vec3,
    pub mass: f32,
    pub wheels: Vec<WheelSpec>,
    /// Forward, units/s.
    pub top_speed: f32,
    pub reverse_speed: f32,
    /// Units/s² at full throttle on flat ground.
    pub drive_accel: f32,
    /// Radians at the steered wheels.
    pub max_steer: f32,
    /// Voxels with palette hardness <= this break when hit fast enough.
    pub ram_power: u8,
    /// Slower than this, nothing breaks.
    pub ram_speed: f32,
    /// Speed lost per voxel broken.
    pub ram_drag: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    /// -1 (reverse) to 1 (forward).
    pub throttle: f32,
    /// -1 to 1, positive turns left.
    pub steer: f32,
    pub brake: bool,
}

/// A solid collision experienced by the vehicle during its last `step`.
#[derive(Clone, Copy, Debug)]
pub struct VehicleImpact {
    pub point: Vec3,
    pub normal: Vec3,
    pub speed: f32,
}

#[derive(Clone, Debug)]
struct Wheel {
    /// Current suspension length, mount to wheel centre.
    length: f32,
    grounded: bool,
    /// Accumulated roll, radians; grows when rolling forward.
    angle: f32,
    /// Roll speed, radians/s.
    roll_rate: f32,
    /// Current steer angle, radians, positive left.
    steer: f32,
    /// Share of the vehicle's weight it carries standing level.
    share: f32,
    /// Ground probes: (across the tread, along the roll direction).
    probes: Vec<(f32, f32)>,
    /// Where this tick's probes met the ground, in the world.
    ground: Vec<Vec3>,
}

/// A wheel on the ground during one sub-step.
struct Tyre {
    /// Where the rim meets the highest ground under the wheel, and the way off it:
    /// straight up on the flat, leaning back against a kerb.
    stop_at: Vec3,
    stop_normal: Vec3,
    /// Where its grip acts (see `ROLL_INFLUENCE`).
    grip_at: Vec3,
    forward: Vec3,
    side: Vec3,
    /// Push from the ground this sub-step, as an impulse.
    load: f32,
    /// How far the ground reaches past full compression.
    overlap: f32,
    driven: bool,
    side_sum: f32,
    long_sum: f32,
}

/// Nearby hull points and the body-local box around them.
#[derive(Clone, Debug)]
struct HullPatch {
    centre: Vec3,
    extent: Vec3,
    /// Indices into `Vehicle::hull_points`, ascending.
    points: Vec<u32>,
}

/// Edge length of a hull patch, body-local.
const HULL_PATCH: f32 = 8.0;
/// Rounding allowance when bounding a patch in the world. The points themselves are
/// placed with a handful of float operations on numbers of at most a few thousand,
/// which are off by far less than this.
const HULL_PATCH_SLACK: f32 = 0.05;

/// The pose a vehicle fell asleep in and what held it up there.
#[derive(Clone, Debug)]
struct Sleep {
    pos: Vec3,
    rot: Quat,
    support: Vec<f32>,
    hull_contacts: usize,
    driven_grounded: bool,
    ticks: u32,
    /// The world and the steer angles when the ground was last found unchanged: while
    /// both stay the same, looking again would find the same.
    checked: ((u64, u64), Vec<f32>),
}

#[derive(Clone, Debug)]
pub struct Vehicle {
    pub spec: VehicleSpec,
    /// Centre of the hull box, in the world.
    pub pos: Vec3,
    pub rot: Quat,
    pub vel: Vec3,
    /// Turning speed around each world axis, radians per second.
    pub spin: Vec3,
    wheels: Vec<Wheel>,
    /// Inverse resistance to turning around each body axis.
    inv_inertia: Vec3,
    /// Hull surface points tested against the world, body-local, each with the faces it
    /// lies on (-1, 0 or 1 per axis: which way the hull faces there).
    hull_points: Vec<(Vec3, Vec3)>,
    /// The hull points in small patches, so that whole patches in open air are passed
    /// over with one look at the world.
    hull_patches: Vec<HullPatch>,
    /// The body-local box whose leading faces break things: the hull widened to cover
    /// the wheels and deepened to just above the level the wheels stand on.
    ram_lo: Vec3,
    ram_hi: Vec3,
    hull_contacts: usize,
    impacts: Vec<VehicleImpact>,
    still_for: f32,
    sleep: Option<Sleep>,
}

impl Vehicle {
    pub fn new(spec: VehicleSpec, pos: Vec3, yaw: f32) -> Self {
        let half = spec.half.abs().max(Vec3::splat(0.5));
        let mass = if spec.mass.is_finite() && spec.mass > 0.0 { spec.mass } else { 1.0 };
        let spec = VehicleSpec { half, mass, ..spec };
        // A solid box.
        let sq = half * half;
        let inertia = Vec3::new(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y) * (mass / 3.0);
        let shares = weight_shares(&spec.wheels);
        let wheels = spec
            .wheels
            .iter()
            .zip(shares)
            .map(|(w, share)| Wheel {
                length: w.rest,
                grounded: false,
                angle: 0.0,
                roll_rate: 0.0,
                steer: 0.0,
                share,
                probes: wheel_probes(w),
                ground: Vec::new(),
            })
            .collect();
        let (mut ram_lo, mut ram_hi) = (-half, half);
        if !spec.wheels.is_empty() {
            let mut floor = f32::INFINITY;
            for w in &spec.wheels {
                let reach = Vec3::new(w.width.abs() * 0.5 + 0.5, 0.0, w.radius.abs());
                ram_lo = ram_lo.min(w.mount - reach);
                ram_hi = ram_hi.max(w.mount + reach);
                floor = floor.min(w.mount.y - w.rest - w.radius);
            }
            ram_lo.y = floor + RAM_STEP;
            ram_hi.y = half.y.max(ram_lo.y);
        }
        let hull_points = hull_points(half);
        let mut vehicle = Vehicle {
            hull_patches: hull_patches(&hull_points),
            hull_points,
            spec,
            pos,
            rot: Quat::IDENTITY,
            vel: Vec3::ZERO,
            spin: Vec3::ZERO,
            wheels,
            inv_inertia: Vec3::ONE / inertia,
            ram_lo,
            ram_hi,
            hull_contacts: 0,
            impacts: Vec::new(),
            still_for: 0.0,
            sleep: None,
        };
        vehicle.place(pos, yaw);
        vehicle
    }

    /// Teleports the vehicle upright with all motion zeroed (for reset or righting).
    pub fn place(&mut self, pos: Vec3, yaw: f32) {
        self.pos = if pos.is_finite() { pos } else { Vec3::ZERO };
        self.rot = Quat::from_rotation_y(if yaw.is_finite() { yaw } else { 0.0 });
        self.vel = Vec3::ZERO;
        self.spin = Vec3::ZERO;
        for (wheel, spec) in self.wheels.iter_mut().zip(&self.spec.wheels) {
            wheel.length = spec.rest;
            wheel.grounded = false;
            wheel.roll_rate = 0.0;
            wheel.steer = 0.0;
        }
        self.hull_contacts = 0;
        self.impacts.clear();
        self.still_for = 0.0;
        self.sleep = None;
    }

    /// Body-local to world.
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rot, self.pos)
    }

    /// Wheel-local to world. Wheel-local space has its origin at the wheel centre and the
    /// axle along X; with no steer and no roll its axes are the body's. Includes the
    /// suspension position, the steer angle (about the body's up) and the roll: the wheel
    /// is turned by `-wheel_angle` about its local +X, so its top moves forward (-Z) as
    /// the angle grows.
    pub fn wheel_matrix(&self, i: usize) -> Mat4 {
        let wheel = &self.wheels[i];
        let centre = self.pos + self.rot * (self.spec.wheels[i].mount - Vec3::Y * wheel.length);
        let turn = self.rot * Quat::from_rotation_y(wheel.steer) * Quat::from_rotation_x(-wheel.angle);
        Mat4::from_rotation_translation(turn, centre)
    }

    pub fn wheel_grounded(&self, i: usize) -> bool {
        self.wheels[i].grounded
    }

    /// Accumulated roll angle in radians: advances by distance / radius when rolling
    /// forward, goes back in reverse. Driven wheels spin with the engine in the air.
    pub fn wheel_angle(&self, i: usize) -> f32 {
        self.wheels[i].angle
    }

    /// Current suspension length: mount to wheel centre along the body's down.
    pub fn wheel_length(&self, i: usize) -> f32 {
        self.wheels[i].length
    }

    /// Current steer angle of a wheel, radians, positive left.
    pub fn wheel_steer(&self, i: usize) -> f32 {
        self.wheels[i].steer
    }

    pub fn forward(&self) -> Vec3 {
        self.rot * Vec3::NEG_Z
    }

    pub fn right(&self) -> Vec3 {
        self.rot * Vec3::X
    }

    pub fn up(&self) -> Vec3 {
        self.rot * Vec3::Y
    }

    /// Signed speed along `forward`.
    pub fn speed(&self) -> f32 {
        self.vel.dot(self.forward())
    }

    /// Heading in the engine's yaw convention: 0 faces -Z, positive turns left.
    pub fn yaw(&self) -> f32 {
        let f = self.forward();
        if f.x == 0.0 && f.z == 0.0 {
            return 0.0;
        }
        (-f.x).atan2(-f.z)
    }

    /// Whether the hull itself (not just the wheels) touched the world last tick.
    pub fn hull_touching(&self) -> bool {
        self.hull_contacts > 0
    }

    /// Solid collisions experienced during the last `step`.
    pub fn impacts(&self) -> &[VehicleImpact] {
        &self.impacts
    }

    /// Whether it stands still and is no longer being simulated. It wakes by itself when
    /// driven, moved, or when the ground under it changes.
    pub fn asleep(&self) -> bool {
        self.sleep.is_some()
    }

    /// One tick. Breaks what it rams (returning the removed voxels so the game can spawn
    /// debris or settle what stood on them) and collides with the rest.
    pub fn step(
        &mut self,
        world: &mut World,
        palette: &Palette,
        controls: Controls,
        gravity: f32,
        dt: f32,
    ) -> Vec<(IVec3, Voxel)> {
        self.impacts.clear();
        if !(dt > 0.0) || !dt.is_finite() {
            return Vec::new();
        }
        let dt = dt.min(0.1);
        let clean = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        let controls =
            Controls { throttle: clean(controls.throttle), steer: clean(controls.steer), brake: controls.brake };
        let gravity = if gravity.is_finite() { gravity } else { 0.0 };
        if !self.is_finite() {
            let pos = if self.pos.is_finite() { self.pos } else { Vec3::ZERO };
            self.place(pos, 0.0);
        }
        let before = (self.pos, self.rot);

        // The steering wheel turns even when parked.
        let max_steer = if self.spec.max_steer.is_finite() { self.spec.max_steer } else { 0.0 };
        for (wheel, spec) in self.wheels.iter_mut().zip(&self.spec.wheels) {
            let target = if spec.steers { controls.steer * max_steer } else { 0.0 };
            let reach = STEER_RATE * dt;
            wheel.steer += (target - wheel.steer).clamp(-reach, reach);
        }

        self.vel = self.vel.clamp_length_max(MAX_SPEED);
        self.spin = self.spin.clamp_length_max(MAX_SPIN);
        let throttle = if controls.brake { 0.0 } else { controls.throttle };
        if let Some(sleep) = &mut self.sleep {
            sleep.ticks += 1;
        }
        if let Some(sleep) = &self.sleep {
            let moved =
                self.pos != sleep.pos || self.rot != sleep.rot || self.vel != Vec3::ZERO || self.spin != Vec3::ZERO;
            let driven = throttle != 0.0 && sleep.driven_grounded;
            // Looking at the ground costs as much as a whole tick awake, so not every tick.
            // Nor when nothing it would look at has changed since it last looked.
            let check = !moved && !driven && sleep.ticks % SLEEP_CHECK == 0;
            let unchanged = || {
                sleep.checked.0 == world.edit_stamp()
                    && self.wheels.iter().map(|w| w.steer).eq(sleep.checked.1.iter().copied())
            };
            let shifted = check && !unchanged() && {
                let (support, hull_contacts) = self.support(world, palette);
                hull_contacts != sleep.hull_contacts
                    || support.iter().zip(&sleep.support).any(|(a, b)| a != b && !((a - b).abs() < 1e-3))
            };
            if check && !shifted {
                let stamp = world.edit_stamp();
                if let Some(sleep) = &mut self.sleep {
                    sleep.checked.0 = stamp;
                    sleep.checked.1.clear();
                    sleep.checked.1.extend(self.wheels.iter().map(|w| w.steer));
                }
            }
            if moved || driven || shifted {
                self.sleep = None;
                self.still_for = 0.0;
            } else {
                self.spin_free_wheels(throttle, dt);
                return Vec::new();
            }
        }

        let removed = self.ram(world, palette, dt);
        for i in 0..self.wheels.len() {
            let mut ground = std::mem::take(&mut self.wheels[i].ground);
            self.scan(world, palette, i, &mut ground);
            self.wheels[i].ground = ground;
        }
        let h = dt / SUBSTEPS as f32;
        for _ in 0..SUBSTEPS {
            self.substep(world, palette, throttle, controls.brake, gravity, h);
        }
        self.spin *= 1.0 - (ANGULAR_DAMPING * dt).min(1.0);
        if self.hull_contacts > 0 && !self.wheels.iter().any(|w| w.grounded) {
            // Lying on its hull: rubbing against the ground wears motion away, which is
            // what ends a slide or a rocking.
            self.vel *= 1.0 - (HULL_SLIDE_DAMPING * dt).min(1.0);
            self.spin *= 1.0 - (HULL_ROCK_DAMPING * dt).min(1.0);
        }
        self.vel = self.vel.clamp_length_max(MAX_SPEED);
        self.spin = self.spin.clamp_length_max(MAX_SPIN);
        if !self.is_finite() {
            // Should never happen; if it does, stand still where it last made sense.
            self.pos = before.0;
            self.rot = before.1;
            self.vel = Vec3::ZERO;
            self.spin = Vec3::ZERO;
            for (wheel, spec) in self.wheels.iter_mut().zip(&self.spec.wheels) {
                wheel.length = spec.rest;
                wheel.roll_rate = 0.0;
                if !wheel.angle.is_finite() {
                    wheel.angle = 0.0;
                }
            }
        }

        // Fall asleep once it has nothing left to do: the model is drawn from `pos` and
        // `rot`, so at rest they must not move at all.
        let driven_grounded =
            self.wheels.iter().zip(&self.spec.wheels).any(|(wheel, spec)| wheel.grounded && spec.driven);
        let touching = self.hull_contacts > 0 || self.wheels.iter().any(|w| w.grounded);
        let idle = throttle == 0.0 || !driven_grounded;
        if touching && idle && self.vel.length() < SLEEP_SPEED && self.spin.length() < SLEEP_SPIN {
            self.still_for += dt;
            if self.still_for >= SLEEP_TIME {
                self.vel = Vec3::ZERO;
                self.spin = Vec3::ZERO;
                for (wheel, spec) in self.wheels.iter_mut().zip(&self.spec.wheels) {
                    if wheel.grounded || !spec.driven {
                        wheel.roll_rate = 0.0;
                    }
                }
                let (support, hull_contacts) = self.support(world, palette);
                let checked = (world.edit_stamp(), self.wheels.iter().map(|w| w.steer).collect());
                self.sleep = Some(Sleep {
                    pos: self.pos,
                    rot: self.rot,
                    support,
                    hull_contacts,
                    driven_grounded,
                    ticks: 0,
                    checked,
                });
            }
        } else {
            self.still_for = 0.0;
        }
        removed
    }

    fn is_finite(&self) -> bool {
        self.pos.is_finite()
            && self.rot.is_finite()
            && self.rot.length_squared() > 1e-6
            && self.vel.is_finite()
            && self.spin.is_finite()
            && self.wheels.iter().all(|w| w.length.is_finite() && w.angle.is_finite() && w.steer.is_finite())
    }

    /// What holds the vehicle up in its present pose: how much room each wheel has
    /// (infinite when it finds no ground) and how many hull points are inside the world.
    fn support(&self, world: &World, palette: &Palette) -> (Vec<f32>, usize) {
        let mut ground = Vec::new();
        let support = (0..self.wheels.len())
            .map(|i| {
                self.scan(world, palette, i, &mut ground);
                self.room(i, &ground).0
            })
            .collect();
        let turn = Mat3::from_quat(self.rot);
        let hull = self
            .hull_patches
            .iter()
            .filter(|patch| self.patch_may_touch(world, turn, patch))
            .flat_map(|patch| &patch.points)
            .filter(|&&i| blocks(world, palette, (self.pos + self.rot * self.hull_points[i as usize].0).floor().as_ivec3()))
            .count();
        (support, hull)
    }

    /// Whether any solid cube lies near enough to the patch that one of its points could
    /// be inside it. False means none of them is.
    fn patch_may_touch(&self, world: &World, turn: Mat3, patch: &HullPatch) -> bool {
        let centre = self.pos + turn * patch.centre;
        let abs = Mat3::from_cols(turn.x_axis.abs(), turn.y_axis.abs(), turn.z_axis.abs());
        let reach = abs * patch.extent + HULL_PATCH_SLACK;
        let (lo, hi) = (centre - reach, centre + reach);
        if !lo.is_finite() || !hi.is_finite() {
            return true;
        }
        world.any_solid_in(lo.floor().as_ivec3(), hi.floor().as_ivec3())
    }

    /// Finds the ground under the whole footprint of wheel `i`: where rays cast down
    /// the body's own vertical, spread over the tread, first meet the world.
    fn scan(&self, world: &World, palette: &Palette, i: usize, ground: &mut Vec<Vec3>) {
        ground.clear();
        let spec = &self.spec.wheels[i];
        let wheel = &self.wheels[i];
        let turn = self.rot * Quat::from_rotation_y(wheel.steer);
        let (side, forward, down) = (turn * Vec3::X, turn * Vec3::NEG_Z, self.rot * Vec3::NEG_Y);
        let mount = self.pos + self.rot * spec.mount;
        // Rays start level with the wheel centre at full compression; anything taller
        // than that is a wall for the hull to deal with, not ground to stand on.
        let start = spec.rest - spec.travel;
        let reach = spec.rest + spec.travel + spec.radius - start + PROBE_MARGIN;
        for &(across, along) in &wheel.probes {
            let origin = mount + side * across + forward * along + down * start;
            if let Some(distance) = first_solid(world, palette, origin, down, reach) {
                ground.push(origin + down * distance);
            }
        }
    }

    /// The longest suspension length at which wheel `i`, a disc, clears all of the
    /// `ground` points; infinite when none are within reach.
    /// Also returns how far along the roll direction the tightest point lies.
    fn room(&self, i: usize, ground: &[Vec3]) -> (f32, f32) {
        let spec = &self.spec.wheels[i];
        let forward = self.rot * Quat::from_rotation_y(self.wheels[i].steer) * Vec3::NEG_Z;
        let down = self.rot * Vec3::NEG_Y;
        let mount = self.pos + self.rot * spec.mount;
        let mut room = (f32::INFINITY, 0.0);
        for &point in ground {
            let offset = point - mount;
            let along = offset.dot(forward);
            let rim = spec.radius * spec.radius - along * along;
            if rim > 0.0 {
                let fits = offset.dot(down) - rim.sqrt();
                if fits < room.0 {
                    room = (fits, along);
                }
            }
        }
        room
    }

    /// World-space resistance to turning, inverted.
    fn inv_inertia_world(&self) -> Mat3 {
        let turn = Mat3::from_quat(self.rot);
        turn * Mat3::from_diagonal(self.inv_inertia) * turn.transpose()
    }

    fn point_vel(&self, r: Vec3) -> Vec3 {
        self.vel + self.spin.cross(r)
    }

    /// How little a push along `n` at `r` moves that point: inverse effective mass.
    fn give(&self, inv_inertia: Mat3, r: Vec3, n: Vec3) -> f32 {
        1.0 / self.spec.mass + (inv_inertia * r.cross(n)).cross(r).dot(n)
    }

    fn apply_impulse(&mut self, inv_inertia: Mat3, r: Vec3, impulse: Vec3) {
        self.vel += impulse / self.spec.mass;
        self.spin += inv_inertia * r.cross(impulse);
    }

    fn substep(&mut self, world: &World, palette: &Palette, throttle: f32, brake: bool, gravity: f32, h: f32) {
        let inv_inertia = self.inv_inertia_world();
        let mass = self.spec.mass;
        let up = self.rot * Vec3::Y;

        // Suspension: find the ground under each wheel and push off it.
        let mut tyres: Vec<Tyre> = Vec::with_capacity(self.wheels.len());
        for i in 0..self.wheels.len() {
            let spec = self.spec.wheels[i];
            let ground = std::mem::take(&mut self.wheels[i].ground);
            let (room, room_along) = self.room(i, &ground);
            self.wheels[i].ground = ground;
            let (shortest, longest) = (spec.rest - spec.travel, spec.rest + spec.travel);
            let wheel = &mut self.wheels[i];
            let reach = (wheel.length + EXTEND_RATE * h).min(longest);
            wheel.length = room.min(reach).max(shortest);
            wheel.grounded = room <= reach;
            if !wheel.grounded {
                continue;
            }
            let (length, share, steer) = (wheel.length, wheel.share, wheel.steer);
            let contact = self.rot * (spec.mount - Vec3::Y * (length + spec.radius));
            let weight = share * mass * gravity.abs();
            let stiffness = share * mass * SPRING_RATE;
            let damping = 2.0 * SPRING_DAMPING * SPRING_RATE.sqrt() * share * mass;
            let rising = self.point_vel(contact).dot(up);
            let force = (weight + stiffness * (spec.rest - length) - damping * rising)
                .clamp(0.0, weight + stiffness * spec.travel * SPRING_MAX_TRAVELS);
            self.apply_impulse(inv_inertia, contact, up * (force * h));
            let turn = self.rot * Quat::from_rotation_y(steer);
            let forward = turn * Vec3::NEG_Z;
            // Where the rim meets the tightest point of the ground, and the way off it.
            let along = room_along.clamp(-spec.radius, spec.radius);
            let stop_normal = (up * (spec.radius * spec.radius - along * along).max(0.0).sqrt() - forward * along)
                .normalize_or(up);
            tyres.push(Tyre {
                stop_at: self.rot * (spec.mount - Vec3::Y * length) - stop_normal * spec.radius,
                stop_normal,
                grip_at: contact - up * (contact.dot(up) * (1.0 - ROLL_INFLUENCE)),
                forward,
                side: turn * Vec3::X,
                load: force * h,
                overlap: (shortest - room).max(0.0),
                driven: spec.driven,
                side_sum: 0.0,
                long_sum: 0.0,
            });
        }
        // Gravity only now: the dampers must not mistake this sub-step's share of it for
        // the body sinking, or the vehicle would ride a little high for ever.
        self.vel.y += gravity * h;

        // Bottomed out: the suspension is a solid strut and the wheel a solid disc, which
        // stops dead against whatever it ran onto (no bounce).
        for _ in 0..2 {
            for tyre in tyres.iter_mut().filter(|t| t.overlap > 0.0) {
                let n = tyre.stop_normal;
                let closing = -self.point_vel(tyre.stop_at).dot(n);
                if closing > 0.0 {
                    if closing >= 6.0 && n.y < 0.7 {
                        self.record_impact(self.pos + tyre.stop_at, n, closing);
                    }
                    let push = closing / self.give(inv_inertia, tyre.stop_at, n);
                    self.apply_impulse(inv_inertia, tyre.stop_at, n * push);
                    tyre.load += push * n.dot(up).max(0.0);
                }
            }
        }

        // Engine: push the driven wheels toward the wanted speed.
        let forward_speed = self.speed();
        if throttle != 0.0 {
            let wanted = throttle * if throttle > 0.0 { self.spec.top_speed } else { self.spec.reverse_speed };
            let accel = self.spec.drive_accel.max(0.0);
            let accel = ((wanted - forward_speed) * DRIVE_GAIN).clamp(-accel, accel);
            let driven = self.spec.wheels.iter().filter(|w| w.driven).count().max(1);
            for tyre in tyres.iter_mut().filter(|t| t.driven) {
                let limit = MU_DRIVE * tyre.load;
                let push = (mass * accel * h / driven as f32).clamp(-limit, limit);
                self.apply_impulse(inv_inertia, tyre.grip_at, tyre.forward * push);
            }
        }
        // Grip: no sideways slip, and with the throttle released no rolling either,
        // each as far as friction allows.
        let hold = if throttle != 0.0 {
            0.0
        } else if brake || forward_speed.abs() < HOLD_SPEED {
            MU_BRAKE
        } else {
            MU_COAST
        };
        for _ in 0..3 {
            for tyre in tyres.iter_mut() {
                let slip = self.point_vel(tyre.grip_at).dot(tyre.side);
                let limit = MU_SIDE * tyre.load;
                let sum = (tyre.side_sum - slip / self.give(inv_inertia, tyre.grip_at, tyre.side)).clamp(-limit, limit);
                self.apply_impulse(inv_inertia, tyre.grip_at, tyre.side * (sum - tyre.side_sum));
                tyre.side_sum = sum;
                if hold > 0.0 {
                    let roll = self.point_vel(tyre.grip_at).dot(tyre.forward);
                    let limit = hold * tyre.load;
                    let sum = (tyre.long_sum - roll / self.give(inv_inertia, tyre.grip_at, tyre.forward))
                        .clamp(-limit, limit);
                    self.apply_impulse(inv_inertia, tyre.grip_at, tyre.forward * (sum - tyre.long_sum));
                    tyre.long_sum = sum;
                }
            }
        }

        // Wheels roll with the ground they are on.
        for i in 0..self.wheels.len() {
            if !self.wheels[i].grounded {
                continue;
            }
            let spec = self.spec.wheels[i];
            let hub = self.rot * (spec.mount - Vec3::Y * self.wheels[i].length);
            let forward = self.rot * Quat::from_rotation_y(self.wheels[i].steer) * Vec3::NEG_Z;
            self.wheels[i].roll_rate = self.point_vel(hub).dot(forward) / spec.radius.max(0.1);
        }
        self.spin_free_wheels(throttle, h);

        self.pos += self.vel * h;
        self.rot = (Quat::from_scaled_axis(self.spin * h) * self.rot).normalize();

        self.collide_hull(world, palette);

        // Lift bottomed-out wheels back onto the ground.
        let inv_inertia = self.inv_inertia_world();
        for tyre in tyres.iter().filter(|t| t.overlap > 0.0) {
            let n = tyre.stop_normal;
            let lift = (tyre.overlap * n.dot(up) * STOP_PUSH).min(STOP_PUSH_MAX);
            let push = n * (lift / self.give(inv_inertia, tyre.stop_at, n));
            self.pos += push / mass;
            self.rot = (Quat::from_scaled_axis(inv_inertia * tyre.stop_at.cross(push)) * self.rot).normalize();
        }
    }

    /// Advances every wheel's roll angle; wheels off the ground spin up with the engine
    /// if driven and otherwise run down.
    fn spin_free_wheels(&mut self, throttle: f32, dt: f32) {
        for (wheel, spec) in self.wheels.iter_mut().zip(&self.spec.wheels) {
            if !wheel.grounded {
                let wanted = if spec.driven && throttle != 0.0 {
                    let speed = if throttle > 0.0 { self.spec.top_speed } else { self.spec.reverse_speed };
                    throttle * speed / spec.radius.max(0.1)
                } else {
                    0.0
                };
                let rate = if wanted != 0.0 { 6.0 } else { 1.5 };
                wheel.roll_rate += (wanted - wheel.roll_rate) * (rate * dt).min(1.0);
            }
            if wheel.roll_rate.is_finite() {
                wheel.angle += wheel.roll_rate * dt;
            } else {
                wheel.roll_rate = 0.0;
            }
        }
    }

    /// Hull points inside solid cubes are stopped and pushed back out, with friction.
    /// Plants ([`Palette::is_passable`]) are not in the way.
    fn collide_hull(&mut self, world: &World, palette: &Palette) {
        // (hull point, offset from the body origin, way out, depth)
        let mut contacts: Vec<(u32, Vec3, Vec3, f32)> = Vec::new();
        let turn = Mat3::from_quat(self.rot);
        let to_local = turn.transpose();
        let near = self.hull_patches.iter().filter(|patch| self.patch_may_touch(world, turn, patch));
        for &index in near.flat_map(|patch| &patch.points) {
            let (local, facing) = self.hull_points[index as usize];
            let r = turn * local;
            let p = self.pos + r;
            let cell = p.floor().as_ivec3();
            if !blocks(world, palette, cell) {
                continue;
            }
            // The way out is through the nearest face of the cube that has air behind it
            // and pushes this part of the hull inward: the belly is pushed up off a
            // ledge, never back along it, or it would snag on every edge it slides over.
            let inside = p - cell.as_vec3();
            let mut best: Option<(Vec3, f32)> = None;
            let mut any: Option<(Vec3, f32)> = None;
            for (axis, dir) in [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)] {
                let mut side = IVec3::ZERO;
                side[axis] = dir;
                if blocks(world, palette, cell + side) {
                    continue;
                }
                let depth = if dir > 0 { 1.0 - inside[axis] } else { inside[axis] };
                let against = (to_local * side.as_vec3()) * facing;
                if against.max_element() <= 0.3 && any.map_or(true, |(_, d)| depth < d) {
                    any = Some((side.as_vec3(), depth));
                }
                if against.min_element() < -0.3 && best.map_or(true, |(_, d)| depth < d) {
                    best = Some((side.as_vec3(), depth));
                }
            }
            // Buried with no air next to it: push back inward along -facing (or opposite velocity).
            let (normal, depth) = best.or(any).unwrap_or_else(|| {
                let n = (-(turn * facing))
                    .try_normalize()
                    .or_else(|| (-self.vel).try_normalize())
                    .unwrap_or(Vec3::Y);
                (n, 1.0)
            });
            contacts.push((index, r, normal, depth));
        }
        // Back in the order of `hull_points`, which the sweeps below depend on.
        contacts.sort_unstable_by_key(|c| c.0);
        let contacts: Vec<(Vec3, Vec3, f32)> = contacts.into_iter().map(|(_, r, n, d)| (r, n, d)).collect();
        self.hull_contacts = contacts.len();
        if contacts.is_empty() {
            return;
        }
        let inv_inertia = turn * Mat3::from_diagonal(self.inv_inertia) * turn.transpose();
        // First each flat patch of contacts as one, at its middle: hitting a wall or the
        // ground squarely must not favour whichever point happens to be handled first.
        let mut patches = [(Vec3::ZERO, 0.0f32); 6];
        let mut max_depth = [0.0f32; 6];
        for &(r, n, depth) in &contacts {
            let patch = cardinal_patch(n);
            patches[patch].0 += r;
            patches[patch].1 += 1.0;
            max_depth[patch] = max_depth[patch].max(depth);
        }
        for (patch, &(sum, count)) in patches.iter().enumerate() {
            if count > 0.0 {
                let mut n = Vec3::ZERO;
                n[patch / 2] = if patch % 2 == 0 { 1.0 } else { -1.0 };
                self.stop_at_contact(inv_inertia, sum / count, n);
            }
        }
        // Then point by point, sweeping to and fro.
        for sweep in 0..4 {
            for i in 0..contacts.len() {
                let (r, n, _) = contacts[if sweep % 2 == 0 { i } else { contacts.len() - 1 - i }];
                self.stop_at_contact(inv_inertia, r, n);
            }
        }
        // Push the hull out along each cardinal direction that had contacts.
        let push = Vec3::new(
            max_depth[0] - max_depth[1],
            max_depth[2] - max_depth[3],
            max_depth[4] - max_depth[5],
        );
        self.pos += push * HULL_PUSH;
    }

    fn record_impact(&mut self, point: Vec3, normal: Vec3, speed: f32) {
        const IMPACT_MERGE_DIST_SQ: f32 = 3.0 * 3.0;
        for existing in &mut self.impacts {
            if existing.point.distance_squared(point) <= IMPACT_MERGE_DIST_SQ {
                if speed > existing.speed {
                    existing.point = point;
                    existing.normal = normal;
                    existing.speed = speed;
                }
                return;
            }
        }
        self.impacts.push(VehicleImpact { point, normal, speed });
    }

    /// Stops the body's point at `r` moving into a surface facing `n`, and rubs off its
    /// slide along it. No bounce: a vehicle is not a ball.
    fn stop_at_contact(&mut self, inv_inertia: Mat3, r: Vec3, n: Vec3) {
        let approach = self.point_vel(r).dot(n);
        if approach >= 0.0 {
            return;
        }
        if -approach >= 6.0 {
            self.record_impact(self.pos + r, n, -approach);
        }
        let push = -approach / self.give(inv_inertia, r, n);
        self.apply_impulse(inv_inertia, r, n * push);
        let point_vel = self.point_vel(r);
        let slide = point_vel - n * point_vel.dot(n);
        if let Some(along) = slide.try_normalize() {
            let grip = (slide.length() / self.give(inv_inertia, r, along)).min(HULL_FRICTION * push);
            self.apply_impulse(inv_inertia, r, -along * grip);
        }
    }

    /// Breaks the weak cubes that the leading faces of the hull are about to run into,
    /// if it is moving fast enough, and pays for each with speed.
    fn ram(&mut self, world: &mut World, palette: &Palette, dt: f32) -> Vec<(IVec3, Voxel)> {
        let mut removed = Vec::new();
        let travel = Vec3::new(self.vel.x, 0.0, self.vel.z);
        let speed = travel.length();
        if !(speed > 0.0) || !(speed >= self.spec.ram_speed) {
            return removed;
        }
        let to_local = self.rot.inverse();
        let heading = to_local * (travel / speed);
        let vel = to_local * self.vel;
        let size = world.size();
        // Only what it runs into side-on breaks: a cube must have air on the side the
        // vehicle comes from. So it ploughs through walls, banks and crater rims, but
        // flat ground it lands or slides on stays whole however hard it comes down.
        let toward = |v: f32| if v > 0.2 { 1 } else if v < -0.2 { -1 } else { 0 };
        let from = IVec3::new(-toward(travel.x / speed), 0, -toward(travel.z / speed));
        // How fast turning moves the far corners.
        let swing = self.spin.length() * self.ram_lo.abs().max(self.ram_hi.abs()).length();
        for axis in 0..3 {
            for sign in [-1.0f32, 1.0] {
                if heading[axis] * sign <= RAM_FACING {
                    continue;
                }
                // A slab at this face: a little into the hull, and out as far as the face
                // gets this tick, widened by half a cube so that nothing it will touch stays.
                let (mut lo, mut hi) = (self.ram_lo - 0.5, self.ram_hi + 0.5);
                let reach = 0.75 + ((vel[axis] * sign).max(0.0) * 1.25 + swing) * dt;
                if sign > 0.0 {
                    (lo[axis], hi[axis]) = (self.ram_hi[axis] - RAM_DEPTH, self.ram_hi[axis] + reach);
                } else {
                    (lo[axis], hi[axis]) = (self.ram_lo[axis] - reach, self.ram_lo[axis] + RAM_DEPTH);
                }
                // Never the ground it stands on.
                lo.y = lo.y.max(self.ram_lo.y);
                // The upright box of cubes around the slab.
                let (mut min, mut max) = (Vec3::MAX, Vec3::MIN);
                for i in 0..8 {
                    let corner = Vec3::new(
                        if i & 1 == 0 { lo.x } else { hi.x },
                        if i & 2 == 0 { lo.y } else { hi.y },
                        if i & 4 == 0 { lo.z } else { hi.z },
                    );
                    let p = self.pos + self.rot * corner;
                    min = min.min(p);
                    max = max.max(p);
                }
                if !min.is_finite() || !max.is_finite() {
                    continue;
                }
                let min = min.floor().max(Vec3::ZERO).min(size.as_vec3()).as_ivec3();
                let max = max.ceil().max(Vec3::ZERO).min(size.as_vec3()).as_ivec3();
                // Nearest first, so that breaking one cube bares the one behind it.
                let order = |lo: i32, hi: i32, from: i32, i: i32| if from > 0 { hi - 1 - i } else { lo + i };
                for y in min.y..max.y {
                    for iz in 0..max.z - min.z {
                        let z = order(min.z, max.z, from.z, iz);
                        // Rows of air hold nothing to break (asked as the row comes up,
                        // since breaking only ever takes cubes away).
                        if !world.row_has_solid(y, z, min.x, max.x) {
                            continue;
                        }
                        for ix in 0..max.x - min.x {
                            let cell = IVec3::new(order(min.x, max.x, from.x, ix), y, z);
                            let voxel = world.get(cell);
                            if voxel == EMPTY || !palette.breakable(voxel, self.spec.ram_power) {
                                continue;
                            }
                            let local = to_local * (cell.as_vec3() + 0.5 - self.pos);
                            if local.cmplt(lo).any() || local.cmpgt(hi).any() {
                                continue;
                            }
                            let bare = (from.x != 0 && !world.is_solid(cell + IVec3::new(from.x, 0, 0)))
                                || (from.z != 0 && !world.is_solid(cell + IVec3::new(0, 0, from.z)));
                            if !bare {
                                continue;
                            }
                            world.set(cell, EMPTY);
                            removed.push((cell, voxel));
                        }
                    }
                }
            }
        }
        if !removed.is_empty() {
            // Never more than half its speed in one tick, so ramming cannot turn it round.
            let drag = self.spec.ram_drag.max(0.0) * removed.len() as f32;
            let lost = if drag.is_finite() { drag.min(speed * 0.5) } else { speed * 0.5 };
            let keep = (speed - lost) / speed;
            self.vel.x *= keep;
            self.vel.z *= keep;
        }
        removed
    }
}

/// The share of the weight each wheel carries when the vehicle stands level: the most
/// even split that balances around the body origin.
fn weight_shares(wheels: &[WheelSpec]) -> Vec<f32> {
    let n = wheels.len();
    if n == 0 {
        return Vec::new();
    }
    // Rows (1, x, z) per wheel; solve for shares s with sum s = 1, sum s·x = 0, sum s·z = 0.
    let mut gram = Mat3::ZERO;
    for w in wheels {
        let row = Vec3::new(1.0, w.mount.x, w.mount.z);
        gram += Mat3::from_cols(row * row.x, row * row.y, row * row.z);
    }
    let even = vec![1.0 / n as f32; n];
    if !(gram.determinant().abs() > 1e-3) {
        return even;
    }
    let weights = gram.inverse() * Vec3::X;
    let shares: Vec<f32> = wheels.iter().map(|w| weights.dot(Vec3::new(1.0, w.mount.x, w.mount.z))).collect();
    if shares.iter().all(|s| s.is_finite() && *s > 0.01) {
        shares
    } else {
        even
    }
}

/// Maps a normal vector to its dominant cardinal direction index:
/// 0: +X, 1: -X, 2: +Y, 3: -Y, 4: +Z, 5: -Z.
fn cardinal_patch(n: Vec3) -> usize {
    let a = n.abs();
    let axis = if a.x >= a.y && a.x >= a.z {
        0
    } else if a.y >= a.z {
        1
    } else {
        2
    };
    axis * 2 + (n[axis] < 0.0) as usize
}

/// Whether a cube holds the vehicle up or stops it: anything solid but a plant.
fn blocks(world: &World, palette: &Palette, cell: IVec3) -> bool {
    let v = world.get(cell);
    v != EMPTY && !palette.is_passable(v)
}

/// Distance along a ray (`dir` of length 1) to the first solid cube that is not a plant
/// ([`Palette::is_passable`]), if there is one within `max`. A ray that starts inside a solid cube returns `Some(0.0)` so the wheel
/// registers full compression instead of losing ground contact. This is
/// [`crate::raycast`] without the parts a probe does not need: hundreds are cast per tick.
fn first_solid(world: &World, palette: &Palette, origin: Vec3, dir: Vec3, max: f32) -> Option<f32> {
    // Nothing is solid outside the world, and far outside it numbers stop being exact.
    let room = Vec3::splat(max.max(0.0) + 1.0);
    if !(origin.cmpge(-room).all() && origin.cmple(world.size().as_vec3() + room).all()) {
        return None;
    }
    let mut cell = origin.floor().as_ivec3();
    if blocks(world, palette, cell) {
        return Some(0.0);
    }
    let mut next = [f32::INFINITY; 3];
    let mut pace = [f32::INFINITY; 3];
    let mut step = [0i32; 3];
    for a in 0..3 {
        if dir[a] != 0.0 {
            step[a] = if dir[a] > 0.0 { 1 } else { -1 };
            let boundary = cell[a] as f32 + if dir[a] > 0.0 { 1.0 } else { 0.0 };
            next[a] = (boundary - origin[a]) / dir[a];
            pace[a] = 1.0 / dir[a].abs();
        }
    }
    // Most of the way runs through air, so the walk looks at a cube only when its 8x8x8
    // brick holds something solid, and crosses empty bricks in one go (see below). The
    // walk is otherwise the same as stepping through `next` by index, written out per
    // axis because it runs so often.
    let [mut nx, mut ny, mut nz] = next;
    let [px, py, pz] = pace;
    let [sx, sy, sz] = step;
    let mut brick = cell >> 3;
    let mut brick_empty = world.brick_is_empty(brick);
    let skip_bricks = dir.is_finite();
    // Cube faces left inside the brick along an axis, walking the way `s` points.
    let inside = |c: i32, s: i32| if s > 0 { (7 - (c & 7)) as f32 } else { (c & 7) as f32 };
    // A ray crosses at most three cube faces per unit of length.
    let mut left = (max.max(0.0) as usize) * 3 + 4;
    while left > 0 {
        if brick_empty && skip_bricks {
            // The walk takes the crossings in order of distance, so every crossing nearer
            // than `before` comes ahead of any other, whichever axis it is on. Per axis the
            // crossings come a whole `pace` apart, so stopping half a pace short of the
            // first one that leaves the brick takes exactly those that stay inside it: none
            // of them can land in a solid cube, and nothing else depends on their order.
            let mut before = max;
            if sx != 0 {
                before = before.min(nx + (inside(cell.x, sx) - 0.5) * px);
            }
            if sy != 0 {
                before = before.min(ny + (inside(cell.y, sy) - 0.5) * py);
            }
            if sz != 0 {
                before = before.min(nz + (inside(cell.z, sz) - 0.5) * pz);
            }
            let mut taken = 0;
            while nx < before {
                cell.x += sx;
                nx += px;
                taken += 1;
            }
            while ny < before {
                cell.y += sy;
                ny += py;
                taken += 1;
            }
            while nz < before {
                cell.z += sz;
                nz += pz;
                taken += 1;
            }
            debug_assert_eq!(cell >> 3, brick);
            if taken >= left {
                return None;
            }
            left -= taken;
        }
        left -= 1;
        let distance;
        if nx <= ny && nx <= nz {
            distance = nx;
            cell.x += sx;
            nx += px;
        } else if ny <= nz {
            distance = ny;
            cell.y += sy;
            ny += py;
        } else {
            distance = nz;
            cell.z += sz;
            nz += pz;
        }
        // Also ends the walk for a zero or broken direction.
        if !(distance <= max) {
            return None;
        }
        let b = cell >> 3;
        if b != brick {
            brick = b;
            brick_empty = world.brick_is_empty(b);
        }
        if !brick_empty && blocks(world, palette, cell) {
            return Some(distance);
        }
    }
    None
}

/// Probe rays covering a wheel's footprint, close enough together that no cube can
/// hide between them whichever way the wheel is turned.
fn wheel_probes(spec: &WheelSpec) -> Vec<(f32, f32)> {
    let radius = spec.radius.max(0.1);
    let width = spec.width.max(0.0);
    let reach = radius * 0.85 + PROBE_MARGIN;
    let lines = ((width / PROBE_SPACING).ceil() as i32).clamp(1, 24);
    let steps = ((2.0 * reach / PROBE_SPACING).ceil() as i32).clamp(2, 64);
    let mut probes = Vec::new();
    for line in 0..=lines {
        let across = width * (line as f32 / lines as f32 - 0.5);
        for step in 0..=steps {
            probes.push((across, reach * (2.0 * step as f32 / steps as f32 - 1.0)));
        }
    }
    probes
}

/// Groups hull points into patches of neighbours.
fn hull_patches(points: &[(Vec3, Vec3)]) -> Vec<HullPatch> {
    let mut groups: std::collections::BTreeMap<[i32; 3], Vec<u32>> = Default::default();
    for (i, &(p, _)) in points.iter().enumerate() {
        groups.entry((p / HULL_PATCH).floor().as_ivec3().to_array()).or_default().push(i as u32);
    }
    groups
        .into_values()
        .map(|indices| {
            let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
            for &i in &indices {
                lo = lo.min(points[i as usize].0);
                hi = hi.max(points[i as usize].0);
            }
            HullPatch { centre: (lo + hi) * 0.5, extent: (hi - lo) * 0.5, points: indices }
        })
        .collect()
}

/// Points over the surface of the hull box, corners and edges included.
fn hull_points(half: Vec3) -> Vec<(Vec3, Vec3)> {
    let count = |h: f32| ((2.0 * h / HULL_SPACING).ceil() as i32).clamp(1, 64);
    let (nx, ny, nz) = (count(half.x), count(half.y), count(half.z));
    let mut points = Vec::new();
    for iy in 0..=ny {
        for iz in 0..=nz {
            for ix in 0..=nx {
                if ix != 0 && ix != nx && iy != 0 && iy != ny && iz != 0 && iz != nz {
                    continue;
                }
                let t = Vec3::new(ix as f32 / nx as f32, iy as f32 / ny as f32, iz as f32 / nz as f32);
                let face = |i: i32, n: i32| if i == 0 { -1.0 } else if i == n { 1.0 } else { 0.0 };
                points.push(((t * 2.0 - 1.0) * half, Vec3::new(face(ix, nx), face(iy, ny), face(iz, nz))));
            }
        }
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::palette::UNBREAKABLE;

    const DT: f32 = 1.0 / 60.0;
    const G: f32 = -90.0;
    /// Height of the ground surface.
    const GROUND: i32 = 16;
    const BEDROCK: Voxel = 1;
    const DIRT: Voxel = 2;
    const BRICK: Voxel = 3;
    const STEEL: Voxel = 4;
    /// A plant the tractor rolls through. Unbreakable here, so ramming cannot clear it
    /// out of the way and only passing through it gets the tractor across.
    const STALK: Voxel = 5;
    /// Body origin above the ground when standing on its wheels.
    const RIDE: f32 = 13.0;

    fn palette() -> Palette {
        let mut p = Palette::new();
        p.set(BEDROCK, [60, 60, 60], UNBREAKABLE);
        p.set(DIRT, [120, 90, 50], 2);
        p.set(BRICK, [170, 70, 50], 3);
        p.set(STEEL, [200, 200, 210], UNBREAKABLE);
        p.set(STALK, [220, 190, 80], UNBREAKABLE);
        p.set_passable(STALK, true);
        p
    }

    /// Flat ground: bedrock under 12 cubes of dirt.
    fn flat(chunks_x: i32, chunks_z: i32) -> World {
        let mut w = World::new(IVec3::new(chunks_x, 2, chunks_z));
        let size = w.size();
        for y in 0..GROUND {
            for z in 0..size.z {
                for x in 0..size.x {
                    w.set(IVec3::new(x, y, z), if y < 4 { BEDROCK } else { DIRT });
                }
            }
        }
        w
    }

    fn tractor() -> VehicleSpec {
        let wheel = |x: f32, y: f32, z: f32, radius: f32, width: f32, rear: bool| WheelSpec {
            mount: Vec3::new(x, y, z),
            radius,
            width,
            rest: 4.0,
            travel: 3.0,
            driven: rear,
            steers: !rear,
        };
        VehicleSpec {
            half: Vec3::new(9.0, 9.0, 22.0),
            mass: 400.0,
            wheels: vec![
                wheel(-10.0, 0.0, 11.0, 9.0, 6.0, true),
                wheel(10.0, 0.0, 11.0, 9.0, 6.0, true),
                wheel(-8.0, -4.0, -15.0, 5.0, 4.0, false),
                wheel(8.0, -4.0, -15.0, 5.0, 4.0, false),
            ],
            top_speed: 48.0,
            reverse_speed: 22.0,
            drive_accel: 40.0,
            max_steer: 0.5,
            ram_power: 3,
            ram_speed: 8.0,
            ram_drag: 0.01,
        }
    }

    /// A tractor standing on the ground at (x, z).
    fn parked(x: f32, z: f32, yaw: f32) -> Vehicle {
        Vehicle::new(tractor(), Vec3::new(x, GROUND as f32 + RIDE, z), yaw)
    }

    const IDLE: Controls = Controls { throttle: 0.0, steer: 0.0, brake: false };
    const GAS: Controls = Controls { throttle: 1.0, steer: 0.0, brake: false };

    fn run(v: &mut Vehicle, w: &mut World, c: Controls, ticks: usize) -> Vec<(IVec3, Voxel)> {
        let p = palette();
        let mut removed = Vec::new();
        for _ in 0..ticks {
            removed.extend(v.step(w, &p, c, G, DT));
            assert!(v.is_finite(), "state went bad: {:?} {:?} {:?} {:?}", v.pos, v.rot, v.vel, v.spin);
        }
        removed
    }

    fn tilt_deg(v: &Vehicle) -> f32 {
        v.up().y.clamp(-1.0, 1.0).acos().to_degrees()
    }

    fn pitch_deg(v: &Vehicle) -> f32 {
        v.forward().y.clamp(-1.0, 1.0).asin().to_degrees()
    }

    fn roll_deg(v: &Vehicle) -> f32 {
        v.right().y.clamp(-1.0, 1.0).asin().to_degrees()
    }

    fn wheel_centre(v: &Vehicle, i: usize) -> Vec3 {
        v.wheel_matrix(i).transform_point3(Vec3::ZERO)
    }

    /// Lowest point of a wheel.
    fn wheel_bottom(v: &Vehicle, i: usize) -> Vec3 {
        wheel_centre(v, i) - v.up() * v.spec.wheels[i].radius
    }

    /// Height of the top of the ground at (x, z).
    fn surface(w: &World, x: f32, z: f32) -> f32 {
        let (x, z) = (x.floor() as i32, z.floor() as i32);
        (0..w.size().y).rev().find(|&y| w.is_solid(IVec3::new(x, y, z))).map_or(0.0, |y| y as f32 + 1.0)
    }

    /// Lowest point of the hull box.
    fn hull_bottom(v: &Vehicle) -> f32 {
        v.hull_points.iter().map(|&(p, _)| (v.pos + v.rot * p).y).fold(f32::INFINITY, f32::min)
    }

    fn hash(x: i32, z: i32, salt: u32) -> u32 {
        let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (z as u32).wrapping_mul(0x85EB_CA77) ^ salt;
        h ^= h >> 15;
        h = h.wrapping_mul(0x2C1B_3C6D);
        h ^= h >> 12;
        h = h.wrapping_mul(0x297A_2D39);
        h ^ (h >> 15)
    }

    /// Scatters bumps one or two cubes high over the ground and cuts one-cube trenches
    /// across the Z direction every 13 cubes.
    fn roughen(w: &mut World) {
        let size = w.size();
        for z in 0..size.z {
            for x in 0..size.x {
                if z % 13 == 5 {
                    w.set(IVec3::new(x, GROUND - 1, z), EMPTY);
                    w.set(IVec3::new(x, GROUND - 2, z), EMPTY);
                    continue;
                }
                let h = hash(x, z, 7);
                if h % 5 == 0 {
                    for y in 0..=((h >> 8) % 2) as i32 {
                        w.set(IVec3::new(x, GROUND + y, z), DIRT);
                    }
                }
            }
        }
    }

    /// `first_solid` as a plain walk that asks about every cube it passes.
    fn reference_first_solid(world: &World, origin: Vec3, dir: Vec3, max: f32) -> Option<f32> {
        let room = Vec3::splat(max.max(0.0) + 1.0);
        if !(origin.cmpge(-room).all() && origin.cmple(world.size().as_vec3() + room).all()) {
            return None;
        }
        let mut cell = origin.floor().as_ivec3();
        if world.is_solid(cell) {
            return Some(0.0);
        }
        let mut next = [f32::INFINITY; 3];
        let mut pace = [f32::INFINITY; 3];
        let mut step = [0i32; 3];
        for a in 0..3 {
            if dir[a] != 0.0 {
                step[a] = if dir[a] > 0.0 { 1 } else { -1 };
                let boundary = cell[a] as f32 + if dir[a] > 0.0 { 1.0 } else { 0.0 };
                next[a] = (boundary - origin[a]) / dir[a];
                pace[a] = 1.0 / dir[a].abs();
            }
        }
        for _ in 0..(max.max(0.0) as usize) * 3 + 4 {
            let a = if next[0] <= next[1] && next[0] <= next[2] {
                0
            } else if next[1] <= next[2] {
                1
            } else {
                2
            };
            let distance = next[a];
            if !(distance <= max) {
                return None;
            }
            cell[a] += step[a];
            next[a] += pace[a];
            if world.is_solid(cell) {
                return Some(distance);
            }
        }
        None
    }

    #[test]
    fn probe_walk_skipping_empty_bricks_finds_exactly_what_a_plain_walk_does() {
        let mut w = flat(2, 2);
        roughen(&mut w);
        wall(&mut w, IVec3::new(20, GROUND, 20), IVec3::new(22, GROUND + 30, 40), BRICK);
        wall(&mut w, IVec3::new(40, 50, 3), IVec3::new(41, 51, 60), STEEL);
        let mut seed = 99u32;
        let mut unit = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let size = w.size().as_vec3();
        let (mut hits, mut misses) = (0, 0);
        for i in 0..40_000 {
            let origin = Vec3::new(unit() * (size.x + 20.0) - 10.0, unit() * 70.0, unit() * (size.z + 20.0) - 10.0);
            let dir = match i % 4 {
                // Nearly straight down, like the wheel probes.
                0 => Vec3::new(unit() - 0.5, -8.0, unit() - 0.5).normalize(),
                // Exactly along an axis.
                1 => [Vec3::NEG_Y, Vec3::X, Vec3::NEG_Z, Vec3::Y][(unit() * 4.0) as usize % 4],
                // Anywhere.
                _ => (Vec3::new(unit(), unit(), unit()) - 0.5).normalize_or(Vec3::NEG_Y),
            };
            let max = unit() * 80.0;
            let want = reference_first_solid(&w, origin, dir, max);
            let got = first_solid(&w, &palette(), origin, dir, max);
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "{origin} {dir} {max}");
            if want.is_some() {
                hits += 1;
            } else {
                misses += 1;
            }
        }
        assert!(hits > 5000 && misses > 5000, "{hits} {misses}");
    }

    #[test]
    fn hull_patches_pass_over_only_points_in_open_air() {
        let mut w = flat(3, 3);
        roughen(&mut w);
        wall(&mut w, IVec3::new(30, GROUND, 30), IVec3::new(33, GROUND + 12, 60), BRICK);
        let v = parked(48.0, 48.0, 0.3);
        assert_eq!(v.hull_patches.iter().map(|p| p.points.len()).sum::<usize>(), v.hull_points.len());
        let mut seed = 5u32;
        let mut unit = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut touching = 0;
        for _ in 0..300 {
            let mut v = v.clone();
            v.pos = Vec3::new(20.0 + unit() * 56.0, GROUND as f32 + unit() * 24.0 - 4.0, 20.0 + unit() * 56.0);
            v.rot = Quat::from_euler(glam::EulerRot::YXZ, unit() * 7.0, unit() - 0.5, unit() - 0.5);
            let plain = v
                .hull_points
                .iter()
                .filter(|&&(p, _)| w.is_solid((v.pos + v.rot * p).floor().as_ivec3()))
                .count();
            assert_eq!(v.support(&w, &palette()).1, plain);
            touching += (plain > 0) as usize;
        }
        assert!(touching > 50, "{touching}");
    }

    fn wall(w: &mut World, min: IVec3, max: IVec3, v: Voxel) {
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                for x in min.x..=max.x {
                    w.set(IVec3::new(x, y, z), v);
                }
            }
        }
    }

    #[test]
    fn weight_is_shared_so_it_stands_level() {
        let v = parked(48.0, 48.0, 0.0);
        let shares: Vec<f32> = v.wheels.iter().map(|w| w.share).collect();
        assert!((shares.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!((shares[0] - shares[1]).abs() < 1e-5 && (shares[2] - shares[3]).abs() < 1e-5);
        // Rear axle is nearer the centre of mass, so it carries more.
        assert!((shares[0] * 2.0 - 15.0 / 26.0).abs() < 1e-3, "{shares:?}");
    }

    #[test]
    fn dropped_on_flat_ground_it_settles_and_sleeps() {
        let mut w = flat(3, 3);
        let mut v = parked(48.0, 48.0, 0.3);
        v.pos.y += 3.0;
        run(&mut v, &mut w, IDLE, 120);
        let (pos, rot) = (v.pos, v.rot);
        run(&mut v, &mut w, IDLE, 240);
        let (late_pos, late_rot) = (v.pos, v.rot);
        for _ in 0..60 {
            run(&mut v, &mut w, IDLE, 1);
            assert_eq!(v.pos, late_pos);
            assert_eq!(v.rot, late_rot);
        }
        assert!(v.asleep());
        assert!(v.pos.distance(pos) < 0.05, "drifted {}", v.pos.distance(pos));
        assert!(rot.angle_between(v.rot).to_degrees() < 0.5);
        assert!(tilt_deg(&v) < 0.5, "tilt {}", tilt_deg(&v));
        assert!((v.yaw() - 0.3).abs() < 0.01);
        assert!(!v.hull_touching());
        assert!(hull_bottom(&v) > GROUND as f32 + 2.0);
        for i in 0..4 {
            assert!(v.wheel_grounded(i));
            let bottom = wheel_bottom(&v, i).y;
            assert!((bottom - GROUND as f32).abs() < 0.3, "wheel {i} bottom at {bottom}");
        }
        assert!((v.pos.y - (GROUND as f32 + RIDE)).abs() < 0.3, "rides at {}", v.pos.y);
    }

    /// Tall stalks are not ground: the wheels roll through them on the soil underneath
    /// and the hull does not ride up on them.
    #[test]
    fn drives_through_a_field_of_plants_on_the_ground_beneath() {
        let mut w = flat(3, 12);
        let size = w.size();
        for z in (120..300).step_by(3) {
            for x in (2..size.x - 2).step_by(3) {
                for y in GROUND..GROUND + 30 {
                    w.set(IVec3::new(x, y, z), STALK);
                }
            }
        }
        let mut v = parked(48.0, 340.0, 0.0);
        run(&mut v, &mut w, IDLE, 30);
        let mut highest = f32::MIN;
        for tick in 0..420 {
            run(&mut v, &mut w, GAS, 1);
            highest = highest.max(v.pos.y);
            assert!(pitch_deg(&v).abs() < 4.0 && roll_deg(&v).abs() < 4.0, "tick {tick}: leaning");
        }
        let ride = GROUND as f32 + RIDE;
        assert!(highest < ride + 1.0, "rode up to {highest} on the stalks (level ride {ride})");
        assert!(v.pos.z < 110.0, "only got to z {} through the field", v.pos.z);
        assert!(w.is_solid(IVec3::new(47, GROUND, 150)), "the stalks themselves are left to the game");
    }

    #[test]
    fn full_throttle_reaches_top_speed_straight_and_level_with_rolling_wheels() {
        let mut w = flat(3, 12);
        let mut v = parked(48.0, 340.0, 0.0);
        run(&mut v, &mut w, IDLE, 60);
        let start = v.pos;
        let angles: Vec<f32> = (0..4).map(|i| v.wheel_angle(i)).collect();
        let mut fastest = 0.0f32;
        for tick in 0..300 {
            run(&mut v, &mut w, GAS, 1);
            fastest = fastest.max(v.vel.length());
            assert!(pitch_deg(&v).abs() < 4.0 && roll_deg(&v).abs() < 4.0, "tick {tick}: leaning");
            if tick == 30 {
                // 40 units/s² at full throttle, less a little while the springs take it up.
                assert!(v.speed() > 17.0 && v.speed() < 21.5, "after half a second: {}", v.speed());
            }
        }
        let top = v.spec.top_speed;
        assert!(v.speed() > 0.9 * top && v.speed() <= 1.001 * top, "cruising at {}", v.speed());
        assert!(fastest <= 1.05 * top, "peaked at {fastest}");
        let distance = start.z - v.pos.z;
        assert!(distance > 150.0, "went {distance}");
        assert!((v.pos.x - start.x).abs() < 1.0, "drifted sideways {}", v.pos.x - start.x);
        for i in 0..4 {
            let rolled = v.wheel_angle(i) - angles[i];
            let expected = distance / v.spec.wheels[i].radius;
            assert!((rolled - expected).abs() < 0.1 * expected, "wheel {i} rolled {rolled}, expected {expected}");
            assert!(v.wheel_grounded(i));
        }
    }

    #[test]
    fn coasts_to_a_stop_brakes_harder_and_reverses_capped() {
        let stop = |brake: bool| -> (f32, usize) {
            let mut w = flat(3, 12);
            let mut v = parked(48.0, 340.0, 0.0);
            run(&mut v, &mut w, GAS, 150);
            assert!(v.speed() > 40.0);
            let from = v.pos;
            let c = Controls { brake, ..IDLE };
            let mut ticks = 0;
            while !v.asleep() {
                run(&mut v, &mut w, c, 1);
                ticks += 1;
                assert!(ticks < 900, "never stopped: speed {}", v.speed());
                assert!(v.speed() > -1.0, "rolled back");
            }
            let at = v.pos;
            run(&mut v, &mut w, c, 120);
            assert_eq!(v.pos, at);
            assert!(tilt_deg(&v) < 1.0);
            (from.distance(at), ticks)
        };
        let (coast, coast_ticks) = stop(false);
        let (braked, brake_ticks) = stop(true);
        assert!(coast_ticks < 480, "coasting took {coast_ticks} ticks");
        assert!(braked < 0.5 * coast, "braking {braked} vs coasting {coast}");
        assert!(brake_ticks < coast_ticks);

        let mut w = flat(3, 12);
        let mut v = parked(48.0, 60.0, 0.0);
        let start = v.pos;
        let mut fastest = 0.0f32;
        for _ in 0..240 {
            run(&mut v, &mut w, Controls { throttle: -1.0, ..IDLE }, 1);
            fastest = fastest.max(-v.speed());
        }
        let cap = v.spec.reverse_speed;
        assert!(fastest <= 1.05 * cap && -v.speed() > 0.9 * cap, "reversing at {} (peak {fastest})", -v.speed());
        assert!(v.pos.z - start.z > 50.0 && (v.pos.x - start.x).abs() < 1.0);
        assert!(v.wheel_angle(0) < -3.0, "wheels roll backwards in reverse");
    }

    #[test]
    fn holds_on_a_slope_without_creeping() {
        // A ramp rising one cube every three along -Z.
        let mut w = flat(3, 6);
        for z in 0..150 {
            let top = GROUND + (150 - z) / 3;
            wall(&mut w, IVec3::new(0, GROUND, z), IVec3::new(95, top - 1, z), DIRT);
        }
        let mut v = parked(48.0, 100.0, 0.0);
        v.pos.y += 20.0;
        run(&mut v, &mut w, IDLE, 240);
        assert!(v.asleep(), "still moving: {:?}", v.vel);
        assert!(pitch_deg(&v) > 10.0, "pitch {}", pitch_deg(&v));
        let at = v.pos;
        run(&mut v, &mut w, Controls { brake: true, ..IDLE }, 300);
        assert_eq!(v.pos, at);
    }

    #[test]
    fn steering_turns_the_right_way_on_a_plausible_circle_without_rolling_over() {
        let turn = |steer: f32| -> (f32, f32, f32) {
            let mut w = flat(10, 10);
            let mut v = parked(160.0, 200.0, 0.0);
            run(&mut v, &mut w, Controls { throttle: 0.5, ..IDLE }, 90);
            assert!(v.yaw().abs() < 0.02);
            let c = Controls { throttle: 1.0, steer, brake: false };
            let (mut turned, mut last_yaw) = (0.0f32, v.yaw());
            let (mut path, mut last_pos) = (0.0f32, v.pos);
            let mut lowest_up = 1.0f32;
            for tick in 0..360 {
                run(&mut v, &mut w, c, 1);
                let mut d = v.yaw() - last_yaw;
                if d > std::f32::consts::PI {
                    d -= std::f32::consts::TAU;
                } else if d < -std::f32::consts::PI {
                    d += std::f32::consts::TAU;
                }
                if tick >= 60 {
                    turned += d;
                    path += v.pos.distance(last_pos);
                }
                last_yaw = v.yaw();
                last_pos = v.pos;
                lowest_up = lowest_up.min(v.up().y);
                assert!(v.vel.length() <= 1.05 * v.spec.top_speed);
            }
            // The steered wheels really are turned about the vertical; the others are not.
            let body_forward = v.forward();
            for i in 0..4 {
                let wheel_forward = v.wheel_matrix(i).transform_vector3(Quat::from_rotation_x(v.wheel_angle(i)) * Vec3::NEG_Z);
                let angle = wheel_forward.angle_between(body_forward);
                let expected = if v.spec.wheels[i].steers { v.spec.max_steer } else { 0.0 };
                assert!((angle - expected).abs() < 0.02, "wheel {i} turned {angle}");
                assert!((v.wheel_steer(i) - expected * steer).abs() < 1e-3);
            }
            (turned, path / turned.abs(), lowest_up)
        };
        let (left, left_radius, left_up) = turn(1.0);
        let (right, right_radius, right_up) = turn(-1.0);
        assert!(left > 1.0, "steer +1 should turn left (yaw up), turned {left}");
        assert!(right < -1.0, "steer -1 should turn right, turned {right}");
        assert!((left + right).abs() < 0.05 * left, "not mirrored: {left} vs {right}");
        assert!(left_radius > 30.0 && left_radius < 150.0, "turning radius {left_radius}");
        assert!((left_radius - right_radius).abs() < 0.05 * left_radius);
        assert!(left_up > 0.8 && right_up > 0.8, "leaned to {left_up} / {right_up}");
    }

    #[test]
    fn crater_under_the_front_wheels_drops_the_nose_and_it_drives_out_either_way() {
        for throttle in [1.0, -1.0] {
            let p = palette();
            let mut w = flat(3, 8);
            let mut v = parked(48.0, 150.0, 0.0);
            run(&mut v, &mut w, IDLE, 60);
            assert!(v.asleep());
            for x in [-8.0, 8.0] {
                w.carve_sphere(Vec3::new(48.0 + x, GROUND as f32, 150.0 - 15.0), 9.0, 3, &p);
            }
            run(&mut v, &mut w, IDLE, 150);
            assert!(pitch_deg(&v) < -5.0, "nose should be down, pitch {}", pitch_deg(&v));
            for i in 0..2 {
                assert!(v.wheel_grounded(i));
                assert!((wheel_bottom(&v, i).y - GROUND as f32).abs() < 1.0, "rear wheel {i} left the ground");
            }
            assert!(wheel_bottom(&v, 2).y < GROUND as f32 - 3.0, "front wheels should hang into the crater");
            assert!(v.asleep(), "still moving in the crater: {:?} {:?}", v.vel, v.spin);
            let (pos, rot) = (v.pos, v.rot);
            run(&mut v, &mut w, IDLE, 120);
            assert_eq!((v.pos, v.rot), (pos, rot));

            let start = v.pos;
            run(&mut v, &mut w, Controls { throttle, ..IDLE }, 180);
            assert!((start.z - v.pos.z) * throttle > 40.0, "throttle {throttle}: only got to {:?}", v.pos);
            run(&mut v, &mut w, IDLE, 300);
            assert!(v.asleep());
            assert!(tilt_deg(&v) < 1.0, "throttle {throttle}: ends tilted {}", tilt_deg(&v));
            assert!((v.pos.y - (GROUND as f32 + RIDE)).abs() < 0.5, "ends at height {}", v.pos.y);
        }
    }

    #[test]
    fn falls_into_a_pit_dug_under_it_and_drives_back_out() {
        let p = palette();
        let mut w = flat(3, 8);
        let mut v = parked(48.0, 150.0, 0.0);
        run(&mut v, &mut w, IDLE, 60);
        assert!(v.asleep());
        // Nine deep, with room in front of the nose for a run-up.
        w.carve_box(IVec3::new(48 - 18, GROUND - 9, 150 - 44), IVec3::new(48 + 17, GROUND, 150 + 27), 3, &p);
        let mut speeds = Vec::new();
        for _ in 0..12 {
            run(&mut v, &mut w, IDLE, 1);
            speeds.push(-v.vel.y);
        }
        assert!(speeds.windows(2).all(|s| s[1] > s[0]), "should fall faster and faster: {speeds:?}");
        assert!(speeds[11] > 12.0, "{speeds:?}");
        run(&mut v, &mut w, IDLE, 180);
        assert!(v.asleep(), "still moving in the pit: {:?} {:?}", v.vel, v.spin);
        let floor = (GROUND - 9) as f32;
        assert!((v.pos.y - (floor + RIDE)).abs() < 0.5, "landed at {}", v.pos.y);
        assert!(tilt_deg(&v) < 1.0);
        for i in 0..4 {
            assert!(v.wheel_grounded(i));
        }

        let mut removed = 0;
        for _ in 0..360 {
            removed += run(&mut v, &mut w, GAS, 1).len();
            assert!(v.up().y > 0.8 && v.vel.length() <= 1.05 * v.spec.top_speed);
            if v.pos.z < 60.0 {
                break;
            }
        }
        assert!(v.pos.z < 60.0, "stuck in the pit at {:?}", v.pos);
        assert!(removed > 0, "it has to plough through the rim");
        run(&mut v, &mut w, IDLE, 360);
        assert!(v.asleep());
        assert!(tilt_deg(&v) < 1.0 && (v.pos.y - (GROUND as f32 + RIDE)).abs() < 0.5, "ends at {:?}", v.pos);
    }

    #[test]
    fn rough_ground_keeps_it_moving_upright_with_its_wheels_on_top() {
        let mut w = flat(3, 12);
        roughen(&mut w);
        let mut v = parked(48.0, 340.0, 0.0);
        run(&mut v, &mut w, IDLE, 60);
        let start = v.pos;
        let mut most_spin = 0.0f32;
        let mut slowest = f32::INFINITY;
        for tick in 0..360 {
            let steer = if (tick / 60) % 2 == 0 { 0.15 } else { -0.15 };
            let removed = run(&mut v, &mut w, Controls { throttle: 1.0, steer, brake: false }, 1);
            assert!(removed.is_empty(), "tick {tick}: ate the ground it drives on");
            assert!(v.up().y > 0.8, "tick {tick}: tipping, up {:?}", v.up());
            assert!(v.vel.length() <= 1.05 * v.spec.top_speed, "tick {tick}: speed {}", v.vel.length());
            most_spin = most_spin.max(v.spin.length());
            if tick > 120 {
                slowest = slowest.min(v.speed());
            }
            for i in 0..4 {
                let bottom = wheel_bottom(&v, i);
                let ground = surface(&w, bottom.x, bottom.z);
                assert!(bottom.y > ground - 1.0, "tick {tick}: wheel {i} sunk {} into the ground", ground - bottom.y);
            }
        }
        assert!(most_spin < 1.5, "spun at {most_spin}");
        assert!(slowest > 0.6 * v.spec.top_speed, "slowed to {slowest}");
        assert!(start.z - v.pos.z > 180.0);
        run(&mut v, &mut w, IDLE, 420);
        assert!(v.asleep(), "does not come to rest on rough ground: {:?} {:?}", v.vel, v.spin);
    }

    #[test]
    fn unbreakable_wall_stops_it_dead() {
        let mut w = flat(3, 8);
        wall(&mut w, IVec3::new(0, GROUND, 40), IVec3::new(95, GROUND + 30, 43), STEEL);
        let mut v = parked(48.0, 180.0, 0.0);
        let face = 44.0;
        let mut impact = 0.0f32;
        let mut hit_at = None;
        for tick in 0..420 {
            let before = v.speed();
            let removed = run(&mut v, &mut w, GAS, 1);
            assert!(removed.is_empty());
            let nose = v.pos.z - v.spec.half.z;
            assert!(nose > face - 1.0, "tick {tick}: nose {} cubes into the wall", face - nose);
            if hit_at.is_none() && v.hull_touching() {
                hit_at = Some(tick);
                impact = before;
            }
            if hit_at.is_some() {
                assert!(v.speed() > -0.3 * impact, "tick {tick}: bounced back at {}", v.speed());
                assert!(v.up().y > 0.95, "tick {tick}: reared up");
            }
        }
        assert!(impact > 40.0, "hit at {impact}");
        assert!(v.vel.length() < 0.5 && v.spin.length() < 0.05, "pushing at the wall: {:?} {:?}", v.vel, v.spin);
        assert!((v.pos.z - v.spec.half.z - face).abs() < 1.0);
        run(&mut v, &mut w, IDLE, 120);
        assert!(v.asleep());
        assert!(tilt_deg(&v) < 1.0);
        assert!(w.is_solid(IVec3::new(48, GROUND + 10, 43)));
    }

    #[test]
    fn breakable_wall_is_smashed_at_speed_but_not_from_a_standstill() {
        let build = || {
            let mut w = flat(3, 8);
            wall(&mut w, IVec3::new(0, GROUND, 60), IVec3::new(95, GROUND + 19, 62), BRICK);
            w
        };
        let count = |w: &World| {
            let mut n = 0;
            for y in GROUND..GROUND + 20 {
                for z in 60..=62 {
                    for x in 0..96 {
                        n += w.is_solid(IVec3::new(x, y, z)) as usize;
                    }
                }
            }
            n
        };
        let mut w = build();
        let whole = count(&w);
        let mut v = parked(48.0, 180.0, 0.0);
        let mut removed = Vec::new();
        let mut before_wall = 0.0;
        let mut slowest = f32::INFINITY;
        for _ in 0..360 {
            if v.pos.z - v.spec.half.z > 66.0 {
                before_wall = v.speed();
            }
            let broke = run(&mut v, &mut w, GAS, 1);
            for &(p, voxel) in &broke {
                assert_eq!(voxel, BRICK);
                assert!(!w.is_solid(p));
            }
            removed.extend(broke);
            assert!(v.speed() > 0.0, "ramming turned it round");
            if v.pos.z - v.spec.half.z <= 66.0 {
                slowest = slowest.min(v.speed());
            }
            assert!(v.up().y > 0.95);
            if v.pos.z + v.spec.half.z < 58.0 {
                break;
            }
        }
        assert!(v.pos.z + v.spec.half.z < 58.0, "did not get through: {:?}", v.pos);
        assert!(before_wall > 40.0);
        assert!(slowest < before_wall - 3.0, "the wall cost no speed: {before_wall} -> {slowest}");
        assert!(slowest > 0.4 * before_wall, "the wall cost too much: {before_wall} -> {slowest}");
        assert!(removed.len() > 300, "broke only {}", removed.len());
        assert_eq!(whole - count(&w), removed.len(), "reported cubes must be exactly the removed ones");
        let mut unique = removed.iter().map(|&(p, _)| (p.x, p.y, p.z)).collect::<Vec<_>>();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), removed.len());
        // The hole is no wider than the wheels plus a cube or so each side, and stops
        // short of the ground: what is left is low enough to drive over.
        assert!(removed.iter().all(|&(p, _)| (p.x as f32 + 0.5 - 48.0).abs() < 15.0 && p.y >= GROUND + 2));
        assert!(removed.iter().any(|&(p, _)| p.y == GROUND + 2));
        assert_eq!(surface(&w, 48.0, 100.0), GROUND as f32, "ground it drove over is untouched");

        // Nose against the wall, then full throttle: too slow to break anything.
        let mut w = build();
        let mut v = parked(48.0, 63.0 + 22.0 + 0.2, 0.0);
        let removed = run(&mut v, &mut w, GAS, 240);
        assert!(removed.is_empty() && count(&w) == whole);
        assert!(v.pos.z > 63.0 + 22.0 - 1.0 && v.vel.length() < 0.5);
    }

    #[test]
    fn landing_on_its_roof_or_side_comes_to_rest_and_place_rights_it() {
        let cases = [
            (Vec3::Z, 3.1f32, 1.0),
            (Vec3::Z, 3.1, 0.0),
            (Vec3::Z, 1.5, 0.0),
            (Vec3::X, 1.4, 0.0),
            (Vec3::X, -1.7, 0.0),
            (Vec3::new(0.6, 0.0, 0.8), 2.4, 0.0),
        ];
        for (axis, angle, throttle) in cases {
            let mut w = flat(4, 4);
            let mut v = parked(64.0, 64.0, 0.0);
            v.pos.y += 25.0;
            v.rot = Quat::from_axis_angle(axis.normalize(), angle);
            v.vel = Vec3::new(6.0, 0.0, -9.0);
            v.spin = Vec3::new(0.5, 0.3, -0.4);
            let mut asleep_at = None;
            for tick in 0..600 {
                run(&mut v, &mut w, Controls { throttle, steer: 0.5, brake: false }, 1);
                assert!(v.vel.length() < 80.0 && v.spin.length() <= MAX_SPIN + 1e-3);
                assert!(v.pos.y > GROUND as f32 && v.pos.y < GROUND as f32 + 60.0, "tick {tick}: at {:?}", v.pos);
                if v.asleep() && asleep_at.is_none() {
                    asleep_at = Some(tick);
                }
            }
            assert!(v.asleep(), "{axis:?} {angle}: not at rest: {:?} {:?} up {:?}", v.vel, v.spin, v.up());
            assert!(asleep_at.unwrap() < 420, "{axis:?} {angle}: took {asleep_at:?} ticks to lie still");
            if throttle != 0.0 {
                assert!(v.up().y < 0.0, "the powered case is meant to stay on its roof");
            }

            v.place(Vec3::new(64.0, GROUND as f32 + RIDE, 64.0), 1.0);
            assert_eq!((v.vel, v.spin), (Vec3::ZERO, Vec3::ZERO));
            assert!((v.up() - Vec3::Y).length() < 1e-6 && (v.yaw() - 1.0).abs() < 1e-5 && !v.asleep());
            run(&mut v, &mut w, IDLE, 120);
            assert!(v.asleep() && tilt_deg(&v) < 0.5 && v.pos.distance(Vec3::new(64.0, GROUND as f32 + RIDE, 64.0)) < 0.3);
        }
    }

    #[test]
    fn steel_kerbs_are_ridden_over_without_being_thrown() {
        // (height, how much of the path it spans from the right)
        for (height, from_x) in [(2, 0), (3, 0), (4, 0), (3, 50), (4, 44)] {
            let mut w = flat(3, 12);
            wall(&mut w, IVec3::new(from_x, GROUND, 150), IVec3::new(95, GROUND + height - 1, 153), STEEL);
            let mut v = parked(48.0, 340.0, 0.0);
            let mut highest = 0.0f32;
            for tick in 0..360 {
                let removed = run(&mut v, &mut w, GAS, 1);
                assert!(removed.is_empty());
                assert!(v.up().y > 0.9, "kerb {height} from {from_x}, tick {tick}: thrown over, up {:?}", v.up());
                assert!(v.vel.length() <= 1.05 * v.spec.top_speed + 2.0, "kerb {height}: speed {}", v.vel.length());
                assert!(v.spin.length() < 2.0, "kerb {height} from {from_x}, tick {tick}: spin {:?}", v.spin);
                highest = highest.max(v.pos.y);
            }
            assert!(v.pos.z < 100.0, "kerb {height} from {from_x}: stuck at {:?}", v.pos);
            assert!(highest < GROUND as f32 + RIDE + height as f32 + 2.5, "kerb {height}: flew to {highest}");
            run(&mut v, &mut w, IDLE, 240);
            assert!(v.asleep() && tilt_deg(&v) < 1.0);
        }
    }

    #[test]
    fn drives_off_a_ledge_and_lands_on_its_wheels() {
        let mut w = flat(3, 12);
        wall(&mut w, IVec3::new(0, GROUND, 200), IVec3::new(95, GROUND + 11, 383), DIRT);
        let mut v = Vehicle::new(tractor(), Vec3::new(48.0, GROUND as f32 + 12.0 + RIDE, 300.0), 0.0);
        let mut airborne = 0;

        for tick in 0..300 {
            run(&mut v, &mut w, GAS, 1);
            airborne += (0..4).all(|i| !v.wheel_grounded(i)) as usize;
            assert!(v.up().y > 0.8, "tick {tick}: up {:?}", v.up());
            assert!(v.vel.length() < 75.0 && v.spin.length() < 2.5, "tick {tick}: {:?} {:?}", v.vel, v.spin);
            // Nose first into flat ground: it must land on it, not dig into it.
            assert!(hull_bottom(&v) > GROUND as f32 - 0.5, "tick {tick}: hull under the ground");
        }
        assert!(airborne > 0 || v.pos.z < 150.0);
        assert!(v.pos.z < 150.0 && v.speed() > 30.0, "should drive on after landing: {:?} {}", v.pos, v.speed());
        run(&mut v, &mut w, IDLE, 300);
        assert!(v.asleep() && tilt_deg(&v) < 1.0 && (v.pos.y - (GROUND as f32 + RIDE)).abs() < 0.5);
    }

    #[test]
    fn gets_out_of_a_field_of_craters_from_a_standstill() {
        let p = palette();
        for throttle in [1.0, -1.0] {
            let mut w = flat(4, 12);
            let mut state = 17u32;
            for _ in 0..14 {
                state = hash(state as i32, 3, 5);
                let x = 40.0 + (state % 48) as f32;
                let z = 160.0 + ((state >> 8) % 60) as f32;
                w.carve_sphere(Vec3::new(x, GROUND as f32 + 1.0, z), 9.0, 3, &p);
            }
            let mut v = Vehicle::new(tractor(), Vec3::new(64.0, GROUND as f32 + RIDE, 190.0), 0.0);
            run(&mut v, &mut w, IDLE, 240);
            assert!(v.asleep(), "does not settle among the craters: {:?} {:?}", v.vel, v.spin);
            assert!(v.pos.y < GROUND as f32 + RIDE - 1.0, "it was meant to sink in, at {:?}", v.pos);
            for tick in 0..300 {
                run(&mut v, &mut w, Controls { throttle, ..IDLE }, 1);
                assert!(v.up().y > 0.7, "tick {tick}: up {:?}", v.up());
                if (190.0 - v.pos.z) * throttle > 85.0 {
                    break;
                }
            }
            assert!((190.0 - v.pos.z) * throttle > 80.0, "throttle {throttle}: stuck at {:?}", v.pos);
            run(&mut v, &mut w, IDLE, 300);
            assert!(v.asleep() && tilt_deg(&v) < 1.0, "throttle {throttle}: ends tilted {}", tilt_deg(&v));
        }
    }

    #[test]
    fn other_tick_lengths_settle_too() {
        let p = palette();
        for dt in [1.0 / 30.0, 1.0 / 120.0, 1.0 / 144.0] {
            let mut w = flat(3, 8);
            let mut v = parked(48.0, 220.0, 0.0);
            v.pos.y += 3.0;
            for _ in 0..(2.0 / dt) as usize {
                v.step(&mut w, &p, IDLE, G, dt);
            }
            assert!(v.asleep(), "dt {dt}: {:?}", v.vel);
            assert!(tilt_deg(&v) < 0.5 && (v.pos.y - (GROUND as f32 + RIDE)).abs() < 0.3, "dt {dt}: {:?}", v.pos);
            for _ in 0..(3.0 / dt) as usize {
                v.step(&mut w, &p, GAS, G, dt);
            }
            assert!(v.speed() > 0.9 * v.spec.top_speed && v.speed() < 1.01 * v.spec.top_speed, "dt {dt}: {}", v.speed());
            assert!(tilt_deg(&v) < 1.0 && (v.pos.x - 48.0).abs() < 1.0);
        }
    }

    /// Rough ground with steel and brick walls on it.
    fn obstacle_course() -> World {
        let mut w = flat(6, 6);
        roughen(&mut w);
        wall(&mut w, IVec3::new(30, GROUND, 30), IVec3::new(160, GROUND + 25, 33), STEEL);
        wall(&mut w, IVec3::new(30, GROUND, 30), IVec3::new(33, GROUND + 25, 160), STEEL);
        wall(&mut w, IVec3::new(60, GROUND, 110), IVec3::new(130, GROUND + 14, 112), BRICK);
        wall(&mut w, IVec3::new(120, GROUND, 50), IVec3::new(122, GROUND + 8, 100), BRICK);
        wall(&mut w, IVec3::new(80, GROUND, 70), IVec3::new(84, GROUND + 3, 74), STEEL);
        w
    }

    fn random_drive(ticks: usize, seed: u32) -> Vehicle {
        let p = palette();
        let mut w = obstacle_course();
        let mut v = parked(96.0, 140.0, 0.4);
        let mut state = seed;
        let mut c = IDLE;
        for tick in 0..ticks {
            if tick % 20 == 0 {
                state = hash(state as i32, tick as i32, 99);
                c = Controls {
                    throttle: [1.0, 1.0, -1.0, 0.0, 0.6][(state % 5) as usize],
                    steer: ((state >> 8) % 201) as f32 / 100.0 - 1.0,
                    brake: (state >> 20) % 7 == 0,
                };
            }
            v.step(&mut w, &p, c, G, DT);
            assert!(v.is_finite(), "tick {tick}: {:?} {:?} {:?} {:?}", v.pos, v.rot, v.vel, v.spin);
            assert!(v.vel.length() <= MAX_SPEED + 1e-3 && v.spin.length() <= MAX_SPIN + 1e-3);
            for i in 0..4 {
                assert!(v.wheel_matrix(i).is_finite() && v.wheel_angle(i).is_finite());
            }
            // Nothing here should throw it about or tip it over.
            assert!(v.up().y > 0.5 && v.spin.length() < 4.0, "tick {tick}: up {:?} spin {:?}", v.up(), v.spin);
            assert!(v.vel.length() <= 1.05 * v.spec.top_speed + 5.0, "tick {tick}: speed {}", v.vel.length());
            assert!(v.pos.y < GROUND as f32 + RIDE + 10.0, "tick {tick}: flew to {:?}", v.pos);
            if v.pos.y < -40.0 {
                // Drove off the edge of the world.
                v.place(Vec3::new(96.0, GROUND as f32 + RIDE + 2.0, 140.0), 0.4);
            }
        }
        v
    }

    #[test]
    fn same_inputs_give_bit_identical_results() {
        let (a, b) = (random_drive(600, 5), random_drive(600, 5));
        assert_eq!(a.pos.to_array().map(f32::to_bits), b.pos.to_array().map(f32::to_bits));
        assert_eq!(a.rot.to_array().map(f32::to_bits), b.rot.to_array().map(f32::to_bits));
        assert_eq!(a.vel.to_array().map(f32::to_bits), b.vel.to_array().map(f32::to_bits));
        assert_eq!(a.spin.to_array().map(f32::to_bits), b.spin.to_array().map(f32::to_bits));
        for i in 0..4 {
            assert_eq!(a.wheel_angle(i).to_bits(), b.wheel_angle(i).to_bits());
        }
        assert!(a.pos.distance(Vec3::new(96.0, GROUND as f32 + RIDE, 140.0)) > 5.0, "it should have gone somewhere");
    }

    #[test]
    fn a_minute_of_random_driving_stays_finite() {
        for seed in [1, 2, 3] {
            random_drive(3600, seed);
        }
    }

    #[test]
    fn bad_inputs_do_not_poison_it() {
        let p = palette();
        let mut w = flat(3, 3);
        let mut v = parked(48.0, 48.0, 0.0);
        v.step(&mut w, &p, Controls { throttle: f32::NAN, steer: f32::INFINITY, brake: false }, G, DT);
        v.step(&mut w, &p, GAS, f32::NAN, DT);
        v.step(&mut w, &p, GAS, G, f32::NAN);
        v.step(&mut w, &p, GAS, G, 0.0);
        v.step(&mut w, &p, GAS, G, 5.0);
        assert!(v.is_finite());
        v.vel = Vec3::splat(f32::NAN);
        v.rot = Quat::from_xyzw(f32::NAN, 0.0, 0.0, 1.0);
        v.step(&mut w, &p, GAS, G, DT);
        assert!(v.is_finite() && v.matrix().is_finite());
        v.vel = Vec3::new(1e30, -1e30, 1e30);
        v.spin = Vec3::splat(1e20);
        run(&mut v, &mut w, GAS, 10);
        // A vehicle with no wheels at all is just a box.
        let mut sled = Vehicle::new(VehicleSpec { wheels: Vec::new(), ..tractor() }, Vec3::new(48.0, 40.0, 48.0), 0.0);
        run(&mut sled, &mut w, GAS, 240);
        assert!(sled.asleep() && (hull_bottom(&sled) - GROUND as f32).abs() < 0.6);
    }

    #[test]
    fn wheel_matrix_follows_suspension_steer_and_roll() {
        let mut w = flat(3, 8);
        let mut v = parked(48.0, 200.0, 0.7);
        v.pos.y += 6.0;
        let mut seen_lengths = Vec::new();
        for tick in 0..240 {
            let before: Vec<Vec3> = (0..4).map(|i| v.wheel_matrix(i).transform_point3(Vec3::Y * 2.0)).collect();
            let angles: Vec<f32> = (0..4).map(|i| v.wheel_angle(i)).collect();
            run(&mut v, &mut w, Controls { throttle: 1.0, steer: 0.4, brake: false }, 1);
            for i in 0..4 {
                let spec = v.spec.wheels[i];
                let length = v.wheel_length(i);
                assert!(length >= spec.rest - spec.travel - 1e-4 && length <= spec.rest + spec.travel + 1e-4);
                let expected = v.pos + v.rot * spec.mount - v.up() * length;
                assert!(wheel_centre(&v, i).distance(expected) < 1e-3);
                // The axle stays level with the body and turns only with the steering.
                let axle = v.wheel_matrix(i).transform_vector3(Vec3::X);
                assert!((axle.length() - 1.0).abs() < 1e-4 && axle.dot(v.up()).abs() < 1e-4);
                assert!((axle.angle_between(v.right()) - v.wheel_steer(i).abs()).abs() < 1e-3);
                if tick > 60 {
                    // A point on the rim goes round as the wheel rolls.
                    let rim = v.wheel_matrix(i).transform_point3(Vec3::Y * 2.0);
                    assert!(v.wheel_angle(i) > angles[i], "wheel {i} is not rolling");
                    assert!((rim - wheel_centre(&v, i)).length() > 1.99);
                    assert!(rim.distance(before[i]) > 0.05);
                }
            }
            seen_lengths.push(v.wheel_length(0));
        }
        // Hanging in the air the suspension is fully extended, on landing it compresses.
        let (min, max) = seen_lengths.iter().fold((f32::MAX, f32::MIN), |(a, b), &l| (a.min(l), b.max(l)));
        assert!(max > 6.9 && min < 4.0, "lengths ranged {min}..{max}");
        // Rolling forward takes the top of the wheel forward.
        let mut still = parked(48.0, 200.0, 0.0);
        still.wheels[0].angle = 0.3;
        let top = still.wheel_matrix(0).transform_point3(Vec3::Y) - wheel_centre(&still, 0);
        assert!(top.z < -0.2 && top.y > 0.9);
    }

    #[test]
    fn driven_wheels_spin_up_in_the_air() {
        let mut w = World::new(IVec3::new(2, 2, 2));
        let mut v = Vehicle::new(tractor(), Vec3::new(32.0, 40.0, 32.0), 0.0);
        let p = palette();
        for _ in 0..30 {
            v.step(&mut w, &p, GAS, 0.0, DT);
        }
        assert!(!v.wheel_grounded(0) && v.wheel_angle(0) > 1.0 && v.wheel_angle(2) == 0.0);
        assert_eq!(v.vel, Vec3::ZERO);
    }

    #[test]
    fn step_cost() {
        let p = palette();
        let mut w = obstacle_course();
        let mut v = parked(96.0, 140.0, 0.4);
        let started = std::time::Instant::now();
        let ticks = 2000;
        for tick in 0..ticks {
            let steer = if (tick / 90) % 2 == 0 { 0.6 } else { -0.3 };
            v.step(&mut w, &p, Controls { throttle: 1.0, steer, brake: false }, G, DT);
        }
        let each = started.elapsed().as_secs_f64() * 1e6 / ticks as f64;
        println!("vehicle step: {each:.1} µs average over {ticks} ticks");
    }

    #[test]
    #[ignore]
    fn trace() {
        let which = std::env::var("TRACE").unwrap_or_default();
        let p = palette();
        let show = |tick: usize, v: &Vehicle, note: &str| {
            println!(
                "{tick:4} pos {:7.2} {:6.2} {:7.2} vel {:6.2} {:6.2} {:6.2} spin {:5.2} {:5.2} {:5.2} pitch {:6.2} roll {:6.2} len {:.2} {:.2} {:.2} {:.2} g {}{}{}{} hull {} {} {note}",
                v.pos.x, v.pos.y, v.pos.z, v.vel.x, v.vel.y, v.vel.z, v.spin.x, v.spin.y, v.spin.z,
                pitch_deg(v), roll_deg(v),
                v.wheel_length(0), v.wheel_length(1), v.wheel_length(2), v.wheel_length(3),
                v.wheel_grounded(0) as u8, v.wheel_grounded(1) as u8, v.wheel_grounded(2) as u8, v.wheel_grounded(3) as u8,
                v.hull_contacts, if v.asleep() { "zz" } else { "" },
            );
        };
        match which.as_str() {
            "wall" => {
                let mut w = flat(3, 8);
                wall(&mut w, IVec3::new(0, GROUND, 60), IVec3::new(95, GROUND + 19, 62), BRICK);
                let mut v = parked(48.0, 180.0, 0.0);
                for tick in 0..260 {
                    let n = v.step(&mut w, &p, GAS, G, DT).len();
                    if tick > 150 {
                        show(tick, &v, &format!("broke {n}"));
                    }
                }
            }
            "pit" => {
                let mut w = flat(3, 8);
                let mut v = parked(48.0, 150.0, 0.0);
                run(&mut v, &mut w, IDLE, 60);
                w.carve_box(IVec3::new(48 - 18, GROUND - 9, 150 - 44), IVec3::new(48 + 17, GROUND, 150 + 27), 3, &p);
                for tick in 0..500 {
                    let c = if tick < 180 { IDLE } else { GAS };
                    let n = v.step(&mut w, &p, c, G, DT).len();
                    show(tick, &v, &format!("broke {n}"));
                }
            }
            "crater" => {
                let dir: f32 = std::env::var("DIR").ok().and_then(|d| d.parse().ok()).unwrap_or(1.0);
                let mut w = flat(3, 8);
                let mut v = parked(48.0, 150.0, 0.0);
                run(&mut v, &mut w, IDLE, 60);
                for x in [-8.0, 8.0] {
                    w.carve_sphere(Vec3::new(48.0 + x, GROUND as f32, 150.0 - 15.0), 9.0, 3, &p);
                }
                for tick in 0..600 {
                    let c = if tick < 150 || tick > 330 { IDLE } else { Controls { throttle: dir, ..IDLE } };
                    let n = v.step(&mut w, &p, c, G, DT).len();
                    show(tick, &v, &format!("broke {n}"));
                }
            }
            "kerb" => {
                let height: i32 = std::env::var("H").ok().and_then(|d| d.parse().ok()).unwrap_or(3);
                let half: i32 = std::env::var("HALF").ok().and_then(|d| d.parse().ok()).unwrap_or(0);
                let mut w = flat(3, 12);
                wall(&mut w, IVec3::new(if half != 0 { 50 } else { 0 }, GROUND, 150), IVec3::new(95, GROUND + height - 1, 153), STEEL);
                let mut v = parked(48.0, 340.0, 0.0);
                for tick in 0..3600 {
                    v.step(&mut w, &p, GAS, G, DT);
                    if tick > 238 && tick % 400 == 0 {
                        show(tick, &v, "");
                    }
                }
            }
            "end" => {
                let mut w = flat(4, 4);
                let mut v = parked(64.0, 64.0, 0.0);
                v.pos.y += 25.0;
                v.rot = Quat::from_axis_angle(Vec3::X, 1.4);
                v.vel = Vec3::new(6.0, 0.0, -9.0);
                v.spin = Vec3::new(0.5, 0.3, -0.4);
                for tick in 0..600 {
                    v.step(&mut w, &p, Controls { throttle: 0.0, steer: 0.5, brake: false }, G, DT);
                    show(tick, &v, &format!("up {:?}", v.up()));
                }
            }
            _ => {}
        }
    }
}
