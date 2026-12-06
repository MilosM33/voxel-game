//! Wreck Yard: a voxel farm world where everything is built from small cubes and all of it
//! breaks. Shoot it, blow it up, or drive the high-detail tractor through it.
//!
//! On foot: W A S D walk, Space jump, mouse aim, 1-5 or Q switch weapons, left button fire,
//! right button or G throw a grenade (right button or F detonates planted C4), E climb into
//! the tractor when close. In the tractor: W S drive, A D steer, E get out. R rebuilds the farm.

mod models;
mod palette;
mod yard;

use voxel_engine::{
    overlaps_solid, raycast, step_body, Body, Config, Controls, Engine, Game, KeyCode, Mat4, ModelId,
    MouseButton, Transform, Vec3, Vehicle, VehicleSpec, WheelSpec, World,
};

const GRAVITY: f32 = -90.0;
const PLAYER_HALF: Vec3 = Vec3::new(2.5, 9.0, 2.5);
const WALK_SPEED: f32 = 40.0;
const JUMP_SPEED: f32 = 34.0;
const CAMERA_ON_FOOT: f32 = 40.0;
const CAMERA_DRIVING: f32 = 80.0;
/// How far above the head the camera looks, so the character does not hide the crosshair.
const CAMERA_RISE: f32 = 9.0;

const BULLET_POWER: u8 = 2;
const BULLET_RADIUS: f32 = 1.7;
const BULLET_REACH: f32 = 420.0;
const SHOT_GAP: f32 = 0.11;

const SHOTGUN_POWER: u8 = 2;
const SHOTGUN_RADIUS: f32 = 1.6;
const SHOTGUN_GAP: f32 = 0.55;

const ROCKET_POWER: u8 = 3;
const ROCKET_RADIUS: f32 = 14.0;
const ROCKET_SPEED: f32 = 140.0;
const ROCKET_GAP: f32 = 0.8;
const ROCKET_LIFE: f32 = 5.0;

const C4_POWER: u8 = 3;
const C4_RADIUS: f32 = 16.0;
const C4_SPEED: f32 = 55.0;
const C4_GAP: f32 = 0.45;

const RAILGUN_POWER: u8 = 3;
const RAILGUN_RADIUS: f32 = 2.4;
const RAILGUN_RANGE: f32 = 160.0;
const RAILGUN_GAP: f32 = 0.9;

const GRENADE_POWER: u8 = 3;
const GRENADE_RADIUS: f32 = 9.0;
const GRENADE_FUSE: f32 = 2.5;
const GRENADE_GAP: f32 = 0.5;
const GRENADE_THROW: f32 = 85.0;

/// Half the tractor's overall size: 21 wide, 29 tall, 36 long.
const TRACTOR_HALF: Vec3 = Vec3::new(10.5, 14.5, 18.0);
/// Height of the vehicle's rigid-body origin (centre of the hull box) above the ground
/// when standing on its wheels: the hull spans y = 5..26 of the model.
const BODY_ORIGIN_Y: f32 = 15.5;
const TRACTOR_HULL_HALF: Vec3 = Vec3::new(9.5, 10.5, 18.0);
const TRACTOR_DAMAGE_GAP: f32 = 0.12;
const TRACTOR_MASS: f32 = 400.0;
const WHEEL_REST: f32 = 3.5;
const WHEEL_TRAVEL: f32 = 2.5;
/// Enough for wood, brick, stone and earth: a tractor that has sunk into a grenade
/// crater ploughs its way back out.
const TRACTOR_POWER: u8 = 3;
/// Slower than this the tractor just bumps into things.
const RAM_SPEED: f32 = 8.0;
const TRACTOR_TOP_SPEED: f32 = 48.0;
const TRACTOR_REVERSE_SPEED: f32 = 22.0;
const TRACTOR_PUSH: f32 = 40.0;
const TRACTOR_MAX_STEER: f32 = 0.5;
/// Speed lost per cube knocked out.
const RAM_DRAG: f32 = 0.008;
const ENTER_REACH: f32 = 36.0;
/// Below this the tractor has fallen out of the world and is put back.
const LOST_BELOW: f32 = -30.0;
/// Real seconds for a full 24-hour day (~10 minutes).
const DAY_LENGTH: f32 = 600.0;
/// Hours per second moved while `[` or `]` is held.
const CLOCK_SPEED: f32 = 4.0;

#[derive(Clone, Copy)]
struct Parts {
    person: ModelId,
    gun: ModelId,
    tractor: ModelId,
    wheels: [ModelId; 4],
    wheel_half_grids: [Vec3; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Weapon {
    Rifle,
    Shotgun,
    RocketLauncher,
    C4,
    Railgun,
}

impl Weapon {
    fn next(self) -> Self {
        match self {
            Weapon::Rifle => Weapon::Shotgun,
            Weapon::Shotgun => Weapon::RocketLauncher,
            Weapon::RocketLauncher => Weapon::C4,
            Weapon::C4 => Weapon::Railgun,
            Weapon::Railgun => Weapon::Rifle,
        }
    }

    fn cooldown(self) -> f32 {
        match self {
            Weapon::Rifle => SHOT_GAP,
            Weapon::Shotgun => SHOTGUN_GAP,
            Weapon::RocketLauncher => ROCKET_GAP,
            Weapon::C4 => C4_GAP,
            Weapon::Railgun => RAILGUN_GAP,
        }
    }

    fn model(self) -> voxel_engine::VoxelGrid {
        match self {
            Weapon::Rifle => models::gun(),
            Weapon::Shotgun => models::shotgun(),
            Weapon::RocketLauncher => models::rocket_launcher(),
            Weapon::C4 => models::c4_detonator(),
            Weapon::Railgun => models::railgun(),
        }
    }

    fn hold_pivot(self) -> Vec3 {
        match self {
            Weapon::Rifle => Vec3::new(1.0, 1.5, 9.0),
            Weapon::Shotgun => Vec3::new(1.5, 1.5, 10.0),
            Weapon::RocketLauncher => Vec3::new(2.0, 2.0, 10.0),
            Weapon::C4 => Vec3::new(1.5, 1.5, 2.5),
            Weapon::Railgun => Vec3::new(1.5, 1.5, 11.0),
        }
    }
}

struct Grenade {
    body: Body,
    model: ModelId,
    fuse: f32,
}

struct Rocket {
    pos: Vec3,
    vel: Vec3,
    model: ModelId,
    life: f32,
}

#[derive(Clone, Copy)]
enum C4Anchor {
    Flying(Body),
    World(Vec3),
    /// Stuck to the tractor in tractor-local space (relative to `tractor.matrix()`).
    Tractor(Vec3),
}

struct C4Charge {
    anchor: C4Anchor,
    model: ModelId,
    age: f32,
}

fn fmt_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{}k", (n + 500) / 1_000)
    } else {
        format!("{n}")
    }
}

fn tractor_start_pos() -> Vec3 {
    yard::tractor_start() + Vec3::Y * BODY_ORIGIN_Y
}

fn tractor_spec() -> VehicleSpec {
    let wheels = models::WHEELS
        .iter()
        .map(|&(centre, rear, _)| WheelSpec {
            mount: Vec3::new(centre.x, centre.y - BODY_ORIGIN_Y + WHEEL_REST, centre.z),
            radius: if rear { models::REAR_WHEEL_RADIUS } else { models::FRONT_WHEEL_RADIUS },
            width: if rear { models::REAR_WHEEL_WIDTH } else { models::FRONT_WHEEL_WIDTH },
            rest: WHEEL_REST,
            travel: WHEEL_TRAVEL,
            driven: rear,
            steers: !rear,
        })
        .collect();
    VehicleSpec {
        half: TRACTOR_HULL_HALF,
        mass: TRACTOR_MASS,
        wheels,
        top_speed: TRACTOR_TOP_SPEED,
        reverse_speed: TRACTOR_REVERSE_SPEED,
        drive_accel: TRACTOR_PUSH,
        max_steer: TRACTOR_MAX_STEER,
        ram_power: TRACTOR_POWER,
        ram_speed: RAM_SPEED,
        ram_drag: RAM_DRAG,
    }
}

fn new_tractor() -> Vehicle {
    Vehicle::new(tractor_spec(), tractor_start_pos(), 0.0)
}

struct WreckYard {
    parts: Option<Parts>,
    player: Body,
    tractor: Vehicle,
    driving: bool,
    weapon: Weapon,
    grenades: Vec<Grenade>,
    rockets: Vec<Rocket>,
    c4_charges: Vec<C4Charge>,
    shot_wait: f32,
    grenade_wait: f32,
    tractor_damage_wait: f32,
    /// Cubes knocked out of the farm so far.
    wrecked: usize,
}

fn config() -> Config {
    Config { title: "Wreck Yard".into(), world_chunks: yard::WORLD_CHUNKS, debris_cap: 5000 }
}

impl WreckYard {
    fn new() -> Self {
        Self {
            parts: None,
            player: new_player(),
            tractor: new_tractor(),
            driving: false,
            weapon: Weapon::Rifle,
            grenades: Vec::new(),
            rockets: Vec::new(),
            c4_charges: Vec::new(),
            shot_wait: 0.0,
            grenade_wait: 0.0,
            tractor_damage_wait: 0.0,
            wrecked: 0,
        }
    }

    fn parts(&self) -> Parts {
        self.parts.expect("init runs before anything else")
    }

    fn select_weapon(&mut self, engine: &mut Engine, weapon: Weapon) {
        if self.weapon == weapon {
            return;
        }
        self.weapon = weapon;
        let parts = self.parts();
        engine.edit_model(parts.gun, |grid| *grid = weapon.model());
    }

    /// Puts the farm, the tractor and the player back as they were.
    fn restart(&mut self, engine: &mut Engine) {
        let mut world = World::new(yard::WORLD_CHUNKS);
        yard::build(&mut world);
        engine.replace_world(world);
        for grenade in self.grenades.drain(..) {
            engine.remove_model(grenade.model);
        }
        for rocket in self.rockets.drain(..) {
            engine.remove_model(rocket.model);
        }
        for charge in self.c4_charges.drain(..) {
            engine.remove_model(charge.model);
        }
        let parts = self.parts();
        engine.edit_model(parts.tractor, |grid| *grid = models::tractor_body());
        for (id, &(_, rear, left)) in parts.wheels.iter().zip(&models::WHEELS) {
            engine.edit_model(*id, |grid| *grid = models::tractor_wheel(rear, left));
        }
        self.player = new_player();
        self.tractor = new_tractor();
        self.driving = false;
        self.tractor_damage_wait = 0.0;
        self.wrecked = 0;
        self.place_models(engine);
    }

    fn title(&self, engine: &Engine) -> String {
        let mode = if self.driving {
            "Driving".to_string()
        } else {
            match self.weapon {
                Weapon::Rifle => "[1] Rifle".to_string(),
                Weapon::Shotgun => "[2] Shotgun".to_string(),
                Weapon::RocketLauncher => "[3] Rocket".to_string(),
                Weapon::C4 => format!("[4] C4 ({})", self.c4_charges.len()),
                Weapon::Railgun => "[5] Railgun".to_string(),
            }
        };
        let voxels = format!(
            "{} / {} rendered",
            fmt_count(engine.total_solid_voxels()),
            fmt_count(engine.rendered_voxels()),
        );
        let hint = if self.driving {
            "E: get out  R: rebuild"
        } else {
            "1-5: weapon  G: grenade  E: tractor  R: rebuild"
        };
        format!("Wreck Yard  |  {mode}  |  {voxels}  |  wrecked {} cubes  |  {hint}", self.wrecked)
    }

    /// Where the gun fires from; inside the player's own box, so never inside a wall.
    fn head(&self) -> Vec3 {
        self.player.pos + Vec3::Y * 6.0
    }

    fn camera_target(&self, world: &World) -> Vec3 {
        if self.driving {
            return self.tractor.pos + Vec3::Y * (24.0 - BODY_ORIGIN_Y);
        }
        let head = self.head();
        let rise = match raycast(world, head, Vec3::Y, CAMERA_RISE) {
            Some(hit) => (hit.distance - 0.3).max(0.0),
            None => CAMERA_RISE,
        };
        head + Vec3::Y * rise
    }

    /// What the crosshair is on: the nearest thing along the camera's line of sight.
    fn aim_point(&self, engine: &Engine) -> Vec3 {
        let cam = engine.camera;
        let parts = self.parts();
        let skip = (self.head() - cam.pos).dot(cam.forward()).max(0.0);
        let from = cam.pos + cam.forward() * skip;
        let in_world = raycast(&engine.world, from, cam.forward(), BULLET_REACH).map(|h| h.distance);
        let on_model = engine
            .raycast_models(from, cam.forward(), BULLET_REACH, &[parts.person, parts.gun])
            .map(|h| h.distance);
        let distance = match (in_world, on_model) {
            (Some(a), Some(b)) => a.min(b),
            (a, b) => a.or(b).unwrap_or(BULLET_REACH),
        };
        from + cam.forward() * distance
    }

    /// Fires the active weapon from the head towards whatever the crosshair is on.
    /// Returns how many cubes it immediately knocked out.
    fn shoot(&mut self, engine: &mut Engine) -> usize {
        let head = self.head();
        let Some(dir) = (self.aim_point(engine) - head).try_normalize() else {
            return 0;
        };
        match self.weapon {
            Weapon::Rifle => self.fire_pellet(engine, head, dir, BULLET_RADIUS, BULLET_POWER, [1.0, 0.92, 0.5]),
            Weapon::Shotgun => self.fire_shotgun(engine, head, dir),
            Weapon::RocketLauncher => {
                self.launch_rocket(engine, head, dir);
                0
            }
            Weapon::C4 => {
                self.throw_c4(engine, head, dir);
                0
            }
            Weapon::Railgun => self.fire_railgun(engine, head, dir),
        }
    }

    fn fire_pellet(
        &mut self,
        engine: &mut Engine,
        head: Vec3,
        dir: Vec3,
        radius: f32,
        power: u8,
        tracer_color: [f32; 3],
    ) -> usize {
        let parts = self.parts();
        let in_world = raycast(&engine.world, head, dir, BULLET_REACH);
        let on_model = engine.raycast_models(head, dir, BULLET_REACH, &[parts.person, parts.gun]);
        let world_distance = in_world.map_or(f32::INFINITY, |h| h.distance);
        let reach;
        let mut knocked = 0;
        match on_model {
            Some(hit) if hit.distance < world_distance => {
                reach = hit.distance;
                let removed = engine.carve_model_sphere(hit.id, hit.point + dir * 0.5, radius, power);
                engine.debris.burst_at(&removed, hit.point - dir * 2.0, 26.0, &engine.palette);
                knocked = removed.len();
            }
            _ => {
                reach = world_distance.min(BULLET_REACH);
                if in_world.is_some() {
                    let at = head + dir * (world_distance + 0.6);
                    knocked = self.break_world(engine, at, radius, power, 26.0);
                }
            }
        }
        let muzzle = head + dir * 6.0;
        let mut along = 0.0;
        while along < (reach - 6.0).min(160.0) {
            engine.debris.spawn_timed(muzzle + dir * along, dir * 60.0, tracer_color, 0.05);
            along += 5.0;
        }
        knocked
    }

    fn fire_shotgun(&mut self, engine: &mut Engine, head: Vec3, dir: Vec3) -> usize {
        let ref_up = if dir.y.abs() < 0.95 { Vec3::Y } else { Vec3::X };
        let right = dir.cross(ref_up).normalize();
        let up = right.cross(dir);
        const OFFSETS: [(f32, f32); 9] = [
            (0.0, 0.0),
            (0.065, 0.0),
            (-0.065, 0.0),
            (0.0, 0.065),
            (0.0, -0.065),
            (0.048, 0.048),
            (-0.048, 0.048),
            (0.048, -0.048),
            (-0.048, -0.048),
        ];
        let mut total = 0;
        for (ox, oy) in OFFSETS {
            let pdir = (dir + right * ox + up * oy).normalize();
            total += self.fire_pellet(engine, head, pdir, SHOTGUN_RADIUS, SHOTGUN_POWER, [1.0, 0.72, 0.32]);
        }
        total
    }

    fn launch_rocket(&mut self, engine: &mut Engine, head: Vec3, dir: Vec3) {
        let pos = head + dir * 4.0;
        let model = engine.add_model(&models::rocket());
        let yaw = (-dir.x).atan2(-dir.z);
        let pitch = dir.y.clamp(-1.0, 1.0).asin();
        let m = Mat4::from_translation(pos)
            * Mat4::from_rotation_y(yaw)
            * Mat4::from_rotation_x(pitch)
            * Mat4::from_translation(-Vec3::new(1.5, 1.5, 3.5));
        engine.set_model_matrix(model, m);
        self.rockets.push(Rocket { pos, vel: dir * ROCKET_SPEED, model, life: ROCKET_LIFE });
    }

    fn update_rockets(&mut self, engine: &mut Engine, dt: f32) {
        let parts = self.parts();
        let mut blasts = Vec::new();
        self.rockets.retain_mut(|r| {
            r.life -= dt;
            let Some(dir) = r.vel.try_normalize() else {
                engine.remove_model(r.model);
                return false;
            };
            let step_len = r.vel.length() * dt;
            let in_world = raycast(&engine.world, r.pos, dir, step_len + 0.5);
            let on_model = engine.raycast_models(r.pos, dir, step_len + 0.5, &[parts.person, parts.gun, r.model]);
            let world_dist = in_world.map_or(f32::INFINITY, |h| h.distance);
            let hit_point = match on_model {
                Some(hit) if hit.distance < world_dist => Some(hit.point),
                _ => in_world.map(|h| r.pos + dir * h.distance),
            };
            if let Some(at) = hit_point {
                engine.remove_model(r.model);
                blasts.push(at);
                return false;
            }
            if r.life <= 0.0 || r.pos.y < -40.0 {
                engine.remove_model(r.model);
                return false;
            }
            r.pos += r.vel * dt;
            let yaw = (-dir.x).atan2(-dir.z);
            let pitch = dir.y.clamp(-1.0, 1.0).asin();
            let m = Mat4::from_translation(r.pos)
                * Mat4::from_rotation_y(yaw)
                * Mat4::from_rotation_x(pitch)
                * Mat4::from_translation(-Vec3::new(1.5, 1.5, 3.5));
            engine.set_model_matrix(r.model, m);
            // Spark & smoke trail
            let tail = r.pos - dir * 3.5;
            engine.debris.spawn_timed(tail, -dir * 12.0, [1.0, 0.55, 0.15], 0.15);
            engine.debris.spawn_timed(tail - dir * 1.5, Vec3::Y * 4.0, [0.75, 0.75, 0.75], 0.35);
            true
        });
        for at in blasts {
            self.explode_at(engine, at, ROCKET_RADIUS, ROCKET_POWER);
        }
    }

    fn throw_c4(&mut self, engine: &mut Engine, head: Vec3, dir: Vec3) {
        let mut body = Body::new(head + dir * 3.0, Vec3::splat(0.8));
        body.vel = dir * C4_SPEED + Vec3::Y * 10.0;
        let model = engine.add_model(&models::c4_charge());
        engine.set_model_transform(model, Transform { pos: body.pos - Vec3::Y * 0.8, yaw: 0.0, scale: 0.7 });
        self.c4_charges.push(C4Charge { anchor: C4Anchor::Flying(body), model, age: 0.0 });
    }

    fn update_c4(&mut self, engine: &mut Engine, dt: f32) {
        let parts = self.parts();
        let tractor_mat = self.tractor.matrix();
        let tractor_inv = tractor_mat.inverse();
        let tractor_yaw = self.tractor.yaw();
        self.c4_charges.retain_mut(|c| {
            c.age += dt;
            if let C4Anchor::Flying(mut body) = c.anchor {
                let before = body.pos;
                let wanted = body.vel * dt;
                if let Some(dir) = wanted.try_normalize() {
                    let dist = wanted.length() + 0.8;
                    if let Some(hit) = engine.raycast_models(before, dir, dist, &[parts.person, parts.gun, c.model]) {
                        let is_tractor = hit.id == parts.tractor || parts.wheels.contains(&hit.id);
                        if is_tractor {
                            let local = tractor_inv.transform_point3(hit.point);
                            c.anchor = C4Anchor::Tractor(local);
                        } else {
                            c.anchor = C4Anchor::World(hit.point);
                        }
                    }
                }
                if matches!(c.anchor, C4Anchor::Flying(_)) {
                    step_body(&engine.world, &mut body, GRAVITY, dt);
                    let moved = body.pos - before;
                    let stopped = body.on_ground
                        || (moved.x - wanted.x).abs() > 0.01
                        || (moved.z - wanted.z).abs() > 0.01
                        || (wanted.y > 0.0 && body.vel.y <= 0.0);
                    if body.pos.y < -40.0 {
                        engine.remove_model(c.model);
                        return false;
                    }
                    c.anchor = if stopped { C4Anchor::World(body.pos) } else { C4Anchor::Flying(body) };
                }
            }
            let (pos, yaw) = match c.anchor {
                C4Anchor::Flying(b) => (b.pos - Vec3::Y * 0.8, c.age * 5.0),
                C4Anchor::World(p) => (p - Vec3::Y * 0.6, 0.0),
                C4Anchor::Tractor(local) => (tractor_mat.transform_point3(local) - Vec3::Y * 0.6, tractor_yaw),
            };
            engine.set_model_transform(c.model, Transform { pos, yaw, scale: 0.7 });
            true
        });
    }

    fn detonate_c4(&mut self, engine: &mut Engine) -> usize {
        let tractor_mat = self.tractor.matrix();
        let charges: Vec<C4Charge> = self.c4_charges.drain(..).collect();
        let mut total = 0;
        for c in charges {
            engine.remove_model(c.model);
            let pos = match c.anchor {
                C4Anchor::Flying(b) => b.pos,
                C4Anchor::World(p) => p,
                C4Anchor::Tractor(local) => tractor_mat.transform_point3(local),
            };
            total += self.explode_at(engine, pos, C4_RADIUS, C4_POWER);
        }
        total
    }

    fn fire_railgun(&mut self, engine: &mut Engine, head: Vec3, dir: Vec3) -> usize {
        let parts = self.parts();
        let mut knocked = 0;
        let mut all_removed = Vec::new();
        let mut dist = 4.0_f32;
        let mut step_idx = 0usize;
        while dist <= RAILGUN_RANGE {
            let at = head + dir * dist;
            let removed = engine.world.carve_sphere(at, RAILGUN_RADIUS, RAILGUN_POWER, &engine.palette);
            if !removed.is_empty() {
                engine.debris.burst(&removed, at, 36.0, &engine.palette);
                self.wrecked += removed.len();
                knocked += removed.len();
                all_removed.extend_from_slice(&removed);
            }
            if (at - self.tractor.pos).length() < 30.0 {
                for id in std::iter::once(parts.tractor).chain(parts.wheels) {
                    let m_removed = engine.carve_model_sphere(id, at, RAILGUN_RADIUS, RAILGUN_POWER);
                    if !m_removed.is_empty() {
                        engine.debris.burst_at(&m_removed, at, 36.0, &engine.palette);
                        knocked += m_removed.len();
                    }
                }
            }
            let color = if step_idx % 2 == 0 { [0.35, 0.92, 1.0] } else { [0.95, 0.98, 1.0] };
            engine.debris.spawn_timed(at, dir * 20.0, color, 0.25);
            dist += 2.0;
            step_idx += 1;
        }
        if !all_removed.is_empty() {
            engine.settle(&all_removed);
        }
        knocked
    }

    /// Knocks a ball out of the world, throws the cubes about and lets whatever lost
    /// its support fall. Returns how many cubes went.
    fn break_world(&mut self, engine: &mut Engine, at: Vec3, radius: f32, power: u8, speed: f32) -> usize {
        let removed = engine.world.carve_sphere(at, radius, power, &engine.palette);
        engine.debris.burst(&removed, at, speed, &engine.palette);
        engine.settle(&removed);
        self.wrecked += removed.len();
        removed.len()
    }

    /// An explosion of configurable radius and power: carves the world and the tractor if close.
    fn explode_at(&mut self, engine: &mut Engine, at: Vec3, radius: f32, power: u8) -> usize {
        let parts = self.parts();
        let mut dented = 0;
        for id in std::iter::once(parts.tractor).chain(parts.wheels) {
            let knocked = engine.carve_model_sphere(id, at, radius, power);
            engine.debris.burst_at(&knocked, at, 45.0, &engine.palette);
            dented += knocked.len();
        }
        self.break_world(engine, at, radius, power, 45.0) + dented
    }

    /// A grenade going off: a big hole in the world and in the tractor if it is close.
    fn explode(&mut self, engine: &mut Engine, at: Vec3) -> usize {
        self.explode_at(engine, at, GRENADE_RADIUS, GRENADE_POWER)
    }

    fn throw_grenade(&mut self, engine: &mut Engine) {
        let aim = engine.camera.forward();
        let mut body = Body::new(self.head() + aim * 3.0, Vec3::splat(0.9));
        body.vel = aim * GRENADE_THROW + Vec3::Y * 18.0;
        let model = engine.add_model(&models::grenade());
        self.grenades.push(Grenade { body, model, fuse: GRENADE_FUSE });
    }

    fn update_grenades(&mut self, engine: &mut Engine, dt: f32) {
        let mut blasts = Vec::new();
        self.grenades.retain_mut(|g| {
            let before = g.body.pos;
            let wanted = g.body.vel * dt;
            step_body(&engine.world, &mut g.body, GRAVITY, dt);
            g.fuse -= dt;
            let moved = g.body.pos - before;
            let stopped = g.body.on_ground
                || (moved.x - wanted.x).abs() > 0.01
                || (moved.z - wanted.z).abs() > 0.01;
            if stopped || g.fuse <= 0.0 || g.body.pos.y < -40.0 {
                engine.remove_model(g.model);
                blasts.push(g.body.pos);
                return false;
            }
            let transform = Transform { pos: g.body.pos - Vec3::Y * 0.9, yaw: g.fuse * 9.0, scale: 0.9 };
            engine.set_model_transform(g.model, transform);
            true
        });
        for at in blasts {
            self.explode(engine, at);
        }
    }

    /// One step of vehicle physics. Whatever the tractor is fast enough to break, it
    /// breaks. Returns how many cubes it knocked out.
    fn step_tractor(&mut self, engine: &mut Engine, controls: Controls, dt: f32) -> usize {
        let pre_speed = self.tractor.speed();
        self.tractor_damage_wait = (self.tractor_damage_wait - dt).max(0.0);
        let removed = self.tractor.step(&mut engine.world, &engine.palette, controls, GRAVITY, dt);

        // Keep the tractor on the map.
        let size = engine.world.size().as_vec3();
        let margin = TRACTOR_HALF.z + 2.0;
        if self.tractor.pos.x < margin {
            self.tractor.pos.x = margin;
            self.tractor.vel.x = self.tractor.vel.x.max(0.0);
        } else if self.tractor.pos.x > size.x - margin {
            self.tractor.pos.x = size.x - margin;
            self.tractor.vel.x = self.tractor.vel.x.min(0.0);
        }
        if self.tractor.pos.z < margin {
            self.tractor.pos.z = margin;
            self.tractor.vel.z = self.tractor.vel.z.max(0.0);
        } else if self.tractor.pos.z > size.z - margin {
            self.tractor.pos.z = size.z - margin;
            self.tractor.vel.z = self.tractor.vel.z.min(0.0);
        }
        if self.tractor.pos.y < LOST_BELOW {
            self.tractor.place(tractor_start_pos(), 0.0);
        }

        if !removed.is_empty() {
            let speed = self.tractor.speed();
            let from = self.tractor.pos - Vec3::Y * 6.0 - self.tractor.forward() * speed.signum() * 10.0;
            engine.debris.burst(&removed, from, 22.0 + speed.abs() * 0.5, &engine.palette);
            engine.settle(&removed);
            self.wrecked += removed.len();
        }

        // Sync tractor & wheel matrices before applying collision self-damage.
        self.place_tractor_models(engine);

        if self.tractor_damage_wait <= 0.0 {
            let parts = self.parts();
            let mut damaged = false;
            for impact in self.tractor.impacts() {
                if impact.speed >= 12.0 && (impact.normal.y < 0.7 || impact.speed >= 30.0) {
                    let at = impact.point - impact.normal * 0.5;
                    let radius = ((impact.speed - 10.0) * 0.08).clamp(1.2, 2.8);
                    let power = if impact.speed >= 18.0 { palette::HARD } else { palette::SOFT };
                    for id in std::iter::once(parts.tractor).chain(parts.wheels) {
                        let chipped = engine.carve_model_sphere(id, at, radius, power);
                        if !chipped.is_empty() {
                            engine.debris.burst_at(&chipped, at, 16.0 + impact.speed * 0.4, &engine.palette);
                            damaged = true;
                        }
                    }
                }
            }
            if !damaged && pre_speed >= RAM_SPEED && !removed.is_empty() {
                let mut hard_sum = Vec3::ZERO;
                let mut hard_count = 0usize;
                for &(p, v) in &removed {
                    if engine.palette.hardness(v) >= palette::HARD {
                        hard_sum += p.as_vec3() + 0.5;
                        hard_count += 1;
                    }
                }
                if hard_count > 0 {
                    let centroid = hard_sum / hard_count as f32;
                    let to_center = (self.tractor.pos - centroid)
                        .try_normalize()
                        .unwrap_or(-self.tractor.forward());
                    let at = centroid + to_center * 0.5;
                    let radius = (1.0 + pre_speed * 0.025).clamp(1.2, 2.4);
                    for id in std::iter::once(parts.tractor).chain(parts.wheels) {
                        let chipped = engine.carve_model_sphere(id, at, radius, palette::HARD);
                        if !chipped.is_empty() {
                            engine.debris.burst_at(&chipped, at, 18.0 + pre_speed * 0.4, &engine.palette);
                            damaged = true;
                        }
                    }
                }
            }
            if damaged {
                self.tractor_damage_wait = TRACTOR_DAMAGE_GAP;
            }
        }

        removed.len()
    }

    #[cfg(test)]
    fn drive(&mut self, engine: &mut Engine, throttle: f32, steer: f32, dt: f32) -> usize {
        self.step_tractor(engine, Controls { throttle, steer, brake: false }, dt)
    }

    /// Climbs into the tractor when close enough, or out of it. Returns whether anything changed.
    fn toggle_tractor(&mut self, engine: &Engine) -> bool {
        if !self.driving {
            let apart = (self.player.pos - self.tractor.pos) * Vec3::new(1.0, 0.0, 1.0);
            if apart.length() > ENTER_REACH {
                return false;
            }
            self.driving = true;
            return true;
        }
        let t = &self.tractor;
        let forward = Vec3::new(t.forward().x, 0.0, t.forward().z).normalize_or(Vec3::NEG_Z);
        let right = Vec3::new(-forward.z, 0.0, forward.x);
        let base = t.pos - Vec3::Y * BODY_ORIGIN_Y;
        let beside = TRACTOR_HALF.x + PLAYER_HALF.x + 2.0;
        let beyond = TRACTOR_HALF.z + PLAYER_HALF.z + 2.0;
        let up = Vec3::Y * (PLAYER_HALF.y + 0.5);
        let spots = [
            base + right * beside + up,
            base - right * beside + up,
            base - forward * beyond + up,
            base + forward * beyond + up,
        ];
        let Some(&spot) = spots.iter().find(|&&s| !overlaps_solid(&engine.world, s, PLAYER_HALF)) else {
            return false;
        };
        self.player = Body::new(spot, PLAYER_HALF);
        self.player.step_height = 2.5;
        self.driving = false;
        true
    }

    fn update_on_foot(&mut self, engine: &mut Engine, dt: f32) {
        let cam = engine.camera;
        let mut walk = Vec3::ZERO;
        for (key, dir) in [
            (KeyCode::KeyW, cam.flat_forward()),
            (KeyCode::KeyS, -cam.flat_forward()),
            (KeyCode::KeyD, cam.right()),
            (KeyCode::KeyA, -cam.right()),
        ] {
            if engine.input.key_down(key) {
                walk += dir;
            }
        }
        let walk = walk.normalize_or_zero() * WALK_SPEED;
        self.player.vel.x = walk.x;
        self.player.vel.z = walk.z;
        if self.player.on_ground && engine.input.key_down(KeyCode::Space) {
            self.player.vel.y = JUMP_SPEED;
        }
        step_body(&engine.world, &mut self.player, GRAVITY, dt);
        self.keep_out_of_tractor(&engine.world);
        self.step_tractor(engine, Controls { brake: true, ..Default::default() }, dt);
        if self.player.pos.y < -30.0 {
            self.player = new_player();
        }

        for (key, weapon) in [
            (KeyCode::Digit1, Weapon::Rifle),
            (KeyCode::Digit2, Weapon::Shotgun),
            (KeyCode::Digit3, Weapon::RocketLauncher),
            (KeyCode::Digit4, Weapon::C4),
            (KeyCode::Digit5, Weapon::Railgun),
        ] {
            if engine.input.key_pressed(key) {
                self.select_weapon(engine, weapon);
            }
        }
        if engine.input.key_pressed(KeyCode::KeyQ) {
            let next = self.weapon.next();
            self.select_weapon(engine, next);
        }

        self.shot_wait -= dt;
        self.grenade_wait -= dt;
        let fire = if self.weapon == Weapon::C4 {
            engine.input.mouse_pressed(MouseButton::Left)
        } else {
            engine.input.mouse_down(MouseButton::Left)
        };
        if fire && self.shot_wait <= 0.0 {
            self.shot_wait = self.weapon.cooldown();
            self.shoot(engine);
        }
        let detonate = engine.input.key_pressed(KeyCode::KeyF)
            || (self.weapon == Weapon::C4 && engine.input.mouse_pressed(MouseButton::Right));
        if detonate && !self.c4_charges.is_empty() {
            self.detonate_c4(engine);
        }
        let throw = (self.weapon != Weapon::C4 && engine.input.mouse_pressed(MouseButton::Right))
            || engine.input.key_pressed(KeyCode::KeyG);
        if throw && self.grenade_wait <= 0.0 {
            self.grenade_wait = GRENADE_GAP;
            self.throw_grenade(engine);
        }
    }

    fn keep_out_of_tractor(&mut self, world: &World) {
        let t = &self.tractor;
        let base = t.pos - Vec3::Y * BODY_ORIGIN_Y;
        let forward = Vec3::new(t.forward().x, 0.0, t.forward().z).normalize_or(Vec3::NEG_Z);
        let right = Vec3::new(-forward.z, 0.0, forward.x);
        let d = self.player.pos - base;
        if d.y - PLAYER_HALF.y > TRACTOR_HALF.y * 2.0 - 1.0 || d.y + PLAYER_HALF.y < 0.0 {
            return;
        }
        let (side, along) = (d.dot(right), d.dot(-forward));
        let deep_side = TRACTOR_HALF.x + PLAYER_HALF.x - side.abs();
        let deep_along = TRACTOR_HALF.z + PLAYER_HALF.z - along.abs();
        if deep_side <= 0.0 || deep_along <= 0.0 {
            return;
        }
        let sideways = right * deep_side * if side < 0.0 { -1.0 } else { 1.0 };
        let lengthways = -forward * deep_along * if along < 0.0 { -1.0 } else { 1.0 };
        let pushes = if deep_side < deep_along { [sideways, lengthways] } else { [lengthways, sideways] };
        let from = self.player.pos;
        if let Some(&push) = pushes.iter().find(|&&p| !overlaps_solid(world, from + p, PLAYER_HALF)) {
            self.player.pos += push;
        }
    }

    fn update_driving(&mut self, engine: &mut Engine, dt: f32) {
        let axis = |plus: KeyCode, minus: KeyCode| {
            engine.input.key_down(plus) as i32 as f32 - engine.input.key_down(minus) as i32 as f32
        };
        let controls = Controls {
            throttle: axis(KeyCode::KeyW, KeyCode::KeyS),
            steer: axis(KeyCode::KeyA, KeyCode::KeyD),
            brake: engine.input.key_down(KeyCode::Space),
        };
        self.step_tractor(engine, controls, dt);
    }

    /// Updates only the tractor body and wheel model matrices to match `self.tractor`.
    fn place_tractor_models(&self, engine: &mut Engine) {
        let parts = self.parts();
        let body = self.tractor.matrix()
            * Mat4::from_translation(-(models::TRACTOR_GRID_ORIGIN + Vec3::Y * BODY_ORIGIN_Y))
            * Mat4::from_scale(Vec3::splat(models::TRACTOR_SCALE));
        engine.set_model_matrix(parts.tractor, body);
        for i in 0..4 {
            let wm = self.tractor.wheel_matrix(i)
                * Mat4::from_scale(Vec3::splat(models::TRACTOR_SCALE))
                * Mat4::from_translation(-parts.wheel_half_grids[i]);
            engine.set_model_matrix(parts.wheels[i], wm);
        }
    }

    /// Moves the models to where the game says things are.
    fn place_models(&self, engine: &mut Engine) {
        self.place_tractor_models(engine);
        let parts = self.parts();
        engine.set_model_visible(parts.person, !self.driving);
        engine.set_model_visible(parts.gun, !self.driving);
        if self.driving {
            return;
        }
        let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
        let yaw = engine.camera.yaw;
        engine.set_model_transform(parts.person, Transform { pos: feet, yaw, scale: 1.0 });
        let gun = Mat4::from_translation(feet)
            * Mat4::from_rotation_y(yaw)
            * Mat4::from_translation(Vec3::new(3.6, 10.0, -1.5))
            * Mat4::from_rotation_x(engine.camera.pitch)
            * Mat4::from_translation(-self.weapon.hold_pivot());
        engine.set_model_matrix(parts.gun, gun);
    }
}

fn new_player() -> Body {
    let mut body = Body::new(yard::player_start(), PLAYER_HALF);
    body.step_height = 2.5;
    body
}

impl Game for WreckYard {
    fn init(&mut self, engine: &mut Engine) {
        palette::setup_palette(&mut engine.palette);
        yard::build(&mut engine.world);
        engine.gravity = GRAVITY;
        engine.set_time_of_day(14.5);
        engine.day_length = DAY_LENGTH;
        engine.ambient = 0.42;
        engine.haze = 0.0022;
        engine.haze_range = 35.0;
        engine.debris.size = 0.8;
        // The farm is about 750 voxels corner to corner. Fog used to start at 660,
        // so the far fence faded out. Keep the whole yard sharp and clip well past it.
        engine.fog_start = 1400.0;
        engine.camera.far = 2000.0;
        engine.camera.yaw = -1.2; // look east-northeast toward the field & tractor
        engine.camera.pitch = -0.10;

        // Sky clouds as floating 2x-scale models
        for (pos, yaw, seed) in yard::cloud_specs() {
            let id = engine.add_model(&models::cloud(seed));
            engine.set_model_transform(id, Transform { pos, yaw, scale: 2.0 });
        }

        let wheel_grids = models::WHEELS.map(|(_, rear, left)| models::tractor_wheel(rear, left));
        let wheel_half_grids = wheel_grids.each_ref().map(|g| g.size.as_vec3() * 0.5);
        let wheels = wheel_grids.each_ref().map(|g| engine.add_model(g));
        self.parts = Some(Parts {
            person: engine.add_model(&models::person()),
            gun: engine.add_model(&models::gun()),
            tractor: engine.add_model(&models::tractor_body()),
            wheels,
            wheel_half_grids,
        });
        self.place_models(engine);
        let target = self.camera_target(&engine.world);
        engine.camera.follow(&engine.world, target, CAMERA_ON_FOOT);
        engine.set_title(&self.title(engine));
    }

    fn update(&mut self, engine: &mut Engine, dt: f32) {
        if engine.input.captured() {
            let look = engine.input.mouse_delta() * 0.0025;
            engine.camera.look(-look.x, -look.y);
        }
        if engine.input.key_pressed(KeyCode::KeyR) {
            self.restart(engine);
        }
        if engine.input.key_pressed(KeyCode::KeyT) {
            engine.day_length = if engine.day_length > 0.0 { 0.0 } else { DAY_LENGTH };
        }
        let scrub = engine.input.key_down(KeyCode::BracketRight) as i32 as f32
            - engine.input.key_down(KeyCode::BracketLeft) as i32 as f32;
        if scrub != 0.0 {
            engine.set_time_of_day(engine.time_of_day + scrub * CLOCK_SPEED * dt);
        }
        if engine.input.key_pressed(KeyCode::KeyE) {
            self.toggle_tractor(engine);
        }
        if self.driving {
            self.update_driving(engine, dt);
        } else {
            self.update_on_foot(engine, dt);
        }
        self.update_grenades(engine, dt);
        self.update_rockets(engine, dt);
        self.update_c4(engine, dt);
        self.place_models(engine);
        engine.crosshair = !self.driving;
        let target = self.camera_target(&engine.world);
        let distance = if self.driving { CAMERA_DRIVING } else { CAMERA_ON_FOOT };
        engine.camera.follow(&engine.world, target, distance);
        engine.set_title(&self.title(engine));
    }
}

fn main() {
    voxel_engine::run(config(), WreckYard::new());
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::{IVec3, Voxel, TICK};
    use yard::FLOOR;

    fn game() -> (WreckYard, Engine) {
        let mut engine = Engine::new(&config());
        let mut game = WreckYard::new();
        game.init(&mut engine);
        (game, engine)
    }

    fn run(game: &mut WreckYard, engine: &mut Engine, ticks: usize) {
        for _ in 0..ticks {
            game.update(engine, TICK);
            engine.step_effects(TICK);
        }
    }

    fn count(world: &World, min: IVec3, max: IVec3, wanted: &[Voxel]) -> usize {
        let mut n = 0;
        for y in min.y..=max.y {
            for z in min.z..=max.z {
                for x in min.x..=max.x {
                    n += wanted.contains(&world.get(IVec3::new(x, y, z))) as usize;
                }
            }
        }
        n
    }

    fn point_camera_at(engine: &mut Engine, game: &WreckYard, target: Vec3) {
        let pivot = game.camera_target(&engine.world);
        let d = (target - pivot).normalize();
        engine.camera.yaw = (-d.x).atan2(-d.z);
        engine.camera.pitch = d.y.asin();
        engine.camera.follow(&engine.world, pivot, CAMERA_ON_FOOT);
    }

    fn tractor_base(g: &WreckYard) -> Vec3 {
        g.tractor.pos - Vec3::Y * BODY_ORIGIN_Y
    }

    fn tractor_cubes(g: &WreckYard, e: &Engine) -> usize {
        let p = g.parts();
        std::iter::once(p.tractor)
            .chain(p.wheels)
            .map(|id| e.model_grid(id).unwrap().solid_count())
            .sum()
    }

    #[test]
    fn the_yard_stands_still_until_touched() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 60);
        assert_eq!(e.loose_chunks(), 0);
        assert_eq!(g.wrecked, 0);
        assert!(g.player.on_ground);
        assert!((g.player.pos.y - (FLOOR as f32 + 9.0)).abs() < 0.2);
        assert!((g.tractor.pos - tractor_start_pos()).length() < 0.5, "{}", g.tractor.pos);
    }

    #[test]
    fn shooting_the_barn_knocks_a_hole_in_it() {
        let (mut g, mut e) = game();
        let barn = yard::map_to_world(yard::BARN_M.0, yard::BARN_M.1, 0.0);
        // Stand east of the barn front doors, facing west into the barn wall
        g.player.pos = Vec3::new(barn.x + 80.0, FLOOR as f32 + 9.01, barn.z);
        let target = Vec3::new(barn.x + 50.0, FLOOR as f32 + 15.0, barn.z);
        point_camera_at(&mut e, &g, target);
        let knocked = g.shoot(&mut e);
        assert!(knocked >= 4, "{knocked}");
        assert_eq!(g.wrecked, knocked);
        assert!(!e.debris.is_empty());
    }

    #[test]
    fn bullets_do_nothing_to_ground_or_unbreakable_steel() {
        let (mut g, mut e) = game();
        let post = yard::map_to_world(28.0, 18.0, 0.0).as_ivec3();
        for y in FLOOR..FLOOR + 24 {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    e.world.set(IVec3::new(post.x + dx, y, post.z + dz), palette::UNBREAKABLE_STEEL);
                }
            }
        }
        point_camera_at(&mut e, &g, Vec3::new(post.x as f32, FLOOR as f32 + 12.0, post.z as f32));
        assert_eq!(g.shoot(&mut e), 0);
        point_camera_at(&mut e, &g, g.player.pos + Vec3::new(0.0, -9.5, -15.0));
        assert_eq!(g.shoot(&mut e), 0);
        assert_eq!(g.wrecked, 0);
    }

    #[test]
    fn shooting_the_tractor_knocks_cubes_off_it() {
        let (mut g, mut e) = game();
        let t = tractor_base(&g);
        g.player.pos = t + Vec3::new(-40.0, 9.01, 10.0);
        let before = tractor_cubes(&g, &e);
        point_camera_at(&mut e, &g, t + Vec3::new(-8.0, 9.0, 8.5));
        let knocked = g.shoot(&mut e);
        assert!(knocked > 0, "no cubes knocked off tractor");
        assert_eq!(tractor_cubes(&g, &e), before - knocked);
        assert_eq!(g.wrecked, 0, "only the world counts");
    }

    #[test]
    fn a_thrown_grenade_blows_a_crater() {
        let (mut g, mut e) = game();
        e.camera.pitch = -0.2;
        g.throw_grenade(&mut e);
        assert_eq!(g.grenades.len(), 1);
        run(&mut g, &mut e, 200);
        assert!(g.grenades.is_empty());
        assert!(g.wrecked > 300, "{}", g.wrecked);
    }

    #[test]
    fn the_tractor_drives_through_the_field_fence() {
        let (mut g, mut e) = game();
        // Field north fence is at y_m = 27.4 (north of tractor at y_m = 13.0)
        let fence_z = yard::map_to_world(44.75, 27.4, 0.0).z;
        // Start a bit south of the fence so it has a run-up
        g.tractor.place(Vec3::new(g.tractor.pos.x, FLOOR as f32 + BODY_ORIGIN_Y, fence_z + 65.0), 0.0);
        for _ in 0..160 {
            g.drive(&mut e, 1.0, 0.0, TICK);
            e.step_effects(TICK);
        }
        assert!(g.tractor.pos.z < fence_z - 10.0, "stuck at {} (fence {fence_z})", g.tractor.pos);
        assert!(g.wrecked > 50, "wrecked {}", g.wrecked);
    }

    #[test]
    fn steering_turns_the_tractor_and_it_stays_on_the_map() {
        let (mut g, mut e) = game();
        // Clear wheat beside the tractor so this tests pure steering on open ground.
        let t = tractor_base(&g).as_ivec3();
        for y in FLOOR..FLOOR + 30 {
            for z in (t.z - 80)..=(t.z + 40) {
                for x in (t.x - 80)..=(t.x + 40) {
                    e.world.set(IVec3::new(x, y, z), voxel_engine::EMPTY);
                }
            }
        }
        let start_x = g.tractor.pos.x;
        for _ in 0..90 {
            g.drive(&mut e, 1.0, 1.0, TICK);
        }
        assert!(g.tractor.yaw() > 0.6, "{}", g.tractor.yaw());
        assert!(g.tractor.pos.x < start_x - 5.0, "left is -X when facing -Z: {}", g.tractor.pos);
        assert!(g.tractor.wheel_steer(0) > 0.3 && g.tractor.wheel_steer(1) > 0.3);
        assert_eq!(g.tractor.wheel_steer(2), 0.0);
        for i in 0..4 {
            assert!(g.tractor.wheel_angle(i) > 2.0, "wheel {i} did not spin: {}", g.tractor.wheel_angle(i));
        }
        for _ in 0..1000 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        let (p, size) = (g.tractor.pos, e.world.size().as_vec3());
        assert!(p.x > 18.0 && p.z > 18.0 && p.x < size.x - 18.0 && p.z < size.z - 18.0, "{p}");
    }

    #[test]
    fn getting_in_and_out_of_the_tractor() {
        let (mut g, mut e) = game();
        assert!(!g.toggle_tractor(&e), "too far away to get in");
        g.player.pos = tractor_base(&g) + Vec3::new(20.0, 9.01, 0.0);
        assert!(g.toggle_tractor(&e));
        assert!(g.driving);
        for _ in 0..30 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        assert!(g.toggle_tractor(&e));
        assert!(!g.driving);
        assert!(!overlaps_solid(&e.world, g.player.pos, PLAYER_HALF));
        assert!((g.player.pos - tractor_base(&g)).length() < 30.0);
        run(&mut g, &mut e, 30);
        assert!(g.player.on_ground);
    }

    #[test]
    fn walking_into_the_parked_tractor_is_not_possible() {
        let (mut g, e) = game();
        g.player.pos = tractor_base(&g) + Vec3::new(5.0, 9.01, 0.0);
        g.keep_out_of_tractor(&e.world);
        let side = (g.player.pos - g.tractor.pos).x;
        assert!(side >= TRACTOR_HALF.x + PLAYER_HALF.x - 0.01, "{side}");
    }

    #[test]
    fn the_tractor_and_its_wheels_are_drawn_together() {
        let (mut g, mut e) = game();
        for _ in 0..40 {
            g.drive(&mut e, 1.0, 1.0, TICK);
        }
        g.place_models(&mut e);
        let body = e.model_matrix(g.parts().tractor).unwrap();
        let grid_origin = (models::TRACTOR_GRID_ORIGIN + Vec3::Y * BODY_ORIGIN_Y) * models::TRACTOR_SUBDIV as f32;
        let origin = body.transform_point3(grid_origin);
        assert!((origin - g.tractor.pos).length() < 1e-3, "{origin} vs {}", g.tractor.pos);
        for i in 0..4 {
            let wm = e.model_matrix(g.parts().wheels[i]).unwrap();
            let drawn_centre = wm.transform_point3(g.parts().wheel_half_grids[i]);
            let expected_centre = g.tractor.wheel_matrix(i).transform_point3(Vec3::ZERO);
            assert!((drawn_centre - expected_centre).length() < 1e-3, "wheel {i}: {drawn_centre} vs {expected_centre}");
            assert!(g.tractor.wheel_angle(i) > 0.5, "wheel {i} did not spin");
        }
    }

    #[test]
    fn rebuilding_puts_everything_back() {
        let (mut g, mut e) = game();
        let barn = yard::map_to_world(yard::BARN_M.0, yard::BARN_M.1, 0.0).as_ivec3();
        let barn_lo = IVec3::new(barn.x - 60, FLOOR, barn.z - 50);
        let barn_hi = IVec3::new(barn.x + 60, FLOOR + 85, barn.z + 50);
        let before = count(&e.world, barn_lo, barn_hi, &[palette::BARN1, palette::BARN2, palette::BARN3]);
        let tractor_before = tractor_cubes(&g, &e);
        g.explode(&mut e, Vec3::new(barn.x as f32 + 50.0, FLOOR as f32 + 15.0, barn.z as f32));
        g.explode(&mut e, tractor_base(&g) + Vec3::Y * 12.0);
        assert!(count(&e.world, barn_lo, barn_hi, &[palette::BARN1, palette::BARN2, palette::BARN3]) < before);
        assert!(tractor_cubes(&g, &e) < tractor_before);
        g.restart(&mut e);
        assert_eq!(count(&e.world, barn_lo, barn_hi, &[palette::BARN1, palette::BARN2, palette::BARN3]), before);
        assert_eq!(tractor_cubes(&g, &e), tractor_before);
        assert_eq!(g.wrecked, 0);
        assert!(e.full_remesh_requested());
    }

    #[test]
    fn title_tells_the_score_and_the_keys() {
        let (mut g, mut e) = game();
        g.wrecked = 42;
        let t = g.title(&e);
        assert!(t.contains("[1] Rifle"), "{t}");
        assert!(t.contains("rendered"), "{t}");
        assert!(t.contains("wrecked 42 cubes"), "{t}");
        assert!(t.contains("1-5: weapon  G: grenade  E: tractor  R: rebuild"), "{t}");
        g.select_weapon(&mut e, Weapon::C4);
        assert!(g.title(&e).contains("[4] C4 (0)"), "{}", g.title(&e));
        g.driving = true;
        let dt = g.title(&e);
        assert!(dt.contains("Driving"), "{dt}");
        assert!(dt.contains("E: get out"), "{dt}");
    }

    #[test]
    fn switching_weapons_swaps_model_and_fires_each_weapon() {
        let (mut g, mut e) = game();
        let barn = yard::map_to_world(yard::BARN_M.0, yard::BARN_M.1, 0.0);
        g.player.pos = Vec3::new(barn.x + 80.0, FLOOR as f32 + 9.01, barn.z);
        let target = Vec3::new(barn.x + 50.0, FLOOR as f32 + 15.0, barn.z);
        point_camera_at(&mut e, &g, target);

        // Shotgun shreds the barn wall
        g.select_weapon(&mut e, Weapon::Shotgun);
        assert_eq!(e.model_grid(g.parts().gun).unwrap().size, models::shotgun().size);
        let shotgun_hits = g.shoot(&mut e);
        assert!(shotgun_hits > 15, "shotgun knocked {shotgun_hits}");

        // Rocket launcher spawns a projectile that flies and explodes
        g.select_weapon(&mut e, Weapon::RocketLauncher);
        assert_eq!(e.model_grid(g.parts().gun).unwrap().size, models::rocket_launcher().size);
        let before_rocket = g.wrecked;
        g.shoot(&mut e);
        assert_eq!(g.rockets.len(), 1);
        run(&mut g, &mut e, 60);
        assert!(g.rockets.is_empty(), "rocket did not detonate");
        assert!(g.wrecked > before_rocket + 100, "rocket wrecked {}", g.wrecked - before_rocket);

        // C4 throws a sticky charge onto intact barn wall above the rocket hole
        g.select_weapon(&mut e, Weapon::C4);
        point_camera_at(&mut e, &g, target + Vec3::Y * 22.0);
        let before_c4 = g.wrecked;
        g.shoot(&mut e);
        assert_eq!(g.c4_charges.len(), 1);
        run(&mut g, &mut e, 60);
        assert_eq!(g.c4_charges.len(), 1, "C4 should stay planted");
        assert_eq!(g.wrecked, before_c4, "C4 should not explode before detonate");
        let c4_hits = g.detonate_c4(&mut e);
        assert!(g.c4_charges.is_empty());
        assert!(c4_hits > 200, "C4 knocked {c4_hits}");

        // Railgun punches a deep tunnel straight through the barn
        g.select_weapon(&mut e, Weapon::Railgun);
        let rail_hits = g.shoot(&mut e);
        assert!(rail_hits > 80, "railgun knocked {rail_hits}");
    }

    #[test]
    fn tractor_takes_collision_damage_when_ramming_hard_wall() {
        let (mut g, mut e) = game();
        let t = tractor_base(&g).as_ivec3();
        // Build a thick stone wall directly north (-Z) of the tractor after a short run-up
        let wall_z = t.z - 55;
        for y in FLOOR..(FLOOR + 28) {
            for z in (wall_z - 6)..=wall_z {
                for x in (t.x - 16)..=(t.x + 16) {
                    e.world.set(IVec3::new(x, y, z), palette::STONE1);
                }
            }
        }
        let before = tractor_cubes(&g, &e);
        for _ in 0..140 {
            g.drive(&mut e, 1.0, 0.0, TICK);
            e.step_effects(TICK);
        }
        let after = tractor_cubes(&g, &e);
        assert!(after < before, "tractor should take self-damage ramming stone wall ({before} -> {after})");
    }

    /// Saves visual verification pictures of the farm world and HD tractor.
    #[test]
    fn pictures_of_the_game_can_be_taken() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 5);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        let look = |e: &mut Engine, from_m: (f32, f32, f32), to_m: (f32, f32, f32)| {
            let p = yard::map_to_world(from_m.0, from_m.1, from_m.2);
            let t = yard::map_to_world(to_m.0, to_m.1, to_m.2);
            let d = (t - p).normalize();
            e.camera.pos = p;
            e.camera.yaw = (-d.x).atan2(-d.z);
            e.camera.pitch = d.y.asin();
        };
        let shot = |e: &Engine, name: &str| {
            let Some(pixels) = voxel_engine::snapshot(e, 1280, 720) else {
                eprintln!("no GPU available: skipping {name}");
                return;
            };
            assert!(pixels.iter().any(|p| p[1] > p[0] && p[1] > p[2]), "no grass in {name}");
            voxel_engine::save_bmp(&dir.join(name), 1280, 720, &pixels).unwrap();
        };
        shot(&e, "yard-start.bmp");

        e.crosshair = false;
        look(&mut e, (68.0, -24.0, 32.0), (29.0, 20.0, 0.0));
        shot(&e, "yard-overview.bmp");

        look(&mut e, (30.0, -6.0, 13.0), (12.0, 13.0, 2.0));
        shot(&e, "yard-farmyard.bmp");

        look(&mut e, (51.0, 8.0, 3.0), (44.75, 13.0, 1.4));
        shot(&e, "yard-tractor.bmp");
    }
}
