//! Wreck Yard: a farm yard where everything is built from small cubes and all of it
//! breaks. Shoot it, blow it up, or drive the tractor through it.
//!
//! On foot: W A S D walk, Space jump, mouse aim, left button shoot, right button or G
//! throw a grenade, E climb into the tractor when close. In the tractor: W S drive,
//! A D steer, E get out. R rebuilds the yard.

mod models;
mod yard;

use voxel_engine::{
    overlaps_solid, raycast, step_body, Body, Config, Engine, Game, IVec3, KeyCode, Mat4, ModelId, MouseButton,
    Transform, Vec3, World,
};

const GRAVITY: f32 = -90.0;
const PLAYER_HALF: Vec3 = Vec3::new(2.5, 9.0, 2.5);
const WALK_SPEED: f32 = 40.0;
const JUMP_SPEED: f32 = 34.0;
const CAMERA_ON_FOOT: f32 = 40.0;
const CAMERA_DRIVING: f32 = 85.0;
/// How far above the head the camera looks, so the character does not hide the crosshair.
const CAMERA_RISE: f32 = 9.0;

const BULLET_POWER: u8 = 2;
const BULLET_RADIUS: f32 = 1.7;
const BULLET_REACH: f32 = 420.0;
const SHOT_GAP: f32 = 0.11;

const GRENADE_POWER: u8 = 3;
const GRENADE_RADIUS: f32 = 9.0;
const GRENADE_FUSE: f32 = 2.5;
const GRENADE_GAP: f32 = 0.5;
const GRENADE_THROW: f32 = 85.0;

/// Half the tractor's size: 26 wide, 30 tall, 46 long.
const TRACTOR_HALF: Vec3 = Vec3::new(13.0, 15.0, 23.0);
/// The tractor rolls over anything lower than this instead of hitting it.
const TRACTOR_CLEARANCE: f32 = 3.0;
/// Enough for wood and brick, and for earth: a tractor that has sunk into a grenade
/// crater ploughs its way back out.
const TRACTOR_POWER: u8 = 3;
/// How fast the tractor rises onto higher ground.
const TRACTOR_CLIMB: f32 = 20.0;
/// Slower than this the tractor just bumps into things.
const RAM_SPEED: f32 = 8.0;
const TRACTOR_TOP_SPEED: f32 = 48.0;
const TRACTOR_REVERSE_SPEED: f32 = 22.0;
const TRACTOR_PUSH: f32 = 40.0;
const TRACTOR_TURN: f32 = 1.5;
/// Speed lost per cube knocked out.
const RAM_DRAG: f32 = 0.008;
const ENTER_REACH: f32 = 36.0;
/// Where the wheels touch the ground, as (forward, right) of the tractor's middle:
/// front right, front left, rear right, rear left.
const WHEELS: [(f32, f32); 4] = [(15.0, 9.0), (15.0, -9.0), (-11.0, 10.0), (-11.0, -10.0)];
/// Front axle to rear axle, and left wheels to right wheels.
const WHEELBASE: f32 = 26.0;
const TRACK: f32 = 19.0;
/// The steepest the tractor leans, about 35 degrees.
const TRACTOR_MAX_TILT: f32 = 0.61;
/// A wheel hanging over a pit counts as no deeper than this below the highest wheel.
const WHEEL_DROP: f32 = 30.0;
/// Below this the tractor has fallen out of the world and is put back.
const LOST_BELOW: f32 = -30.0;

#[derive(Clone, Copy)]
struct Parts {
    person: ModelId,
    gun: ModelId,
    tractor: ModelId,
}

struct Grenade {
    body: Body,
    model: ModelId,
    fuse: f32,
}

struct Tractor {
    /// Where the middle of its underside is.
    pos: Vec3,
    /// Same sense as the camera's: 0 faces -Z, positive turns left.
    yaw: f32,
    /// Nose up is positive.
    pitch: f32,
    /// Right side up (leaning left) is positive.
    roll: f32,
    speed: f32,
    /// How high each wheel's footing is above `pos`. The lean and the height follow
    /// from these four.
    footing: [f32; 4],
    /// Each wheel's speed upwards; negative while it falls.
    falling: [f32; 4],
}

impl Tractor {
    fn parked() -> Self {
        Self { pos: yard::tractor_start(), yaw: 0.0, pitch: 0.0, roll: 0.0, speed: 0.0, footing: [0.0; 4], falling: [0.0; 4] }
    }

    /// How far the lean lifts a point of the underside above the middle of it.
    fn rise(&self, (forward, right): (f32, f32)) -> f32 {
        right * self.roll.sin() * self.pitch.cos() + forward * self.pitch.sin()
    }

    /// Where the bottom of a wheel is drawn.
    #[cfg(test)]
    fn wheel(&self, at: (f32, f32)) -> Vec3 {
        self.pos + self.forward() * at.0 + self.right() * at.1 + Vec3::Y * self.rise(at)
    }

    /// Takes the model's cubes to the world: yaw, then pitch, then roll, about the
    /// middle of the underside.
    fn matrix(&self) -> Mat4 {
        Mat4::from_translation(self.pos)
            * Mat4::from_rotation_y(self.yaw)
            * Mat4::from_rotation_x(self.pitch)
            * Mat4::from_rotation_z(self.roll)
            * Mat4::from_translation(-Vec3::new(TRACTOR_HALF.x, 0.0, TRACTOR_HALF.z))
    }

    fn forward(&self) -> Vec3 {
        Vec3::new(-self.yaw.sin(), 0.0, -self.yaw.cos())
    }

    fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }
}

struct WreckYard {
    parts: Option<Parts>,
    player: Body,
    tractor: Tractor,
    driving: bool,
    grenades: Vec<Grenade>,
    shot_wait: f32,
    grenade_wait: f32,
    /// Cubes knocked out of the yard so far.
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
            tractor: Tractor::parked(),
            driving: false,
            grenades: Vec::new(),
            shot_wait: 0.0,
            grenade_wait: 0.0,
            wrecked: 0,
        }
    }

    fn parts(&self) -> Parts {
        self.parts.expect("init runs before anything else")
    }

    /// Puts the yard, the tractor and the player back as they were.
    fn restart(&mut self, engine: &mut Engine) {
        let mut world = World::new(yard::WORLD_CHUNKS);
        yard::build(&mut world);
        engine.replace_world(world);
        for grenade in self.grenades.drain(..) {
            engine.remove_model(grenade.model);
        }
        engine.edit_model(self.parts().tractor, |grid| *grid = models::tractor());
        self.player = new_player();
        self.tractor = Tractor::parked();
        self.driving = false;
        self.wrecked = 0;
        self.place_models(engine);
    }

    fn title(&self) -> String {
        let hint = if self.driving { "E: get out" } else { "E: tractor   G: grenade" };
        format!("Wreck Yard   |   wrecked {} cubes   |   {hint}   R: rebuild", self.wrecked)
    }

    /// Where the gun fires from; inside the player's own box, so never inside a wall.
    fn head(&self) -> Vec3 {
        self.player.pos + Vec3::Y * 6.0
    }

    fn camera_target(&self, world: &World) -> Vec3 {
        if self.driving {
            return self.tractor.pos + Vec3::Y * 26.0;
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
        // Start level with the player, so nothing between camera and player is picked.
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

    /// Fires one bullet from the head towards whatever the crosshair is on.
    /// Returns how many cubes it knocked out.
    fn shoot(&mut self, engine: &mut Engine) -> usize {
        let parts = self.parts();
        let head = self.head();
        let Some(dir) = (self.aim_point(engine) - head).try_normalize() else {
            return 0;
        };
        let in_world = raycast(&engine.world, head, dir, BULLET_REACH);
        let on_model = engine.raycast_models(head, dir, BULLET_REACH, &[parts.person, parts.gun]);
        let world_distance = in_world.map_or(f32::INFINITY, |h| h.distance);
        let reach;
        let mut knocked = 0;
        match on_model {
            Some(hit) if hit.distance < world_distance => {
                reach = hit.distance;
                let removed = engine.carve_model_sphere(hit.id, hit.point + dir * 0.5, BULLET_RADIUS, BULLET_POWER);
                engine.debris.burst_at(&removed, hit.point - dir * 2.0, 26.0, &engine.palette);
                knocked = removed.len();
            }
            _ => {
                reach = world_distance.min(BULLET_REACH);
                if in_world.is_some() {
                    let at = head + dir * (world_distance + 0.6);
                    knocked = self.break_world(engine, at, BULLET_RADIUS, BULLET_POWER, 26.0);
                }
            }
        }
        // A short streak of sparks so the shot can be seen.
        let muzzle = head + dir * 6.0;
        let mut along = 0.0;
        while along < (reach - 6.0).min(160.0) {
            engine.debris.spawn_timed(muzzle + dir * along, dir * 60.0, [1.0, 0.92, 0.5], 0.05);
            along += 5.0;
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

    /// A grenade going off: a big hole in the world and in the tractor if it is close.
    fn explode(&mut self, engine: &mut Engine, at: Vec3) -> usize {
        let tractor = self.parts().tractor;
        let dented = engine.carve_model_sphere(tractor, at, GRENADE_RADIUS, GRENADE_POWER);
        engine.debris.burst_at(&dented, at, 45.0, &engine.palette);
        self.break_world(engine, at, GRENADE_RADIUS, GRENADE_POWER, 45.0) + dented.len()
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
            // Stopped short by a wall or the ground: it goes off on contact.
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

    /// Height of the ground under a point, looking no higher than the tractor can climb.
    fn ground_under(world: &World, at: Vec3) -> Option<f32> {
        let top = (at.y + TRACTOR_CLEARANCE).ceil() as i32 - 1;
        (0..=top)
            .rev()
            .find(|&y| world.is_solid(IVec3::new(at.x.floor() as i32, y, at.z.floor() as i32)))
            .map(|y| y as f32 + 1.0)
    }

    /// The ground under a wheel whose footing is at height `y`: the highest under its
    /// tread, so a hole has to be as big as the wheel before the wheel drops into it.
    fn wheel_ground(world: &World, t: &Tractor, at: (f32, f32), y: f32) -> Option<f32> {
        let (f, r) = (t.forward(), t.right());
        let wheel = Vec3::new(t.pos.x, y, t.pos.z) + f * at.0 + r * at.1;
        [(0.0, 0.0), (2.5, 1.5), (2.5, -1.5), (-2.5, 1.5), (-2.5, -1.5)]
            .iter()
            .filter_map(|&(a, b)| Self::ground_under(world, wheel + f * a + r * b))
            .reduce(f32::max)
    }

    /// Gravity for the tractor. Each wheel falls to the ground under it, or climbs
    /// slowly onto higher ground; the tractor then leans and sits as its wheels say.
    fn settle_tractor(&mut self, world: &World, dt: f32) {
        let t = &mut self.tractor;
        let mut h = t.footing.map(|above| t.pos.y + above);
        for (i, &at) in WHEELS.iter().enumerate() {
            match Self::wheel_ground(world, t, at, h[i]) {
                Some(ground) if ground >= h[i] => {
                    h[i] = ground.min(h[i] + TRACTOR_CLIMB * dt);
                    t.falling[i] = 0.0;
                }
                ground => {
                    t.falling[i] += GRAVITY * dt;
                    h[i] += t.falling[i] * dt;
                    if ground.is_some_and(|g| h[i] <= g) {
                        h[i] = ground.unwrap_or(h[i]);
                        t.falling[i] = 0.0;
                    }
                }
            }
        }
        // A wheel over a pit only hangs so far below the others.
        let lowest = h.iter().copied().fold(f32::NEG_INFINITY, f32::max) - WHEEL_DROP;
        for i in 0..4 {
            if h[i] < lowest {
                h[i] = lowest;
                t.falling[i] = 0.0;
            }
        }
        let limit = TRACTOR_MAX_TILT.sin();
        t.pitch = (((h[0] + h[1]) - (h[2] + h[3])) * 0.5 / WHEELBASE).clamp(-limit, limit).asin();
        t.roll = (((h[0] + h[2]) - (h[1] + h[3])) * 0.5 / TRACK).clamp(-limit, limit).asin();
        // Leaning like that, the lowest it can sit without a wheel below its footing.
        t.pos.y = WHEELS.iter().zip(h).map(|(&w, h)| h - t.rise(w)).fold(f32::NEG_INFINITY, f32::max);
        t.footing = h.map(|h| h - t.pos.y);
        if t.pos.y < LOST_BELOW {
            *t = Tractor::parked();
        }
    }

    /// One step of driving. `throttle` and `steer` run from -1 to 1 (steer: positive is
    /// left). Whatever the tractor is fast enough to break, it breaks. Returns how many
    /// cubes it knocked out.
    fn drive(&mut self, engine: &mut Engine, throttle: f32, steer: f32, dt: f32) -> usize {
        let t = &mut self.tractor;
        if throttle != 0.0 {
            t.speed += throttle * TRACTOR_PUSH * dt;
        } else {
            // Rolls to a stop on its own.
            t.speed -= t.speed.signum() * (TRACTOR_PUSH * 0.6 * dt).min(t.speed.abs());
        }
        t.speed = t.speed.clamp(-TRACTOR_REVERSE_SPEED, TRACTOR_TOP_SPEED);
        let new_yaw = t.yaw + steer * TRACTOR_TURN * (t.speed / TRACTOR_TOP_SPEED).clamp(-1.0, 1.0) * dt;
        let step = Vec3::new(-new_yaw.sin(), 0.0, -new_yaw.cos()) * t.speed * dt;
        let mut new_pos = t.pos + step;

        // The body from the clearance height up. Counting what blocks the place it is
        // in now as well means a tractor that got buried can still drive out. The box
        // stays upright; leaning, it starts above the highest wheel, so a tractor with
        // its nose in a hole does not plough up the flat ground under its tail.
        let power = if t.speed.abs() >= RAM_SPEED { TRACTOR_POWER } else { 0 };
        let half = TRACTOR_HALF - Vec3::Y * (TRACTOR_CLEARANCE * 0.5);
        let raised = WHEELS.iter().map(|&w| t.rise(w)).fold(0.0, f32::max);
        let lift = Vec3::Y * (TRACTOR_HALF.y + TRACTOR_CLEARANCE * 0.5 + raised);
        let here = engine.world.carve_oriented_box(t.pos + lift, half, t.yaw, power, &engine.palette);
        let there = engine.world.carve_oriented_box(new_pos + lift, half, new_yaw, power, &engine.palette);
        let size = engine.world.size().as_vec3();
        let margin = TRACTOR_HALF.z + 2.0;
        let off_the_map = new_pos.x < margin || new_pos.z < margin || new_pos.x > size.x - margin || new_pos.z > size.z - margin;
        if there.blocked > here.blocked || off_the_map {
            new_pos = t.pos;
            t.speed *= -0.3;
        } else {
            t.yaw = new_yaw;
        }

        t.pos = new_pos;
        self.settle_tractor(&engine.world, dt);
        let t = &mut self.tractor;

        let mut removed = here.removed;
        removed.extend(there.removed);
        if !removed.is_empty() {
            t.speed -= t.speed.signum() * (removed.len() as f32 * RAM_DRAG).min(t.speed.abs() * 0.5);
            let from = t.pos + Vec3::Y * 8.0 - t.forward() * t.speed.signum() * 10.0;
            engine.debris.burst(&removed, from, 22.0 + t.speed.abs() * 0.5, &engine.palette);
            engine.settle(&removed);
            self.wrecked += removed.len();
        }
        removed.len()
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
        // Step out beside the cab, or behind or in front if both sides are walled in.
        // With no room anywhere, stay in.
        let t = &self.tractor;
        let beside = TRACTOR_HALF.x + PLAYER_HALF.x + 2.0;
        let beyond = TRACTOR_HALF.z + PLAYER_HALF.z + 2.0;
        let up = Vec3::Y * (PLAYER_HALF.y + 0.5);
        let spots = [
            t.pos + t.right() * beside + up,
            t.pos - t.right() * beside + up,
            t.pos - t.forward() * beyond + up,
            t.pos + t.forward() * beyond + up,
        ];
        let Some(&spot) = spots.iter().find(|&&s| !overlaps_solid(&engine.world, s, PLAYER_HALF)) else {
            return false;
        };
        self.player = Body::new(spot, PLAYER_HALF);
        self.player.step_height = 2.5;
        self.tractor.speed = 0.0;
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
        // A parked tractor still settles onto the ground if it is blown away under it.
        self.drive(engine, 0.0, 0.0, dt);
        if self.player.pos.y < -30.0 {
            self.player = new_player();
        }

        self.shot_wait -= dt;
        self.grenade_wait -= dt;
        if engine.input.mouse_down(MouseButton::Left) && self.shot_wait <= 0.0 {
            self.shot_wait = SHOT_GAP;
            self.shoot(engine);
        }
        let throw = engine.input.mouse_pressed(MouseButton::Right) || engine.input.key_pressed(KeyCode::KeyG);
        if throw && self.grenade_wait <= 0.0 {
            self.grenade_wait = GRENADE_GAP;
            self.throw_grenade(engine);
        }
    }

    /// The tractor is not part of the world's cubes, so the walker is pushed out of it by hand.
    /// Never into a wall: squeezed between the two, the walker stays where they are.
    fn keep_out_of_tractor(&mut self, world: &World) {
        let t = &self.tractor;
        let d = self.player.pos - t.pos;
        if d.y - PLAYER_HALF.y > TRACTOR_HALF.y * 2.0 - 1.0 || d.y + PLAYER_HALF.y < 0.0 {
            return;
        }
        let (side, along) = (d.dot(t.right()), d.dot(-t.forward()));
        let deep_side = TRACTOR_HALF.x + PLAYER_HALF.x - side.abs();
        let deep_along = TRACTOR_HALF.z + PLAYER_HALF.z - along.abs();
        if deep_side <= 0.0 || deep_along <= 0.0 {
            return;
        }
        let sideways = t.right() * deep_side * if side < 0.0 { -1.0 } else { 1.0 };
        let lengthways = -t.forward() * deep_along * if along < 0.0 { -1.0 } else { 1.0 };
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
        let throttle = axis(KeyCode::KeyW, KeyCode::KeyS);
        let steer = axis(KeyCode::KeyA, KeyCode::KeyD);
        self.drive(engine, throttle, steer, dt);
    }

    /// Moves the models to where the game says things are.
    fn place_models(&self, engine: &mut Engine) {
        let parts = self.parts();
        engine.set_model_matrix(parts.tractor, self.tractor.matrix());
        engine.set_model_visible(parts.person, !self.driving);
        engine.set_model_visible(parts.gun, !self.driving);
        if self.driving {
            return;
        }
        // The walker always faces where the camera looks, gun raised along the line of sight.
        let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
        let yaw = engine.camera.yaw;
        engine.set_model_transform(parts.person, Transform { pos: feet, yaw, scale: 1.0 });
        let gun = Mat4::from_translation(feet)
            * Mat4::from_rotation_y(yaw)
            * Mat4::from_translation(Vec3::new(3.6, 10.0, -1.5))
            * Mat4::from_rotation_x(engine.camera.pitch)
            * Mat4::from_translation(-Vec3::new(1.0, 1.5, 9.0));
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
        yard::setup_palette(&mut engine.palette);
        models::setup_palette(&mut engine.palette);
        yard::build(&mut engine.world);
        engine.sky = [0.56, 0.74, 0.93];
        engine.gravity = GRAVITY;
        engine.sun_dir = Vec3::new(0.5, 0.55, 0.35);
        engine.ambient = 0.42;
        engine.haze = 0.016;
        engine.haze_range = 30.0;
        engine.debris.size = 0.8;
        engine.camera.far = 520.0;
        engine.camera.pitch = -0.12;
        self.parts = Some(Parts {
            person: engine.add_model(&models::person()),
            gun: engine.add_model(&models::gun()),
            tractor: engine.add_model(&models::tractor()),
        });
        self.place_models(engine);
        let target = self.camera_target(&engine.world);
        engine.camera.follow(&engine.world, target, CAMERA_ON_FOOT);
        engine.set_title(&self.title());
    }

    fn update(&mut self, engine: &mut Engine, dt: f32) {
        if engine.input.captured() {
            let look = engine.input.mouse_delta() * 0.0025;
            engine.camera.look(-look.x, -look.y);
        }
        if engine.input.key_pressed(KeyCode::KeyR) {
            self.restart(engine);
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
        self.place_models(engine);
        engine.crosshair = !self.driving;
        let target = self.camera_target(&engine.world);
        let distance = if self.driving { CAMERA_DRIVING } else { CAMERA_ON_FOOT };
        engine.camera.follow(&engine.world, target, distance);
        engine.set_title(&self.title());
    }
}

fn main() {
    voxel_engine::run(config(), WreckYard::new());
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::{Voxel, TICK};
    use yard::{FLOOR, TANK_BOTTOM};

    fn game() -> (WreckYard, Engine) {
        let mut engine = Engine::new(&config());
        let mut game = WreckYard::new();
        game.init(&mut engine);
        (game, engine)
    }

    /// What the window's loop does each tick.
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

    fn bricks(world: &World) -> usize {
        count(world, IVec3::new(230, FLOOR, 190), IVec3::new(340, FLOOR + 30, 270), &[yard::BRICK, yard::BRICK_DARK, yard::MORTAR])
    }

    /// Turns the view so the crosshair is on `target`. The camera always looks through
    /// the point it circles, so that point and the target give the direction.
    fn point_camera_at(engine: &mut Engine, game: &WreckYard, target: Vec3) {
        let pivot = game.camera_target(&engine.world);
        let d = (target - pivot).normalize();
        engine.camera.yaw = (-d.x).atan2(-d.z);
        engine.camera.pitch = d.y.asin();
        engine.camera.follow(&engine.world, pivot, CAMERA_ON_FOOT);
    }

    #[test]
    fn the_yard_stands_still_until_touched() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 60);
        assert_eq!(e.loose_chunks(), 0);
        assert_eq!(g.wrecked, 0);
        assert!(g.player.on_ground);
        assert!((g.player.pos.y - (FLOOR as f32 + 9.0)).abs() < 0.1);
        assert_eq!(g.tractor.pos, yard::tractor_start());
    }

    #[test]
    fn shooting_a_wall_knocks_a_hole_in_it() {
        let (mut g, mut e) = game();
        g.player.pos = Vec3::new(280.5, FLOOR as f32 + 9.01, 170.5);
        let before = bricks(&e.world);
        point_camera_at(&mut e, &g, Vec3::new(280.5, FLOOR as f32 + 10.0, 200.0));
        let knocked = g.shoot(&mut e);
        assert!(knocked >= 4, "{knocked}");
        assert_eq!(bricks(&e.world), before - knocked);
        assert_eq!(g.wrecked, knocked);
        assert!(!e.debris.is_empty());
        // Enough shots go right through a wall three cubes thick.
        for _ in 0..6 {
            g.shoot(&mut e);
        }
        let through = (FLOOR + 3..FLOOR + 14).any(|y| (200..=202).all(|z| !e.world.is_solid(IVec3::new(280, y, z))));
        assert!(through);
    }

    #[test]
    fn bullets_do_nothing_to_steel_or_the_ground() {
        let (mut g, mut e) = game();
        g.player.pos = Vec3::new(301.5, FLOOR as f32 + 9.01, 290.5);
        point_camera_at(&mut e, &g, Vec3::new(301.5, FLOOR as f32 + 12.0, 253.0));
        assert_eq!(g.shoot(&mut e), 0);
        point_camera_at(&mut e, &g, Vec3::new(301.5, FLOOR as f32 - 0.5, 275.0));
        assert_eq!(g.shoot(&mut e), 0);
        assert_eq!(g.wrecked, 0);
    }

    #[test]
    fn shooting_the_tractor_knocks_cubes_off_it() {
        let (mut g, mut e) = game();
        let t = g.tractor.pos;
        g.player.pos = t + Vec3::new(-40.0, 9.01, 10.0);
        let before = e.model_grid(g.parts().tractor).unwrap().solid_count();
        point_camera_at(&mut e, &g, t + Vec3::new(-13.0, 9.0, 11.0)); // a rear wheel
        let aim = g.aim_point(&e);
        let knocked = g.shoot(&mut e);
        assert!(knocked > 0, "aim {aim} head {} cam {} t {t}", g.head(), e.camera.pos);
        assert_eq!(e.model_grid(g.parts().tractor).unwrap().solid_count(), before - knocked);
        assert_eq!(g.wrecked, 0, "only the yard counts");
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
    fn the_water_tower_comes_down_when_its_legs_are_cut() {
        let (mut g, mut e) = game();
        let tank = [yard::TANK, yard::TANK_BAND];
        let (lo, hi) = (IVec3::new(50, FLOOR, 110), IVec3::new(130, 95, 190));
        let tank_cubes = count(&e.world, lo, hi, &tank);
        let top_of_tank = |w: &World| (FLOOR..96).rev().find(|&y| count(w, IVec3::new(lo.x, y, lo.z), IVec3::new(hi.x, y, hi.z), &tank) > 0);
        assert_eq!(top_of_tank(&e.world), Some(TANK_BOTTOM + 17));

        let legs = [(81.5, 141.5), (99.5, 141.5), (81.5, 159.5), (99.5, 159.5)];
        for &(x, z) in &legs[..3] {
            g.explode(&mut e, Vec3::new(x, FLOOR as f32 + 8.0, z));
        }
        assert_eq!(e.loose_chunks(), 0, "one leg still holds it up");
        g.explode(&mut e, Vec3::new(legs[3].0, FLOOR as f32 + 8.0, legs[3].1));
        assert!(e.loose_chunks() >= 1, "nothing fell");

        let mut ticks = 0;
        while e.loose_chunks() > 0 && ticks < 1200 {
            run(&mut g, &mut e, 1);
            ticks += 1;
        }
        assert_eq!(e.loose_chunks(), 0, "wreckage never came to rest");
        let top = top_of_tank(&e.world).expect("the tank vanished");
        assert!(top < TANK_BOTTOM + 17 - 4, "tank top still at {top}");
        let left = count(&e.world, IVec3::new(0, 0, 0), e.world.size() - 1, &tank);
        assert!(left * 10 > tank_cubes * 7, "{left} of {tank_cubes} tank cubes left");
    }

    #[test]
    fn the_tractor_drives_through_a_brick_wall() {
        let (mut g, mut e) = game();
        let before = bricks(&e.world);
        let mut slowed = false;
        for _ in 0..150 {
            let speed = g.tractor.speed;
            let knocked = g.drive(&mut e, 1.0, 0.0, TICK);
            slowed |= knocked > 0 && g.tractor.speed < speed;
            e.step_effects(TICK);
        }
        assert!(g.tractor.pos.z < 170.0, "stuck at {}", g.tractor.pos);
        assert!(slowed, "the wall cost it no speed");
        assert!(before - bricks(&e.world) > 1000);
        assert!(g.wrecked > 1000);
        // A gap as wide and as tall as the tractor.
        for x in [258, 270, 282] {
            for y in [FLOOR + 4, FLOOR + 18] {
                assert!(!e.world.is_solid(IVec3::new(x, y, 201)), "wall still there at {x},{y}");
            }
        }
        // The rest of the wall stands.
        assert!(e.world.is_solid(IVec3::new(245, FLOOR + 10, 201)));
        assert!(e.world.is_solid(IVec3::new(320, FLOOR + 10, 201)));
    }

    #[test]
    fn a_slow_tractor_only_bumps_the_wall() {
        let (mut g, mut e) = game();
        // Its nose a fraction of a cube from the bricks: no room for a run-up.
        g.tractor.pos.z = 203.0 + TRACTOR_HALF.z - 0.3;
        let before = bricks(&e.world);
        for _ in 0..120 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        assert_eq!(bricks(&e.world), before);
        assert!(g.tractor.pos.z > 203.0 + TRACTOR_HALF.z - 0.6);
        assert_eq!(g.wrecked, 0);
    }

    #[test]
    fn steel_stops_the_tractor() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(301.5, FLOOR as f32, 310.0);
        let steel = |w: &World| count(w, IVec3::new(295, FLOOR, 245), IVec3::new(308, FLOOR + 30, 258), &[yard::STEEL]);
        let before = steel(&e.world);
        for _ in 0..300 {
            g.drive(&mut e, 1.0, 0.0, TICK);
            assert!(g.tractor.pos.z > 254.0 + TRACTOR_HALF.z - 0.5, "went into the post: {}", g.tractor.pos);
        }
        assert_eq!(steel(&e.world), before);
    }

    #[test]
    fn steering_turns_the_tractor_and_it_stays_on_the_map() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 345.0);
        for _ in 0..90 {
            g.drive(&mut e, 1.0, 1.0, TICK);
        }
        assert!(g.tractor.yaw > 0.8, "{}", g.tractor.yaw);
        assert!(g.tractor.pos.x < 195.0, "left is -X when facing -Z: {}", g.tractor.pos);
        for _ in 0..1200 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        let (p, size) = (g.tractor.pos, e.world.size().as_vec3());
        assert!(p.x > 20.0 && p.z > 20.0 && p.x < size.x - 20.0 && p.z < size.z - 20.0, "{p}");
        assert_eq!(p.y, FLOOR as f32);
    }

    #[test]
    fn getting_in_and_out_of_the_tractor() {
        let (mut g, mut e) = game();
        assert!(!g.toggle_tractor(&e), "too far away to get in");
        g.player.pos = g.tractor.pos + Vec3::new(20.0, 9.01, 0.0);
        assert!(g.toggle_tractor(&e));
        assert!(g.driving);
        for _ in 0..30 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        assert!(g.toggle_tractor(&e));
        assert!(!g.driving);
        assert!(!overlaps_solid(&e.world, g.player.pos, PLAYER_HALF));
        assert!((g.player.pos - g.tractor.pos).length() < 30.0);
        run(&mut g, &mut e, 30);
        assert!(g.player.on_ground);
    }

    #[test]
    fn walking_into_the_parked_tractor_is_not_possible() {
        let (mut g, mut e) = game();
        g.player.pos = g.tractor.pos + Vec3::new(5.0, 9.01, 0.0);
        g.keep_out_of_tractor(&e.world);
        let side = (g.player.pos - g.tractor.pos).x;
        assert!(side >= TRACTOR_HALF.x + PLAYER_HALF.x - 0.01, "{side}");

        // With a wall where the push would end, the walker is not shoved into it.
        let wall_x = (g.tractor.pos.x + TRACTOR_HALF.x) as i32 + 2;
        for y in FLOOR..FLOOR + 20 {
            for z in 200..280 {
                e.world.set(IVec3::new(wall_x, y, z), yard::STEEL);
            }
        }
        g.player.pos = g.tractor.pos + Vec3::new(12.0, 9.01, 0.0);
        g.keep_out_of_tractor(&e.world);
        assert!(!overlaps_solid(&e.world, g.player.pos, PLAYER_HALF), "pushed into the wall at {}", g.player.pos);
    }

    #[test]
    fn the_tractor_drives_out_of_grenade_craters() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 320.0);
        for dx in [-13.0, 0.0, 13.0] {
            for dz in [-13.0, 0.0, 13.0] {
                g.explode(&mut e, g.tractor.pos + Vec3::new(dx, -2.0, dz));
            }
        }
        for _ in 0..60 {
            g.drive(&mut e, 0.0, 0.0, TICK);
        }
        assert!(g.tractor.pos.y < FLOOR as f32 - 2.0, "it should have sunk: {}", g.tractor.pos);
        // Rock it back and forth the way a player would.
        for round in 0..6 {
            let throttle = if round % 2 == 0 { 1.0 } else { -1.0 };
            for _ in 0..90 {
                g.drive(&mut e, throttle, 0.0, TICK);
            }
        }
        for _ in 0..240 {
            g.drive(&mut e, 1.0, 0.0, TICK);
        }
        assert!(g.tractor.pos.z < 250.0, "still stuck at {}", g.tractor.pos);
    }

    /// How far each wheel is above the ground under it.
    fn wheel_gaps(g: &WreckYard, e: &Engine) -> [f32; 4] {
        let t = &g.tractor;
        WHEELS.map(|w| t.wheel(w).y - WreckYard::wheel_ground(&e.world, t, w, t.wheel(w).y).unwrap())
    }

    /// Grenades going off just under the ground at these (forward, right) spots of the tractor.
    fn crater_under(g: &mut WreckYard, e: &mut Engine, spots: &[(f32, f32)]) {
        let t = &g.tractor;
        let places: Vec<Vec3> = spots.iter().map(|&(f, r)| t.pos + t.forward() * f + t.right() * r - Vec3::Y * 2.0).collect();
        for at in places {
            g.explode(e, at);
        }
    }

    #[test]
    fn the_tractor_falls_into_a_crater_under_it() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 320.0);
        let mut spots = Vec::new();
        for f in [-26.0, -13.0, 0.0, 13.0, 26.0] {
            for r in [-13.0, 0.0, 13.0] {
                spots.push((f, r));
            }
        }
        crater_under(&mut g, &mut e, &spots);
        let mut heights = vec![g.tractor.pos.y];
        for _ in 0..120 {
            g.drive(&mut e, 0.0, 0.0, TICK);
            heights.push(g.tractor.pos.y);
        }
        // It falls: a little in the first tick, more in each one after.
        let drops: Vec<f32> = heights.windows(2).map(|w| w[0] - w[1]).collect();
        assert!(drops[0] > 0.0 && drops[0] < 0.1, "first tick dropped {}", drops[0]);
        for pair in drops[..5].windows(2) {
            assert!(pair[1] > pair[0] + 0.01, "not speeding up: {:?}", &drops[..6]);
        }
        // And lands on the bottom, where it stays.
        let y = g.tractor.pos.y;
        assert!(y < FLOOR as f32 - 3.0, "it should be down in the crater: {}", g.tractor.pos);
        assert_eq!(heights[100], y, "still moving");
        assert_eq!(g.tractor.falling, [0.0; 4]);
        let gaps = wheel_gaps(&g, &e);
        assert!(gaps.iter().all(|&gap| gap > -0.01), "a wheel is in the ground: {gaps:?}");
        assert!(gaps.iter().any(|&gap| gap < 0.01), "no wheel is on the ground: {gaps:?}");
    }

    #[test]
    fn the_nose_drops_into_a_hole_under_the_front_wheels() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 320.0);
        crater_under(&mut g, &mut e, &[WHEELS[0], WHEELS[1]]);
        g.drive(&mut e, 0.0, 0.0, TICK);
        assert!(g.tractor.pitch < 0.0 && g.tractor.pitch > -0.1, "it should tip over, not snap: {}", g.tractor.pitch);
        for _ in 0..120 {
            g.drive(&mut e, 0.0, 0.0, TICK);
        }
        let t = &g.tractor;
        assert!(t.pitch < -0.2 && t.pitch >= -TRACTOR_MAX_TILT, "pitch {}", t.pitch);
        assert!(t.roll.abs() < 0.05, "roll {}", t.roll);
        // Front wheels down in the hole, rear wheels still on the yard.
        assert!(t.wheel(WHEELS[0]).y < FLOOR as f32 - 4.0, "front wheel at {}", t.wheel(WHEELS[0]));
        assert!((t.wheel(WHEELS[2]).y - FLOOR as f32).abs() < 0.5, "rear wheel at {}", t.wheel(WHEELS[2]));
        assert!((t.wheel(WHEELS[3]).y - FLOOR as f32).abs() < 0.5, "rear wheel at {}", t.wheel(WHEELS[3]));
        let gaps = wheel_gaps(&g, &e);
        assert!(gaps.iter().all(|&gap| gap > -0.01 && gap < 1.0), "wheels off the ground: {gaps:?}");
    }

    #[test]
    fn the_tractor_leans_into_a_hole_under_one_side() {
        for (side, wheels) in [(1.0, [WHEELS[0], WHEELS[2]]), (-1.0, [WHEELS[1], WHEELS[3]])] {
            let (mut g, mut e) = game();
            g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 320.0);
            crater_under(&mut g, &mut e, &wheels);
            for _ in 0..120 {
                g.drive(&mut e, 0.0, 0.0, TICK);
            }
            let t = &g.tractor;
            // Positive roll lifts the right side, so a hole on the right makes it negative.
            assert!(t.roll * side < -0.2 && t.roll.abs() <= TRACTOR_MAX_TILT, "side {side}: roll {}", t.roll);
            assert!(t.pitch.abs() < 0.1, "side {side}: pitch {}", t.pitch);
            let (low, high) = if side > 0.0 { (WHEELS[0], WHEELS[1]) } else { (WHEELS[1], WHEELS[0]) };
            assert!(t.wheel(low).y < FLOOR as f32 - 4.0, "side {side}: low wheel at {}", t.wheel(low));
            assert!((t.wheel(high).y - FLOOR as f32).abs() < 0.5, "side {side}: high wheel at {}", t.wheel(high));
        }
    }

    #[test]
    fn the_tractor_drives_through_a_crater_and_levels_out_again() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 345.0);
        // A crater across its path, wide enough for both front wheels.
        crater_under(&mut g, &mut e, &[(50.0, -9.0), (50.0, 0.0), (50.0, 9.0)]);
        let (mut steepest, mut highest) = (0.0f32, f32::MIN);
        for _ in 0..240 {
            let before = g.tractor.pos.y;
            g.drive(&mut e, 0.6, 0.0, TICK);
            let t = &g.tractor;
            steepest = steepest.min(t.pitch);
            highest = highest.max(t.pos.y);
            assert!(t.pos.y - before <= TRACTOR_CLIMB * TICK + 1e-4, "popped up from {before} to {}", t.pos.y);
            assert!(t.pitch.abs() <= TRACTOR_MAX_TILT && t.roll.abs() <= TRACTOR_MAX_TILT);
        }
        let t = &g.tractor;
        assert!(steepest < -0.15, "the nose never dipped: {steepest}");
        assert!(highest <= FLOOR as f32 + 0.5, "it rose above the yard: {highest}");
        assert!(t.pos.z < 270.0, "stuck in the crater at {}", t.pos);
        assert!((t.pos.y - FLOOR as f32).abs() < 0.01 && t.pitch.abs() < 0.01 && t.roll.abs() < 0.01, "not level: {} pitch {} roll {}", t.pos, t.pitch, t.roll);
    }

    #[test]
    fn the_tractor_stays_level_on_flat_ground() {
        let (mut g, mut e) = game();
        g.tractor.pos = Vec3::new(200.0, FLOOR as f32, 345.0);
        for tick in 0..400 {
            let steer = if tick < 200 { 1.0 } else { -1.0 };
            g.drive(&mut e, 1.0, steer, TICK);
            let t = &g.tractor;
            assert_eq!((t.pos.y, t.pitch, t.roll), (FLOOR as f32, 0.0, 0.0), "at tick {tick}, {}", t.pos);
            assert_eq!((t.footing, t.falling), ([0.0; 4], [0.0; 4]), "at tick {tick}");
        }
    }

    #[test]
    fn the_tractor_is_drawn_leaning() {
        let (mut g, mut e) = game();
        g.tractor.pitch = -0.3;
        g.tractor.roll = 0.2;
        g.tractor.yaw = 0.7;
        g.place_models(&mut e);
        let m = e.model_matrix(g.parts().tractor).unwrap();
        let t = &g.tractor;
        // The middle of the underside stays where the tractor is.
        let middle = m.transform_point3(Vec3::new(TRACTOR_HALF.x, 0.0, TRACTOR_HALF.z));
        assert!((middle - t.pos).length() < 1e-3, "{middle}");
        // The cubes over each wheel are where the game thinks the wheel is: nose down, right side up.
        for w in WHEELS {
            let drawn = m.transform_point3(Vec3::new(TRACTOR_HALF.x + w.1, 0.0, TRACTOR_HALF.z - w.0));
            assert!((drawn.y - t.wheel(w).y).abs() < 1e-3, "wheel {w:?} drawn at {drawn}, expected {}", t.wheel(w));
            assert!((drawn - t.wheel(w)).length() < 2.0, "wheel {w:?} drawn at {drawn}, expected {}", t.wheel(w));
        }
        assert!(t.wheel(WHEELS[0]).y < t.wheel(WHEELS[2]).y, "nose down");
        assert!(t.wheel(WHEELS[0]).y > t.wheel(WHEELS[1]).y, "right side up");
    }

    #[test]
    fn a_parked_tractor_that_falls_out_of_the_world_comes_back() {
        let (mut g, mut e) = game();
        // Under the world there is nothing to land on.
        g.tractor.pos.y = -6.0;
        run(&mut g, &mut e, 5);
        assert!(g.tractor.pos.y < -6.0 && g.tractor.pos.y > -7.0 && g.tractor.falling[0] < 0.0, "it should be falling: {}", g.tractor.pos);
        run(&mut g, &mut e, 120);
        assert_eq!(g.tractor.pos, yard::tractor_start());
        assert_eq!(g.tractor.falling, [0.0; 4]);
    }

    #[test]
    fn rebuilding_drops_wreckage_that_is_still_falling() {
        let (mut g, mut e) = game();
        for (x, z) in [(81.5, 141.5), (99.5, 141.5), (81.5, 159.5), (99.5, 159.5)] {
            g.explode(&mut e, Vec3::new(x, FLOOR as f32 + 8.0, z));
        }
        assert!(e.loose_chunks() > 0);
        g.restart(&mut e);
        assert_eq!(e.loose_chunks(), 0);
        assert!(e.debris.is_empty());
    }

    #[test]
    fn rebuilding_puts_everything_back() {
        let (mut g, mut e) = game();
        let before = bricks(&e.world);
        let tractor_cubes = e.model_grid(g.parts().tractor).unwrap().solid_count();
        g.explode(&mut e, Vec3::new(270.0, FLOOR as f32 + 14.0, 210.0));
        assert!(bricks(&e.world) < before);
        assert!(e.model_grid(g.parts().tractor).unwrap().solid_count() < tractor_cubes);
        g.restart(&mut e);
        assert_eq!(bricks(&e.world), before);
        assert_eq!(e.model_grid(g.parts().tractor).unwrap().solid_count(), tractor_cubes);
        assert_eq!(g.wrecked, 0);
        assert!(e.full_remesh_requested());
    }

    #[test]
    fn title_tells_the_score_and_the_keys() {
        let (mut g, _e) = game();
        g.wrecked = 42;
        assert_eq!(g.title(), "Wreck Yard   |   wrecked 42 cubes   |   E: tractor   G: grenade   R: rebuild");
        g.driving = true;
        assert!(g.title().contains("E: get out"));
    }

    /// Not a rule check: a picture of the tractor with its nose in a crater.
    #[test]
    fn picture_of_the_tractor_in_a_hole() {
        let (mut g, mut e) = game();
        let front = g.tractor.pos + g.tractor.forward() * 15.0;
        for side in [-9.0, 9.0] {
            g.explode(&mut e, front + g.tractor.right() * side - Vec3::Y * 2.0);
        }
        run(&mut g, &mut e, 120);
        e.crosshair = false;
        e.camera.pos = g.tractor.pos + Vec3::new(-70.0, 25.0, -10.0);
        e.camera.yaw = -1.45;
        e.camera.pitch = -0.2;
        let Some(pixels) = voxel_engine::snapshot(&e, 1280, 720) else {
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        voxel_engine::save_bmp(&dir.join("yard-hole.bmp"), 1280, 720, &pixels).unwrap();
    }

    /// Not a rule check: saves pictures of the game for a person to look at.
    #[test]
    fn pictures_of_the_game_can_be_taken() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 5);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        let shot = |e: &Engine, name: &str| {
            let Some(pixels) = voxel_engine::snapshot(e, 1280, 720) else {
                eprintln!("no GPU available: skipping {name}");
                return;
            };
            assert!(pixels.iter().any(|p| p[1] > p[0] && p[1] > p[2]), "no grass in {name}");
            voxel_engine::save_bmp(&dir.join(name), 1280, 720, &pixels).unwrap();
        };
        shot(&e, "yard-start.bmp");

        // The whole yard from above.
        e.crosshair = false;
        e.camera.pos = Vec3::new(330.0, 150.0, 400.0);
        e.camera.yaw = 0.62;
        e.camera.pitch = -0.5;
        shot(&e, "yard-overview.bmp");

        // Inside the barn, looking at the light coming through the roof.
        e.camera.pos = Vec3::new(162.0, FLOOR as f32 + 7.0, 117.0);
        e.camera.yaw = -2.3;
        e.camera.pitch = 0.3;
        shot(&e, "yard-barn.bmp");

        // The tractor half way through the wall.
        g.driving = true;
        for _ in 0..62 {
            g.drive(&mut e, 1.0, 0.0, TICK);
            e.step_effects(TICK);
        }
        g.place_models(&mut e);
        e.camera.pos = g.tractor.pos + Vec3::new(55.0, 30.0, -50.0);
        e.camera.yaw = 2.3;
        e.camera.pitch = -0.3;
        shot(&e, "yard-ram.bmp");

        // The water tower just after its legs went.
        for (x, z) in [(81.5, 141.5), (99.5, 141.5), (81.5, 159.5), (99.5, 159.5)] {
            g.explode(&mut e, Vec3::new(x, FLOOR as f32 + 8.0, z));
        }
        for _ in 0..22 {
            e.step_effects(TICK);
        }
        e.camera.pos = Vec3::new(150.0, FLOOR as f32 + 30.0, 215.0);
        e.camera.yaw = 0.75;
        e.camera.pitch = 0.05;
        shot(&e, "yard-tower.bmp");
    }
}
