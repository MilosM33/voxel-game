//! Micro Yard: a voxel farm you can harvest and replant.
//! Drivable tractor, scythe, rifle, grenades, collapse and a day/night cycle.
//!
//! Controls:
//! - On foot: W A S D walk, Space jump, Mouse aim
//! - LMB scythe (harvests wheat and ripe crops) or rifle, RMB/G grenade
//! - F plant the selected seed on the soil you are looking at, or feed the animal
//!   you are looking at. 3 wheat, 4 pumpkin, 5 tomato, 6 potato, 7 cabbage.
//! - Wheat in the barn is not money. Tab opens the market on the sell page;
//!   1-7 sell a whole stack. X switches to the buy page.
//! - E climb into the tractor (it mows and harvests), V toggle 1st/3rd person
//! - In tractor: W S drive, A D steer, Space brake, E get out
//! - R: rebuild world & tractor, `[` / `]`: rewind / fast-forward time of day, T: pause/resume clock

mod animals;
mod country;
mod courtyard;
mod farm;
mod hud;
mod market;
mod models;
mod palette;

use std::f32::consts::PI;

use voxel_engine::achievements::PLAY_SECONDS;
use voxel_engine::Achievement;
#[cfg(test)]
use voxel_engine::TICK;

use voxel_engine::{
    overlaps_solid, raycast, step_body, Body, Config, Controls, Engine, Game, KeyCode, Mat4,
    ModelId, MouseButton, Quat, Transform, Vec3, Vehicle, VehicleSpec, WheelSpec, World,
};

const GRAVITY: f32 = -680.0;
const PLAYER_HALF: Vec3 = Vec3::new(14.0, 52.0, 14.0);
const EYE_OFFSET: f32 = 42.0;
const WALK_SPEED: f32 = 225.0;
const JUMP_SPEED: f32 = 330.0;
const CAMERA_ON_FOOT: f32 = 140.0;
const CAMERA_DRIVING: f32 = 360.0;
const CAMERA_RISE: f32 = 34.0;

const BULLET_POWER: u8 = palette::HARD;
const BULLET_RADIUS: f32 = 2.6;
const BULLET_REACH: f32 = 2400.0;
const SHOT_GAP: f32 = 0.09;

const SCYTHE_SWING_TIME: f32 = 0.30;
/// The swath one swing clears, measured from the player: how far ahead it starts and
/// ends, half its width, and how far below and above the feet it reaches. It runs from
/// under the feet to over the head so a swing mows to the ground wherever the player looks.
const SCYTHE_NEAR: f32 = 6.0;
const SCYTHE_REACH: f32 = 76.0;
const SCYTHE_HALF_WIDTH: f32 = 42.0;
const SCYTHE_BELOW: f32 = 24.0;
const SCYTHE_ABOVE: f32 = 124.0;
/// How far in front of the player a seed can be planted.
const PLANT_REACH: f32 = 150.0;

const GRENADE_POWER: u8 = palette::GROUND;
const GRENADE_RADIUS: f32 = 30.0;
const GRENADE_FUSE: f32 = 2.2;
const GRENADE_GAP: f32 = 0.5;
const GRENADE_THROW: f32 = 520.0;

/// Tractor vehicle physics dimensions (matching the high-detail sculpted tractor model).
const TRACTOR_HALF: Vec3 = Vec3::new(64.0, 74.0, 90.0);
const BODY_ORIGIN_Y: f32 = 74.0;
const TRACTOR_HULL_HALF: Vec3 = Vec3::new(38.0, 46.0, 82.0);
const TRACTOR_MASS: f32 = 1600.0;
const WHEEL_REST: f32 = 14.0;
const WHEEL_TRAVEL: f32 = 10.0;
const TRACTOR_POWER: u8 = palette::GROUND;
const RAM_SPEED: f32 = 12.0;
const TRACTOR_TOP_SPEED: f32 = 240.0;
const TRACTOR_REVERSE_SPEED: f32 = 110.0;
const TRACTOR_PUSH: f32 = 210.0;
const TRACTOR_MAX_STEER: f32 = 0.52;
const RAM_DRAG: f32 = 0.00025;
const ENTER_REACH: f32 = 195.0;
const LOST_BELOW: f32 = -80.0;

const DAY_LENGTH: f32 = 600.0;
const CLOCK_SPEED: f32 = 4.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Scythe,
    Rifle,
}

#[derive(Clone, Copy)]
struct Parts {
    person: ModelId,
    gun: ModelId,
    scythe: ModelId,
    /// Fists on the tool. The right hand is the rear one, the left is further along.
    right_hand: ModelId,
    left_hand: ModelId,
    /// Sleeves posed from the shoulders onto those fists. Third person only.
    right_upper: ModelId,
    right_fore: ModelId,
    left_upper: ModelId,
    left_fore: ModelId,
    tractor: ModelId,
    wheels: [ModelId; 4],
    wheel_half_grids: [Vec3; 4],
}

/// Point on the snath the scythe turns about: between the two hands, nearer the rear one.
const SCYTHE_GRIP: Vec3 = Vec3::new(13.5, 3.5, 20.0);
/// Wood of the rifle grip, where the rear hand closes.
const RIFLE_GRIP: Vec3 = Vec3::new(1.5, 1.0, 8.0);
/// One body voxel, and the sleeve bones posed from the shoulders onto the fists.
const PERSON_SCALE: f32 = 5.8;
const UPPER_ARM_VOXELS: i32 = 4;
const FOREARM_VOXELS: i32 = 5;
/// A 2×2 sleeve at this scale is narrower than the fist, so the cuff wraps it.
const SLEEVE_SCALE: f32 = 5.0;

/// Slow motion of a held tool. It is applied at the hand, so the blade or the
/// muzzle travels further than the fingers.
#[derive(Clone, Copy)]
struct HoldSway {
    shift: Vec3,
    yaw: f32,
    pitch: f32,
    roll: f32,
}

impl HoldSway {
    fn still() -> Self {
        Self { shift: Vec3::ZERO, yaw: 0.0, pitch: 0.0, roll: 0.0 }
    }

    fn scaled(self, k: f32) -> Self {
        Self {
            shift: self.shift * k,
            yaw: self.yaw * k,
            pitch: self.pitch * k,
            roll: self.roll * k,
        }
    }
}

/// Breathing, a small twist of the wrists, and a step bob when `speed` is a walk.
fn hold_sway(tick: u32, speed: f32) -> HoldSway {
    let t = tick as f32 / 60.0;
    let walk = (speed / WALK_SPEED).clamp(0.0, 1.0);
    let breathe = (t * 1.6).sin();
    let grip = (t * 2.3 + 0.4).sin();
    let step = (t * 9.2).sin() * walk;
    let step_side = (t * 9.2).cos() * walk;
    HoldSway {
        shift: Vec3::new(0.4 * grip + 0.8 * step_side, 0.65 * breathe + 1.6 * step, 0.2 * breathe),
        yaw: 0.05 * grip + 0.04 * step_side,
        pitch: 0.11 * breathe + 0.07 * step,
        roll: 0.16 * grip + 0.05 * step_side,
    }
}

fn sway_matrix(sway: HoldSway) -> Mat4 {
    Mat4::from_translation(sway.shift)
        * Mat4::from_rotation_y(sway.yaw)
        * Mat4::from_rotation_x(sway.pitch)
        * Mat4::from_rotation_z(sway.roll)
}

/// 0 at rest, 1 at the middle of a scythe swing.
fn swing_slash(swing_timer: f32) -> f32 {
    if swing_timer <= 0.0 {
        0.0
    } else {
        let t = 1.0 - (swing_timer / SCYTHE_SWING_TIME).clamp(0.0, 1.0);
        (t * PI).sin()
    }
}

fn view_basis(head: Vec3, yaw: f32, pitch: f32) -> Mat4 {
    Mat4::from_translation(head) * Mat4::from_rotation_y(yaw) * Mat4::from_rotation_x(pitch)
}

/// First-person scythe. The rear hand is the pivot: the snath runs forward and
/// down from it, and the blade sweeps left with the tip below the root.
fn scythe_hold_matrix(sway: HoldSway, slash: f32) -> Mat4 {
    let sway = sway.scaled(1.0 - slash);
    let rest = Vec3::new(9.5, -7.2, -26.8);
    let slash_shift = Vec3::new(-10.0 * slash, 1.2 * slash, -3.0 * slash);
    Mat4::from_translation(rest + slash_shift)
        * sway_matrix(sway)
        * Mat4::from_rotation_y(0.28 + slash * 0.55)
        * Mat4::from_rotation_x(-0.17 + slash * 0.04)
        * Mat4::from_rotation_z(0.31 + slash * 0.12)
        * Mat4::from_scale(Vec3::splat(1.45))
        * Mat4::from_translation(-SCYTHE_GRIP)
}

/// First-person rifle, shouldered in the lower right with the muzzle toward the crosshair.
fn rifle_hold_matrix(sway: HoldSway) -> Mat4 {
    Mat4::from_translation(Vec3::new(6.0, -6.0, -26.0))
        * sway_matrix(sway)
        * Mat4::from_rotation_y(0.35)
        * Mat4::from_rotation_x(0.05)
        * Mat4::from_rotation_z(-0.35)
        * Mat4::from_scale(Vec3::splat(1.7))
        * Mat4::from_translation(-RIFLE_GRIP)
}

/// Third-person scythe: low, in front of the chest, only nodding a little with the view.
/// Far enough forward that both cuffs clear the torso and the sleeves can reach them.
fn third_person_scythe(feet: Vec3, yaw: f32, look_pitch: f32, sway: HoldSway) -> Mat4 {
    Mat4::from_translation(feet)
        * Mat4::from_rotation_y(yaw)
        * Mat4::from_translation(Vec3::new(4.0, 50.0, -34.0))
        * Mat4::from_rotation_x(look_pitch * 0.22)
        * sway_matrix(sway)
        * Mat4::from_rotation_y(0.40)
        * Mat4::from_rotation_x(-0.80)
        * Mat4::from_rotation_z(0.50)
        * Mat4::from_scale(Vec3::splat(1.75))
        * Mat4::from_translation(-SCYTHE_GRIP)
}

/// Third-person rifle held out in front of the chest, following the aim.
/// Scaled up from the viewmodel so the fists match the body and the sleeves.
fn third_person_rifle(feet: Vec3, yaw: f32, look_pitch: f32, sway: HoldSway) -> Mat4 {
    Mat4::from_translation(feet)
        * Mat4::from_rotation_y(yaw)
        * Mat4::from_translation(Vec3::new(6.0, 62.0, -32.0))
        * Mat4::from_rotation_x(look_pitch)
        * sway_matrix(sway)
        * Mat4::from_rotation_y(0.05)
        * Mat4::from_rotation_z(0.15)
        * Mat4::from_scale(Vec3::splat(4.8))
        * Mat4::from_translation(-RIFLE_GRIP)
}

/// Puts a fist on `tool`. `anchor` is a point in the tool's voxel grid; the hand's
/// hole lands there. `fit` scales the fist in that grid (1 matches the scythe snath).
fn fist_on_tool(tool: Mat4, anchor: Vec3, orient: Mat4, fit: f32) -> Mat4 {
    let hole = Vec3::new(3.5, 3.5, 3.0);
    tool * Mat4::from_translation(anchor)
        * orient
        * Mat4::from_scale(Vec3::splat(fit))
        * Mat4::from_translation(-hole)
}

/// How tightly the fingers are closed this tick, as a scale on the fist.
fn grip_fit(tick: u32) -> f32 {
    let clench = 0.5 + 0.5 * (tick as f32 / 60.0 * 2.2).sin();
    0.90 + 0.10 * clench
}

/// Two fists on the tool. The rear hand is the right, the further one the left.
/// While the scythe is swinging the extra wrist twist eases off so the slash stays clean.
fn fist_matrices(tool: Mat4, kind: Tool, tick: u32, slash: f32) -> (Mat4, Mat4) {
    let fit = grip_fit(tick);
    let twist = (tick as f32 / 60.0 * 2.1).sin() * 0.10 * (1.0 - slash);
    match kind {
        Tool::Scythe => (
            // Both wrists point back along the snath, toward the player.
            fist_on_tool(tool, Vec3::new(13.5, 3.5, 21.5), Mat4::from_rotation_z(0.15 + twist), fit),
            fist_on_tool(tool, Vec3::new(13.5, 3.5, 12.0), Mat4::from_rotation_z(-0.20 - twist), fit),
        ),
        Tool::Rifle => {
            // Wrists come up from below the rifle: one on the grip, one under the barrel.
            let wrist = Mat4::from_rotation_x(PI * 0.5);
            (
                fist_on_tool(
                    tool,
                    Vec3::new(1.5, 0.6, 8.0),
                    Mat4::from_rotation_y(0.15 + twist) * wrist,
                    0.36 * fit,
                ),
                fist_on_tool(
                    tool,
                    Vec3::new(1.5, 1.3, 3.2),
                    Mat4::from_rotation_y(-0.25 - twist) * wrist,
                    0.34 * fit,
                ),
            )
        }
    }
}

fn place_fists(engine: &mut Engine, parts: Parts, tool: Mat4, kind: Tool, tick: u32, slash: f32) -> (Mat4, Mat4) {
    let (right, left) = fist_matrices(tool, kind, tick, slash);
    engine.set_model_matrix(parts.right_hand, right);
    engine.set_model_matrix(parts.left_hand, left);
    (right, left)
}

/// Shoulder-cap centre, in the same space as [`models::person`] at [`PERSON_SCALE`].
fn shoulder_world(feet: Vec3, yaw: f32, right: bool) -> Vec3 {
    let x = if right { 9.0 } else { 1.0 };
    let local = (Vec3::new(x, 11.5, 2.5) - Vec3::new(5.0, 0.0, 3.0)) * PERSON_SCALE;
    feet + Mat4::from_rotation_y(yaw).transform_point3(local)
}

/// Forward and down, with a little outward bias, so the elbow bows in front of the chest.
fn elbow_pole(yaw: f32, right: bool) -> Vec3 {
    let side = if right { 0.35 } else { -0.35 };
    Mat4::from_rotation_y(yaw).transform_vector3(Vec3::new(side, -0.85, -1.25))
}

/// Cuff of a grip fist: the sleeve meets the hand here.
fn fist_cuff(hand: Mat4) -> Vec3 {
    hand.transform_point3(Vec3::new(3.5, 3.5, 5.0))
}

/// World lengths of the two bones. A far fist stretches them so the forearm still
/// ends on the cuff. Inside the natural reach the bones are a little longer than
/// the span, and that extra length eases to zero as the fist arrives, so the elbow
/// settles onto the straight line instead of popping.
fn bone_lengths(dist: f32) -> (f32, f32) {
    let upper = UPPER_ARM_VOXELS as f32 * PERSON_SCALE;
    let fore = FOREARM_VOXELS as f32 * PERSON_SCALE;
    let reach = upper + fore;
    let dist = dist.max(1.0);
    let wanted = if dist >= reach {
        dist
    } else {
        let bent = (dist / 0.86).max(dist + 0.5);
        // Full bend through most of the reach, then a smoothstep onto a straight arm.
        let t = (dist / reach).clamp(0.0, 1.0);
        let u = ((t - 0.70) / 0.30).clamp(0.0, 1.0);
        let s = u * u * (3.0 - 2.0 * u);
        bent * (1.0 - s) + dist * s
    };
    let scale = wanted / reach;
    (upper * scale, fore * scale)
}

fn solve_elbow(shoulder: Vec3, wrist: Vec3, pole: Vec3, upper: f32, fore: f32) -> Vec3 {
    let delta = wrist - shoulder;
    let dist = delta.length().max(0.001);
    let dir = delta / dist;
    let along = (upper * upper + dist * dist - fore * fore) / (2.0 * dist);
    let along = along.clamp(-upper, upper);
    let height = (upper * upper - along * along).max(0.0).sqrt();
    let mut bend = pole - dir * pole.dot(dir);
    if bend.length_squared() < 1e-8 {
        let axis = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        bend = axis.cross(dir);
    }
    let bend = bend.normalize();
    shoulder + dir * along + bend * height
}

/// Sleeve from `from` to `to`. Thickness stays with the body; length reaches the joint.
fn limb_matrix(from: Vec3, to: Vec3, voxels_z: i32) -> Mat4 {
    let delta = to - from;
    let dist = delta.length().max(0.001);
    let dir = delta / dist;
    let rot = Quat::from_rotation_arc(Vec3::Z, dir);
    let cross = Vec3::new(1.0, 1.0, 0.0);
    let len = voxels_z.max(1) as f32;
    Mat4::from_translation(from)
        * Mat4::from_quat(rot)
        * Mat4::from_scale(Vec3::new(SLEEVE_SCALE, SLEEVE_SCALE, dist / len))
        * Mat4::from_translation(-cross)
}

/// Pulls the bone a little past each joint so the voxels overlap instead of leaving a crack.
fn sink_joint(from: Vec3, to: Vec3, into_start: f32, past_end: f32) -> (Vec3, Vec3) {
    let delta = to - from;
    let dist = delta.length().max(0.001);
    let dir = delta / dist;
    let cap = dist * 0.28;
    (from - dir * into_start.min(cap), to + dir * past_end.min(cap))
}

fn place_arm(
    engine: &mut Engine,
    upper_id: ModelId,
    fore_id: ModelId,
    shoulder: Vec3,
    wrist: Vec3,
    pole: Vec3,
) {
    let (u_len, f_len) = bone_lengths(shoulder.distance(wrist));
    let elbow = solve_elbow(shoulder, wrist, pole, u_len, f_len);
    let (u0, u1) = sink_joint(shoulder, elbow, 2.0, 3.6);
    let (f0, f1) = sink_joint(elbow, wrist, 3.6, 5.5);
    engine.set_model_matrix(upper_id, limb_matrix(u0, u1, UPPER_ARM_VOXELS));
    engine.set_model_matrix(fore_id, limb_matrix(f0, f1, FOREARM_VOXELS));
}

fn place_arms(engine: &mut Engine, parts: Parts, feet: Vec3, yaw: f32, right_hand: Mat4, left_hand: Mat4) {
    place_arm(
        engine,
        parts.right_upper,
        parts.right_fore,
        shoulder_world(feet, yaw, true),
        fist_cuff(right_hand),
        elbow_pole(yaw, true),
    );
    place_arm(
        engine,
        parts.left_upper,
        parts.left_fore,
        shoulder_world(feet, yaw, false),
        fist_cuff(left_hand),
        elbow_pole(yaw, false),
    );
}

struct Grenade {
    body: Body,
    model: ModelId,
    fuse: f32,
}

fn tractor_start_pos() -> Vec3 {
    courtyard::tractor_start() + Vec3::Y * BODY_ORIGIN_Y
}

fn tractor_spec() -> VehicleSpec {
    let wheels = models::WHEELS
        .iter()
        .map(|&(centre, rear, _)| WheelSpec {
            mount: Vec3::new(centre.x, centre.y - BODY_ORIGIN_Y + WHEEL_REST, centre.z),
            radius: if rear {
                models::REAR_WHEEL_RADIUS
            } else {
                models::FRONT_WHEEL_RADIUS
            },
            width: if rear {
                models::REAR_WHEEL_WIDTH
            } else {
                models::FRONT_WHEEL_WIDTH
            },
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
    // Face south (+Z, yaw = PI) toward the player at spawn
    Vehicle::new(tractor_spec(), tractor_start_pos(), PI)
}

fn new_player() -> Body {
    let mut body = Body::new(courtyard::player_start(), PLAYER_HALF);
    body.step_height = 14.0;
    body
}

struct MicroYard {
    parts: Option<Parts>,
    player: Body,
    tractor: Vehicle,
    driving: bool,
    first_person: bool,
    tool: Tool,
    swing_timer: f32,
    grenades: Vec<Grenade>,
    shot_wait: f32,
    grenade_wait: f32,
    wrecked: usize,
    /// How much of `wrecked` and `mowed` the achievements have already been told.
    wrecked_seen: usize,
    /// Cubes the tractor's mower has cut since the yard was built.
    mowed: usize,
    mowed_seen: usize,
    paused_clock: bool,
    farm: farm::Farm,
    market: market::Market,
    herd: animals::Herd,
    chicken_models: Vec<ModelId>,
    cow_models: Vec<ModelId>,
    /// Eggs and milk produced since the last rebuild, including ones already sold.
    eggs_laid: u32,
    milk_got: u32,
    /// How much of the sale and herd counters the achievements have already been told.
    wheat_sold_seen: u32,
    bought_seen: u32,
    fed_seen: u32,
    eggs_seen: u32,
    milk_seen: u32,
    nests_seen: u32,
    /// Short messages on the screen, oldest first.
    toasts: Vec<hud::Toast>,
    show_market: bool,
    show_help: bool,
    /// Updates so far, for effects that come round every so often.
    tick: u32,
}

impl MicroYard {
    fn new() -> Self {
        Self {
            parts: None,
            player: new_player(),
            tractor: new_tractor(),
            driving: false,
            first_person: true,
            tool: Tool::Scythe,
            swing_timer: 0.0,
            grenades: Vec::new(),
            shot_wait: 0.0,
            grenade_wait: 0.0,
            wrecked: 0,
            wrecked_seen: 0,
            mowed: 0,
            mowed_seen: 0,
            paused_clock: false,
            farm: farm::Farm::new(),
            market: market::Market::new(),
            herd: animals::Herd::new(),
            chicken_models: Vec::new(),
            cow_models: Vec::new(),
            eggs_laid: 0,
            milk_got: 0,
            wheat_sold_seen: 0,
            bought_seen: 0,
            fed_seen: 0,
            eggs_seen: 0,
            milk_seen: 0,
            nests_seen: 0,
            toasts: Vec::new(),
            show_market: false,
            show_help: false,
            tick: 0,
        }
    }

    /// Tells the achievements what happened this tick. Rebuilding the yard never
    /// takes anything back: the counters live in the engine, not in the yard.
    fn report_achievements(&mut self, engine: &mut Engine) {
        let a = &mut engine.achievements;
        let tally = self.farm.take_tally();
        a.add("wheat_cubes_cut", tally.wheat_cubes as f64);
        a.add("seeds_planted", tally.planted as f64);
        for (crop, &n) in farm::Crop::ALL.iter().zip(&tally.harvested) {
            if n == 0 {
                continue;
            }
            let stat = format!("harvested_{}", crop.name());
            if a.get(&stat) == 0.0 {
                a.add("crop_kinds_harvested", 1.0);
            }
            a.add(&stat, n as f64);
            a.add("plants_harvested", n as f64);
        }
        a.add("cubes_wrecked", self.wrecked.saturating_sub(self.wrecked_seen) as f64);
        self.wrecked_seen = self.wrecked;
        a.add("tractor_mowed", self.mowed.saturating_sub(self.mowed_seen) as f64);
        self.mowed_seen = self.mowed;
        a.add("wheat_sold", self.market.wheat_sold.saturating_sub(self.wheat_sold_seen) as f64);
        self.wheat_sold_seen = self.market.wheat_sold;
        a.add("animals_bought", self.herd.bought.saturating_sub(self.bought_seen) as f64);
        self.bought_seen = self.herd.bought;
        a.add("animals_fed", self.herd.fed_total.saturating_sub(self.fed_seen) as f64);
        self.fed_seen = self.herd.fed_total;
        a.add("eggs_laid", self.eggs_laid.saturating_sub(self.eggs_seen) as f64);
        self.eggs_seen = self.eggs_laid;
        a.add("milk_got", self.milk_got.saturating_sub(self.milk_seen) as f64);
        self.milk_seen = self.milk_got;
        a.add("nests_filled", self.herd.nests_filled.saturating_sub(self.nests_seen) as f64);
        self.nests_seen = self.herd.nests_filled;
    }

    fn parts(&self) -> Parts {
        self.parts.expect("MicroYard::init has not run yet")
    }

    fn head(&self) -> Vec3 {
        self.player.pos + Vec3::Y * EYE_OFFSET
    }

    fn reset(&mut self, engine: &mut Engine) {
        let mut world = World::new(courtyard::WORLD_CHUNKS);
        courtyard::build(&mut world);
        animals::stamp_pen(&mut world);
        engine.replace_world(world);
        for g in self.grenades.drain(..) {
            engine.remove_model(g.model);
        }
        if let Some(parts) = self.parts.take() {
            engine.remove_model(parts.person);
            engine.remove_model(parts.gun);
            engine.remove_model(parts.scythe);
            engine.remove_model(parts.right_hand);
            engine.remove_model(parts.left_hand);
            engine.remove_model(parts.right_upper);
            engine.remove_model(parts.right_fore);
            engine.remove_model(parts.left_upper);
            engine.remove_model(parts.left_fore);
            engine.remove_model(parts.tractor);
            for w in parts.wheels {
                engine.remove_model(w);
            }
        }
        let person = engine.add_model(&models::person());
        let gun = engine.add_model(&models::gun());
        let scythe = engine.add_model(&models::scythe());
        let right_hand = engine.add_model(&models::grip_hand(false));
        let left_hand = engine.add_model(&models::grip_hand(true));
        let right_upper = engine.add_model(&models::arm_bone(UPPER_ARM_VOXELS));
        let right_fore = engine.add_model(&models::arm_bone(FOREARM_VOXELS));
        let left_upper = engine.add_model(&models::arm_bone(UPPER_ARM_VOXELS));
        let left_fore = engine.add_model(&models::arm_bone(FOREARM_VOXELS));
        let tractor = engine.add_model(&models::tractor());
        let rear_w = models::wheel(true);
        let front_w = models::wheel(false);
        let mut wheels = [tractor; 4];
        let mut wheel_half_grids = [Vec3::ZERO; 4];
        for (i, &(_, rear, _)) in models::WHEELS.iter().enumerate() {
            let grid = if rear { &rear_w } else { &front_w };
            wheels[i] = engine.add_model(grid);
            wheel_half_grids[i] = grid.size.as_vec3() * 0.5;
        }
        self.parts = Some(Parts {
            person,
            gun,
            scythe,
            right_hand,
            left_hand,
            right_upper,
            right_fore,
            left_upper,
            left_fore,
            tractor,
            wheels,
            wheel_half_grids,
        });
        self.player = new_player();
        self.tractor = new_tractor();
        self.driving = false;
        self.tool = Tool::Scythe;
        self.swing_timer = 0.0;
        self.wrecked = 0;
        self.wrecked_seen = 0;
        self.mowed = 0;
        self.mowed_seen = 0;
        self.shot_wait = 0.0;
        self.grenade_wait = 0.0;
        self.farm = farm::Farm::new();
        self.market = market::Market::new();
        self.despawn_animals(engine);
        self.herd = animals::Herd::new();
        self.eggs_laid = 0;
        self.milk_got = 0;
        self.wheat_sold_seen = 0;
        self.bought_seen = 0;
        self.fed_seen = 0;
        self.eggs_seen = 0;
        self.milk_seen = 0;
        self.nests_seen = 0;
        self.ensure_animal_models(engine);
        self.toasts.clear();
        self.show_market = false;
        self.show_help = false;
        engine.camera.yaw = -0.22;
        engine.camera.pitch = -0.02;
        engine.camera.near = 2.0;
        // The countryside is 8192 on a side. The far plane keeps a corner inside
        // the clip, and off-screen land is frustum-culled so the extra range is not drawn.
        engine.camera.far = 16000.0;
        self.place_models(engine);
        self.place_camera(engine);
        engine.sway_focus = Some(self.player.pos);
        engine.set_title("Micro Yard");
        self.draw_hud(engine);
    }

    /// The farm's side of a tick: plants grow, what was cut or planted is reported,
    /// orders the barn can fill are delivered, and the screen is written again.
    fn run_farm(&mut self, engine: &mut Engine, dt: f32) {
        self.tick = self.tick.wrapping_add(1);
        self.farm.growth_rate = self.market.growth_rate();
        self.farm.bonus_food = self.market.level(market::Upgrade::RichHarvest) as u32;
        self.farm.grow(&mut engine.world, dt);
        let events = self.farm.take_events();
        self.report(&events);
        for event in self.herd.tick(dt) {
            match event {
                animals::HerdEvent::Laid(n) => {
                    self.say(format!("+{n} EGGS IN THE NEST"), [0.96, 0.95, 0.90]);
                }
                animals::HerdEvent::Milked(n) => {
                    self.say(format!("+{n} MILK IN THE PAIL"), [0.96, 0.95, 0.90]);
                }
            }
        }
        self.age_toasts(dt);
        if self.tick % 9 == 0 {
            let eye = engine.camera.pos;
            hud::sparkle_ripe(self, engine, eye, self.tick);
        }
    }

    /// The market's number keys, while it is open. Sell spends 1-7. Buy spends 1-9, 0 and -.
    fn shop_keys(&mut self, engine: &mut Engine) {
        match self.market.page() {
            market::MarketPage::Sell => self.sell_keys(engine),
            market::MarketPage::Buy => self.buy_keys(engine),
        }
    }

    fn sell_keys(&mut self, engine: &Engine) {
        const KEYS: [KeyCode; 7] = [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
        ];
        if engine.input.key_pressed(KeyCode::Digit8) {
            let offer = self.market.offer();
            match self.market.fill_offer(&mut self.farm.produce) {
                Ok(sale) => self.say(
                    format!(
                        "SOLD {} {} TO THE BUYER  +{} COINS",
                        sale.amount,
                        offer.crop.name().to_uppercase(),
                        sale.coins
                    ),
                    [1.0, 0.82, 0.30],
                ),
                Err(text) => self.say(text, [1.0, 0.48, 0.42]),
            }
        }
        for (i, key) in KEYS.into_iter().enumerate() {
            if !engine.input.key_pressed(key) {
                continue;
            }
            let result = if i < farm::Crop::ALL.len() {
                let crop = farm::Crop::ALL[i];
                self.market.sell_crop(crop, &mut self.farm.produce).map(|sale| {
                    format!("SOLD {} {}  +{} COINS", sale.amount, crop.name().to_uppercase(), sale.coins)
                })
            } else if i == 5 {
                self.market.sell_stack(&mut self.herd.eggs, market::EGG_PRICE).map(|sale| {
                    format!("SOLD {} EGGS  +{} COINS", sale.amount, sale.coins)
                })
            } else {
                self.market.sell_stack(&mut self.herd.milk, market::MILK_PRICE).map(|sale| {
                    format!("SOLD {} MILK  +{} COINS", sale.amount, sale.coins)
                })
            };
            match result {
                Ok(text) => self.say(text, [1.0, 0.82, 0.30]),
                Err(text) => self.say(text, [1.0, 0.48, 0.42]),
            }
        }
    }

    fn buy_keys(&mut self, engine: &mut Engine) {
        const KEYS: [(KeyCode, usize); 11] = [
            (KeyCode::Digit1, 0),
            (KeyCode::Digit2, 1),
            (KeyCode::Digit3, 2),
            (KeyCode::Digit4, 3),
            (KeyCode::Digit5, 4),
            (KeyCode::Digit6, 5),
            (KeyCode::Digit7, 6),
            (KeyCode::Digit8, 7),
            (KeyCode::Digit9, 8),
            (KeyCode::Digit0, 9),
            (KeyCode::Minus, 10),
        ];
        for (key, index) in KEYS {
            if !engine.input.key_pressed(key) {
                continue;
            }
            match self.market.buy(index, &mut self.farm.seeds) {
                Ok(text) => {
                    self.adopt_animals(engine);
                    self.say(text, [0.56, 0.92, 0.46]);
                }
                Err(text) => self.say(text, [1.0, 0.48, 0.42]),
            }
        }
    }

    fn place_camera(&self, engine: &mut Engine) {
        if self.driving {
            let target = self.tractor.pos + Vec3::Y * 45.0;
            engine.camera.follow(&engine.world, target, CAMERA_DRIVING);
        } else if self.first_person {
            engine.camera.pos = self.head();
        } else {
            let target = self.head() + Vec3::Y * CAMERA_RISE;
            engine.camera.follow(&engine.world, target, CAMERA_ON_FOOT);
        }
    }

    /// Fires a round along the crosshair: hits either the tractor/wheels or the world.
    fn shoot(&mut self, engine: &mut Engine) -> usize {
        let from = engine.camera.pos;
        let dir = engine.camera.forward();
        let parts = self.parts();
        let in_world = raycast(&engine.world, from, dir, BULLET_REACH);
        let world_dist = in_world.map_or(BULLET_REACH, |h| h.distance);
        let on_model = engine.raycast_models(from, dir, world_dist, &self.held_models());
        let mut knocked = 0;
        let reach = match on_model {
            Some(hit) => {
                let at = from + dir * (hit.distance + 0.5);
                for id in std::iter::once(parts.tractor).chain(parts.wheels) {
                    let chips = engine.carve_model_sphere(id, at, BULLET_RADIUS, BULLET_POWER);
                    if !chips.is_empty() {
                        let sample: Vec<_> = chips
                            .iter()
                            .step_by((chips.len() / 48).max(1))
                            .copied()
                            .collect();
                        engine.debris.burst_at(&sample, at, 140.0, &engine.palette);
                        knocked += chips.len();
                    }
                }
                hit.distance
            }
            None => {
                if in_world.is_some() {
                    let at = from + dir * (world_dist + 0.6);
                    knocked = self.break_world(engine, at, BULLET_RADIUS, BULLET_POWER, 150.0);
                }
                world_dist
            }
        };
        let muzzle = from + dir * 24.0;
        let mut along = 0.0;
        while along < (reach - 24.0).min(600.0) {
            engine
                .debris
                .spawn_timed(muzzle + dir * along, dir * 260.0, [1.0, 0.92, 0.5], 0.04);
            along += 28.0;
        }
        knocked
    }

    /// Throws what was cut or broken as pieces in its own colours. Wheat adds golden
    /// chaff and straw on top; a wall or a fence post only gives its own rubble.
    fn scatter_cut_particles(
        &self,
        engine: &mut Engine,
        removed: &[(voxel_engine::IVec3, voxel_engine::Voxel)],
        origin: Vec3,
        sweep_dir: Vec3,
    ) {
        if removed.is_empty() {
            return;
        }
        let n = removed.len();
        let sample: Vec<_> = removed.iter().step_by((n / 96).max(1)).copied().collect();
        engine.debris.burst(&sample, origin, 130.0, &engine.palette);
        let wheat: Vec<_> = removed.iter().filter(|&&(_, v)| farm::is_wheat(v)).map(|&(p, _)| p).collect();
        if wheat.is_empty() {
            return;
        }
        // Extra swirling golden chaff & straw flecks flying upward and along the cut arc
        let chaff_cols = [
            [0.95, 0.82, 0.28],
            [0.86, 0.72, 0.24],
            [0.74, 0.60, 0.22],
            [0.98, 0.88, 0.38],
        ];
        let extra = (wheat.len() / 3).clamp(1, 72);
        for i in 0..extra {
            let p = wheat[(i * 7) % wheat.len()];
            let a = (i as f32) * 2.39996;
            let spread = Vec3::new(a.cos(), 0.7 + (i % 5) as f32 * 0.22, a.sin());
            let vel = sweep_dir * 85.0 + spread * (55.0 + (i % 4) as f32 * 28.0);
            engine.debris.spawn_timed(
                p.as_vec3() + Vec3::splat(0.5),
                vel,
                chaff_cols[i % chaff_cols.len()],
                0.55 + (i % 4) as f32 * 0.18,
            );
        }
    }

    /// Swings the scythe: mows the wheat, flowers and crops in a swath in front of the
    /// player, from the ground up. Only plants are cut; wood, walls and earth stop the blade.
    fn swing_scythe(&mut self, engine: &mut Engine) -> usize {
        self.swing_timer = SCYTHE_SWING_TIME;
        // Measured from the player, not the camera: in third person the camera is far
        // behind the head, and the height of the cut must not depend on the view's pitch.
        let fwd = engine.camera.flat_forward();
        let right = engine.camera.right();
        let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
        let middle = feet
            + fwd * ((SCYTHE_NEAR + SCYTHE_REACH) * 0.5)
            + Vec3::Y * ((SCYTHE_ABOVE - SCYTHE_BELOW) * 0.5);
        // Each level of the wide scythe adds to the swath on both sides.
        let wide = self.market.level(market::Upgrade::WideScythe) as f32;
        let half = Vec3::new(
            SCYTHE_HALF_WIDTH + wide * 18.0,
            (SCYTHE_ABOVE + SCYTHE_BELOW) * 0.5,
            (SCYTHE_REACH - SCYTHE_NEAR) * 0.5,
        );
        let mut cut = engine
            .world
            .carve_oriented_box(middle, half, engine.camera.yaw, palette::PLANT, &engine.palette)
            .removed;
        if cut.is_empty() {
            return 0;
        }
        // An ear whose stem was inside the swath goes with the stem.
        let hanging = self.farm.reap_detached(&mut engine.world, &engine.palette, &cut);
        cut.extend(hanging);
        let n = cut.len();
        let burst_origin = feet + fwd * (SCYTHE_REACH * 0.5) + Vec3::Y * 30.0;
        self.scatter_cut_particles(engine, &cut, burst_origin, -right + Vec3::Y * 0.45);
        self.farm.collect(&mut engine.world, &cut);
        engine.settle(&cut);
        self.wrecked += n;
        n
    }

    /// Plants the selected seed on the soil square under the crosshair.
    fn plant_seed(&mut self, engine: &mut Engine) -> bool {
        let cam = engine.camera;
        // Third person sits behind the head, so a ray measured only from the camera
        // ends in the air. The extra length is that follow distance. The soil still
        // has to land within PLANT_REACH of the player.
        let slack = (cam.pos - self.player.pos).length();
        let Some(hit) = raycast(&engine.world, cam.pos, cam.forward(), PLANT_REACH + slack) else {
            return false;
        };
        if hit.normal.y <= 0 {
            return false;
        }
        let apart = hit.voxel.as_vec3() - self.player.pos;
        if apart.x * apart.x + apart.z * apart.z > PLANT_REACH * PLANT_REACH {
            return false;
        }
        if self.farm.plant_patch(&mut engine.world, hit.voxel, self.market.plant_reach()) == 0 {
            return false;
        }
        let cleared = self.farm.take_cleared();
        if !cleared.is_empty() {
            engine.settle(&cleared);
        }
        true
    }

    fn break_world(
        &mut self,
        engine: &mut Engine,
        at: Vec3,
        radius: f32,
        power: u8,
        speed: f32,
    ) -> usize {
        let removed = engine
            .world
            .carve_sphere(at, radius, power, &engine.palette);
        if removed.is_empty() {
            return 0;
        }
        let n = removed.len();
        // A top that is no longer held up is wiped here. settle would otherwise keep a
        // big one as a loose chunk, and that chunk bakes back into the world with no plot.
        let shredded = self.farm.shred_detached(&mut engine.world, &engine.palette, &removed);
        let mut gone = removed;
        gone.extend(shredded);
        let sample: Vec<_> = gone.iter().step_by((gone.len() / 64).max(1)).copied().collect();
        engine.debris.burst(&sample, at, speed, &engine.palette);
        engine.settle(&gone);
        self.farm.release(&engine.world, &gone);
        self.wrecked += n;
        n
    }

    fn explode(&mut self, engine: &mut Engine, at: Vec3) -> usize {
        let parts = self.parts();
        let mut dented = 0;
        for id in std::iter::once(parts.tractor).chain(parts.wheels) {
            let knocked = engine.carve_model_sphere(id, at, GRENADE_RADIUS, GRENADE_POWER);
            if !knocked.is_empty() {
                let sample: Vec<_> = knocked
                    .iter()
                    .step_by((knocked.len() / 90).max(1))
                    .copied()
                    .collect();
                engine.debris.burst_at(&sample, at, 260.0, &engine.palette);
                dented += knocked.len();
            }
        }
        self.break_world(engine, at, GRENADE_RADIUS, GRENADE_POWER, 260.0) + dented
    }

    fn throw_grenade(&mut self, engine: &mut Engine) {
        let aim = engine.camera.forward();
        let mut body = Body::new(engine.camera.pos + aim * 26.0, Vec3::splat(4.5));
        body.vel = aim * GRENADE_THROW + Vec3::Y * 95.0;
        let model = engine.add_model(&models::grenade());
        self.grenades.push(Grenade {
            body,
            model,
            fuse: GRENADE_FUSE,
        });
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
                || (moved.x - wanted.x).abs() > 0.05
                || (moved.z - wanted.z).abs() > 0.05;
            if stopped || g.fuse <= 0.0 || g.body.pos.y < LOST_BELOW {
                engine.remove_model(g.model);
                blasts.push(g.body.pos);
                return false;
            }
            engine.set_model_transform(
                g.model,
                Transform {
                    pos: g.body.pos - Vec3::new(4.0, 5.0, 4.0),
                    yaw: g.fuse * 9.0,
                    scale: 1.0,
                },
            );
            true
        });
        for at in blasts {
            self.explode(engine, at);
        }
    }

    fn step_tractor(&mut self, engine: &mut Engine, controls: Controls, dt: f32) -> usize {
        // The mower: cuts the plants (wheat, flowers, crops) in a box around the tractor, from
        // the ground up to full wheat height, and only plants. The tractor's physics rolls
        // through plants anyway; this is the harvest. Trunks, fences and walls are left to
        // the ram, which drops whatever it cuts loose.
        let prev_speed = self.tractor.speed();
        let mut mowed_soft = Vec::new();
        if controls.throttle.abs() > 0.01 || prev_speed.abs() > 1.0 {
            let fwd = self.tractor.forward();
            let yaw = (-fwd.x).atan2(-fwd.z);
            let lead = if controls.throttle.abs() > 0.01 {
                controls.throttle.signum() * 14.0
            } else {
                prev_speed.signum() * 14.0
            };
            let mow_center = self.tractor.pos - Vec3::Y * 16.0 + fwd * lead;
            let mow_half = Vec3::new(68.0, 58.0, 106.0);
            let mowed = engine.world.carve_oriented_box(
                mow_center,
                mow_half,
                yaw,
                palette::PLANT,
                &engine.palette,
            );
            mowed_soft = mowed.removed;
            // An ear whose stem was inside the mower goes with the stem.
            let hanging = self.farm.reap_detached(&mut engine.world, &engine.palette, &mowed_soft);
            mowed_soft.extend(hanging);
        }

        let ram_removed =
            self.tractor
                .step(&mut engine.world, &engine.palette, controls, GRAVITY, dt);

        // Keep tractor inside world bounds
        let size = engine.world.size().as_vec3();
        let margin = TRACTOR_HALF.z + 8.0;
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
            self.tractor.place(tractor_start_pos(), PI);
        }

        let speed = self.tractor.speed();
        let fwd = self.tractor.forward()
            * if speed.abs() > 1.0 {
                speed.signum()
            } else {
                1.0
            };
        let from = self.tractor.pos - Vec3::Y * 32.0 + fwd * 55.0;

        if !mowed_soft.is_empty() {
            self.farm.collect(&mut engine.world, &mowed_soft);
            self.scatter_cut_particles(engine, &mowed_soft, from, fwd + Vec3::Y * 0.45);
            self.wrecked += mowed_soft.len();
            self.mowed += mowed_soft.len();
        }
        let rammed = ram_removed.len();
        if rammed > 0 {
            // Whatever the hull broke: plants among it are a harvest, the rest is rubble.
            let mut gone = ram_removed;
            let hanging = self.farm.reap_detached(&mut engine.world, &engine.palette, &gone);
            gone.extend(hanging);
            self.farm.collect(&mut engine.world, &gone);
            self.scatter_cut_particles(engine, &gone, from, fwd + Vec3::Y * 0.4);
            engine.settle(&gone);
            self.wrecked += rammed;
        }
        mowed_soft.len() + rammed
    }

    /// Climbs in or out, as `E` does.
    fn use_tractor(&mut self, engine: &mut Engine) {
        if self.toggle_tractor(engine) && self.driving {
            engine.achievements.add("tractor_entered", 1.0);
        }
    }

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
        let beside = TRACTOR_HALF.x + PLAYER_HALF.x + 10.0;
        let beyond = TRACTOR_HALF.z + PLAYER_HALF.z + 10.0;
        let up = Vec3::Y * (PLAYER_HALF.y + 4.0);
        let spots = [
            base + right * beside + up,
            base - right * beside + up,
            base - forward * beyond + up,
            base + forward * beyond + up,
        ];
        let Some(&spot) = spots
            .iter()
            .find(|&&s| !overlaps_solid(&engine.world, s, PLAYER_HALF))
        else {
            return false;
        };
        self.player = Body::new(spot, PLAYER_HALF);
        self.player.step_height = 14.0;
        self.driving = false;
        true
    }

    fn keep_out_of_tractor(&mut self, world: &World) {
        let t = &self.tractor;
        let base = t.pos - Vec3::Y * BODY_ORIGIN_Y;
        let forward = Vec3::new(t.forward().x, 0.0, t.forward().z).normalize_or(Vec3::NEG_Z);
        let right = Vec3::new(-forward.z, 0.0, forward.x);
        let d = self.player.pos - base;
        if d.y - PLAYER_HALF.y > TRACTOR_HALF.y * 2.0 - 4.0 || d.y + PLAYER_HALF.y < 0.0 {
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
        let pushes = if deep_side < deep_along {
            [sideways, lengthways]
        } else {
            [lengthways, sideways]
        };
        let from = self.player.pos;
        if let Some(&push) = pushes
            .iter()
            .find(|&&p| !overlaps_solid(world, from + p, PLAYER_HALF))
        {
            self.player.pos += push;
        }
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
        self.step_tractor(
            engine,
            Controls {
                brake: true,
                ..Default::default()
            },
            dt,
        );
        if self.player.pos.y < LOST_BELOW {
            self.player = new_player();
        }
        let size = engine.world.size().as_vec3();
        self.player.pos.x = self.player.pos.x.clamp(24.0, size.x - 24.0);
        self.player.pos.z = self.player.pos.z.clamp(24.0, size.z - 24.0);

        self.shot_wait -= dt;
        self.grenade_wait -= dt;
        self.swing_timer = (self.swing_timer - dt).max(0.0);
        if engine.input.mouse_down(MouseButton::Left) && self.shot_wait <= 0.0 {
            match self.tool {
                Tool::Scythe => {
                    self.shot_wait = SCYTHE_SWING_TIME;
                    self.swing_scythe(engine);
                }
                Tool::Rifle => {
                    self.shot_wait = SHOT_GAP;
                    self.shoot(engine);
                }
            }
        }
        let throw = engine.input.mouse_pressed(MouseButton::Right)
            || engine.input.key_pressed(KeyCode::KeyG);
        if throw && self.grenade_wait <= 0.0 {
            self.grenade_wait = GRENADE_GAP;
            self.throw_grenade(engine);
        }
        if engine.input.key_pressed(KeyCode::KeyF) && !self.feed_aimed(engine) {
            self.plant_seed(engine);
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

    fn place_models(&self, engine: &mut Engine) {
        let parts = self.parts();
        let body = self.tractor.matrix()
            * Mat4::from_translation(-(models::TRACTOR_GRID_ORIGIN + Vec3::Y * BODY_ORIGIN_Y));
        engine.set_model_matrix(parts.tractor, body);
        for i in 0..4 {
            let wm =
                self.tractor.wheel_matrix(i) * Mat4::from_translation(-parts.wheel_half_grids[i]);
            engine.set_model_matrix(parts.wheels[i], wm);
        }
        let on_foot = !self.driving;
        let third = on_foot && !self.first_person;
        let scythe_out = on_foot && self.tool == Tool::Scythe;
        let rifle_out = on_foot && self.tool == Tool::Rifle;
        engine.set_model_visible(parts.person, third);
        engine.set_model_visible(parts.gun, rifle_out);
        engine.set_model_visible(parts.scythe, scythe_out);
        engine.set_model_visible(parts.right_hand, on_foot);
        engine.set_model_visible(parts.left_hand, on_foot);
        engine.set_model_visible(parts.right_upper, third);
        engine.set_model_visible(parts.right_fore, third);
        engine.set_model_visible(parts.left_upper, third);
        engine.set_model_visible(parts.left_fore, third);

        if third {
            let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
            engine.set_model_transform(
                parts.person,
                Transform {
                    pos: feet,
                    yaw: engine.camera.yaw,
                    scale: PERSON_SCALE,
                },
            );
        }
        if on_foot {
            let speed = self.player.vel.x.hypot(self.player.vel.z);
            let sway = hold_sway(self.tick, speed);
            let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
            let held = if self.first_person {
                let cam = view_basis(self.head(), engine.camera.yaw, engine.camera.pitch);
                if scythe_out {
                    cam * scythe_hold_matrix(sway, swing_slash(self.swing_timer))
                } else {
                    cam * rifle_hold_matrix(sway)
                }
            } else if scythe_out {
                third_person_scythe(feet, engine.camera.yaw, engine.camera.pitch, sway)
            } else {
                third_person_rifle(feet, engine.camera.yaw, engine.camera.pitch, sway)
            };
            if scythe_out {
                engine.set_model_matrix(parts.scythe, held);
            } else {
                engine.set_model_matrix(parts.gun, held);
            }
            let slash = swing_slash(self.swing_timer);
            let (right_hand, left_hand) = place_fists(engine, parts, held, self.tool, self.tick, slash);
            if third {
                place_arms(engine, parts, feet, engine.camera.yaw, right_hand, left_hand);
            }
        }
        self.place_animals(engine);
    }

    /// The body and whatever it is holding. Shots and the gather ray pass through them.
    fn held_models(&self) -> [ModelId; 9] {
        let parts = self.parts();
        [
            parts.person,
            parts.gun,
            parts.scythe,
            parts.right_hand,
            parts.left_hand,
            parts.right_upper,
            parts.right_fore,
            parts.left_upper,
            parts.left_fore,
        ]
    }

    fn despawn_animals(&mut self, engine: &mut Engine) {
        for id in self.chicken_models.drain(..) {
            engine.remove_model(id);
        }
        for id in self.cow_models.drain(..) {
            engine.remove_model(id);
        }
    }

    /// One model per animal, in slot order. Buying adds an animal and then a model.
    fn ensure_animal_models(&mut self, engine: &mut Engine) {
        while self.chicken_models.len() < self.herd.chickens() {
            self.chicken_models.push(engine.add_model(&animals::chicken_model()));
        }
        while self.cow_models.len() < self.herd.cows() {
            self.cow_models.push(engine.add_model(&animals::cow_model()));
        }
    }

    /// Stands each animal on its slot. A small bob keeps a fed one from looking carved in place.
    fn place_animals(&self, engine: &mut Engine) {
        let bob = (self.tick as f32 * 0.08).sin();
        for (i, id) in self.chicken_models.iter().enumerate() {
            let (x, z) = animals::CHICKEN_SLOTS[i];
            let y = courtyard::terrain_y(x, z) as f32;
            engine.set_model_transform(
                *id,
                Transform {
                    pos: Vec3::new(x as f32, y + bob, z as f32),
                    yaw: 0.4 + i as f32 * 0.55,
                    scale: 2.6,
                },
            );
        }
        for (i, id) in self.cow_models.iter().enumerate() {
            let (x, z) = animals::COW_SLOTS[i];
            let y = courtyard::terrain_y(x, z) as f32;
            engine.set_model_transform(
                *id,
                Transform {
                    pos: Vec3::new(x as f32, y, z as f32),
                    yaw: -0.6 - i as f32 * 0.4,
                    scale: 3.4,
                },
            );
        }
    }

    /// The animal under the crosshair, close enough to feed or gather, and its herd index.
    fn animal_aimed(&self, engine: &Engine) -> Option<(animals::AnimalKind, usize)> {
        self.parts.as_ref()?;
        if self.driving || (self.chicken_models.is_empty() && self.cow_models.is_empty()) {
            return None;
        }
        let cam = engine.camera;
        let slack = (cam.pos - self.player.pos).length();
        let held = self.held_models();
        let hit = engine.raycast_models(cam.pos, cam.forward(), 180.0 + slack, &held)?;
        let apart = (hit.point - self.player.pos) * Vec3::new(1.0, 0.0, 1.0);
        if apart.length() > 160.0 {
            return None;
        }
        if let Some(slot) = self.chicken_models.iter().position(|id| *id == hit.id) {
            let index = self.herd.index_of(animals::AnimalKind::Chicken, slot)?;
            Some((animals::AnimalKind::Chicken, index))
        } else if let Some(slot) = self.cow_models.iter().position(|id| *id == hit.id) {
            let index = self.herd.index_of(animals::AnimalKind::Cow, slot)?;
            Some((animals::AnimalKind::Cow, index))
        } else {
            None
        }
    }

    /// Feeds the animal under the crosshair. Returns whether F was used up, so a miss
    /// still falls through to planting.
    fn feed_aimed(&mut self, engine: &Engine) -> bool {
        let Some((kind, index)) = self.animal_aimed(engine) else {
            return false;
        };
        let held = self.herd.held_at(index);
        if held > 0 {
            match self.herd.gather(index) {
                Ok(n) => {
                    self.market.note_gathered();
                    match kind {
                        animals::AnimalKind::Chicken => {
                            self.eggs_laid += n;
                            self.say(format!("TOOK {n} EGGS"), [1.0, 0.82, 0.30]);
                        }
                        animals::AnimalKind::Cow => {
                            self.milk_got += n;
                            self.say(format!("TOOK {n} MILK"), [1.0, 0.82, 0.30]);
                        }
                    }
                }
                Err(text) => self.say(text, [1.0, 0.48, 0.42]),
            }
            return true;
        }
        let wheat = &mut self.farm.produce[farm::Crop::Wheat as usize];
        let name = match kind {
            animals::AnimalKind::Chicken => "CHICKEN",
            animals::AnimalKind::Cow => "COW",
        };
        match self.herd.feed(kind, wheat) {
            Ok(()) => {
                self.market.note_fed();
                let cost = animals::feed_cost(kind);
                self.say(format!("FED A {name}  -{cost} WHEAT"), [0.56, 0.92, 0.46]);
            }
            Err(text) => self.say(text, [1.0, 0.48, 0.42]),
        }
        true
    }

    /// Catches the pen up with animals paid for at the market.
    fn adopt_animals(&mut self, engine: &mut Engine) {
        let chickens = self.market.chickens_owned as usize + 1;
        while self.herd.chickens() < chickens {
            if self.herd.add(animals::AnimalKind::Chicken).is_err() {
                break;
            }
        }
        while self.herd.cows() < self.market.cows_owned as usize {
            if self.herd.add(animals::AnimalKind::Cow).is_err() {
                break;
            }
        }
        self.ensure_animal_models(engine);
    }
}

impl Game for MicroYard {
    fn init(&mut self, engine: &mut Engine) {
        palette::setup_palette(&mut engine.palette);
        engine.gravity = GRAVITY;
        engine.set_time_of_day(10.8);
        engine.day_length = DAY_LENGTH;
        engine.ambient = 0.44;
        engine.haze = 0.00022;
        engine.haze_range = 600.0;
        // Past the far corner of the 8192 countryside, so the hills stay sharp
        // and only the last stretch before the clip plane fades.
        engine.fog_start = 12500.0;
        engine.clouds = 0.55;
        engine.debris.size = 2.0;
        for achievement in achievements() {
            engine.achievements.define(achievement);
        }
        // Tab is the market's.
        engine.achievements.key = KeyCode::KeyJ;
        self.reset(engine);
    }

    fn update(&mut self, engine: &mut Engine, dt: f32) {
        if engine.input.key_pressed(KeyCode::KeyR) {
            self.reset(engine);
            return;
        }
        if engine.input.key_pressed(KeyCode::KeyT) {
            self.paused_clock = !self.paused_clock;
            engine.day_length = if self.paused_clock { 0.0 } else { DAY_LENGTH };
        }
        if engine.input.key_pressed(KeyCode::KeyV) {
            self.first_person = !self.first_person;
        }
        // One panel at a time: the market, the help or the achievements.
        if engine.input.key_pressed(KeyCode::Tab) {
            self.show_market = !self.show_market;
            self.show_help = false;
            engine.achievements.open = false;
        }
        if engine.input.key_pressed(KeyCode::KeyH) {
            self.show_help = !self.show_help;
            self.show_market = false;
            engine.achievements.open = false;
        }
        if engine.input.key_pressed(engine.achievements.key) {
            // The engine opens the achievements after this update.
            self.show_market = false;
            self.show_help = false;
        }
        if self.show_market {
            if engine.input.key_pressed(KeyCode::KeyX) {
                self.market.toggle_page();
            }
            // The number keys sell or buy, depending on the market page.
            self.shop_keys(engine);
        } else {
            if engine.input.key_pressed(KeyCode::Digit1) {
                self.tool = Tool::Scythe;
            } else if engine.input.key_pressed(KeyCode::Digit2) {
                self.tool = Tool::Rifle;
            } else if engine.input.key_pressed(KeyCode::KeyQ) {
                self.tool = match self.tool {
                    Tool::Scythe => Tool::Rifle,
                    Tool::Rifle => Tool::Scythe,
                };
            }
            for (i, key) in [
                KeyCode::Digit3,
                KeyCode::Digit4,
                KeyCode::Digit5,
                KeyCode::Digit6,
                KeyCode::Digit7,
            ]
            .into_iter()
            .enumerate()
            {
                if engine.input.key_pressed(key) {
                    self.farm.select(farm::Crop::from_index(i));
                }
            }
        }
        let scrub = engine.input.key_down(KeyCode::BracketRight) as i32 as f32
            - engine.input.key_down(KeyCode::BracketLeft) as i32 as f32;
        if scrub != 0.0 {
            let t = engine.time_of_day;
            engine.set_time_of_day(t + scrub * CLOCK_SPEED * dt);
        }

        let look = engine.input.mouse_delta() * 0.0025;
        engine.camera.look(-look.x, -look.y);

        if engine.input.key_pressed(KeyCode::KeyE) {
            self.use_tractor(engine);
        }
        if self.driving {
            self.update_driving(engine, dt);
        } else {
            self.update_on_foot(engine, dt);
        }
        // Plants bend around whoever is moving through them. The camera, in third
        // person, sits well behind that point.
        engine.sway_focus = Some(if self.driving { self.tractor.pos } else { self.player.pos });
        self.update_grenades(engine, dt);
        self.run_farm(engine, dt);
        self.place_models(engine);
        self.place_camera(engine);
        self.draw_hud(engine);
        self.report_achievements(engine);
    }

    fn save_name(&self) -> Option<&str> {
        Some("micro_yard")
    }
}

/// Micro Yard's achievements, in the order the panel lists them: the ones a new player
/// trips over first, then the long hauls.
fn achievements() -> Vec<Achievement> {
    const WHEAT: f64 = farm::WHEAT_PER_BUNDLE as f64;
    vec![
        Achievement::new("first_cut", "First Cut", "Cut your first wheat", "wheat_cubes_cut", 1.0),
        Achievement::new("behind_the_wheel", "Behind the Wheel", "Climb into the tractor", "tractor_entered", 1.0),
        Achievement::new("green_thumb", "Green Thumb", "Plant your first seed", "seeds_planted", 1.0),
        Achievement::new("first_harvest", "First Harvest", "Harvest a ripe plant", "plants_harvested", 1.0),
        Achievement::new("settling_in", "Settling In", "Play for 5 minutes", PLAY_SECONDS, 300.0).shown_per(60.0),
        // One wheat is 40 cubes. A scythe swing in tall wheat is about 28 wheat.
        Achievement::new("field_hand", "Field Hand", "Cut 100 wheat", "wheat_cubes_cut", 100.0 * WHEAT)
            .shown_per(WHEAT),
        Achievement::new("reaper", "Reaper", "Cut 1000 wheat", "wheat_cubes_cut", 1000.0 * WHEAT)
            .shown_per(WHEAT),
        Achievement::new("full_nest", "Full Nest", "Fill a chicken nest", "nests_filled", 1.0),
        Achievement::new("one_of_each", "One of Each", "Harvest all five crops", "crop_kinds_harvested", 5.0),
        Achievement::new("first_sale", "First Sale", "Sell wheat for coins", "wheat_sold", 1.0),
        Achievement::new("grain_merchant", "Grain Merchant", "Sell 100 wheat", "wheat_sold", 100.0),
        Achievement::new("stockman", "Stockman", "Buy an animal", "animals_bought", 1.0),
        Achievement::new("fed", "Fed", "Feed an animal", "animals_fed", 1.0),
        Achievement::new("egg_basket", "Egg Basket", "Collect 20 eggs", "eggs_laid", 20.0),
        Achievement::new("dairy", "Dairy", "Collect 10 milk", "milk_got", 10.0),
        Achievement::new("old_hand", "Old Hand", "Play for 1 hour", PLAY_SECONDS, 3600.0).shown_per(60.0),
    ]
}

fn config() -> Config {
    Config {
        title: "Micro Yard".into(),
        world_chunks: courtyard::WORLD_CHUNKS,
        debris_cap: 5000,
    }
}

fn main() {
    voxel_engine::run(config(), MicroYard::new());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_achievement_list_fits_the_panel_and_its_ids_are_usable_in_the_save_file() {
        let list = achievements();
        // The panel has no scrolling and holds 16 rows in a 1280x720 window.
        assert!(list.len() <= 16, "{} achievements do not fit the panel", list.len());
        for (i, a) in list.iter().enumerate() {
            assert!(!a.id.is_empty() && !a.id.contains(char::is_whitespace), "bad id {:?}", a.id);
            assert!(!a.stat.contains(char::is_whitespace), "bad stat {:?}", a.stat);
            assert!(list[..i].iter().all(|b| b.id != a.id), "{} is declared twice", a.id);
            assert!(a.goal >= 1.0);
            // Only characters the screen font can draw.
            for c in a.title.chars().chain(a.description.chars()) {
                assert!(c == ' ' || voxel_engine::font::SUPPORTED.contains(c.to_ascii_uppercase()), "{c:?} in {}", a.id);
            }
        }
        for id in ["first_cut", "behind_the_wheel", "settling_in", "reaper"] {
            assert!(list.iter().any(|a| a.id == id), "{id} is missing");
        }
    }

    /// The yard with the player standing in the tall wheat, looking into it.
    fn in_the_wheat() -> (MicroYard, Engine) {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let (wx, wz) = (624 + courtyard::MARGIN, 760 + courtyard::MARGIN);
        game.player.pos = Vec3::new(wx as f32, courtyard::terrain_y(wx, wz) as f32 + 52.01, wz as f32);
        engine.camera.pos = game.head();
        engine.camera.yaw = -PI * 0.5;
        engine.camera.pitch = -0.2;
        (game, engine)
    }

    #[test]
    fn the_first_swing_in_the_wheat_unlocks_first_cut_and_counts_honest_wheat() {
        let (mut game, mut engine) = in_the_wheat();
        assert_eq!(engine.achievements.unlocked_count(), 0);
        let cut = game.swing_scythe(&mut engine);
        game.report_achievements(&mut engine);
        let a = &engine.achievements;
        assert!(a.is_unlocked("first_cut"));
        assert_eq!(a.banner().unwrap().id, "first_cut");
        let wheat = a.get("wheat_cubes_cut");
        assert!(wheat > 10.0 && wheat <= cut as f64, "{wheat} wheat cubes of {cut} cut");
        assert_eq!(a.get("cubes_wrecked"), cut as f64);
        // One swing is a few dozen wheat, far from the thousand.
        assert!(!a.is_unlocked("reaper"));
        // Reporting again adds nothing.
        game.report_achievements(&mut engine);
        assert_eq!(engine.achievements.get("wheat_cubes_cut"), wheat);
    }

    #[test]
    fn rebuilding_the_yard_keeps_achievement_progress() {
        let (mut game, mut engine) = in_the_wheat();
        game.swing_scythe(&mut engine);
        game.report_achievements(&mut engine);
        let (wheat, wrecked) = (engine.achievements.get("wheat_cubes_cut"), engine.achievements.get("cubes_wrecked"));
        game.reset(&mut engine);
        game.report_achievements(&mut engine);
        assert_eq!(game.wrecked, 0);
        assert_eq!(engine.achievements.get("wheat_cubes_cut"), wheat);
        assert_eq!(engine.achievements.get("cubes_wrecked"), wrecked);
        assert!(engine.achievements.is_unlocked("first_cut"));
        // And counting carries on from there after the rebuild.
        let (wx, wz) = (624 + courtyard::MARGIN, 760 + courtyard::MARGIN);
        game.player.pos = Vec3::new(wx as f32, courtyard::terrain_y(wx, wz) as f32 + 52.01, wz as f32);
        engine.camera.pos = game.head();
        engine.camera.yaw = -PI * 0.5;
        engine.camera.pitch = -0.2;
        let cut = game.swing_scythe(&mut engine);
        game.report_achievements(&mut engine);
        assert_eq!(engine.achievements.get("cubes_wrecked"), wrecked + cut as f64);
    }

    #[test]
    fn climbing_into_the_tractor_unlocks_once_and_climbing_out_does_not_count() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        // Let the tractor settle on its wheels first.
        for _ in 0..10 {
            game.step_tractor(&mut engine, Controls { brake: true, ..Default::default() }, TICK);
        }
        // Too far away: nothing happens.
        game.player.pos = game.tractor.pos + Vec3::new(4000.0, 0.0, 0.0);
        game.use_tractor(&mut engine);
        assert_eq!(engine.achievements.get("tractor_entered"), 0.0);
        game.player.pos = game.tractor.pos + Vec3::new(-90.0, 0.0, 0.0);
        game.use_tractor(&mut engine);
        assert!(game.driving && engine.achievements.is_unlocked("behind_the_wheel"));
        // Drive into the open: parked, the tractor has no free ground beside it to step onto.
        for _ in 0..90 {
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: -0.42, brake: false }, TICK);
        }
        game.use_tractor(&mut engine);
        assert!(!game.driving);
        assert_eq!(engine.achievements.get("tractor_entered"), 1.0);
    }

    #[test]
    fn mowing_with_the_tractor_counts_toward_mower() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let mut mowed = 0;
        for _ in 0..120 {
            mowed += game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: 0.0, brake: false }, TICK);
        }
        game.report_achievements(&mut engine);
        let counted = engine.achievements.get("tractor_mowed");
        assert!(counted > 100.0 && counted <= mowed as f64, "{counted} counted of {mowed} cleared");
    }

    #[test]
    fn planting_and_harvesting_each_crop_unlocks_one_of_each() {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "plant".into(),
            world_chunks: IVec3::new(8, 2, 4),
            debris_cap: 32,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 0..128 {
            for x in 0..256 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        for achievement in achievements() {
            engine.achievements.define(achievement);
        }
        let mut game = MicroYard::new();
        for (i, crop) in farm::Crop::ALL.into_iter().enumerate() {
            let soil = IVec3::new(30 + i as i32 * 40, 4, 64);
            game.farm.select(crop);
            assert!(game.farm.try_plant(&mut engine.world, soil));
            game.report_achievements(&mut engine);
            // The first square is planted twice, below.
            let planted = if i == 0 { 1.0 } else { i as f64 + 2.0 };
            assert_eq!(engine.achievements.get("seeds_planted"), planted);
            // Cut it young: the seed comes back, but that is no harvest.
            if i == 0 {
                let young = crop_voxels(&engine.world);
                game.farm.collect(&mut engine.world, &young);
                game.report_achievements(&mut engine);
                assert_eq!(engine.achievements.get("plants_harvested"), 0.0);
                assert!(game.farm.try_plant(&mut engine.world, soil));
            }
            for _ in 0..4 {
                game.farm.grow(&mut engine.world, crop.stage_seconds() + 0.05);
            }
            let ripe = crop_voxels(&engine.world);
            assert!(!ripe.is_empty());
            game.farm.collect(&mut engine.world, &ripe);
            game.report_achievements(&mut engine);
            assert_eq!(engine.achievements.get("crop_kinds_harvested"), i as f64 + 1.0, "{}", crop.name());
        }
        let a = &engine.achievements;
        assert!(a.is_unlocked("green_thumb") && a.is_unlocked("first_harvest") && a.is_unlocked("one_of_each"));
        assert_eq!(a.get("plants_harvested"), 5.0);
        // A second wheat harvest is not a sixth kind.
        game.farm.select(farm::Crop::Wheat);
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(30, 4, 64)));
        for _ in 0..4 {
            game.farm.grow(&mut engine.world, 7.0);
        }
        let ripe = crop_voxels(&engine.world);
        game.farm.collect(&mut engine.world, &ripe);
        game.report_achievements(&mut engine);
        assert_eq!(engine.achievements.get("crop_kinds_harvested"), 5.0);
        assert_eq!(engine.achievements.get("plants_harvested"), 6.0);
        // The ripe wheat counted as the grain it gave.
        assert!(engine.achievements.get("wheat_cubes_cut") >= 2.0 * farm::WHEAT_PER_BUNDLE as f64);
    }

    fn crop_voxels(world: &World) -> Vec<(voxel_engine::IVec3, voxel_engine::Voxel)> {
        let size = world.size();
        let mut out = Vec::new();
        for z in 0..size.z {
            for x in 0..size.x {
                for y in 5..size.y {
                    let p = voxel_engine::IVec3::new(x, y, z);
                    let v = world.get(p);
                    if (palette::CROP_VOXEL_FIRST..=palette::CROP_VOXEL_LAST).contains(&v) {
                        out.push((p, v));
                    }
                }
            }
        }
        out
    }

    /// The panel as the player sees it, part-way through the game.
    #[test]
    fn the_achievement_panel_can_be_rendered() {
        let (mut game, mut engine) = in_the_wheat();
        game.place_camera(&mut engine);
        game.swing_scythe(&mut engine);
        game.report_achievements(&mut engine);
        let a = &mut engine.achievements;
        a.add("tractor_entered", 1.0);
        a.add(PLAY_SECONDS, 1234.0);
        a.add("seeds_planted", 7.0);
        a.open = true;
        let quads = engine.achievements.overlay_rects(1280, 720).len();
        assert!(quads > 1000, "the panel should be there, got {quads} rectangles");
        let Some(img) = voxel_engine::snapshot(&engine, 1280, 720) else {
            eprintln!("no GPU; skipped the achievement panel picture");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        voxel_engine::save_bmp(&dir.join("achievements-panel.bmp"), 1280, 720, &img).unwrap();
        // The dark panel covers the middle of the picture.
        let dark = img.iter().filter(|p| p[0] < 40 && p[1] < 40 && p[2] < 45).count();
        assert!(dark > 1280 * 720 / 4, "the panel did not show up ({dark} dark pixels)");
    }

    /// A short row of ripe crops, so the five plants can be told apart in one picture.
    #[test]
    fn a_row_of_ripe_crops_can_be_rendered() {
        use voxel_engine::{save_bmp, snapshot, IVec3};
        let mut engine = Engine::new(&Config {
            title: "crops".into(),
            world_chunks: IVec3::new(8, 3, 4),
            debris_cap: 8,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 0..128 {
            for x in 0..256 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        let mut game = MicroYard::new();
        for (i, crop) in farm::Crop::ALL.into_iter().enumerate() {
            game.farm.select(crop);
            let soil = IVec3::new(30 + i as i32 * farm::CELL, 4, 40);
            assert!(game.farm.try_plant(&mut engine.world, soil), "{}", crop.name());
            let step = crop.stage_seconds() + 0.05;
            game.farm.grow(&mut engine.world, step);
            game.farm.grow(&mut engine.world, step);
            game.farm.grow(&mut engine.world, step);
        }
        engine.camera.pos = Vec3::new(70.0, 78.0, 210.0);
        engine.camera.yaw = 0.0;
        engine.camera.pitch = -0.22;
        engine.camera.far = 800.0;
        engine.fog_start = 600.0;
        engine.set_time_of_day(11.0);
        engine.crosshair = false;
        engine.show_fps = false;
        let Some(img) = snapshot(&engine, 960, 540) else {
            eprintln!("no GPU available: skipping the crop picture");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        save_bmp(&dir.join("ripe-crops.bmp"), 960, 540, &img).unwrap();
        assert_eq!(img.len(), 960 * 540);
        // Not a blank sky: the row has to land some coloured pixels.
        let coloured = img.iter().filter(|p| p[0] > 40 || p[1] > 40).count();
        assert!(coloured > 1000, "the crop row did not show up ({coloured} coloured pixels)");
    }

    /// Third person stands well behind the head. The planting ray has to cover that
    /// gap, and a blast that wipes the sprout has to free the square.
    #[test]
    fn third_person_plants_the_soil_underfoot_and_a_blast_frees_it() {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "plant".into(),
            world_chunks: IVec3::new(4, 2, 4),
            debris_cap: 32,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 0..128 {
            for x in 0..128 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        let mut game = MicroYard::new();
        game.player.pos = Vec3::new(64.0, 57.0, 64.0);
        engine.camera.pitch = -1.55;
        game.place_camera(&mut engine);
        assert!(game.plant_seed(&mut engine), "first person should plant the soil underfoot");
        assert_eq!(game.farm.plot_count(), 1);
        let seeds = game.farm.seeds[farm::Crop::Wheat as usize];

        let sprout = (0..128)
            .flat_map(|z| (0..128).map(move |x| IVec3::new(x, 6, z)))
            .find(|&p| engine.world.get(p) == palette::SPROUT)
            .expect("the sprout is above the tilled square");
        game.break_world(&mut engine, sprout.as_vec3(), 8.0, 2, 40.0);
        assert_eq!(game.farm.plot_count(), 0, "wiping the sprout frees the square");
        assert_eq!(game.farm.seeds[farm::Crop::Wheat as usize], seeds, "a blast is not a harvest");

        game.first_person = false;
        game.place_camera(&mut engine);
        assert!(
            game.plant_seed(&mut engine),
            "third person should still reach the soil under the player"
        );
        assert_eq!(game.farm.plot_count(), 1);
        assert_eq!(game.farm.seeds[farm::Crop::Wheat as usize], seeds - 1);
    }

    /// Cutting the stem lets the top fall. The plot has to go with it, or the square
    /// stays taken with nothing left to harvest.
    #[test]
    fn cutting_a_stem_frees_the_square_after_the_top_falls() {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "stem".into(),
            world_chunks: IVec3::new(4, 2, 4),
            debris_cap: 64,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 10..120 {
            for x in 10..120 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        let mut game = MicroYard::new();
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(40, 4, 40)));
        game.farm.grow(&mut engine.world, 6.1);
        let seeds = game.farm.seeds[farm::Crop::Wheat as usize];
        let base = (5..40)
            .find_map(|y| {
                (30..80).find_map(|z| {
                    (30..80).find_map(|x| {
                        let p = IVec3::new(x, y, z);
                        (engine.world.get(p) == palette::CROP_STEM).then_some(p)
                    })
                })
            })
            .expect("the young wheat has a stem");
        game.break_world(&mut engine, base.as_vec3() + Vec3::splat(0.5), 1.2, 2, 20.0);
        assert_eq!(game.farm.plot_count(), 0, "the fallen top should free the square");
        assert_eq!(game.farm.seeds[farm::Crop::Wheat as usize], seeds, "the fall is not a harvest");
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(40, 4, 40)));
    }

    /// A ripe plant is big enough to become a loose chunk. Cutting it must not leave
    /// crop voxels that can bake back onto a square with no plot.
    #[test]
    fn a_ripe_top_does_not_become_a_loose_chunk() {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "ripe".into(),
            world_chunks: IVec3::new(4, 4, 4),
            debris_cap: 256,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 10..120 {
            for x in 10..120 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        let mut game = MicroYard::new();
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(40, 4, 40)));
        for _ in 0..3 {
            game.farm.grow(&mut engine.world, 6.1);
        }
        let seeds = game.farm.seeds[farm::Crop::Wheat as usize];
        let crop_voxels = (5..90)
            .flat_map(|y| (30..80).flat_map(move |z| (30..80).map(move |x| IVec3::new(x, y, z))))
            .filter(|&p| {
                let v = engine.world.get(p);
                (palette::CROP_VOXEL_FIRST..=palette::CROP_VOXEL_LAST).contains(&v)
            })
            .count();
        assert!(crop_voxels > 32, "the ripe plant should be big enough to be a chunk, got {crop_voxels}");
        let base = (5..20)
            .find_map(|y| {
                (30..80).find_map(|z| {
                    (30..80).find_map(|x| {
                        let p = IVec3::new(x, y, z);
                        (engine.world.get(p) == palette::CROP_STEM).then_some(p)
                    })
                })
            })
            .expect("ripe wheat stands on a stem");
        game.break_world(&mut engine, base.as_vec3() + Vec3::splat(0.5), 1.2, 2, 20.0);
        assert_eq!(game.farm.plot_count(), 0);
        assert_eq!(engine.loose_chunks(), 0, "the top must not survive as a loose chunk");
        let left = (0..90)
            .flat_map(|y| (30..80).flat_map(move |z| (30..80).map(move |x| IVec3::new(x, y, z))))
            .filter(|&p| {
                let v = engine.world.get(p);
                (palette::CROP_VOXEL_FIRST..=palette::CROP_VOXEL_LAST).contains(&v)
            })
            .count();
        assert_eq!(left, 0, "crop voxels must not remain to be baked back");
        assert_eq!(game.farm.seeds[farm::Crop::Wheat as usize], seeds);
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(40, 4, 40)));
    }

    /// A post that is touching a plant and is cut loose with it must still fall.
    /// Only the crop voxels are wiped; the post is left for the collapse.
    #[test]
    fn a_post_cut_loose_with_a_plant_still_falls() {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "post".into(),
            world_chunks: IVec3::new(4, 3, 4),
            debris_cap: 64,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 10..120 {
            for x in 10..120 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        let mut game = MicroYard::new();
        assert!(game.farm.try_plant(&mut engine.world, IVec3::new(40, 4, 40)));
        game.farm.grow(&mut engine.world, 6.1);
        // A birch post beside the stem, tall enough to be a loose chunk, touching the plant.
        for y in 5..45 {
            engine.world.set(IVec3::new(51, y, 50), palette::BIRCH_W1);
        }
        let base = (5..20)
            .find_map(|y| {
                (40..60).find_map(|z| {
                    (40..60).find_map(|x| {
                        let p = IVec3::new(x, y, z);
                        (engine.world.get(p) == palette::CROP_STEM).then_some(p)
                    })
                })
            })
            .expect("the stem is the plant's root");
        game.break_world(&mut engine, base.as_vec3() + Vec3::new(0.5, 0.5, 0.5), 1.6, 2, 20.0);
        assert_eq!(game.farm.plot_count(), 0, "the cut plant frees its square");
        assert!(engine.loose_chunks() >= 1, "the post should collapse instead of vanishing");
        let crops = (0..80)
            .flat_map(|y| (40..60).flat_map(move |z| (40..60).map(move |x| IVec3::new(x, y, z))))
            .filter(|&p| {
                let v = engine.world.get(p);
                (palette::CROP_VOXEL_FIRST..=palette::CROP_VOXEL_LAST).contains(&v)
            })
            .count();
        assert_eq!(crops, 0, "the crop itself must not remain to bake back");
    }

    /// Flat grass at y = 4 in a small world, with the palette set up.
    fn flat_yard(chunks: voxel_engine::IVec3) -> Engine {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "tools".into(),
            world_chunks: chunks,
            debris_cap: 4000,
        });
        palette::setup_palette(&mut engine.palette);
        engine.gravity = GRAVITY;
        let size = engine.world.size();
        for z in 0..size.z {
            for x in 0..size.x {
                for y in 0..4 {
                    engine.world.set(IVec3::new(x, y, z), palette::DIRT1);
                }
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
            }
        }
        engine
    }

    /// Wheat strands like the field's: a thin stem with the ear one voxel to the side.
    fn sow_strands(world: &mut World, xs: std::ops::Range<i32>, zs: std::ops::Range<i32>) {
        use voxel_engine::IVec3;
        for z in zs.step_by(6) {
            for x in xs.clone().step_by(6) {
                for y in 5..50 {
                    world.set(IVec3::new(x, y, z), palette::WHEAT_STEM1);
                }
                for y in 49..75 {
                    world.set(IVec3::new(x + 1, y, z), palette::WHEAT_GOLD1);
                }
            }
        }
    }

    fn is_wheat(v: voxel_engine::Voxel) -> bool {
        (palette::WHEAT_STEM1..=palette::WHEAT_DARK).contains(&v)
    }

    fn wheat_in(world: &World, xs: std::ops::Range<i32>, zs: std::ops::Range<i32>) -> usize {
        let mut n = 0;
        for y in 5..120 {
            for z in zs.clone() {
                for x in xs.clone() {
                    n += is_wheat(world.get(voxel_engine::IVec3::new(x, y, z))) as usize;
                }
            }
        }
        n
    }

    /// Wheat voxels that nothing holds up any more.
    fn wheat_in_the_air(engine: &Engine) -> usize {
        let size = engine.world.size();
        let mut seeds = Vec::new();
        for y in 5..120 {
            for z in 0..size.z {
                for x in 0..size.x {
                    let p = voxel_engine::IVec3::new(x, y, z);
                    if is_wheat(engine.world.get(p)) {
                        seeds.push(p);
                    }
                }
            }
        }
        voxel_engine::find_detached(&engine.world, &engine.palette, &seeds, 100_000)
            .iter()
            .map(Vec::len)
            .sum()
    }

    /// One swing clears the wheat in front of the player down to the ground, looking
    /// straight ahead, and in third person too, where the camera is far behind the head.
    #[test]
    fn scythe_mows_to_the_ground_in_either_view() {
        for first_person in [true, false] {
            let mut engine = flat_yard(voxel_engine::IVec3::new(6, 4, 4));
            sow_strands(&mut engine.world, 60..150, 20..110);
            let mut game = MicroYard::new();
            game.first_person = first_person;
            game.player.pos = Vec3::new(50.0, 5.0 + PLAYER_HALF.y, 64.0);
            engine.camera.yaw = -PI * 0.5; // facing +X, into the wheat
            engine.camera.pitch = 0.0;
            game.place_camera(&mut engine);
            let cut = game.swing_scythe(&mut engine);
            assert!(cut > 200, "first_person={first_person}: the swing cut only {cut} voxels");
            let left = wheat_in(&engine.world, 60..110, 44..84);
            assert_eq!(left, 0, "first_person={first_person}: wheat left standing in front of the player");
            assert_eq!(wheat_in_the_air(&engine), 0, "first_person={first_person}: cut tops left in the air");
            assert_eq!(engine.loose_chunks(), 0, "first_person={first_person}: wheat must not tumble as a chunk");
            assert!(wheat_in(&engine.world, 60..150, 20..110) > 0, "the swing is not the whole field");
        }
    }

    /// A scythe is for plants. A fence post or a house wall in the way stays whole.
    #[test]
    fn scythe_does_not_cut_wood_or_plaster() {
        use voxel_engine::IVec3;
        let mut engine = flat_yard(IVec3::new(4, 4, 4));
        for y in 5..110 {
            for z in 60..68 {
                engine.world.set(IVec3::new(80, y, z), palette::WOOD1);
                engine.world.set(IVec3::new(90, y, z), palette::PLASTER1);
            }
        }
        let before = engine.world.solid_count();
        let mut game = MicroYard::new();
        game.player.pos = Vec3::new(50.0, 5.0 + PLAYER_HALF.y, 64.0);
        engine.camera.yaw = -PI * 0.5;
        engine.camera.pitch = -0.3;
        game.place_camera(&mut engine);
        game.swing_scythe(&mut engine);
        assert_eq!(engine.world.solid_count(), before, "the scythe cut something that is not a plant");
    }

    /// The pouch counts wheat by the voxel: many small cuts add up to the same grain as
    /// one big one, instead of each paying a whole bundle.
    #[test]
    fn small_cuts_add_up_to_the_same_grain_as_one_big_cut() {
        use voxel_engine::IVec3;
        let mut world = World::new(IVec3::new(1, 1, 1));
        let cut: Vec<_> = (0..120).map(|i| (IVec3::new(i % 30, 5 + i / 30, 3), palette::WHEAT_STEM1)).collect();
        let mut whole = farm::Farm::new();
        whole.collect(&mut world, &cut);
        let mut bits = farm::Farm::new();
        for piece in cut.chunks(3) {
            bits.collect(&mut world, piece);
        }
        assert_eq!(whole.produce[0], 3);
        assert_eq!(bits.produce, whole.produce);
        assert_eq!(bits.seeds, whole.seeds);
    }

    /// Driving through a wall breaks it into its own rubble: no golden chaff, no grain.
    #[test]
    fn ramming_a_wall_throws_rubble_not_chaff() {
        use voxel_engine::IVec3;
        let mut engine = flat_yard(IVec3::new(8, 4, 16));
        for y in 5..70 {
            for x in 60..200 {
                for z in 250..254 {
                    engine.world.set(IVec3::new(x, y, z), palette::PLASTER1);
                }
            }
        }
        let mut game = MicroYard::new();
        game.tractor.place(Vec3::new(128.0, 5.0 + BODY_ORIGIN_Y, 80.0), PI);
        game.driving = true;
        let wall = engine.world.solid_count();
        let plaster = engine.palette.color(palette::PLASTER1);
        let mut strays = 0;
        for _ in 0..240 {
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: 0.0, brake: false }, 1.0 / 60.0);
            strays += engine.debris.particles().iter().filter(|p| p.color != plaster).count();
            engine.step_effects(1.0 / 60.0);
        }
        assert!(engine.world.solid_count() < wall, "the tractor never reached the wall (z = {})", game.tractor.pos.z);
        assert_eq!(strays, 0, "breaking plaster threw particles that are not plaster");
        assert_eq!(game.farm.produce, [0; 5], "a wall is not a harvest");
    }

    /// The mower takes plants only, and takes the whole plant: a tree trunk in its path
    /// is not sliced through, and no ear hangs in the air beside the mown strip.
    #[test]
    fn mower_takes_whole_plants_and_nothing_else() {
        use voxel_engine::IVec3;
        let mut engine = flat_yard(IVec3::new(8, 4, 16));
        sow_strands(&mut engine.world, 20..236, 200..420);
        let mut game = MicroYard::new();
        game.tractor.place(Vec3::new(128.0, 5.0 + BODY_ORIGIN_Y, 80.0), PI);
        game.driving = true;
        // A trunk beside the tractor, inside the mower's width but clear of the hull.
        for y in 5..120 {
            engine.world.set(IVec3::new(128 + 66, y, 80), palette::BARK1);
        }
        for _ in 0..200 {
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: 0.0, brake: false }, 1.0 / 60.0);
            engine.step_effects(1.0 / 60.0);
        }
        assert!(game.tractor.pos.z > 260.0, "the tractor should be well into the wheat, z = {}", game.tractor.pos.z);
        assert!(game.farm.produce[0] > 5, "mowing should fill the barn");
        assert_eq!(wheat_in_the_air(&engine), 0, "ears left hanging beside the mown strip");
        assert_eq!(engine.loose_chunks(), 0, "mown wheat must not tumble as chunks");
        let trunk = (5..120).filter(|&y| engine.world.get(IVec3::new(194, y, 80)) == palette::BARK1).count();
        assert_eq!(trunk, 115, "the mower sliced through a tree trunk");
    }

    #[test]
    fn tractor_is_drivable_shootable_and_renders_cleanly() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);

        // Settle the tractor on the ground for a few ticks
        for _ in 0..10 {
            game.step_tractor(
                &mut engine,
                Controls {
                    brake: true,
                    ..Default::default()
                },
                1.0 / 60.0,
            );
        }
        game.place_models(&mut engine);
        game.place_camera(&mut engine);

        // Shoot at the tractor with the rifle and verify cubes chip off it
        game.tool = Tool::Rifle;
        let knocked = game.shoot(&mut engine);
        assert!(
            knocked > 5,
            "expected cubes chipped off tractor, got {knocked}"
        );

        // Slash wheat strands with the scythe and verify wheat is cut + scatter particles spawn
        game.tool = Tool::Scythe;
        let (wx, wz) = (624 + courtyard::MARGIN, 760 + courtyard::MARGIN);
        game.player.pos = Vec3::new(wx as f32, courtyard::terrain_y(wx, wz) as f32 + 52.01, wz as f32);
        engine.camera.pos = game.head();
        engine.camera.yaw = -PI * 0.5; // look +X into tall wheat field
        engine.camera.pitch = -0.2;
        let wheat_cut = game.swing_scythe(&mut engine);
        assert!(
            wheat_cut > 10,
            "expected scythe to cut wheat strands, got {wheat_cut}"
        );
        assert!(
            !engine.debris.is_empty(),
            "expected golden wheat scatter particles"
        );
        assert!(
            game.farm.seeds[farm::Crop::Wheat as usize] > 4,
            "cutting wheat should put seeds in the pouch, got {}",
            game.farm.seeds[farm::Crop::Wheat as usize]
        );

        // Climb into the tractor and drive into the wheat field — verify tractor mows wheat!
        game.player.pos = game.tractor.pos + Vec3::new(-90.0, 0.0, 0.0);
        assert!(game.toggle_tractor(&engine), "should climb into tractor");
        assert!(game.driving);

        let before = game.tractor.pos;
        let mut mowed_total = 0;
        for _ in 0..90 {
            mowed_total += game.step_tractor(
                &mut engine,
                Controls {
                    throttle: 1.0,
                    steer: -0.42,
                    brake: false,
                },
                1.0 / 60.0,
            );
        }
        let moved = (game.tractor.pos - before).length();
        assert!(moved > 120.0, "tractor got stuck in wheat: moved={moved}");
        assert!(
            mowed_total > 500,
            "tractor should mow wheat cleanly as it drives through the field, got {mowed_total}"
        );
        assert!(
            game.tractor.speed() > 80.0,
            "tractor should keep full driving speed through wheat, got {}",
            game.tractor.speed()
        );
        assert!(
            game.farm.produce[farm::Crop::Wheat as usize] > 1,
            "mowing the field should harvest grain"
        );

        // Climb back out
        assert!(game.toggle_tractor(&engine), "should climb out of tractor");
        assert!(!game.driving);
    }

    /// Pictures of the yard and the hills and woods around it. Each shot is a
    /// crop, and `snapshot` meshes the chunks near the camera the way the window does.
    #[test]
    fn enlarged_yard_snapshots() {
        use voxel_engine::IVec3;

        let mut src = World::new(courtyard::WORLD_CHUNKS);
        courtyard::build(&mut src);

        struct Shot {
            name: &'static str,
            origin: IVec3,
            size: IVec3,
            pos: Vec3,
            yaw: f32,
            pitch: f32,
            far: f32,
            haze: f32,
        }
        // The worked yard moved out by MARGIN, which is 48 chunks.
        let shift = IVec3::new(courtyard::MARGIN / 32, 0, courtyard::MARGIN / 32);
        let shots = [
            // Opening farm: road, wheat edge, birches, the west house.
            Shot {
                name: "micro-yard-hero",
                origin: IVec3::new(4, 0, 8) + shift,
                size: IVec3::new(40, 11, 40),
                pos: Vec3::new(400.0, 150.0, 620.0),
                yaw: -0.35,
                pitch: -0.16,
                far: 2500.0,
                haze: 0.00022,
            },
            // Across the new east fields. The clip plane stops inside the crop
            // so the frame is countryside, not the edge of the copied region.
            Shot {
                name: "micro-yard-overview",
                origin: IVec3::new(18, 0, 6) + shift,
                size: IVec3::new(64, 11, 64),
                pos: Vec3::new(874.0, 320.0, 958.0),
                yaw: -2.15,
                pitch: -0.42,
                far: 1200.0,
                haze: 0.00005,
            },
            // Standing in the new wheat, same stalks and verge flowers.
            Shot {
                name: "micro-yard-wheat",
                origin: IVec3::new(40, 0, 8) + shift,
                size: IVec3::new(40, 11, 40),
                pos: Vec3::new(220.0, 130.0, 480.0),
                yaw: -1.35,
                pitch: -0.12,
                far: 2500.0,
                haze: 0.00022,
            },
            // Looking up the north ridge from the saddle, pines on the crest.
            // The authored map sits `BAND` voxels in from the world origin.
            Shot {
                name: "micro-yard-hills",
                origin: IVec3::new(90, 0, 6)
                    + IVec3::new(country::BAND / 32, 0, country::BAND / 32),
                size: IVec3::new(52, 16, 52),
                pos: Vec3::new(320.0, 130.0, 1048.0),
                yaw: -0.69,
                pitch: -0.02,
                far: 1200.0,
                haze: 0.0001,
            },
            // The edge of the north wood, looking in at the trunks.
            Shot {
                name: "micro-yard-forest",
                origin: IVec3::new(90, 0, 6)
                    + IVec3::new(country::BAND / 32, 0, country::BAND / 32),
                size: IVec3::new(52, 16, 52),
                pos: Vec3::new(1220.0, 162.0, 1008.0),
                yaw: 0.87,
                pitch: -0.12,
                far: 1100.0,
                haze: 0.00012,
            },
            // The south-east hill and the wood on it.
            Shot {
                name: "micro-yard-southeast",
                origin: IVec3::new(169, 0, 166)
                    + IVec3::new(country::BAND / 32, 0, country::BAND / 32),
                size: IVec3::new(48, 16, 48),
                pos: Vec3::new(180.0, 250.0, 180.0),
                yaw: -std::f32::consts::PI * 0.75,
                pitch: -0.32,
                far: 1500.0,
                haze: 0.00008,
            },
        ];

        let mut generated = Vec::new();
        for (name, kind) in [
            ("micro-yard-generated-woods", BandKind::Woods),
            ("micro-yard-generated-wheat", BandKind::Wheat),
            ("micro-yard-generated-farm", BandKind::Farm),
        ] {
            let min_west = match kind {
                BandKind::Farm => 400,
                BandKind::Wheat => 340,
                BandKind::Woods => 360,
            };
            let Some((x, z, yaw)) = seek_generated(&src, kind, min_west) else {
                continue;
            };
            let (back, eye, pitch) = match kind {
                BandKind::Woods => (260.0, 100.0, -0.18),
                BandKind::Wheat => (230.0, 140.0, -0.34),
                BandKind::Farm => (360.0, 130.0, -0.22),
            };
            let (origin, size, pos) = frame_generated(x, z, yaw, back, eye);
            generated.push(Shot {
                name,
                origin,
                size,
                pos,
                yaw,
                pitch,
                far: 2200.0,
                haze: 0.0001,
            });
        }
        // The new west hill, looking east into the woods that were already there.
        let hill_z = 2400 + country::BAND;
        let hill_oz = (hill_z / 32 - 12).max(0);
        generated.insert(
            0,
            Shot {
                name: "micro-yard-generated-hills",
                origin: IVec3::new(0, 0, hill_oz),
                size: IVec3::new(52, 16, 36),
                pos: Vec3::new(
                    140.0,
                    courtyard::terrain_y(140, hill_z) as f32 + 160.0,
                    (hill_z - hill_oz * 32) as f32,
                ),
                yaw: -std::f32::consts::FRAC_PI_2,
                pitch: -0.16,
                far: 2400.0,
                haze: 0.0001,
            },
        );
        assert!(
            generated.len() >= 2,
            "the generated country should show woods and wheat"
        );

        let dir =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        for shot in shots.into_iter().chain(generated) {
            let crop = crop_world(&src, shot.origin, shot.size);
            let mut engine = Engine::new(&Config {
                title: "Micro Yard".into(),
                world_chunks: shot.size,
                debris_cap: 64,
            });
            palette::setup_palette(&mut engine.palette);
            engine.set_time_of_day(10.8);
            engine.day_length = 0.0;
            engine.ambient = 0.44;
            engine.haze = shot.haze;
            engine.haze_range = 600.0;
            engine.clouds = 0.55;
            engine.camera.near = 2.0;
            engine.camera.far = shot.far;
            engine.camera.pos = shot.pos;
            engine.camera.yaw = shot.yaw;
            engine.camera.pitch = shot.pitch;
            engine.replace_world(crop);
            let Some(img) = voxel_engine::snapshot(&mut engine, 1280, 720) else {
                eprintln!("no GPU; skipped {}", shot.name);
                continue;
            };
            assert_eq!(img.len(), 1280 * 720);
            assert!(
                landscape_pixels(&img) > 800,
                "{} did not show the yard",
                shot.name
            );
            voxel_engine::save_bmp(&dir.join(format!("{}.bmp", shot.name)), 1280, 720, &img)
                .unwrap();
        }
    }

    /// The whole countryside from the spawn, drawn the way the window draws it:
    /// only the terrain within the load radius is meshed and given voxel bricks.
    #[test]
    fn spawn_view_of_the_whole_yard() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let Some(img) = voxel_engine::snapshot(&engine, 1280, 720) else {
            eprintln!("no GPU; skipped the spawn view");
            return;
        };
        assert!(landscape_pixels(&img) > 800, "the spawn view did not show the yard");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        voxel_engine::save_bmp(&dir.join("micro-yard-start.bmp"), 1280, 720, &img).unwrap();
    }

    /// Driving into the wheat, the wheels stay on the soil: the stalks are mown or
    /// rolled through, never climbed.
    #[test]
    fn the_tractor_drives_through_wheat_on_the_ground() {
        let dt = 1.0 / 60.0;
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        game.driving = true;
        // Inside the hero field, heading +X across it.
        let ground = courtyard::terrain_y(720 + courtyard::MARGIN, 700 + courtyard::MARGIN) as f32;
        game.tractor.place(
            Vec3::new(720.0 + courtyard::MARGIN as f32, ground + BODY_ORIGIN_Y, 700.0 + courtyard::MARGIN as f32),
            -PI * 0.5,
        );
        let mut highest = f32::MIN;
        for _ in 0..200 {
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: 0.0, brake: false }, dt);
            engine.step_effects(dt);
            let p = game.tractor.pos;
            let lift = p.y - BODY_ORIGIN_Y - courtyard::terrain_y(p.x as i32, p.z as i32) as f32;
            highest = highest.max(lift);
        }
        assert!(
            game.tractor.pos.x > 1100.0 + courtyard::MARGIN as f32,
            "only got to x {}",
            game.tractor.pos.x
        );
        assert!(highest < 3.0, "rode up {highest} cubes on the wheat");
        assert!(game.farm.produce[farm::Crop::Wheat as usize] > 20, "mowing is still a harvest");
    }

    /// Ramming a birch cuts its trunk; the crown that was standing on it must come down,
    /// not stay hanging in the air.
    #[test]
    fn a_rammed_tree_does_not_leave_its_crown_in_the_air() {
        use voxel_engine::{find_detached, IVec3};
        let dt = 1.0 / 60.0;
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        game.driving = true;
        // The birch at yard (475, 485), straight ahead.
        let floating = |engine: &Engine| -> std::collections::HashSet<IVec3> {
            let mut seeds = Vec::new();
            let m = courtyard::MARGIN;
            for y in 0..420 {
                for z in ((400 + m)..(570 + m)).step_by(2) {
                    for x in ((400 + m)..(550 + m)).step_by(2) {
                        let p = IVec3::new(x, y, z);
                        if engine.world.is_solid(p) {
                            seeds.push(p);
                        }
                    }
                }
            }
            find_detached(&engine.world, &engine.palette, &seeds, 250_000).into_iter().flatten().collect()
        };
        // Leaves the world builder leaves loose are not the tractor's doing.
        let before = floating(&engine);
        let ground = courtyard::terrain_y(560 + courtyard::MARGIN, 725 + courtyard::MARGIN) as f32;
        game.tractor.place(
            Vec3::new(560.0 + courtyard::MARGIN as f32, ground + BODY_ORIGIN_Y, 725.0 + courtyard::MARGIN as f32),
            85f32.atan2(240.0),
        );
        let trunk = IVec3::new(
            475 + courtyard::MARGIN,
            courtyard::terrain_y(475 + courtyard::MARGIN, 485 + courtyard::MARGIN) + 40,
            485 + courtyard::MARGIN,
        );
        assert!(engine.world.is_solid(trunk));
        for _ in 0..200 {
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: 0.0, brake: false }, dt);
            engine.step_effects(dt);
        }
        assert!(!engine.world.is_solid(trunk), "the tractor did not cut through the trunk");
        for _ in 0..900 {
            engine.step_effects(dt);
        }
        let new: Vec<IVec3> = floating(&engine).into_iter().filter(|p| !before.contains(p)).collect();
        assert!(new.is_empty(), "{} cubes left hanging, e.g. {:?}", new.len(), new.first());
    }

    /// A small field of grass to farm on.
    fn meadow() -> Engine {
        use voxel_engine::IVec3;
        let mut engine = Engine::new(&Config {
            title: "meadow".into(),
            world_chunks: IVec3::new(4, 2, 4),
            debris_cap: 64,
        });
        palette::setup_palette(&mut engine.palette);
        for z in 0..128 {
            for x in 0..128 {
                engine.world.set(IVec3::new(x, 4, z), palette::GRASS1);
                engine.world.set(IVec3::new(x, 3, z), palette::DIRT1);
            }
        }
        engine
    }

    /// The crosshair says what F would do. Wheat in the barn pays nothing until it is sold.
    #[test]
    fn the_screen_follows_planting_harvest_and_orders() {
        let mut engine = meadow();
        let mut game = MicroYard::new();
        game.player.pos = Vec3::new(64.0, 57.0, 64.0);
        engine.camera.pitch = -1.55;
        game.place_camera(&mut engine);
        assert_eq!(game.market.step(), market::Step::CutWheat);
        let prompt = game.prompt(&engine).expect("soil underfoot can be planted");
        assert!(prompt.text.starts_with("F: PLANT WHEAT"), "{}", prompt.text);

        assert!(game.plant_seed(&mut engine));
        game.run_farm(&mut engine, 0.0);
        assert!(game.toasts.iter().any(|t| t.text == "PLANTED 1 WHEAT"));
        let prompt = game.prompt(&engine).expect("the sprout is under the crosshair");
        assert!(prompt.text.starts_with("WHEAT GROWING"), "{}", prompt.text);

        // With no seeds of the chosen crop the screen says where to get some.
        game.farm.select(farm::Crop::Pumpkin);
        game.farm.seeds[farm::Crop::Pumpkin as usize] = 0;
        game.player.pos = Vec3::new(24.0, 57.0, 24.0);
        game.place_camera(&mut engine);
        let prompt = game.prompt(&engine).unwrap();
        assert!(prompt.text.starts_with("NO PUMPKIN SEEDS"), "{}", prompt.text);

        // Enough wheat in the barn is still not money. Selling it is what pays.
        game.farm.produce[farm::Crop::Wheat as usize] = 15;
        game.run_farm(&mut engine, 1.0 / 60.0);
        assert_eq!(game.market.coins, 0);
        assert_eq!(game.farm.produce[farm::Crop::Wheat as usize], 15);
        let sale = game.market.sell_crop(farm::Crop::Wheat, &mut game.farm.produce).unwrap();
        assert_eq!(sale, market::Sale { amount: 15, coins: 30 });
        assert_eq!(game.market.coins, 30);
        assert_eq!(game.farm.produce[farm::Crop::Wheat as usize], 0);
        game.say(format!("SOLD {} WHEAT  +{} COINS", sale.amount, sale.coins), [1.0, 0.82, 0.30]);
        assert!(game.toasts.iter().any(|t| t.text.starts_with("SOLD 15 WHEAT")));

        // Messages go away again.
        for _ in 0..300 {
            game.run_farm(&mut engine, 1.0 / 60.0);
        }
        assert!(game.toasts.is_empty());
        game.draw_hud(&mut engine);
        assert!(!engine.ui.is_empty());
    }

    /// The market's number keys spend coins, and what was bought changes the farm.
    #[test]
    fn upgrades_change_how_the_farm_works() {
        let mut engine = meadow();
        let mut game = MicroYard::new();
        game.player.pos = Vec3::new(64.0, 57.0, 64.0);
        engine.camera.pitch = -1.55;
        game.place_camera(&mut engine);
        game.market.coins = 1000;
        let drill = market::SEEDS_SOLD.len() + market::Upgrade::SeedDrill as usize;
        let fertiliser = market::SEEDS_SOLD.len() + market::Upgrade::Fertiliser as usize;
        game.market.buy(drill, &mut game.farm.seeds).unwrap();
        game.market.buy(fertiliser, &mut game.farm.seeds).unwrap();
        game.farm.seeds[farm::Crop::Wheat as usize] = 9;
        assert!(game.plant_seed(&mut engine));
        assert_eq!(game.farm.plot_count(), 9, "the seed drill plants the squares around too");
        game.run_farm(&mut engine, 1.0);
        assert!((game.farm.growth_rate - 1.4).abs() < 1e-6);
    }

    /// Wheat pays only when sold. Feeding the starting chicken spends wheat and, after
    /// a cycle, lays an egg that sells for more than that wheat.
    #[test]
    fn selling_and_feeding_are_what_the_wheat_is_for() {
        use voxel_engine::IVec3;
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&Config {
            title: "pen".into(),
            world_chunks: IVec3::new(2, 2, 2),
            debris_cap: 8,
        });
        for achievement in achievements() {
            engine.achievements.define(achievement);
        }
        game.farm.produce[farm::Crop::Wheat as usize] = 4;
        game.run_farm(&mut engine, 0.0);
        assert_eq!(game.market.coins, 0, "wheat in the barn is not money");
        game.market.sell_crop(farm::Crop::Wheat, &mut game.farm.produce).unwrap();
        assert_eq!(game.market.coins, 8);
        game.farm.produce[farm::Crop::Wheat as usize] = 1;
        game.herd
            .feed(animals::AnimalKind::Chicken, &mut game.farm.produce[farm::Crop::Wheat as usize])
            .unwrap();
        game.market.note_fed();
        assert_eq!(game.farm.produce[farm::Crop::Wheat as usize], 0);
        game.run_farm(&mut engine, 8.0);
        assert_eq!(game.herd.held_at(0), 1);
        assert_eq!(game.herd.eggs, 0, "the egg stays in the nest");
        assert_eq!(game.eggs_laid, 0);
        assert_eq!(game.herd.gather(0).unwrap(), 1);
        game.market.note_gathered();
        game.eggs_laid += 1;
        assert_eq!(game.herd.eggs, 1);
        game.report_achievements(&mut engine);
        assert!(engine.achievements.is_unlocked("first_sale"));
        assert!(engine.achievements.is_unlocked("fed"));
        assert!(!engine.achievements.is_unlocked("egg_basket"));
        assert!(!engine.achievements.is_unlocked("stockman"));
        let sale = game.market.sell_stack(&mut game.herd.eggs, market::EGG_PRICE).unwrap();
        assert_eq!((sale.coins, game.herd.eggs, game.market.coins), (6, 0, 14));

        game.market.coins = 25;
        let chicken = market::SEEDS_SOLD.len() + 4;
        assert_eq!(game.market.buy(chicken, &mut game.farm.seeds).unwrap(), "BOUGHT A CHICKEN");
        game.adopt_animals(&mut engine);
        assert_eq!(game.herd.chickens(), 2);
        assert_eq!(game.chicken_models.len(), 2);
        game.report_achievements(&mut engine);
        assert!(engine.achievements.is_unlocked("stockman"));
    }

    /// The screen as the player sees it at the start, and with the market open.
    #[test]
    fn the_hud_and_the_market_are_drawn_over_the_yard() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        engine.camera.pitch = -0.45;
        game.farm.produce[farm::Crop::Wheat as usize] = 7;
        game.say("+7 WHEAT  +7 WHEAT SEEDS", hud::crop_color(farm::Crop::Wheat));
        game.draw_hud(&mut engine);
        let Some(with) = voxel_engine::snapshot(&engine, 1280, 720) else {
            eprintln!("no GPU; skipped the HUD picture");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        voxel_engine::save_bmp(&dir.join("micro-yard-hud.bmp"), 1280, 720, &with).unwrap();
        game.market.coins = 95;
        game.show_market = true;
        game.draw_hud(&mut engine);
        let market = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        voxel_engine::save_bmp(&dir.join("micro-yard-market.bmp"), 1280, 720, &market).unwrap();
        game.show_market = false;
        game.show_help = true;
        game.draw_hud(&mut engine);
        let help = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        voxel_engine::save_bmp(&dir.join("micro-yard-help.bmp"), 1280, 720, &help).unwrap();

        engine.ui.clear();
        let bare = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        let changed = |a: &[[u8; 4]]| a.iter().zip(&bare).filter(|(x, y)| x != y).count();
        assert!(changed(&with) > 20_000, "the HUD changed {} pixels", changed(&with));
        assert!(changed(&market) > 150_000, "the market changed {} pixels", changed(&market));
        // The seed bar sits at the bottom, the middle of the screen stays clear.
        let at = |img: &[[u8; 4]], x: usize, y: usize| img[y * 1280 + x];
        assert_eq!(at(&with, 640, 300), at(&bare, 640, 300));
        assert_ne!(at(&with, 640, 680), at(&bare, 640, 680));

        // The sell page is what `market` already shows. The buy page lists the pen.
        game.show_help = false;
        game.show_market = true;
        game.market.toggle_page();
        game.draw_hud(&mut engine);
        let buy = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        voxel_engine::save_bmp(&dir.join("micro-yard-buy.bmp"), 1280, 720, &buy).unwrap();

        // The starting chicken, west of the tractor, from a few steps away.
        game.show_market = false;
        let eye = Vec3::new(
            560.0 + courtyard::MARGIN as f32,
            courtyard::terrain_y(560 + courtyard::MARGIN, 880 + courtyard::MARGIN) as f32 + 70.0,
            880.0 + courtyard::MARGIN as f32,
        );
        let hen = Vec3::new(
            470.0 + courtyard::MARGIN as f32,
            courtyard::terrain_y(470 + courtyard::MARGIN, 800 + courtyard::MARGIN) as f32 + 22.0,
            800.0 + courtyard::MARGIN as f32,
        );
        let look = hen - eye;
        engine.camera.pos = eye;
        engine.camera.yaw = (-look.x).atan2(-look.z);
        engine.camera.pitch = (look.y / look.length()).asin();
        game.place_models(&mut engine);
        game.draw_hud(&mut engine);
        let pen = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        voxel_engine::save_bmp(&dir.join("micro-yard-pen.bmp"), 1280, 720, &pen).unwrap();

        game.farm.produce[farm::Crop::Wheat as usize] = 1;
        game.herd
            .feed(animals::AnimalKind::Chicken, &mut game.farm.produce[farm::Crop::Wheat as usize])
            .unwrap();
        game.market.sell_crop(farm::Crop::Wheat, &mut game.farm.produce).ok();
        game.farm.produce[farm::Crop::Wheat as usize] = 4;
        game.market.sell_crop(farm::Crop::Wheat, &mut game.farm.produce).unwrap();
        game.report_achievements(&mut engine);
        engine.achievements.open = true;
        game.draw_hud(&mut engine);
        let goals = voxel_engine::snapshot(&engine, 1280, 720).unwrap();
        voxel_engine::save_bmp(&dir.join("micro-yard-achievements.bmp"), 1280, 720, &goals).unwrap();
    }

    /// From a height the yard is drawn to its far edge: full detail near the camera,
    /// the engine's low-detail tiles beyond.
    #[test]
    fn the_far_side_of_the_yard_is_drawn() {
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        for (name, rise, pitch) in [("micro-yard-far-high", 420.0, -0.2), ("micro-yard-far-low", 130.0, -0.04)] {
            engine.camera.pos = courtyard::player_start() + Vec3::Y * rise;
            engine.camera.yaw = -PI * 0.75;
            engine.camera.pitch = pitch;
            let Some(img) = voxel_engine::snapshot(&engine, 1280, 720) else {
                eprintln!("no GPU; skipped the far view");
                return;
            };
            voxel_engine::save_bmp(&dir.join(format!("{name}.bmp")), 1280, 720, &img).unwrap();
            if rise > 400.0 {
                // The band under the horizon is land a long way past the full-detail
                // terrain: fields and trees, not haze.
                let band = &img[310 * 1280..400 * 1280];
                let land = landscape_pixels(band);
                assert!(land * 17 > band.len() / 2, "only {land} of {} samples show land", band.len() / 17);
            }
        }
    }

    #[derive(Clone, Copy)]
    enum BandKind {
        Woods,
        Wheat,
        Farm,
    }

    fn seek_generated(
        world: &voxel_engine::World,
        kind: BandKind,
        min_west: i32,
    ) -> Option<(i32, i32, f32)> {
        let band = country::BAND;
        let size = courtyard::WORLD_SIZE;
        let pred = |v: u8| match kind {
            BandKind::Woods => matches!(
                v,
                palette::PINE1
                    | palette::PINE2
                    | palette::PINE3
                    | palette::BIRCH_W1
                    | palette::LEAF1
            ),
            BandKind::Wheat => matches!(
                v,
                palette::WHEAT_STEM1
                    | palette::WHEAT_GOLD1
                    | palette::WHEAT_GOLD2
                    | palette::WHEAT_GOLD3
            ),
            BandKind::Farm => matches!(v, palette::PLASTER1 | palette::PLASTER2 | palette::TILE1),
        };
        let hit = |x: i32, z: i32| -> bool {
            let y = courtyard::terrain_y(x, z);
            (20..150)
                .step_by(10)
                .any(|dy| pred(world.get(voxel_engine::IVec3::new(x, y + dy, z))))
        };
        // Inner half of each band, so the shot looks toward the older hills
        // instead of off the outer edge of the map.
        for x in (min_west..band - 24).rev().step_by(8) {
            for z in (400..size - 400).step_by(14) {
                if hit(x, z) {
                    return Some((x, z, -std::f32::consts::FRAC_PI_2));
                }
            }
        }
        for x in (size - band + 24..size - band / 2).step_by(10) {
            for z in (400..size - 400).step_by(14) {
                if hit(x, z) {
                    return Some((x, z, std::f32::consts::FRAC_PI_2));
                }
            }
        }
        for z in (band / 2..band - 24).rev().step_by(10) {
            for x in (band + 200..size - band - 200).step_by(14) {
                if hit(x, z) {
                    return Some((x, z, std::f32::consts::PI));
                }
            }
        }
        for z in (size - band + 24..size - band / 2).step_by(10) {
            for x in (band + 200..size - band - 200).step_by(14) {
                if hit(x, z) {
                    return Some((x, z, 0.0));
                }
            }
        }
        None
    }

    /// Crop framing a generated site. The camera stands back along `yaw`'s
    /// reverse, on the ground, looking at `(wx, wz)`.
    fn frame_generated(
        wx: i32,
        wz: i32,
        yaw: f32,
        back: f32,
        eye: f32,
    ) -> (voxel_engine::IVec3, voxel_engine::IVec3, Vec3) {
        let span = 48;
        let size = voxel_engine::IVec3::new(span, 16, span);
        let cwx =
            ((wx as f32 + yaw.sin() * back).round() as i32).clamp(48, courtyard::WORLD_SIZE - 48);
        let cwz =
            ((wz as f32 + yaw.cos() * back).round() as i32).clamp(48, courtyard::WORLD_SIZE - 48);
        let margin = 64;
        let min_x = cwx.min(wx) - margin;
        let max_x = cwx.max(wx) + margin;
        let min_z = cwz.min(wz) - margin;
        let max_z = cwz.max(wz) + margin;
        let mut ox = (min_x / 32).clamp(0, courtyard::WORLD_CHUNKS.x - span);
        let mut oz = (min_z / 32).clamp(0, courtyard::WORLD_CHUNKS.z - span);
        if max_x >= (ox + span) * 32 {
            ox = (max_x / 32 - span + 1).clamp(0, courtyard::WORLD_CHUNKS.x - span);
        }
        if max_z >= (oz + span) * 32 {
            oz = (max_z / 32 - span + 1).clamp(0, courtyard::WORLD_CHUNKS.z - span);
        }
        let pos = Vec3::new(
            (cwx - ox * 32) as f32,
            courtyard::terrain_y(cwx, cwz) as f32 + eye,
            (cwz - oz * 32) as f32,
        );
        (voxel_engine::IVec3::new(ox, 0, oz), size, pos)
    }

    fn crop_world(
        src: &voxel_engine::World,
        origin: voxel_engine::IVec3,
        size: voxel_engine::IVec3,
    ) -> voxel_engine::World {
        let mut dst = voxel_engine::World::new(size);
        for cy in 0..size.y {
            for cz in 0..size.z {
                for cx in 0..size.x {
                    let sc = origin + voxel_engine::IVec3::new(cx, cy, cz);
                    if src.chunk_is_empty(sc) {
                        continue;
                    }
                    let base = sc * voxel_engine::CHUNK;
                    let dst_base = voxel_engine::IVec3::new(cx, cy, cz) * voxel_engine::CHUNK;
                    for ly in 0..voxel_engine::CHUNK {
                        for lz in 0..voxel_engine::CHUNK {
                            for lx in 0..voxel_engine::CHUNK {
                                let p = base + voxel_engine::IVec3::new(lx, ly, lz);
                                let v = src.get(p);
                                if v != voxel_engine::EMPTY {
                                    dst.set(dst_base + voxel_engine::IVec3::new(lx, ly, lz), v);
                                }
                            }
                        }
                    }
                }
            }
        }
        dst
    }

    /// Green, gold or sky pixels, stepped so a blank frame fails.
    fn landscape_pixels(img: &[[u8; 4]]) -> usize {
        img.iter()
            .step_by(17)
            .filter(|p| {
                let (r, g, b) = (p[0] as i32, p[1] as i32, p[2] as i32);
                (g > r + 8 && g > 50)
                    || (r > 150 && g > 120 && b < 140)
                    || (b > 90 && b > r && g > 70)
            })
            .count()
    }

    /// A fingerprint of everything the simulation decides in one tick: the tractor's pose
    /// and motion, every wheel, what is left of the world, which chunks need redrawing, and
    /// every particle. Two builds that simulate identically print identical fingerprints.
    fn tick_fingerprint(game: &MicroYard, engine: &mut Engine) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let t = &game.tractor;
        let bits = |h: &mut std::collections::hash_map::DefaultHasher, v: &[f32]| {
            for f in v {
                f.to_bits().hash(h);
            }
        };
        bits(&mut h, &t.pos.to_array());
        bits(&mut h, &t.rot.to_array());
        bits(&mut h, &t.vel.to_array());
        bits(&mut h, &t.spin.to_array());
        for i in 0..4 {
            bits(&mut h, &t.wheel_matrix(i).to_cols_array());
            t.wheel_grounded(i).hash(&mut h);
        }
        t.asleep().hash(&mut h);
        bits(&mut h, &game.player.pos.to_array());
        game.wrecked.hash(&mut h);
        engine.world.solid_count().hash(&mut h);
        engine.loose_chunks().hash(&mut h);
        let mut dirty = engine.world.take_dirty(usize::MAX);
        dirty.sort_by_key(|c| (c.x, c.y, c.z));
        for c in dirty {
            c.to_array().hash(&mut h);
        }
        for p in engine.debris.particles() {
            bits(&mut h, &p.pos.to_array());
            bits(&mut h, &p.vel.to_array());
            bits(&mut h, &p.color);
            p.life.to_bits().hash(&mut h);
        }
        h.finish()
    }

    fn print_times(name: &str, mut ms: Vec<f64>) {
        let mean = ms.iter().sum::<f64>() / ms.len() as f64;
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p95 = ms[((ms.len() as f64 * 0.95) as usize).min(ms.len() - 1)];
        eprintln!("{name}: update ms mean {mean:.3} p95 {p95:.3} max {:.3}", ms[ms.len() - 1]);
    }

    /// The simulation of both profile scenes without the GPU: per-tick update times and,
    /// with `SIM_TRACE=path`, a per-tick fingerprint file to compare two builds with.
    /// `cargo test --release -p micro_yard sim_trace -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn sim_trace() {
        let dt = 1.0 / 60.0;
        let mut trace = String::new();
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        engine.world.take_dirty(usize::MAX);
        let mut times = Vec::new();
        for tick in 0..240 {
            let start = std::time::Instant::now();
            game.update(&mut engine, dt);
            engine.step_effects(dt);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            trace += &format!("idle {tick} {:016x}\n", tick_fingerprint(&game, &mut engine));
        }
        print_times("idle", times);

        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        engine.world.take_dirty(usize::MAX);
        game.driving = true;
        let mut times = Vec::new();
        for tick in 0..360 {
            let start = std::time::Instant::now();
            game.step_tractor(&mut engine, Controls { throttle: 1.0, steer: -0.42, brake: false }, dt);
            game.update_grenades(&mut engine, dt);
            game.place_models(&mut engine);
            game.place_camera(&mut engine);
            engine.step_effects(dt);
            times.push(start.elapsed().as_secs_f64() * 1000.0);
            trace += &format!("drive {tick} {:016x}\n", tick_fingerprint(&game, &mut engine));
        }
        print_times("driving", times);
        if let Ok(path) = std::env::var("SIM_TRACE") {
            std::fs::write(path, trace).unwrap();
        }
    }

    /// Frame-time profile of the real yard: `cargo test --release -p micro_yard profile -- --ignored --nocapture`.
    /// `PROFILE_SIZE=WxH` picks the picture size (default 2560x1440, the window on a Retina screen)
    /// and `PROFILE_FRAMES=N` the number of frames per scene.
    #[test]
    #[ignore]
    fn profile_frame_times() {
        let (w, h) = std::env::var("PROFILE_SIZE")
            .ok()
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((2560, 1440));
        let frames = |default: usize| std::env::var("PROFILE_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or(default);
        let dt = 1.0 / 60.0;

        // Standing at the spawn looking over the yard, clock running.
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let Some(idle) = voxel_engine::profile(&mut engine, w, h, frames(120), |engine, _| {
            game.update(engine, dt);
            engine.step_effects(dt);
        }) else {
            eprintln!("no GPU available: skipping");
            return;
        };
        eprintln!("== idle at spawn, {w}x{h} ==\n{}", idle.summary());

        // Driving the tractor through the wheat, mowing as it goes.
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        game.driving = true;
        let mowing = voxel_engine::profile(&mut engine, w, h, frames(180), |engine, _| {
            game.step_tractor(engine, Controls { throttle: 1.0, steer: -0.42, brake: false }, dt);
            game.update_grenades(engine, dt);
            game.place_models(engine);
            game.place_camera(engine);
            engine.step_effects(dt);
        })
        .unwrap();
        eprintln!("== driving through wheat, {w}x{h} ==\n{}", mowing.summary());

        // Flying low and fast across the yard: chunks stream in ahead and are evicted
        // behind every few frames, and their shadows go into the cached shadow map.
        let mut game = MicroYard::new();
        let mut engine = Engine::new(&config());
        game.init(&mut engine);
        let speed = 420.0; // voxels per second: a chunk every four or five frames
        engine.camera.yaw = -PI * 0.75; // heading +X +Z, into the middle of the yard
        engine.camera.pitch = -0.12;
        let flying = voxel_engine::profile(&mut engine, w, h, frames(240), |engine, _| {
            let mut pos = engine.camera.pos + engine.camera.flat_forward() * speed * dt;
            let ground = courtyard::terrain_y(pos.x as i32, pos.z as i32) as f32;
            pos.y = pos.y.max(ground + 40.0) * 0.9 + (ground + 40.0) * 0.1;
            engine.camera.pos = pos;
            engine.step_effects(dt);
        })
        .unwrap();
        eprintln!("== flying across the yard at {speed} voxels/s, {w}x{h} ==\n{}", flying.summary());
    }

    #[test]
    fn the_scythe_rests_in_a_two_handed_grip_with_the_blade_low() {
        let m = scythe_hold_matrix(HoldSway::still(), 0.0);
        let p = |x, y, z| m.transform_point3(Vec3::new(x, y, z));
        let rear = p(13.5, 3.5, 21.5);
        let forward = p(13.5, 3.5, 12.0);
        let root = p(13.0, 3.5, 3.0);
        let tip = p(1.0, 3.5, 7.0);
        let butt = p(13.5, 3.5, 25.5);
        assert!(tip.x < root.x - 8.0, "blade should sweep left, tip {tip:?} root {root:?}");
        assert!(tip.y < root.y - 3.0, "blade should dip, tip {tip:?} root {root:?}");
        assert!(root.y < forward.y, "the blade hangs below the forward hand");
        assert!(forward.y < rear.y, "the forward hand is lower than the rear hand");
        assert!(rear.z > forward.z, "the rear hand stays closer to the player");
        assert!(butt.z < -16.0, "the snath butt is in the camera, {butt:?}");
    }

    #[test]
    fn hold_sway_rocks_the_scythe_around_the_hands() {
        let rest = scythe_hold_matrix(HoldSway::still(), 0.0);
        let rocked = scythe_hold_matrix(hold_sway(20, 0.0), 0.0);
        let travel = |p: Vec3| (rocked.transform_point3(p) - rest.transform_point3(p)).length();
        let hand = travel(SCYTHE_GRIP);
        let tip = travel(Vec3::new(1.0, 3.5, 7.0));
        assert!(tip > hand * 1.6, "blade {tip} should out-travel the grip {hand}");
        assert!(tip > 0.5, "the hold should be visible, blade moved {tip}");
    }

    #[test]
    fn the_rifle_is_shouldered_with_the_muzzle_forward() {
        let m = rifle_hold_matrix(HoldSway::still());
        let grip = m.transform_point3(RIFLE_GRIP);
        let muzzle = m.transform_point3(Vec3::new(1.5, 2.5, 0.5));
        let stock = m.transform_point3(Vec3::new(1.5, 1.6, 9.6));
        assert!(muzzle.z < grip.z - 10.0, "muzzle {muzzle:?} grip {grip:?}");
        assert!(stock.z > grip.z, "stock should sit back toward the shoulder");
        assert!(muzzle.y > grip.y, "the barrel should rise toward the crosshair");
        assert!(grip.x > 4.0 && grip.y < -4.0, "the grip sits in the lower right, {grip:?}");
    }

    #[test]
    fn third_person_arms_follow_the_fists() {
        let feet = Vec3::ZERO;
        let yaw = 0.2;
        let on_axis = |bone: Mat4, voxels: i32, point: Vec3| {
            let root = bone.transform_point3(Vec3::new(1.0, 1.0, 0.0));
            let end = bone.transform_point3(Vec3::new(1.0, 1.0, voxels as f32));
            let seg = end - root;
            let t = (point - root).dot(seg) / seg.length_squared().max(1e-6);
            let closest = root + seg * t.clamp(0.0, 1.0);
            (closest.distance(point), t)
        };
        let mut rest_left = Vec3::ZERO;
        let mut aimed_left = Vec3::ZERO;
        for (label, pitch, sway) in [
            ("rest", 0.0, HoldSway::still()),
            ("aim", 0.7, HoldSway::still()),
            ("sway", 0.0, hold_sway(42, 90.0)),
        ] {
            for (tool_name, kind, tool) in [
                ("scythe", Tool::Scythe, third_person_scythe(feet, yaw, pitch, sway)),
                ("rifle", Tool::Rifle, third_person_rifle(feet, yaw, pitch, sway)),
            ] {
                let (right, left) = fist_matrices(tool, kind, 42, 0.0);
                for (is_right, hand) in [(true, right), (false, left)] {
                    let shoulder = shoulder_world(feet, yaw, is_right);
                    let wrist = fist_cuff(hand);
                    let (u_len, f_len) = bone_lengths(shoulder.distance(wrist));
                    let elbow = solve_elbow(shoulder, wrist, elbow_pole(yaw, is_right), u_len, f_len);
                    let (u0, u1) = sink_joint(shoulder, elbow, 2.0, 3.6);
                    let (f0, f1) = sink_joint(elbow, wrist, 3.6, 5.5);
                    let upper = limb_matrix(u0, u1, UPPER_ARM_VOXELS);
                    let fore = limb_matrix(f0, f1, FOREARM_VOXELS);
                    let (gap, t) = on_axis(fore, FOREARM_VOXELS, wrist);
                    assert!(
                        gap < 0.2 && t > 0.65,
                        "{label} {tool_name} forearm misses the cuff by {gap}, t {t}"
                    );
                    let (shoulder_gap, _) = on_axis(upper, UPPER_ARM_VOXELS, shoulder);
                    assert!(shoulder_gap < 0.2, "{label} {tool_name} upper arm left the shoulder");
                    let (elbow_gap, _) = on_axis(fore, FOREARM_VOXELS, elbow);
                    assert!(elbow_gap < 0.2, "{label} {tool_name} forearm left the elbow");
                    assert!(wrist.is_finite() && elbow.is_finite());
                    if !is_right && tool_name == "scythe" && label == "rest" {
                        rest_left = wrist;
                    }
                    if !is_right && tool_name == "scythe" && label == "aim" {
                        aimed_left = wrist;
                    }
                }
            }
        }
        assert!(
            rest_left.distance(aimed_left) > 1.0,
            "aim pitch should move the forward fist, rest {rest_left:?} aim {aimed_left:?}"
        );
    }

    #[test]
    fn the_elbow_eases_out_and_follows_a_unit_pole() {
        let reach = (UPPER_ARM_VOXELS + FOREARM_VOXELS) as f32 * PERSON_SCALE;
        let off_line = |dist: f32, pole: Vec3| {
            let (upper, fore) = bone_lengths(dist);
            let elbow = solve_elbow(Vec3::ZERO, Vec3::new(0.0, 0.0, -dist), pole, upper, fore);
            Vec3::new(elbow.x, elbow.y, 0.0).length()
        };
        let height = |dist: f32| {
            let (upper, fore) = bone_lengths(dist);
            let along = (upper * upper + dist * dist - fore * fore) / (2.0 * dist);
            (upper * upper - along * along).max(0.0).sqrt()
        };
        // The pole is longer than 1. The elbow still sits one law-of-cosines height off the line.
        let pole = Vec3::new(0.35, -0.85, -1.25);
        for dist in [20.0, 35.0, reach - 1.0, reach, reach + 4.0] {
            let off = off_line(dist, pole);
            assert!((off - height(dist)).abs() < 0.05, "dist {dist}: offset {off} height {}", height(dist));
            assert!((off - off_line(dist, pole.normalize())).abs() < 0.02, "pole length moved the elbow");
        }
        // A pole parallel to the arm uses the fallback axis, still at unit length.
        let parallel = Vec3::new(0.0, 0.0, -4.0);
        let dist = 30.0;
        assert!((off_line(dist, parallel) - height(dist)).abs() < 0.05, "fallback bend was not a unit");
        // Across full reach the elbow slides onto the line. The old step was several body voxels.
        let mut prev = off_line(reach - 8.0, pole);
        let mut dist = reach - 8.0;
        while dist < reach + 4.0 {
            dist += 0.25;
            let off = off_line(dist, pole);
            assert!((off - prev).abs() < 1.0, "elbow jumped from {prev} to {off} at dist {dist}");
            prev = off;
        }
        assert!(off_line(reach, pole) < 0.05, "a fully reached arm should be straight");
    }

    #[test]
    fn a_grip_hand_has_a_hole_for_the_shaft_and_a_thumb() {
        use voxel_engine::{IVec3, EMPTY};
        let right = models::grip_hand(false);
        let left = models::grip_hand(true);
        assert_eq!(right.get(IVec3::new(3, 3, 2)), EMPTY, "the shaft hole is filled");
        assert_ne!(right.get(IVec3::new(3, 5, 2)), EMPTY, "no fingers over the shaft");
        assert_ne!(right.get(IVec3::new(0, 3, 3)), EMPTY, "right thumb missing");
        assert_eq!(right.get(IVec3::new(6, 3, 3)), EMPTY, "right hand has a left thumb");
        assert_ne!(left.get(IVec3::new(6, 3, 3)), EMPTY, "left thumb missing");
        assert_ne!(right.get(IVec3::new(1, 3, 5)), EMPTY, "no sleeve at the wrist");
    }

    /// Pictures of the corrected grip. A small meadow, not the yard generator.
    #[test]
    fn weapon_hold_pictures() {
        use voxel_engine::IVec3;

        let mut engine = meadow();
        engine.set_time_of_day(10.8);
        engine.fog_start = 500.0;
        engine.haze = 0.0;
        engine.ambient = 0.55;
        engine.show_fps = false;
        engine.camera.near = 2.0;
        engine.camera.far = 500.0;
        engine.crosshair = true;
        for z in (36..58).step_by(3) {
            for x in (48..80).step_by(3) {
                for y in 5..15 {
                    let v = if y > 11 { palette::WHEAT_GOLD1 } else { palette::WHEAT_STEM1 };
                    engine.world.set(IVec3::new(x, y, z), v);
                }
            }
        }

        let mut game = MicroYard::new();
        let person = engine.add_model(&models::person());
        let gun = engine.add_model(&models::gun());
        let scythe = engine.add_model(&models::scythe());
        let right_hand = engine.add_model(&models::grip_hand(false));
        let left_hand = engine.add_model(&models::grip_hand(true));
        let right_upper = engine.add_model(&models::arm_bone(UPPER_ARM_VOXELS));
        let right_fore = engine.add_model(&models::arm_bone(FOREARM_VOXELS));
        let left_upper = engine.add_model(&models::arm_bone(UPPER_ARM_VOXELS));
        let left_fore = engine.add_model(&models::arm_bone(FOREARM_VOXELS));
        let tractor = engine.add_model(&models::tractor());
        let rear_w = models::wheel(true);
        let front_w = models::wheel(false);
        let mut wheels = [tractor; 4];
        let mut wheel_half_grids = [Vec3::ZERO; 4];
        for (i, &(_, rear, _)) in models::WHEELS.iter().enumerate() {
            let grid = if rear { &rear_w } else { &front_w };
            wheels[i] = engine.add_model(grid);
            wheel_half_grids[i] = grid.size.as_vec3() * 0.5;
        }
        game.parts = Some(Parts {
            person,
            gun,
            scythe,
            right_hand,
            left_hand,
            right_upper,
            right_fore,
            left_upper,
            left_fore,
            tractor,
            wheels,
            wheel_half_grids,
        });
        game.player.pos = Vec3::new(64.0, 57.0, 78.0);
        game.tick = 18;
        game.first_person = true;
        game.tool = Tool::Scythe;

        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        let save = |engine: &Engine, name: &str| {
            let Some(img) = voxel_engine::snapshot(engine, 1280, 720) else {
                eprintln!("no GPU; skipped {name}");
                return;
            };
            voxel_engine::save_bmp(&dir.join(format!("{name}.bmp")), 1280, 720, &img).unwrap();
        };

        engine.camera.yaw = 0.0;
        engine.camera.pitch = -0.48;
        game.place_models(&mut engine);
        game.place_camera(&mut engine);
        save(&engine, "hold-scythe-fp");
        game.tick = 42;
        game.place_models(&mut engine);
        save(&engine, "hold-scythe-fp-sway");

        game.tick = 18;
        game.tool = Tool::Rifle;
        engine.camera.pitch = -0.2;
        game.place_models(&mut engine);
        game.place_camera(&mut engine);
        save(&engine, "hold-rifle-fp");

        // The body faces the camera yaw, so aim the character first, place the
        // grip, then move the camera around to the front without placing again.
        let aim = |engine: &mut Engine, from: Vec3, at: Vec3| {
            let look = at - from;
            engine.camera.pos = from;
            engine.camera.yaw = (-look.x).atan2(-look.z);
            engine.camera.pitch = look.y.atan2(Vec3::new(look.x, 0.0, look.z).length());
        };
        let feet = Vec3::new(64.0, 5.0, 78.0);
        game.first_person = false;
        game.tool = Tool::Scythe;
        engine.camera.yaw = 0.2;
        engine.camera.pitch = -0.15;
        game.place_models(&mut engine);
        aim(&mut engine, feet + Vec3::new(22.0, 44.0, -102.0), feet + Vec3::new(2.0, 50.0, -32.0));
        save(&engine, "hold-scythe-tp");

        game.tool = Tool::Rifle;
        engine.camera.yaw = 0.2;
        engine.camera.pitch = -0.08;
        game.place_models(&mut engine);
        aim(&mut engine, feet + Vec3::new(18.0, 40.0, -108.0), feet + Vec3::new(4.0, 58.0, -36.0));
        save(&engine, "hold-rifle-tp");
    }
}
