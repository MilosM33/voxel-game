//! Crystal Dig: dig and blast your way to the crystals buried in a floating island
//! before the clock runs out.
//!
//! Click to grab the mouse. WASD move, Space jump, hold left button to dig,
//! right button or E throws a bomb, R starts a new island, Escape lets go of the mouse.

mod island;

use island::{CRYSTAL, CRYSTALS, PLAYER_HALF};
use voxel_engine::{
    raycast, run, step_body, Body, Config, Engine, Game, IVec3, KeyCode, ModelId, MouseButton,
    Transform, Vec3, Voxel, VoxelGrid, World,
};

const BOMBS: u32 = 10;
const TIME_LIMIT: f32 = 180.0;
const GRAVITY: f32 = -25.0;
const WALK_SPEED: f32 = 6.0;
const JUMP_SPEED: f32 = 9.0;
/// What bare hands can break: grass, earth and crystal, but not rock.
const DIG_POWER: u8 = 1;
/// How far from the character's head a voxel can be dug.
const DIG_REACH: f32 = 5.0;
/// Seconds between voxels while the dig button is held.
const DIG_INTERVAL: f32 = 0.12;
const BOMB_FUSE: f32 = 2.0;
const BOMB_RADIUS: f32 = 3.5;
/// Enough to break rock.
const BOMB_POWER: u8 = 3;
const BOMB_THROW_SPEED: f32 = 14.0;
const BOMB_HALF: f32 = 0.25;
const CAMERA_DISTANCE: f32 = 7.0;
/// How far above the character's head the camera looks, when there is room.
const CAMERA_RISE: f32 = 1.2;
const MOUSE_SENSITIVITY: f32 = 0.0025;
/// Falling below this height puts the player back at the start.
const FALL_LIMIT: f32 = -20.0;
/// Real seconds for a full 24-hour day (~10 minutes).
const DAY_LENGTH: f32 = 600.0;
/// Hours per second moved while `[` or `]` is held.
const CLOCK_SPEED: f32 = 4.0;

// Palette entries for things that are not terrain.
const SKIN: Voxel = 7;
const SHIRT: Voxel = 8;
const TROUSERS: Voxel = 9;
const HAIR: Voxel = 10;
const BOMB_SHELL: Voxel = 11;
const BOMB_FUSE_TIP: Voxel = 12;

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Playing,
    Won,
    Lost,
}

struct Bomb {
    body: Body,
    model: ModelId,
    fuse: f32,
}

struct CrystalDig {
    seed: u32,
    state: State,
    spawn: Vec3,
    player: Body,
    /// Direction the character faces, as a yaw angle.
    facing: f32,
    player_model: Option<ModelId>,
    bomb_shape: VoxelGrid,
    bombs: Vec<Bomb>,
    bombs_left: u32,
    crystals: usize,
    time_left: f32,
    dig_cooldown: f32,
    shown_title: String,
}

fn config() -> Config {
    Config {
        title: "Crystal Dig — click to grab the mouse".into(),
        world_chunks: IVec3::new(3, 2, 3),
        debris_cap: 3000,
    }
}

/// A small blocky person, 6 wide, 9 tall, 4 deep, facing -Z.
fn player_shape() -> VoxelGrid {
    let mut grid = VoxelGrid::new(IVec3::new(6, 9, 4));
    let mut fill = |x: std::ops::Range<i32>, y: std::ops::Range<i32>, z: std::ops::Range<i32>, v: Voxel| {
        for yy in y {
            for zz in z.clone() {
                for xx in x.clone() {
                    grid.set(IVec3::new(xx, yy, zz), v);
                }
            }
        }
    };
    fill(1..3, 0..3, 1..3, TROUSERS); // legs
    fill(3..5, 0..3, 1..3, TROUSERS);
    fill(1..5, 3..6, 1..3, SHIRT); // body
    fill(0..1, 3..6, 1..3, SKIN); // arms
    fill(5..6, 3..6, 1..3, SKIN);
    fill(1..5, 6..8, 0..4, SKIN); // head
    fill(1..5, 8..9, 0..4, HAIR);
    fill(1..5, 6..8, 3..4, HAIR); // back of the head
    fill(2..4, 7..8, 0..1, TROUSERS); // eyes
    grid
}

fn bomb_shape() -> VoxelGrid {
    let mut grid = VoxelGrid::new(IVec3::new(2, 3, 2));
    for i in 0..8 {
        grid.set(IVec3::new(i & 1, (i >> 1) & 1, i >> 2), BOMB_SHELL);
    }
    grid.set(IVec3::new(0, 2, 0), BOMB_FUSE_TIP);
    grid
}

impl CrystalDig {
    fn new(seed: u32) -> Self {
        Self {
            seed,
            state: State::Playing,
            spawn: Vec3::ZERO,
            player: Body::new(Vec3::ZERO, PLAYER_HALF),
            facing: 0.0,
            player_model: None,
            bomb_shape: bomb_shape(),
            bombs: Vec::new(),
            bombs_left: BOMBS,
            crystals: 0,
            time_left: TIME_LIMIT,
            dig_cooldown: 0.0,
            shown_title: String::new(),
        }
    }

    /// Throws away the current island and starts over on a new one.
    fn restart(&mut self, engine: &mut Engine) {
        for bomb in self.bombs.drain(..) {
            engine.remove_model(bomb.model);
        }
        let mut world = World::new(engine.world.size_chunks());
        self.spawn = island::generate(&mut world, self.seed);
        engine.replace_world(world);
        self.seed += 1;
        self.player = Body::new(self.spawn, PLAYER_HALF);
        self.state = State::Playing;
        self.bombs_left = BOMBS;
        self.crystals = 0;
        self.time_left = TIME_LIMIT;
        self.dig_cooldown = 0.0;
    }

    fn title(&self) -> String {
        match self.state {
            State::Won => "You win! Press R".into(),
            State::Lost => "Time's up! Press R".into(),
            State::Playing => {
                let seconds = self.time_left.max(0.0).ceil() as u32;
                format!(
                    "Crystal Dig — crystals {}/{} — bombs {} — {}:{:02}",
                    self.crystals,
                    CRYSTALS,
                    self.bombs_left,
                    seconds / 60,
                    seconds % 60
                )
            }
        }
    }

    /// Counts crystals among freshly removed voxels and checks for the win.
    fn collect(&mut self, removed: &[(IVec3, Voxel)]) {
        self.crystals += removed.iter().filter(|&&(_, v)| v == CRYSTAL).count();
        if self.crystals >= CRYSTALS && self.state == State::Playing {
            self.state = State::Won;
        }
    }

    /// Digs one voxel by hand. Returns whether anything came loose.
    fn dig(&mut self, engine: &mut Engine, voxel: IVec3) -> bool {
        if self.state != State::Playing {
            return false;
        }
        let Some(old) = engine.world.dig(voxel, DIG_POWER, &engine.palette) else {
            return false;
        };
        let removed = [(voxel, old)];
        engine.debris.burst(&removed, self.player.pos, 4.0, &engine.palette);
        self.collect(&removed);
        true
    }

    fn throw_bomb(&mut self, engine: &mut Engine) {
        if self.state != State::Playing || self.bombs_left == 0 {
            return;
        }
        self.bombs_left -= 1;
        let aim = engine.camera.forward();
        let mut body = Body::new(self.player.pos + Vec3::Y * 0.5, Vec3::splat(BOMB_HALF));
        body.vel = aim * BOMB_THROW_SPEED + Vec3::Y * 3.0;
        let model = engine.add_model(&self.bomb_shape);
        self.bombs.push(Bomb { body, model, fuse: BOMB_FUSE });
    }

    fn explode(&mut self, engine: &mut Engine, centre: Vec3) {
        let removed = engine.world.carve_sphere(centre, BOMB_RADIUS, BOMB_POWER, &engine.palette);
        engine.debris.burst(&removed, centre, 10.0, &engine.palette);
        self.collect(&removed);
    }

    fn update_bombs(&mut self, engine: &mut Engine, dt: f32) {
        let mut exploded = Vec::new();
        self.bombs.retain_mut(|bomb| {
            step_body(&engine.world, &mut bomb.body, GRAVITY, dt);
            if bomb.body.on_ground {
                // Roll to a stop instead of sliding forever.
                bomb.body.vel.x *= 0.8;
                bomb.body.vel.z *= 0.8;
            }
            bomb.fuse -= dt;
            if bomb.fuse <= 0.0 {
                engine.remove_model(bomb.model);
                exploded.push(bomb.body.pos);
                return false;
            }
            // Swell faster and faster as the fuse burns down.
            let pulse = 1.0 + 0.25 * ((BOMB_FUSE - bomb.fuse).powi(2) * 12.0).sin().abs();
            engine.set_model_transform(
                bomb.model,
                Transform { pos: bomb.body.pos - Vec3::Y * BOMB_HALF, yaw: 0.0, scale: BOMB_HALF * pulse },
            );
            true
        });
        for centre in exploded {
            self.explode(engine, centre);
        }
    }

    fn update_player(&mut self, engine: &mut Engine, dt: f32) {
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
        if walk != Vec3::ZERO {
            self.facing = (-walk.x).atan2(-walk.z);
        }
        if self.player.on_ground && engine.input.key_down(KeyCode::Space) {
            self.player.vel.y = JUMP_SPEED;
        }
        step_body(&engine.world, &mut self.player, GRAVITY, dt);
        if self.player.pos.y < FALL_LIMIT {
            self.player = Body::new(self.spawn, PLAYER_HALF);
        }
    }

    /// Where the character's eyes are; always inside its own collision box, so never in terrain.
    fn head(&self) -> Vec3 {
        self.player.pos + Vec3::Y * 0.6
    }

    /// The point the camera circles: above the head so the crosshair is not hidden behind
    /// the character, but lowered under a ceiling so the camera never ends up inside it.
    fn camera_target(&self, world: &World) -> Vec3 {
        let head = self.head();
        let rise = match raycast(world, head, Vec3::Y, CAMERA_RISE) {
            Some(hit) => (hit.distance - 0.3).max(0.0),
            None => CAMERA_RISE,
        };
        head + Vec3::Y * rise
    }

    /// The voxel the character can dig right now: the first one between its head and
    /// whatever the crosshair points at, within reach.
    fn aimed_voxel(&self, engine: &Engine) -> Option<IVec3> {
        let cam = engine.camera;
        let seen = raycast(&engine.world, cam.pos, cam.forward(), CAMERA_DISTANCE + DIG_REACH * 2.0)?;
        let head = self.head();
        let towards = seen.voxel.as_vec3() + 0.5 - head;
        raycast(&engine.world, head, towards, DIG_REACH).map(|hit| hit.voxel)
    }
}

impl Game for CrystalDig {
    fn init(&mut self, engine: &mut Engine) {
        island::setup_palette(&mut engine.palette);
        engine.palette.set(SKIN, [236, 190, 150], 1);
        engine.palette.set(SHIRT, [214, 72, 56], 1);
        engine.palette.set(TROUSERS, [44, 62, 120], 1);
        engine.palette.set(HAIR, [72, 46, 30], 1);
        engine.palette.set(BOMB_SHELL, [34, 34, 40], 1);
        engine.palette.set(BOMB_FUSE_TIP, [246, 150, 40], 1);
        engine.gravity = GRAVITY;
        engine.set_time_of_day(9.5);
        engine.day_length = DAY_LENGTH;
        engine.haze = 0.0025;
        engine.haze_range = 30.0;
        engine.camera.far = 220.0;
        engine.camera.pitch = -0.35;
        self.player_model = Some(engine.add_model(&player_shape()));
        self.restart(engine);
    }

    fn update(&mut self, engine: &mut Engine, dt: f32) {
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
        let look = engine.input.mouse_delta() * MOUSE_SENSITIVITY;
        engine.camera.look(-look.x, -look.y);

        self.update_player(engine, dt);
        self.update_bombs(engine, dt);

        if self.state == State::Playing {
            self.time_left -= dt;
            if self.time_left <= 0.0 {
                self.state = State::Lost;
            }
            self.dig_cooldown -= dt;
            if engine.input.mouse_down(MouseButton::Left) && self.dig_cooldown <= 0.0 {
                self.dig_cooldown = DIG_INTERVAL;
                if let Some(voxel) = self.aimed_voxel(engine) {
                    self.dig(engine, voxel);
                }
            }
            if engine.input.mouse_pressed(MouseButton::Right) || engine.input.key_pressed(KeyCode::KeyE) {
                self.throw_bomb(engine);
            }
        }

        if let Some(model) = self.player_model {
            let feet = self.player.pos - Vec3::Y * PLAYER_HALF.y;
            let scale = PLAYER_HALF.y * 2.0 / 9.0;
            engine.set_model_transform(model, Transform { pos: feet, yaw: self.facing, scale });
        }
        let target = self.camera_target(&engine.world);
        engine.camera.follow(&engine.world, target, CAMERA_DISTANCE);

        let title = self.title();
        if title != self.shown_title {
            engine.set_title(&title);
            self.shown_title = title;
        }
    }
}

fn main() {
    run(config(), CrystalDig::new(1));
}

#[cfg(test)]
mod tests {
    use super::*;
    use island::{CRYSTAL, CRYSTALS, ROCK};
    use voxel_engine::TICK;

    fn game() -> (CrystalDig, Engine) {
        let mut engine = Engine::new(&config());
        let mut game = CrystalDig::new(1);
        game.init(&mut engine);
        (game, engine)
    }

    fn find(engine: &Engine, voxel: u8) -> Vec<IVec3> {
        let s = engine.world.size();
        let mut found = Vec::new();
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    let p = IVec3::new(x, y, z);
                    if engine.world.get(p) == voxel {
                        found.push(p);
                    }
                }
            }
        }
        found
    }

    fn run(game: &mut CrystalDig, engine: &mut Engine, ticks: usize) {
        for _ in 0..ticks {
            game.update(engine, TICK);
            engine.step_effects(TICK);
        }
    }

    #[test]
    fn starts_with_full_kit() {
        let (g, e) = game();
        assert_eq!((g.bombs_left, g.crystals, g.state), (BOMBS, 0, State::Playing));
        assert_eq!(find(&e, CRYSTAL).len(), CRYSTALS);
    }

    #[test]
    fn player_stays_on_the_island() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 120);
        assert!(g.player.on_ground);
        assert!(g.player.pos.distance(g.spawn) < 0.5);
    }

    #[test]
    fn thrown_bomb_explodes_after_its_fuse_and_leaves_a_crater() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 30);
        e.camera.pitch = -0.9;
        let solid_before = find(&e, island::GRASS).len() + find(&e, island::DIRT).len();
        g.throw_bomb(&mut e);
        assert_eq!((g.bombs_left, g.bombs.len()), (BOMBS - 1, 1));
        run(&mut g, &mut e, 110);
        assert_eq!(g.bombs.len(), 1, "exploded before the fuse ran out");
        run(&mut g, &mut e, 15);
        assert!(g.bombs.is_empty());
        let solid_after = find(&e, island::GRASS).len() + find(&e, island::DIRT).len();
        assert!(solid_after < solid_before);
        assert!(!e.debris.is_empty());
    }

    #[test]
    fn no_bombs_left_means_no_throw() {
        let (mut g, mut e) = game();
        g.bombs_left = 0;
        g.throw_bomb(&mut e);
        assert!(g.bombs.is_empty());
    }

    #[test]
    fn blast_collects_a_crystal() {
        let (mut g, mut e) = game();
        let crystal = find(&e, CRYSTAL)[0];
        g.explode(&mut e, crystal.as_vec3() + 0.5);
        assert_eq!(g.crystals, 1);
        assert_eq!(find(&e, CRYSTAL).len(), CRYSTALS - 1);
    }

    #[test]
    fn digging_takes_crystals_but_not_rock() {
        let (mut g, mut e) = game();
        let rock = find(&e, ROCK)[0];
        assert!(!g.dig(&mut e, rock));
        assert_eq!(e.world.get(rock), ROCK);
        let crystal = find(&e, CRYSTAL)[0];
        assert!(g.dig(&mut e, crystal));
        assert_eq!(g.crystals, 1);
    }

    #[test]
    fn collecting_the_last_crystal_wins() {
        let (mut g, mut e) = game();
        g.crystals = CRYSTALS - 1;
        let crystal = find(&e, CRYSTAL)[0];
        g.dig(&mut e, crystal);
        assert_eq!(g.state, State::Won);
    }

    #[test]
    fn running_out_of_time_loses_and_stops_play() {
        let (mut g, mut e) = game();
        g.time_left = TICK * 0.5;
        run(&mut g, &mut e, 2);
        assert_eq!(g.state, State::Lost);
        g.throw_bomb(&mut e);
        assert_eq!(g.bombs_left, BOMBS);
        let crystal = find(&e, CRYSTAL)[0];
        assert!(!g.dig(&mut e, crystal));
    }

    #[test]
    fn falling_off_respawns() {
        let (mut g, mut e) = game();
        g.player.pos = Vec3::new(-50.0, -30.0, -50.0);
        run(&mut g, &mut e, 1);
        assert!(g.player.pos.distance(g.spawn) < 1.0);
    }

    #[test]
    fn restart_gives_a_fresh_island() {
        let (mut g, mut e) = game();
        let crystal = find(&e, CRYSTAL)[0];
        g.dig(&mut e, crystal);
        g.throw_bomb(&mut e);
        g.time_left = 1.0;
        g.restart(&mut e);
        assert_eq!((g.bombs_left, g.crystals, g.state), (BOMBS, 0, State::Playing));
        assert_eq!(g.time_left, TIME_LIMIT);
        assert!(g.bombs.is_empty());
        assert_eq!(find(&e, CRYSTAL).len(), CRYSTALS);
    }

    #[test]
    fn title_shows_progress() {
        let (mut g, _) = game();
        g.crystals = 3;
        g.bombs_left = 7;
        g.time_left = 160.2;
        assert_eq!(g.title(), "Crystal Dig — crystals 3/12 — bombs 7 — 2:41");
        g.state = State::Won;
        assert_eq!(g.title(), "You win! Press R");
        g.state = State::Lost;
        assert_eq!(g.title(), "Time's up! Press R");
    }

    /// Not a rule check: saves pictures of the game for a person to look at.
    #[test]
    fn pictures_of_the_game_can_be_taken() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 30);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/render-tests");
        let shot = |e: &Engine, name: &str| {
            let Some(pixels) = voxel_engine::snapshot(e, 1280, 720) else {
                eprintln!("no GPU available: skipping {name}");
                return;
            };
            assert!(pixels.iter().any(|p| p[1] > p[0] && p[1] > p[2]), "no grass in {name}");
            voxel_engine::save_bmp(&dir.join(name), 1280, 720, &pixels).unwrap();
        };
        shot(&e, "game-start.bmp");

        // A bomb at the player's feet, caught mid-blast.
        e.camera.pitch = -0.6;
        let at = g.player.pos + e.camera.flat_forward() * 4.0 - Vec3::Y;
        g.explode(&mut e, at);
        run(&mut g, &mut e, 12);
        e.debris.update(&e.world, GRAVITY, 0.2);
        shot(&e, "game-blast.bmp");

        // The whole island from far away.
        e.camera.pos = g.spawn + Vec3::new(70.0, 25.0, 70.0);
        e.camera.yaw = std::f32::consts::FRAC_PI_4;
        e.camera.pitch = -0.45;
        e.crosshair = false;
        shot(&e, "game-island.bmp");
    }

    /// A stone slab leaving a two-voxel-high crawl space over the player.
    fn low_ceiling(g: &CrystalDig, e: &mut Engine) {
        let feet = (g.player.pos - Vec3::Y * PLAYER_HALF.y).floor().as_ivec3();
        for z in -6..=6 {
            for x in -6..=6 {
                for y in 2..4 {
                    e.world.set(feet + IVec3::new(x, y, z), ROCK);
                }
            }
        }
    }

    #[test]
    fn camera_stays_out_of_terrain_under_a_low_ceiling() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 30);
        low_ceiling(&g, &mut e);
        run(&mut g, &mut e, 2);
        assert!(!e.world.is_solid(e.camera.pos.floor().as_ivec3()), "camera is inside terrain");
    }

    #[test]
    fn digging_under_a_low_ceiling_takes_what_is_aimed_at() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 30);
        low_ceiling(&g, &mut e);
        e.camera.pitch = -0.9;
        run(&mut g, &mut e, 2);
        let aimed = g.aimed_voxel(&e).expect("nothing in reach");
        assert!((aimed.y as f32) < g.player.pos.y, "aimed at the ceiling: {aimed}");
        assert_ne!(e.world.get(aimed), ROCK);
    }

    #[test]
    fn ground_ahead_is_in_reach_at_the_starting_view() {
        let (mut g, mut e) = game();
        run(&mut g, &mut e, 30);
        assert!(g.aimed_voxel(&e).is_some());
    }

    #[test]
    fn restart_redraws_the_whole_island_at_once() {
        let (mut g, mut e) = game();
        g.restart(&mut e);
        assert!(e.full_remesh_requested());
    }
}
