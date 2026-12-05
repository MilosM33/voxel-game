//! Smallest useful program: a flat field you can fly over and blast holes in.
//!
//! Click to grab the mouse. WASD to fly, Space/Shift up and down,
//! left button blasts a crater, right button builds a blob. Escape lets go.

use voxel_engine::{raycast, run, Config, Engine, Game, IVec3, KeyCode, MouseButton, Vec3};

struct Flat;

impl Game for Flat {
    fn init(&mut self, engine: &mut Engine) {
        engine.palette.set(1, [80, 170, 70], 1); // grass
        engine.palette.set(2, [130, 95, 60], 1); // earth
        engine.palette.set(3, [230, 200, 80], 1); // built
        let size = engine.world.size();
        for z in 0..size.z {
            for x in 0..size.x {
                for y in 0..8 {
                    engine.world.set(IVec3::new(x, y, z), if y == 7 { 1 } else { 2 });
                }
            }
        }
        engine.camera.pos = Vec3::new(32.0, 16.0, 60.0);
        engine.camera.pitch = -0.4;
    }

    fn update(&mut self, engine: &mut Engine, dt: f32) {
        let input = &engine.input;
        let look = input.mouse_delta() * 0.0025;
        engine.camera.look(-look.x, -look.y);

        let cam = engine.camera;
        let mut fly = Vec3::ZERO;
        for (key, dir) in [
            (KeyCode::KeyW, cam.forward()),
            (KeyCode::KeyS, -cam.forward()),
            (KeyCode::KeyD, cam.right()),
            (KeyCode::KeyA, -cam.right()),
            (KeyCode::Space, Vec3::Y),
            (KeyCode::ShiftLeft, -Vec3::Y),
        ] {
            if input.key_down(key) {
                fly += dir;
            }
        }
        engine.camera.pos += fly.normalize_or_zero() * 15.0 * dt;

        let blast = input.mouse_pressed(MouseButton::Left);
        let build = input.mouse_pressed(MouseButton::Right);
        if blast || build {
            if let Some(hit) = raycast(&engine.world, cam.pos, cam.forward(), 100.0) {
                let centre = hit.voxel.as_vec3() + 0.5;
                if blast {
                    let removed = engine.world.carve_sphere(centre, 3.0, 1, &engine.palette);
                    engine.debris.burst(&removed, centre, 9.0, &engine.palette);
                } else {
                    engine.world.fill_sphere(centre, 2.0, 3);
                }
            }
        }
    }
}

fn main() {
    let config = Config {
        title: "Flat — click to grab the mouse".into(),
        world_chunks: IVec3::new(4, 2, 4),
        ..Config::default()
    };
    run(config, Flat);
}
