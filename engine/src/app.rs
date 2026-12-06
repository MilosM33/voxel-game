//! The window and main loop: feeds input to the engine, runs the game at a
//! fixed 60 updates a second, and draws every frame.

use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use crate::engine::{ticks_for_frame, Config, Engine, FpsMeter, Game, TICK};
use crate::renderer::Renderer;

/// Edited chunks rebuilt per frame while the game runs.
pub(crate) const REMESH_PER_FRAME: usize = 8;
/// Newly entered chunks built per frame as the camera moves.
pub(crate) const STREAM_PER_FRAME: usize = 64;
/// Horizontal reach of resident terrain meshes, in chunks. Past this the world
/// streams in, so a large map is not fully meshed at launch.
pub(crate) const MESH_LOAD_CHUNKS: i32 = 36;
/// A chunk already on the GPU is kept a little farther than the load radius,
/// so walking along the border does not rebuild it every frame.
pub(crate) const MESH_EVICT_CHUNKS: i32 = 44;
/// Low-detail tiles of distant terrain rebuilt per frame after the land in them changed
/// (a crop grew, a blast landed) while they were on screen.
pub(crate) const FAR_REBUILD_PER_FRAME: usize = 2;
/// Far tiles built in the frame a world appears. The open yard (224 chunks on a side)
/// is a few thousand of them and still appears at once; a larger map builds this
/// neighbourhood and streams the rest.
pub(crate) const FAR_SYNC_TILES: usize = 4096;
/// Far tiles brought in per frame after that, nearest to the camera first.
pub(crate) const FAR_STREAM_PER_FRAME: usize = 8;
/// Resident far tiles never grow past this, however far the camera can see.
pub(crate) const FAR_TILE_CAP: usize = 16_384;
/// Extra chunks a far tile may sit past the horizon before it is dropped, so walking
/// the border does not rebuild it on every step.
pub(crate) const FAR_EVICT_MARGIN: i32 = 16;
/// Past this many chunks from the camera a low-detail tile is drawn at its coarser
/// level: its cells are then only a few pixels wide.
pub(crate) const FAR_COARSE_CHUNKS: i32 = 72;

/// Everything that exists only while there is a window.
struct Screen {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    renderer: Renderer,
}

impl Screen {
    fn new(event_loop: &ActiveEventLoop, title: &str) -> Result<Self, String> {
        let attributes = Window::default_attributes()
            .with_title(title)
            .with_inner_size(LogicalSize::new(1280.0, 720.0));
        let window = Arc::new(event_loop.create_window(attributes).map_err(|e| e.to_string())?);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle(
            Box::new(event_loop.owned_display_handle()),
        ));
        let surface = instance.create_surface(window.clone()).map_err(|e| e.to_string())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .map_err(|e| format!("no suitable graphics adapter: {e}"))?;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&crate::renderer::device_descriptor(&adapter)))
                .map_err(|e| e.to_string())?;

        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("the graphics adapter cannot draw to this window")?;
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        let mut renderer = Renderer::new(device, queue, config.format);
        renderer.resize(config.width, config.height);
        Ok(Self { window, surface, config, renderer })
    }

    fn resize(&mut self, width: u32, height: u32) {
        // A minimised window reports zero size; keep the old surface until it comes back.
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(self.renderer.device(), &self.config);
        self.renderer.resize(width, height);
    }

    fn draw(&mut self, engine: &mut Engine) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        // A replaced world meshes the neighbourhood now. Later frames only refresh
        // edits and the ring of chunks the camera has walked into.
        self.renderer.prepare(engine);

        use wgpu::CurrentSurfaceTexture as Frame;
        let (frame, reconfigure) = match self.surface.get_current_texture() {
            Frame::Success(frame) => (frame, false),
            Frame::Suboptimal(frame) => (frame, true),
            // Not visible right now: skip the frame.
            Frame::Timeout | Frame::Occluded | Frame::Validation => return,
            // The surface no longer matches the window: rebuild it and try next frame.
            Frame::Outdated | Frame::Lost => return self.resize(size.width, size.height),
        };
        let view = frame.texture.create_view(&Default::default());
        self.renderer.draw(engine, &view);
        self.renderer.queue().present(frame);
        if reconfigure {
            self.resize(size.width, size.height);
        }
    }

    fn capture_mouse(&self, capture: bool) -> bool {
        if capture {
            let grabbed = self
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok();
            self.window.set_cursor_visible(!grabbed);
            grabbed
        } else {
            let _ = self.window.set_cursor_grab(CursorGrabMode::None);
            self.window.set_cursor_visible(true);
            false
        }
    }
}

struct App<G: Game> {
    game: G,
    engine: Engine,
    title: String,
    screen: Option<Screen>,
    last_frame: Instant,
    accumulator: f32,
    fps: FpsMeter,
    error: Option<String>,
}

impl<G: Game> App<G> {
    fn set_captured(&mut self, capture: bool) {
        if let Some(screen) = &self.screen {
            let captured = screen.capture_mouse(capture);
            self.engine.input.set_captured(captured);
        }
    }

    fn frame(&mut self, event_loop: &ActiveEventLoop) {
        let now = Instant::now();
        let frame_dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        self.engine.set_fps(self.fps.frame(frame_dt));
        for _ in 0..ticks_for_frame(&mut self.accumulator, frame_dt) {
            self.game.update(&mut self.engine, TICK);
            self.engine.step_effects(TICK);
            self.engine.input.end_update();
        }
        if self.engine.quit {
            self.engine.achievements.save();
            event_loop.exit();
            return;
        }
        if let Some(screen) = &mut self.screen {
            if let Some(title) = self.engine.pending_title.take() {
                screen.window.set_title(&title);
            }
            screen.draw(&mut self.engine);
        }
    }
}

impl<G: Game> ApplicationHandler for App<G> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.screen.is_some() {
            return;
        }
        match Screen::new(event_loop, &self.title) {
            Ok(screen) => {
                // Mesh the neighbourhood around the camera up front so it does not pop in.
                self.engine.full_remesh = true;
                self.last_frame = Instant::now();
                self.screen = Some(screen);
            }
            Err(error) => {
                self.error = Some(error);
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                // Not every platform returns from the event loop, so save here too.
                self.engine.achievements.save();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(screen) = &mut self.screen {
                    screen.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => {
                self.set_captured(false);
                self.engine.input.release_all();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    let down = event.state == ElementState::Pressed;
                    if key == KeyCode::Escape && down {
                        self.set_captured(false);
                    }
                    self.engine.input.on_key(key, down);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                if down && button == MouseButton::Left && !self.engine.input.captured() {
                    // The first click only grabs the mouse; the game does not see it.
                    self.set_captured(true);
                } else if self.engine.input.captured() || !down {
                    self.engine.input.on_mouse_button(button, down);
                }
            }
            WindowEvent::RedrawRequested => self.frame(event_loop),
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.engine.input.captured() {
                self.engine.input.on_mouse_motion(Vec2::new(delta.0 as f32, delta.1 as f32));
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(screen) = &self.screen {
            screen.window.request_redraw();
        }
    }
}

/// Opens a window and runs `game` until the window is closed or the game quits.
pub fn run(config: Config, mut game: impl Game + 'static) {
    let mut engine = Engine::new(&config);
    if let Some(dir) = game.save_name().and_then(crate::achievements::data_dir) {
        engine.achievements.save_to(dir.join("achievements.txt"));
    }
    game.init(&mut engine);
    let mut app = App {
        game,
        engine,
        title: config.title,
        screen: None,
        last_frame: Instant::now(),
        accumulator: 0.0,
        fps: FpsMeter::default(),
        error: None,
    };
    let event_loop = EventLoop::new().expect("could not start the window system");
    if let Err(error) = event_loop.run_app(&mut app) {
        eprintln!("window system error: {error}");
    }
    app.engine.achievements.save();
    if let Some(error) = app.error {
        eprintln!("could not start: {error}");
        std::process::exit(1);
    }
}
