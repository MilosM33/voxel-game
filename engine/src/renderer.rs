//! Draws an [`Engine`] with wgpu: one pipeline, one mesh per terrain chunk,
//! and one mesh rebuilt each frame for everything that moves.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Vec3};
use wgpu::util::DeviceExt;

use crate::engine::Engine;
use crate::mesher::{mesh_chunk, Mesh, Vertex};
use crate::palette::Palette;
use crate::world::{World, CHUNK};

pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Direction towards the sun.
const SUN: Vec3 = Vec3::new(0.45, 0.8, 0.3);

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    sky: [f32; 4],
    fog: [f32; 4],
}

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
}

/// A buffer that is rewritten every frame and only reallocated when it must grow.
struct GrowBuffer {
    buffer: wgpu::Buffer,
    usage: wgpu::BufferUsages,
}

impl GrowBuffer {
    fn new(device: &wgpu::Device, usage: wgpu::BufferUsages) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        Self { buffer: Self::alloc(device, usage, 64 * 1024), usage }
    }

    fn alloc(device: &wgpu::Device, usage: wgpu::BufferUsages, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dynamic"),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    fn write(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[u8]) {
        if data.len() as u64 > self.buffer.size() {
            let size = (data.len() as u64).next_power_of_two();
            self.buffer = Self::alloc(device, self.usage, size);
        }
        if !data.is_empty() {
            queue.write_buffer(&self.buffer, 0, data);
        }
    }
}

pub(crate) struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    chunks: HashMap<IVec3, GpuMesh>,
    dynamic_vertices: GrowBuffer,
    dynamic_indices: GrowBuffer,
    linear_target: bool,
}

impl Renderer {
    /// `format` is the format of the colour target that `draw` will be given.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("voxel shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &bind_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("voxel"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("voxel"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &attributes,
                })],
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            dynamic_vertices: GrowBuffer::new(&device, wgpu::BufferUsages::VERTEX),
            dynamic_indices: GrowBuffer::new(&device, wgpu::BufferUsages::INDEX),
            device,
            queue,
            pipeline,
            globals,
            bind_group,
            chunks: HashMap::new(),
            linear_target: format.has_srgb_suffix(),
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn create_depth_view(&self, width: u32, height: u32) -> wgpu::TextureView {
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        texture.create_view(&Default::default())
    }

    /// Rebuilds the meshes of up to `max` chunks whose voxels changed.
    /// Spreading this over frames is what keeps a big blast from stalling the game.
    pub fn remesh(&mut self, world: &mut World, palette: &Palette, max: usize) {
        for chunk in world.take_dirty(max) {
            let mut mesh = mesh_chunk(world, chunk, palette);
            if mesh.indices.is_empty() {
                self.chunks.remove(&chunk);
                continue;
            }
            let origin = (chunk * CHUNK).as_vec3();
            for v in &mut mesh.vertices {
                v.pos = (Vec3::from(v.pos) + origin).to_array();
            }
            let gpu = self.upload(&mesh);
            self.chunks.insert(chunk, gpu);
        }
    }

    fn upload(&self, mesh: &Mesh) -> GpuMesh {
        let make = |contents: &[u8], usage| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("chunk"),
                contents,
                usage,
            })
        };
        GpuMesh {
            vertices: make(bytemuck::cast_slice(&mesh.vertices), wgpu::BufferUsages::VERTEX),
            indices: make(bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
            index_count: mesh.indices.len() as u32,
        }
    }

    /// Draws the engine's current state into the given colour and depth targets.
    pub fn draw(
        &mut self,
        engine: &Engine,
        color: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        aspect: f32,
    ) {
        let cam = &engine.camera;
        let [r, g, b] = engine.sky;
        let globals = Globals {
            view_proj: cam.view_proj(aspect).to_cols_array_2d(),
            camera_pos: cam.pos.extend(1.0).to_array(),
            sun_dir: SUN.normalize().extend(0.0).to_array(),
            sky: [r, g, b, 1.0],
            fog: [cam.far * 0.6, cam.far, self.linear_target as u32 as f32, 0.0],
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));

        let dynamic = engine.dynamic_mesh();
        self.dynamic_vertices.write(&self.device, &self.queue, bytemuck::cast_slice(&dynamic.vertices));
        self.dynamic_indices.write(&self.device, &self.queue, bytemuck::cast_slice(&dynamic.indices));

        // The clear colour goes through the same sRGB handling as the shader's output.
        let clear = |c: f32| if self.linear_target { (c as f64).powf(2.2) } else { c as f64 };
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: clear(r), g: clear(g), b: clear(b), a: 1.0 }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            for mesh in self.chunks.values() {
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, 0..1);
            }
            if !dynamic.indices.is_empty() {
                pass.set_vertex_buffer(0, self.dynamic_vertices.buffer.slice(..));
                pass.set_index_buffer(self.dynamic_indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..dynamic.indices.len() as u32, 0, 0..1);
            }
        }
        self.queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Config;

    const W: u32 = 1280;
    const H: u32 = 720;

    /// A device with no window, or `None` on machines without a usable GPU.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    }

    /// Renders the engine offscreen and returns RGBA pixels, top row first.
    fn render(renderer: &mut Renderer, engine: &mut Engine) -> Vec<[u8; 4]> {
        renderer.remesh(&mut engine.world, &engine.palette, usize::MAX);
        let target = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth = renderer.create_depth_view(W, H);
        renderer.draw(engine, &target.create_view(&Default::default()), &depth, W as f32 / H as f32);

        let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (W * H * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: None },
            },
            wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
        );
        renderer.queue.submit([encoder.finish()]);
        buffer.map_async(wgpu::MapMode::Read, .., |r| r.unwrap());
        renderer.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = buffer.get_mapped_range(..).unwrap();
        data.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect()
    }

    /// Saves a picture next to the build output so a person can look at what was drawn.
    fn save_bmp(name: &str, pixels: &[[u8; 4]]) {
        let mut out = Vec::new();
        let size = 54 + W * H * 4;
        out.extend(b"BM");
        out.extend(size.to_le_bytes());
        out.extend([0; 4]);
        out.extend(54u32.to_le_bytes());
        out.extend(40u32.to_le_bytes());
        out.extend((W as i32).to_le_bytes());
        out.extend((-(H as i32)).to_le_bytes()); // negative height: top row first
        out.extend(1u16.to_le_bytes());
        out.extend(32u16.to_le_bytes());
        out.extend([0; 24]);
        for p in pixels {
            out.extend([p[2], p[1], p[0], 255]);
        }
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(name), out).unwrap();
    }

    fn scene() -> Engine {
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(2, 1, 2), ..Config::default() });
        e.palette.set(1, [70, 160, 60], 1);
        e.palette.set(2, [200, 60, 50], 1);
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        for y in 4..9 {
            e.world.set(IVec3::new(16, y, 12), 2);
        }
        e.camera.pos = Vec3::new(16.5, 11.0, 34.0);
        e.camera.pitch = -0.35;
        e
    }

    #[test]
    fn draws_sky_terrain_models_debris_and_crosshair() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("no GPU available: skipping the offscreen render test");
            return;
        };
        let mut renderer = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
        let mut engine = scene();
        let px = |pixels: &[[u8; 4]], x: u32, y: u32| pixels[(y * W + x) as usize];

        let before = render(&mut renderer, &mut engine);
        save_bmp("before.bmp", &before);
        // Top corner is sky.
        let sky = px(&before, 2, 2);
        assert!(sky[2] > sky[0] && sky[2] > 200, "sky pixel {sky:?}");
        // Low in the picture is green ground.
        let ground = px(&before, W / 2, H - 10);
        assert!(ground[1] > ground[0] && ground[1] > ground[2], "ground pixel {ground:?}");
        // The exact centre is the white crosshair.
        assert_eq!(px(&before, W / 2, H / 2), [255, 255, 255, 255]);
        // The red pillar stands somewhere in the picture.
        let is_red = |p: &[u8; 4]| p[0] > 120 && p[0] / 2 > p[1] && p[0] / 2 > p[2];
        assert!(before.iter().any(is_red));

        // Blast the pillar away: carving must reach the screen.
        let removed = engine.world.carve_sphere(Vec3::new(16.5, 6.0, 12.5), 4.0, 1, &engine.palette);
        assert!(!removed.is_empty());
        engine.debris.burst(&removed, Vec3::new(16.5, 5.0, 12.5), 6.0, &engine.palette);
        engine.debris.update(&engine.world, engine.gravity, 0.2);
        let after = render(&mut renderer, &mut engine);
        save_bmp("after.bmp", &after);
        assert_ne!(before, after);
        // Standing red column is gone; only small red debris remains.
        let red_before = before.iter().filter(|p| is_red(p)).count();
        let red_after = after.iter().filter(|p| is_red(p)).count();
        assert!(red_after > 0 && red_after < red_before, "red {red_before} -> {red_after}");
    }
}
