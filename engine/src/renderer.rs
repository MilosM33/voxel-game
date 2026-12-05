//! Draws an [`Engine`] with wgpu in five passes: a shadow map from the active light
//! (sun or moon), a small atmosphere sky LUT, the linear HDR scene with shadows and
//! directional horizon fog, a full-screen pass adding the sky, volumetric beams and
//! filmic tone mapping, and a post-tonemap overlay pass for the crosshair and FPS counter.

use std::collections::{HashMap, HashSet};

use bytemuck::{Pod, Zeroable};
use glam::camera::rh::{proj, view};
use glam::{IVec3, Mat4, Vec3};
use wgpu::util::DeviceExt;

use crate::engine::Engine;
use crate::mesher::{mesh_chunk_surface, Mesh, SurfaceMesh, SurfaceVertex, Vertex};
use crate::palette::Palette;
use crate::sky::Lighting;
use crate::world::{World, CHUNK};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The scene is drawn in linear HDR here before the final sky/beam/tonemap pass.
const SCENE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Size of the sky atmosphere lookup texture (azimuth x non-linear elevation).
const SKY_W: u32 = 256;
const SKY_H: u32 = 128;
/// Width and height of the shadow map in texels.
const SHADOW_SIZE: u32 = 2048;
/// How far, in cubes, a surface may sit behind the shadow map's depth and still be lit.
const SHADOW_BIAS: f32 = 0.6;
/// Far-terrain shadow triangles submitted in one frame. The rest continues next frame.
const SHADOW_BUDGET: u32 = 1_500_000;
/// Cubes per brick edge. Wheat is spaced wider than this, so most bricks on a ray are empty.
const BRICK: i32 = 2;
/// Chunks per cluster edge: 4x4x4 chunks (128x128x128 voxels) merged into one GPU buffer.
const CLUSTER_SHIFT: i32 = 2;
const CLUSTER: i32 = 1 << CLUSTER_SHIFT;
const CLUSTER_VOXELS: f32 = (CHUNK * CLUSTER) as f32;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    sun_dir: [f32; 4],
    moon_dir: [f32; 4],
    light_dir: [f32; 4],
    light_color: [f32; 4],
    ambient_sky: [f32; 4],
    ambient_ground: [f32; 4],
    sun_transmittance: [f32; 4],
    fog: [f32; 4],
    /// xyz: world size in chunks, w: chunks stored in one voxel slab.
    world_chunks: [u32; 4],
}

/// Rebuild the cached world shadow once the light has turned by about a third of a degree.
const SHADOW_HOLD: f32 = 0.99998;
/// `write_texture` rows must start on this stride.
const TEXEL_ROW_ALIGN: usize = 256;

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

/// Palette indices for the whole world, so a merged face can be coloured per voxel.
/// A 3D texture keeps a voxel and its neighbours on the same cache line; the old
/// storage-buffer indirection re-decoded a chunk slot for every one of those reads.
struct VoxelPool {
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// 4³ occupancy, same axis order as `texture`. Empty bricks are one ray step.
    brick_tex: wgpu::Texture,
    brick_view: wgpu::TextureView,
    palette_buf: wgpu::Buffer,
    size: IVec3,
    /// Chunks that currently hold texels, so emptying one zeroes it and a fresh world does not.
    uploaded: HashSet<IVec3>,
    staging: Vec<u8>,
}

impl VoxelPool {
    fn new(device: &wgpu::Device) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxels"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette"),
            size: (256 * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (texture, view) = Self::volume(device, "voxels", 1, 1, 1);
        let (brick_tex, brick_view) = Self::volume(device, "bricks", 1, 1, 1);
        let group = Self::bind(device, &layout, &view, &brick_view, &palette_buf);
        Self {
            layout,
            group,
            texture,
            view,
            brick_tex,
            brick_view,
            palette_buf,
            size: IVec3::ONE,
            uploaded: HashSet::new(),
            staging: Vec::with_capacity(TEXEL_ROW_ALIGN * (CHUNK as usize) * (CHUNK as usize)),
        }
    }

    fn volume(
        device: &wgpu::Device,
        label: &str,
        width: u32,
        height: u32,
        depth: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: depth },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view: &wgpu::TextureView,
        bricks: &wgpu::TextureView,
        palette: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxels"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(bricks) },
            ],
        })
    }

    fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, size: IVec3) {
        let limit = device.limits().max_texture_dimension_3d;
        let width = (size.x.max(1) * CHUNK) as u32;
        let height = (size.z.max(1) * CHUNK) as u32;
        let depth = (size.y.max(1) * CHUNK) as u32;
        assert!(
            width <= limit && height <= limit && depth <= limit,
            "world {width}x{depth}x{height} exceeds the 3D texture limit {limit}"
        );
        let edge = (CHUNK / BRICK) as u32;
        let bw = (size.x.max(1) as u32) * edge;
        let bh = (size.z.max(1) as u32) * edge;
        let bd = (size.y.max(1) as u32) * edge;
        let (texture, view) = Self::volume(device, "voxels", width, height, depth);
        let (brick_tex, brick_view) = Self::volume(device, "bricks", bw, bh, bd);
        if device.features().contains(wgpu::Features::CLEAR_TEXTURE) {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_texture(&texture, &Default::default());
            encoder.clear_texture(&brick_tex, &Default::default());
            queue.submit([encoder.finish()]);
        } else {
            let row_pitch = (width as usize).next_multiple_of(TEXEL_ROW_ALIGN);
            let zeros = vec![0u8; row_pitch * height as usize * depth as usize];
            queue.write_texture(
                texture.as_image_copy(),
                &zeros,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_pitch as u32),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d { width, height, depth_or_array_layers: depth },
            );
            let brow = (bw as usize).next_multiple_of(TEXEL_ROW_ALIGN);
            let bzeros = vec![0u8; brow * bh as usize * bd as usize];
            queue.write_texture(
                brick_tex.as_image_copy(),
                &bzeros,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(brow as u32),
                    rows_per_image: Some(bh),
                },
                wgpu::Extent3d { width: bw, height: bh, depth_or_array_layers: bd },
            );
        }
        self.texture = texture;
        self.view = view;
        self.brick_tex = brick_tex;
        self.brick_view = brick_view;
        self.group = Self::bind(device, &self.layout, &self.view, &self.brick_view, &self.palette_buf);
        self.size = size;
        self.uploaded.clear();
    }

    fn free_chunk(&mut self, queue: &wgpu::Queue, chunk: IVec3) {
        if self.uploaded.remove(&chunk) {
            self.staging.clear();
            self.staging.resize(TEXEL_ROW_ALIGN * (CHUNK as usize) * (CHUNK as usize), 0);
            self.write_chunk(queue, chunk, &self.staging);
            self.write_bricks(queue, chunk, &self.staging);
        }
    }

    /// Copies one chunk into the volume. The chunk's bytes are already x, then z, then y.
    fn upload(&mut self, queue: &wgpu::Queue, chunk: IVec3, voxels: &[u8]) {
        let n = CHUNK as usize;
        self.staging.clear();
        self.staging.resize(TEXEL_ROW_ALIGN * n * n, 0);
        for y in 0..n {
            for z in 0..n {
                let src = n * (z + n * y);
                let dst = (y * n + z) * TEXEL_ROW_ALIGN;
                self.staging[dst..dst + n].copy_from_slice(&voxels[src..src + n]);
            }
        }
        self.write_chunk(queue, chunk, &self.staging);
        self.pack_bricks(voxels);
        self.write_bricks(queue, chunk, &self.staging);
        self.uploaded.insert(chunk);
    }

    /// One byte per brick inside the chunk, in the same (x, z, y) order as the volume.
    fn pack_bricks(&mut self, voxels: &[u8]) {
        let n = CHUNK as usize;
        let brick = BRICK as usize;
        let b = n / brick;
        self.staging.clear();
        self.staging.resize(TEXEL_ROW_ALIGN * b * b, 0);
        for by in 0..b {
            for bz in 0..b {
                for bx in 0..b {
                    let mut solid = 0u8;
                    'cells: for y in 0..brick {
                        for z in 0..brick {
                            for x in 0..brick {
                                let vx = bx * brick + x;
                                let vy = by * brick + y;
                                let vz = bz * brick + z;
                                if voxels[vx + n * (vz + n * vy)] != 0 {
                                    solid = 1;
                                    break 'cells;
                                }
                            }
                        }
                    }
                    self.staging[(by * b + bz) * TEXEL_ROW_ALIGN + bx] = solid;
                }
            }
        }
    }

    fn write_bricks(&self, queue: &wgpu::Queue, chunk: IVec3, data: &[u8]) {
        let n = (CHUNK / BRICK) as u32;
        let mut copy = self.brick_tex.as_image_copy();
        copy.origin = wgpu::Origin3d {
            x: (chunk.x as u32) * n,
            y: (chunk.z as u32) * n,
            z: (chunk.y as u32) * n,
        };
        queue.write_texture(
            copy,
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEXEL_ROW_ALIGN as u32),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
        );
    }

    fn write_chunk(&self, queue: &wgpu::Queue, chunk: IVec3, data: &[u8]) {
        let mut copy = self.texture.as_image_copy();
        copy.origin = wgpu::Origin3d {
            x: (chunk.x * CHUNK) as u32,
            y: (chunk.z * CHUNK) as u32,
            z: (chunk.y * CHUNK) as u32,
        };
        queue.write_texture(
            copy,
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(TEXEL_ROW_ALIGN as u32),
                rows_per_image: Some(CHUNK as u32),
            },
            wgpu::Extent3d { width: CHUNK as u32, height: CHUNK as u32, depth_or_array_layers: CHUNK as u32 },
        );
    }
}

/// Far clusters whose triangles are already in the terrain shadow map.
struct ShadowBake {
    dir: Vec3,
    light: (Mat4, f32),
    clusters: Vec<IVec3>,
}

/// A far-shadow rebuild in progress. `pending` is what this map still has to draw.
struct ShadowJob {
    dir: Vec3,
    light: (Mat4, f32),
    pending: Vec<IVec3>,
    clusters: Vec<IVec3>,
    cleared: bool,
}

fn draw_surface_batch<'a>(
    pass: &mut wgpu::RenderPass<'a>,
    clusters: &'a HashMap<IVec3, GpuMesh>,
    batch: &[IVec3],
) {
    for cc in batch {
        let Some(mesh) = clusters.get(cc) else { continue };
        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..mesh.index_count, 0, 0..1);
    }
}

/// One far cluster: its box sits at `origin` and `mask` says which of the 64 chunks hold cubes.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ProxyInstance {
    origin: [f32; 4],
    mask: [u32; 4],
}

/// A unit cube with outward faces, scaled to a cluster in the shader.
fn proxy_cube() -> (Vec<[f32; 4]>, Vec<u32>) {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, u, v) in faces {
        let base = [n[0].max(0.0), n[1].max(0.0), n[2].max(0.0)];
        let first = vertices.len() as u32;
        for (cu, cv) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            vertices.push([
                base[0] + u[0] * cu + v[0] * cv,
                base[1] + u[1] * cu + v[1] * cv,
                base[2] + u[2] * cu + v[2] * cv,
                1.0,
            ]);
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    (vertices, indices)
}

/// Distance at which a voxel is `pixels` tall. Farther clusters are walked, not rasterised.
fn fine_reach(height: u32, fov_y: f32) -> f32 {
    let denom = 2.0 * (fov_y * 0.5).tan() * 3.0;
    if denom <= 1e-4 {
        return f32::MAX;
    }
    height as f32 / denom
}

fn cluster_eye_distance(cc: IVec3, eye: Vec3) -> f32 {
    let min = cc.as_vec3() * CLUSTER_VOXELS;
    let max = min + Vec3::splat(CLUSTER_VOXELS);
    (eye.clamp(min, max) - eye).length()
}

/// Voxel corners sit on integer coordinates, so 16 bits keeps them exactly and halves
/// the vertex data the GPU has to read.
fn pack_surface(vertices: &[SurfaceVertex]) -> Vec<[u16; 4]> {
    vertices
        .iter()
        .map(|v| [v.pos[0] as u16, v.pos[1] as u16, v.pos[2] as u16, v.normal as u16])
        .collect()
}

fn palette_rgba(palette: &Palette) -> [[f32; 4]; 256] {
    let mut colors = [[0.0; 4]; 256];
    for (i, color) in colors.iter_mut().enumerate() {
        let rgb = palette.color(i as u8);
        *color = [rgb[0], rgb[1], rgb[2], 1.0];
    }
    colors
}

/// Asks the adapter for buffers large enough for the meshes, and for a fast
/// texture clear when the voxel volume is recreated.
pub(crate) fn device_descriptor(adapter: &wgpu::Adapter) -> wgpu::DeviceDescriptor<'static> {
    let supported = adapter.limits();
    let base = wgpu::Limits::default();
    let mut required = base.clone();
    required.max_buffer_size = supported.max_buffer_size.min(1024 << 20).max(base.max_buffer_size);
    required.max_storage_buffer_binding_size =
        supported.max_storage_buffer_binding_size.min(1024 << 20).max(base.max_storage_buffer_binding_size);
    let mut required_features = wgpu::Features::empty();
    if adapter.features().contains(wgpu::Features::CLEAR_TEXTURE) {
        required_features |= wgpu::Features::CLEAR_TEXTURE;
    }
    wgpu::DeviceDescriptor { required_features, required_limits: required, ..Default::default() }
}

/// The textures the scene is drawn into before the haze pass; remade when the size changes.
struct Targets {
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
    /// Shadow map, scene colour and scene depth, as the haze pass reads them.
    haze_inputs: wgpu::BindGroup,
    width: u32,
    height: u32,
}

pub(crate) struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    shadow_pipeline: wgpu::RenderPipeline,
    world_shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    scene_pipeline: wgpu::RenderPipeline,
    world_pipeline: wgpu::RenderPipeline,
    proxy_pipeline: wgpu::RenderPipeline,
    proxy_cube: GpuMesh,
    haze_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    globals_group: wgpu::BindGroup,
    shadow_tex: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    world_shadow_tex: wgpu::Texture,
    world_shadow_view: wgpu::TextureView,
    shadow_scratch_tex: wgpu::Texture,
    shadow_scratch_view: wgpu::TextureView,
    /// Far bake plus near terrain, without models. Model motion recopies this instead of the yard.
    terrain_shadow_tex: wgpu::Texture,
    terrain_shadow_view: wgpu::TextureView,
    /// Near clusters last drawn into `terrain_shadow`.
    terrain_near: Vec<IVec3>,
    /// Nearest compare for the light-shaft march: one tap per step instead of a 2x2 filter.
    haze_shadow_sampler: wgpu::Sampler,
    sky_view: wgpu::TextureView,
    sky_sampler: wgpu::Sampler,
    /// Last (sun, moon) directions baked into `sky_view`, so we only redraw when they move.
    last_sky_dirs: Option<(Vec3, Vec3)>,
    /// Far clusters already drawn into `world_shadow_tex`.
    shadow_bake: Option<ShadowBake>,
    /// Spread rebuild of that map. Empty until the sun or a far cluster changes.
    shadow_job: Option<ShadowJob>,
    /// Clusters remeshed since the previous draw.
    dirty_shadow: HashSet<IVec3>,
    last_shadow_models: Vec<(u32, u64, [f32; 16])>,
    /// The shadow map and sky LUT as the scene pass reads them.
    scene_group: wgpu::BindGroup,
    haze_layout: wgpu::BindGroupLayout,
    targets: Option<Targets>,
    /// Cached occupancy meshes per non-empty 32^3 chunk (world-space vertex positions).
    chunk_meshes: HashMap<IVec3, SurfaceMesh>,
    voxels: VoxelPool,
    /// Merged GPU vertex/index buffers per 4x4x4 chunk cluster (~50x fewer draw calls).
    clusters: HashMap<IVec3, GpuMesh>,
    /// Bit per chunk inside a cluster (x + 4z + 16y). Set when that chunk holds any voxels.
    occupancy: HashMap<IVec3, u64>,
    proxy_instances: GrowBuffer,
    /// Clusters whose GPU buffers need re-concatenation before the next draw.
    dirty_clusters: HashSet<IVec3>,
    chunk_rendered_voxels: usize,
    /// GPU copies of model meshes, with the model version they were built from.
    models: HashMap<u32, (u64, GpuMesh)>,
    /// One matrix per drawn object this frame; slot 0 is "no movement".
    instances: GrowBuffer,
    dynamic_vertices: GrowBuffer,
    dynamic_indices: GrowBuffer,
    overlay_vertices: GrowBuffer,
    overlay_indices: GrowBuffer,
    linear_target: bool,
}

fn texture_entry(binding: u32, sample_type: wgpu::TextureSampleType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl Renderer {
    /// `format` is the format of the final target that `draw` will be given.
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
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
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
        let globals_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: globals.as_entire_binding() }],
        });

        // The shadow map the scene samples, and the terrain-only copy it is rebuilt from.
        let (shadow_tex, shadow_view) = Self::depth_target(
            &device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let (world_shadow_tex, world_shadow_view) = Self::depth_target(
            &device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let (shadow_scratch_tex, shadow_scratch_view) = Self::depth_target(
            &device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let (terrain_shadow_tex, terrain_shadow_view) = Self::depth_target(
            &device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
        );
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let haze_shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("haze shadow"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let sky_view = Self::texture(&device, SKY_W, SKY_H, SCENE_FORMAT);
        let sky_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let shared_entries = [
            texture_entry(0, wgpu::TextureSampleType::Depth),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
            texture_entry(2, wgpu::TextureSampleType::Float { filterable: true }),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ];
        let scene_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene inputs"),
            entries: &shared_entries,
        });
        let scene_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene inputs"),
            layout: &scene_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&shadow_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&shadow_sampler) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&sky_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sky_sampler) },
            ],
        });
        let haze_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("haze inputs"),
            entries: &[
                shared_entries[0],
                shared_entries[1],
                shared_entries[2],
                shared_entries[3],
                texture_entry(4, wgpu::TextureSampleType::Float { filterable: false }),
                texture_entry(5, wgpu::TextureSampleType::Depth),
            ],
        });

        let voxels = VoxelPool::new(&device);
        let surface_attributes = wgpu::vertex_attr_array![0 => Uint16x4];
        let surface_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[u16; 4]>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &surface_attributes,
        })];
        let attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x3];
        let instance_attributes =
            wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4];
        let vertex_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &attributes,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<[f32; 16]>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &instance_attributes,
            }),
        ];
        let depth_stencil = Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: Default::default(),
            bias: Default::default(),
        });
        let solid = wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() };

        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: Default::default(),
                buffers: &vertex_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let world_shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world shadow"),
            layout: Some(&shadow_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow_world"),
                compilation_options: Default::default(),
                buffers: &surface_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let sky_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&sky_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_screen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(SCENE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        let scene_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene"),
            bind_group_layouts: &[Some(&globals_layout), Some(&scene_layout)],
            immediate_size: 0,
        });
        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene"),
            layout: Some(&scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &vertex_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(SCENE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let world_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("world"),
            bind_group_layouts: &[Some(&globals_layout), Some(&scene_layout), Some(&voxels.layout)],
            immediate_size: 0,
        });
        let world_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("world"),
            layout: Some(&world_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_world"),
                compilation_options: Default::default(),
                buffers: &surface_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_world"),
                compilation_options: Default::default(),
                targets: &[Some(SCENE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let proxy_corner = wgpu::vertex_attr_array![0 => Float32x4];
        let proxy_inst = wgpu::vertex_attr_array![1 => Float32x4, 2 => Uint32x4];
        let proxy_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &proxy_corner,
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<ProxyInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &proxy_inst,
            }),
        ];
        let proxy_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("far cluster"),
            layout: Some(&world_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_proxy"),
                compilation_options: Default::default(),
                buffers: &proxy_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_proxy"),
                compilation_options: Default::default(),
                targets: &[Some(SCENE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let (cube_vertices, cube_indices) = proxy_cube();
        let proxy_cube = GpuMesh {
            vertices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cluster box"),
                contents: bytemuck::cast_slice(&cube_vertices),
                usage: wgpu::BufferUsages::VERTEX,
            }),
            indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cluster box"),
                contents: bytemuck::cast_slice(&cube_indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            index_count: cube_indices.len() as u32,
        };

        let haze_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("haze"),
            bind_group_layouts: &[Some(&globals_layout), Some(&haze_layout)],
            immediate_size: 0,
        });
        let haze_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("haze"),
            layout: Some(&haze_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_screen"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_screen"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        let overlay_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("overlay"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let overlay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("overlay"),
            layout: Some(&overlay_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_overlay"),
                compilation_options: Default::default(),
                buffers: &[vertex_buffers[0].clone()],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_overlay"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            instances: GrowBuffer::new(&device, wgpu::BufferUsages::VERTEX),
            dynamic_vertices: GrowBuffer::new(&device, wgpu::BufferUsages::VERTEX),
            dynamic_indices: GrowBuffer::new(&device, wgpu::BufferUsages::INDEX),
            overlay_vertices: GrowBuffer::new(&device, wgpu::BufferUsages::VERTEX),
            overlay_indices: GrowBuffer::new(&device, wgpu::BufferUsages::INDEX),
            proxy_instances: GrowBuffer::new(&device, wgpu::BufferUsages::VERTEX),
            device,
            queue,
            shadow_pipeline,
            world_shadow_pipeline,
            sky_pipeline,
            scene_pipeline,
            world_pipeline,
            proxy_pipeline,
            proxy_cube,
            haze_pipeline,
            overlay_pipeline,
            globals,
            globals_group,
            shadow_tex,
            shadow_view,
            world_shadow_tex,
            world_shadow_view,
            shadow_scratch_tex,
            shadow_scratch_view,
            terrain_shadow_tex,
            terrain_shadow_view,
            terrain_near: Vec::new(),
            haze_shadow_sampler,
            sky_view,
            sky_sampler,
            last_sky_dirs: None,
            shadow_bake: None,
            shadow_job: None,
            dirty_shadow: HashSet::new(),
            last_shadow_models: Vec::new(),
            scene_group,
            haze_layout,
            targets: None,
            chunk_meshes: HashMap::new(),
            voxels,
            clusters: HashMap::new(),
            occupancy: HashMap::new(),
            dirty_clusters: HashSet::new(),
            chunk_rendered_voxels: 0,
            models: HashMap::new(),
            linear_target: format.has_srgb_suffix(),
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// A depth texture that can be drawn to and then read by a later pass.
    fn depth_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        Self::depth_target(
            device,
            width,
            height,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        )
        .1
    }

    fn depth_target(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        usage: wgpu::TextureUsages,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&Default::default());
        (texture, view)
    }

    fn texture(device: &wgpu::Device, width: u32, height: u32, format: wgpu::TextureFormat) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        texture.create_view(&Default::default())
    }

    /// Sets the size of the picture. Must be called before the first `draw`, and again
    /// whenever the final target changes size. Zero sizes are ignored.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if self.targets.as_ref().is_some_and(|t| t.width == width && t.height == height) {
            return;
        }
        let color = Self::texture(&self.device, width, height, SCENE_FORMAT);
        let depth = Self::depth_texture(&self.device, width, height);
        let view = |v| wgpu::BindingResource::TextureView(v);
        let haze_inputs = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("haze inputs"),
            layout: &self.haze_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: view(&self.shadow_view) },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.haze_shadow_sampler),
                },
                wgpu::BindGroupEntry { binding: 2, resource: view(&self.sky_view) },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sky_sampler),
                },
                wgpu::BindGroupEntry { binding: 4, resource: view(&color) },
                wgpu::BindGroupEntry { binding: 5, resource: view(&depth) },
            ],
        });
        self.targets = Some(Targets { color, depth, haze_inputs, width, height });
    }

    /// Rebuilds the meshes of up to `max` chunks whose voxels changed.
    /// Spreading this over frames is what keeps a big blast from stalling the game.
    pub fn remesh(&mut self, world: &mut World, palette: &Palette, max: usize) {
        for chunk in world.take_dirty(max) {
            self.remesh_chunk(world, palette, chunk);
        }
        self.flush_clusters();
    }

    pub fn rendered_chunk_voxels(&self) -> usize {
        self.chunk_rendered_voxels
    }

    /// Throws away all chunk meshes and builds every one from scratch,
    /// leaving the world's change tracking alone.
    pub fn remesh_all(&mut self, world: &World, palette: &Palette) {
        self.chunk_meshes.clear();
        self.clusters.clear();
        self.occupancy.clear();
        self.dirty_clusters.clear();
        self.chunk_rendered_voxels = 0;
        self.shadow_bake = None;
        self.shadow_job = None;
        self.dirty_shadow.clear();
        let device = self.device.clone();
        let queue = self.queue.clone();
        self.voxels.reset(&device, &queue, world.size_chunks());
        let size = world.size_chunks();
        for y in 0..size.y {
            for z in 0..size.z {
                for x in 0..size.x {
                    self.remesh_chunk(world, palette, IVec3::new(x, y, z));
                }
            }
        }
        self.flush_clusters();
        self.dirty_shadow.clear();
    }

    fn set_occupied(&mut self, chunk: IVec3, on: bool) {
        let cc = chunk >> CLUSTER_SHIFT;
        let local = chunk & IVec3::splat(CLUSTER - 1);
        let bit = (local.x + 4 * local.z + 16 * local.y) as u32;
        let mask = self.occupancy.entry(cc).or_insert(0);
        if on {
            *mask |= 1u64 << bit;
        } else {
            *mask &= !(1u64 << bit);
        }
    }

    fn remesh_chunk(&mut self, world: &World, _palette: &Palette, chunk: IVec3) {
        let cc = chunk >> CLUSTER_SHIFT;
        let Some(voxels) = world.chunk_voxels(chunk) else {
            self.set_occupied(chunk, false);
            self.voxels.free_chunk(&self.queue, chunk);
            if let Some(old) = self.chunk_meshes.remove(&chunk) {
                self.chunk_rendered_voxels -= old.rendered_voxels;
                self.dirty_clusters.insert(cc);
                self.dirty_shadow.insert(cc);
            }
            return;
        };
        self.set_occupied(chunk, true);
        let queue = self.queue.clone();
        self.voxels.upload(&queue, chunk, voxels.as_slice());
        let mut mesh = mesh_chunk_surface(world, chunk);
        if mesh.indices.is_empty() {
            if let Some(old) = self.chunk_meshes.remove(&chunk) {
                self.chunk_rendered_voxels -= old.rendered_voxels;
                self.dirty_clusters.insert(cc);
                self.dirty_shadow.insert(cc);
            }
            return;
        }
        let origin = (chunk * CHUNK).as_vec3();
        for v in &mut mesh.vertices {
            v.pos = (Vec3::from(v.pos) + origin).to_array();
        }
        let rendered = mesh.rendered_voxels;
        if let Some(old) = self.chunk_meshes.insert(chunk, mesh) {
            self.chunk_rendered_voxels -= old.rendered_voxels;
        }
        self.chunk_rendered_voxels += rendered;
        self.dirty_clusters.insert(cc);
        self.dirty_shadow.insert(cc);
    }

    /// Re-merges any dirty 4x4x4 chunk clusters into single GPU vertex/index buffers.
    fn flush_clusters(&mut self) {
        if self.dirty_clusters.is_empty() {
            return;
        }
        let dirty: Vec<IVec3> = self.dirty_clusters.drain().collect();
        let mut combined = SurfaceMesh::default();
        for cc in dirty {
            combined.vertices.clear();
            combined.indices.clear();
            combined.rendered_voxels = 0;
            let base = cc << CLUSTER_SHIFT;
            for dy in 0..CLUSTER {
                for dz in 0..CLUSTER {
                    for dx in 0..CLUSTER {
                        if let Some(m) = self.chunk_meshes.get(&(base + IVec3::new(dx, dy, dz))) {
                            let first = combined.vertices.len() as u32;
                            combined.vertices.extend_from_slice(&m.vertices);
                            combined.indices.extend(m.indices.iter().map(|&i| first + i));
                            combined.rendered_voxels += m.rendered_voxels;
                        }
                    }
                }
            }
            if combined.indices.is_empty() {
                self.clusters.remove(&cc);
            } else {
                let packed = pack_surface(&combined.vertices);
                let gpu = self.upload_bytes(bytemuck::cast_slice(&packed), &combined.indices);
                self.clusters.insert(cc, gpu);
            }
        }
    }

    fn upload(&self, mesh: &Mesh) -> GpuMesh {
        self.upload_bytes(bytemuck::cast_slice(&mesh.vertices), &mesh.indices)
    }

    fn upload_bytes(&self, vertices: &[u8], indices: &[u32]) -> GpuMesh {
        let make = |contents: &[u8], usage| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh"),
                contents,
                usage,
            })
        };
        GpuMesh {
            vertices: make(vertices, wgpu::BufferUsages::VERTEX),
            indices: make(bytemuck::cast_slice(indices), wgpu::BufferUsages::INDEX),
            index_count: indices.len() as u32,
        }
    }

    /// The sun's view of the world: a box around the whole world, looked at along the
    /// sunlight, squashed so x and y span the shadow map and z is depth 0..1.
    /// Returns the matrix and the depth of the box in cubes.
    fn light_matrix(world: &World, sun: Vec3) -> (Mat4, f32) {
        let size = world.size().as_vec3();
        let centre = size * 0.5;
        let radius = size.length() * 0.5;
        let up = if sun.y.abs() > 0.99 { Vec3::X } else { Vec3::Y };
        let look = view::look_to_mat4(centre + sun * radius, -sun, up);
        let squash = proj::directx::orthographic(-radius, radius, -radius, radius, 0.0, radius * 2.0);
        (squash * look, radius * 2.0)
    }

    /// Draws the engine's current state into `target`, which must have the size last
    /// given to `resize`.
    pub fn draw(&mut self, engine: &Engine, target: &wgpu::TextureView) {
        self.flush_clusters();
        let Some(targets) = &self.targets else {
            return;
        };
        let cam = &engine.camera;
        let aspect = targets.width as f32 / targets.height as f32;
        let sun = engine.sun_dir.try_normalize().unwrap_or(Vec3::Y);
        let moon = engine.moon_dir.try_normalize().unwrap_or(-sun);
        let lighting = Lighting::compute(sun, moon, engine.exposure);
        let live_light = Self::light_matrix(&engine.world, lighting.shadow_dir);
        let light_depth = live_light.1;
        let chunks = engine.world.size_chunks();
        let view_proj = cam.view_proj(aspect);
        let mut globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: live_light.0.to_cols_array_2d(),
            camera_pos: cam.pos.extend(engine.elapsed).to_array(),
            sun_dir: sun.extend(lighting.night_factor).to_array(),
            moon_dir: moon.extend(engine.clouds.clamp(0.0, 1.0)).to_array(),
            light_dir: lighting.light_dir.extend(lighting.exposure).to_array(),
            light_color: lighting.light_color.extend(self.linear_target as u32 as f32).to_array(),
            ambient_sky: lighting.ambient_sky.extend(engine.ambient.clamp(0.0, 1.0)).to_array(),
            ambient_ground: lighting.ambient_ground.extend(engine.haze.max(0.0)).to_array(),
            sun_transmittance: lighting.sun_transmittance.extend(engine.haze_range.max(1.0)).to_array(),
            fog: [
                cam.far * 0.6,
                cam.far,
                SHADOW_BIAS / light_depth,
                1.0 / SHADOW_SIZE as f32,
            ],
            world_chunks: [chunks.x as u32, chunks.y as u32, chunks.z as u32, 0],
        };
        self.queue.write_buffer(&self.voxels.palette_buf, 0, bytemuck::cast_slice(&palette_rgba(&engine.palette)));

        // Models: refresh GPU meshes whose cubes changed, forget models that are gone,
        // and line up one matrix per model after the identity in slot 0.
        let mut matrices: Vec<[f32; 16]> = vec![Mat4::IDENTITY.to_cols_array()];
        let mut drawn_models: Vec<u32> = Vec::new();
        for model in engine.models_for_draw() {
            if model.mesh.indices.is_empty() {
                continue;
            }
            if self.models.get(&model.id).map(|(version, _)| *version) != Some(model.version) {
                let gpu = self.upload(model.mesh);
                self.models.insert(model.id, (model.version, gpu));
            }
            matrices.push(model.matrix.to_cols_array());
            drawn_models.push(model.id);
        }
        self.models.retain(|id, _| engine.has_model(*id));
        self.instances.write(&self.device, &self.queue, bytemuck::cast_slice(&matrices));

        let debris = engine.debris_mesh();
        self.dynamic_vertices.write(&self.device, &self.queue, bytemuck::cast_slice(&debris.vertices));
        self.dynamic_indices.write(&self.device, &self.queue, bytemuck::cast_slice(&debris.indices));

        let overlay = engine.overlay_mesh(targets.width, targets.height);
        self.overlay_vertices.write(&self.device, &self.queue, bytemuck::cast_slice(&overlay.vertices));
        self.overlay_indices.write(&self.device, &self.queue, bytemuck::cast_slice(&overlay.indices));

        let depth_attachment = |view| {
            Some(wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                stencil_ops: None,
            })
        };
        let color_attachment = |view, clear| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
            })
        };
        // Extract 6 inward-facing frustum planes from DirectX/wgpu clip-space view_proj (z in 0..1).
        let r0 = glam::Vec4::new(view_proj.x_axis.x, view_proj.y_axis.x, view_proj.z_axis.x, view_proj.w_axis.x);
        let r1 = glam::Vec4::new(view_proj.x_axis.y, view_proj.y_axis.y, view_proj.z_axis.y, view_proj.w_axis.y);
        let r2 = glam::Vec4::new(view_proj.x_axis.z, view_proj.y_axis.z, view_proj.z_axis.z, view_proj.w_axis.z);
        let r3 = glam::Vec4::new(view_proj.x_axis.w, view_proj.y_axis.w, view_proj.z_axis.w, view_proj.w_axis.w);
        let frustum = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        let cluster_visible = |cc: IVec3| -> bool {
            let min = cc.as_vec3() * CLUSTER_VOXELS;
            let max = min + Vec3::splat(CLUSTER_VOXELS);
            for p in &frustum {
                let px = if p.x >= 0.0 { max.x } else { min.x };
                let py = if p.y >= 0.0 { max.y } else { min.y };
                let pz = if p.z >= 0.0 { max.z } else { min.z };
                if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
                    return false;
                }
            }
            true
        };

        // Visible clusters, nearest first. A cluster whose cubes are only a few pixels
        // tall is drawn as a box and walked in the volume; the cubes themselves stay.
        let eye = engine.camera.pos;
        let reach = fine_reach(targets.height, cam.fov_y);
        let mut visible_clusters: Vec<(f32, IVec3)> = self
            .clusters
            .keys()
            .filter_map(|&cc| {
                if !cluster_visible(cc) {
                    return None;
                }
                let center = cc.as_vec3() * CLUSTER_VOXELS + Vec3::splat(CLUSTER_VOXELS * 0.5);
                Some(((center - eye).length_squared(), cc))
            })
            .collect();
        visible_clusters.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut near_clusters: Vec<IVec3> = Vec::new();
        let mut proxies: Vec<ProxyInstance> = Vec::new();
        for &(_, cc) in &visible_clusters {
            if cluster_eye_distance(cc, eye) <= reach {
                near_clusters.push(cc);
            } else if let Some(&mask) = self.occupancy.get(&cc) {
                if mask != 0 {
                    let origin = cc.as_vec3() * CLUSTER_VOXELS;
                    proxies.push(ProxyInstance {
                        origin: origin.extend(0.0).to_array(),
                        mask: [mask as u32, (mask >> 32) as u32, 0, 0],
                    });
                }
            }
        }
        self.proxy_instances.write(&self.device, &self.queue, bytemuck::cast_slice(&proxies));

        // Far terrain stays in the shadow map until the sun or that terrain changes,
        // and a rebuild is spread over frames. Near terrain is copied on top, so cutting
        // wheat does not redraw the whole yard. Models are stamped the same way.
        let shadow_models: Vec<(u32, u64, [f32; 16])> = drawn_models
            .iter()
            .enumerate()
            .map(|(slot, id)| (*id, self.models[id].0, matrices[slot + 1]))
            .collect();
        let models_moved = shadow_models != self.last_shadow_models;
        let mut far: Vec<IVec3> = self
            .clusters
            .keys()
            .copied()
            .filter(|cc| cluster_eye_distance(*cc, eye) > reach)
            .collect();
        far.sort_unstable_by_key(|cc| (cc.x, cc.y, cc.z));
        let near_shadow: Vec<IVec3> = self
            .clusters
            .keys()
            .copied()
            .filter(|cc| cluster_eye_distance(*cc, eye) <= reach)
            .collect();
        let far_edited = self.dirty_shadow.iter().any(|cc| {
            far.binary_search_by_key(&(cc.x, cc.y, cc.z), |other| (other.x, other.y, other.z)).is_ok()
        });
        let mut near_key = near_shadow.clone();
        near_key.sort_unstable_by_key(|cc| (cc.x, cc.y, cc.z));
        // A remesh that is not in the far set is near terrain, or a cluster that disappeared.
        let near_edited = self.dirty_shadow.iter().any(|cc| {
            far.binary_search_by_key(&(cc.x, cc.y, cc.z), |other| (other.x, other.y, other.z)).is_err()
        });
        let terrain_changed = near_edited || self.terrain_near != near_key;
        self.dirty_shadow.clear();
        let bake_current = self.shadow_bake.as_ref().is_some_and(|bake| {
            bake.dir.dot(lighting.shadow_dir) >= SHADOW_HOLD && bake.clusters == far && !far_edited
        });
        let mut build_batch: Vec<IVec3> = Vec::new();
        let mut build_clear = false;
        let mut build_scratch = false;
        let mut build_light = live_light;
        let mut finished_job: Option<ShadowJob> = None;
        if self.shadow_bake.is_none() {
            self.shadow_job = None;
            build_batch = far.clone();
            build_clear = true;
            build_light = live_light;
            self.shadow_bake = Some(ShadowBake {
                dir: lighting.shadow_dir,
                light: live_light,
                clusters: far.clone(),
            });
        } else if !bake_current {
            let restart = self
                .shadow_job
                .as_ref()
                .map(|job| job.clusters != far || far_edited)
                .unwrap_or(true);
            if restart {
                self.shadow_job = Some(ShadowJob {
                    dir: lighting.shadow_dir,
                    light: live_light,
                    pending: far.clone(),
                    clusters: far,
                    cleared: false,
                });
            }
            if let Some(job) = self.shadow_job.as_ref() {
                build_clear = !job.cleared;
                build_scratch = true;
                build_light = job.light;
                let pending = job.pending.clone();
                let mut cost = 0u32;
                for cc in pending.into_iter().rev() {
                    cost += self.clusters.get(&cc).map(|mesh| mesh.index_count).unwrap_or(0);
                    build_batch.push(cc);
                    if cost >= SHADOW_BUDGET {
                        break;
                    }
                }
            }
            if let Some(job) = self.shadow_job.as_mut() {
                let keep = job.pending.len().saturating_sub(build_batch.len());
                job.pending.truncate(keep);
                job.cleared = true;
                if job.pending.is_empty() {
                    finished_job = self.shadow_job.take();
                }
            }
        } else {
            self.shadow_job = None;
        }
        let mut terrain_source_changed = build_clear && !build_scratch;

        let build_commands = if build_clear || !build_batch.is_empty() {
            let mut encoder = self.device.create_command_encoder(&Default::default());
            let view = if build_scratch { &self.shadow_scratch_view } else { &self.world_shadow_view };
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world shadow"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(wgpu::Operations {
                        load: if build_clear { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.world_shadow_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            draw_surface_batch(&mut pass, &self.clusters, &build_batch);
            drop(pass);
            Some(encoder.finish())
        } else {
            None
        };
        if let Some(job) = finished_job {
            std::mem::swap(&mut self.world_shadow_tex, &mut self.shadow_scratch_tex);
            std::mem::swap(&mut self.world_shadow_view, &mut self.shadow_scratch_view);
            self.shadow_bake = Some(ShadowBake { dir: job.dir, light: job.light, clusters: job.clusters });
            terrain_source_changed = true;
        }
        let displayed = self.shadow_bake.as_ref().map(|bake| bake.light).unwrap_or(live_light);
        let refresh_terrain = self.shadow_bake.is_some() && (terrain_changed || terrain_source_changed);
        let stamp_models = refresh_terrain || models_moved;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        if refresh_terrain {
            encoder.copy_texture_to_texture(
                self.world_shadow_tex.as_image_copy(),
                self.terrain_shadow_tex.as_image_copy(),
                wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
            );
            if !near_shadow.is_empty() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("near shadow"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.terrain_shadow_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&self.world_shadow_pipeline);
                pass.set_bind_group(0, &self.globals_group, &[]);
                draw_surface_batch(&mut pass, &self.clusters, &near_shadow);
            }
            self.terrain_near = near_key;
        }
        if stamp_models {
            encoder.copy_texture_to_texture(
                self.terrain_shadow_tex.as_image_copy(),
                self.shadow_tex.as_image_copy(),
                wgpu::Extent3d { width: SHADOW_SIZE, height: SHADOW_SIZE, depth_or_array_layers: 1 },
            );
            if !drawn_models.is_empty() {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("model shadow"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                pass.set_pipeline(&self.shadow_pipeline);
                pass.set_bind_group(0, &self.globals_group, &[]);
                pass.set_vertex_buffer(1, self.instances.buffer.slice(..));
                for (slot, id) in drawn_models.iter().enumerate() {
                    let (_, mesh) = &self.models[id];
                    let instance = slot as u32 + 1;
                    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
                }
            }
            self.last_shadow_models = shadow_models;
        }
        if self.last_sky_dirs != Some((sun, moon)) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky"),
                color_attachments: &[color_attachment(&self.sky_view, wgpu::Color::BLACK)],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.sky_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            pass.draw(0..3, 0..1);
            self.last_sky_dirs = Some((sun, moon));
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                color_attachments: &[color_attachment(&targets.color, wgpu::Color::BLACK)],
                depth_stencil_attachment: depth_attachment(&targets.depth),
                ..Default::default()
            });
            if !near_clusters.is_empty() || !proxies.is_empty() {
                pass.set_bind_group(0, &self.globals_group, &[]);
                pass.set_bind_group(1, &self.scene_group, &[]);
                pass.set_bind_group(2, &self.voxels.group, &[]);
            }
            if !near_clusters.is_empty() {
                pass.set_pipeline(&self.world_pipeline);
                for &cc in &near_clusters {
                    let Some(mesh) = self.clusters.get(&cc) else { continue };
                    pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                    pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..mesh.index_count, 0, 0..1);
                }
            }
            if !proxies.is_empty() {
                pass.set_pipeline(&self.proxy_pipeline);
                pass.set_vertex_buffer(0, self.proxy_cube.vertices.slice(..));
                pass.set_vertex_buffer(1, self.proxy_instances.buffer.slice(..));
                pass.set_index_buffer(self.proxy_cube.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..self.proxy_cube.index_count, 0, 0..proxies.len() as u32);
            }
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            pass.set_bind_group(1, &self.scene_group, &[]);
            pass.set_vertex_buffer(1, self.instances.buffer.slice(..));
            for (slot, id) in drawn_models.iter().enumerate() {
                let (_, mesh) = &self.models[id];
                let instance = slot as u32 + 1;
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
            }
            if !debris.indices.is_empty() {
                pass.set_vertex_buffer(0, self.dynamic_vertices.buffer.slice(..));
                pass.set_index_buffer(self.dynamic_indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..debris.indices.len() as u32, 0, 0..1);
            }
        }
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("haze"),
                color_attachments: &[color_attachment(target, wgpu::Color::BLACK)],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.haze_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            pass.set_bind_group(1, &targets.haze_inputs, &[]);
            pass.draw(0..3, 0..1);
        }
        if !overlay.indices.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(&self.overlay_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            pass.set_vertex_buffer(0, self.overlay_vertices.buffer.slice(..));
            pass.set_index_buffer(self.overlay_indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..overlay.indices.len() as u32, 0, 0..1);
        }
        let scene_commands = encoder.finish();
        // The build pass may use the matrix being baked while the scene still samples
        // the map on screen. Separate submits keep those uniforms ordered.
        if let Some(build) = build_commands {
            globals.light_view_proj = build_light.0.to_cols_array_2d();
            self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
            self.queue.submit([build]);
        }
        globals.light_view_proj = displayed.0.to_cols_array_2d();
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        self.queue.submit([scene_commands]);
    }
}

/// Draws the engine's current state without a window and returns the picture as
/// RGBA pixels, top row first. For tests and screenshots; `None` if no GPU is available.
pub fn snapshot(engine: &Engine, width: u32, height: u32) -> Option<Vec<[u8; 4]>> {
    if width == 0 || height == 0 {
        return None;
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter))).ok()?;
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = Renderer::new(device, queue, format);
    renderer.remesh_all(&engine.world, &engine.palette);
    renderer.resize(width, height);

    let extent = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
    let target = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("snapshot"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    renderer.draw(engine, &target.create_view(&Default::default()));

    // Rows in the copy must be padded to a multiple of 256 bytes.
    let row = width as usize * 4;
    let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
    let buffer = renderer.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("snapshot"),
        size: (padded_row * height as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = renderer.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_row as u32),
                rows_per_image: None,
            },
        },
        extent,
    );
    renderer.queue.submit([encoder.finish()]);
    buffer.map_async(wgpu::MapMode::Read, .., |_| {});
    renderer.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    let data = buffer.get_mapped_range(..).ok()?;
    Some(
        data.chunks_exact(padded_row)
            .flat_map(|line| line[..row].chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]))
            .collect(),
    )
}

/// Writes RGBA pixels (top row first) as an uncompressed BMP picture.
pub fn save_bmp(path: &std::path::Path, width: u32, height: u32, pixels: &[[u8; 4]]) -> std::io::Result<()> {
    assert_eq!(pixels.len(), (width * height) as usize, "pixel count must match the size");
    let mut out = Vec::with_capacity(54 + pixels.len() * 4);
    out.extend(b"BM");
    out.extend((54 + width * height * 4).to_le_bytes());
    out.extend([0; 4]);
    out.extend(54u32.to_le_bytes());
    out.extend(40u32.to_le_bytes());
    out.extend((width as i32).to_le_bytes());
    out.extend((-(height as i32)).to_le_bytes()); // negative height: top row first
    out.extend(1u16.to_le_bytes());
    out.extend(32u16.to_le_bytes());
    out.extend([0; 24]);
    for p in pixels {
        out.extend([p[2], p[1], p[0], 255]);
    }
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::Config;

    const W: u32 = 1280;
    const H: u32 = 720;

    fn save(name: &str, pixels: &[[u8; 4]]) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        save_bmp(&dir.join(name), W, H, pixels).unwrap();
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
        let mut engine = scene();
        let Some(before) = snapshot(&engine, W, H) else {
            eprintln!("no GPU available: skipping the offscreen render test");
            return;
        };
        let px = |pixels: &[[u8; 4]], x: u32, y: u32| pixels[(y * W + x) as usize];

        save("before.bmp", &before);
        // Top corner is sky (blue overhead).
        let sky = px(&before, 2, 2);
        assert!(sky[2] > sky[0] + 20 && sky[2] > 120, "sky pixel {sky:?}");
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
        let after = snapshot(&engine, W, H).unwrap();
        save("after.bmp", &after);
        assert_ne!(before, after);
        // Standing red column is gone; only small red debris remains.
        let red_before = before.iter().filter(|p| is_red(p)).count();
        let red_after = after.iter().filter(|p| is_red(p)).count();
        assert!(red_after > 0 && red_after < red_before, "red {red_before} -> {red_after}");
    }
}

#[cfg(test)]
mod light_tests {
    use super::*;

    fn brightness(p: [u8; 4]) -> u32 {
        p[0] as u32 + p[1] as u32 + p[2] as u32
    }

    fn save(name: &str, size: u32, pixels: &[[u8; 4]]) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        save_bmp(&dir.join(name), size, size, pixels).unwrap();
    }

    #[test]
    fn a_pillar_casts_a_shadow_away_from_the_sun() {
        let mut e = Engine::new(&crate::engine::Config { world_chunks: IVec3::new(1, 1, 1), ..Default::default() });
        e.crosshair = false;
        e.palette.set(1, [120, 190, 110], 1);
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        for y in 4..12 {
            for (x, z) in [(16, 16), (17, 16), (16, 17), (17, 17)] {
                e.world.set(IVec3::new(x, y, z), 1);
            }
        }
        // Sun in the east, 45 degrees up: the shadow lies to the west (-X), 8 cubes long.
        e.sun_dir = Vec3::new(1.0, 1.0, 0.0);
        // Looking straight down from above; +X is to the right of the picture.
        e.camera.pos = Vec3::new(17.0, 40.0, 17.7);
        e.camera.pitch = -1.55;
        let Some(pixels) = snapshot(&e, 256, 256) else { return };
        save("shadow.bmp", 256, &pixels);
        let at = |dx: f32| pixels[(128 * 256 + (128.0 + dx * 6.15) as usize) as usize];
        let (shaded, lit) = (at(-5.0), at(6.0));
        assert!(brightness(shaded) * 4 < brightness(lit) * 3, "shaded {shaded:?} lit {lit:?}");
        // Further west than the shadow reaches, the ground is lit again.
        assert!(brightness(at(-12.0)) * 10 > brightness(lit) * 9);
        // With the sun overhead the same spot is lit.
        e.sun_dir = Vec3::Y;
        let pixels = snapshot(&e, 256, 256).unwrap();
        let noon = pixels[(128 * 256 + (128.0 - 5.0 * 6.15) as usize) as usize];
        assert!(brightness(noon) > brightness(shaded));
    }

    /// A wall past the mesh cutoff is one box on the GPU. The fragment walk has to
    /// find the same cubes the mesh would have drawn.
    #[test]
    fn a_far_cluster_keeps_every_voxel() {
        let mut e = Engine::new(&crate::engine::Config {
            world_chunks: IVec3::new(2, 2, 8),
            ..Default::default()
        });
        e.crosshair = false;
        e.palette.set(1, [220, 40, 40], 1);
        e.palette.set(2, [40, 180, 50], 1);
        for y in 8..36 {
            for x in 8..56 {
                for z in 40..48 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        for y in 8..36 {
            for x in 18..28 {
                for z in 68..76 {
                    e.world.set(IVec3::new(x, y, z), 2);
                }
            }
        }
        e.camera.pos = Vec3::new(32.0, 20.0, 220.0);
        e.camera.far = 500.0;
        let sample = |pixels: &[[u8; 4]], w: u32, h: u32, world: Vec3| -> [u8; 4] {
            let clip = e.camera.view_proj(w as f32 / h as f32) * world.extend(1.0);
            let (x, y) = (clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            assert!(clip.w > 0.0 && (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y), "off screen {world}");
            pixels[(y * h as f32) as usize * w as usize + (x * w as f32) as usize]
        };
        let is_red = |p: [u8; 4]| p[0] > 80 && p[0] > p[1] * 2 && p[0] > p[2] * 2;
        let is_green = |p: [u8; 4]| p[1] > 50 && p[1] > p[0] && p[1] > p[2];
        // Short picture: a voxel is many pixels only up close, so this wall is raymarched.
        let Some(marched) = snapshot(&e, 96, 48) else { return };
        let red_wall = Vec3::new(32.0, 20.0, 48.0);
        let green_post = Vec3::new(23.0, 20.0, 76.0);
        let marched_red = sample(&marched, 96, 48, red_wall);
        let marched_green = sample(&marched, 96, 48, green_post);
        assert!(is_red(marched_red), "marched wall {marched_red:?}");
        assert!(is_green(marched_green), "marched post {marched_green:?}");
        // Tall picture: the same cluster is inside the mesh cutoff.
        let meshed = snapshot(&e, 96, 480).unwrap();
        let meshed_red = sample(&meshed, 96, 480, red_wall);
        let meshed_green = sample(&meshed, 96, 480, green_post);
        assert!(is_red(meshed_red), "meshed wall {meshed_red:?}");
        assert!(is_green(meshed_green), "meshed post {meshed_green:?}");
        let apart = |a: [u8; 4], b: [u8; 4]| {
            (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs()
        };
        assert!(apart(marched_red, meshed_red) < 24, "wall marched {marched_red:?} meshed {meshed_red:?}");
        assert!(apart(marched_green, meshed_green) < 24, "post marched {marched_green:?} meshed {meshed_green:?}");
    }

    /// An oblique ray into a cluster face must use that face's normal. The ray's longest
    /// axis here is Z, while the lit face points along X.
    #[test]
    fn a_far_face_keeps_its_own_normal() {
        let mut e = Engine::new(&crate::engine::Config {
            world_chunks: IVec3::new(6, 2, 4),
            ..Default::default()
        });
        e.crosshair = false;
        e.palette.set(1, [220, 40, 40], 1);
        e.sun_dir = Vec3::X;
        for y in 8..24 {
            for z in 64..96 {
                for x in 120..128 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        let face = Vec3::new(128.0, 16.0, 80.0);
        let from = Vec3::new(158.0, 16.0, 46.0);
        let dir = (face - from).normalize();
        e.camera.pos = from;
        e.camera.yaw = (-dir.x).atan2(-dir.z);
        e.camera.far = 400.0;
        let sample = |pixels: &[[u8; 4]], w: u32, h: u32| -> [u8; 4] {
            let clip = e.camera.view_proj(w as f32 / h as f32) * face.extend(1.0);
            let (x, y) = (clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            assert!(clip.w > 0.0 && (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y), "off screen {x} {y}");
            pixels[(y * h as f32) as usize * w as usize + (x * w as f32) as usize]
        };
        let Some(marched) = snapshot(&e, 96, 48) else { return };
        let meshed = snapshot(&e, 96, 400).unwrap();
        let (a, b) = (sample(&marched, 96, 48), sample(&meshed, 96, 400));
        let apart = (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs();
        assert!(a[0] > 80 && b[0] > 80, "face should face the sun, marched {a:?} meshed {b:?}");
        assert!(apart < 30, "oblique face marched {a:?} meshed {b:?}");
    }

    /// A long wall with one wide window and the sun low behind it; a second wall closes
    /// the far end. Seen from the shaded side, looking along the first wall, sunlight
    /// through the window crosses the view in front of the dark far wall.
    fn window_scene() -> Engine {
        let mut e = Engine::new(&crate::engine::Config { world_chunks: IVec3::new(2, 1, 2), ..Default::default() });
        e.crosshair = false;
        e.palette.set(1, [90, 90, 100], 1);
        for z in 0..64 {
            for x in 0..64 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
            for y in 4..32 {
                let window = (26..38).contains(&z) && (14..18).contains(&y);
                if !window {
                    e.world.set(IVec3::new(40, y, z), 1);
                    e.world.set(IVec3::new(41, y, z), 1);
                }
            }
        }
        for x in 0..40 {
            for y in 4..32 {
                e.world.set(IVec3::new(x, y, 50), 1);
            }
        }
        e.sun_dir = Vec3::new(1.0, 0.5, 0.0);
        e.camera.pos = Vec3::new(26.0, 9.0, 10.0);
        e.camera.yaw = std::f32::consts::PI; // looking along +Z
        e
    }

    /// The pixel a world point appears at in a 256x256 picture.
    fn pixel_of(e: &Engine, pixels: &[[u8; 4]], world: Vec3) -> [u8; 4] {
        let clip = e.camera.view_proj(1.0) * world.extend(1.0);
        let (x, y) = (clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        assert!(clip.w > 0.0 && (0.0..1.0).contains(&x) && (0.0..1.0).contains(&y), "point is off screen");
        pixels[(y * 256.0) as usize * 256 + (x * 256.0) as usize]
    }

    #[test]
    fn haze_shows_a_shaft_of_light_through_a_window() {
        let mut e = window_scene();
        let Some(clear) = snapshot(&e, 256, 256) else { return };
        e.haze = 0.03;
        let hazy = snapshot(&e, 256, 256).unwrap();
        save("shaft-clear.bmp", 256, &clear);
        save("shaft-hazy.bmp", 256, &hazy);
        // Ten cubes in from the window the sunbeam is between heights 9 and 13.
        let (in_beam, above_beam) = (Vec3::new(30.0, 11.0, 32.0), Vec3::new(30.0, 17.0, 32.0));
        let (lit, dark) = (pixel_of(&e, &hazy, in_beam), pixel_of(&e, &hazy, above_beam));
        assert!(brightness(lit) > brightness(dark) + 20, "beam {lit:?} beside it {dark:?}");
        // Without haze the beam cannot be seen: both spots just show the shaded far wall.
        let (a, b) = (pixel_of(&e, &clear, in_beam), pixel_of(&e, &clear, above_beam));
        assert!(brightness(a).abs_diff(brightness(b)) < 20, "clear air differs: {a:?} {b:?}");
    }

    #[test]
    fn sky_at_noon_sunset_dusk_and_midnight() {
        let mut e = Engine::new(&crate::engine::Config { world_chunks: IVec3::new(2, 1, 2), ..Default::default() });
        e.palette.set(1, [80, 160, 70], 1);
        e.palette.set(2, [190, 90, 65], 1);
        for z in 0..64 {
            for x in 0..64 {
                for y in 0..4 {
                    e.world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        // A pillar in the middle of the field so midnight ground shadow is visible.
        for y in 4..16 {
            for z in 28..34 {
                for x in 28..34 {
                    e.world.set(IVec3::new(x, y, z), 2);
                }
            }
        }
        let (w, h) = (640u32, 360u32);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        let px = |pixels: &[[u8; 4]], x: u32, y: u32| pixels[(y * w + x) as usize];

        // 1. Noon: look slightly up towards the sun so both zenith, horizon and sun disc are visible.
        e.clouds = 0.0; // clear sky for deterministic sky-colour assertions
        e.crosshair = true;
        e.show_fps = false;
        e.set_time_of_day(12.0);
        e.camera.pos = Vec3::new(32.0, 12.0, 8.0);
        e.camera.yaw = std::f32::consts::PI; // facing +Z (where noon sun sits)
        e.camera.pitch = 0.55;
        let Some(noon) = snapshot(&e, w, h) else { return };
        save_bmp(&dir.join("sky-noon.bmp"), w, h, &noon).unwrap();
        // Zenith (top of frame, away from sun) is blue and darker than the horizon.
        let zenith = px(&noon, 20, 8);
        let horizon = px(&noon, 20, h - 8);
        assert!(zenith[2] > zenith[0] + 25, "noon zenith should be blue: {zenith:?}");
        assert!(brightness(horizon) > brightness(zenith), "horizon {horizon:?} brighter than zenith {zenith:?}");
        // Sun disc is the brightest thing in the picture.
        let max_px = noon.iter().copied().max_by_key(|&p| brightness(p)).unwrap();
        assert!(brightness(max_px) >= 740, "sun disc should be near white: {max_px:?}");
        let crosshair_noon = px(&noon, w / 2, h / 2);
        assert_eq!(crosshair_noon, [255, 255, 255, 255]);

        // 2. Sunset (17:53): look towards +X (where the sun sets) with clouds on for visual check.
        e.clouds = 0.35;
        e.set_time_of_day(17.88);
        e.camera.pos = Vec3::new(8.0, 20.0, 32.0);
        e.camera.yaw = -std::f32::consts::FRAC_PI_2; // facing +X (towards sunset)
        e.camera.pitch = 0.05;
        let sunset_towards = snapshot(&e, w, h).unwrap();
        save_bmp(&dir.join("sky-sunset.bmp"), w, h, &sunset_towards).unwrap();
        // Clear sky check for warm colour near sun vs opposite sky.
        e.clouds = 0.0;
        let sunset_clear = snapshot(&e, w, h).unwrap();
        let near_sun = px(&sunset_clear, w / 2 + 24, h / 2 - 4);
        assert!(near_sun[0] > near_sun[2] + 30, "sunset near sun should be warm: {near_sun:?}");
        e.camera.yaw = std::f32::consts::FRAC_PI_2; // facing -X (opposite sunset)
        let sunset_away = snapshot(&e, w, h).unwrap();
        let opposite = px(&sunset_away, w / 2 + 24, h / 2 - 4);
        assert!(
            brightness(near_sun) > brightness(opposite),
            "sunset near sun {near_sun:?} should be brighter than opposite {opposite:?}"
        );

        // 3. Dusk (18:20): save for visual inspection.
        e.clouds = 0.35;
        e.set_time_of_day(18.33);
        e.camera.yaw = -std::f32::consts::FRAC_PI_2;
        e.camera.pitch = 0.15;
        let dusk = snapshot(&e, w, h).unwrap();
        save_bmp(&dir.join("sky-dusk.bmp"), w, h, &dusk).unwrap();

        // 4. Midnight (0:00): dark sky, crosshair keeps exact white, lit ground distinguishable from shadow.
        e.clouds = 0.25;
        e.set_time_of_day(0.0);
        e.camera.pos = Vec3::new(32.0, 18.0, 54.0);
        e.camera.yaw = 0.0; // looking -Z towards the pillar and the moon
        e.camera.pitch = -0.15;
        let midnight = snapshot(&e, w, h).unwrap();
        save_bmp(&dir.join("sky-midnight.bmp"), w, h, &midnight).unwrap();
        let night_sky = px(&midnight, 20, 10);
        assert!(brightness(night_sky) < 160, "midnight sky should be dark: {night_sky:?}");
        // Crosshair has the exact same colour at noon and midnight.
        let crosshair_midnight = px(&midnight, w / 2, h / 2);
        assert_eq!(crosshair_midnight, crosshair_noon);

        // Look down at the ground around the pillar at midnight: lit ground > shadowed ground.
        e.crosshair = false;
        e.camera.pos = Vec3::new(31.0, 42.0, 31.0);
        e.camera.yaw = 0.0;
        e.camera.pitch = -1.55;
        let night_ground = snapshot(&e, 256, 256).unwrap();
        save_bmp(&dir.join("sky-midnight-ground.bmp"), 256, 256, &night_ground).unwrap();
        // Ground pixels exist in both lit and shadowed luminance bands.
        let mut lums: Vec<u32> = night_ground.iter().map(|&p| brightness(p)).collect();
        lums.sort_unstable();
        let dark_q = lums[lums.len() / 50];
        let lit_q = lums[lums.len() * 9 / 10];
        assert!(lit_q > dark_q + 40 && lit_q > 50, "midnight ground dark {dark_q} lit {lit_q}");
    }

    #[test]
    fn beam_is_warmer_at_sunset_than_at_noon() {
        let mut e = window_scene();
        e.haze = 0.03;
        e.haze_range = 100.0;
        // High sun (noon-like, coming from +X/+Y).
        e.sun_dir = Vec3::new(1.0, 1.2, 0.0).normalize();
        let Some(noon_beam) = snapshot(&e, 256, 256) else { return };
        // Low sun (sunset-like, coming from +X barely above horizon).
        e.sun_dir = Vec3::new(1.0, 0.14, 0.0).normalize();
        let sunset_beam = snapshot(&e, 256, 256).unwrap();
        save("shaft-noon.bmp", 256, &noon_beam);
        save("shaft-sunset.bmp", 256, &sunset_beam);
        // Sample inside the shaft for each sun angle.
        let p_noon = pixel_of(&e, &noon_beam, Vec3::new(35.0, 10.0, 32.0));
        let p_sunset = pixel_of(&e, &sunset_beam, Vec3::new(30.0, 14.5, 32.0));
        let warmth = |p: [u8; 4]| p[0] as f32 / (p[2].max(1) as f32);
        assert!(
            warmth(p_sunset) > warmth(p_noon) + 0.15,
            "sunset beam {p_sunset:?} should be warmer than noon beam {p_noon:?}"
        );
    }
}

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    /// Needs no GPU, so a shader mistake is caught even where the render tests skip.
    #[test]
    fn shader_is_valid() {
        let source = include_str!("shader.wgsl");
        let module = match wgpu::naga::front::wgsl::parse_str(source) {
            Ok(module) => module,
            Err(e) => panic!("{}", e.emit_to_string(source)),
        };
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        );
        if let Err(e) = validator.validate(&module) {
            panic!("{}", e.emit_to_string(source));
        }
    }

    #[test]
    fn a_model_is_drawn_where_its_transform_puts_it() {
        use crate::model::{Transform, VoxelGrid};
        let mut engine = Engine::new(&Default::default());
        engine.crosshair = false;
        engine.palette.set(1, [220, 40, 40], 1);
        let mut grid = VoxelGrid::new(IVec3::splat(4));
        for i in 0..64 {
            grid.set(IVec3::new(i % 4, (i / 4) % 4, i / 16), 1);
        }
        let id = engine.add_model(&grid);
        // Straight ahead of the camera, turned and shrunk.
        engine.set_model_transform(id, Transform { pos: Vec3::new(0.0, -1.0, -10.0), yaw: 0.6, scale: 0.5 });
        let is_red = |p: &[u8; 4]| p[0] > 100 && p[0] / 2 > p[1] && p[0] / 2 > p[2];
        let Some(pixels) = snapshot(&engine, 128, 128) else { return };
        assert!(is_red(&pixels[64 * 128 + 64]), "centre pixel {:?}", pixels[64 * 128 + 64]);
        assert!(!is_red(&pixels[10 * 128 + 10]));
        // Moving it away to the side empties the centre; hiding it empties the picture.
        engine.set_model_transform(id, Transform { pos: Vec3::new(4.0, -1.0, -10.0), yaw: 0.6, scale: 0.5 });
        let pixels = snapshot(&engine, 128, 128).unwrap();
        assert!(!is_red(&pixels[64 * 128 + 64]) && pixels.iter().any(is_red));
        engine.set_model_visible(id, false);
        assert!(!snapshot(&engine, 128, 128).unwrap().iter().any(is_red));
    }

    /// Pale yellow, as the FPS number is drawn; nothing else in these pictures is.
    fn is_fps_colour(p: &[u8; 4]) -> bool {
        p[0] > 240 && p[1] > 225 && (100..180).contains(&p[2])
    }

    #[test]
    fn fps_number_is_drawn_in_the_top_left_corner_when_switched_on() {
        let (w, h) = (1280u32, 720u32);
        let mut engine = Engine::new(&Default::default());
        engine.crosshair = false;
        engine.palette.set(1, [70, 160, 60], 1);
        for x in 0..64 {
            for z in 0..64 {
                engine.world.set(IVec3::new(x, 0, z), 1);
            }
        }
        engine.camera.pos = Vec3::new(32.0, 6.0, 40.0);
        engine.camera.pitch = -0.3;
        engine.set_fps(144.0);
        // Haze is on to check that the air does not wash the number out.
        engine.haze = 0.03;
        engine.haze_range = 40.0;
        let Some(shown) = snapshot(&engine, w, h) else {
            eprintln!("no GPU available: skipping the FPS render test");
            return;
        };
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        save_bmp(&dir.join("fps.bmp"), w, h, &shown).unwrap();
        let count = |pixels: &[[u8; 4]], corner: bool| {
            let in_corner = |i: usize| (i as u32 % w) < 80 && (i as u32 / w) < 40;
            pixels.iter().enumerate().filter(|(i, p)| in_corner(*i) == corner && is_fps_colour(p)).count()
        };
        // "144" is 26 lit cells of 4x4 pixels, all inside the corner.
        assert_eq!((count(&shown, true), count(&shown, false)), (26 * 16, 0));
        // The first lit cell of the "1": its top row is ".#.", three cells in from the corner.
        assert!(is_fps_colour(&shown[(13 * w + 17) as usize]), "pixel {:?}", shown[(13 * w + 17) as usize]);
        assert!(!is_fps_colour(&shown[(13 * w + 13) as usize]));

        engine.show_fps = false;
        let hidden = snapshot(&engine, w, h).unwrap();
        assert_eq!((count(&hidden, true), count(&hidden, false)), (0, 0));
    }

    #[test]
    fn odd_sizes_come_back_with_one_pixel_per_pixel() {
        let engine = Engine::new(&Default::default());
        assert!(snapshot(&engine, 0, 10).is_none());
        if let Some(pixels) = snapshot(&engine, 33, 7) {
            assert_eq!(pixels.len(), 33 * 7);
        }
    }

    #[test]
    fn snapshot_leaves_the_engine_untouched_and_is_repeatable() {
        let mut engine = Engine::new(&Default::default());
        engine.palette.set(1, [70, 160, 60], 1);
        for x in 0..64 {
            for z in 0..64 {
                engine.world.set(IVec3::new(x, 0, z), 1);
            }
        }
        engine.camera.pos = Vec3::new(32.0, 10.0, 32.0);
        engine.camera.pitch = -1.0;
        let dirty = engine.world.dirty_count();
        let Some(first) = snapshot(&engine, 64, 64) else { return };
        let second = snapshot(&engine, 64, 64).unwrap();
        assert_eq!(engine.world.dirty_count(), dirty);
        assert!(first.iter().any(|p| p[1] > p[2]), "no ground in the picture");
        assert_eq!(first, second);
    }

    #[test]
    fn bmp_has_header_and_all_pixels() {
        let path = std::env::temp_dir().join("voxel_engine_bmp_test/out.bmp");
        save_bmp(&path, 2, 1, &[[1, 2, 3, 255], [4, 5, 6, 255]]).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[..2], b"BM");
        assert_eq!(bytes.len(), 54 + 8);
        assert_eq!(&bytes[54..58], &[3, 2, 1, 255]); // stored blue first
    }

    /// Measures steady-state GPU frame time at 2560x1440 (Retina default window size).
    #[test]
    #[ignore]
    fn frame_time_at_retina_resolution() {
        let mut engine = Engine::new(&crate::engine::Config {
            world_chunks: IVec3::new(12, 3, 12),
            ..Default::default()
        });
        engine.palette.set(1, [96, 168, 78], 1);
        for z in 0..384 {
            for x in 0..384 {
                engine.world.set(IVec3::new(x, 16, z), 1);
            }
        }
        engine.set_time_of_day(16.25);
        engine.day_length = 600.0;
        engine.haze = 0.0045;
        engine.haze_range = 40.0;
        engine.camera.pos = Vec3::new(192.0, 35.0, 250.0);
        engine.camera.far = 520.0;
        engine.camera.pitch = -0.12;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
        let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter))).unwrap();
        let format = wgpu::TextureFormat::Bgra8UnormSrgb;
        let mut renderer = Renderer::new(device, queue, format);
        renderer.remesh_all(&engine.world, &engine.palette);
        let (w, h) = (2560, 1440);
        renderer.resize(w, h);
        let target = renderer.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bench"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = target.create_view(&Default::default());
        // Warmup
        for _ in 0..5 {
            engine.step_effects(1.0 / 60.0);
            renderer.draw(&engine, &view);
        }
        let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());

        let frames = 30;
        let t0 = std::time::Instant::now();
        for _ in 0..frames {
            engine.step_effects(1.0 / 60.0);
            renderer.draw(&engine, &view);
            let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        eprintln!("2560x1440 steady-state frame time (with sky LUT + HDR beams): {ms:.2} ms ({:.1} fps)", 1000.0 / ms);
        assert!(ms < 16.6, "frame time {ms:.2} ms exceeds 60 Hz budget");
    }
}
