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
use crate::far::{build_far_tiles, FarMesh};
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
/// Chunks per cluster edge: 4x4x4 chunks (128x128x128 voxels) merged into one GPU buffer.
const CLUSTER_SHIFT: i32 = 2;
const CLUSTER: i32 = 1 << CLUSTER_SHIFT;
/// Chunks per octant edge. A cluster is eight of these, so a cluster that only
/// partly faces the camera can skip the octants that sit off screen.
const OCT: i32 = 2;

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
    /// xyz: point plants sway around. w: radius in voxels, past which they stay still.
    sway: [f32; 4],
}

/// Rebuild the cached world shadow once the light has turned by about a third of a degree.
const SHADOW_HOLD: f32 = 0.99998;
/// A light that turned by more than about three degrees at once (a new time of day) gets
/// its shadow map redrawn at once rather than over several frames.
const SHADOW_JUMP: f32 = 0.99863;
/// Triangles per frame spent on a shadow map that is rebuilt over several frames.
const SHADOW_REBUILD_TRIS: u64 = 1_000_000;
/// Voxels per shadow texel once a world no longer fits the map at this density.
/// The current yard is finer than this, so it keeps one map of the whole ground.
const SHADOW_TEXEL_MAX: f32 = 4.0;

/// A world shadow map being redrawn for a light that has drifted, a few clusters a frame,
/// while the old one stays in use.
struct ShadowRebuild {
    dir: Vec3,
    light: (Mat4, f32),
    /// Clusters still to draw.
    queue: Vec<IVec3>,
    /// Chunks edited since the rebuild began; redrawn once it is complete.
    edits: Vec<IVec3>,
    started: bool,
    /// Snapped centre of a camera-fitted shadow volume. `None` when the map covers
    /// the whole world.
    focus: Option<Vec3>,
}
/// `write_texture` rows must start on this stride.
const TEXEL_ROW_ALIGN: usize = 256;

struct GpuMesh {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    /// Bounds of the vertices.
    min: Vec3,
    max: Vec3,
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

/// Edge of a chunk's padded brick in the voxel atlas: the chunk plus a one-voxel border
/// copied from its neighbours, so every read a terrain fragment makes (its own voxel and
/// the eight around the open cell in front of it) comes from one brick.
const BRICK: i32 = CHUNK + 2;
const BRICK_VOLUME: usize = (BRICK * BRICK * BRICK) as usize;
/// Bricks per axis of the atlas a slot can address: slot coordinates are packed six
/// bits each into the chunk table.
const ATLAS_GRID_MAX: i32 = 64;
/// The slot table covers at most this many chunks in x or z. Resident terrain is a
/// disc of a few dozen chunks, so past this the table wraps instead of growing with
/// the world — a map wider than the 3D-texture limit still has a brick for every
/// chunk on screen.
const TABLE_AXIS_MAX: i32 = 256;
/// Bricks along x and y of the atlas once it has grown past its first few slots; it
/// then grows along z, one 32x32 layer of bricks (about 40 MB) at a time.
const ATLAS_LAYER: i32 = 32;

/// Palette indices of the chunks that have a mesh, so a merged face can be coloured and
/// shaded per voxel. Each resident chunk owns a slot in a 3D atlas holding its padded
/// brick; a table with one texel per chunk says which slot (0: none). Memory follows the
/// resident set rather than the world, and a fragment still reads one brick only.
struct VoxelPool {
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    /// The bricks, stored (x, z, y) like a chunk's own memory order.
    atlas: wgpu::Texture,
    /// Size of `atlas` in bricks.
    grid: IVec3,
    /// One texel per chunk of the world, (x, z, y): 0, or 1 + the packed slot.
    table: wgpu::Texture,
    palette_buf: wgpu::Buffer,
    /// The world size the table was made for.
    size: IVec3,
    /// Slot of each chunk that has a brick.
    slots: HashMap<IVec3, IVec3>,
    free: Vec<IVec3>,
}

impl VoxelPool {
    fn new(device: &wgpu::Device) -> Self {
        let volume = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("voxels"),
            entries: &[
                volume(0, wgpu::ShaderStages::FRAGMENT),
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
                // Read once per vertex: every vertex of a face belongs to one chunk.
                volume(2, wgpu::ShaderStages::VERTEX),
            ],
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette"),
            size: (256 * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let grid = IVec3::ONE;
        let atlas = Self::atlas_texture(device, grid);
        let table = Self::table_texture(device, IVec3::ONE);
        let group = Self::bind(device, &layout, &atlas, &table, &palette_buf);
        Self {
            layout,
            group,
            atlas,
            grid,
            table,
            palette_buf,
            size: IVec3::ONE,
            slots: HashMap::new(),
            free: vec![IVec3::ZERO],
        }
    }

    fn volume(device: &wgpu::Device, label: &str, size: wgpu::Extent3d, format: wgpu::TextureFormat) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
    }

    fn atlas_extent(grid: IVec3) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: (grid.x * BRICK) as u32,
            height: (grid.y * BRICK) as u32,
            depth_or_array_layers: (grid.z * BRICK) as u32,
        }
    }

    fn atlas_texture(device: &wgpu::Device, grid: IVec3) -> wgpu::Texture {
        Self::volume(device, "voxel atlas", Self::atlas_extent(grid), wgpu::TextureFormat::R8Uint)
    }

    fn table_texture(device: &wgpu::Device, size: IVec3) -> wgpu::Texture {
        let extent = wgpu::Extent3d {
            width: size.x as u32,
            height: size.z as u32,
            depth_or_array_layers: size.y as u32,
        };
        Self::volume(device, "chunk slots", extent, wgpu::TextureFormat::R32Uint)
    }

    fn bind(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        atlas: &wgpu::Texture,
        table: &wgpu::Texture,
        palette: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let atlas = atlas.create_view(&Default::default());
        let table = table.create_view(&Default::default());
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxels"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&atlas) },
                wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&table) },
            ],
        })
    }

    /// Bytes of GPU memory the atlas and the chunk table take.
    fn gpu_bytes(&self) -> u64 {
        let e = Self::atlas_extent(self.grid);
        let atlas = e.width as u64 * e.height as u64 * e.depth_or_array_layers as u64;
        atlas + self.size.x as u64 * self.size.y as u64 * self.size.z as u64 * 4
    }

    /// `(width, height, depth)` of the slot table, which the vertex shader wraps chunk
    /// coordinates with. Width is x, height is z, depth is y.
    fn slot_dims(&self) -> [u32; 4] {
        [self.size.x as u32, self.size.z as u32, self.size.y as u32, 0]
    }

    /// Forgets every brick and makes an all-empty table for a world of `size` chunks.
    /// The atlas keeps its size: its slots are simply all free again. The table covers
    /// the world in y, and at most [`TABLE_AXIS_MAX`] chunks in x and z.
    fn reset(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, size: IVec3) {
        let limit = device.limits().max_texture_dimension_3d as i32;
        let world = size.max(IVec3::ONE);
        assert!(
            world.y <= limit,
            "world of {world} chunks is taller than the 3D texture limit {limit} of the chunk table"
        );
        let table = IVec3::new(
            world.x.min(TABLE_AXIS_MAX).min(limit).max(1),
            world.y,
            world.z.min(TABLE_AXIS_MAX).min(limit).max(1),
        );
        self.table = Self::table_texture(device, table);
        if device.features().contains(wgpu::Features::CLEAR_TEXTURE) {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_texture(&self.table, &Default::default());
            queue.submit([encoder.finish()]);
        } else {
            let row = (table.x as usize * 4).next_multiple_of(TEXEL_ROW_ALIGN);
            let zeros = vec![0u8; row * table.z as usize * table.y as usize];
            queue.write_texture(
                self.table.as_image_copy(),
                &zeros,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row as u32),
                    rows_per_image: Some(table.z as u32),
                },
                self.table.size(),
            );
        }
        self.size = table;
        self.slots.clear();
        self.free = Self::slots_between(IVec3::ZERO, self.grid);
        self.group = Self::bind(device, &self.layout, &self.atlas, &self.table, &self.palette_buf);
    }

    /// Slots of a `to` grid that are not in a `from` grid, the low ones handed out first.
    fn slots_between(from: IVec3, to: IVec3) -> Vec<IVec3> {
        let mut out = Vec::new();
        for z in 0..to.z {
            for y in 0..to.y {
                for x in 0..to.x {
                    let s = IVec3::new(x, y, z);
                    if s.cmpge(from).any() {
                        out.push(s);
                    }
                }
            }
        }
        out.reverse();
        out
    }

    /// Makes sure `more` chunks without a brick yet can get one, growing the atlas (and
    /// copying what it holds on the GPU) when the free slots run short.
    /// With `slack`, a growing atlas gets an eighth more room than asked for, so that
    /// streaming does not grow it again a few frames later.
    fn reserve(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, more: usize, slack: bool) {
        if self.free.len() >= more {
            return;
        }
        let need = self.slots.len() + more;
        let limit = (device.limits().max_texture_dimension_3d as i32 / BRICK).min(ATLAS_GRID_MAX);
        let mut grid = self.grid;
        while ((grid.x * grid.y * grid.z) as usize) < need {
            if grid.x < ATLAS_LAYER || grid.y < ATLAS_LAYER {
                // Small worlds: double the footprint until a layer is full size.
                if grid.x <= grid.y { grid.x = (grid.x * 2).min(ATLAS_LAYER) } else { grid.y = (grid.y * 2).min(ATLAS_LAYER) }
            } else if grid.z < limit {
                let layers = need.div_ceil((grid.x * grid.y) as usize) as i32;
                let layers = if slack { layers + layers / 8 } else { layers };
                grid.z = layers.clamp(grid.z + 1, limit);
            } else if grid.x < limit || grid.y < limit {
                grid.x = (grid.x + ATLAS_LAYER / 2).min(limit);
                grid.y = (grid.y + ATLAS_LAYER / 2).min(limit);
            } else {
                panic!("{need} resident chunks do not fit the voxel atlas ({} slots)", grid.x * grid.y * grid.z);
            }
        }
        let atlas = Self::atlas_texture(device, grid);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(self.atlas.as_image_copy(), atlas.as_image_copy(), Self::atlas_extent(self.grid));
        queue.submit([encoder.finish()]);
        let mut added = Self::slots_between(self.grid, grid);
        added.append(&mut self.free);
        self.free = added;
        self.atlas = atlas;
        self.grid = grid;
        self.group = Self::bind(device, &self.layout, &self.atlas, &self.table, &self.palette_buf);
    }

    fn set_table(&self, queue: &wgpu::Queue, chunk: IVec3, value: u32) {
        let mut copy = self.table.as_image_copy();
        copy.origin = wgpu::Origin3d {
            x: chunk.x.rem_euclid(self.size.x) as u32,
            y: chunk.z.rem_euclid(self.size.z) as u32,
            z: chunk.y.rem_euclid(self.size.y) as u32,
        };
        queue.write_texture(
            copy,
            &value.to_le_bytes(),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
    }

    /// Drops a chunk's brick and frees its slot.
    fn free_chunk(&mut self, queue: &wgpu::Queue, chunk: IVec3) {
        if let Some(slot) = self.slots.remove(&chunk) {
            self.set_table(queue, chunk, 0);
            self.free.push(slot);
        }
    }

    /// Writes a chunk's padded brick (from [`fill_brick`]) into its slot, taking a free
    /// one if it has none; [`reserve`](Self::reserve) must have made room.
    fn upload(&mut self, queue: &wgpu::Queue, chunk: IVec3, brick: &[u8]) {
        let slot = match self.slots.get(&chunk) {
            Some(&slot) => slot,
            None => {
                let slot = self.free.pop().expect("voxel atlas slots were reserved");
                self.slots.insert(chunk, slot);
                let packed = slot.x | slot.y << 6 | slot.z << 12;
                self.set_table(queue, chunk, 1 + packed as u32);
                slot
            }
        };
        let mut copy = self.atlas.as_image_copy();
        let at = slot * BRICK;
        copy.origin = wgpu::Origin3d { x: at.x as u32, y: at.y as u32, z: at.z as u32 };
        queue.write_texture(
            copy,
            brick,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(BRICK as u32),
                rows_per_image: Some(BRICK as u32),
            },
            wgpu::Extent3d { width: BRICK as u32, height: BRICK as u32, depth_or_array_layers: BRICK as u32 },
        );
    }
}

/// A chunk's voxels with a one-voxel border from its 26 neighbours (zero outside the
/// world), as rows of x, then z, then y: padded voxel (x, y, z) is at
/// `x + BRICK * (z + BRICK * y)` and is world voxel `chunk * CHUNK - 1 + (x, y, z)`.
fn fill_brick(world: &World, chunk: IVec3) -> Box<[u8]> {
    let mut out = vec![0u8; BRICK_VOLUME].into_boxed_slice();
    // Padded index 0 is the neighbour's last voxel, 1..=CHUNK this chunk's, CHUNK + 1 the next one's first.
    let split = |p: i32| -> (i32, i32) {
        match p {
            0 => (-1, CHUNK - 1),
            p if p <= CHUNK => (0, p - 1),
            _ => (1, 0),
        }
    };
    let n = CHUNK as usize;
    for py in 0..BRICK {
        let (dy, ly) = split(py);
        for pz in 0..BRICK {
            let (dz, lz) = split(pz);
            let dst = (BRICK * (pz + BRICK * py)) as usize;
            let row = &mut out[dst..dst + BRICK as usize];
            let src_z = lz as usize;
            if let Some(slice) = world.chunk_slice(chunk + IVec3::new(-1, dy, dz), ly) {
                row[0] = slice[n - 1 + n * src_z];
            }
            if let Some(slice) = world.chunk_slice(chunk + IVec3::new(0, dy, dz), ly) {
                row[1..=n].copy_from_slice(&slice[n * src_z..n * src_z + n]);
            }
            if let Some(slice) = world.chunk_slice(chunk + IVec3::new(1, dy, dz), ly) {
                row[n + 1] = slice[n * src_z];
            }
        }
    }
    out
}

/// Outward normals of the six face directions, in the order of `SurfaceMesh::face_start`.
const FACE_NORMALS: [Vec3; 6] = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];

/// Plane positions a face of one chunk can lie on, along its normal: 0..=CHUNK.
const CHUNK_PLANES: usize = CHUNK as usize + 1;
/// The same for a cluster: 0..=CHUNK * CLUSTER.
const CLUSTER_PLANES: usize = (CHUNK * CLUSTER) as usize + 1;
/// The same for one octant of a cluster: 0..=CHUNK * OCT.
const OCT_PLANES: usize = (CHUNK * OCT) as usize + 1;

/// One chunk's surface as the GPU draws it, kept so its cluster can be re-merged.
#[derive(PartialEq)]
struct ChunkMesh {
    /// World-space corner (voxel corners sit on integers, so an unsigned integer keeps
    /// them exactly past the 65535 a 16-bit coordinate would wrap) and face index.
    vertices: Vec<[u32; 4]>,
    /// Chunk-local indices grouped by face direction, and within one direction by the
    /// plane the face lies on: faces of direction `f` on chunk-local plane `p` are
    /// `planes[f][p]..planes[f][p + 1]`.
    indices: Vec<u32>,
    planes: Box<[[u32; CHUNK_PLANES + 1]; 6]>,
    /// Bounds of all vertices.
    min: [u32; 3],
    max: [u32; 3],
    rendered_voxels: usize,
}

/// A chunk as [`build_chunk`] made it: its surface, and its padded brick when it has one.
struct BuiltChunk {
    mesh: Option<ChunkMesh>,
    brick: Option<Box<[u8]>>,
}

/// Meshes one chunk and packs it for the GPU; `None` when it has no faces.
///
/// A vertex's fourth component is the face index, plus bit 3, 4 or 5 when its x, y or z
/// lies on the chunk's upper boundary: from any vertex of a face, the shader then knows
/// which chunk (and so which brick) the face belongs to. Bits 6 and up are how far a
/// swaying plant corner sits above its root, or 0.
fn build_chunk_mesh(world: &World, chunk: IVec3, palette: &Palette) -> Option<ChunkMesh> {
    let mesh: SurfaceMesh = mesh_chunk_surface(world, chunk, palette);
    if mesh.indices.is_empty() {
        return None;
    }
    let origin = chunk * CHUNK;
    let mut min = [u32::MAX; 3];
    let mut max = [0u32; 3];
    let vertices: Vec<[u32; 4]> = mesh
        .vertices
        .iter()
        .map(|v: &SurfaceVertex| {
            let p = [
                (v.pos[0] as i32 + origin.x) as u32,
                (v.pos[1] as i32 + origin.y) as u32,
                (v.pos[2] as i32 + origin.z) as u32,
            ];
            let mut upper = 0u32;
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
                if p[a] as i32 == origin[a] + CHUNK {
                    upper |= 8 << a;
                }
            }
            [p[0], p[1], p[2], v.normal as u32 | upper | (v.sway.min(1023) << 6)]
        })
        .collect();
    // Counting sort of each direction's triangles by plane (all three corners share it).
    let mut indices = vec![0u32; mesh.indices.len()];
    let mut planes = Box::new([[0u32; CHUNK_PLANES + 1]; 6]);
    for f in 0..6 {
        let start = mesh.face_start[f] as usize;
        let end = if f == 5 { mesh.indices.len() } else { mesh.face_start[f + 1] as usize };
        let axis = f / 2;
        let plane_of = |t: &[u32]| (vertices[t[0] as usize][axis] as i32 - origin[axis]) as usize;
        let mut at = [0u32; CHUNK_PLANES + 1];
        for t in mesh.indices[start..end].chunks_exact(3) {
            at[plane_of(t) + 1] += 3;
        }
        at[0] = start as u32;
        for p in 1..=CHUNK_PLANES {
            at[p] += at[p - 1];
        }
        planes[f] = at;
        for t in mesh.indices[start..end].chunks_exact(3) {
            let slot = &mut at[plane_of(t)];
            indices[*slot as usize..*slot as usize + 3].copy_from_slice(t);
            *slot += 3;
        }
    }
    Some(ChunkMesh { vertices, indices, planes, min, max, rendered_voxels: mesh.rendered_voxels })
}

/// A chunk's mesh and, when it has faces, its padded brick. Pure, so many chunks can be
/// built on several threads at once.
fn build_chunk(world: &World, chunk: IVec3, palette: &Palette) -> BuiltChunk {
    let mesh = build_chunk_mesh(world, chunk, palette);
    let brick = mesh.as_ref().map(|_| fill_brick(world, chunk));
    BuiltChunk { mesh, brick }
}

/// Builds the given chunks, spread over all cores when there is more than one.
fn build_chunks(world: &World, palette: &Palette, chunks: &[IVec3]) -> Vec<BuiltChunk> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(chunks.len());
    if threads <= 1 {
        return chunks.iter().map(|&c| build_chunk(world, c, palette)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<BuiltChunk> = (0..chunks.len()).map(|_| BuiltChunk { mesh: None, brick: None }).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&chunk) = chunks.get(i) else { break };
                        done.push((i, build_chunk(world, chunk, palette)));
                    }
                    done
                })
            })
            .collect();
        for worker in workers {
            for (i, mesh) in worker.join().expect("chunk meshing thread panicked") {
                out[i] = mesh;
            }
        }
    });
    out
}

/// One chunk of a cluster: its bounds, and its place in the cluster in chunks.
struct Member {
    min: Vec3,
    max: Vec3,
    slot: IVec3,
}

/// One 2x2x2-chunk corner of a cluster. Its indices sit after the cluster-wide
/// plane runs and are only drawn when this corner is inside the view.
struct Octant {
    planes: Box<[[u32; OCT_PLANES + 1]; 6]>,
    /// Corner of this octant in voxels. Facing tests are relative to it.
    origin: Vec3,
    min: Vec3,
    max: Vec3,
}

fn octant_index(slot: IVec3) -> usize {
    (slot.x >> 1) as usize | (((slot.y >> 1) as usize) << 1) | (((slot.z >> 1) as usize) << 2)
}

fn octant_origin_slot(index: usize) -> IVec3 {
    IVec3::new((index as i32 & 1) * OCT, ((index as i32 >> 1) & 1) * OCT, ((index as i32 >> 2) & 1) * OCT)
}

/// Up to 4x4x4 chunks merged into one vertex and one index buffer. The indices are
/// grouped by face direction and, within a direction, sorted by the plane each face
/// lies on, so the faces that can face a point are one contiguous run per direction.
struct Cluster {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// Faces of direction `f` on cluster-local plane `p` are `planes[f][p]..planes[f][p + 1]`.
    planes: Box<[[u32; CLUSTER_PLANES + 1]; 6]>,
    /// The cluster's corner in voxels.
    origin: Vec3,
    /// Bounds of all vertices.
    min: Vec3,
    max: Vec3,
    members: Vec<Member>,
    /// Off-screen corners of a cluster that still overlaps the view. Empty when the
    /// cluster was merged with no chunks, which does not happen.
    octants: Vec<Octant>,
}

/// Appends `r` to `ranges`, joining it onto the last one when they touch.
fn push_range(ranges: &mut Vec<std::ops::Range<u32>>, r: std::ops::Range<u32>) {
    if r.is_empty() {
        return;
    }
    match ranges.last_mut() {
        Some(last) if last.end == r.start => last.end = r.end,
        _ => ranges.push(r),
    }
}

impl Cluster {
    fn triangles(&self) -> u64 {
        (self.planes[5][CLUSTER_PLANES] - self.planes[0][0]) as u64 / 3
    }

    fn face(&self, f: usize) -> std::ops::Range<u32> {
        self.planes[f][0]..self.planes[f][CLUSTER_PLANES]
    }

    /// The faces that can face a camera at `eye`. A face looks along its normal, so a
    /// +X face on plane x = p is seen from the front only when `eye.x > p`; the others
    /// are back faces (or edge-on) that culling would drop anyway. At most four runs:
    /// a -X suffix joins the +Y prefix after it, and -Y the +Z prefix.
    fn camera_ranges(&self, eye: Vec3, ranges: &mut Vec<std::ops::Range<u32>>) {
        append_facing_ranges(&self.planes, self.origin, eye, ranges);
    }
}

/// The six inward-facing clip planes of a DirectX/wgpu view-projection (z in 0..1).
fn frustum_planes(view_proj: Mat4) -> [glam::Vec4; 6] {
    let r0 = glam::Vec4::new(view_proj.x_axis.x, view_proj.y_axis.x, view_proj.z_axis.x, view_proj.w_axis.x);
    let r1 = glam::Vec4::new(view_proj.x_axis.y, view_proj.y_axis.y, view_proj.z_axis.y, view_proj.w_axis.y);
    let r2 = glam::Vec4::new(view_proj.x_axis.z, view_proj.y_axis.z, view_proj.z_axis.z, view_proj.w_axis.z);
    let r3 = glam::Vec4::new(view_proj.x_axis.w, view_proj.y_axis.w, view_proj.z_axis.w, view_proj.w_axis.w);
    [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2]
}

/// World-space bounds of a model mesh after `matrix` (rotation and scale included).
fn transformed_aabb(min: Vec3, max: Vec3, matrix: &Mat4) -> (Vec3, Vec3) {
    let mut lo = Vec3::MAX;
    let mut hi = Vec3::MIN;
    for i in 0..8 {
        let corner = Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        );
        let p = matrix.transform_point3(corner);
        lo = lo.min(p);
        hi = hi.max(p);
    }
    (lo, hi)
}

/// True when the box may meet the view. A box that only touches a plane still counts,
/// so a chunk sitting on the edge of the screen is not dropped.
fn aabb_in_frustum(planes: &[glam::Vec4; 6], min: Vec3, max: Vec3) -> bool {
    for p in planes {
        let px = if p.x >= 0.0 { max.x } else { min.x };
        let py = if p.y >= 0.0 { max.y } else { min.y };
        let pz = if p.z >= 0.0 { max.z } else { min.z };
        if p.x * px + p.y * py + p.z * pz + p.w < 0.0 {
            return false;
        }
    }
    true
}

/// Faces of `planes` (cumulative index starts, one past the last plane at the end)
/// that look toward `eye`. `origin` is the local zero of those plane indices.
fn append_facing_ranges<const N: usize>(
    planes: &[[u32; N]; 6],
    origin: Vec3,
    eye: Vec3,
    ranges: &mut Vec<std::ops::Range<u32>>,
) {
    const EPS: f32 = 1e-3;
    let slots = N - 1;
    let last = slots as f32;
    for axis in 0..3 {
        let local = eye[axis] - origin[axis];
        // +: planes p < local (integers p <= ceil(local) - 1).
        let below = (local + EPS).ceil().clamp(0.0, last) as usize;
        let f = axis * 2;
        push_range(ranges, planes[f][0]..planes[f][below]);
        // -: planes p > local.
        let above = ((local - EPS).floor() + 1.0).clamp(0.0, last) as usize;
        let f = axis * 2 + 1;
        push_range(ranges, planes[f][above]..planes[f][slots]);
    }
}

/// Appends `parts` grouped by face direction and plane. `slot` is in chunks relative
/// to the group's own corner. Returns the cumulative index starts.
fn append_grouped<const N: usize>(
    indices: &mut Vec<u32>,
    parts: &[(IVec3, &ChunkMesh, u32)],
) -> Box<[[u32; N]; 6]> {
    let plane_count = N - 1;
    let mut planes = Box::new([[0u32; N]; 6]);
    for (f, starts) in planes.iter_mut().enumerate() {
        let axis = f / 2;
        for p in 0..plane_count {
            starts[p] = indices.len() as u32;
            for (slot, mesh, first) in parts {
                let local = p as i32 - slot[axis] * CHUNK;
                if (0..CHUNK_PLANES as i32).contains(&local) {
                    let (s, e) = (mesh.planes[f][local as usize], mesh.planes[f][local as usize + 1]);
                    indices.extend(mesh.indices[s as usize..e as usize].iter().map(|&v| v + first));
                }
            }
        }
        starts[plane_count] = indices.len() as u32;
    }
    planes
}

/// Face directions lit by a light shining along `-toward`; the others are back faces
/// (or edge-on) in its orthographic view and draw nothing.
fn faces_lit(toward: Vec3) -> u8 {
    let mut mask = 0;
    for (f, n) in FACE_NORMALS.iter().enumerate() {
        if n.dot(toward) > -1e-5 {
            mask |= 1 << f;
        }
    }
    mask
}

/// A rectangle of shadow-map texels, `[x0, y0, x1, y1)`.
type TexelRect = [u32; 4];

/// The shadow-map texels a box can cover, one texel wider all round.
fn light_rect(light: &Mat4, min: Vec3, max: Vec3) -> Option<TexelRect> {
    let mut lo = glam::Vec2::splat(f32::MAX);
    let mut hi = glam::Vec2::splat(f32::MIN);
    for i in 0..8 {
        let corner = Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        );
        let p = light.project_point3(corner);
        let t = glam::Vec2::new(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5) * SHADOW_SIZE as f32;
        lo = lo.min(t);
        hi = hi.max(t);
    }
    let size = SHADOW_SIZE as f32;
    let x0 = (lo.x.floor() - 1.0).clamp(0.0, size) as u32;
    let y0 = (lo.y.floor() - 1.0).clamp(0.0, size) as u32;
    let x1 = (hi.x.ceil() + 1.0).clamp(0.0, size) as u32;
    let y1 = (hi.y.ceil() + 1.0).clamp(0.0, size) as u32;
    (x0 < x1 && y0 < y1).then_some([x0, y0, x1, y1])
}

/// One cluster column of distant terrain at low detail (see [`crate::far`]), drawn
/// while the column's full-detail chunks are not resident.
struct FarTile {
    /// The level drawn up close and into the shadow map.
    fine: FarLevel,
    /// The level drawn near the horizon, in cells twice as large.
    coarse: FarLevel,
    /// Bounds of both levels.
    min: Vec3,
    max: Vec3,
}

/// One level of detail of a [`FarTile`].
struct FarLevel {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// Triangles of face direction `f` are `face_start[f]..face_start[f + 1]`.
    face_start: [u32; 7],
}

impl FarTile {
    /// Triangles the face directions in `faces` have in the fine level.
    fn triangles(&self, faces: u8) -> u64 {
        (0..6).filter(|f| faces & (1 << f) != 0).map(|f| self.fine.face(f).len() as u64 / 3).sum()
    }

    /// Face directions that can be seen from `eye`: a +X face only from beyond the
    /// tile's lowest x, and so on.
    fn faces_towards(&self, eye: Vec3) -> u8 {
        let mut mask = 0;
        for axis in 0..3 {
            if eye[axis] > self.min[axis] {
                mask |= 1 << (axis * 2);
            }
            if eye[axis] < self.max[axis] {
                mask |= 1 << (axis * 2 + 1);
            }
        }
        mask
    }
}

impl FarLevel {
    fn face(&self, f: usize) -> std::ops::Range<u32> {
        self.face_start[f]..self.face_start[f + 1]
    }

    /// Draws the face directions in `faces`; returns the triangles and draw calls.
    fn draw(&self, pass: &mut wgpu::RenderPass, faces: u8, ranges: &mut Vec<std::ops::Range<u32>>) -> (u64, u32) {
        ranges.clear();
        for f in (0..6).filter(|f| faces & (1 << f) != 0) {
            push_range(ranges, self.face(f));
        }
        if ranges.is_empty() {
            return (0, 0);
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        let (mut triangles, mut calls) = (0, 0);
        for r in ranges.drain(..) {
            triangles += r.len() as u64 / 3;
            calls += 1;
            pass.draw_indexed(r, 0, 0..1);
        }
        (triangles, calls)
    }
}

/// The key a far tile has in a shadow rebuild queue, next to the cluster keys: no
/// cluster has a negative y.
fn far_queue_key(column: (i32, i32)) -> IVec3 {
    IVec3::new(column.0, -1, column.1)
}

/// Draws every face turned towards the light of the far `tiles`.
fn draw_lit_far<'a>(
    pass: &mut wgpu::RenderPass,
    tiles: impl Iterator<Item = &'a FarTile>,
    lit: u8,
    stats: &mut DrawStats,
) {
    let mut ranges = Vec::new();
    for t in tiles {
        let (triangles, calls) = t.fine.draw(pass, lit, &mut ranges);
        stats.shadow_triangles += triangles;
        stats.draw_calls += calls;
    }
}

/// Draws every face turned towards the light (the faces in `lit`) of `clusters`.
fn draw_lit_clusters<'a>(
    pass: &mut wgpu::RenderPass,
    clusters: impl Iterator<Item = &'a Cluster>,
    lit: u8,
    stats: &mut DrawStats,
) {
    let mut ranges = Vec::new();
    for c in clusters {
        ranges.clear();
        for f in (0..6).filter(|f| lit & (1 << f) != 0) {
            push_range(&mut ranges, c.face(f));
        }
        if ranges.is_empty() {
            continue;
        }
        pass.set_vertex_buffer(0, c.vertices.slice(..));
        pass.set_index_buffer(c.indices.slice(..), wgpu::IndexFormat::Uint32);
        for r in ranges.drain(..) {
            stats.shadow_triangles += r.len() as u64 / 3;
            stats.draw_calls += 1;
            pass.draw_indexed(r, 0, 0..1);
        }
    }
}

/// Redraws `rects` of a world shadow map drawn with `light`: back to far depth inside
/// each one, then everything that can land there again, which is what a full rebuild
/// would draw on those texels. `pipelines` are the clear and the shadow pipeline and the
/// globals carrying `light`.
fn redraw_shadow_rects(
    pass: &mut wgpu::RenderPass,
    clusters: &HashMap<IVec3, Cluster>,
    far: &[&FarTile],
    rects: &[TexelRect],
    light: &Mat4,
    lit: u8,
    (clear, shadow, globals): (&wgpu::RenderPipeline, &wgpu::RenderPipeline, &wgpu::BindGroup),
    stats: &mut DrawStats,
) {
    if rects.is_empty() {
        return;
    }
    let mut ranges = Vec::new();
    // Where each cluster can land, worked out once for all the rectangles.
    let reach: Vec<(TexelRect, &Cluster)> =
        clusters.values().filter_map(|c| light_rect(light, c.min, c.max).map(|r| (r, c))).collect();
    let far_reach: Vec<(TexelRect, &FarTile)> =
        far.iter().filter_map(|&t| light_rect(light, t.min, t.max).map(|r| (r, t))).collect();
    for rect in rects {
        pass.set_scissor_rect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
        pass.set_pipeline(clear);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(shadow);
        pass.set_bind_group(0, globals, &[]);
        stats.draw_calls += 1;
        for &(_, c) in reach.iter().filter(|(r, _)| rects_overlap(r, rect)) {
            // Chunk layers along each axis holding a chunk that can reach the rectangle.
            let mut layers = [[false; CLUSTER as usize]; 3];
            for m in &c.members {
                if light_rect(light, m.min, m.max).is_some_and(|r| rects_overlap(&r, rect)) {
                    for axis in 0..3 {
                        layers[axis][m.slot[axis] as usize] = true;
                    }
                }
            }
            ranges.clear();
            for f in (0..6).filter(|f| lit & (1 << f) != 0) {
                let hit = &layers[f / 2];
                let mut s = 0;
                while s < hit.len() {
                    if !hit[s] {
                        s += 1;
                        continue;
                    }
                    let first = s;
                    while s < hit.len() && hit[s] {
                        s += 1;
                    }
                    // Chunk layers first..s hold planes first * CHUNK ..= s * CHUNK.
                    let lo = first * CHUNK as usize;
                    let hi = s * CHUNK as usize + 1;
                    push_range(&mut ranges, c.planes[f][lo]..c.planes[f][hi]);
                }
            }
            if ranges.is_empty() {
                continue;
            }
            pass.set_vertex_buffer(0, c.vertices.slice(..));
            pass.set_index_buffer(c.indices.slice(..), wgpu::IndexFormat::Uint32);
            for r in ranges.drain(..) {
                stats.shadow_triangles += r.len() as u64 / 3;
                stats.draw_calls += 1;
                pass.draw_indexed(r, 0, 0..1);
            }
        }
        for &(_, t) in far_reach.iter().filter(|(r, _)| rects_overlap(r, rect)) {
            let (triangles, calls) = t.fine.draw(pass, lit, &mut ranges);
            stats.shadow_triangles += triangles;
            stats.draw_calls += calls;
        }
    }
}

fn rects_overlap(a: &TexelRect, b: &TexelRect) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

fn rect_area(r: &TexelRect) -> u64 {
    (r[2] - r[0]) as u64 * (r[3] - r[1]) as u64
}

/// Joins overlapping rectangles wherever their union is no larger than the two of them
/// apart, so few texels are redrawn twice without a ring of streamed-in chunks turning
/// into one box around the whole ring. Rectangles left overlapping are still right: each
/// is cleared and gets everything that can land in it redrawn.
fn merge_rects(mut rects: Vec<TexelRect>) -> Vec<TexelRect> {
    loop {
        let mut changed = false;
        let mut i = 0;
        while i < rects.len() {
            let mut j = i + 1;
            while j < rects.len() {
                let (a, b) = (rects[i], rects[j]);
                let union = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                if rects_overlap(&a, &b) && rect_area(&union) <= rect_area(&a) + rect_area(&b) {
                    rects[i] = union;
                    rects.swap_remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !changed {
            return rects;
        }
    }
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
    if adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        required_features |= wgpu::Features::TIMESTAMP_QUERY;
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
    far_pipeline: wgpu::RenderPipeline,
    haze_pipeline: wgpu::RenderPipeline,
    overlay_pipeline: wgpu::RenderPipeline,
    globals: wgpu::Buffer,
    globals_group: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,
    /// Terrain-only shadow maps: `world_shadow_views[baked_slot]` is in use, the other
    /// receives a rebuild spread over several frames.
    world_shadow_views: [wgpu::TextureView; 2],
    baked_slot: usize,
    rebuild_globals: wgpu::Buffer,
    rebuild_globals_group: wgpu::BindGroup,
    rebuild: Option<ShadowRebuild>,
    /// Triangles per frame for that rebuild.
    rebuild_budget: u64,
    /// Nearest compare for the light-shaft march: one tap per step instead of a 2x2 filter.
    haze_shadow_sampler: wgpu::Sampler,
    sky_view: wgpu::TextureView,
    sky_sampler: wgpu::Sampler,
    /// Last (sun, moon) directions baked into `sky_view`, so we only redraw when they move.
    last_sky_dirs: Option<(Vec3, Vec3)>,
    /// Resets shadow-map depth to far inside the scissor rectangle.
    shadow_clear_pipeline: wgpu::RenderPipeline,
    /// Copies the terrain shadow into the model shadow map inside the scissor rectangle.
    shadow_copy_pipeline: wgpu::RenderPipeline,
    shadow_copy_groups: [wgpu::BindGroup; 2],
    /// Shadow-map texels the models covered when they were last drawn into it.
    last_model_rects: Vec<TexelRect>,
    /// True when the whole world shadow must be re-rendered (a new world).
    shadow_dirty: bool,
    /// Chunks whose geometry changed since the world shadow was drawn; only the
    /// shadow-map texels they can cover are redrawn.
    shadow_chunks: Vec<IVec3>,
    /// Light direction and matrix the world shadow map was built with.
    baked_dir: Option<Vec3>,
    baked_light: Option<(Mat4, f32)>,
    /// Centre of a camera-fitted shadow, when the world is too big for one map of it.
    baked_focus: Option<Vec3>,
    last_shadow_models: Vec<(u32, u64, [f32; 16])>,
    /// The shadow map and sky LUT as the scene pass reads them.
    scene_group: wgpu::BindGroup,
    haze_layout: wgpu::BindGroupLayout,
    targets: Option<Targets>,
    /// Cached occupancy meshes per non-empty 32^3 chunk (world-space vertex positions).
    chunk_meshes: HashMap<IVec3, ChunkMesh>,
    voxels: VoxelPool,
    /// Merged GPU vertex/index buffers per 4x4x4 chunk cluster (~50x fewer draw calls).
    clusters: HashMap<IVec3, Cluster>,
    /// Clusters whose GPU buffers need re-concatenation before the next draw.
    dirty_clusters: HashSet<IVec3>,
    /// Reused while re-merging a cluster.
    merge_vertices: Vec<[u32; 4]>,
    merge_indices: Vec<u32>,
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
    /// GPU pass timers; only set while [`profile`] is measuring.
    timing: Option<PassTiming>,
    /// What the last `draw` did, for [`profile`].
    last_draw: DrawStats,
    /// Time the last `remesh` spent on uploads and cluster merging, after meshing.
    last_merge_ms: f64,
    /// Chunks the last terrain update built.
    last_built: usize,
    /// Cluster columns (x, z in clusters) whose chunks' meshes and bricks are resident.
    /// Terrain comes and goes a whole cluster column at a time, so a cluster is merged
    /// once when it streams in and simply dropped when it is evicted.
    columns: HashSet<(i32, i32)>,
    /// Camera column and load radius around which every column is resident.
    settled: Option<(i32, i32, i32)>,
    /// Low-detail terrain per cluster column, drawn for the columns that are not in
    /// `columns`: `None` for a column with nothing in it. A column gets its tile when a
    /// new world is loaded, unless it is resident then; that one gets it when it is evicted.
    far: HashMap<(i32, i32), Option<FarTile>>,
    /// Columns whose voxels changed since their far tile was built.
    far_dirty: HashSet<(i32, i32)>,
    /// Far tiles whose column centre is farther than this many chunks from the camera
    /// are not kept. `i32::MAX` keeps the whole map.
    far_horizon: i32,
}

/// Names of the timed passes, in the order of [`FrameProfile::passes`].
pub const PASS_NAMES: [&str; 6] = ["world shadow", "model shadow", "sky lut", "scene", "haze", "overlay"];

struct PassTiming {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
}

#[derive(Clone, Copy, Default)]
struct DrawStats {
    ran: [bool; 6],
    visible_triangles: u64,
    shadow_triangles: u64,
    draw_calls: u32,
    /// The whole world shadow map was redrawn at once (a new world or a light that jumped).
    full_shadow: bool,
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

/// The cluster column (x, z in clusters) a chunk belongs to.
fn column_of(chunk: IVec3) -> (i32, i32) {
    (chunk.x >> CLUSTER_SHIFT, chunk.z >> CLUSTER_SHIFT)
}

/// True when the centre of any chunk column of cluster column `column` is within
/// `radius_chunks` of `eye` on the ground plane.
fn cluster_column_within(column: (i32, i32), eye: Vec3, radius_chunks: i32) -> bool {
    if radius_chunks < 0 {
        return false;
    }
    // The chunk column nearest the eye, clamped into the cluster column.
    let near = |c: i32, e: f32| ((e / CHUNK as f32).floor() as i32).clamp(c << CLUSTER_SHIFT, (c << CLUSTER_SHIFT) + CLUSTER - 1);
    chunk_xz_within(IVec3::new(near(column.0, eye.x), 0, near(column.1, eye.z)), eye, radius_chunks)
}

/// True when `chunk`'s centre is within `radius_chunks` of `eye` on the ground plane.
fn chunk_xz_within(chunk: IVec3, eye: Vec3, radius_chunks: i32) -> bool {
    if radius_chunks < 0 {
        return false;
    }
    let reach = radius_chunks as f32 * CHUNK as f32;
    let centre = (chunk * CHUNK).as_vec3() + Vec3::splat(CHUNK as f32 * 0.5);
    let dx = centre.x - eye.x;
    let dz = centre.z - eye.z;
    dx * dx + dz * dz <= reach * reach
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
        // The same globals with the light of a shadow map being built over several frames.
        let rebuild_globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rebuild globals"),
            size: std::mem::size_of::<Globals>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let rebuild_globals_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rebuild globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: rebuild_globals.as_entire_binding() }],
        });

        // The shadow map the scene samples, and the terrain-only maps it is rebuilt from:
        // the one in use, and the one a drifting light is being redrawn into.
        let (_, shadow_view) = Self::depth_target(
            &device,
            SHADOW_SIZE,
            SHADOW_SIZE,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let world_shadow_views = [0, 1].map(|_| {
            Self::depth_target(
                &device,
                SHADOW_SIZE,
                SHADOW_SIZE,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .1
        });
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
        let surface_attributes = wgpu::vertex_attr_array![0 => Uint32x4];
        let surface_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<[u32; 4]>() as u64,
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

        // A load-op clear ignores the scissor; this far-depth triangle does not.
        let shadow_clear_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow clear"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let shadow_clear_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow clear"),
            layout: Some(&shadow_clear_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_far"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        // Copies terrain shadow depth into the model shadow map inside the scissor rectangle.
        let shadow_copy_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow copy"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let shadow_copy_groups = world_shadow_views.each_ref().map(|view| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow copy"),
                layout: &shadow_copy_layout,
                entries: &[wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(view) }],
            })
        });
        let shadow_copy_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow copy"),
            bind_group_layouts: &[Some(&shadow_copy_layout)],
            immediate_size: 0,
        });
        let shadow_copy_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow copy"),
            layout: Some(&shadow_copy_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_far"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_copy_depth"),
                compilation_options: Default::default(),
                targets: &[],
            }),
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

        let far_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("distant terrain"),
            layout: Some(&world_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_distant"),
                compilation_options: Default::default(),
                buffers: &surface_buffers,
            },
            primitive: solid,
            depth_stencil: depth_stencil.clone(),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_distant"),
                compilation_options: Default::default(),
                targets: &[Some(SCENE_FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });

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
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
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
            device,
            queue,
            shadow_pipeline,
            world_shadow_pipeline,
            sky_pipeline,
            scene_pipeline,
            world_pipeline,
            far_pipeline,
            haze_pipeline,
            overlay_pipeline,
            globals,
            globals_group,
            shadow_view,
            world_shadow_views,
            baked_slot: 0,
            rebuild_globals,
            rebuild_globals_group,
            rebuild: None,
            rebuild_budget: SHADOW_REBUILD_TRIS,
            haze_shadow_sampler,
            sky_view,
            sky_sampler,
            last_sky_dirs: None,
            shadow_clear_pipeline,
            shadow_copy_pipeline,
            shadow_copy_groups,
            last_model_rects: Vec::new(),
            shadow_dirty: true,
            shadow_chunks: Vec::new(),
            baked_dir: None,
            baked_light: None,
            baked_focus: None,
            last_shadow_models: Vec::new(),
            scene_group,
            haze_layout,
            targets: None,
            chunk_meshes: HashMap::new(),
            voxels,
            clusters: HashMap::new(),
            dirty_clusters: HashSet::new(),
            merge_vertices: Vec::new(),
            merge_indices: Vec::new(),
            chunk_rendered_voxels: 0,
            models: HashMap::new(),
            linear_target: format.has_srgb_suffix(),
            timing: None,
            last_draw: DrawStats::default(),
            last_merge_ms: 0.0,
            last_built: 0,
            columns: HashSet::new(),
            settled: None,
            far: HashMap::new(),
            far_dirty: HashSet::new(),
            // Until a frame says otherwise, keep every far tile: tests and a world that
            // fits the view both want the whole map.
            far_horizon: i32::MAX,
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

    /// Rebuilds the meshes of up to `max` chunks whose voxels changed, among the chunks
    /// that are resident (all of them after [`remesh_all`](Self::remesh_all)).
    /// Spreading this over frames is what keeps a big blast from stalling the game.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn remesh(&mut self, world: &mut World, palette: &Palette, max: usize) {
        let chunks: Vec<IVec3> =
            world.take_dirty(max).into_iter().filter(|&c| self.columns.contains(&column_of(c))).collect();
        self.build(world, palette, &chunks);
    }

    pub fn rendered_chunk_voxels(&self) -> usize {
        self.chunk_rendered_voxels
    }

    /// Throws away all chunk meshes and builds every one from scratch,
    /// leaving the world's change tracking alone.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn remesh_all(&mut self, world: &World, palette: &Palette) {
        self.discard_chunk_meshes(world);
        let size = world.size_chunks();
        let mut chunks = Vec::new();
        for z in 0..size.z {
            for x in 0..size.x {
                self.columns.insert(column_of(IVec3::new(x, 0, z)));
                chunks.extend((0..size.y).map(|y| IVec3::new(x, y, z)).filter(|&c| !world.chunk_is_empty(c)));
            }
        }
        self.build(world, palette, &chunks);
        // A new world's shadow map is drawn whole; no rectangles needed.
        self.shadow_chunks.clear();
    }

    /// The window's per-frame terrain step, shared with [`profile`]: a replaced world
    /// (`engine.full_remesh`) builds the neighbourhood of the camera at once; otherwise a
    /// few edited chunks are rebuilt and the chunks the camera has come near stream in.
    pub(crate) fn prepare(&mut self, engine: &mut Engine) {
        use crate::app::{MESH_EVICT_CHUNKS, MESH_LOAD_CHUNKS, REMESH_PER_FRAME, STREAM_PER_FRAME};
        // Low-detail tiles are kept out to the far plane, not to the edge of the world.
        // A map that grows past what the camera can see does not build a mesh for it.
        let horizon = ((engine.camera.far / CHUNK as f32).ceil() as i32 + CLUSTER).max(MESH_LOAD_CHUNKS + CLUSTER * 2);
        self.far_horizon = horizon.max(1);
        let reset = std::mem::take(&mut engine.full_remesh);
        self.retain_near(
            &mut engine.world,
            &engine.palette,
            engine.camera.pos,
            MESH_LOAD_CHUNKS,
            MESH_EVICT_CHUNKS,
            if reset { 0 } else { REMESH_PER_FRAME },
            if reset { usize::MAX } else { STREAM_PER_FRAME },
            reset,
        );
        engine.set_rendered_chunk_voxels(self.rendered_chunk_voxels());
    }

    /// Keeps meshes, GPU cluster buffers and voxel bricks only for chunks near `eye`.
    ///
    /// `load_chunks` is how far (in chunks, measured on x/z) missing terrain is
    /// built. `evict_chunks` is farther, so a chunk is not dropped the instant
    /// it crosses the load radius. On `reset` every mesh is thrown away first
    /// — the world was replaced — and the whole neighbourhood is built.
    /// Otherwise at most `dirty_budget` edited chunks and `stream_budget` newly
    /// entered chunks are built (a column of chunks is never split, so the
    /// stream budget can be passed by part of one column). Edited chunks outside
    /// the resident neighbourhood leave the dirty queue without a mesh; they are
    /// built from the current voxels when the camera comes back.
    ///
    /// Chunks that stream in or are evicted change what casts shadows; they go
    /// to the shadow map through the same partial update as edits.
    #[allow(clippy::too_many_arguments)]
    pub fn retain_near(
        &mut self,
        world: &mut World,
        palette: &Palette,
        eye: Vec3,
        load_chunks: i32,
        evict_chunks: i32,
        dirty_budget: usize,
        stream_budget: usize,
        reset: bool,
    ) {
        if reset {
            self.load_around(world, palette, eye, load_chunks);
            // The neighbourhood is built from the voxels as they are now. Drop the
            // launch backlog so later frames do not mesh the rest of the map.
            world.take_dirty(usize::MAX);
            // Moving keeps chunks out to the evict radius, and the camera may move away
            // from the world's edge: make room for a whole evict disc of terrain like this
            // now rather than grow the atlas (a copy of all of it) while the camera moves.
            // Whole cluster columns stay while any of their chunk columns is in reach: half
            // a cluster more on average.
            let size = world.size_chunks();
            let reach = (evict_chunks.max(load_chunks).max(0) + CLUSTER / 2) as f64;
            let disc = (std::f64::consts::PI * reach * reach).min((size.x * size.z) as f64);
            let columns = self.columns.len().max(1) * (CLUSTER * CLUSTER) as usize;
            let per_column = self.voxels.slots.len() as f64 / columns as f64;
            let more = ((disc * per_column).ceil() as usize).saturating_sub(self.voxels.slots.len());
            let device = self.device.clone();
            let queue = self.queue.clone();
            self.voxels.reserve(&device, &queue, more, false);
            return;
        }
        let evicted = self.evict_beyond(world, eye, evict_chunks);
        let dirty = world.take_dirty(dirty_budget);
        for &c in &dirty {
            let column = column_of(c);
            if self.far.contains_key(&column) {
                self.far_dirty.insert(column);
            }
        }
        let mut chunks: Vec<IVec3> = dirty.into_iter().filter(|&c| self.columns.contains(&column_of(c))).collect();
        self.stream_missing(world, eye, load_chunks, stream_budget, &mut chunks);
        self.build(world, palette, &chunks);

        // Land that just lost its full detail needs a far tile at once, or it would be a
        // hole; changed tiles that are on screen follow a few a frame. A changed tile
        // under resident terrain waits until that terrain is evicted.
        let mut tiles: Vec<(i32, i32)> =
            evicted.into_iter().filter(|c| !self.far.contains_key(c) || self.far_dirty.contains(c)).collect();
        let shown: Vec<(i32, i32)> = self
            .far_dirty
            .iter()
            .copied()
            .filter(|c| !self.columns.contains(c) && !tiles.contains(c))
            .take(crate::app::FAR_REBUILD_PER_FRAME)
            .collect();
        tiles.extend(shown);
        self.build_far(world, &tiles);
        self.stream_far(world, eye, crate::app::FAR_STREAM_PER_FRAME);
    }

    /// Builds the far tiles of `columns` from the voxels as they are now.
    fn build_far(&mut self, world: &World, columns: &[(i32, i32)]) {
        if columns.is_empty() {
            return;
        }
        let top = world.size_chunks().y - 1;
        for (&column, mesh) in columns.iter().zip(build_far_tiles(world, columns, CLUSTER)) {
            self.far_dirty.remove(&column);
            let level = |m: &FarMesh| FarLevel {
                vertices: self.fill_buffer(None, bytemuck::cast_slice(&m.vertices), wgpu::BufferUsages::VERTEX),
                indices: self.fill_buffer(None, bytemuck::cast_slice(&m.indices), wgpu::BufferUsages::INDEX),
                face_start: m.face_start,
            };
            let corner = |c: [u32; 3]| Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32);
            let tile = mesh.map(|[fine, coarse]| FarTile {
                fine: level(&fine),
                coarse: level(&coarse),
                min: corner(fine.min).min(corner(coarse.min)),
                max: corner(fine.max).max(corner(coarse.max)),
            });
            // What the old and the new tile can shade is redrawn in the shadow map.
            let height = |t: &Option<FarTile>| t.as_ref().map_or(-1, |t| (t.max.y as i32 - 1).div_euclid(CHUNK));
            let old = self.far.insert(column, tile);
            let reach = height(&old.flatten()).max(height(&self.far[&column])).min(top);
            if reach >= 0 {
                for i in 0..CLUSTER * CLUSTER {
                    let (x, z) = ((column.0 << CLUSTER_SHIFT) + i % CLUSTER, (column.1 << CLUSTER_SHIFT) + i / CLUSTER);
                    self.shadow_chunks.extend([IVec3::new(x, 0, z), IVec3::new(x, reach, z)]);
                }
            }
        }
    }

    /// Builds far tiles within [`Self::far_horizon`] of `eye`. The first batch is large
    /// enough that the current yard appears at once; a bigger map streams the rest.
    /// Resident columns get a tile too, so walking away from them later costs no build.
    /// A world that is resident as a whole has no use for any.
    fn build_far_beyond(&mut self, world: &World, eye: Vec3) {
        self.stream_far(world, eye, crate::app::FAR_SYNC_TILES);
    }

    /// Cluster-column index range on one axis whose centres can lie within `horizon`
    /// chunks of `eye`. Inclusive of the disc, clipped to `0..clusters`.
    fn columns_along(eye: f32, horizon: f32, clusters: i32) -> (i32, i32) {
        let eye_c = eye / CHUNK as f32;
        let half = (CLUSTER / 2) as f32;
        let scale = CLUSTER as f32;
        let lo = ((eye_c - horizon - half) / scale).floor() as i32;
        let hi = ((eye_c + horizon - half) / scale).floor() as i32 + 1;
        let lo = lo.max(0);
        (lo, hi.max(lo).min(clusters.max(0)))
    }

    /// Distance in chunks from `eye` to the centre of a cluster column.
    fn column_dist_chunks(column: (i32, i32), eye: Vec3) -> f32 {
        let cx = ((column.0 << CLUSTER_SHIFT) + CLUSTER / 2) as f32;
        let cz = ((column.1 << CLUSTER_SHIFT) + CLUSTER / 2) as f32;
        let dx = eye.x / CHUNK as f32 - cx;
        let dz = eye.z / CHUNK as f32 - cz;
        dx.hypot(dz)
    }

    /// Drops far tiles past the horizon and builds up to `budget` missing ones, nearest first.
    fn stream_far(&mut self, world: &World, eye: Vec3, budget: usize) {
        let horizon = self.far_horizon.max(0) as f32;
        let keep = horizon + crate::app::FAR_EVICT_MARGIN as f32;
        let stale: Vec<(i32, i32)> =
            self.far.keys().copied().filter(|&c| Self::column_dist_chunks(c, eye) > keep).collect();
        for c in stale {
            self.far.remove(&c);
            self.far_dirty.remove(&c);
        }
        if self.far.len() > crate::app::FAR_TILE_CAP {
            let mut have: Vec<(i32, i32)> = self.far.keys().copied().collect();
            have.sort_by(|a, b| Self::column_dist_chunks(*b, eye).total_cmp(&Self::column_dist_chunks(*a, eye)));
            let extra = self.far.len() - crate::app::FAR_TILE_CAP;
            for c in have.into_iter().take(extra) {
                self.far.remove(&c);
                self.far_dirty.remove(&c);
            }
        }
        if budget == 0 {
            return;
        }
        let size = world.size_chunks();
        let clusters_x = (size.x + CLUSTER - 1) >> CLUSTER_SHIFT;
        let clusters_z = (size.z + CLUSTER - 1) >> CLUSTER_SHIFT;
        // Only the columns the camera can see. A map past the far plane is not visited.
        let (x0, x1) = Self::columns_along(eye.x, horizon, clusters_x);
        let (z0, z1) = Self::columns_along(eye.z, horizon, clusters_z);
        let mut missing = Vec::new();
        for z in z0..z1 {
            for x in x0..x1 {
                let column = (x, z);
                if self.far.contains_key(&column) {
                    continue;
                }
                if Self::column_dist_chunks(column, eye) > horizon {
                    continue;
                }
                missing.push(column);
            }
        }
        if missing.is_empty() || missing.iter().all(|c| self.columns.contains(c)) {
            return;
        }
        if missing.len() > budget {
            missing.sort_by(|a, b| Self::column_dist_chunks(*a, eye).total_cmp(&Self::column_dist_chunks(*b, eye)));
            missing.truncate(budget);
        }
        self.build_far(world, &missing);
    }

    /// Throws everything away and builds the terrain within `load_chunks` of `eye` from
    /// the voxels as they are, leaving the world's change tracking alone.
    fn load_around(&mut self, world: &World, palette: &Palette, eye: Vec3, load_chunks: i32) {
        self.discard_chunk_meshes(world);
        let mut chunks = Vec::new();
        self.stream_missing(world, eye, load_chunks, usize::MAX, &mut chunks);
        self.build(world, palette, &chunks);
        self.build_far_beyond(world, eye);
        // A new world's shadow map is drawn whole; no rectangles needed.
        self.shadow_chunks.clear();
    }

    /// Forgets every chunk, ready for `world` (which may have a different size).
    fn discard_chunk_meshes(&mut self, world: &World) {
        self.chunk_meshes.clear();
        self.clusters.clear();
        self.dirty_clusters.clear();
        self.shadow_chunks.clear();
        self.columns.clear();
        self.settled = None;
        self.far.clear();
        self.far_dirty.clear();
        self.chunk_rendered_voxels = 0;
        self.shadow_dirty = true;
        self.rebuild = None;
        let device = self.device.clone();
        let queue = self.queue.clone();
        self.voxels.reset(&device, &queue, world.size_chunks());
    }

    /// Drops the meshes and bricks of cluster columns that have no chunk column whose
    /// centre is within `evict_chunks` of `eye`, and returns those columns.
    fn evict_beyond(&mut self, world: &World, eye: Vec3, evict_chunks: i32) -> Vec<(i32, i32)> {
        let stale: Vec<(i32, i32)> =
            self.columns.iter().copied().filter(|&c| !cluster_column_within(c, eye, evict_chunks)).collect();
        for &(x, z) in &stale {
            self.columns.remove(&(x, z));
            for y in 0..(world.size_chunks().y + CLUSTER - 1) >> CLUSTER_SHIFT {
                let cc = IVec3::new(x, y, z);
                self.clusters.remove(&cc);
                self.dirty_clusters.remove(&cc);
                let base = cc << CLUSTER_SHIFT;
                for i in 0..CLUSTER * CLUSTER * CLUSTER {
                    let chunk = base + IVec3::new(i % CLUSTER, i / (CLUSTER * CLUSTER), (i / CLUSTER) % CLUSTER);
                    self.voxels.free_chunk(&self.queue, chunk);
                    if let Some(old) = self.chunk_meshes.remove(&chunk) {
                        self.chunk_rendered_voxels -= old.rendered_voxels;
                        self.shadow_chunks.push(chunk);
                    }
                }
            }
        }
        stale
    }

    /// Queues the non-empty chunks of cluster columns that reach inside `load_chunks` and
    /// are not resident yet, a whole cluster column at a time, until `budget` chunks are
    /// queued (one cluster column may go past it). Nearer rings come first so the ground
    /// under the camera appears before the horizon.
    fn stream_missing(&mut self, world: &World, eye: Vec3, load_chunks: i32, budget: usize, out: &mut Vec<IVec3>) {
        if budget == 0 || load_chunks < 0 {
            return;
        }
        let size = world.size_chunks();
        let cx = (eye.x / CHUNK as f32).floor() as i32;
        let cz = (eye.z / CHUNK as f32).floor() as i32;
        // Columns inside the load radius are never evicted (they are well inside the evict
        // radius), so once everything around this column is in, nothing is missing until
        // the camera moves to another column.
        if self.settled == Some((cx, cz, load_chunks)) {
            return;
        }
        let mut queued = 0;
        for ring in 0..=load_chunks {
            let outer = ring * ring;
            let inner = if ring == 0 { -1 } else { (ring - 1) * (ring - 1) };
            for dz in -ring..=ring {
                for dx in -ring..=ring {
                    let d2 = dx * dx + dz * dz;
                    if d2 > outer || d2 <= inner {
                        continue;
                    }
                    let (x, z) = (cx + dx, cz + dz);
                    if x < 0 || z < 0 || x >= size.x || z >= size.z {
                        continue;
                    }
                    let column = column_of(IVec3::new(x, 0, z));
                    if self.columns.contains(&column) {
                        continue;
                    }
                    if queued >= budget {
                        return;
                    }
                    self.columns.insert(column);
                    let base = IVec3::new(column.0, 0, column.1) << CLUSTER_SHIFT;
                    for y in 0..size.y {
                        for i in 0..CLUSTER * CLUSTER {
                            let chunk = base + IVec3::new(i % CLUSTER, y, i / CLUSTER);
                            if !world.chunk_is_empty(chunk) {
                                out.push(chunk);
                                queued += 1;
                            }
                        }
                    }
                }
            }
        }
        self.settled = Some((cx, cz, load_chunks));
    }

    /// Meshes `chunks` on all cores and takes the results: new and changed surfaces go
    /// into their clusters and the shadow map, bricks into the voxel atlas.
    fn build(&mut self, world: &World, palette: &Palette, chunks: &[IVec3]) {
        self.last_built = chunks.len();
        if chunks.is_empty() {
            self.last_merge_ms = 0.0;
            return;
        }
        let built = build_chunks(world, palette, chunks);
        let start = std::time::Instant::now();
        let new_bricks =
            chunks.iter().zip(&built).filter(|(c, b)| b.brick.is_some() && !self.voxels.slots.contains_key(c)).count();
        let device = self.device.clone();
        let queue = self.queue.clone();
        self.voxels.reserve(&device, &queue, new_bricks, true);
        for (&chunk, b) in chunks.iter().zip(built) {
            self.apply_chunk(chunk, b);
        }
        self.flush_clusters();
        self.last_merge_ms = start.elapsed().as_secs_f64() * 1000.0;
    }

    /// Takes a chunk's fresh mesh and brick (built by [`build_chunk`]).
    fn apply_chunk(&mut self, chunk: IVec3, built: BuiltChunk) {
        match &built.brick {
            Some(brick) => self.voxels.upload(&self.queue, chunk, brick),
            None => self.voxels.free_chunk(&self.queue, chunk),
        }
        let old = match built.mesh {
            // Neighbours of an edit are often queued without their own faces changing
            // (their brick border may still have, and went up above).
            Some(mesh) if self.chunk_meshes.get(&chunk) == Some(&mesh) => return,
            Some(mesh) => {
                self.chunk_rendered_voxels += mesh.rendered_voxels;
                self.chunk_meshes.insert(chunk, mesh)
            }
            None => match self.chunk_meshes.remove(&chunk) {
                Some(old) => Some(old),
                None => return,
            },
        };
        if let Some(old) = old {
            self.chunk_rendered_voxels -= old.rendered_voxels;
        }
        self.dirty_clusters.insert(chunk >> CLUSTER_SHIFT);
        self.shadow_chunks.push(chunk);
    }

    /// Re-merges any dirty 4x4x4 chunk clusters into single GPU vertex/index buffers,
    /// writing into the old buffers when the new data fits.
    fn flush_clusters(&mut self) {
        if self.dirty_clusters.is_empty() {
            return;
        }
        let dirty: Vec<IVec3> = self.dirty_clusters.drain().collect();
        let mut vertices = std::mem::take(&mut self.merge_vertices);
        let mut indices = std::mem::take(&mut self.merge_indices);
        for cc in dirty {
            let base = cc << CLUSTER_SHIFT;
            let mut parts: Vec<(IVec3, &ChunkMesh)> = Vec::new();
            for dy in 0..CLUSTER {
                for dz in 0..CLUSTER {
                    for dx in 0..CLUSTER {
                        let slot = IVec3::new(dx, dy, dz);
                        if let Some(m) = self.chunk_meshes.get(&(base + slot)) {
                            parts.push((slot, m));
                        }
                    }
                }
            }
            let old = self.clusters.remove(&cc);
            if parts.is_empty() {
                continue;
            }
            vertices.clear();
            indices.clear();
            let mut first_vertex = Vec::with_capacity(parts.len());
            for (_, m) in &parts {
                first_vertex.push(vertices.len() as u32);
                vertices.extend_from_slice(&m.vertices);
            }
            // Direction by direction, plane by plane, the chunks' runs on that plane.
            // This is what a fully on-screen cluster draws, and what the shadow map uses.
            let grouped: Vec<(IVec3, &ChunkMesh, u32)> = parts
                .iter()
                .enumerate()
                .map(|(i, (slot, mesh))| (*slot, *mesh, first_vertex[i]))
                .collect();
            let planes = append_grouped::<{ CLUSTER_PLANES + 1 }>(&mut indices, &grouped);
            // The same triangles again, one 2x2x2 corner at a time, so a cluster that
            // only straddles the view can skip the corners that are off screen.
            let mut octants = Vec::with_capacity(8);
            for oct_i in 0..8 {
                let origin_slot = octant_origin_slot(oct_i);
                let mut oct_parts = Vec::new();
                let mut min = Vec3::MAX;
                let mut max = Vec3::MIN;
                for (slot, mesh, first) in &grouped {
                    if octant_index(*slot) != oct_i {
                        continue;
                    }
                    oct_parts.push((*slot - origin_slot, *mesh, *first));
                    let lo = Vec3::new(mesh.min[0] as f32, mesh.min[1] as f32, mesh.min[2] as f32);
                    let hi = Vec3::new(mesh.max[0] as f32, mesh.max[1] as f32, mesh.max[2] as f32);
                    min = min.min(lo);
                    max = max.max(hi);
                }
                if oct_parts.is_empty() {
                    continue;
                }
                let oct_planes = append_grouped::<{ OCT_PLANES + 1 }>(&mut indices, &oct_parts);
                let origin = (base * CHUNK + origin_slot * CHUNK).as_vec3();
                octants.push(Octant { planes: oct_planes, origin, min, max });
            }
            let members: Vec<Member> = parts
                .iter()
                .map(|(slot, m)| Member {
                    min: Vec3::new(m.min[0] as f32, m.min[1] as f32, m.min[2] as f32),
                    max: Vec3::new(m.max[0] as f32, m.max[1] as f32, m.max[2] as f32),
                    slot: *slot,
                })
                .collect();
            let min = members.iter().fold(Vec3::MAX, |a, m| a.min(m.min));
            let max = members.iter().fold(Vec3::MIN, |a, m| a.max(m.max));
            let (old_vertices, old_indices) = match old {
                Some(c) => (Some(c.vertices), Some(c.indices)),
                None => (None, None),
            };
            let vertices_buf =
                self.fill_buffer(old_vertices, bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX);
            let indices_buf = self.fill_buffer(old_indices, bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX);
            let origin = (base * CHUNK).as_vec3();
            self.clusters.insert(
                cc,
                Cluster { vertices: vertices_buf, indices: indices_buf, planes, origin, min, max, members, octants },
            );
        }
        self.merge_vertices = vertices;
        self.merge_indices = indices;
    }

    /// Writes `data` into `old` if it fits; otherwise into a new buffer, with room to grow
    /// when it replaces one (a cluster that grew once tends to grow again).
    fn fill_buffer(&self, old: Option<wgpu::Buffer>, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let len = data.len() as u64;
        let buffer = match old {
            Some(b) if b.size() >= len => b,
            old => {
                let size = if old.is_some() { len + len / 8 } else { len };
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cluster"),
                    size: size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT).max(16),
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            }
        };
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }

    fn upload(&self, mesh: &Mesh) -> GpuMesh {
        let make = |contents: &[u8], usage| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh"),
                contents,
                usage,
            })
        };
        let (min, max) = mesh
            .vertices
            .iter()
            .fold((Vec3::MAX, Vec3::MIN), |(lo, hi), v| (lo.min(Vec3::from(v.pos)), hi.max(Vec3::from(v.pos))));
        GpuMesh {
            vertices: make(bytemuck::cast_slice(&mesh.vertices), wgpu::BufferUsages::VERTEX),
            indices: make(bytemuck::cast_slice(&mesh.indices), wgpu::BufferUsages::INDEX),
            index_count: mesh.indices.len() as u32,
            min,
            max,
        }
    }
    /// True when one shadow map of the whole world would be coarser than [`SHADOW_TEXEL_MAX`].
    fn shadow_fitted(world: &World) -> bool {
        world.size().as_vec3().length() > SHADOW_SIZE as f32 * SHADOW_TEXEL_MAX
    }

    /// Snapped centre and radius of a shadow volume that keeps [`SHADOW_TEXEL_MAX`] voxels
    /// per texel, sat on `eye`.
    fn shadow_fit(eye: Vec3) -> (Vec3, f32) {
        let radius = SHADOW_SIZE as f32 * SHADOW_TEXEL_MAX * 0.5;
        let centre = (eye / SHADOW_TEXEL_MAX).floor() * SHADOW_TEXEL_MAX;
        (centre, radius)
    }

    fn overlaps_shadow(min: Vec3, max: Vec3, centre: Vec3, radius: f32) -> bool {
        let lo = centre - radius;
        let hi = centre + radius;
        min.x <= hi.x && max.x >= lo.x && min.y <= hi.y && max.y >= lo.y && min.z <= hi.z && max.z >= lo.z
    }

    /// The sun's view of the world: a box around the whole world, or around `focus` when
    /// the world is too big for one sharp map of it. Looked at along the sunlight and
    /// squashed so x and y span the shadow map and z is depth 0..1. Returns the matrix
    /// and the depth of the box in cubes.
    fn light_matrix(world: &World, sun: Vec3, focus: Option<Vec3>) -> (Mat4, f32) {
        let (centre, radius) = match focus {
            Some(eye) => Self::shadow_fit(eye),
            None => {
                let size = world.size().as_vec3();
                (size * 0.5, size.length() * 0.5)
            }
        };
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
        let fitted = Self::shadow_fitted(&engine.world);
        let focus = fitted.then_some(engine.camera.pos);
        let live_light = Self::light_matrix(&engine.world, lighting.shadow_dir, focus);
        let cover = focus.map(Self::shadow_fit);
        let covers = |min: Vec3, max: Vec3| cover.is_none_or(|(centre, radius)| Self::overlaps_shadow(min, max, centre, radius));
        let turned = self.baked_dir.map_or(-1.0, |d| d.dot(lighting.shadow_dir));
        let focus_moved = match (cover, self.baked_focus) {
            (Some((centre, _)), Some(prev)) => (prev - centre).length_squared() > 256.0 * 256.0,
            _ => false,
        };
        // A new world, or a light that jumped: redraw the whole world shadow now.
        let rebuild_world = self.shadow_dirty || turned < SHADOW_JUMP;
        if rebuild_world {
            self.rebuild = None;
        } else if (turned < SHADOW_HOLD || focus_moved) && self.rebuild.is_none() {
            // The light drifted, or the camera walked out of a fitted shadow volume:
            // draw its new shadow map over the next few frames, in a fixed order
            // (popped from the back: lowest cluster first).
            let mut queue: Vec<IVec3> = self
                .clusters
                .iter()
                .filter(|(_, c)| covers(c.min, c.max))
                .map(|(&cc, _)| cc)
                .collect();
            queue.extend(self.far.iter().filter(|(c, t)| t.is_some() && !self.columns.contains(c)).filter_map(
                |(&c, t)| {
                    let tile = t.as_ref()?;
                    covers(tile.min, tile.max).then_some(far_queue_key(c))
                },
            ));
            queue.sort_unstable_by_key(|c| std::cmp::Reverse(c.to_array()));
            self.rebuild = Some(ShadowRebuild {
                dir: lighting.shadow_dir,
                light: live_light,
                queue,
                edits: Vec::new(),
                started: false,
                focus: cover.map(|(centre, _)| centre),
            });
        }
        // This frame's share of that, and whether it completes it.
        let mut rebuild_batch: Vec<IVec3> = Vec::new();
        let mut rebuild_done = false;
        if let Some(r) = &mut self.rebuild {
            let lit = faces_lit(r.dir);
            let mut budget = self.rebuild_budget;
            while let Some(&cc) = r.queue.last() {
                let tris: u64 = if cc.y < 0 {
                    self.far.get(&(cc.x, cc.z)).and_then(Option::as_ref).map_or(0, |t| t.triangles(lit))
                } else {
                    self.clusters.get(&cc).map_or(0, |c| {
                        (0..6).filter(|f| lit & (1 << f) != 0).map(|f| c.face(f).len() as u64 / 3).sum()
                    })
                };
                if !rebuild_batch.is_empty() && tris > budget {
                    break;
                }
                budget = budget.saturating_sub(tris);
                rebuild_batch.push(cc);
                r.queue.pop();
            }
            rebuild_done = r.queue.is_empty();
        }
        // The light the scene reads shadows with: the new one from the frame its map is whole.
        let (light_view_proj, light_depth) = match (&self.rebuild, rebuild_done) {
            _ if rebuild_world => live_light,
            (Some(r), true) => r.light,
            _ => self.baked_light.unwrap_or(live_light),
        };
        let view_proj = cam.view_proj(aspect);
        let globals = Globals {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: cam.pos.extend(engine.elapsed).to_array(),
            sun_dir: sun.extend(lighting.night_factor).to_array(),
            moon_dir: moon.extend(engine.clouds.clamp(0.0, 1.0)).to_array(),
            light_dir: lighting.light_dir.extend(lighting.exposure).to_array(),
            light_color: lighting.light_color.extend(self.linear_target as u32 as f32).to_array(),
            ambient_sky: lighting.ambient_sky.extend(engine.ambient.clamp(0.0, 1.0)).to_array(),
            ambient_ground: lighting.ambient_ground.extend(engine.haze.max(0.0)).to_array(),
            sun_transmittance: lighting.sun_transmittance.extend(engine.haze_range.max(1.0)).to_array(),
            fog: [
                if engine.fog_start > 1.0 { engine.fog_start.min(cam.far) } else { cam.far * 0.6 },
                cam.far,
                SHADOW_BIAS / light_depth,
                1.0 / SHADOW_SIZE as f32,
            ],
            world_chunks: self.voxels.slot_dims(),
            sway: {
                let focus = engine.sway_focus.unwrap_or(cam.pos);
                [focus.x, focus.y, focus.z, engine.sway_radius.max(0.0)]
            },
        };
        self.queue.write_buffer(&self.globals, 0, bytemuck::bytes_of(&globals));
        if let Some(r) = self.rebuild.as_ref().filter(|_| !rebuild_done) {
            let mut rebuild_globals = globals;
            rebuild_globals.light_view_proj = r.light.0.to_cols_array_2d();
            self.queue.write_buffer(&self.rebuild_globals, 0, bytemuck::bytes_of(&rebuild_globals));
        }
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
        // One voxel of slack so a chunk that sits exactly on the clip plane is kept.
        let frustum = frustum_planes(view_proj);
        let box_visible = |min: Vec3, max: Vec3| -> bool {
            let pad = Vec3::splat(1.0);
            aabb_in_frustum(&frustum, min - pad, max + pad)
        };

        // Visible clusters sorted front-to-back for hardware early-z.
        let eye = engine.camera.pos;
        let mut visible_clusters: Vec<(f32, &Cluster)> = self
            .clusters
            .values()
            .filter(|c| box_visible(c.min, c.max))
            .map(|c| (((c.min + c.max) * 0.5 - eye).length_squared(), c))
            .collect();
        visible_clusters.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut ranges: Vec<std::ops::Range<u32>> = Vec::new();
        // Distant terrain: the far tiles of the columns that have no full-detail chunks.
        let far_shown: Vec<&FarTile> = self
            .far
            .iter()
            .filter(|(c, _)| !self.columns.contains(c))
            .filter_map(|(_, t)| t.as_ref())
            .collect();
        let mut visible_far: Vec<(f32, &FarTile)> = far_shown
            .iter()
            .filter(|t| box_visible(t.min, t.max))
            .map(|&t| (((t.min + t.max) * 0.5 - eye).length_squared(), t))
            .collect();
        visible_far.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        // Terrain shadows are cached. Models are stamped on a copy when they move,
        // so the sun's slow drift and a parked tractor do not redraw the world.
        let shadow_models: Vec<(u32, u64, [f32; 16])> = drawn_models
            .iter()
            .enumerate()
            .map(|(slot, id)| (*id, self.models[id].0, matrices[slot + 1]))
            .collect();
        let models_moved = shadow_models != self.last_shadow_models;

        let mut model_draws = 0u32;
        let draw_models = |pass: &mut wgpu::RenderPass, drawn: &mut u32| {
            for (slot, id) in drawn_models.iter().enumerate() {
                let (_, mesh) = &self.models[id];
                let matrix = Mat4::from_cols_array(&matrices[slot + 1]);
                let (lo, hi) = transformed_aabb(mesh.min, mesh.max, &matrix);
                // Models outside the view still cast shadows; they are not drawn into the scene.
                if !box_visible(lo, hi) {
                    continue;
                }
                let instance = slot as u32 + 1;
                pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
                *drawn += 1;
            }
        };

        let timing = self.timing.as_ref();
        let stamp = |pass: u32| {
            timing.map(|t| wgpu::RenderPassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(pass * 2),
                end_of_pass_write_index: Some(pass * 2 + 1),
            })
        };
        let mut stats = DrawStats::default();
        stats.draw_calls = 0;
        let mut encoder = self.device.create_command_encoder(&Default::default());

        // The world shadow: all of it when the world is new or the light jumped, otherwise
        // only the texels that chunks changed since the last frame can cover. Only faces
        // turned towards the light are drawn; the rest are back faces to it.
        let lit = faces_lit(if rebuild_world { lighting.shadow_dir } else { self.baked_dir.unwrap_or(lighting.shadow_dir) });
        let edits = std::mem::take(&mut self.shadow_chunks);
        let chunk_rects = |light: &Mat4, chunks: &[IVec3]| -> Vec<TexelRect> {
            // The chunks of one column first become one box: they stack, so its
            // rectangle is hardly bigger than theirs put together.
            let mut columns: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
            for c in chunks {
                let span = columns.entry((c.x, c.z)).or_insert((c.y, c.y));
                *span = (span.0.min(c.y), span.1.max(c.y));
            }
            merge_rects(
                columns
                    .into_iter()
                    .filter_map(|((x, z), (y0, y1))| {
                        let min = (IVec3::new(x, y0, z) * CHUNK).as_vec3();
                        let max = (IVec3::new(x + 1, y1 + 1, z + 1) * CHUNK).as_vec3();
                        light_rect(light, min, max)
                    })
                    .collect(),
            )
        };
        // Edits go into the map in use, unless a rebuilt one replaces it this frame; and
        // into a map being rebuilt once all of it has been drawn.
        let shadow_rects = if rebuild_world || rebuild_done { Vec::new() } else { chunk_rects(&light_view_proj, &edits) };
        let rebuild_rects = match &mut self.rebuild {
            Some(r) => {
                r.edits.extend_from_slice(&edits);
                if rebuild_done { chunk_rects(&r.light.0, &r.edits) } else { Vec::new() }
            }
            None => Vec::new(),
        };
        let baked_pass = rebuild_world || !shadow_rects.is_empty();
        stats.full_shadow = rebuild_world;
        let rebuild_pass = self.rebuild.is_some();
        let world_shadow_changed = baked_pass || rebuild_done;
        // One timer around both passes when both run.
        let stamp_span = |begin: bool, end: bool| {
            timing.map(|t| wgpu::RenderPassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: begin.then_some(0),
                end_of_pass_write_index: end.then_some(1),
            })
        };
        if baked_pass {
            stats.ran[0] = true;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world shadow"),
                timestamp_writes: stamp_span(true, !rebuild_pass),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.world_shadow_views[self.baked_slot],
                    depth_ops: Some(wgpu::Operations {
                        load: if rebuild_world { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.world_shadow_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            if rebuild_world {
                draw_lit_clusters(
                    &mut pass,
                    self.clusters.values().filter(|c| covers(c.min, c.max)),
                    lit,
                    &mut stats,
                );
                draw_lit_far(
                    &mut pass,
                    far_shown.iter().copied().filter(|t| covers(t.min, t.max)),
                    lit,
                    &mut stats,
                );
            }
            let pipelines = (&self.shadow_clear_pipeline, &self.world_shadow_pipeline, &self.globals_group);
            redraw_shadow_rects(
                &mut pass,
                &self.clusters,
                &far_shown,
                &shadow_rects,
                &light_view_proj,
                lit,
                pipelines,
                &mut stats,
            );
            drop(pass);
            if rebuild_world {
                self.shadow_dirty = false;
                self.baked_dir = Some(lighting.shadow_dir);
                self.baked_light = Some(live_light);
                self.baked_focus = cover.map(|(centre, _)| centre);
            }
        }
        if let Some(r) = &mut self.rebuild {
            stats.ran[0] = true;
            let globals_group = if rebuild_done { &self.globals_group } else { &self.rebuild_globals_group };
            let lit = faces_lit(r.dir);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("world shadow rebuild"),
                timestamp_writes: stamp_span(!baked_pass, true),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.world_shadow_views[1 - self.baked_slot],
                    depth_ops: Some(wgpu::Operations {
                        load: if r.started { wgpu::LoadOp::Load } else { wgpu::LoadOp::Clear(1.0) },
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            r.started = true;
            pass.set_pipeline(&self.world_shadow_pipeline);
            pass.set_bind_group(0, globals_group, &[]);
            draw_lit_clusters(&mut pass, rebuild_batch.iter().filter_map(|cc| self.clusters.get(cc)), lit, &mut stats);
            let far_batch = rebuild_batch
                .iter()
                .filter(|cc| cc.y < 0 && !self.columns.contains(&(cc.x, cc.z)))
                .filter_map(|cc| self.far.get(&(cc.x, cc.z)).and_then(Option::as_ref));
            draw_lit_far(&mut pass, far_batch, lit, &mut stats);
            let pipelines = (&self.shadow_clear_pipeline, &self.world_shadow_pipeline, globals_group);
            redraw_shadow_rects(
                &mut pass,
                &self.clusters,
                &far_shown,
                &rebuild_rects,
                &r.light.0,
                lit,
                pipelines,
                &mut stats,
            );
        }
        if rebuild_done {
            // The new map is whole: it is the one in use from this frame on.
            let r = self.rebuild.take().expect("a rebuild was in progress");
            self.baked_slot = 1 - self.baked_slot;
            self.baked_dir = Some(r.dir);
            self.baked_light = Some(r.light);
            self.baked_focus = r.focus;
        }
        // The shadow map the scene reads is the terrain's plus the models'. Only texels
        // where the terrain changed or a model was or now is get the terrain copied back
        // and the models drawn over it.
        if world_shadow_changed || models_moved {
            let model_rects: Vec<TexelRect> = drawn_models
                .iter()
                .enumerate()
                .map(|(slot, id)| {
                    let mesh = &self.models[id].1;
                    let matrix = Mat4::from_cols_array(&matrices[slot + 1]);
                    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
                    for i in 0..8 {
                        let corner = Vec3::select(
                            glam::BVec3::new(i & 1 != 0, i & 2 != 0, i & 4 != 0),
                            mesh.max,
                            mesh.min,
                        );
                        let p = matrix.transform_point3(corner);
                        (lo, hi) = (lo.min(p), hi.max(p));
                    }
                    light_rect(&light_view_proj, lo, hi).unwrap_or([0, 0, 0, 0])
                })
                .collect();
            let full = rebuild_world || rebuild_done;
            let mut rects = if full { vec![[0, 0, SHADOW_SIZE, SHADOW_SIZE]] } else { shadow_rects.clone() };
            rects.extend(self.last_model_rects.iter().chain(&model_rects).filter(|r| r[0] < r[2]));
            let rects = merge_rects(rects);
            if !rects.is_empty() {
                stats.ran[1] = true;
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("model shadow"),
                    timestamp_writes: stamp(1),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                for rect in &rects {
                    pass.set_scissor_rect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
                    pass.set_pipeline(&self.shadow_copy_pipeline);
                    pass.set_bind_group(0, &self.shadow_copy_groups[self.baked_slot], &[]);
                    pass.draw(0..3, 0..1);
                    stats.draw_calls += 1;
                    pass.set_pipeline(&self.shadow_pipeline);
                    pass.set_bind_group(0, &self.globals_group, &[]);
                    pass.set_vertex_buffer(1, self.instances.buffer.slice(..));
                    for (slot, id) in drawn_models.iter().enumerate() {
                        if !rects_overlap(&model_rects[slot], rect) {
                            continue;
                        }
                        let (_, mesh) = &self.models[id];
                        let instance = slot as u32 + 1;
                        pass.set_vertex_buffer(0, mesh.vertices.slice(..));
                        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..mesh.index_count, 0, instance..instance + 1);
                        stats.draw_calls += 1;
                    }
                }
            }
            self.last_shadow_models = shadow_models;
            self.last_model_rects = model_rects;
        }
        if self.last_sky_dirs != Some((sun, moon)) {
            stats.ran[2] = true;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("sky"),
                timestamp_writes: stamp(2),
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
            stats.ran[3] = true;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene"),
                timestamp_writes: stamp(3),
                color_attachments: &[color_attachment(&targets.color, wgpu::Color::BLACK)],
                depth_stencil_attachment: depth_attachment(&targets.depth),
                ..Default::default()
            });
            if !visible_clusters.is_empty() {
                pass.set_pipeline(&self.world_pipeline);
                pass.set_bind_group(0, &self.globals_group, &[]);
                pass.set_bind_group(1, &self.scene_group, &[]);
                pass.set_bind_group(2, &self.voxels.group, &[]);
                for &(_, c) in &visible_clusters {
                    ranges.clear();
                    // A cluster that is entirely in frame keeps one batched draw. One that
                    // only overlaps the frame skips the octants that sit off screen.
                    let all_inside = c.members.iter().all(|m| box_visible(m.min, m.max));
                    if all_inside || c.octants.is_empty() {
                        c.camera_ranges(eye, &mut ranges);
                    } else {
                        for oct in &c.octants {
                            if box_visible(oct.min, oct.max) {
                                append_facing_ranges(&oct.planes, oct.origin, eye, &mut ranges);
                            }
                        }
                    }
                    if ranges.is_empty() {
                        continue;
                    }
                    pass.set_vertex_buffer(0, c.vertices.slice(..));
                    pass.set_index_buffer(c.indices.slice(..), wgpu::IndexFormat::Uint32);
                    for r in ranges.drain(..) {
                        stats.visible_triangles += r.len() as u64 / 3;
                        stats.draw_calls += 1;
                        pass.draw_indexed(r, 0, 0..1);
                    }
                }
            }
            if !visible_far.is_empty() {
                pass.set_pipeline(&self.far_pipeline);
                pass.set_bind_group(0, &self.globals_group, &[]);
                pass.set_bind_group(1, &self.scene_group, &[]);
                pass.set_bind_group(2, &self.voxels.group, &[]);
                let coarse_from = (crate::app::FAR_COARSE_CHUNKS * CHUNK) as f32;
                for &(_, t) in &visible_far {
                    let centre = (t.min + t.max) * 0.5 - eye;
                    let far_off = centre.x * centre.x + centre.z * centre.z > coarse_from * coarse_from;
                    let level = if far_off { &t.coarse } else { &t.fine };
                    let (triangles, calls) = level.draw(&mut pass, t.faces_towards(eye), &mut ranges);
                    stats.visible_triangles += triangles;
                    stats.draw_calls += calls;
                }
            }
            pass.set_pipeline(&self.scene_pipeline);
            pass.set_bind_group(0, &self.globals_group, &[]);
            pass.set_bind_group(1, &self.scene_group, &[]);
            pass.set_vertex_buffer(1, self.instances.buffer.slice(..));
            draw_models(&mut pass, &mut model_draws);
            stats.draw_calls += model_draws;
            if !debris.indices.is_empty() {
                pass.set_vertex_buffer(0, self.dynamic_vertices.buffer.slice(..));
                pass.set_index_buffer(self.dynamic_indices.buffer.slice(..), wgpu::IndexFormat::Uint32);
                pass.draw_indexed(0..debris.indices.len() as u32, 0, 0..1);
            }
        }
        {
            stats.ran[4] = true;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("haze"),
                timestamp_writes: stamp(4),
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
            stats.ran[5] = true;
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("overlay"),
                timestamp_writes: stamp(5),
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
        if let Some(t) = timing {
            encoder.resolve_query_set(&t.query_set, 0..12, &t.resolve, 0);
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.readback, 0, 96);
        }
        self.queue.submit([encoder.finish()]);
        self.last_draw = stats;
    }
}

/// One measured frame of [`profile`]. Times are in milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameProfile {
    /// The caller's `tick` (game update and effects).
    pub update: f64,
    /// The window's terrain step: re-meshing edited chunks, streaming chunks in and out
    /// around the camera, and uploading them.
    pub remesh: f64,
    /// The part of `remesh` after meshing: voxel uploads and cluster re-merging.
    pub merge: f64,
    /// Building and submitting the frame's GPU commands.
    pub encode: f64,
    /// From the start of the frame until the GPU has finished it.
    pub total: f64,
    /// GPU time per pass, in the order of [`PASS_NAMES`]; zero when the pass did not run.
    pub passes: [f64; 6],
    pub visible_triangles: u64,
    pub shadow_triangles: u64,
    pub draw_calls: u32,
    /// Chunks built by the terrain step (edited and streamed in).
    pub built_chunks: usize,
    /// Chunks with a mesh after the frame.
    pub resident_chunks: usize,
    /// The whole world shadow map was redrawn this frame rather than patched.
    pub full_shadow: bool,
}

/// What [`profile`] measured.
#[derive(Clone, Debug, Default)]
pub struct ProfileReport {
    /// Meshing and uploading the terrain around the camera before the first frame, in
    /// milliseconds (the whole world when it is smaller than the load radius).
    pub remesh_all: f64,
    /// Triangles, clusters and chunks resident after that first build.
    pub world_triangles: u64,
    pub clusters: usize,
    pub resident_chunks: usize,
    /// GPU memory of the voxel atlas and its chunk table after that first build, in bytes.
    pub voxel_bytes: u64,
    /// False when the GPU cannot time passes; `FrameProfile::passes` is then all zero.
    pub gpu_pass_times: bool,
    pub frames: Vec<FrameProfile>,
}

impl ProfileReport {
    /// A table of mean, 95th percentile and worst time per column.
    pub fn summary(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        let n = self.frames.len().max(1) as f64;
        let _ = writeln!(
            out,
            "terrain: {} triangles in {} clusters, {} chunks, voxel atlas {:.1} MB, meshed in {:.0} ms; {} frames",
            self.world_triangles,
            self.clusters,
            self.resident_chunks,
            self.voxel_bytes as f64 / (1 << 20) as f64,
            self.remesh_all,
            self.frames.len()
        );
        let mut row = |name: &str, pick: &dyn Fn(&FrameProfile) -> f64| {
            let mut values: Vec<f64> = self.frames.iter().map(pick).collect();
            values.sort_by(|a, b| a.total_cmp(b));
            let mean = values.iter().sum::<f64>() / n;
            let p95 = values.get(((values.len() as f64 * 0.95) as usize).min(values.len().saturating_sub(1)));
            let _ = writeln!(
                out,
                "{name:>18}: mean {mean:8.2}  p95 {:8.2}  max {:8.2}",
                p95.copied().unwrap_or(0.0),
                values.last().copied().unwrap_or(0.0)
            );
        };
        row("frame total ms", &|f| f.total);
        row("cpu update ms", &|f| f.update);
        row("cpu remesh ms", &|f| f.remesh);
        row("  of which merge", &|f| f.merge);
        row("cpu encode ms", &|f| f.encode);
        if self.gpu_pass_times {
            for (i, name) in PASS_NAMES.iter().enumerate() {
                row(&format!("gpu {name}"), &|f| f.passes[i]);
            }
        }
        row("visible Mtris", &|f| f.visible_triangles as f64 / 1e6);
        row("shadow Mtris", &|f| f.shadow_triangles as f64 / 1e6);
        row("draw calls", &|f| f.draw_calls as f64);
        row("chunks built", &|f| f.built_chunks as f64);
        row("chunks resident", &|f| f.resident_chunks as f64);
        let full = self.frames.iter().filter(|f| f.full_shadow).count();
        let _ = writeln!(out, "whole shadow map redrawn in {full} of {} frames", self.frames.len());
        let mean_total = self.frames.iter().map(|f| f.total).sum::<f64>() / n;
        let _ = writeln!(out, "mean {:.1} fps", 1000.0 / mean_total.max(1e-9));
        out
    }
}

/// Runs `frames` frames offscreen at the given size the way the window loop does
/// (`tick`, the window's terrain step — edits and streaming around the camera — then
/// draw) and times each part, waiting for the GPU after
/// every frame. `tick` gets the frame number and should run the game update and
/// `step_effects`. `None` if no GPU is available.
pub fn profile(
    engine: &mut Engine,
    width: u32,
    height: u32,
    frames: usize,
    mut tick: impl FnMut(&mut Engine, usize),
) -> Option<ProfileReport> {
    use std::time::Instant;
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1000.0;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter))).ok()?;
    let format = wgpu::TextureFormat::Bgra8UnormSrgb;
    let mut renderer = Renderer::new(device, queue, format);
    if renderer.device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
        let buffer = |usage| {
            renderer.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pass times"),
                size: 256,
                usage,
                mapped_at_creation: false,
            })
        };
        renderer.timing = Some(PassTiming {
            query_set: renderer.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("pass times"),
                ty: wgpu::QueryType::Timestamp,
                count: 12,
            }),
            resolve: buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ),
        });
    }
    let period = renderer.queue.get_timestamp_period() as f64;
    renderer.resize(width, height);
    let target = renderer.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("profile"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = target.create_view(&Default::default());

    let start = Instant::now();
    engine.full_remesh = true;
    renderer.prepare(engine);
    let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());
    let mut report = ProfileReport {
        remesh_all: ms(start),
        world_triangles: renderer.clusters.values().map(Cluster::triangles).sum(),
        clusters: renderer.clusters.len(),
        resident_chunks: renderer.chunk_meshes.len(),
        voxel_bytes: renderer.voxels.gpu_bytes(),
        gpu_pass_times: renderer.timing.is_some(),
        frames: Vec::with_capacity(frames),
    };
    // Two unmeasured frames: the first builds the shadow map and compiles pipelines.
    for i in 0..frames + 2 {
        let start = Instant::now();
        tick(engine, i);
        let update = ms(start);
        let mark = Instant::now();
        renderer.prepare(engine);
        let remesh = ms(mark);
        let mark = Instant::now();
        renderer.draw(engine, &view);
        let encode = ms(mark);
        let mut passes = [0.0; 6];
        if let Some(t) = &renderer.timing {
            t.readback.map_async(wgpu::MapMode::Read, .., |_| {});
            let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());
            if let Ok(data) = t.readback.get_mapped_range(..96) {
                let stamps: &[u64] = bytemuck::cast_slice(&data);
                for (pass, time) in passes.iter_mut().enumerate() {
                    if renderer.last_draw.ran[pass] {
                        *time = stamps[pass * 2 + 1].saturating_sub(stamps[pass * 2]) as f64 * period / 1e6;
                    }
                }
            }
            t.readback.unmap();
        } else {
            let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());
        }
        if i >= 2 {
            report.frames.push(FrameProfile {
                update,
                remesh,
                merge: renderer.last_merge_ms,
                encode,
                total: ms(start),
                passes,
                visible_triangles: renderer.last_draw.visible_triangles,
                shadow_triangles: renderer.last_draw.shadow_triangles,
                draw_calls: renderer.last_draw.draw_calls,
                built_chunks: renderer.last_built,
                resident_chunks: renderer.chunk_meshes.len(),
                full_shadow: renderer.last_draw.full_shadow,
            });
        }
    }
    Some(report)
}

/// Draws the engine's current state without a window and returns the picture as
/// RGBA pixels, top row first. Like the window, it builds the terrain within the load
/// radius of the camera (all of it for a world smaller than that). For tests and
/// screenshots; `None` if no GPU is available.
pub fn snapshot(engine: &Engine, width: u32, height: u32) -> Option<Vec<[u8; 4]>> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut renderer = offscreen_renderer()?;
    // The terrain the window would have around the camera: all of a small world.
    renderer.load_around(&engine.world, &engine.palette, engine.camera.pos, crate::app::MESH_LOAD_CHUNKS);
    capture(&mut renderer, engine, width, height)
}

/// The pixel format of [`offscreen_renderer`]'s pictures.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A renderer drawing into [`OFFSCREEN_FORMAT`] pictures; `None` if no GPU is available.
fn offscreen_renderer() -> Option<Renderer> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&device_descriptor(&adapter))).ok()?;
    Some(Renderer::new(device, queue, OFFSCREEN_FORMAT))
}

/// Draws one frame with `renderer` (from [`offscreen_renderer`]) and reads it back.
fn capture(renderer: &mut Renderer, engine: &Engine, width: u32, height: u32) -> Option<Vec<[u8; 4]>> {
    let format = OFFSCREEN_FORMAT;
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

    #[test]
    fn far_horizon_scan_stays_inside_the_view() {
        // A map thousands of chunks wide. The search window follows the camera,
        // not the map: an eye near the origin with a short horizon touches a
        // handful of cluster columns.
        let clusters = 4096;
        let (x0, x1) = Renderer::columns_along(16.0, 8.0, clusters);
        let (z0, z1) = Renderer::columns_along(16.0, 8.0, clusters);
        assert!(x1 - x0 < 20 && z1 - z0 < 20, "window {x0}..{x1}, {z0}..{z1}");
        assert!(x0 <= 0 && x1 > 0 && z0 <= 0 && z1 > 0);
        assert!(x1 < 100 && z1 < 100);
        // A column whose centre sits exactly on the horizon is inside the window.
        let (edge0, edge1) = Renderer::columns_along(2.0 * CHUNK as f32, 4.0, clusters);
        assert!(edge0 <= 1 && edge1 > 1, "horizon edge {edge0}..{edge1}");
    }

    #[test]
    fn a_large_world_keeps_shadow_texels_from_growing() {
        let small = World::new(IVec3::new(128, 14, 128));
        assert!(!Renderer::shadow_fitted(&small));
        let (_, depth) = Renderer::light_matrix(&small, Vec3::Y, None);
        assert!((depth - small.size().as_vec3().length()).abs() < 1e-2);

        let big = World::new(IVec3::new(400, 16, 400));
        assert!(Renderer::shadow_fitted(&big));
        let eye = Vec3::new(100.0, 40.0, 80.0);
        let (_, depth) = Renderer::light_matrix(&big, Vec3::Y, Some(eye));
        let texel = depth / SHADOW_SIZE as f32;
        assert!(texel <= SHADOW_TEXEL_MAX + 1e-3, "texel {texel}");
        // Sliding within one texel does not move the volume.
        let (a, _) = Renderer::shadow_fit(eye);
        let (b, _) = Renderer::shadow_fit(eye + Vec3::splat(SHADOW_TEXEL_MAX * 0.4));
        assert_eq!(a, b);
    }

    #[test]
    fn frustum_keeps_what_is_in_front_and_drops_what_is_off_screen() {
        use glam::camera::rh::{proj, view};
        let vp = proj::directx::perspective(60f32.to_radians(), 16.0 / 9.0, 0.1, 200.0)
            * view::look_to_mat4(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let planes = frustum_planes(vp);
        assert!(aabb_in_frustum(&planes, Vec3::new(-2.0, -2.0, -30.0), Vec3::new(2.0, 2.0, -8.0)));
        // Behind the camera.
        assert!(!aabb_in_frustum(&planes, Vec3::new(-2.0, -2.0, 4.0), Vec3::new(2.0, 2.0, 20.0)));
        // Beside the view, far off to the right.
        assert!(!aabb_in_frustum(&planes, Vec3::new(80.0, -2.0, -30.0), Vec3::new(100.0, 2.0, -10.0)));
        // Past the far plane.
        assert!(!aabb_in_frustum(&planes, Vec3::new(-2.0, -2.0, -400.0), Vec3::new(2.0, 2.0, -250.0)));
    }

    #[test]
    fn facing_ranges_drop_planes_the_camera_is_behind() {
        // Two planes of +X faces (0 and 1) and one -X face on plane 1.
        // Index layout: +X plane0 [0,3), +X plane1 [3,6), end 6; -X empty then plane1 [6,9), end 9.
        let mut px = [0u32; 4];
        px[0] = 0;
        px[1] = 3;
        px[2] = 6;
        px[3] = 6;
        let mut nx = [0u32; 4];
        nx[0] = 6;
        nx[1] = 6;
        nx[2] = 9;
        nx[3] = 9;
        let empty = [0u32; 4];
        let planes = [px, nx, empty, empty, empty, empty];
        let mut ranges = Vec::new();
        // Eye at x = 0.5 sees +X plane 0 only (p < 0.5) and no -X (those need p > 0.5, plane 1 is).
        append_facing_ranges(&planes, Vec3::ZERO, Vec3::new(0.5, 0.0, 0.0), &mut ranges);
        assert!(ranges.contains(&(0..3)), "the near +X plane should be drawn: {ranges:?}");
        assert!(!ranges.iter().any(|r| r.start >= 3 && r.end <= 6), "the far +X plane faces away: {ranges:?}");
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

    /// Fills the box `[min, max)` with `voxel`.
    fn fill(e: &mut Engine, min: IVec3, max: IVec3, voxel: u8) {
        for y in min.y..max.y {
            for z in min.z..max.z {
                for x in min.x..max.x {
                    e.world.set(IVec3::new(x, y, z), voxel);
                }
            }
        }
    }

    /// Edits drawn by a renderer that has the old world cached (partial shadow-map
    /// update, re-merged clusters, face directions skipped) must give the very picture
    /// a renderer meshing the new world from scratch gives. The world is 2x1x2 clusters
    /// so shadows fall across cluster borders, seen from outside, inside and above.
    /// 2x1x2 clusters of ground with a pillar, a wall, a roof on a post and a field of posts.
    fn cluster_world() -> Engine {
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(6, 2, 6), ..Config::default() });
        e.crosshair = false;
        e.palette.set(1, [90, 150, 70], 1);
        e.palette.set(2, [200, 70, 60], 1);
        e.palette.set(3, [80, 90, 200], 1);
        fill(&mut e, IVec3::new(0, 0, 0), IVec3::new(192, 4, 192), 1);
        // A pillar just short of the x = 128 cluster border; the low sun in the west
        // throws its shadow across the border.
        fill(&mut e, IVec3::new(118, 4, 100), IVec3::new(124, 44, 106), 2);
        // A wall in the other cluster, and a roof on posts straddling the z border.
        fill(&mut e, IVec3::new(150, 4, 60), IVec3::new(152, 30, 110), 3);
        fill(&mut e, IVec3::new(60, 20, 120), IVec3::new(90, 22, 136), 3);
        fill(&mut e, IVec3::new(60, 4, 120), IVec3::new(62, 20, 122), 3);
        // A field of posts in a corner no edit can shade, so that a full shadow rebuild
        // would cost far more than redrawing around the edits.
        for z in (150..190).step_by(3) {
            for x in (160..190).step_by(3) {
                fill(&mut e, IVec3::new(x, 4, z), IVec3::new(x + 1, 6, z + 1), 2);
            }
        }
        e.sun_dir = Vec3::new(-1.0, 0.65, 0.35);
        e
    }

    /// Pictures from outside the world, inside a cluster, and above a cluster border.
    const CLUSTER_CAMERAS: [(Vec3, f32, f32); 3] = [
        // Outside the world, looking in over the corner.
        (Vec3::new(-40.0, 60.0, -40.0), -2.36, -0.45),
        // Inside the far cluster, low between the buildings, looking back at the pillar.
        (Vec3::new(140.0, 9.0, 112.0), 1.2, -0.1),
        // High above the border, looking down.
        (Vec3::new(128.0, 170.0, 110.0), 0.0, -1.5),
    ];

    fn assert_same(i: usize, what: &str, w: u32, got: &[[u8; 4]], fresh: &[[u8; 4]]) {
        let off: Vec<usize> =
            (0..fresh.len()).filter(|&p| (0..3).any(|c| fresh[p][c].abs_diff(got[p][c]) > 2)).collect();
        assert!(
            off.is_empty(),
            "camera {i}, {what}: {} pixels differ, first at ({}, {}): {:?} vs fresh {:?}",
            off.len(),
            off[0] as u32 % w,
            off[0] as u32 / w,
            got[off[0]],
            fresh[off[0]]
        );
    }

    #[test]
    fn incremental_edits_match_a_fresh_render() {
        let (w, h) = (480u32, 270u32);
        let mut e = cluster_world();
        // A floating crate whose shadow has to follow it.
        let mut grid = crate::model::VoxelGrid::new(IVec3::splat(8));
        for i in 0..512 {
            grid.set(IVec3::new(i % 8, (i / 8) % 8, i / 64), 3);
        }
        let crate_id = e.add_model(&grid);
        let place = |e: &mut Engine, pos: Vec3| {
            e.set_model_transform(crate_id, crate::model::Transform { pos, yaw: 0.4, scale: 1.0 });
        };
        place(&mut e, Vec3::new(100.0, 30.0, 70.0));

        let cameras = CLUSTER_CAMERAS;
        let Some(mut renderer) = offscreen_renderer() else {
            eprintln!("no GPU available: skipping the incremental render test");
            return;
        };
        renderer.remesh_all(&e.world, &e.palette);
        e.world.take_dirty(usize::MAX);
        let mut before = Vec::new();
        for &(pos, yaw, pitch) in &cameras {
            (e.camera.pos, e.camera.yaw, e.camera.pitch) = (pos, yaw, pitch);
            before.push(capture(&mut renderer, &e, w, h).unwrap());
        }

        // Knock the pillar down, raise a block in its shadow, open a hole in the roof.
        fill(&mut e, IVec3::new(118, 4, 100), IVec3::new(124, 44, 106), 0);
        fill(&mut e, IVec3::new(132, 4, 96), IVec3::new(140, 24, 104), 2);
        fill(&mut e, IVec3::new(70, 20, 126), IVec3::new(80, 22, 132), 0);
        renderer.remesh(&mut e.world, &e.palette, usize::MAX);
        place(&mut e, Vec3::new(130.0, 26.0, 84.0));
        let mut first = true;
        for (i, &(pos, yaw, pitch)) in cameras.iter().enumerate() {
            (e.camera.pos, e.camera.yaw, e.camera.pitch) = (pos, yaw, pitch);
            let edited = capture(&mut renderer, &e, w, h).unwrap();
            if first {
                // The edit redrew part of the cached shadow map, not all of it.
                let stats = renderer.last_draw;
                let lit = faces_lit(renderer.baked_dir.unwrap());
                let full: u64 = renderer
                    .clusters
                    .values()
                    .flat_map(|c| (0..6).filter(move |f| lit & (1 << f) != 0).map(move |f| c.face(f).len() as u64 / 3))
                    .sum();
                assert!(stats.ran[0], "the shadow map was not touched");
                assert!(
                    stats.shadow_triangles > 0 && stats.shadow_triangles < full,
                    "partial shadow update drew {} triangles, a full one {full}",
                    stats.shadow_triangles
                );
                first = false;
            }
            let fresh = snapshot(&e, w, h).unwrap();
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
            save_bmp(&dir.join(format!("incremental-{i}.bmp")), w, h, &edited).unwrap();
            save_bmp(&dir.join(format!("fresh-{i}.bmp")), w, h, &fresh).unwrap();
            assert_ne!(before[i], edited, "camera {i}: the edit is not in the picture");
            assert_same(i, "after the edits", w, &edited, &fresh);
        }
        // Only the crate moves: no terrain shadow is redrawn, the crate's moves with it.
        place(&mut e, Vec3::new(40.0, 34.0, 60.0));
        for (i, &(pos, yaw, pitch)) in cameras.iter().enumerate() {
            (e.camera.pos, e.camera.yaw, e.camera.pitch) = (pos, yaw, pitch);
            let moved = capture(&mut renderer, &e, w, h).unwrap();
            if i == 0 {
                assert!(!renderer.last_draw.ran[0] && renderer.last_draw.ran[1]);
            }
            let fresh = snapshot(&e, w, h).unwrap();
            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
            save_bmp(&dir.join(format!("incremental-moved-{i}.bmp")), w, h, &moved).unwrap();
            assert_same(i, "after the crate moved", w, &moved, &fresh);
        }
    }

    /// When the sun drifts, the new shadow map is drawn over several frames while the old
    /// one stays in use; edits made meanwhile must reach both, and the finished map must
    /// give the same picture as one drawn at once.
    #[test]
    fn a_drifting_sun_gets_the_same_shadow_spread_over_frames() {
        let (w, h) = (480u32, 270u32);
        let mut e = cluster_world();
        let Some(mut renderer) = offscreen_renderer() else { return };
        renderer.remesh_all(&e.world, &e.palette);
        e.world.take_dirty(usize::MAX);
        renderer.rebuild_budget = 1; // one cluster a frame
        let (pos, yaw, pitch) = CLUSTER_CAMERAS[2];
        (e.camera.pos, e.camera.yaw, e.camera.pitch) = (pos, yaw, pitch);
        let before = capture(&mut renderer, &e, w, h).unwrap();
        let old_light = renderer.baked_light.unwrap().0;

        // About one degree: past the hold, short of a jump.
        e.sun_dir = glam::Quat::from_rotation_y(0.018) * e.sun_dir.normalize();
        let mut frames = 0;
        loop {
            let picture = capture(&mut renderer, &e, w, h).unwrap();
            frames += 1;
            if frames == 1 {
                assert!(renderer.rebuild.is_some(), "the rebuild finished in one frame");
                // Meanwhile the old shadow map is still the one drawn with.
                assert_eq!(renderer.baked_light.unwrap().0, old_light);
                assert_ne!(before, picture);
                // An edit half-way through, in a cluster that may already be drawn.
                fill(&mut e, IVec3::new(118, 4, 100), IVec3::new(124, 44, 106), 0);
                fill(&mut e, IVec3::new(20, 4, 20), IVec3::new(30, 40, 30), 2);
                renderer.remesh(&mut e.world, &e.palette, usize::MAX);
            }
            if renderer.rebuild.is_none() {
                break;
            }
            assert!(frames < 100, "the rebuild never finished");
        }
        assert!(frames >= 3, "rebuilt in {frames} frames");
        assert_ne!(renderer.baked_light.unwrap().0, old_light);
        let done = capture(&mut renderer, &e, w, h).unwrap();
        let fresh = snapshot(&e, w, h).unwrap();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        save_bmp(&dir.join("drifted-sun.bmp"), w, h, &done).unwrap();
        assert_same(2, "after the sun drifted", w, &done, &fresh);
    }

    /// How many pixels differ by more than 2 in a channel.
    fn pixels_off(got: &[[u8; 4]], want: &[[u8; 4]]) -> usize {
        (0..want.len()).filter(|&p| (0..3).any(|c| want[p][c].abs_diff(got[p][c]) > 2)).count()
    }

    /// A random lump of four colours in the box `[min, min + 16)`, under a roof that keeps
    /// the whole scene in shade: the picture then depends on colours and corner darkening
    /// only, not on where the shadow map's texels happen to fall.
    fn lump_world(min: IVec3) -> Engine {
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(4, 3, 4), ..Config::default() });
        e.crosshair = false;
        e.show_fps = false;
        e.haze = 0.0;
        e.palette.set(1, [90, 150, 70], 1);
        e.palette.set(2, [200, 70, 60], 1);
        e.palette.set(3, [80, 90, 200], 1);
        e.palette.set(4, [220, 200, 90], 1);
        fill(&mut e, min + IVec3::new(-24, 50, -24), min + IVec3::new(40, 51, 40), 1);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for y in 0..16 {
            for z in 0..16 {
                for x in 0..16 {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    if seed % 100 < 45 {
                        e.world.set(min + IVec3::new(x, y, z), 1 + (seed >> 32) as u8 % 4);
                    }
                }
            }
        }
        e.sun_dir = Vec3::new(0.2, 1.0, 0.1);
        e
    }

    /// The lump straddling the corner where eight chunks meet must look exactly like the
    /// same lump inside one chunk: colours come from the right brick and the corner
    /// darkening reads the borders, edges and corners copied from the neighbours.
    #[test]
    fn chunk_borders_shade_like_chunk_interiors() {
        let (w, h) = (480u32, 270u32);
        // Not on whole voxels, so no fragment lands exactly on a voxel edge, where the
        // voxel it is coloured by is a toss-up.
        let views = [
            (Vec3::new(32.37, 62.21, 47.13), 0.0, -1.1),
            (Vec3::new(10.29, 48.43, 12.17), -2.3, -0.6),
            (Vec3::new(50.11, 20.33, 50.41), 0.8, 0.3),
        ];
        let straddling = IVec3::splat(24);
        let shift = IVec3::splat(16);
        let mut across = lump_world(straddling);
        let mut inside = lump_world(straddling + shift);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        for (i, &(pos, yaw, pitch)) in views.iter().enumerate() {
            (across.camera.pos, across.camera.yaw, across.camera.pitch) = (pos, yaw, pitch);
            (inside.camera.pos, inside.camera.yaw, inside.camera.pitch) = (pos + shift.as_vec3(), yaw, pitch);
            let Some(a) = snapshot(&across, w, h) else { return };
            let b = snapshot(&inside, w, h).unwrap();
            save_bmp(&dir.join(format!("brick-across-{i}.bmp")), w, h, &a).unwrap();
            save_bmp(&dir.join(format!("brick-inside-{i}.bmp")), w, h, &b).unwrap();
            // Both lumps fill a good part of the picture, in all four colours, with corner
            // darkening making many shades of each.
            let shades: HashSet<[u8; 4]> = a.iter().copied().collect();
            assert!(shades.len() > 200, "view {i}: only {} colours", shades.len());
            let off = pixels_off(&a, &b);
            assert!(off <= 4, "view {i}: {off} pixels differ between the lump across chunks and inside one");
        }
    }

    /// A voxel set beside a chunk border changes the corner darkening of faces in the
    /// neighbouring chunks (across a face, an edge and a corner) whose own mesh stays the
    /// same; their bricks' borders must follow.
    #[test]
    fn a_border_edit_reshades_the_neighbouring_chunks() {
        let (w, h) = (320u32, 180u32);
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(2, 2, 2), ..Config::default() });
        e.crosshair = false;
        e.show_fps = false;
        e.palette.set(1, [90, 150, 70], 1);
        e.palette.set(2, [200, 70, 60], 1);
        fill(&mut e, IVec3::ZERO, IVec3::new(64, 32, 64), 1);
        e.sun_dir = Vec3::new(-0.3, 1.0, 0.4);
        (e.camera.pos, e.camera.yaw, e.camera.pitch) = (Vec3::new(32.3, 44.0, 38.0), 0.0, -1.2);
        let Some(mut renderer) = offscreen_renderer() else { return };
        renderer.remesh_all(&e.world, &e.palette);
        e.world.take_dirty(usize::MAX);
        let mut last = capture(&mut renderer, &e, w, h).unwrap();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        let edits = [
            (IVec3::new(31, 32, 31), 2), // corner of four chunks below, on the layer above
            (IVec3::new(32, 32, 31), 2),
            (IVec3::new(31, 32, 31), 0),
            (IVec3::new(32, 31, 32), 0), // a dent at the corner of the chunk below
            (IVec3::new(31, 31, 32), 0),
            (IVec3::new(31, 32, 32), 2),
        ];
        for (i, &(p, voxel)) in edits.iter().enumerate() {
            e.world.set(p, voxel);
            renderer.remesh(&mut e.world, &e.palette, usize::MAX);
            let edited = capture(&mut renderer, &e, w, h).unwrap();
            let fresh = snapshot(&e, w, h).unwrap();
            save_bmp(&dir.join(format!("border-edit-{i}.bmp")), w, h, &edited).unwrap();
            assert_ne!(edited, last, "edit {i} is not in the picture");
            assert_same(i, "after a border edit", w, &edited, &fresh);
            last = edited;
        }
    }

    /// Ground with posts of different heights: long shadows across chunk and cluster
    /// borders, and something different to see in every chunk.
    fn streaming_world() -> Engine {
        let mut e = Engine::new(&Config { world_chunks: IVec3::new(32, 2, 32), ..Config::default() });
        e.crosshair = false;
        e.show_fps = false;
        e.palette.set(1, [90, 150, 70], 1);
        e.palette.set(2, [200, 70, 60], 1);
        e.palette.set(3, [80, 90, 200], 1);
        fill(&mut e, IVec3::ZERO, IVec3::new(1024, 4, 1024), 1);
        for z in (10..1024).step_by(37) {
            for x in (6..1024).step_by(29) {
                let top = 8 + (x * 7 + z * 13) % 40;
                let voxel = 2 + ((x + z) % 2) as u8;
                fill(&mut e, IVec3::new(x, 4, z), IVec3::new(x + 3, top, z + 3), voxel);
            }
        }
        e.sun_dir = Vec3::new(-1.0, 0.7, 0.45);
        e.world.take_dirty(usize::MAX);
        e
    }

    /// Streams the terrain out and back in on a long round trip (with an edit made far
    /// from the camera meanwhile), many times: once back, the picture and its shadows are
    /// those of a renderer that built the same chunks from scratch, the shadow map was only
    /// ever patched, and the voxel atlas stopped growing after the first trip.
    #[test]
    fn streaming_out_and_back_matches_a_fresh_render() {
        let (w, h) = (320u32, 180u32);
        let (load, evict) = (5, 7);
        let mut e = streaming_world();
        // At the centre of a chunk column, so the load and evict tests agree there.
        let home = Vec3::new(16.5 * CHUNK as f32, 60.0, 16.5 * CHUNK as f32);
        (e.camera.pos, e.camera.yaw, e.camera.pitch) = (home, 0.6, -0.5);
        let Some(mut renderer) = offscreen_renderer() else { return };
        renderer.retain_near(&mut e.world, &Palette::new(), home, load, evict, 0, 0, true);
        let fresh_start = capture(&mut renderer, &e, w, h).unwrap();
        let resident_start = renderer.chunk_meshes.len();
        let away = home + Vec3::new(430.0, 0.0, 250.0);
        let mut atlas_after_first = None;
        let mut streamed = 0;
        // Shadow triangles drawn while streaming, and what redrawing all of it would draw.
        let (mut patched, mut whole) = (0u64, 0u64);
        for trip in 0..6 {
            for (from, to) in [(home, away), (away, home)] {
                for step in 1..=24 {
                    let eye = from.lerp(to, step as f32 / 24.0);
                    e.camera.pos = eye;
                    let full_before = renderer.shadow_dirty;
                    renderer.retain_near(&mut e.world, &Palette::new(), eye, load, evict, 8, 24, false);
                    streamed += renderer.last_built;
                    capture(&mut renderer, &e, 32, 18).unwrap();
                    assert!(!full_before && !renderer.shadow_dirty, "streaming redrew the whole shadow map");
                    let stats = renderer.last_draw;
                    if stats.ran[0] {
                        let lit = faces_lit(renderer.baked_dir.unwrap());
                        let full: u64 = renderer
                            .clusters
                            .values()
                            .flat_map(|c| (0..6).filter(move |f| lit & (1 << f) != 0).map(move |f| c.face(f).len() as u64 / 3))
                            .sum();
                        let far: u64 = renderer
                            .far
                            .iter()
                            .filter(|(c, _)| !renderer.columns.contains(c))
                            .filter_map(|(_, t)| t.as_ref())
                            .map(|t| t.triangles(lit))
                            .sum();
                        patched += stats.shadow_triangles;
                        whole += full + far;
                    }
                    // Every chunk with a mesh has a brick, and nothing else has one.
                    assert_eq!(renderer.voxels.slots.len(), renderer.chunk_meshes.len());
                    assert!(renderer.chunk_meshes.keys().all(|c| renderer.voxels.slots.contains_key(c)));
                    let capacity = renderer.voxels.grid.x * renderer.voxels.grid.y * renderer.voxels.grid.z;
                    assert_eq!(renderer.voxels.slots.len() + renderer.voxels.free.len(), capacity as usize);
                }
                if trip == 0 && from == home {
                    // Far behind the camera now: this edit leaves the dirty queue unbuilt and
                    // must be there when the camera comes back.
                    fill(&mut e, IVec3::new(480, 4, 470), IVec3::new(490, 50, 480), 3);
                    fill(&mut e, IVec3::new(470, 2, 500), IVec3::new(482, 4, 512), 0);
                }
            }
            match atlas_after_first {
                None => atlas_after_first = Some(renderer.voxels.gpu_bytes()),
                Some(bytes) => assert_eq!(renderer.voxels.gpu_bytes(), bytes, "trip {trip}: the atlas keeps growing"),
            }
        }
        assert!(streamed > 1000, "only {streamed} chunks streamed");
        assert!(patched > 0 && patched < whole * 3 / 4, "patching shadows drew {patched} triangles, full redraws {whole}");
        // Back home: settle, and drop what is past the load radius, so the resident chunks
        // are exactly those a renderer starting here has.
        e.camera.pos = home;
        renderer.retain_near(&mut e.world, &Palette::new(), home, load, load, 8, usize::MAX, false);
        let back = capture(&mut renderer, &e, w, h).unwrap();
        let mut fresh = offscreen_renderer().unwrap();
        let mut world = std::mem::replace(&mut e.world, World::new(IVec3::ONE));
        fresh.retain_near(&mut world, &Palette::new(), home, load, load, 0, 0, true);
        e.world = world;
        let mut keys: Vec<_> = renderer.chunk_meshes.keys().map(|c| c.to_array()).collect();
        let mut fresh_keys: Vec<_> = fresh.chunk_meshes.keys().map(|c| c.to_array()).collect();
        keys.sort_unstable();
        fresh_keys.sort_unstable();
        assert_eq!(keys, fresh_keys, "different chunks are resident");
        assert!(keys.len() >= resident_start / 2);
        let want = capture(&mut fresh, &e, w, h).unwrap();
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/render-tests");
        save_bmp(&dir.join("streamed-start.bmp"), w, h, &fresh_start).unwrap();
        save_bmp(&dir.join("streamed-back.bmp"), w, h, &back).unwrap();
        save_bmp(&dir.join("streamed-fresh.bmp"), w, h, &want).unwrap();
        assert_ne!(fresh_start, back, "the edit made while away is not in the picture");
        assert_same(0, "after streaming out and back", w, &back, &want);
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

    #[test]
    fn nearby_plants_sway_between_frames_and_distant_ones_do_not() {
        let mut engine = Engine::new(&Default::default());
        engine.crosshair = false;
        engine.show_fps = false;
        engine.clouds = 0.0;
        engine.palette.set(1, [40, 70, 30], 1);
        engine.palette.set(2, [240, 30, 30], 1);
        engine.palette.set_sway(2, true);
        for x in 0..24 {
            for z in 0..24 {
                engine.world.set(IVec3::new(x, 0, z), 1);
            }
        }
        for y in 1..=14 {
            engine.world.set(IVec3::new(8, y, 8), 2);
        }
        // Looking along -Z at the stalk from a few voxels south of it.
        engine.camera.pos = Vec3::new(8.0, 8.0, 22.0);
        engine.camera.yaw = 0.0;
        engine.camera.pitch = 0.0;
        engine.sway_focus = Some(engine.camera.pos);
        engine.sway_radius = crate::engine::SWAY_RADIUS;

        let reds = |img: &[[u8; 4]]| -> Vec<usize> {
            img.iter()
                .enumerate()
                .filter(|(_, p)| p[0] > 70 && p[0] > p[1] + 25 && p[0] > p[2] + 25)
                .map(|(i, _)| i)
                .collect()
        };
        engine.elapsed = 0.0;
        let Some(near_a) = snapshot(&engine, 128, 96) else {
            return;
        };
        engine.elapsed = 2.4;
        let near_b = snapshot(&engine, 128, 96).unwrap();
        let a = reds(&near_a);
        let b = reds(&near_b);
        assert!(a.len() > 20 && b.len() > 20, "the stalk is not in the picture ({} {})", a.len(), b.len());
        assert_ne!(a, b, "a plant inside the radius did not move");

        // The same stalk, with the player far enough away that it is outside the radius.
        engine.sway_focus = Some(engine.camera.pos + Vec3::Z * (crate::engine::SWAY_RADIUS + 50.0));
        engine.elapsed = 0.0;
        let far_a = reds(&snapshot(&engine, 128, 96).unwrap());
        engine.elapsed = 2.4;
        let far_b = reds(&snapshot(&engine, 128, 96).unwrap());
        assert_eq!(far_a, far_b, "a plant past the radius moved");
    }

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

    /// A wide world must not keep a mesh for every chunk. Only the neighbourhood
    /// around the camera stays resident, and edits past that neighbourhood do not
    /// grow the mesh back.
    #[test]
    fn retain_near_bounds_mesh_residency_to_the_camera() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no GPU available: skipping residency test");
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&Default::default())) else {
            eprintln!("no GPU available: skipping residency test");
            return;
        };
        let mut renderer = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);

        let chunks = IVec3::new(96, 2, 96);
        let mut world = World::new(chunks);
        for z in 0..chunks.z * CHUNK {
            for x in 0..chunks.x * CHUNK {
                world.set(IVec3::new(x, 0, z), 1);
            }
        }
        let columns = (chunks.x * chunks.z) as usize;
        let centre = Vec3::new(48.0 * CHUNK as f32 + 16.0, 20.0, 48.0 * CHUNK as f32 + 16.0);
        renderer.retain_near(&mut world, &Palette::new(), centre, 6, 8, 0, 0, true);
        let near = renderer.chunk_meshes.len();
        assert!(near > 40 && near < 400, "resident {near}, world columns {columns}");
        assert!(near < columns / 4, "resident {near} is too close to the whole map ({columns})");
        assert!(renderer.chunk_meshes.contains_key(&IVec3::new(48, 0, 48)));
        assert!(!renderer.chunk_meshes.contains_key(&IVec3::new(0, 0, 0)));
        assert_eq!(world.dirty_count(), 0, "the launch backlog must not keep meshing the rest of the map");
        // The rest of the map is there at low detail: one far tile per cluster column.
        assert_eq!(renderer.far.len(), (chunks.x / CLUSTER * chunks.z / CLUSTER) as usize);
        let corner_tile = renderer.far[&(0, 0)].as_ref().expect("the far corner has a tile");
        // One layer of cubes rounds up to one far cell, and to one coarse cell of twice that.
        assert_eq!((corner_tile.min, corner_tile.max.y), (Vec3::ZERO, 8.0));
        assert!(corner_tile.triangles(0b111111) >= 2);

        let corner = Vec3::new(16.0, 20.0, 16.0);
        renderer.retain_near(&mut world, &Palette::new(), corner, 6, 8, 0, usize::MAX, false);
        assert!(renderer.chunk_meshes.contains_key(&IVec3::new(0, 0, 0)));
        assert!(!renderer.chunk_meshes.contains_key(&IVec3::new(48, 0, 48)));
        assert!(renderer.chunk_meshes.len() < 400);

        // An edit beside the camera is rebuilt. An edit far away is not given a mesh.
        world.set(IVec3::new(4, 0, 4), 1);
        world.set(IVec3::new(48 * CHUNK + 4, 0, 48 * CHUNK + 4), 1);
        renderer.retain_near(&mut world, &Palette::new(), corner, 6, 8, 32, 0, false);
        assert!(renderer.chunk_meshes.contains_key(&IVec3::new(0, 0, 0)));
        assert!(!renderer.chunk_meshes.contains_key(&IVec3::new(48, 0, 48)));
        // The far edit is not forgotten: its tile is rebuilt, a storey higher now.
        let far_column = column_of(IVec3::new(48, 0, 48));
        assert!(!renderer.far_dirty.contains(&far_column));
        for y in 1..40 {
            world.set(IVec3::new(48 * CHUNK + 4, y, 48 * CHUNK + 4), 1);
        }
        assert_eq!(renderer.far[&far_column].as_ref().unwrap().max.y, 8.0);
        renderer.retain_near(&mut world, &Palette::new(), corner, 6, 8, 32, 0, false);
        assert_eq!(renderer.far[&far_column].as_ref().unwrap().max.y, 40.0);
        // An edit under resident terrain waits: its tile is rebuilt when it is needed.
        world.set(IVec3::new(4, 1, 4), 1);
        renderer.retain_near(&mut world, &Palette::new(), corner, 6, 8, 32, 0, false);
        assert!(renderer.far_dirty.contains(&(0, 0)));
        renderer.retain_near(&mut world, &Palette::new(), centre, 6, 8, 32, usize::MAX, false);
        assert!(!renderer.far_dirty.contains(&(0, 0)), "evicting the corner rebuilt its far tile");
    }

    /// A short horizon on a wide world keeps far tiles near the camera and leaves the
    /// far corner until the camera gets there.
    #[test]
    fn far_tiles_stay_inside_the_horizon() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("no GPU available: skipping horizon test");
            return;
        };
        let Ok((device, queue)) = pollster::block_on(adapter.request_device(&Default::default())) else {
            eprintln!("no GPU available: skipping horizon test");
            return;
        };
        let mut renderer = Renderer::new(device, queue, wgpu::TextureFormat::Rgba8Unorm);
        let chunks = IVec3::new(64, 1, 64);
        let mut world = World::new(chunks);
        for z in (0..chunks.z).step_by(CLUSTER as usize) {
            for x in (0..chunks.x).step_by(CLUSTER as usize) {
                world.set(IVec3::new(x * CHUNK + 1, 0, z * CHUNK + 1), 1);
            }
        }
        let total = ((chunks.x / CLUSTER) * (chunks.z / CLUSTER)) as usize;
        let centre = Vec3::new(32.0 * CHUNK as f32, 20.0, 32.0 * CHUNK as f32);
        renderer.far_horizon = 8;
        renderer.retain_near(&mut world, &Palette::new(), centre, 2, 4, 0, 0, true);
        assert!(renderer.far.len() < total, "kept {} of {total} tiles", renderer.far.len());
        assert!(renderer.far.len() > 4, "kept {}", renderer.far.len());
        assert!(!renderer.far.contains_key(&(0, 0)), "the far corner is outside the horizon");
        assert!(renderer.far.keys().any(|&(x, z)| {
            let dx = x * CLUSTER + CLUSTER / 2 - 32;
            let dz = z * CLUSTER + CLUSTER / 2 - 32;
            dx * dx + dz * dz <= 8 * 8
        }));
    }
}
