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
}

/// Rebuild the cached world shadow once the light has turned by about a third of a degree.
const SHADOW_HOLD: f32 = 0.99998;
/// A light that turned by more than about three degrees at once (a new time of day) gets
/// its shadow map redrawn at once rather than over several frames.
const SHADOW_JUMP: f32 = 0.99863;
/// Triangles per frame spent on a shadow map that is rebuilt over several frames.
const SHADOW_REBUILD_TRIS: u64 = 1_000_000;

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

/// Palette indices for the whole world, so a merged face can be coloured per voxel.
/// A 3D texture keeps a voxel and its neighbours on the same cache line; the old
/// storage-buffer indirection re-decoded a chunk slot for every one of those reads.
struct VoxelPool {
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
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
            ],
        });
        let palette_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("palette"),
            size: (256 * 16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (texture, view) = Self::volume(device, 1, 1, 1);
        let group = Self::bind(device, &layout, &view, &palette_buf);
        Self {
            layout,
            group,
            texture,
            view,
            palette_buf,
            size: IVec3::ONE,
            uploaded: HashSet::new(),
            staging: Vec::new(),
        }
    }

    fn volume(device: &wgpu::Device, width: u32, height: u32, depth: u32) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("voxels"),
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
        palette: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxels"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 1, resource: palette.as_entire_binding() },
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
        let (texture, view) = Self::volume(device, width, height, depth);
        if device.features().contains(wgpu::Features::CLEAR_TEXTURE) {
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_texture(&texture, &Default::default());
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
        }
        self.texture = texture;
        self.view = view;
        self.group = Self::bind(device, &self.layout, &self.view, &self.palette_buf);
        self.size = size;
        self.uploaded.clear();
    }

    fn free_chunk(&mut self, queue: &wgpu::Queue, chunk: IVec3) {
        if self.uploaded.remove(&chunk) {
            self.staging.clear();
            self.staging.resize((CHUNK * CHUNK * CHUNK) as usize, 0);
            self.write_chunk(queue, chunk, &self.staging);
        }
    }

    /// Copies one chunk into the volume. The chunk's bytes are already x, then z, then y,
    /// which is the texture's own row order, so they go up as they are: `write_texture`
    /// (unlike a buffer copy) takes rows of any length and pads them itself.
    fn upload(&mut self, queue: &wgpu::Queue, chunk: IVec3, voxels: &[u8]) {
        self.write_chunk(queue, chunk, voxels);
        self.uploaded.insert(chunk);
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
                bytes_per_row: Some(CHUNK as u32),
                rows_per_image: Some(CHUNK as u32),
            },
            wgpu::Extent3d { width: CHUNK as u32, height: CHUNK as u32, depth_or_array_layers: CHUNK as u32 },
        );
    }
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
    /// World-space corner (voxel corners sit on integers, so 16 bits keeps them exactly
    /// and halves the vertex data the GPU reads) and face index.
    vertices: Vec<[u16; 4]>,
    /// Chunk-local indices grouped by face direction, and within one direction by the
    /// plane the face lies on: faces of direction `f` on chunk-local plane `p` are
    /// `planes[f][p]..planes[f][p + 1]`.
    indices: Vec<u32>,
    planes: Box<[[u32; CHUNK_PLANES + 1]; 6]>,
    /// Bounds of all vertices.
    min: [u16; 3],
    max: [u16; 3],
    rendered_voxels: usize,
}

/// Meshes one chunk and packs it for the GPU; `None` when it has no faces.
/// Pure, so many chunks can be built on several threads at once.
fn build_chunk(world: &World, chunk: IVec3) -> Option<ChunkMesh> {
    let mesh: SurfaceMesh = mesh_chunk_surface(world, chunk);
    if mesh.indices.is_empty() {
        return None;
    }
    let origin = chunk * CHUNK;
    let mut min = [u16::MAX; 3];
    let mut max = [0u16; 3];
    let vertices: Vec<[u16; 4]> = mesh
        .vertices
        .iter()
        .map(|v: &SurfaceVertex| {
            let p = [
                (v.pos[0] as i32 + origin.x) as u16,
                (v.pos[1] as i32 + origin.y) as u16,
                (v.pos[2] as i32 + origin.z) as u16,
            ];
            for a in 0..3 {
                min[a] = min[a].min(p[a]);
                max[a] = max[a].max(p[a]);
            }
            [p[0], p[1], p[2], v.normal as u16]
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

/// Builds the given chunks, spread over all cores when there is more than one.
/// `alongside` runs on the calling thread meanwhile.
fn build_chunks(world: &World, chunks: &[IVec3], alongside: impl FnOnce()) -> Vec<Option<ChunkMesh>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(chunks.len());
    if threads <= 1 {
        alongside();
        return chunks.iter().map(|&c| build_chunk(world, c)).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<ChunkMesh>> = (0..chunks.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&chunk) = chunks.get(i) else { break };
                        done.push((i, build_chunk(world, chunk)));
                    }
                    done
                })
            })
            .collect();
        alongside();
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
    rects: &[TexelRect],
    light: &Mat4,
    lit: u8,
    (clear, shadow, globals): (&wgpu::RenderPipeline, &wgpu::RenderPipeline, &wgpu::BindGroup),
    stats: &mut DrawStats,
) {
    let mut ranges = Vec::new();
    for rect in rects {
        pass.set_scissor_rect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]);
        pass.set_pipeline(clear);
        pass.draw(0..3, 0..1);
        pass.set_pipeline(shadow);
        pass.set_bind_group(0, globals, &[]);
        stats.draw_calls += 1;
        for c in clusters.values() {
            if !light_rect(light, c.min, c.max).is_some_and(|r| rects_overlap(&r, rect)) {
                continue;
            }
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
    }
}

fn rects_overlap(a: &TexelRect, b: &TexelRect) -> bool {
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
}

/// Joins overlapping rectangles until none overlap, so no texel is redrawn twice.
fn merge_rects(mut rects: Vec<TexelRect>) -> Vec<TexelRect> {
    'again: loop {
        for i in 0..rects.len() {
            for j in i + 1..rects.len() {
                if rects_overlap(&rects[i], &rects[j]) {
                    let b = rects.swap_remove(j);
                    let a = &mut rects[i];
                    *a = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                    continue 'again;
                }
            }
        }
        return rects;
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
    merge_vertices: Vec<[u16; 4]>,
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
            device,
            queue,
            shadow_pipeline,
            world_shadow_pipeline,
            sky_pipeline,
            scene_pipeline,
            world_pipeline,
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
    pub fn remesh(&mut self, world: &mut World, _palette: &Palette, max: usize) {
        let chunks = world.take_dirty(max);
        let meshes = build_chunks(world, &chunks, || {});
        let start = std::time::Instant::now();
        for (chunk, mesh) in chunks.into_iter().zip(meshes) {
            self.apply_chunk(world, chunk, mesh);
        }
        self.flush_clusters();
        self.last_merge_ms = start.elapsed().as_secs_f64() * 1000.0;
    }

    pub fn rendered_chunk_voxels(&self) -> usize {
        self.chunk_rendered_voxels
    }

    /// Throws away all chunk meshes and builds every one from scratch,
    /// leaving the world's change tracking alone.
    pub fn remesh_all(&mut self, world: &World, _palette: &Palette) {
        self.chunk_meshes.clear();
        self.clusters.clear();
        self.dirty_clusters.clear();
        self.shadow_chunks.clear();
        self.chunk_rendered_voxels = 0;
        self.shadow_dirty = true;
        let device = self.device.clone();
        let queue = self.queue.clone();
        self.voxels.reset(&device, &queue, world.size_chunks());
        let size = world.size_chunks();
        let mut chunks = Vec::new();
        for y in 0..size.y {
            for z in 0..size.z {
                for x in 0..size.x {
                    let chunk = IVec3::new(x, y, z);
                    if world.chunk_voxels(chunk).is_some() {
                        chunks.push(chunk);
                    }
                }
            }
        }
        // The voxel volume goes up while the other cores mesh.
        let voxel_pool = &mut self.voxels;
        let meshes = build_chunks(world, &chunks, || {
            for &chunk in &chunks {
                if let Some(voxels) = world.chunk_voxels(chunk) {
                    voxel_pool.upload(&queue, chunk, voxels.as_slice());
                }
            }
        });
        for (chunk, mesh) in chunks.into_iter().zip(meshes) {
            if let Some(mesh) = mesh {
                self.chunk_rendered_voxels += mesh.rendered_voxels;
                self.chunk_meshes.insert(chunk, mesh);
                self.dirty_clusters.insert(chunk >> CLUSTER_SHIFT);
            }
        }
        self.flush_clusters();
        self.shadow_chunks.clear();
    }

    /// Takes a chunk's fresh mesh (built by [`build_chunk`]) and its voxels.
    fn apply_chunk(&mut self, world: &World, chunk: IVec3, mesh: Option<ChunkMesh>) {
        match world.chunk_voxels(chunk) {
            Some(voxels) => self.voxels.upload(&self.queue, chunk, voxels.as_slice()),
            None => self.voxels.free_chunk(&self.queue, chunk),
        }
        let old = match mesh {
            // Neighbours of an edit are often queued without their own faces changing.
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
                    min: Vec3::from(m.min.map(f32::from)),
                    max: Vec3::from(m.max.map(f32::from)),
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
        let turned = self.baked_dir.map_or(-1.0, |d| d.dot(lighting.shadow_dir));
        // A new world, or a light that jumped: redraw the whole world shadow now.
        let rebuild_world = self.shadow_dirty || turned < SHADOW_JUMP;
        if rebuild_world {
            self.rebuild = None;
        } else if turned < SHADOW_HOLD && self.rebuild.is_none() {
            // The light drifted: draw its new shadow map over the next few frames,
            // in a fixed order (popped from the back: lowest cluster first).
            let mut queue: Vec<IVec3> = self.clusters.keys().copied().collect();
            queue.sort_unstable_by_key(|c| std::cmp::Reverse(c.to_array()));
            self.rebuild = Some(ShadowRebuild {
                dir: lighting.shadow_dir,
                light: live_light,
                queue,
                edits: Vec::new(),
                started: false,
            });
        }
        // This frame's share of that, and whether it completes it.
        let mut rebuild_batch: Vec<IVec3> = Vec::new();
        let mut rebuild_done = false;
        if let Some(r) = &mut self.rebuild {
            let lit = faces_lit(r.dir);
            let mut budget = self.rebuild_budget;
            while let Some(&cc) = r.queue.last() {
                let tris: u64 = self.clusters.get(&cc).map_or(0, |c| {
                    (0..6).filter(|f| lit & (1 << f) != 0).map(|f| c.face(f).len() as u64 / 3).sum()
                });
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
        let chunks = engine.world.size_chunks();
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
            world_chunks: [chunks.x as u32, chunks.y as u32, chunks.z as u32, 0],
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
            let size = Vec3::splat(CHUNK as f32);
            merge_rects(
                chunks
                    .iter()
                    .filter_map(|c| {
                        let min = (*c * CHUNK).as_vec3();
                        light_rect(light, min, min + size)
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
                draw_lit_clusters(&mut pass, self.clusters.values(), lit, &mut stats);
            }
            let pipelines = (&self.shadow_clear_pipeline, &self.world_shadow_pipeline, &self.globals_group);
            redraw_shadow_rects(&mut pass, &self.clusters, &shadow_rects, &light_view_proj, lit, pipelines, &mut stats);
            drop(pass);
            if rebuild_world {
                self.shadow_dirty = false;
                self.baked_dir = Some(lighting.shadow_dir);
                self.baked_light = Some(live_light);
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
            let pipelines = (&self.shadow_clear_pipeline, &self.world_shadow_pipeline, globals_group);
            redraw_shadow_rects(&mut pass, &self.clusters, &rebuild_rects, &r.light.0, lit, pipelines, &mut stats);
        }
        if rebuild_done {
            // The new map is whole: it is the one in use from this frame on.
            let r = self.rebuild.take().expect("a rebuild was in progress");
            self.baked_slot = 1 - self.baked_slot;
            self.baked_dir = Some(r.dir);
            self.baked_light = Some(r.light);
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
    /// Re-meshing changed chunks and uploading them.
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
}

/// What [`profile`] measured.
#[derive(Clone, Debug, Default)]
pub struct ProfileReport {
    /// Meshing and uploading the whole world before the first frame, in milliseconds.
    pub remesh_all: f64,
    pub world_triangles: u64,
    pub clusters: usize,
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
            "world: {} triangles in {} clusters, meshed in {:.0} ms; {} frames",
            self.world_triangles,
            self.clusters,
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
        let mean_total = self.frames.iter().map(|f| f.total).sum::<f64>() / n;
        let _ = writeln!(out, "mean {:.1} fps", 1000.0 / mean_total.max(1e-9));
        out
    }
}

/// Runs `frames` frames offscreen at the given size the way the window loop does
/// (`tick`, re-mesh a few chunks, draw) and times each part, waiting for the GPU after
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
    renderer.remesh_all(&engine.world, &engine.palette);
    engine.world.take_dirty(usize::MAX);
    engine.full_remesh = false;
    let _ = renderer.device.poll(wgpu::PollType::wait_indefinitely());
    let mut report = ProfileReport {
        remesh_all: ms(start),
        world_triangles: renderer.clusters.values().map(Cluster::triangles).sum(),
        clusters: renderer.clusters.len(),
        gpu_pass_times: renderer.timing.is_some(),
        frames: Vec::with_capacity(frames),
    };
    // Two unmeasured frames: the first builds the shadow map and compiles pipelines.
    for i in 0..frames + 2 {
        let start = Instant::now();
        tick(engine, i);
        let update = ms(start);
        let mark = Instant::now();
        if std::mem::take(&mut engine.full_remesh) {
            renderer.remesh_all(&engine.world, &engine.palette);
            engine.world.take_dirty(usize::MAX);
        }
        renderer.remesh(&mut engine.world, &engine.palette, crate::app::REMESH_PER_FRAME);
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
            });
        }
    }
    Some(report)
}

/// Draws the engine's current state without a window and returns the picture as
/// RGBA pixels, top row first. For tests and screenshots; `None` if no GPU is available.
pub fn snapshot(engine: &Engine, width: u32, height: u32) -> Option<Vec<[u8; 4]>> {
    if width == 0 || height == 0 {
        return None;
    }
    let mut renderer = offscreen_renderer()?;
    renderer.remesh_all(&engine.world, &engine.palette);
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
