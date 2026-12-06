//! Turns voxels into triangles: visible faces, merged into rectangles where possible, with the corners
//! darkened where neighbouring voxels crowd them (cheap ambient occlusion).

use bytemuck::{Pod, Zeroable};
use glam::{IVec3, Mat4, Vec3};

use crate::model::VoxelGrid;
use crate::palette::Palette;
use crate::world::{Voxel, World, CHUNK, EMPTY};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 3],
}

/// A world-surface vertex. Colour and corner darkening are resolved in the shader
/// from the voxel grid, so adjacent faces can merge even when their colours differ.
/// `normal` is an index into [`FACES`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct SurfaceVertex {
    pub pos: [f32; 3],
    pub normal: u32,
    /// Voxels this corner sits above the plant's root. 0 for ground, trunks and
    /// the root itself: the shader leaves those corners where they are.
    pub sway: u32,
}

#[derive(Clone, Default)]
pub struct SurfaceMesh {
    pub vertices: Vec<SurfaceVertex>,
    /// Triangles grouped by face direction, in the order of [`FACES`].
    pub indices: Vec<u32>,
    /// Where each face direction's triangles start in `indices`; direction `f` owns
    /// `face_start[f]..face_start[f + 1]` (to the end for the last one).
    pub face_start: [u32; 6],
    pub rendered_voxels: usize,
}

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub rendered_voxels: usize,
}

/// Face normal and two edge directions `u`, `v` with `u x v = normal`,
/// so corners listed (0,0) (1,0) (1,1) (0,1) run anticlockwise seen from outside.
const FACES: [(IVec3, IVec3, IVec3); 6] = [
    (IVec3::X, IVec3::Y, IVec3::Z),
    (IVec3::NEG_X, IVec3::Z, IVec3::Y),
    (IVec3::Y, IVec3::Z, IVec3::X),
    (IVec3::NEG_Y, IVec3::X, IVec3::Z),
    (IVec3::Z, IVec3::X, IVec3::Y),
    (IVec3::NEG_Z, IVec3::Y, IVec3::X),
];
const CORNERS: [(i32, i32); 4] = [(0, 0), (1, 0), (1, 1), (0, 1)];
const BRIGHTNESS: [f32; 4] = [1.0, 0.8, 0.65, 0.5];

/// Meshes the box `[min, min + size)`. `sample` is also asked about voxels
/// just outside the box, to hide faces and shade corners at its edges.
/// Vertex positions are relative to `min`.
///
/// Neighbouring faces of the same voxel type are merged into larger rectangles
/// wherever their corner darkening is even, so big flat areas cost few triangles.
pub fn mesh_region(
    sample: impl Fn(IVec3) -> Voxel,
    min: IVec3,
    size: IVec3,
    palette: &Palette,
) -> Mesh {
    // Copy the box plus a one-voxel border once; everything below reads this copy.
    let pad = size + 2;
    let index = |p: IVec3| ((p.x + 1) + pad.x * ((p.z + 1) + pad.z * (p.y + 1))) as usize;
    let mut voxels = vec![EMPTY; (pad.x * pad.y * pad.z) as usize];
    let mut any = false;
    for y in -1..=size.y {
        for z in -1..=size.z {
            for x in -1..=size.x {
                let p = IVec3::new(x, y, z);
                let v = sample(min + p);
                voxels[index(p)] = v;
                any |= v != EMPTY;
            }
        }
    }
    let mut mesh = Mesh::default();
    if !any {
        return mesh;
    }
    let dx = 1usize;
    let dz = pad.x as usize;
    let dy = (pad.x * pad.z) as usize;
    let mut rendered_voxels = 0usize;
    for y in 1..=size.y as usize {
        let y_off = y * dy;
        for z in 1..=size.z as usize {
            let row = y_off + z * dz;
            for x in 1..=size.x as usize {
                let i = row + x;
                if voxels[i] != EMPTY
                    && (voxels[i - dx] == EMPTY
                        || voxels[i + dx] == EMPTY
                        || voxels[i - dz] == EMPTY
                        || voxels[i + dz] == EMPTY
                        || voxels[i - dy] == EMPTY
                        || voxels[i + dy] == EMPTY)
                {
                    rendered_voxels += 1;
                }
            }
        }
    }
    if rendered_voxels == 0 {
        return mesh;
    }
    mesh.rendered_voxels = rendered_voxels;
    let at = |p: IVec3| voxels[index(p)];
    let solid = |p: IVec3| voxels[index(p)] != EMPTY;

    for (normal, u, v) in FACES {
        // Which coordinate each direction runs along.
        let axis = |d: IVec3| d.abs().to_array().iter().position(|&c| c == 1).unwrap();
        let (na, ua, va) = (axis(normal), axis(u), axis(v));
        let (nu, nv) = (size[ua], size[va]);
        // Per layer: the mergeable faces, as (voxel, darkening level); None = nothing to merge.
        let mut mask: Vec<Option<(Voxel, usize)>> = vec![None; (nu * nv) as usize];
        for layer in 0..size[na] {
            for iv in 0..nv {
                for iu in 0..nu {
                    let mut p = IVec3::ZERO;
                    p[na] = layer;
                    p[ua] = iu;
                    p[va] = iv;
                    let cell = &mut mask[(iu + nu * iv) as usize];
                    *cell = None;
                    let voxel = at(p);
                    let outside = p + normal;
                    if voxel == EMPTY || solid(outside) {
                        continue;
                    }
                    let mut levels = [0usize; 4];
                    for (i, (cu, cv)) in CORNERS.into_iter().enumerate() {
                        let du = if cu == 1 { u } else { -u };
                        let dv = if cv == 1 { v } else { -v };
                        let (s1, s2) = (solid(outside + du), solid(outside + dv));
                        levels[i] = if s1 && s2 {
                            3
                        } else {
                            s1 as usize + s2 as usize + solid(outside + du + dv) as usize
                        };
                    }
                    if levels.iter().all(|&l| l == levels[0]) {
                        *cell = Some((voxel, levels[0]));
                    } else {
                        // Unevenly shaded faces keep their own quad so the shading stays exact.
                        push_quad(&mut mesh, p, IVec3::ONE, (normal, u, v), palette.color(voxel), levels);
                    }
                }
            }
            // Grow each remaining face into the widest, then tallest, rectangle of equals.
            for iv in 0..nv {
                let mut iu = 0;
                while iu < nu {
                    let Some(key) = mask[(iu + nu * iv) as usize] else {
                        iu += 1;
                        continue;
                    };
                    let mut w = 1;
                    while iu + w < nu && mask[(iu + w + nu * iv) as usize] == Some(key) {
                        w += 1;
                    }
                    let mut h = 1;
                    while iv + h < nv
                        && (0..w).all(|k| mask[(iu + k + nu * (iv + h)) as usize] == Some(key))
                    {
                        h += 1;
                    }
                    for dv in 0..h {
                        for du in 0..w {
                            mask[(iu + du + nu * (iv + dv)) as usize] = None;
                        }
                    }
                    let mut p = IVec3::ZERO;
                    p[na] = layer;
                    p[ua] = iu;
                    p[va] = iv;
                    let mut extent = IVec3::ONE;
                    extent[ua] = w;
                    extent[va] = h;
                    push_quad(&mut mesh, p, extent, (normal, u, v), palette.color(key.0), [key.1; 4]);
                    iu += w;
                }
            }
        }
    }
    mesh
}

/// Adds one rectangle: the `normal` side of the voxels from `p` spanning `extent`.
fn push_quad(
    mesh: &mut Mesh,
    p: IVec3,
    extent: IVec3,
    (normal, u, v): (IVec3, IVec3, IVec3),
    color: [f32; 3],
    levels: [usize; 4],
) {
    let base = p + normal.max(IVec3::ZERO);
    let first = mesh.vertices.len() as u32;
    for (i, (cu, cv)) in CORNERS.into_iter().enumerate() {
        let b = BRIGHTNESS[levels[i]];
        mesh.vertices.push(Vertex {
            pos: (base + u * extent * cu + v * extent * cv).as_vec3().to_array(),
            normal: normal.as_vec3().to_array(),
            color: color.map(|c| c * b),
        });
    }
    // Split along the diagonal that keeps shading symmetric.
    let order: [u32; 6] = if levels[0] + levels[2] > levels[1] + levels[3] {
        [1, 2, 3, 1, 3, 0]
    } else {
        [0, 1, 2, 0, 2, 3]
    };
    mesh.indices.extend(order.map(|i| first + i));
}

/// Meshes one world chunk by occupancy alone. Positions are relative to the chunk's
/// corner. Faces that share a plane merge into large rectangles; the shader paints
/// each voxel its own colour, so nothing visible is lost and flat areas stay one quad.
///
/// Voxels [`Palette::sways`](crate::palette::Palette::sways) (and thin
/// [`sways_if_thin`](crate::palette::Palette::sways_if_thin) blades) are meshed on
/// their own, not merged into the ground or a trunk. Each of their corners records
/// how far it sits above the plant's root, so the shader can bend the plant without
/// dragging whatever it grows from. With nothing marked, the triangles match
/// [`mesh_surface`] over the same chunk.
///
/// This is the fast path: it reads the chunk and its six neighbours from the occupancy
/// rows kept beside the voxels, finds exposed faces with bit operations, greedy-merges
/// them with bit scans and welds corners through a flat per-plane table.
pub fn mesh_chunk_surface(world: &World, chunk: IVec3, palette: &Palette) -> SurfaceMesh {
    let Some(rows) = world.chunk_occupancy(chunk) else {
        return SurfaceMesh::default();
    };
    const N: usize = CHUNK as usize;
    const P: usize = N + 2;

    // occ[(y + 1) * P + (z + 1)]: bit x set when voxel (x, y, z) is solid, for y and z
    // in -1..=32 (the ring comes from the neighbouring chunks; corners stay empty).
    let mut occ = [0u32; P * P];
    let mut any = 0u32;
    for y in 0..N {
        for z in 0..N {
            let bits = rows[z + N * y];
            occ[(y + 1) * P + z + 1] = bits;
            any |= bits;
        }
    }
    if any == 0 {
        return SurfaceMesh::default();
    }
    if let Some(nb) = world.chunk_occupancy(chunk - IVec3::Y) {
        for z in 0..N {
            occ[z + 1] = nb[z + N * (N - 1)];
        }
    }
    if let Some(nb) = world.chunk_occupancy(chunk + IVec3::Y) {
        for z in 0..N {
            occ[(N + 1) * P + z + 1] = nb[z];
        }
    }
    if let Some(nb) = world.chunk_occupancy(chunk - IVec3::Z) {
        for y in 0..N {
            occ[(y + 1) * P] = nb[(N - 1) + N * y];
        }
    }
    if let Some(nb) = world.chunk_occupancy(chunk + IVec3::Z) {
        for y in 0..N {
            occ[(y + 1) * P + N + 1] = nb[N * y];
        }
    }
    // The x neighbours as one bit per z, per y.
    let column = |nb: &[u32; N * N], x: usize| {
        let mut out = [0u32; N];
        for y in 0..N {
            for z in 0..N {
                out[y] |= ((nb[z + N * y] >> x) & 1) << z;
            }
        }
        out
    };
    let x_minus = world.chunk_occupancy(chunk - IVec3::X).map_or([0; N], |nb| column(nb, N - 1));
    let x_plus = world.chunk_occupancy(chunk + IVec3::X).map_or([0; N], |nb| column(nb, 0));

    // Bits of voxels the wind may bend. Empty when the palette marks nothing, so the
    // mesh below is exactly the occupancy mesh.
    let origin = chunk * CHUNK;
    let mut plant_rows = [0u32; N * N];
    if palette.any_sway() {
        for y in 0..N {
            for z in 0..N {
                let mut bits = rows[z + N * y];
                let mut plant = 0u32;
                while bits != 0 {
                    let x = bits.trailing_zeros();
                    bits &= !(1 << x);
                    let p = origin + IVec3::new(x as i32, y as i32, z as i32);
                    if voxel_sways(world, palette, p) {
                        plant |= 1 << x;
                    }
                }
                plant_rows[y * N + z] = plant;
            }
        }
    }

    // Exposed faces per direction, as rows over x: faces[f][y * 32 + z].
    // Swaying voxels are split out so a leaf face cannot merge into the trunk.
    let mut faces = [[0u32; N * N]; 6];
    let mut plant_faces = [[0u32; N * N]; 6];
    let mut rendered_voxels = 0usize;
    for y in 0..N {
        for z in 0..N {
            let c = (y + 1) * P + z + 1;
            let s = occ[c];
            if s == 0 {
                continue;
            }
            let i = y * N + z;
            let xp = (x_plus[y] >> z) & 1;
            let xm = (x_minus[y] >> z) & 1;
            let grow = plant_rows[i];
            let f = [
                s & !((s >> 1) | (xp << 31)),
                s & !((s << 1) | xm),
                s & !occ[c + P],
                s & !occ[c - P],
                s & !occ[c + 1],
                s & !occ[c - 1],
            ];
            for ((dst, plant), bits) in faces.iter_mut().zip(plant_faces.iter_mut()).zip(f) {
                dst[i] = bits & !grow;
                plant[i] = bits & grow;
            }
            rendered_voxels += (f[0] | f[1] | f[2] | f[3] | f[4] | f[5]).count_ones() as usize;
        }
    }
    let mut mesh = SurfaceMesh::default();
    if rendered_voxels == 0 {
        return mesh;
    }
    mesh.rendered_voxels = rendered_voxels;

    // Per face direction, re-lay the faces as planes[layer][v] = bits over u, matching
    // the (normal, u, v) axes of FACES, so the greedy pass below is the same for all six.
    let mut planes = [[0u32; N]; N];
    let mut block = [0u32; N];
    // Weld table: one slot per corner of a 33x33 plane, valid when its stamp matches.
    let mut slot_stamp = [0u32; (N + 1) * (N + 1)];
    let mut slot_index = [0u32; (N + 1) * (N + 1)];
    let mut stamp = 0u32;
    let mut roots = PlantRoots::new();
    let has_plants = plant_faces.iter().any(|dir| dir.iter().any(|&bits| bits != 0));
    for face in 0..6 {
        mesh.face_start[face] = mesh.indices.len() as u32;
        // Rigid faces first, then plants, so one direction stays one index range.
        for swaying in [false, true] {
            if swaying && !has_plants {
                continue;
            }
            let dir: &[u32] = if swaying { &plant_faces[face] } else { &faces[face] };
            if dir.iter().all(|&bits| bits == 0) {
                continue;
            }
            load_planes(face, dir, &mut planes, &mut block);

            let (normal, u, v) = FACES[face];
            let axis = |d: IVec3| d.abs().to_array().iter().position(|&c| c == 1).unwrap();
            let (na, ua, va) = (axis(normal), axis(u), axis(v));
            let lift = normal.max_element().max(0) as u32;
            for (layer, rows) in planes.iter_mut().enumerate() {
                if rows.iter().fold(0, |a, &r| a | r) == 0 {
                    continue;
                }
                stamp += 1;
                let plane = layer as u32 + lift;
                let mut corner = |mesh: &mut SurfaceMesh, cu: u32, cv: u32| -> u32 {
                    let slot = (cu + (N as u32 + 1) * cv) as usize;
                    if slot_stamp[slot] == stamp {
                        return slot_index[slot];
                    }
                    let i = mesh.vertices.len() as u32;
                    let mut pos = [0.0f32; 3];
                    pos[na] = plane as f32;
                    pos[ua] = cu as f32;
                    pos[va] = cv as f32;
                    let sway = if swaying {
                        sway_height(world, palette, origin, pos, face, &mut roots)
                    } else {
                        0
                    };
                    mesh.vertices.push(SurfaceVertex { pos, normal: face as u32, sway });
                    slot_stamp[slot] = stamp;
                    slot_index[slot] = i;
                    i
                };
            for iv in 0..N {
                while rows[iv] != 0 {
                    let m = rows[iv];
                    let iu = m.trailing_zeros();
                    let w = (!(m >> iu)).trailing_zeros();
                    let run = (u32::MAX >> (32 - w)) << iu;
                    rows[iv] = m & !run;
                    let mut h = 1;
                    while iv + h < N && rows[iv + h] & run == run {
                        rows[iv + h] &= !run;
                        h += 1;
                    }
                    let (u0, v0, u1, v1) = (iu, iv as u32, iu + w, (iv + h) as u32);
                    let a = corner(&mut mesh, u0, v0);
                    let b = corner(&mut mesh, u1, v0);
                    let c = corner(&mut mesh, u1, v1);
                    let d = corner(&mut mesh, u0, v1);
                    mesh.indices.extend_from_slice(&[a, b, c, a, c, d]);
                }
            }
            }
        }
    }
    mesh
}

/// Re-lays exposed faces of one direction as `planes[layer][v]` = bits over `u`,
/// matching the `(normal, u, v)` axes of [`FACES`].
fn load_planes(face: usize, dir: &[u32], planes: &mut [[u32; 32]; 32], block: &mut [u32; 32]) {
    const N: usize = 32;
    let at = |y: usize, z: usize| dir[y * N + z];
    match face {
        // +X: layer x, rows z, bits y. -Z: layer z, rows x, bits y.
        0 | 5 => {
            for z in 0..N {
                let mut or = 0;
                for (y, b) in block.iter_mut().enumerate() {
                    *b = at(y, z);
                    or |= *b;
                }
                if or == 0 {
                    if face == 5 {
                        planes[z] = [0; N];
                    } else {
                        for plane in planes.iter_mut() {
                            plane[z] = 0;
                        }
                    }
                    continue;
                }
                transpose32(block);
                if face == 5 {
                    planes[z] = *block;
                } else {
                    for (x, plane) in planes.iter_mut().enumerate() {
                        plane[z] = block[x];
                    }
                }
            }
        }
        // -X: layer x, rows y, bits z. +Y: layer y, rows x, bits z.
        1 | 2 => {
            for y in 0..N {
                block.copy_from_slice(&dir[y * N..y * N + N]);
                if block.iter().all(|&b| b == 0) {
                    if face == 2 {
                        planes[y] = [0; N];
                    } else {
                        for plane in planes.iter_mut() {
                            plane[y] = 0;
                        }
                    }
                    continue;
                }
                transpose32(block);
                if face == 2 {
                    planes[y] = *block;
                } else {
                    for (x, plane) in planes.iter_mut().enumerate() {
                        plane[y] = block[x];
                    }
                }
            }
        }
        // -Y: layer y, rows z, bits x.
        3 => {
            for (y, plane) in planes.iter_mut().enumerate() {
                plane.copy_from_slice(&dir[y * N..y * N + N]);
            }
        }
        // +Z: layer z, rows y, bits x.
        _ => {
            for (z, plane) in planes.iter_mut().enumerate() {
                for (y, row) in plane.iter_mut().enumerate() {
                    *row = at(y, z);
                }
            }
        }
    }
}

/// A voxel the wind may bend: marked outright, or a lone blade of a type that
/// only sways while nothing solid stands beside it.
fn voxel_sways(world: &World, palette: &Palette, p: IVec3) -> bool {
    let v = world.get(p);
    if v == EMPTY {
        return false;
    }
    if palette.sways(v) {
        return true;
    }
    if !palette.sways_if_thin(v) {
        return false;
    }
    !world.is_solid(p + IVec3::X)
        && !world.is_solid(p - IVec3::X)
        && !world.is_solid(p + IVec3::Z)
        && !world.is_solid(p - IVec3::Z)
}

/// How far `pos` (chunk-local) sits above the plant's root. 0 when the corner
/// also touches something rigid, so a leaf stays pinned to its branch and a
/// stalk stays planted in the ground.
fn sway_height(
    world: &World,
    palette: &Palette,
    origin: IVec3,
    pos: [f32; 3],
    face: usize,
    roots: &mut PlantRoots,
) -> u32 {
    let (normal, u, v) = FACES[face];
    let axis = |d: IVec3| d.abs().to_array().iter().position(|&c| c == 1).unwrap();
    let (na, ua, va) = (axis(normal), axis(u), axis(v));
    let plane = pos[na] as i32;
    let solid_n = if normal[na] > 0 { plane - 1 } else { plane };
    let cu = pos[ua] as i32;
    let cv = pos[va] as i32;
    let vert_y = origin.y + pos[1] as i32;
    let mut best = 0i32;
    let mut found = false;
    for dv in 0..2 {
        for du in 0..2 {
            let mut local = IVec3::ZERO;
            local[na] = solid_n;
            local[ua] = cu - du;
            local[va] = cv - dv;
            let p = origin + local;
            if !world.is_solid(p) {
                continue;
            }
            if !voxel_sways(world, palette, p) {
                return 0;
            }
            found = true;
            best = best.max(vert_y - roots.root_y(world, palette, p));
        }
    }
    if !found || best <= 0 { 0 } else { best as u32 }
}

/// Root height of every swaying voxel touched while meshing one chunk.
///
/// The first corner of a connected mass (a wheat plant, a leaf crown) walks
/// that mass once and stores the lowest voxel for every member. Later corners
/// read the map. A fresh search per leaf, with its own map, stalls the frame
/// that streams a birch or pine crown in.
struct PlantRoots {
    root_of: std::collections::HashMap<IVec3, i32>,
    queue: std::collections::VecDeque<IVec3>,
    members: Vec<IVec3>,
}

impl PlantRoots {
    fn new() -> Self {
        Self {
            root_of: std::collections::HashMap::new(),
            queue: std::collections::VecDeque::new(),
            members: Vec::new(),
        }
    }

    /// Lowest voxel of the connected swaying mass that holds `start`. A flag
    /// leaf is connected to its stalk, so the leaf bends from the soil the
    /// stalk stands in, not from the leaf's own tip.
    fn root_y(&mut self, world: &World, palette: &Palette, start: IVec3) -> i32 {
        if let Some(&y) = self.root_of.get(&start) {
            return y;
        }
        self.queue.clear();
        self.members.clear();
        self.queue.push_back(start);
        // Claim `start` before walking so a neighbour cannot enqueue it again.
        // The real height replaces this once the whole mass is known.
        self.root_of.insert(start, i32::MAX);
        let mut best = start.y;
        while let Some(p) = self.queue.pop_front() {
            best = best.min(p.y);
            self.members.push(p);
            for step in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                let n = p + step;
                if self.root_of.contains_key(&n) || !voxel_sways(world, palette, n) {
                    continue;
                }
                self.root_of.insert(n, i32::MAX);
                self.queue.push_back(n);
            }
        }
        for &m in &self.members {
            self.root_of.insert(m, best);
        }
        best
    }
}

/// Bit `i` set when voxel `i` of a 32-voxel row is not empty.
#[cfg(test)]
fn row_bits(row: &[Voxel]) -> u32 {
    let row: &[Voxel; 32] = row.try_into().unwrap();
    let mut bits = 0u32;
    for k in 0..4 {
        let w = u64::from_le_bytes(row[k * 8..k * 8 + 8].try_into().unwrap());
        // Fold each byte onto its lowest bit, then gather the eight bits into the top byte.
        let mut t = w | (w >> 4);
        t |= t >> 2;
        t |= t >> 1;
        t &= 0x0101_0101_0101_0101;
        bits |= ((t.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u32) << (8 * k);
    }
    bits
}

/// Transposes a 32x32 bit matrix in place: bit `c` of row `r` moves to bit `r` of row `c`.
#[inline]
fn transpose32(a: &mut [u32; 32]) {
    let mut j = 16;
    let mut m: u32 = 0x0000_FFFF;
    while j != 0 {
        let mut k = 0;
        while k < 32 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// Occupancy greedy mesh of the box `[min, min + size)`. `solid` is also asked about
/// the one-voxel border, so faces on the box edge are hidden when a neighbour fills them.
pub fn mesh_surface(solid_at: impl Fn(IVec3) -> bool, min: IVec3, size: IVec3) -> SurfaceMesh {
    let pad = size + 2;
    let index = |p: IVec3| ((p.x + 1) + pad.x * ((p.z + 1) + pad.z * (p.y + 1))) as usize;
    let mut solid = vec![false; (pad.x * pad.y * pad.z) as usize];
    let mut any = false;
    for y in -1..=size.y {
        for z in -1..=size.z {
            for x in -1..=size.x {
                let p = IVec3::new(x, y, z);
                let on = solid_at(min + p);
                solid[index(p)] = on;
                any |= on;
            }
        }
    }
    let mut mesh = SurfaceMesh::default();
    if !any {
        return mesh;
    }
    let dx = 1usize;
    let dz = pad.x as usize;
    let dy = (pad.x * pad.z) as usize;
    let mut rendered_voxels = 0usize;
    for y in 1..=size.y as usize {
        let y_off = y * dy;
        for z in 1..=size.z as usize {
            let row = y_off + z * dz;
            for x in 1..=size.x as usize {
                let i = row + x;
                if solid[i]
                    && (!solid[i - dx]
                        || !solid[i + dx]
                        || !solid[i - dz]
                        || !solid[i + dz]
                        || !solid[i - dy]
                        || !solid[i + dy])
                {
                    rendered_voxels += 1;
                }
            }
        }
    }
    if rendered_voxels == 0 {
        return mesh;
    }
    mesh.rendered_voxels = rendered_voxels;
    let at = |p: IVec3| solid[index(p)];

    for (face, (normal, u, v)) in FACES.into_iter().enumerate() {
        let axis = |d: IVec3| d.abs().to_array().iter().position(|&c| c == 1).unwrap();
        let (na, ua, va) = (axis(normal), axis(u), axis(v));
        let (nu, nv) = (size[ua], size[va]);
        let mut mask = vec![false; (nu * nv) as usize];
        mesh.face_start[face] = mesh.indices.len() as u32;
        for layer in 0..size[na] {
            for iv in 0..nv {
                for iu in 0..nu {
                    let mut p = IVec3::ZERO;
                    p[na] = layer;
                    p[ua] = iu;
                    p[va] = iv;
                    mask[(iu + nu * iv) as usize] = at(p) && !at(p + normal);
                }
            }
            for iv in 0..nv {
                let mut iu = 0;
                while iu < nu {
                    if !mask[(iu + nu * iv) as usize] {
                        iu += 1;
                        continue;
                    }
                    let mut w = 1;
                    while iu + w < nu && mask[(iu + w + nu * iv) as usize] {
                        w += 1;
                    }
                    let mut h = 1;
                    while iv + h < nv && (0..w).all(|k| mask[(iu + k + nu * (iv + h)) as usize]) {
                        h += 1;
                    }
                    for dv in 0..h {
                        for du in 0..w {
                            mask[(iu + du + nu * (iv + dv)) as usize] = false;
                        }
                    }
                    let mut p = IVec3::ZERO;
                    p[na] = layer;
                    p[ua] = iu;
                    p[va] = iv;
                    let mut extent = IVec3::ONE;
                    extent[ua] = w;
                    extent[va] = h;
                    push_surface_quad(&mut mesh, p, extent, face as u32, (normal, u, v));
                    iu += w;
                }
            }
        }
    }
    weld_surface(&mut mesh);
    mesh
}

fn push_surface_quad(
    mesh: &mut SurfaceMesh,
    p: IVec3,
    extent: IVec3,
    face: u32,
    (normal, u, v): (IVec3, IVec3, IVec3),
) {
    let base = p + normal.max(IVec3::ZERO);
    let first = mesh.vertices.len() as u32;
    for (cu, cv) in CORNERS {
        mesh.vertices.push(SurfaceVertex {
            pos: (base + u * extent * cu + v * extent * cv).as_vec3().to_array(),
            normal: face,
            sway: 0,
        });
    }
    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
}

/// One vertex per distinct corner of a face. Quads on the same plane share edges.
fn weld_surface(mesh: &mut SurfaceMesh) {
    if mesh.vertices.len() < 8 {
        return;
    }
    let mut map: std::collections::HashMap<(u32, u32, u32, u32), u32> =
        std::collections::HashMap::with_capacity(mesh.vertices.len());
    let mut verts = Vec::with_capacity(mesh.vertices.len() / 2);
    for index in &mut mesh.indices {
        let v = mesh.vertices[*index as usize];
        let key = (v.pos[0].to_bits(), v.pos[1].to_bits(), v.pos[2].to_bits(), v.normal);
        let new = if let Some(&i) = map.get(&key) {
            i
        } else {
            let i = verts.len() as u32;
            map.insert(key, i);
            verts.push(v);
            i
        };
        *index = new;
    }
    mesh.vertices = verts;
}

/// Meshes one world chunk. Positions are relative to the chunk's corner.
pub fn mesh_chunk(world: &World, chunk: IVec3, palette: &Palette) -> Mesh {
    if world.chunk_is_empty(chunk) {
        return Mesh::default();
    }
    mesh_region(|p| world.get(p), chunk * CHUNK, IVec3::splat(CHUNK), palette)
}

/// Meshes a whole model grid. Positions are in grid coordinates.
pub fn mesh_grid(grid: &VoxelGrid, palette: &Palette) -> Mesh {
    mesh_region(|p| grid.get(p), IVec3::ZERO, grid.size, palette)
}

/// Adds an axis-aligned cube with the given edge length, e.g. one piece of debris.
pub fn append_box(mesh: &mut Mesh, centre: Vec3, edge: f32, color: [f32; 3]) {
    let half = edge * 0.5;
    for (normal, u, v) in FACES {
        let (n, u, v) = (normal.as_vec3(), u.as_vec3(), v.as_vec3());
        let first = mesh.vertices.len() as u32;
        for (cu, cv) in CORNERS {
            let corner = n + u * (cu * 2 - 1) as f32 + v * (cv * 2 - 1) as f32;
            mesh.vertices.push(Vertex {
                pos: (centre + corner * half).to_array(),
                normal: n.to_array(),
                color,
            });
        }
        mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    mesh.rendered_voxels += 1;
}

/// Adds a copy of `src` moved by `matrix` (rotation, uniform scale and translation).
pub fn append_transformed(dst: &mut Mesh, src: &Mesh, matrix: Mat4) {
    let first = dst.vertices.len() as u32;
    dst.vertices.extend(src.vertices.iter().map(|v| Vertex {
        pos: matrix.transform_point3(Vec3::from(v.pos)).to_array(),
        normal: matrix.transform_vector3(Vec3::from(v.normal)).normalize_or_zero().to_array(),
        color: v.color,
    }));
    dst.indices.extend(src.indices.iter().map(|i| first + i));
    dst.rendered_voxels += src.rendered_voxels;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::World;

    fn v(x: i32, y: i32, z: i32) -> IVec3 {
        IVec3::new(x, y, z)
    }

    fn grid_with(voxels: &[IVec3]) -> VoxelGrid {
        let mut g = VoxelGrid::new(v(4, 4, 4));
        for &p in voxels {
            g.set(p, 1);
        }
        g
    }

    #[test]
    fn single_voxel_has_six_faces() {
        let m = mesh_grid(&grid_with(&[v(1, 1, 1)]), &Palette::new());
        assert_eq!(m.vertices.len(), 24);
        assert_eq!(m.indices.len(), 36);
    }

    #[test]
    fn empty_region_is_empty() {
        let m = mesh_grid(&grid_with(&[]), &Palette::new());
        assert!(m.vertices.is_empty() && m.indices.is_empty());
    }

    #[test]
    fn adjacent_voxels_hide_shared_face() {
        let m = mesh_grid(&grid_with(&[v(1, 1, 1), v(2, 1, 1)]), &Palette::new());
        assert_eq!(area(&m), 10.0);
    }

    /// Total surface area of a mesh.
    fn area(m: &Mesh) -> f32 {
        m.indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    fn slab(colour_of: impl Fn(i32) -> Voxel) -> VoxelGrid {
        let mut g = VoxelGrid::new(v(8, 1, 8));
        for z in 0..8 {
            for x in 0..8 {
                g.set(v(x, 0, z), colour_of(x));
            }
        }
        g
    }

    #[test]
    fn flat_same_coloured_faces_merge_into_one_quad() {
        let m = mesh_grid(&slab(|_| 1), &Palette::new());
        // top, bottom and four sides: six rectangles
        assert_eq!(m.vertices.len(), 6 * 4);
        assert_eq!(area(&m), 64.0 * 2.0 + 8.0 * 4.0);
    }

    fn surface_area(m: &SurfaceMesh) -> f32 {
        let normals = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z];
        m.indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
                let n = normals[m.vertices[t[0] as usize].normal as usize];
                let area = (b - a).cross(c - a).length() * 0.5;
                assert!((b - a).cross(c - a).normalize().dot(n) > 0.99, "face must point outward");
                area
            })
            .sum()
    }

    #[test]
    fn surface_mesh_merges_across_colours_without_dropping_faces() {
        let mut g = VoxelGrid::new(v(8, 1, 8));
        for z in 0..8 {
            for x in 0..8 {
                g.set(v(x, 0, z), if x < 4 { 1 } else { 2 });
            }
        }
        let coloured = mesh_grid(&g, &Palette::new());
        let surface = mesh_surface(|p| g.get(p) != EMPTY, IVec3::ZERO, g.size);
        // One rectangle per side of the slab, instead of a split along the colour change.
        assert_eq!(surface.indices.len(), 6 * 6);
        assert!(coloured.indices.len() > surface.indices.len());
        assert_eq!(surface_area(&surface), area(&coloured));
    }

    #[test]
    fn surface_mesh_groups_triangles_by_face_direction() {
        let grid = grid_with(&[v(0, 0, 0), v(1, 0, 0), v(1, 1, 0), v(3, 2, 1)]);
        let m = mesh_surface(|p| grid.get(p) != EMPTY, IVec3::ZERO, grid.size);
        for face in 0..6 {
            let end = if face == 5 { m.indices.len() } else { m.face_start[face + 1] as usize };
            let range = &m.indices[m.face_start[face] as usize..end];
            assert!(!range.is_empty());
            assert!(range.iter().all(|&i| m.vertices[i as usize].normal == face as u32));
        }
    }

    #[test]
    fn surface_mesh_covers_a_bumpy_shape() {
        let mut g = VoxelGrid::new(v(6, 6, 6));
        let mut faces = 0.0;
        for x in 0..6 {
            for y in 0..=x {
                for z in 0..6 {
                    g.set(v(x, y, z), if (x + z) % 2 == 0 { 1 } else { 2 });
                }
            }
        }
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    let p = v(x, y, z);
                    if g.get(p) != EMPTY {
                        for n in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                            faces += (g.get(p + n) == EMPTY) as i32 as f32;
                        }
                    }
                }
            }
        }
        let m = mesh_surface(|p| g.get(p) != EMPTY, IVec3::ZERO, g.size);
        assert_eq!(surface_area(&m), faces);
        assert!(m.indices.len() as f32 / 6.0 < faces, "rectangles should merge");
    }

    #[test]
    fn different_colours_do_not_merge() {
        let m = mesh_grid(&slab(|x| if x < 4 { 1 } else { 2 }), &Palette::new());
        let top = m.vertices.iter().filter(|vx| vx.normal == [0.0, 1.0, 0.0]).count();
        assert_eq!(top, 2 * 4);
        assert_eq!(area(&m), 64.0 * 2.0 + 8.0 * 4.0);
    }

    #[test]
    fn merging_keeps_every_face_covered_on_a_bumpy_shape() {
        // a staircase: plenty of darkened corners next to plain faces
        let mut g = VoxelGrid::new(v(6, 6, 6));
        let mut faces = 0.0;
        for x in 0..6 {
            for y in 0..=x {
                for z in 0..6 {
                    g.set(v(x, y, z), 1);
                }
            }
        }
        for x in 0..6 {
            for y in 0..6 {
                for z in 0..6 {
                    let p = v(x, y, z);
                    if g.get(p) != EMPTY {
                        for n in [IVec3::X, IVec3::NEG_X, IVec3::Y, IVec3::NEG_Y, IVec3::Z, IVec3::NEG_Z] {
                            faces += (g.get(p + n) == EMPTY) as i32 as f32;
                        }
                    }
                }
            }
        }
        let m = mesh_grid(&g, &Palette::new());
        assert_eq!(area(&m), faces);
        assert!((m.vertices.len() as f32) < faces * 4.0, "nothing was merged");
        for t in m.indices.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
            let n = Vec3::from(m.vertices[t[0] as usize].normal);
            assert!((b - a).cross(c - a).normalize().dot(n) > 0.99);
        }
    }

    #[test]
    fn chunk_border_face_hidden_by_neighbour_chunk() {
        let mut w = World::new(v(2, 1, 1));
        w.set(v(31, 0, 0), 1);
        w.set(v(32, 0, 0), 1);
        let m = mesh_chunk(&w, v(0, 0, 0), &Palette::new());
        assert_eq!(m.vertices.len(), 5 * 4);
        // second chunk's mesh is positioned relative to its own corner
        let m1 = mesh_chunk(&w, v(1, 0, 0), &Palette::new());
        assert!(m1.vertices.iter().all(|vx| vx.pos[0] <= 1.0));
    }

    #[test]
    fn faces_wind_outward() {
        let m = mesh_grid(&grid_with(&[v(1, 1, 1)]), &Palette::new());
        for t in m.indices.chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
            let n = Vec3::from(m.vertices[t[0] as usize].normal);
            assert!((b - a).cross(c - a).normalize().dot(n) > 0.99);
        }
    }

    fn top_face_brightness(m: &Mesh) -> (Vec<f32>, Vec<f32>) {
        let top: Vec<&Vertex> = m
            .vertices
            .iter()
            .filter(|vx| vx.normal == [0.0, 1.0, 0.0] && vx.pos[1] == 1.0)
            .collect();
        assert_eq!(top.len(), 4);
        let pick = |x: f32| top.iter().filter(|vx| vx.pos[0] == x).map(|vx| vx.color[0]).collect();
        (pick(0.0), pick(1.0))
    }

    #[test]
    fn corner_is_darkened() {
        let m = mesh_grid(&grid_with(&[v(0, 0, 0), v(1, 1, 0)]), &Palette::new());
        let (x0, x1) = top_face_brightness(&m);
        assert!(x1.iter().all(|&b| x0.iter().all(|&a| b < a)));

        let m = mesh_grid(&grid_with(&[v(0, 0, 0)]), &Palette::new());
        let (x0, x1) = top_face_brightness(&m);
        assert!(x0.iter().chain(&x1).all(|&b| b == x0[0]));
    }

    #[test]
    fn colour_comes_from_palette() {
        let mut p = Palette::new();
        p.set(1, [255, 0, 0], 1);
        let m = mesh_grid(&grid_with(&[v(1, 1, 1)]), &p);
        assert!(m.vertices.iter().all(|vx| vx.color[0] > vx.color[1]));
    }

    #[test]
    fn append_box_is_a_closed_outward_cube() {
        let mut m = Mesh::default();
        append_box(&mut m, Vec3::new(1.0, 2.0, 3.0), 0.5, [0.2, 0.4, 0.6]);
        append_box(&mut m, Vec3::ZERO, 0.5, [1.0; 3]);
        assert_eq!((m.vertices.len(), m.indices.len()), (48, 72));
        assert!(m.indices[36..].iter().all(|&i| i >= 24));
        for t in m.indices[..36].chunks(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
            let n = Vec3::from(m.vertices[t[0] as usize].normal);
            assert!((b - a).cross(c - a).normalize().dot(n) > 0.99);
            // faces point away from the centre
            assert!((a - Vec3::new(1.0, 2.0, 3.0)).dot(n) > 0.0);
        }
        assert!(m.vertices[..24].iter().all(|v| (Vec3::from(v.pos) - Vec3::new(1.0, 2.0, 3.0)).abs().max_element() == 0.25));
    }

    /// Small deterministic generator for the randomised tests.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn chance(&mut self, p: f64) -> bool {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn transpose32_moves_every_bit() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut a = [0u32; 32];
        for r in &mut a {
            *r = rng.next() as u32;
        }
        let mut t = a;
        transpose32(&mut t);
        for r in 0..32 {
            for c in 0..32 {
                assert_eq!((a[r] >> c) & 1, (t[c] >> r) & 1);
            }
        }
    }

    #[test]
    fn row_bits_flags_non_empty_bytes() {
        let mut rng = Rng(12345);
        for _ in 0..200 {
            let mut row = [0u8; 32];
            let mut want = 0u32;
            for (i, b) in row.iter_mut().enumerate() {
                if rng.chance(0.5) {
                    *b = 1 + rng.below(255) as u8;
                    want |= 1 << i;
                }
            }
            assert_eq!(row_bits(&row), want);
        }
    }

    /// The (voxel, face direction) cells a surface mesh covers; panics on overlaps,
    /// inward winding or triangles that do not pair into axis-aligned rectangles.
    fn covered_faces(m: &SurfaceMesh) -> std::collections::HashSet<(IVec3, usize)> {
        let mut cells = std::collections::HashSet::new();
        assert_eq!(m.indices.len() % 6, 0);
        for (q, quad) in m.indices.chunks(6).enumerate() {
            let face = m.vertices[quad[0] as usize].normal as usize;
            // face_start grouping: this quad lies in its direction's range
            let start = q as u32 * 6;
            assert!(start >= m.face_start[face]);
            assert!(face == 5 || start < m.face_start[face + 1]);
            let pts: Vec<IVec3> = quad
                .iter()
                .map(|&i| {
                    let vx = m.vertices[i as usize];
                    assert_eq!(vx.normal as usize, face);
                    Vec3::from(vx.pos).as_ivec3()
                })
                .collect();
            let (normal, _, _) = FACES[face];
            for t in quad.chunks(3) {
                let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(m.vertices[t[i] as usize].pos));
                assert!((b - a).cross(c - a).normalize().dot(normal.as_vec3()) > 0.99, "inward face");
            }
            let lo = pts.iter().fold(IVec3::MAX, |a, &p| a.min(p));
            let hi = pts.iter().fold(IVec3::MIN, |a, &p| a.max(p));
            let na = normal.abs().to_array().iter().position(|&c| c == 1).unwrap();
            assert_eq!(lo[na], hi[na], "quad must be flat");
            // the two triangles must be the rectangle's two halves
            assert_eq!(quad[0], quad[3]);
            assert_eq!(quad[2], quad[4]);
            let mut span = hi - lo;
            span[na] = 1;
            let mut base = lo;
            if normal[na] > 0 {
                base[na] -= 1;
            }
            for dy in 0..span.y {
                for dz in 0..span.z {
                    for dx in 0..span.x {
                        let cell = (base + IVec3::new(dx, dy, dz), face);
                        assert!(cells.insert(cell), "face {cell:?} covered twice");
                    }
                }
            }
        }
        cells
    }

    /// Exposed faces of a chunk, counted voxel by voxel, and the number of exposed voxels.
    fn brute_faces(w: &World, chunk: IVec3) -> (std::collections::HashSet<(IVec3, usize)>, usize) {
        let mut set = std::collections::HashSet::new();
        let mut rendered = 0;
        for y in 0..CHUNK {
            for z in 0..CHUNK {
                for x in 0..CHUNK {
                    let p = v(x, y, z);
                    if !w.is_solid(chunk * CHUNK + p) {
                        continue;
                    }
                    let mut exposed = false;
                    for (f, (n, _, _)) in FACES.into_iter().enumerate() {
                        if !w.is_solid(chunk * CHUNK + p + n) {
                            set.insert((p, f));
                            exposed = true;
                        }
                    }
                    rendered += exposed as usize;
                }
            }
        }
        (set, rendered)
    }

    /// Fills chunk `c` of `w` with a pattern picked by `kind`.
    fn fill_chunk(w: &mut World, c: IVec3, kind: u64, rng: &mut Rng) {
        let o = c * CHUNK;
        let put = |w: &mut World, p: IVec3| {
            w.set(o + p, 1 + (p.x + p.y + p.z).rem_euclid(5) as u8);
        };
        match kind {
            0 => {} // left empty
            1 | 2 => {
                let p = if kind == 1 { 0.5 } else { 0.04 };
                for y in 0..CHUNK {
                    for z in 0..CHUNK {
                        for x in 0..CHUNK {
                            if rng.chance(p) {
                                put(w, v(x, y, z));
                            }
                        }
                    }
                }
            }
            3 => {
                // vertical strands of random height, like wheat
                for z in 0..CHUNK {
                    for x in 0..CHUNK {
                        if rng.chance(0.3) {
                            let h = rng.below(CHUNK as u64 + 1) as i32;
                            let y0 = rng.below(4) as i32;
                            for y in y0..h {
                                put(w, v(x, y, z));
                            }
                        }
                    }
                }
            }
            4 => {
                for y in 0..CHUNK {
                    for z in 0..CHUNK {
                        for x in 0..CHUNK {
                            put(w, v(x, y, z));
                        }
                    }
                }
            }
            5 => {
                for y in 0..CHUNK {
                    for z in 0..CHUNK {
                        for x in 0..CHUNK {
                            if (x + y + z) % 2 == 0 {
                                put(w, v(x, y, z));
                            }
                        }
                    }
                }
            }
            _ => {
                // rolling terrain with overhang-free height field and a few holes
                let (a, b) = (rng.below(7) as f32 + 3.0, rng.below(7) as f32 + 3.0);
                for z in 0..CHUNK {
                    for x in 0..CHUNK {
                        let h = 16.0 + 8.0 * ((x as f32 / a).sin() + (z as f32 / b).cos());
                        for y in 0..(h as i32).clamp(0, CHUNK) {
                            if !rng.chance(0.01) {
                                put(w, v(x, y, z));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_chunk_mesh_matches_reference_on_random_chunks() {
        let mut rng = Rng(0xDEAD_BEEF_1234_5678);
        // Every pattern as the centre chunk, with populated and empty neighbours;
        // all chunks of the small world are meshed, so world edges are covered too.
        for round in 0..14u64 {
            let size = v(3, 3, 3);
            let mut w = World::new(size);
            for y in 0..size.y {
                for z in 0..size.z {
                    for x in 0..size.x {
                        let c = v(x, y, z);
                        let kind = if c == IVec3::ONE {
                            round % 7
                        } else if round < 7 {
                            0
                        } else {
                            rng.below(7)
                        };
                        fill_chunk(&mut w, c, kind, &mut rng);
                    }
                }
            }
            for y in 0..size.y {
                for z in 0..size.z {
                    for x in 0..size.x {
                        let c = v(x, y, z);
                        let fast = mesh_chunk_surface(&w, c, &Palette::new());
                        let reference = if w.chunk_is_empty(c) {
                            SurfaceMesh::default()
                        } else {
                            mesh_surface(|p| w.is_solid(p), c * CHUNK, IVec3::splat(CHUNK))
                        };
                        let (want, rendered) = brute_faces(&w, c);
                        let got = covered_faces(&fast);
                        assert_eq!(got, want, "round {round} chunk {c}: covered faces differ");
                        assert_eq!(covered_faces(&reference), want);
                        assert_eq!(fast.rendered_voxels, rendered, "round {round} chunk {c}");
                        assert_eq!(fast.rendered_voxels, reference.rendered_voxels);
                        assert!(fast.indices.len() <= reference.indices.len());
                        // In fact the fast path reproduces the reference exactly.
                        assert_eq!(fast.indices, reference.indices);
                        assert_eq!(fast.face_start, reference.face_start);
                        assert_eq!(fast.vertices.len(), reference.vertices.len());
                        for (a, b) in fast.vertices.iter().zip(&reference.vertices) {
                            assert_eq!((a.pos, a.normal), (b.pos, b.normal));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_chunk_mesh_hides_faces_against_neighbour_chunks() {
        let mut w = World::new(v(2, 2, 2));
        w.set(v(31, 31, 31), 1);
        for n in [v(32, 31, 31), v(31, 32, 31), v(31, 31, 32)] {
            w.set(n, 1);
        }
        let m = mesh_chunk_surface(&w, IVec3::ZERO, &Palette::new());
        // only the three inner faces remain
        assert_eq!(m.indices.len(), 3 * 6);
        assert_eq!(m.rendered_voxels, 1);
        let faces: Vec<u32> = m.vertices.iter().map(|vx| vx.normal).collect();
        assert!(faces.iter().all(|&f| f % 2 == 1));
    }

    /// Builds a world like micro_yard's: rolling terrain plus a dense field of thin strands.
    fn timing_world() -> World {
        let size = v(8, 3, 8);
        let mut w = World::new(size);
        let mut rng = Rng(42);
        let ext = size * CHUNK;
        for z in 0..ext.z {
            for x in 0..ext.x {
                let (fx, fz) = (x as f32, z as f32);
                let h = (20.0 + 6.0 * (fx / 23.0).sin() + 5.0 * (fz / 17.0).cos() + 2.0 * ((fx + fz) / 7.0).sin()) as i32;
                for y in 0..h {
                    w.set(v(x, y, z), 1);
                }
                // wheat in the middle of the map: one-voxel strands with gaps between
                if x > ext.x / 4 && x < ext.x * 3 / 4 && z > ext.z / 4 && rng.chance(0.45) {
                    let top = h + 8 + rng.below(8) as i32;
                    for y in h..top {
                        w.set(v(x, y, z), 2);
                    }
                }
            }
        }
        w
    }

    #[test]
    #[ignore]
    fn chunk_mesh_timing() {
        let w = timing_world();
        let s = w.size_chunks();
        let mut chunks = Vec::new();
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    if !w.chunk_is_empty(v(x, y, z)) {
                        chunks.push(v(x, y, z));
                    }
                }
            }
        }
        let time = |f: &dyn Fn(IVec3) -> SurfaceMesh| {
            let mut best = f64::MAX;
            let mut tris = 0;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                tris = 0;
                for &c in &chunks {
                    tris += f(c).indices.len() / 3;
                }
                best = best.min(t.elapsed().as_secs_f64() * 1000.0);
            }
            (best / chunks.len() as f64, tris)
        };
        let reference = |c: IVec3| mesh_surface(|p| w.is_solid(p), c * CHUNK, IVec3::splat(CHUNK));
        let (ref_ms, ref_tris) = time(&reference);
        let (fast_ms, fast_tris) = time(&|c| mesh_chunk_surface(&w, c, &Palette::new()));
        println!(
            "{} chunks: reference {ref_ms:.3} ms/chunk ({ref_tris} tris), fast {fast_ms:.3} ms/chunk ({fast_tris} tris), {:.1}x",
            chunks.len(),
            ref_ms / fast_ms
        );
        assert_eq!(ref_tris, fast_tris);
    }

    #[test]
    fn append_transformed_moves_positions_and_turns_normals() {
        let src = mesh_grid(&grid_with(&[v(0, 0, 0)]), &Palette::new());
        let mut dst = Mesh::default();
        append_box(&mut dst, Vec3::ZERO, 1.0, [1.0; 3]);
        let m = glam::Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0))
            * glam::Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)
            * glam::Mat4::from_scale(Vec3::splat(2.0));
        append_transformed(&mut dst, &src, m);
        assert_eq!(dst.vertices.len(), 48);
        assert!(dst.indices[36..].iter().all(|&i| i >= 24));
        for vx in &dst.vertices[24..] {
            assert!(vx.pos[0] >= 10.0 - 1e-4 && vx.pos[0] <= 12.0 + 1e-4);
            assert!((Vec3::from(vx.normal).length() - 1.0).abs() < 1e-4);
        }
        // the +X face now faces -Z (quarter turn to the left around Y)
        let turned = dst.vertices[24..].iter().filter(|vx| Vec3::from(vx.normal).distance(Vec3::NEG_Z) < 1e-4).count();
        assert_eq!(turned, 4);
    }

    #[test]
    fn plants_bend_from_their_root_and_leave_the_ground_and_trunk_still() {
        let mut world = World::new(v(1, 1, 1));
        let mut palette = Palette::new();
        palette.set_sway(2, true);
        palette.set_sway_if_thin(3, true);
        // A meadow of type 3, and one lone blade of the same type.
        for z in 0..6 {
            for x in 0..6 {
                world.set(v(x, 0, z), 3);
            }
        }
        for y in 1..=4 {
            world.set(v(1, y, 1), 3);
        }
        // A stalk of type 2, plus a flag leaf two voxels out from it.
        for y in 1..=6 {
            world.set(v(8, y, 8), 1);
            world.set(v(9, y, 8), 2);
        }
        world.set(v(10, 4, 8), 2);
        world.set(v(11, 4, 8), 2);
        // A wheat flag: it steps down as it leaves the stalk, toward +X, which
        // is the direction searched first. The tip still belongs to the stalk.
        for y in 1..=24 {
            world.set(v(20, y, 4), 2);
        }
        world.set(v(21, 16, 4), 2);
        world.set(v(21, 15, 4), 2);
        world.set(v(22, 15, 4), 2);
        world.set(v(22, 14, 4), 2);
        // A trunk voxel beside a leaf, sharing a plane.
        world.set(v(4, 2, 4), 1);
        world.set(v(4, 2, 5), 2);

        let mesh = mesh_chunk_surface(&world, IVec3::ZERO, &palette);
        let (want, _) = brute_faces(&world, IVec3::ZERO);
        assert_eq!(covered_faces(&mesh), want, "splitting plants must not drop or double a face");

        let sway_at = |x: i32, y: i32, z: i32| {
            mesh.vertices
                .iter()
                .filter(|vx| vx.pos == [x as f32, y as f32, z as f32])
                .map(|vx| vx.sway)
                .max()
                .unwrap_or(0)
        };
        // The meadow surface does not sway. The blade's tip does, its root does not.
        assert_eq!(sway_at(3, 1, 3), 0, "meadow");
        assert_eq!(sway_at(1, 1, 1), 0, "blade root");
        assert!(sway_at(1, 5, 1) >= 4, "blade tip {}", sway_at(1, 5, 1));
        // The flag leaf takes the stalk's root, so its tip is four above the ground line.
        assert!(sway_at(12, 5, 8) >= 4, "flag leaf {}", sway_at(12, 5, 8));
        // The drooping wheat tip bends with the stalk. Stopping on the tip would
        // leave this corner nearly still while the joint on the stalk whips.
        let joint = sway_at(21, 17, 4);
        let droop = sway_at(23, 16, 4);
        assert!(droop >= 12, "drooping tip {droop}");
        assert!(joint >= droop && joint - droop <= 4, "joint {joint} tip {droop}");
        // The trunk corner stays put; the leaf's free corner moves.
        assert_eq!(sway_at(4, 2, 4), 0, "trunk");
        assert!(sway_at(5, 3, 6) > 0, "leaf free corner");
    }

    #[test]
    fn a_connected_crown_shares_one_root() {
        let mut world = World::new(v(1, 1, 1));
        let mut palette = Palette::new();
        palette.set_sway(2, true);
        // One solid crown. Every leaf touches the next, which is the case that
        // used to repeat the root walk for every exposed voxel.
        for z in 8..24 {
            for y in 8..24 {
                for x in 8..24 {
                    world.set(v(x, y, z), 2);
                }
            }
        }
        let started = std::time::Instant::now();
        let mesh = mesh_chunk_surface(&world, IVec3::ZERO, &palette);
        let elapsed = started.elapsed();
        assert!(elapsed.as_millis() < 500, "crown mesh took {elapsed:?}");

        let sway_at = |x: i32, y: i32, z: i32| {
            mesh.vertices
                .iter()
                .filter(|vx| vx.pos == [x as f32, y as f32, z as f32])
                .map(|vx| vx.sway)
                .max()
                .unwrap_or(0)
        };
        // The top bends from the bottom of the mass. The base stays put.
        assert!(sway_at(24, 24, 24) >= 14, "crown top {}", sway_at(24, 24, 24));
        assert_eq!(sway_at(8, 8, 8), 0, "crown base");
    }
}
