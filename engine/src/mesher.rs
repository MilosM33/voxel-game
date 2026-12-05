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
}

#[derive(Clone, Default)]
pub struct SurfaceMesh {
    pub vertices: Vec<SurfaceVertex>,
    pub indices: Vec<u32>,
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
pub fn mesh_chunk_surface(world: &World, chunk: IVec3) -> SurfaceMesh {
    if world.chunk_is_empty(chunk) {
        return SurfaceMesh::default();
    }
    mesh_surface(|p| world.is_solid(p), chunk * CHUNK, IVec3::splat(CHUNK))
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
}
