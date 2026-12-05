//! Turns voxels into triangles: one quad per visible face, with the corners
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

#[derive(Default)]
pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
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
pub fn mesh_region(
    sample: impl Fn(IVec3) -> Voxel,
    min: IVec3,
    size: IVec3,
    palette: &Palette,
) -> Mesh {
    let mut mesh = Mesh::default();
    let solid = |p: IVec3| sample(p) != EMPTY;
    for y in 0..size.y {
        for z in 0..size.z {
            for x in 0..size.x {
                let local = IVec3::new(x, y, z);
                let p = min + local;
                let voxel = sample(p);
                if voxel == EMPTY {
                    continue;
                }
                let color = palette.color(voxel);
                for (normal, u, v) in FACES {
                    let outside = p + normal;
                    if solid(outside) {
                        continue;
                    }
                    let base = local + normal.max(IVec3::ZERO);
                    let first = mesh.vertices.len() as u32;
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
                        let b = BRIGHTNESS[levels[i]];
                        mesh.vertices.push(Vertex {
                            pos: (base + u * cu + v * cv).as_vec3().to_array(),
                            normal: normal.as_vec3().to_array(),
                            color: color.map(|c| c * b),
                        });
                    }
                    // Split the quad along the diagonal that keeps shading symmetric.
                    let order: [u32; 6] = if levels[0] + levels[2] > levels[1] + levels[3] {
                        [1, 2, 3, 1, 3, 0]
                    } else {
                        [0, 1, 2, 0, 2, 3]
                    };
                    mesh.indices.extend(order.map(|i| first + i));
                }
            }
        }
    }
    mesh
}

/// Meshes one world chunk. Positions are relative to the chunk's corner.
pub fn mesh_chunk(world: &World, chunk: IVec3, palette: &Palette) -> Mesh {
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
        assert_eq!(m.vertices.len(), 40);
    }

    #[test]
    fn chunk_border_face_hidden_by_neighbour_chunk() {
        let mut w = World::new(v(2, 1, 1));
        w.set(v(15, 0, 0), 1);
        w.set(v(16, 0, 0), 1);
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
