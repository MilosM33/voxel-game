//! Low-detail terrain for the distance.
//!
//! Past the radius where the renderer keeps full-detail chunk meshes and voxel bricks,
//! the world is drawn from *far tiles*: one mesh per cluster column, made from the
//! voxels averaged into cells of [`FAR_CELL`] cubes a side, and a second one of cells
//! twice that for the horizon. A tile costs a few thousand triangles and no brick
//! memory, so the whole map can stay on screen.

use glam::IVec3;

use crate::world::{Voxel, World, CHUNK, EMPTY};

/// Edge of one far cell in voxels.
pub(crate) const FAR_CELL: i32 = 4;
/// Far cells along one edge of a chunk.
const CELLS: i32 = CHUNK / FAR_CELL;
/// A cell with fewer solid voxels than this is left out: a stray cube does not
/// become a block four cubes wide.
const MIN_SOLID: u32 = 4;
/// Solid cells this close under open air get a wall on the tile's border even when
/// the next tile is solid there. Full-detail terrain beside a far tile can sit a few
/// voxels lower than the tile's rounded-up surface; the wall closes that step.
const SKIRT_CELLS: i32 = 2;

/// Face normal and the two edge directions, as in `mesher::FACES`.
const FACES: [(IVec3, IVec3, IVec3); 6] = [
    (IVec3::X, IVec3::Y, IVec3::Z),
    (IVec3::NEG_X, IVec3::Z, IVec3::Y),
    (IVec3::Y, IVec3::Z, IVec3::X),
    (IVec3::NEG_Y, IVec3::X, IVec3::Z),
    (IVec3::Z, IVec3::X, IVec3::Y),
    (IVec3::NEG_Z, IVec3::Y, IVec3::X),
];

/// One tile's surface at one level of detail, as the GPU draws it.
pub(crate) struct FarMesh {
    /// World-space corner, then the face index in bits 0..2 and the voxel type in bits 8..15.
    pub vertices: Vec<[u32; 4]>,
    pub indices: Vec<u32>,
    /// Triangles of face direction `f` are `face_start[f]..face_start[f + 1]`.
    pub face_start: [u32; 7],
    pub min: [u32; 3],
    pub max: [u32; 3],
}

/// What a far cell shows for a chunk's voxels: `EMPTY`, or the voxel type most common
/// among the topmost cubes of its columns, which is what is seen from above (a cell of
/// earth under one layer of grass is green, not brown).
fn cell_voxel(world: &World, chunk: IVec3, cx: i32, cy: i32, cz: i32) -> Voxel {
    let mut solid = 0u32;
    let (mut pick, mut votes) = (EMPTY, 0i32);
    // Topmost solid of each column in the cell. Later slices overwrite earlier ones.
    let mut tops = [EMPTY; (FAR_CELL * FAR_CELL) as usize];
    for y in cy * FAR_CELL..(cy + 1) * FAR_CELL {
        let Some(slice) = world.chunk_slice(chunk, y) else { continue };
        for z in cz * FAR_CELL..(cz + 1) * FAR_CELL {
            let row = &slice[(CHUNK * z) as usize..(CHUNK * z + CHUNK) as usize];
            for x in cx * FAR_CELL..(cx + 1) * FAR_CELL {
                let v = row[x as usize];
                if v == EMPTY {
                    continue;
                }
                solid += 1;
                tops[((x - cx * FAR_CELL) + FAR_CELL * (z - cz * FAR_CELL)) as usize] = v;
            }
        }
    }
    for top in tops {
        if top == EMPTY {
            continue;
        }
        // Majority vote over the column tops.
        if votes == 0 {
            (pick, votes) = (top, 1);
        } else if top == pick {
            votes += 1;
        } else {
            votes -= 1;
        }
    }
    if solid < MIN_SOLID { EMPTY } else { pick }
}

/// The far cells of one tile with a border of one cell all round.
struct Cells {
    /// Cells along x and z, and along y, without the border.
    n: i32,
    ny: i32,
    data: Vec<Voxel>,
}

impl Cells {
    fn at(&self, x: i32, y: i32, z: i32) -> Voxel {
        if y < 0 || y >= self.ny {
            return EMPTY;
        }
        self.data[((x + 1) + (self.n + 2) * ((z + 1) + (self.n + 2) * y)) as usize]
    }
}

/// Averages the chunks `tile_chunks` wide starting at chunk column `(x0, z0)`, plus
/// the one row of cells of the tiles next to it.
fn gather(world: &World, x0: i32, z0: i32, tile_chunks: i32) -> Cells {
    let size = world.size_chunks();
    let n = tile_chunks * CELLS;
    let ny = size.y * CELLS;
    let mut cells = Cells { n, ny, data: vec![EMPTY; ((n + 2) * (n + 2) * ny) as usize] };
    for dz in -1..=tile_chunks {
        for dx in -1..=tile_chunks {
            let border_x = dx < 0 || dx == tile_chunks;
            let border_z = dz < 0 || dz == tile_chunks;
            // Faces only look straight across an edge, so the corners are never read.
            if border_x && border_z {
                continue;
            }
            // A neighbouring tile gives only the row of cells that touches this one.
            let range = |d: i32| match d {
                -1 => CELLS - 1..CELLS,
                d if d == tile_chunks => 0..1,
                _ => 0..CELLS,
            };
            for y in 0..size.y {
                let chunk = IVec3::new(x0 + dx, y, z0 + dz);
                if world.chunk_is_empty(chunk) {
                    continue;
                }
                for cy in 0..CELLS {
                    for cz in range(dz) {
                        for cx in range(dx) {
                            let v = cell_voxel(world, chunk, cx, cy, cz);
                            if v != EMPTY {
                                let (x, yy, z) = (dx * CELLS + cx, y * CELLS + cy, dz * CELLS + cz);
                                cells.data[((x + 1) + (n + 2) * ((z + 1) + (n + 2) * yy)) as usize] = v;
                            }
                        }
                    }
                }
            }
        }
    }
    cells
}

/// The same tile in cells twice as large: a cell is solid when any of the eight it
/// covers is, and takes the type most common among the tops of its four columns.
fn coarsen(fine: &Cells) -> Cells {
    let (n, ny) = (fine.n / 2, fine.ny / 2);
    let mut cells = Cells { n, ny, data: vec![EMPTY; ((n + 2) * (n + 2) * ny) as usize] };
    // Fine cells under coarse cell `c` along x or z: the border cell is the one fine
    // border row.
    let span = |c: i32| match c {
        -1 => -1..0,
        c if c == n => fine.n..fine.n + 1,
        c => c * 2..c * 2 + 2,
    };
    for y in 0..ny {
        for z in -1..=n {
            for x in -1..=n {
                let (mut pick, mut votes) = (EMPTY, 0i32);
                for fz in span(z) {
                    for fx in span(x) {
                        let top = match fine.at(fx, y * 2 + 1, fz) {
                            EMPTY => fine.at(fx, y * 2, fz),
                            v => v,
                        };
                        if top == EMPTY {
                            continue;
                        }
                        if votes == 0 {
                            (pick, votes) = (top, 1);
                        } else if top == pick {
                            votes += 1;
                        } else {
                            votes -= 1;
                        }
                    }
                }
                cells.data[((x + 1) + (n + 2) * ((z + 1) + (n + 2) * y)) as usize] = pick;
            }
        }
    }
    cells
}

/// Builds the far meshes of the tile whose first chunk column is `(x0, z0)` and that
/// is `tile_chunks` chunks wide, in cells of [`FAR_CELL`] and of twice that; `None`
/// when nothing in it shows.
pub(crate) fn build_far_tile(world: &World, x0: i32, z0: i32, tile_chunks: i32) -> Option<[FarMesh; 2]> {
    let size = world.size_chunks();
    if (0..size.y).all(|y| {
        (0..tile_chunks).all(|dz| (0..tile_chunks).all(|dx| world.chunk_is_empty(IVec3::new(x0 + dx, y, z0 + dz))))
    }) {
        return None;
    }
    let cells = gather(world, x0, z0, tile_chunks);
    let origin = IVec3::new(x0, 0, z0) * CHUNK;
    let fine = mesh_cells(&cells, FAR_CELL, origin)?;
    let coarse = mesh_cells(&coarsen(&cells), FAR_CELL * 2, origin)?;
    Some([fine, coarse])
}

/// Meshes `cells`, each `cell` voxels a side, with the tile's corner at `origin`.
fn mesh_cells(cells: &Cells, cell: i32, origin: IVec3) -> Option<FarMesh> {
    let (n, ny) = (cells.n, cells.ny);
    let mut mesh = FarMesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        face_start: [0; 7],
        min: [u32::MAX; 3],
        max: [0; 3],
    };
    let dims = [n, ny, n];
    let axis = |d: IVec3| d.abs().to_array().iter().position(|&c| c == 1).unwrap();
    let mut mask: Vec<Voxel> = Vec::new();
    for (face, (normal, u, v)) in FACES.into_iter().enumerate() {
        mesh.face_start[face] = mesh.indices.len() as u32;
        let (na, ua, va) = (axis(normal), axis(u), axis(v));
        let (nu, nv) = (dims[ua], dims[va]);
        let positive = normal.max_element() > 0;
        mask.resize((nu * nv) as usize, EMPTY);
        for layer in 0..dims[na] {
            // The underside of the world is never seen.
            if na == 1 && !positive && layer == 0 {
                continue;
            }
            let mut any = false;
            for iv in 0..nv {
                for iu in 0..nu {
                    let mut c = [0i32; 3];
                    c[na] = layer;
                    c[ua] = iu;
                    c[va] = iv;
                    let here = cells.at(c[0], c[1], c[2]);
                    let mut shown = EMPTY;
                    if here != EMPTY {
                        let o = IVec3::from_array(c) + normal;
                        if cells.at(o.x, o.y, o.z) == EMPTY {
                            shown = here;
                        } else if na != 1 && (o[na] < 0 || o[na] >= n) {
                            let open_above = (1..=SKIRT_CELLS).any(|d| cells.at(c[0], c[1] + d, c[2]) == EMPTY);
                            if open_above {
                                shown = here;
                            }
                        }
                    }
                    mask[(iu + nu * iv) as usize] = shown;
                    any |= shown != EMPTY;
                }
            }
            if !any {
                continue;
            }
            let plane = layer + positive as i32;
            for iv in 0..nv {
                let mut iu = 0;
                while iu < nu {
                    let kind = mask[(iu + nu * iv) as usize];
                    if kind == EMPTY {
                        iu += 1;
                        continue;
                    }
                    let mut w = 1;
                    while iu + w < nu && mask[(iu + w + nu * iv) as usize] == kind {
                        w += 1;
                    }
                    let mut h = 1;
                    'grow: while iv + h < nv {
                        for k in 0..w {
                            if mask[(iu + k + nu * (iv + h)) as usize] != kind {
                                break 'grow;
                            }
                        }
                        h += 1;
                    }
                    for dv in 0..h {
                        for k in 0..w {
                            mask[(iu + k + nu * (iv + dv)) as usize] = EMPTY;
                        }
                    }
                    let first = mesh.vertices.len() as u32;
                    for (cu, cv) in [(0, 0), (1, 0), (1, 1), (0, 1)] {
                        let mut p = [0i32; 3];
                        p[na] = plane;
                        p[ua] = iu + cu * w;
                        p[va] = iv + cv * h;
                        let mut out = [0u32; 4];
                        for a in 0..3 {
                            out[a] = (p[a] * cell + origin[a]) as u32;
                            mesh.min[a] = mesh.min[a].min(out[a]);
                            mesh.max[a] = mesh.max[a].max(out[a]);
                        }
                        out[3] = face as u32 | (kind as u32) << 8;
                        mesh.vertices.push(out);
                    }
                    mesh.indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
                    iu += w;
                }
            }
        }
    }
    mesh.face_start[6] = mesh.indices.len() as u32;
    (!mesh.indices.is_empty()).then_some(mesh)
}

/// Builds several tiles, spread over all cores.
pub(crate) fn build_far_tiles(world: &World, tiles: &[(i32, i32)], tile_chunks: i32) -> Vec<Option<[FarMesh; 2]>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let build = |&(x, z): &(i32, i32)| build_far_tile(world, x * tile_chunks, z * tile_chunks, tile_chunks);
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(tiles.len());
    if threads <= 1 {
        return tiles.iter().map(build).collect();
    }
    let next = AtomicUsize::new(0);
    let mut out: Vec<Option<[FarMesh; 2]>> = (0..tiles.len()).map(|_| None).collect();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(tile) = tiles.get(i) else { break };
                        done.push((i, build(tile)));
                    }
                    done
                })
            })
            .collect();
        for worker in workers {
            for (i, mesh) in worker.join().expect("far terrain thread panicked") {
                out[i] = mesh;
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangles_facing(mesh: &FarMesh, face: usize) -> usize {
        (mesh.face_start[face + 1] - mesh.face_start[face]) as usize / 3
    }

    #[test]
    fn an_empty_tile_has_no_mesh() {
        let world = World::new(IVec3::new(4, 2, 4));
        assert!(build_far_tile(&world, 0, 0, 4).is_none());
    }

    #[test]
    fn a_flat_floor_becomes_one_top_face_and_a_low_wall() {
        let mut world = World::new(IVec3::new(4, 2, 4));
        for z in 0..128 {
            for x in 0..128 {
                for y in 0..8 {
                    world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        let [mesh, coarse] = build_far_tile(&world, 0, 0, 4).unwrap();
        assert_eq!(triangles_facing(&mesh, 2), 2, "the top is one merged rectangle");
        assert_eq!(triangles_facing(&mesh, 3), 0, "the underside of the world is not drawn");
        for side in [0, 1, 4, 5] {
            assert_eq!(triangles_facing(&mesh, side), 2, "one wall per side");
        }
        assert_eq!(mesh.min, [0, 0, 0]);
        assert_eq!(mesh.max, [128, 8, 128]);
        // The coarse level is the same box in cells of eight.
        assert_eq!(coarse.indices.len(), mesh.indices.len());
        assert_eq!(coarse.max, [128, 8, 128]);
    }

    #[test]
    fn a_cell_takes_the_colour_seen_from_above() {
        let mut world = World::new(IVec3::new(1, 1, 1));
        // Three layers of earth under one of grass, all inside one far cell.
        for z in 0..32 {
            for x in 0..32 {
                for y in 0..3 {
                    world.set(IVec3::new(x, y, z), 7);
                }
                world.set(IVec3::new(x, 3, z), 9);
            }
        }
        let [mesh, _] = build_far_tile(&world, 0, 0, 1).unwrap();
        let top = mesh.indices[mesh.face_start[2] as usize] as usize;
        assert_eq!(mesh.vertices[top][3] >> 8, 9);
        assert_eq!(mesh.vertices[top][3] & 7, 2);
    }

    #[test]
    fn a_stray_cube_is_left_out_and_a_post_is_kept() {
        let mut world = World::new(IVec3::new(1, 1, 1));
        world.set(IVec3::new(5, 5, 5), 1);
        assert!(build_far_tile(&world, 0, 0, 1).is_none());
        for y in 0..8 {
            world.set(IVec3::new(20, y, 20), 2);
        }
        let [mesh, _] = build_far_tile(&world, 0, 0, 1).unwrap();
        assert_eq!(mesh.min, [20, 0, 20]);
        assert_eq!(mesh.max, [24, 8, 24]);
    }

    #[test]
    fn solid_ground_between_two_tiles_gets_only_a_skirt() {
        let mut world = World::new(IVec3::new(8, 2, 4));
        for z in 0..128 {
            for x in 0..256 {
                for y in 0..40 {
                    world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        let [mesh, coarse] = build_far_tile(&world, 0, 0, 4).unwrap();
        // The +X side meets the next tile: only the top SKIRT_CELLS cells get a wall.
        let wall: Vec<[u32; 4]> = mesh.indices[mesh.face_start[0] as usize..mesh.face_start[1] as usize]
            .iter()
            .map(|&i| mesh.vertices[i as usize])
            .collect();
        assert!(!wall.is_empty());
        let low = wall.iter().map(|v| v[1]).min().unwrap();
        assert_eq!(low as i32, 40 - SKIRT_CELLS * FAR_CELL);
        assert!(!coarse.indices.is_empty());
    }

    #[test]
    fn faces_wind_anticlockwise_seen_from_outside() {
        let mut world = World::new(IVec3::new(1, 1, 1));
        for z in 8..16 {
            for x in 8..16 {
                for y in 8..16 {
                    world.set(IVec3::new(x, y, z), 1);
                }
            }
        }
        let [mesh, _] = build_far_tile(&world, 0, 0, 1).unwrap();
        for (face, (normal, _, _)) in FACES.into_iter().enumerate() {
            let s = mesh.face_start[face] as usize;
            let p = |i: usize| {
                let v = mesh.vertices[mesh.indices[s + i] as usize];
                glam::Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32)
            };
            let n = (p(1) - p(0)).cross(p(2) - p(0)).normalize();
            assert!(n.dot(normal.as_vec3()) > 0.99, "face {face}");
        }
    }
}
