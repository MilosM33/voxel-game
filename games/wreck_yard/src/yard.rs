//! Builds the voxel farm world (ported from `build_world.py`):
//! farmyard (house, barn, silo, well, apple orchard, flowerbeds, woodpile, mailbox),
//! dirt road, fenced crop field (wheat, cabbage, pumpkins, scarecrow, hay bales),
//! and forest (pond with lilies and reeds, pines, oaks, birches, bushes, rocks, logs, mushrooms).
//!
//! Scale: 1 voxel = 0.1 m.
//! World coordinates: +X east, +Y up, -Z north (+Z south).

use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};

use voxel_engine::{IVec3, Vec3, Voxel, World, EMPTY};

use crate::palette::*;

/// World size in 32^3 chunks: 608 x 128 x 448 voxels (60 m x 44 m map with 4-voxel margin).
pub const WORLD_CHUNKS: IVec3 = IVec3::new(19, 4, 14);
/// Height of the top layer of flat ground (corresponds to z = -0.1..0.0 m).
pub const GROUND_TOP: i32 = 15;
/// First layer above flat ground (corresponds to z = 0.0..0.1 m).
pub const FLOOR: i32 = GROUND_TOP + 1;

const MARGIN_X: i32 = 4;
const MARGIN_Z: i32 = 4;
const MAP_H: i32 = 440; // 44 m at 0.1 m/voxel

/// Key landmarks in Blender-style map metres `(x east, y north)`.
pub const HOUSE_M: (f32, f32) = (8.0, 19.0);
pub const BARN_M: (f32, f32) = (17.5, 6.0);
pub const SILO_M: (f32, f32) = (9.6, 5.2);
pub const WELL_M: (f32, f32) = (15.5, 20.0);
pub const TRACTOR_M: (f32, f32) = (44.75, 13.0);
const PLOT: (f32, f32, f32, f32) = (31.5, 58.5, 1.5, 26.5);
const STRIP: (f32, f32) = (43.0, 46.5);
const POND: (f32, f32, f32, f32) = (46.0, 36.0, 4.6, 3.2);

/// Converts map metres `(x east, y north, z up)` to engine world coordinates.
pub fn map_to_world(x_m: f32, y_m: f32, z_m: f32) -> Vec3 {
    Vec3::new(
        MARGIN_X as f32 + x_m * 10.0,
        FLOOR as f32 + z_m * 10.0,
        (MARGIN_Z + MAP_H) as f32 - y_m * 10.0,
    )
}

/// Where the player starts: on the flat dirt farmyard path near the crossroads.
pub fn player_start() -> Vec3 {
    let p = map_to_world(24.5, 13.0, 0.0);
    Vec3::new(p.x, FLOOR as f32 + 9.01, p.z)
}

/// Where the tractor starts (ground contact centre): on the central field strip, facing north (-Z).
pub fn tractor_start() -> Vec3 {
    let p = map_to_world(TRACTOR_M.0, TRACTOR_M.1, 0.0);
    Vec3::new(p.x, FLOOR as f32, p.z)
}

/// Cloud placements: `(world_pos, yaw_rad, seed)`.
pub fn cloud_specs() -> [(Vec3, f32, u64); 5] {
    let raw = [
        (8.0, 36.0, 17.0, 160u64, 0.0),
        (30.0, 40.0, 20.0, 161, PI),
        (50.0, 30.0, 18.0, 162, 0.0),
        (20.0, 12.0, 21.0, 160, PI),
        (46.0, 8.0, 19.0, 161, 0.0),
    ];
    raw.map(|(x, y, z, seed, yaw)| (map_to_world(x, y, z), yaw, seed))
}

// ---------------------------------------------------------------- noise & RNG

#[inline]
fn frac(a: f32) -> f32 {
    a - a.floor()
}

#[inline]
fn hsh(x: f32, y: f32, z: f32, seed: f32) -> f32 {
    let a = (x * 127.1 + y * 311.7 + z * 74.7 + seed * 13.37).sin() * 43758.5453;
    a - a.floor()
}

fn vnoise(x: f32, y: f32, sc: f32, seed: f32) -> f32 {
    let (fx, fy) = (x / sc, y / sc);
    let (x0, y0) = (fx.floor(), fy.floor());
    let (tx, ty) = (fx - x0, fy - y0);
    let (tx, ty) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let s = seed * 7.0 + 1.0;
    let h00 = hsh(x0, y0, 0.0, s);
    let h10 = hsh(x0 + 1.0, y0, 0.0, s);
    let h01 = hsh(x0, y0 + 1.0, 0.0, s);
    let h11 = hsh(x0 + 1.0, y0 + 1.0, 0.0, s);
    (h00 * (1.0 - tx) + h10 * tx) * (1.0 - ty) + (h01 * (1.0 - tx) + h11 * tx) * ty
}

#[inline]
fn pick_col(cols: &[Voxel], s: f32) -> Voxel {
    let k = ((s * cols.len() as f32).floor() as isize).clamp(0, cols.len() as isize - 1) as usize;
    cols[k]
}

#[inline]
fn cell_val(x: f32, y: f32, z: f32, sx: f32, sy: f32, sz: f32, seed: f32) -> f32 {
    hsh((x / sx).floor(), (y / sy).floor(), (z / sz).floor(), seed)
}

#[inline]
fn rect_d(x: f32, y: f32, x0: f32, x1: f32, y0: f32, y1: f32) -> f32 {
    (x0 - x).max(x - x1).max((y0 - y).max(y - y1))
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.f32() * (hi - lo)
    }
    fn range_usize(&mut self, lo: usize, hi_incl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_incl - lo + 1)
    }
    fn choice<T: Copy>(&mut self, items: &[T]) -> T {
        items[(self.next_u64() as usize) % items.len()]
    }
}

// ---------------------------------------------------------------- local voxel stamp (for instanced assets)

struct Stamp {
    /// Origin in local metres corresponding to grid cell (0, 0, 0).
    b0: (f32, f32, f32),
    /// Grid in Blender-axis layout: x = east, y = north, z = up.
    nx: i32,
    ny: i32,
    nz: i32,
    data: Vec<Voxel>,
}

impl Stamp {
    fn new(x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> Self {
        let nx = ((x1 - x0) * 10.0).round() as i32;
        let ny = ((y1 - y0) * 10.0).round() as i32;
        let nz = ((z1 - z0) * 10.0).round() as i32;
        Self { b0: (x0, y0, z0), nx, ny, nz, data: vec![EMPTY; (nx * ny * nz) as usize] }
    }

    #[inline]
    fn idx(&self, ix: i32, iy: i32, iz: i32) -> usize {
        (ix + self.nx * (iy + self.ny * iz)) as usize
    }

    fn paint(
        &mut self,
        cols: &[Voxel],
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
        pred: impl Fn(f32, f32, f32) -> bool,
        sel: impl Fn(f32, f32, f32) -> f32,
    ) {
        let ix0 = (((x0 - self.b0.0) * 10.0 - 1e-4).floor() as i32).max(0);
        let ix1 = (((x1 - self.b0.0) * 10.0 + 1e-4).ceil() as i32).min(self.nx);
        let iy0 = (((y0 - self.b0.1) * 10.0 - 1e-4).floor() as i32).max(0);
        let iy1 = (((y1 - self.b0.1) * 10.0 + 1e-4).ceil() as i32).min(self.ny);
        let iz0 = (((z0 - self.b0.2) * 10.0 - 1e-4).floor() as i32).max(0);
        let iz1 = (((z1 - self.b0.2) * 10.0 + 1e-4).ceil() as i32).min(self.nz);
        if ix0 >= ix1 || iy0 >= iy1 || iz0 >= iz1 {
            return;
        }
        let carve = cols.is_empty();
        let single = cols.len() == 1;
        for iz in iz0..iz1 {
            let z = self.b0.2 + (iz as f32 + 0.5) * 0.1;
            if z < z0 || z >= z1 {
                continue;
            }
            for iy in iy0..iy1 {
                let y = self.b0.1 + (iy as f32 + 0.5) * 0.1;
                if y < y0 || y >= y1 {
                    continue;
                }
                for ix in ix0..ix1 {
                    let x = self.b0.0 + (ix as f32 + 0.5) * 0.1;
                    if x < x0 || x >= x1 {
                        continue;
                    }
                    if pred(x, y, z) {
                        let i = self.idx(ix, iy, iz);
                        self.data[i] = if carve {
                            EMPTY
                        } else if single {
                            cols[0]
                        } else {
                            pick_col(cols, sel(x, y, z))
                        };
                    }
                }
            }
        }
    }

    fn fill(&mut self, c: Voxel, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32) {
        let slice = if c == EMPTY { &[][..] } else { &[c][..] };
        self.paint(slice, x0, x1, y0, y1, z0, z1, |_, _, _| true, |_, _, _| 0.0);
    }

    fn ball(
        &mut self,
        cols: &[Voxel],
        cx: f32,
        cy: f32,
        cz: f32,
        rx: f32,
        ry: f32,
        rz: f32,
        rough: f32,
        seed: f32,
        pred: impl Fn(f32, f32, f32) -> bool,
        sel: impl Fn(f32, f32, f32) -> f32,
    ) {
        let p = rough + 0.1;
        let min_r = rx.min(ry).min(rz);
        self.paint(
            cols,
            cx - rx - p,
            cx + rx + p,
            cy - ry - p,
            cy + ry + p,
            cz - rz - p,
            cz + rz + p,
            |x, y, z| {
                let d = ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) + ((z - cz) / rz).powi(2);
                let lim = if rough > 0.0 {
                    (1.0 + (hsh(x, y, z, seed) - 0.5) * 2.0 * rough / min_r).powi(2)
                } else {
                    1.0
                };
                d <= lim && pred(x, y, z)
            },
            sel,
        );
    }

    fn cyl(
        &mut self,
        cols: &[Voxel],
        cx: f32,
        cy: f32,
        r: f32,
        z0: f32,
        z1: f32,
        pred: impl Fn(f32, f32, f32) -> bool,
        sel: impl Fn(f32, f32, f32) -> f32,
    ) {
        let r2 = r * r;
        self.paint(
            cols,
            cx - r,
            cx + r,
            cy - r,
            cy + r,
            z0,
            z1,
            |x, y, z| (x - cx).powi(2) + (y - cy).powi(2) <= r2 && pred(x, y, z),
            sel,
        );
    }

    fn capsule(&mut self, cols: &[Voxel], a: [f32; 3], b: [f32; 3], r: f32) {
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let r2 = r * r;
        let p = r + 0.1;
        self.paint(
            cols,
            a[0].min(b[0]) - p,
            a[0].max(b[0]) + p,
            a[1].min(b[1]) - p,
            a[1].max(b[1]) + p,
            a[2].min(b[2]) - p,
            a[2].max(b[2]) + p,
            |x, y, z| {
                let t = (((x - a[0]) * d[0] + (y - a[1]) * d[1] + (z - a[2]) * d[2]) / l2).clamp(0.0, 1.0);
                (x - a[0] - t * d[0]).powi(2)
                    + (y - a[1] - t * d[1]).powi(2)
                    + (z - a[2] - t * d[2]).powi(2)
                    <= r2
            },
            |x, y, z| hsh(x, y, z, 0.0),
        );
    }

    /// Keeps only solid voxels 6-connected to the bottom layers (`iz <= 3`),
    /// removing any floating disconnected leaf/needle/apple specks.
    fn prune_to_base(&mut self) {
        let total = self.data.len();
        let mut visited = vec![false; total];
        let mut queue = VecDeque::new();
        let base_z = self.nz.min(4);
        for iz in 0..base_z {
            for iy in 0..self.ny {
                for ix in 0..self.nx {
                    let i = self.idx(ix, iy, iz);
                    if self.data[i] != EMPTY {
                        visited[i] = true;
                        queue.push_back((ix, iy, iz));
                    }
                }
            }
        }
        const DIRS: [(i32, i32, i32); 6] =
            [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)];
        while let Some((x, y, z)) = queue.pop_front() {
            for (dx, dy, dz) in DIRS {
                let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                if nx < 0 || nx >= self.nx || ny < 0 || ny >= self.ny || nz < 0 || nz >= self.nz {
                    continue;
                }
                let ni = self.idx(nx, ny, nz);
                if !visited[ni] && self.data[ni] != EMPTY {
                    visited[ni] = true;
                    queue.push_back((nx, ny, nz));
                }
            }
        }
        for (i, v) in self.data.iter_mut().enumerate() {
            if !visited[i] {
                *v = EMPTY;
            }
        }
    }

    /// Stamps all non-empty voxels into `world` at map metres `(ox, oy, oz)` rotated by `rot_deg` (0, 90, 180, 270).
    fn place(&self, world: &mut World, ox: f32, oy: f32, oz: f32, rot_deg: i32) {
        let rot = ((rot_deg % 360) + 360) % 360;
        for iz in 0..self.nz {
            let lz = self.b0.2 + (iz as f32 + 0.5) * 0.1;
            let wy = FLOOR + ((oz + lz) * 10.0).floor() as i32;
            for iy in 0..self.ny {
                let ly = self.b0.1 + (iy as f32 + 0.5) * 0.1;
                for ix in 0..self.nx {
                    let v = self.data[self.idx(ix, iy, iz)];
                    if v == EMPTY {
                        continue;
                    }
                    let lx = self.b0.0 + (ix as f32 + 0.5) * 0.1;
                    let (rx, ry) = match rot {
                        90 => (-ly, lx),
                        180 => (-lx, -ly),
                        270 => (ly, -lx),
                        _ => (lx, ly),
                    };
                    let vx = MARGIN_X + ((ox + rx) * 10.0).floor() as i32;
                    let vz = MARGIN_Z + MAP_H - 1 - ((oy + ry) * 10.0).floor() as i32;
                    world.set(IVec3::new(vx, wy, vz), v);
                }
            }
        }
    }
}

/// Direct painter into `World` in map metres `(x east, y north, z up)`.
fn world_paint(
    world: &mut World,
    cols: &[Voxel],
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    z0: f32,
    z1: f32,
    pred: impl Fn(f32, f32, f32) -> bool,
    sel: impl Fn(f32, f32, f32) -> f32,
) {
    let ix0 = (x0 * 10.0 - 1e-4).floor() as i32;
    let ix1 = (x1 * 10.0 + 1e-4).ceil() as i32;
    let iy0 = (y0 * 10.0 - 1e-4).floor() as i32;
    let iy1 = (y1 * 10.0 + 1e-4).ceil() as i32;
    let iz0 = (z0 * 10.0 - 1e-4).floor() as i32;
    let iz1 = (z1 * 10.0 + 1e-4).ceil() as i32;
    let carve = cols.is_empty();
    let single = cols.len() == 1;
    for iz in iz0..iz1 {
        let z = (iz as f32 + 0.5) * 0.1;
        if z < z0 || z >= z1 {
            continue;
        }
        let vy = FLOOR + iz;
        for iy in iy0..iy1 {
            let y = (iy as f32 + 0.5) * 0.1;
            if y < y0 || y >= y1 {
                continue;
            }
            let vz = MARGIN_Z + MAP_H - 1 - iy;
            for ix in ix0..ix1 {
                let x = (ix as f32 + 0.5) * 0.1;
                if x < x0 || x >= x1 {
                    continue;
                }
                if pred(x, y, z) {
                    let v = if carve {
                        EMPTY
                    } else if single {
                        cols[0]
                    } else {
                        pick_col(cols, sel(x, y, z))
                    };
                    world.set(IVec3::new(MARGIN_X + ix, vy, vz), v);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- terrain helpers

const GRASS_COLS: [Voxel; 5] = [GRASS3, GRASS1, GRASS1, GRASS2, GRASS2];
const DIRT_COLS: [Voxel; 4] = [DIRT2, DIRT1, DIRT1, DIRT3];
const SOIL_COLS: [Voxel; 4] = [SOIL2, SOIL1, SOIL1, SOIL3];

fn grass_sel(x: f32, y: f32, seed: f32) -> f32 {
    (vnoise(x, y, 3.0, seed) * 0.75 + hsh(x, y, 0.0, seed) * 0.25).clamp(0.0, 0.999)
}

fn path_x(y: f32) -> f32 {
    28.0 + 2.2 * ((y - 28.0) / 5.0).sin()
}

fn pond_d(x: f32, y: f32, grow: f32) -> f32 {
    let wob = (vnoise(x, y, 1.5, 21.0) - 0.5) * 0.25;
    ((x - POND.0) / (POND.2 + grow)).hypot((y - POND.1) / (POND.3 + grow)) + wob
}

fn forest_h(x: f32, y: f32) -> f32 {
    let mut hgt = (vnoise(x, y, 4.0, 20.0) * 3.4).round() * 0.1;
    if y < 30.0 {
        hgt = hgt.min(((y - 28.0) / 0.7).floor() * 0.1);
    }
    if (x - path_x(y)).abs() < 1.7 {
        hgt = 0.0;
    }
    if pond_d(x, y, 1.0) < 1.0 {
        hgt = 0.0;
    }
    hgt.max(0.0)
}

fn tufts(world: &mut World, x0: f32, x1: f32, y0: f32, y1: f32, seed: f32, mask: impl Fn(f32, f32) -> bool) {
    world_paint(
        world,
        &[GRASS2, GRASS1, GRASS3],
        x0,
        x1,
        y0,
        y1,
        0.0,
        0.1,
        |x, y, _| mask(x, y) && hsh(x, y, 0.0, seed) < 0.05,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    world_paint(
        world,
        &[GRASS2, GRASS1],
        x0,
        x1,
        y0,
        y1,
        0.1,
        0.2,
        |x, y, _| mask(x, y) && hsh(x, y, 0.0, seed) < 0.014,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    world_paint(
        world,
        &[FLOWER_Y, FLOWER_W, FLOWER_R, FLOWER_P],
        x0,
        x1,
        y0,
        y1,
        0.1,
        0.2,
        |x, y, _| mask(x, y) && hsh(x, y, 0.0, seed) < 0.004,
        |x, y, _| hsh(x, y, 1.0, seed),
    );
}

fn build_terrain(world: &mut World) {
    let size = world.size();
    // Solid underground base (bedrock + subsoil) across the entire chunk grid, plus border grass
    for y in 0..=GROUND_TOP {
        let v = if y < GROUND_TOP - 5 {
            BEDROCK
        } else if y < GROUND_TOP {
            DIRT2
        } else {
            GRASS1
        };
        for z in 0..size.z {
            for x in 0..size.x {
                let voxel = if y == GROUND_TOP {
                    GRASS_COLS[(hsh(x as f32 * 0.1, z as f32 * 0.1, 0.0, 1.0) * 5.0) as usize % 5]
                } else {
                    v
                };
                world.set(IVec3::new(x, y, z), voxel);
            }
        }
    }

    // 1. Farmyard (0..26, 0..28)
    world_paint(world, &DIRT_COLS, 0.0, 26.0, 0.0, 28.0, -0.2, -0.1, |_, _, _| true, |x, y, z| hsh(x, y, z, 0.0));
    world_paint(world, &GRASS_COLS, 0.0, 26.0, 0.0, 28.0, -0.1, 0.0, |_, _, _| true, |x, y, _| grass_sel(x, y, 1.0));
    let farm_path = |x: f32, y: f32| {
        let wob = (vnoise(x, y, 1.2, 3.0) - 0.5) * 0.7;
        let d = rect_d(x, y, 7.0, 26.0, 12.2, 14.4)
            .min(rect_d(x, y, 22.5, 26.0, 4.6, 7.4))
            .min(rect_d(x, y, 23.2, 25.4, 7.4, 12.2))
            .min(rect_d(x, y, 14.8, 16.2, 14.4, 19.0));
        d + wob < 0.0
    };
    let built = |x: f32, y: f32| {
        rect_d(x, y, HOUSE_M.0 - 4.7, HOUSE_M.0 + 4.7, HOUSE_M.1 - 5.5, HOUSE_M.1 + 3.7) < 0.0
            || rect_d(x, y, BARN_M.0 - 5.2, BARN_M.0 + 5.2, BARN_M.1 - 4.2, BARN_M.1 + 4.2) < 0.0
            || (x - SILO_M.0).hypot(y - SILO_M.1) < 2.0
    };
    world_paint(
        world,
        &DIRT_COLS,
        0.0,
        26.0,
        0.0,
        28.0,
        -0.1,
        0.0,
        |x, y, _| farm_path(x, y),
        |x, y, _| (vnoise(x, y, 1.0, 4.0) * 0.7 + hsh(x, y, 0.0, 4.0) * 0.3).clamp(0.0, 0.999),
    );
    world_paint(
        world,
        &[STONE1, STONE3],
        0.0,
        26.0,
        0.0,
        28.0,
        -0.1,
        0.0,
        |x, y, _| farm_path(x, y) && hsh(x, y, 0.0, 5.0) < 0.02,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    tufts(world, 0.0, 26.0, 0.0, 28.0, 6.0, |x, y| !farm_path(x, y) && !built(x, y));

    // 2. Dirt road (26..30, 0..28)
    let road_edge = |x: f32, y: f32| (x - 28.0).abs() > 1.55 + (vnoise(x, y, 1.0, 7.0) - 0.5) * 0.6;
    let road_rut = |x: f32, y: f32| ((x - 28.0 - 0.25 * (y / 4.0).sin()).abs() - 0.8).abs() < 0.22;
    world_paint(world, &DIRT_COLS, 26.0, 30.0, 0.0, 28.0, -0.2, -0.1, |_, _, _| true, |x, y, z| hsh(x, y, z, 0.0));
    world_paint(
        world,
        &DIRT_COLS,
        26.0,
        30.0,
        0.0,
        28.0,
        -0.1,
        0.0,
        |_, _, _| true,
        |x, y, _| (vnoise(x, y, 1.0, 8.0) * 0.7 + hsh(x, y, 0.0, 8.0) * 0.3).clamp(0.0, 0.999),
    );
    world_paint(world, &GRASS_COLS, 26.0, 30.0, 0.0, 28.0, -0.1, 0.0, |x, y, _| road_edge(x, y), |x, y, _| grass_sel(x, y, 1.0));
    world_paint(world, &[], 26.0, 30.0, 0.0, 28.0, -0.1, 0.0, |x, y, _| road_rut(x, y) && !road_edge(x, y), |_, _, _| 0.0);
    world_paint(world, &[SOIL1, DIRT2], 26.0, 30.0, 0.0, 28.0, -0.2, -0.1, |x, y, _| road_rut(x, y), |x, y, z| hsh(x, y, z, 0.0));
    world_paint(
        world,
        &GRASS_COLS,
        26.0,
        30.0,
        0.0,
        28.0,
        0.0,
        0.1,
        |x, y, _| (x - 28.0 - 0.25 * (y / 4.0).sin()).abs() < 0.25 && hsh(x, y, 0.0, 9.0) < 0.35,
        |x, y, _| grass_sel(x, y, 2.0),
    );
    world_paint(
        world,
        &[STONE1, STONE2, STONE3],
        26.0,
        30.0,
        0.0,
        28.0,
        0.0,
        0.1,
        |x, y, _| !road_edge(x, y) && !road_rut(x, y) && hsh(x, y, 0.0, 10.0) < 0.012,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    tufts(world, 26.0, 30.0, 0.0, 28.0, 11.0, road_edge);

    // 3. Field (30..60, 0..28)
    world_paint(world, &DIRT_COLS, 30.0, 60.0, 0.0, 28.0, -0.2, -0.1, |_, _, _| true, |x, y, z| hsh(x, y, z, 0.0));
    world_paint(world, &GRASS_COLS, 30.0, 60.0, 0.0, 28.0, -0.1, 0.0, |_, _, _| true, |x, y, _| grass_sel(x, y, 1.0));
    let inplot = |x: f32, y: f32| rect_d(x, y, PLOT.0, PLOT.1, PLOT.2, PLOT.3) + (vnoise(x, y, 1.0, 12.0) - 0.5) * 0.3 < 0.0;
    let ssel = |x: f32, y: f32, z: f32| (vnoise(x, y, 1.5, 13.0) * 0.6 + hsh(x, y, z, 13.0) * 0.4).clamp(0.0, 0.999);
    let strip = |x: f32| x > STRIP.0 && x < STRIP.1;
    world_paint(world, &SOIL_COLS, 30.0, 60.0, 0.0, 28.0, -0.2, 0.0, |x, y, _| inplot(x, y), ssel);
    world_paint(
        world,
        &SOIL_COLS,
        30.0,
        60.0,
        0.0,
        28.0,
        0.0,
        0.1,
        |x, y, _| inplot(x, y) && !strip(x) && frac(y / 0.8) < 0.5,
        ssel,
    );
    world_paint(
        world,
        &[SOIL3, SOIL1],
        30.0,
        60.0,
        0.0,
        28.0,
        0.1,
        0.2,
        |x, y, _| inplot(x, y) && !strip(x) && (frac(y / 0.8) - 0.25).abs() < 0.13 && hsh(x, y, 0.0, 14.0) < 0.5,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    let track = |x: f32, y: f32| inplot(x, y) && ((x - TRACTOR_M.0).abs() - 0.8).abs() < 0.22;
    world_paint(world, &[], 30.0, 60.0, 0.0, 28.0, -0.1, 0.0, |x, y, _| track(x, y) && frac(y / 0.3) < 0.67, |_, _, _| 0.0);
    world_paint(world, &[SOIL2], 30.0, 60.0, 0.0, 28.0, -0.2, -0.1, |x, y, _| track(x, y), |_, _, _| 0.0);
    tufts(world, 30.0, 60.0, 0.0, 28.0, 15.0, |x, y| {
        rect_d(x, y, PLOT.0 - 0.3, PLOT.1 + 0.3, PLOT.2 - 0.3, PLOT.3 + 0.3) > 0.0
    });

    // 4. Forest floor + pond basin (0..60, 28..44)
    world_paint(
        world,
        &DIRT_COLS,
        0.0,
        60.0,
        28.0,
        44.0,
        -0.5,
        0.5,
        |x, y, z| z < forest_h(x, y) - 0.1,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    let fsel = |x: f32, y: f32, _| (vnoise(x, y, 2.0, 22.0) * 0.7 + hsh(x, y, 0.0, 22.0) * 0.3).clamp(0.0, 0.999);
    world_paint(
        world,
        &[DIRT2, GRASS3, MOSS, GRASS3, LEAF3, GRASS1],
        0.0,
        60.0,
        28.0,
        44.0,
        -0.2,
        0.5,
        |x, y, z| {
            let h = forest_h(x, y);
            z >= h - 0.1 && z < h
        },
        fsel,
    );
    let onpath = |x: f32, y: f32| (x - path_x(y)).abs() < 1.25 + (vnoise(x, y, 1.0, 23.0) - 0.5) * 0.6;
    world_paint(
        world,
        &DIRT_COLS,
        0.0,
        60.0,
        28.0,
        44.0,
        -0.1,
        0.0,
        |x, y, _| onpath(x, y),
        |x, y, _| (vnoise(x, y, 1.0, 8.0) * 0.7 + hsh(x, y, 0.0, 8.0) * 0.3).clamp(0.0, 0.999),
    );
    world_paint(
        world,
        &[SAND, DIRT3, SAND],
        0.0,
        60.0,
        28.0,
        44.0,
        -0.1,
        0.0,
        |x, y, _| pond_d(x, y, 0.7) < 1.0,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    world_paint(
        world,
        &[STONE2, DIRT2, SAND],
        0.0,
        60.0,
        28.0,
        44.0,
        -0.5,
        -0.1,
        |x, y, _| pond_d(x, y, 0.0) < 1.0,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    world_paint(
        world,
        &[],
        0.0,
        60.0,
        28.0,
        44.0,
        -0.4,
        0.2,
        |x, y, z| {
            let pd = pond_d(x, y, 0.0);
            pd < 1.0 && z >= -0.1 - 0.3 * ((1.0 - pd) * 4.0).clamp(0.0, 1.0)
        },
        |_, _, _| 0.0,
    );
    let free = |x: f32, y: f32| !onpath(x, y) && pond_d(x, y, 0.7) > 1.0;
    for dz in [0.0_f32, 0.1, 0.2, 0.3] {
        world_paint(
            world,
            &[LEAF1, GRASS2, LEAF3, LEAF2],
            0.0,
            60.0,
            28.0,
            44.0,
            dz,
            dz + 0.1,
            |x, y, _| free(x, y) && (forest_h(x, y) - dz).abs() < 0.05 && hsh(x, y, 0.0, 24.0) < 0.06,
            |x, y, z| hsh(x, y, z, 0.0),
        );
        world_paint(
            world,
            &[FLOWER_W, FLOWER_P, FLOWER_Y],
            0.0,
            60.0,
            28.0,
            44.0,
            dz + 0.1,
            dz + 0.2,
            |x, y, _| free(x, y) && (forest_h(x, y) - dz).abs() < 0.05 && hsh(x, y, 0.0, 24.0) < 0.006,
            |x, y, z| hsh(x, y, z, 0.0),
        );
    }
}

// ---------------------------------------------------------------- buildings & structures

fn house() -> Stamp {
    let (w, d, sl) = (4.5_f32, 3.5_f32, 0.8_f32);
    let mut h = Stamp::new(-5.4, 5.4, -5.6, 4.2, 0.0, 7.8);
    let roofz = |y: f32| 3.4 + (d - y.abs()) * sl + 0.1;

    // Foundation
    h.paint(&[STONE1, STONE2, STONE3], -w - 0.1, w + 0.1, -d - 0.1, d + 0.1, 0.0, 0.4, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.4, 0.4, 0.2, 1.0)
    });
    // Walls & timber framing
    h.paint(&[PLASTER, PLASTER, PLASTER2], -w, w, -d, d, 0.4, 3.4, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.5, 0.5, 0.4, 2.0)
    });
    h.paint(
        &[PLASTER, PLASTER, PLASTER2],
        -w,
        w,
        -d,
        d,
        3.4,
        7.0,
        |x, y, z| x.abs() >= w - 0.2 && z < roofz(y) - 0.1,
        |x, y, z| cell_val(x, y, z, 0.5, 0.5, 0.4, 2.0),
    );
    let shell = |x: f32, y: f32| x.abs() >= w - 0.2 || y.abs() >= d - 0.2;
    h.paint(&[TIMBER], -w, w, -d, d, 0.4, 3.4, |x, y, _| x.abs() >= w - 0.2 && y.abs() >= d - 0.2, |_, _, _| 0.0);
    h.paint(&[TIMBER], -w, w, -d, d, 0.4, 0.6, |x, y, _| shell(x, y), |_, _, _| 0.0);
    h.paint(&[TIMBER], -w, w, -d, d, 3.2, 3.4, |x, y, _| shell(x, y), |_, _, _| 0.0);
    h.paint(
        &[TIMBER],
        -w,
        w,
        -d,
        d,
        0.4,
        3.4,
        |x, y, _| y.abs() >= d - 0.2 && (x.abs() - 1.5).abs() < 0.1,
        |_, _, _| 0.0,
    );
    h.paint(
        &[TIMBER],
        -w,
        w,
        -d,
        d,
        0.4,
        7.0,
        |x, y, z| x.abs() >= w - 0.2 && y.abs() < 0.1 && z < roofz(y) - 0.1,
        |_, _, _| 0.0,
    );
    h.paint(
        &[TIMBER],
        -w,
        w,
        -d,
        d,
        3.4,
        7.0,
        |x, y, z| x.abs() >= w - 0.2 && z < roofz(y) - 0.1 && z >= roofz(y) - 0.35,
        |_, _, _| 0.0,
    );
    h.paint(
        &[TIMBER],
        -w,
        w,
        -d,
        d,
        4.9,
        5.1,
        |x, y, z| x.abs() >= w - 0.2 && z < roofz(y) - 0.1,
        |_, _, _| 0.0,
    );
    h.fill(EMPTY, -w + 0.2, w - 0.2, -d + 0.2, d - 0.2, 0.5, 7.5);
    h.paint(
        &[WOOD1, WOOD2, WOOD3],
        -w + 0.2,
        w - 0.2,
        -d + 0.2,
        d - 0.2,
        0.4,
        0.5,
        |_, _, _| true,
        |x, y, z| cell_val(x, y, z, 0.3, 9.0, 9.0, 3.0),
    );

    // Wall-face helper
    let bx = |h: &mut Stamp, cols: &[Voxel], face: char, u0: f32, u1: f32, d0: f32, d1: f32, z0: f32, z1: f32, pred: &dyn Fn(f32, f32, f32) -> bool, sel: &dyn Fn(f32, f32, f32) -> f32| {
        match face {
            'S' => h.paint(cols, u0, u1, -d - d1, -d - d0, z0, z1, pred, sel),
            'N' => h.paint(cols, u0, u1, d + d0, d + d1, z0, z1, pred, sel),
            'E' => h.paint(cols, w + d0, w + d1, u0, u1, z0, z1, pred, sel),
            _ => h.paint(cols, -w - d1, -w - d0, u0, u1, z0, z1, pred, sel),
        }
    };
    let always = |_: f32, _: f32, _: f32| true;
    let zero = |_: f32, _: f32, _: f32| 0.0;
    let rand_hsh = |x: f32, y: f32, z: f32| hsh(x, y, z, 0.0);

    let window = |h: &mut Stamp, face: char, u: f32, z0: f32, ww: f32, ht: f32, shutters: bool, flower_box: bool| {
        bx(h, &[WHITE], face, u - ww / 2.0 - 0.1, u + ww / 2.0 + 0.1, -0.2, 0.0, z0 - 0.1, z0 + ht + 0.1, &always, &zero);
        bx(h, &[], face, u - ww / 2.0, u + ww / 2.0, -0.2, 0.0, z0, z0 + ht, &always, &zero);
        bx(h, &[GLASS], face, u - ww / 2.0, u + ww / 2.0, -0.2, -0.1, z0, z0 + ht, &always, &zero);
        bx(h, &[WHITE], face, u - 0.1, u + 0.1, -0.1, 0.0, z0, z0 + ht, &always, &zero);
        bx(h, &[WHITE], face, u - ww / 2.0, u + ww / 2.0, -0.1, 0.0, z0 + ht / 2.0 - 0.05, z0 + ht / 2.0 + 0.05, &always, &zero);
        if shutters {
            let slat = |_: f32, _: f32, z: f32| frac(z / 0.2);
            for s0 in [u - ww / 2.0 - 0.5, u + ww / 2.0 + 0.1] {
                bx(h, &[SHUTTER, SHUTTER2], face, s0, s0 + 0.4, 0.0, 0.1, z0, z0 + ht, &always, &slat);
            }
        }
        if flower_box {
            bx(h, &[WOOD2], face, u - ww / 2.0 - 0.1, u + ww / 2.0 + 0.1, 0.0, 0.3, z0 - 0.4, z0 - 0.1, &always, &zero);
            let fl_pred = |x: f32, y: f32, z: f32| hsh(x, y, z, 5.0) > 0.3;
            bx(
                h,
                &[FLOWER_R, FLOWER_Y, LEAF2, FLOWER_P, LEAF1],
                face,
                u - ww / 2.0 - 0.1,
                u + ww / 2.0 + 0.1,
                0.0,
                0.3,
                z0 - 0.1,
                z0 + 0.1,
                &fl_pred,
                &rand_hsh,
            );
        }
    };

    for u in [-2.9, 2.9] {
        window(&mut h, 'S', u, 1.4, 1.0, 1.2, true, true);
    }
    for u in [-2.9, 0.0, 2.9] {
        window(&mut h, 'N', u, 1.4, 1.0, 1.2, true, true);
    }
    for f in ['E', 'W'] {
        for u in [-1.7, 1.7] {
            window(&mut h, f, u, 1.4, 1.0, 1.2, true, true);
        }
        window(&mut h, f, 0.0, 3.9, 0.6, 0.8, false, false);
    }

    // Front door
    bx(&mut h, &[TIMBER], 'S', -0.7, 0.7, -0.2, 0.0, 0.4, 2.7, &always, &zero);
    bx(&mut h, &[], 'S', -0.5, 0.5, -0.2, 0.0, 0.4, 2.5, &always, &zero);
    let door_sel = |x: f32, y: f32, z: f32| cell_val(x, y, z, 0.2, 9.0, 9.0, 4.0);
    bx(&mut h, &[WOOD2, WOOD1], 'S', -0.5, 0.5, -0.2, -0.1, 0.4, 2.5, &always, &door_sel);
    bx(&mut h, &[GLASS], 'S', -0.2, 0.2, -0.2, -0.1, 1.9, 2.3, &always, &zero);
    bx(&mut h, &[CHROME], 'S', 0.3, 0.4, -0.1, 0.0, 1.4, 1.5, &always, &zero);
    bx(&mut h, &[BLACK], 'S', 0.9, 1.1, 0.0, 0.1, 2.4, 2.5, &always, &zero);
    bx(&mut h, &[LIGHT], 'S', 0.9, 1.1, 0.0, 0.2, 2.2, 2.4, &always, &zero);

    // Porch
    h.paint(&[WOOD1, WOOD2, WOOD3], -2.1, 2.1, -5.0, -d, 0.2, 0.4, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.3, 9.0, 9.0, 6.0)
    });
    h.paint(&[TIMBER], -2.1, 2.1, -5.0, -d, 0.0, 0.2, |x, y, _| x.abs() > 1.9 || y < -4.8, |_, _, _| 0.0);
    h.paint(&[STONE1, STONE3], -0.8, 0.8, -5.4, -5.0, 0.0, 0.2, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.4, 0.4, 0.2, 7.0)
    });
    for px in [-2.1_f32, 1.9] {
        h.fill(TIMBER, px, px + 0.2, -5.0, -4.8, 0.4, 2.9);
        h.fill(WOOD1, px, px + 0.2, -4.8, -d, 1.1, 1.2);
        h.paint(&[WOOD1], px + 0.05, px + 0.15, -4.8, -d, 0.4, 1.1, |_, y, _| frac(y / 0.3) < 0.34, |_, _, _| 0.0);
    }
    for (a, b) in [(-1.9_f32, -0.8_f32), (0.8, 1.9)] {
        h.fill(WOOD1, a, b, -5.0, -4.9, 1.1, 1.2);
        h.paint(&[WOOD1], a, b, -5.0, -4.9, 0.4, 1.1, |x, _, _| frac(x / 0.3) < 0.34, |_, _, _| 0.0);
    }
    let pr = |y: f32| 2.75 + (y + 5.3) * 0.25;
    h.paint(
        &[ROOF1, ROOF2, ROOF3],
        -2.4,
        2.4,
        -5.3,
        -d,
        2.6,
        3.6,
        |_, y, z| z >= pr(y) && z < pr(y) + 0.2,
        |x, y, _| hsh((x / 0.4 + 0.5 * (y / 0.3).floor()).floor(), (y / 0.3).floor(), 0.0, 8.0),
    );

    // Main roof
    h.paint(
        &[ROOF1, ROOF2, ROOF3, ROOF1],
        -w - 0.4,
        w + 0.4,
        -d - 0.5,
        d + 0.5,
        2.9,
        7.2,
        |_, y, z| z >= roofz(y) - 0.1 && z < roofz(y) + 0.25,
        |x, y, _| {
            let ay = (y.abs() / 0.3).floor();
            hsh((x / 0.4 + 0.5 * ay).floor(), ay * y.signum(), 0.0, 9.0)
        },
    );
    h.paint(&[ROOF2], -w - 0.4, w + 0.4, -0.2, 0.2, 6.2, 6.9, |_, y, z| z < roofz(y) + 0.4, |_, _, _| 0.0);
    h.paint(
        &[WHITE],
        -w - 0.4,
        w + 0.4,
        -d - 0.5,
        d + 0.5,
        2.7,
        7.2,
        |x, y, z| x.abs() >= w + 0.3 && z >= roofz(y) - 0.3 && z < roofz(y) - 0.1,
        |_, _, _| 0.0,
    );

    // Chimney
    h.paint(&[BRICK1, BRICK2, MORTAR], -3.3, -2.5, 0.7, 1.5, 3.2, 7.3, |_, _, _| true, |x, y, z| {
        let row = (z / 0.3).floor();
        let mort = frac(z / 0.3) < 0.3 || frac((x + y) / 0.6 + 0.5 * row) < 0.17;
        if mort {
            0.9
        } else {
            hsh(((x + y) / 0.6 + 0.5 * row).floor(), row, 0.0, 10.0) * 0.66
        }
    });
    h.fill(STONE2, -3.4, -2.4, 0.6, 1.6, 7.3, 7.5);
    h.fill(BLACK, -3.1, -2.7, 0.9, 1.3, 7.4, 7.5);

    h
}

fn barn() -> Stamp {
    let (w, d) = (5.0_f32, 4.0_f32);
    let mut b = Stamp::new(-5.6, 5.8, -4.6, 4.6, 0.0, 8.6);
    let rz = |y: f32| {
        let dist = d + 0.3 - y.abs();
        3.3 + 1.6 * dist.min(1.5) + 0.5 * (dist - 1.5).max(0.0)
    };

    // Foundation & floor
    b.paint(&[STONE1, STONE2, STONE3], -w - 0.1, w + 0.1, -d - 0.1, d + 0.1, 0.0, 0.3, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.4, 0.4, 0.3, 11.0)
    });
    b.paint(&[DIRT1, DIRT2, HAY], -w + 0.2, w - 0.2, -d + 0.2, d - 0.2, 0.0, 0.1, |_, _, _| true, |x, y, z| {
        hsh(x, y, z, 0.0)
    });

    // Red plank walls & white trim
    let plank = |x: f32, y: f32, _: f32| hsh((x / 0.3).floor(), (y / 0.3).floor(), 0.0, 12.0);
    let reds = [BARN1, BARN2, BARN1, BARN3];
    b.paint(&reds, -w, w, -d, d, 0.3, 3.6, |_, _, _| true, plank);
    b.paint(&reds, -w, w, -d, d, 3.6, 8.0, |x, y, z| x.abs() >= w - 0.2 && z < rz(y), plank);
    b.paint(&[WHITE], -w, w, -d, d, 0.3, 3.6, |x, y, _| x.abs() >= w - 0.2 && y.abs() >= d - 0.2, |_, _, _| 0.0);
    b.paint(&[WHITE], -w, w, -d, d, 3.4, 3.6, |x, y, _| x.abs() >= w - 0.2 || y.abs() >= d - 0.2, |_, _, _| 0.0);
    b.paint(
        &[WHITE],
        -w,
        w,
        -d,
        d,
        3.6,
        8.0,
        |x, y, z| x.abs() >= w - 0.1 && z < rz(y) && z >= rz(y) - 0.25,
        |_, _, _| 0.0,
    );
    b.paint(&[], -w + 0.2, w - 0.2, -d + 0.2, d - 0.2, 0.3, 8.2, |_, y, z| z < rz(y) + 1.0, |_, _, _| 0.0);

    // Side & gable windows
    for u in [-2.8_f32, 0.0, 2.8] {
        for (y0, y1) in [(-d, -d + 0.2), (d - 0.2, d)] {
            b.fill(WHITE, u - 0.5, u + 0.5, y0, y1, 1.5, 2.5);
            b.fill(GLASS, u - 0.4, u + 0.4, y0, y1, 1.6, 2.4);
            b.fill(WHITE, u - 0.05, u + 0.05, y0, y1, 1.6, 2.4);
        }
    }
    b.fill(WHITE, -w, -w + 0.2, -0.6, 0.6, 4.4, 5.6);
    b.fill(GLASS, -w, -w + 0.2, -0.5, 0.5, 4.5, 5.5);

    // East front doors + hayloft + hoist beam
    b.fill(EMPTY, w - 0.2, w, -1.7, 1.7, 0.3, 3.3);
    b.paint(&[WHITE], w - 0.2, w + 0.1, -1.9, 1.9, 0.3, 3.5, |_, y, z| y.abs() > 1.7 || z > 3.3, |_, _, _| 0.0);
    b.paint(&[BARN2, WHITE], w - 0.1, w, -1.7, 1.7, 0.3, 3.3, |_, _, _| true, |_, y, z| {
        let vv = (y.abs() - 0.85) / 0.85;
        let ww = (z - 1.8) / 1.5;
        if (vv.abs() - ww.abs()).abs() < 0.13 || vv.abs() > 0.84 || ww.abs() > 0.9 {
            0.99
        } else {
            0.0
        }
    });
    b.fill(BLACK, w, w + 0.1, -0.2, 0.2, 1.7, 1.9);
    b.paint(&[WHITE], w - 0.2, w + 0.1, -0.8, 0.8, 4.3, 5.7, |_, y, z| y.abs() > 0.6 || z > 5.5 || z < 4.5, |_, _, _| 0.0);
    b.fill(EMPTY, w - 0.2, w, -0.6, 0.6, 4.5, 5.5);
    b.paint(
        &[HAY, WHEAT2, WHEAT1],
        w - 0.6,
        w + 0.1,
        -0.6,
        0.6,
        4.5,
        5.2,
        |x, y, z| hsh(x, y, z, 13.0) < 0.85 - (x - w + 0.6) * 0.6,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    b.fill(TIMBER, w, w + 0.7, -0.1, 0.1, 6.0, 6.2);
    b.fill(BLACK, w + 0.5, w + 0.6, -0.05, 0.05, 5.5, 6.0);

    // Interior hay pile
    b.ball(
        &[HAY, WHEAT2, WHEAT1, HAY],
        -2.6,
        1.2,
        0.2,
        2.0,
        2.2,
        1.8,
        0.2,
        14.0,
        |_, _, z| z > 0.1,
        |x, y, z| hsh(x, y, z, 0.0),
    );

    // Gambrel slate roof + weather vane
    b.paint(
        &[SLATE1, SLATE2, SLATE3, SLATE1],
        -w - 0.4,
        w + 0.4,
        -d - 0.3,
        d + 0.3,
        3.0,
        8.2,
        |_, y, z| z >= rz(y) && z < rz(y) + 0.3,
        |x, y, _| {
            let ay = (y.abs() / 0.3).floor();
            hsh((x / 0.5 + 0.5 * ay).floor(), ay * y.signum(), 0.0, 15.0)
        },
    );
    b.paint(&[SLATE2], -w - 0.4, w + 0.4, -0.2, 0.2, 7.3, 8.0, |_, y, z| z < rz(y) + 0.4, |_, _, _| 0.0);
    b.paint(
        &[WHITE],
        -w - 0.4,
        w + 0.4,
        -d - 0.3,
        d + 0.3,
        3.0,
        8.2,
        |x, y, z| x.abs() >= w + 0.3 && z >= rz(y) - 0.2 && z < rz(y),
        |_, _, _| 0.0,
    );
    b.fill(BLACK, 3.0, 3.1, -0.05, 0.05, 7.8, 8.5);
    b.fill(BLACK, 2.6, 3.5, -0.05, 0.05, 8.3, 8.4);
    b.fill(CHROME, 3.5, 3.7, -0.05, 0.05, 8.2, 8.5);

    b
}

fn silo() -> Stamp {
    let mut s = Stamp::new(-2.1, 2.1, -2.1, 2.1, 0.0, 10.8);
    s.cyl(&[STONE1, STONE3], 0.0, 0.0, 1.9, 0.0, 0.3, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.5, 0.5, 9.0, 16.0)
    });
    s.cyl(&[METAL, METAL2, METAL], 0.0, 0.0, 1.6, 0.3, 8.0, |_, _, _| true, |x, y, z| {
        if frac(z) < 0.12 {
            0.5
        } else {
            let hv = hsh((y.atan2(x) * 4.0).floor(), z.floor(), 0.0, 17.0);
            hv * 0.3 + if hv > 0.5 { 0.5 } else { 0.0 }
        }
    });
    s.paint(
        &[SLATE1, SLATE3],
        -1.8,
        1.8,
        -1.8,
        1.8,
        8.0,
        10.2,
        |x, y, z| (x.hypot(y) / 1.75).powi(2) + ((z - 8.0) / 1.9).powi(2) <= 1.0,
        |x, y, _| frac(y.atan2(x) * 6.0 / PI),
    );
    s.cyl(&[METAL2], 0.0, 0.0, 0.3, 9.8, 10.3, |_, _, _| true, |_, _, _| 0.0);
    s.paint(&[BLACK], 1.6, 1.8, -0.3, 0.3, 0.3, 8.2, |_, y, z| y.abs() > 0.2 || frac(z / 0.4) < 0.26, |_, _, _| 0.0);
    s.fill(SLATE2, 1.5, 1.7, -0.4, 0.4, 0.3, 2.1);
    s
}

fn well() -> Stamp {
    let mut w = Stamp::new(-1.3, 1.3, -1.2, 1.2, 0.0, 3.2);
    w.paint(
        &[STONE1, STONE2, STONE3],
        -1.0,
        1.0,
        -1.0,
        1.0,
        0.0,
        0.9,
        |x, y, _| {
            let r = x.hypot(y);
            r < 0.95 && r >= 0.6
        },
        |x, y, z| hsh((y.atan2(x) * 3.0 + 0.5 * (z / 0.3).floor()).floor(), (z / 0.3).floor(), 0.0, 18.0),
    );
    w.cyl(&[WATER], 0.0, 0.0, 0.6, 0.3, 0.5, |_, _, _| true, |_, _, _| 0.0);
    for px in [-0.9_f32, 0.7] {
        w.fill(TIMBER, px, px + 0.2, -0.1, 0.1, 0.9, 2.4);
    }
    w.capsule(&[WOOD1], [-0.9, 0.0, 1.9], [0.9, 0.0, 1.9], 0.1);
    w.fill(BLACK, 1.0, 1.1, -0.05, 0.05, 1.6, 2.0);
    w.fill(BLACK, -0.05, 0.05, -0.05, 0.05, 1.2, 1.9);
    w.paint(&[WOOD2], -0.2, 0.2, -0.2, 0.2, 0.9, 1.25, |x, y, z| x.abs() > 0.1 || y.abs() > 0.1 || z < 1.0, |_, _, _| 0.0);
    let wr = |y: f32| 2.3 + (1.0 - y.abs()) * 0.7;
    w.paint(
        &[ROOF1, ROOF2, ROOF3],
        -1.2,
        1.2,
        -1.1,
        1.1,
        2.2,
        3.2,
        |_, y, z| z >= wr(y) && z < wr(y) + 0.2,
        |x, y, z| cell_val(x, y, z, 0.4, 0.3, 9.0, 19.0),
    );
    w
}

// ---------------------------------------------------------------- trees & props

fn pine(seed: u64) -> Stamp {
    let mut r = Rng::new(seed);
    let h = r.uniform(6.0, 9.5);
    let rad = r.uniform(1.5, 2.1);
    let b = ((rad + 0.3) * 10.0).ceil() / 10.0;
    let top = ((h + 0.5) * 10.0).ceil() / 10.0;
    let mut t = Stamp::new(-b, b, -b, b, -0.2, top);
    let sf = seed as f32;
    t.cyl(&[BARK1, BARK2], 0.0, 0.0, 0.3, -0.2, 0.4, |_, _, _| true, |x, y, z| cell_val(x, y, z, 0.1, 0.1, 0.3, sf));
    t.cyl(&[BARK1, BARK2], 0.0, 0.0, 0.22, -0.2, h * 0.8, |_, _, _| true, |x, y, z| cell_val(x, y, z, 0.1, 0.1, 0.3, sf));
    let n = r.range_usize(5, 6);
    let step = (h - 1.3) / (n as f32 + 0.6);
    for i in 0..n {
        let z0 = 1.3 + i as f32 * step;
        let th = step * 1.7;
        let rb = rad * (1.0 - i as f32 / (n as f32 + 0.7));
        t.paint(
            &[PINE1, PINE2, PINE3, PINE1],
            -b,
            b,
            -b,
            b,
            z0,
            z0 + th,
            |x, y, z| {
                let frac_z = ((z - z0) / th).clamp(0.0, 1.0);
                x.hypot(y) <= rb * (1.0 - frac_z).powf(0.8) + (hsh(x, y, z, sf + i as f32) - 0.5) * 0.35
            },
            |x, y, z| hsh(x, y, z, 0.0),
        );
    }
    t.prune_to_base();
    t
}

#[derive(Clone, Copy, PartialEq)]
enum LeafyKind {
    Oak,
    Apple,
    Birch,
}

fn leafy(seed: u64, kind: LeafyKind) -> Stamp {
    let mut r = Rng::new(seed);
    let (th, tr, n, rad_lo, rad_hi, spread, cols): (f32, f32, usize, f32, f32, f32, [Voxel; 4]) = match kind {
        LeafyKind::Oak => (r.uniform(2.2, 3.0), 0.32, r.range_usize(6, 8), 1.1, 1.7, 1.4, [LEAF1, LEAF2, LEAF3, LEAF1]),
        LeafyKind::Apple => (r.uniform(1.4, 1.8), 0.22, 5, 0.9, 1.2, 0.8, [LEAF1, LEAF2, LEAF2, LEAF3]),
        LeafyKind::Birch => (r.uniform(4.2, 5.4), 0.16, 6, 0.7, 1.05, 0.6, [LEAF2, LEAF_Y, LEAF2, LEAF1]),
    };
    let mut blobs = Vec::with_capacity(n + 1);
    for _ in 0..n {
        let a = r.uniform(0.0, TAU);
        let d = r.uniform(0.2, spread);
        let cz = match kind {
            LeafyKind::Birch => th * r.uniform(0.62, 1.05),
            LeafyKind::Oak => th + r.uniform(0.7, 2.4),
            LeafyKind::Apple => th + r.uniform(0.7, 1.5),
        };
        blobs.push((a.cos() * d, a.sin() * d, cz, r.uniform(rad_lo, rad_hi)));
    }
    blobs.push((0.0, 0.0, th + if kind != LeafyKind::Birch { 1.6 } else { 0.3 }, rad_hi));
    let mut b = 0.0_f32;
    let mut top = 0.0_f32;
    for &(cx, cy, cz, rr) in &blobs {
        b = b.max(cx.abs() + rr + 0.5).max(cy.abs() + rr + 0.5);
        top = top.max(cz + rr + 0.5);
    }
    b = (b * 10.0).ceil() / 10.0;
    top = (top * 10.0).ceil() / 10.0;
    let mut t = Stamp::new(-b, b, -b, b, -0.2, top);
    let sf = seed as f32;
    if kind == LeafyKind::Birch {
        t.cyl(&[BIRCH, BIRCH, BIRCH, BLACK], 0.0, 0.0, tr, -0.2, th + 0.4, |_, _, _| true, |x, y, z| {
            hsh((y.atan2(x) * 2.0).floor(), (z / 0.2).floor(), 0.0, sf)
        });
    } else {
        t.paint(
            &[BARK1, BARK2],
            -1.0,
            1.0,
            -1.0,
            1.0,
            -0.2,
            th + 0.6,
            |x, y, z| x.hypot(y) <= tr + 0.35 * (0.6 - z).max(0.0),
            |x, y, z| cell_val(x, y, z, 0.1, 0.1, 0.4, sf),
        );
        for &(cx, cy, cz, _) in blobs.iter().take(4) {
            t.capsule(&[BARK1, BARK2], [0.0, 0.0, th - 0.3], [cx * 0.8, cy * 0.8, cz - 0.2], 0.14);
        }
    }
    for (i, &(cx, cy, cz, rr)) in blobs.iter().enumerate() {
        t.ball(&cols, cx, cy, cz, rr, rr, rr * 0.85, 0.22, sf + i as f32, |_, _, _| true, |x, y, z| hsh(x, y, z, 0.0));
    }
    if kind == LeafyKind::Apple {
        for &(cx, cy, cz, rr) in &blobs {
            t.ball(
                &[FLOWER_R],
                cx,
                cy,
                cz,
                rr,
                rr,
                rr * 0.85,
                0.0,
                0.0,
                |x, y, z| hsh(x, y, z, sf + 50.0) < 0.045 && z < cz + 0.2,
                |_, _, _| 0.0,
            );
        }
    }
    t.prune_to_base();
    t
}

fn bush(seed: u64) -> Stamp {
    let mut r = Rng::new(seed);
    let mut t = Stamp::new(-1.3, 1.3, -1.3, 1.3, -0.1, 1.6);
    let sf = seed as f32;
    let fl = if seed % 2 == 0 { FLOWER_R } else { FLOWER_P };
    for i in 0..4 {
        let rr = r.uniform(0.45, 0.75);
        let cx = r.uniform(-0.45, 0.45);
        let cy = r.uniform(-0.45, 0.45);
        t.ball(&[LEAF1, LEAF3, LEAF2], cx, cy, rr * 0.75, rr, rr, rr * 0.9, 0.15, sf + i as f32, |_, _, _| true, |x, y, z| {
            hsh(x, y, z, 0.0)
        });
        t.ball(&[fl], cx, cy, rr * 0.75, rr, rr, rr * 0.9, 0.0, 0.0, |x, y, z| hsh(x, y, z, sf + 9.0) < 0.04, |_, _, _| 0.0);
    }
    t.prune_to_base();
    t
}

fn rock(seed: u64) -> Stamp {
    let mut r = Rng::new(seed);
    let rx = r.uniform(0.5, 1.2);
    let ry = r.uniform(0.45, 0.95);
    let rz = r.uniform(0.35, 0.8);
    let sf = seed as f32;
    let mut t = Stamp::new(-1.6, 1.6, -1.4, 1.4, -0.1, 1.4);
    let f = |x: f32, y: f32, z: f32| {
        let lim = 0.75 + 0.5 * vnoise(x + 9.0 + z, y + 9.0 - z, 0.6, sf);
        (x / rx).powi(2) + (y / ry).powi(2) + ((z - rz * 0.3) / rz).powi(2) <= lim * lim
    };
    t.paint(&[STONE1, STONE2, STONE3, STONE1], -1.6, 1.6, -1.4, 1.4, -0.1, 1.4, f, |x, y, z| {
        cell_val(x, y, z, 0.2, 0.2, 0.2, sf)
    });
    t.paint(&[MOSS], -1.6, 1.6, -1.4, 1.4, rz * 0.55, 1.4, |x, y, z| f(x, y, z) && hsh(x, y, z, sf) < 0.55, |_, _, _| 0.0);
    t
}

fn fallen_log() -> Stamp {
    let mut t = Stamp::new(-1.4, 1.4, -0.4, 0.4, -0.1, 0.8);
    let rr = |y: f32, z: f32| y.hypot(z - 0.32);
    t.paint(&[BARK1, BARK2], -1.3, 1.3, -0.4, 0.4, 0.0, 0.7, |_, y, z| rr(y, z) <= 0.32, |x, y, z| {
        cell_val(x, y, z, 0.3, 0.1, 0.1, 31.0)
    });
    t.paint(
        &[WOOD3, WOOD1],
        -1.3,
        1.3,
        -0.4,
        0.4,
        0.0,
        0.7,
        |x, y, z| rr(y, z) <= 0.24 && x.abs() > 1.2,
        |_, y, z| frac(rr(y, z) / 0.2) * 0.99,
    );
    t.paint(
        &[MOSS],
        -1.3,
        1.3,
        -0.4,
        0.4,
        0.4,
        0.7,
        |x, y, z| {
            let r = rr(y, z);
            r <= 0.36 && r > 0.26 && vnoise(x, y, 0.5, 32.0) > 0.55
        },
        |_, _, _| 0.0,
    );
    t.capsule(&[BARK1, BARK2], [0.4, 0.0, 0.5], [0.6, 0.3, 0.75], 0.08);
    t
}

fn mushroom(seed: u64) -> Stamp {
    let sf = seed as f32;
    let mut t = Stamp::new(-0.5, 0.5, -0.5, 0.5, 0.0, 0.8);
    t.cyl(&[FLOWER_W], 0.0, 0.0, 0.12, 0.0, 0.4, |_, _, _| true, |_, _, _| 0.0);
    t.paint(
        &[FLOWER_R, FLOWER_R, FLOWER_R, FLOWER_W],
        -0.5,
        0.5,
        -0.5,
        0.5,
        0.3,
        0.8,
        |x, y, z| (x / 0.42).powi(2) + (y / 0.42).powi(2) + ((z - 0.3) / 0.35).powi(2) <= 1.0,
        |x, y, z| hsh(x, y, z, sf),
    );
    t
}

fn haybale() -> Stamp {
    let mut t = Stamp::new(-0.7, 0.7, -0.7, 0.7, 0.0, 1.3);
    let rr = |y: f32, z: f32| y.hypot(z - 0.62);
    t.paint(
        &[HAY, WHEAT2, HAY, WHEAT1],
        -0.6,
        0.6,
        -0.7,
        0.7,
        0.0,
        1.3,
        |_, y, z| rr(y, z) <= 0.62,
        |_, y, z| frac((z - 0.62).atan2(y) * 3.0 + rr(y, z) * 4.0) * 0.99,
    );
    t.paint(
        &[WHEAT2],
        -0.6,
        0.6,
        -0.7,
        0.7,
        0.0,
        1.3,
        |x, y, z| {
            let r = rr(y, z);
            r <= 0.62 && r > 0.52 && (x.abs() - 0.3).abs() < 0.05
        },
        |_, _, _| 0.0,
    );
    t
}

fn scarecrow() -> Stamp {
    let mut t = Stamp::new(-1.0, 1.0, -0.4, 0.4, -0.1, 2.7);
    t.fill(TIMBER, -0.05, 0.05, -0.05, 0.05, -0.1, 2.0);
    t.fill(TIMBER, -0.9, 0.9, -0.05, 0.05, 1.5, 1.6);
    t.paint(&[CLOTH, CLOTH, TAIL], -0.3, 0.3, -0.15, 0.15, 0.9, 1.7, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.2, 9.0, 0.2, 40.0)
    });
    t.paint(&[CLOTH], -0.9, 0.9, -0.1, 0.1, 1.45, 1.65, |x, _, _| x.abs() > 0.3, |_, _, _| 0.0);
    t.paint(&[HAY], -0.95, 0.95, -0.1, 0.1, 1.45, 1.65, |x, y, z| x.abs() > 0.85 && hsh(x, y, z, 41.0) < 0.7, |_, _, _| 0.0);
    t.paint(&[HAY], -0.3, 0.3, -0.15, 0.15, 0.8, 0.9, |x, y, z| hsh(x, y, z, 42.0) < 0.6, |_, _, _| 0.0);
    t.ball(&[SKIN], 0.0, 0.0, 2.0, 0.28, 0.28, 0.28, 0.0, 0.0, |_, _, _| true, |_, _, _| 0.0);
    t.paint(&[BLACK], -0.2, 0.2, -0.3, -0.2, 2.0, 2.1, |x, _, _| x.abs() > 0.08, |_, _, _| 0.0);
    t.fill(ORANGE, -0.05, 0.05, -0.4, -0.25, 1.9, 2.0);
    t.cyl(&[WOOD2], 0.0, 0.0, 0.45, 2.2, 2.3, |_, _, _| true, |_, _, _| 0.0);
    t.cyl(&[WOOD2], 0.0, 0.0, 0.25, 2.3, 2.6, |_, _, _| true, |_, _, _| 0.0);
    t.cyl(&[TAIL], 0.0, 0.0, 0.27, 2.3, 2.4, |_, _, _| true, |_, _, _| 0.0);
    t
}

fn mailbox() -> Stamp {
    let mut t = Stamp::new(-0.3, 0.3, -0.4, 0.4, 0.0, 1.6);
    t.fill(TIMBER, -0.05, 0.05, -0.05, 0.05, 0.0, 1.1);
    t.paint(&[TAIL], -0.2, 0.2, -0.3, 0.3, 1.1, 1.5, |x, _, z| z < 1.3 || x.abs() < 0.2 - (z - 1.3) * 0.5, |_, _, _| 0.0);
    t.paint(&[WHITE], -0.2, 0.2, -0.3, -0.2, 1.1, 1.5, |x, _, z| z < 1.3 || x.abs() < 0.2 - (z - 1.3) * 0.5, |_, _, _| 0.0);
    t.fill(FLOWER_Y, 0.2, 0.3, 0.0, 0.1, 1.2, 1.6);
    t
}

fn woodpile() -> Stamp {
    let mut t = Stamp::new(-1.1, 1.1, -0.4, 0.4, 0.0, 1.2);
    t.paint(
        &[WOOD1, WOOD2, WOOD3, BARK1],
        -1.0,
        1.0,
        -0.3,
        0.3,
        0.0,
        1.0,
        |x, _, z| {
            let cx = frac(x / 0.2 + 0.5 * (z / 0.2).floor()) - 0.5;
            let cz = frac(z / 0.2) - 0.5;
            cx.hypot(cz) < 0.62 && z < 1.0 - 0.6 * (x.abs() - 0.6).max(0.0)
        },
        |x, _, z| hsh((x / 0.2 + 0.5 * (z / 0.2).floor()).floor(), (z / 0.2).floor(), 0.0, 44.0),
    );
    for px in [-1.1_f32, 1.0] {
        t.fill(TIMBER, px, px + 0.1, -0.1, 0.1, 0.0, 1.2);
    }
    t
}

fn flowerbed(len: f32, seed: f32) -> Stamp {
    let mut t = Stamp::new(0.0, len, 0.0, 0.8, 0.0, 0.8);
    t.paint(&[SOIL1, SOIL2], 0.0, len, 0.0, 0.8, 0.0, 0.1, |_, _, _| true, |x, y, z| hsh(x, y, z, 0.0));
    t.paint(
        &[STONE1, STONE3],
        0.0,
        len,
        0.0,
        0.8,
        0.0,
        0.2,
        |x, y, _| x < 0.1 || x > len - 0.1 || y < 0.1 || y > 0.7,
        |x, y, z| cell_val(x, y, z, 0.3, 0.3, 9.0, seed),
    );
    let hg = |x: f32, y: f32| 0.3 + (hsh(x, y, 0.0, seed) * 4.0).floor() * 0.1;
    let on = |x: f32, y: f32| hsh(x, y, 0.0, seed + 1.0) < 0.5 && x > 0.1 && x < len - 0.1 && y > 0.1 && y < 0.7;
    t.paint(&[LEAF1, LEAF2], 0.0, len, 0.0, 0.8, 0.1, 0.8, |x, y, z| on(x, y) && z < hg(x, y) - 0.1, |x, y, z| {
        hsh(x, y, z, 0.0)
    });
    t.paint(
        &[FLOWER_R, FLOWER_Y, FLOWER_W, FLOWER_P],
        0.0,
        len,
        0.0,
        0.8,
        0.1,
        0.8,
        |x, y, z| on(x, y) && z >= hg(x, y) - 0.1 && z < hg(x, y),
        |x, y, _| hsh(x, y, 0.0, seed + 2.0),
    );
    t
}

fn fence(len: f32, gate_posts: bool) -> Stamp {
    let mut t = Stamp::new(0.0, len, -0.1, 0.1, 0.0, 1.6);
    let n = (len / 2.0).round().max(1.0) as i32;
    for i in 0..=n {
        let px = ((i as f32 * len / n as f32) * 10.0).round() / 10.0;
        let px = px.min(len - 0.2);
        t.paint(&[TIMBER, WOOD2], px, px + 0.2, -0.1, 0.1, 0.0, 1.2, |_, _, _| true, |x, y, z| {
            cell_val(x, y, z, 9.0, 9.0, 0.3, i as f32)
        });
        t.fill(WOOD3, px, px + 0.2, -0.1, 0.1, 1.2, 1.3);
    }
    for z in [0.4_f32, 0.8] {
        t.paint(&[WOOD1, WOOD2, WOOD3], 0.0, len, 0.0, 0.1, z, z + 0.2, |_, _, _| true, |x, y, z| {
            cell_val(x, y, z, 2.0, 9.0, 9.0, z * 10.0)
        });
    }
    if gate_posts {
        t.fill(TIMBER, len - 0.2, len, -0.1, 0.1, 0.0, 1.6);
    }
    t
}

// ---------------------------------------------------------------- crops & pond

fn build_crops(world: &mut World) {
    // Wheat (32..43, 2..26)
    let seed = 81.0_f32;
    let row = |y: f32| (frac(y / 0.8) - 0.25).abs() < 0.13;
    let hg = |x: f32, y: f32| 0.7 + (hsh(x, y, 0.0, seed) * 4.0).floor() * 0.1 + (vnoise(x, y, 2.0, seed) * 2.0).round() * 0.1;
    let on = |x: f32, y: f32| row(y) && hsh(x, y, 1.0, seed) < 0.8;
    world_paint(
        world,
        &[WHEAT2, WHEAT2, LEAF_Y],
        32.0,
        43.0,
        2.0,
        26.0,
        0.1,
        1.3,
        |x, y, z| on(x, y) && z < hg(x, y) - 0.2,
        |x, y, _| hsh(x, y, 2.0, seed),
    );
    world_paint(
        world,
        &[WHEAT1, WHEAT3, WHEAT1],
        32.0,
        43.0,
        2.0,
        26.0,
        0.1,
        1.3,
        |x, y, z| on(x, y) && z >= hg(x, y) - 0.2 && z < hg(x, y),
        |x, y, z| hsh(x, y, z, 0.0),
    );

    // Cabbage (46.6..58.0, 2.0..15.4)
    let mut cab = Stamp::new(46.6, 58.0, 2.0, 15.4, 0.0, 0.8);
    let mut r = Rng::new(82);
    let mut y = (2.0_f32 / 0.8).ceil() * 0.8 + 0.2;
    while y < 15.4 - 0.3 {
        let mut x = 46.6 + 0.5;
        while x < 58.0 - 0.4 {
            if r.f32() < 0.93 {
                let rr = r.choice(&[0.2_f32, 0.25, 0.3]);
                let cx = ((x + r.uniform(-0.1, 0.1)) * 10.0).round() / 10.0;
                cab.ball(&[CABBAGE1, LEAF1, CABBAGE1], cx, y, 0.2, rr + 0.12, rr + 0.12, 0.12, 0.0, 0.0, |x, y, z| {
                    hsh(x, y, z, 82.0) < 0.75
                }, |x, y, z| hsh(x, y, z, 0.0));
                cab.ball(&[CABBAGE2, CABBAGE1, CABBAGE2], cx, y, 0.1 + rr, rr, rr, rr, 0.0, 0.0, |_, _, _| true, |x, y, z| {
                    hsh(x, y, z, 0.0)
                });
            }
            x += 0.8;
        }
        y += 0.8;
    }
    cab.place(world, 0.0, 0.0, 0.0, 0);

    // Pumpkins (46.6..58.0, 16.4..26.0)
    let mut pmp = Stamp::new(46.6, 58.0, 16.4, 26.0, 0.0, 0.9);
    let mut r = Rng::new(83);
    pmp.paint(
        &[LEAF1, LEAF3, LEAF2],
        46.6,
        58.0,
        16.4,
        26.0,
        0.0,
        0.2,
        |x, y, z| vnoise(x, y, 0.5, 83.0) > 0.52 && hsh(x, y, z, 83.0) < 0.55 - z * 2.0,
        |x, y, z| hsh(x, y, z, 0.0),
    );
    for _ in 0..46 {
        let cx = (r.uniform(46.6 + 0.6, 58.0 - 0.6) * 10.0).round() / 10.0;
        let cy = (r.uniform(16.4 + 0.6, 26.0 - 0.6) * 10.0).round() / 10.0;
        let rr = r.choice(&[0.2_f32, 0.3, 0.3, 0.4]);
        pmp.ball(
            &[PUMPKIN, PUMPKIN2],
            cx,
            cy,
            rr * 0.8,
            rr,
            rr,
            rr * 0.8,
            0.0,
            0.0,
            |_, _, _| true,
            |x, y, _| frac((y - cy).atan2(x - cx) * 4.0 / PI),
        );
        pmp.fill(LEAF3, cx - 0.05, cx + 0.05, cy - 0.05, cy + 0.05, rr * 1.6 - 0.05, rr * 1.6 + 0.15);
    }
    pmp.place(world, 0.0, 0.0, 0.0, 0);
}

fn build_pond(world: &mut World) {
    let (x0, x1, y0, y1) = (POND.0 - 5.6, POND.0 + 5.6, POND.1 - 4.4, POND.1 + 4.4);
    world_paint(
        world,
        &[WATER, WATER, WATER2],
        x0,
        x1,
        y0,
        y1,
        -0.2,
        -0.1,
        |x, y, _| pond_d(x, y, 0.0) < 1.0,
        |x, y, _| vnoise(x, y, 0.8, 25.0).clamp(0.0, 0.999),
    );
    // Lily pads & water lilies
    let mut lilies = Stamp::new(x0, x1, y0, y1, -0.2, 0.2);
    let mut r = Rng::new(5);
    for i in 0..14 {
        let a = r.uniform(0.0, TAU);
        let d = r.uniform(0.1, 0.75);
        let cx = ((POND.0 + a.cos() * d * POND.2) * 10.0).round() / 10.0;
        let cy = ((POND.1 + a.sin() * d * POND.3) * 10.0).round() / 10.0;
        let rr = r.choice(&[0.2_f32, 0.3]);
        lilies.cyl(
            &[LEAF2, LEAF1],
            cx,
            cy,
            rr,
            -0.1,
            0.0,
            |x, y, _| !(x > cx && (y - cy).abs() < 0.08),
            |x, y, z| hsh(x, y, z, 0.0),
        );
        if i % 3 == 0 {
            let fl = if i % 2 == 0 { FLOWER_P } else { FLOWER_W };
            lilies.fill(fl, cx - 0.1, cx, cy - 0.1, cy, 0.0, 0.1);
        }
    }
    lilies.place(world, 0.0, 0.0, 0.0, 0);

    // Reeds around the pond edge
    let band = |x: f32, y: f32| {
        let pd = pond_d(x, y, 0.0);
        pd > 0.9 && pd < 1.08 && vnoise(x, y, 1.6, 26.0) > 0.5
    };
    let hg = |x: f32, y: f32| 0.6 + (hsh(x, y, 0.0, 27.0) * 6.0).floor() * 0.1;
    let on = |x: f32, y: f32| band(x, y) && hsh(x, y, 1.0, 27.0) < 0.3;
    world_paint(
        world,
        &[LEAF3, LEAF1, GRASS3],
        x0,
        x1,
        y0,
        y1,
        -0.2,
        1.5,
        |x, y, z| on(x, y) && z < hg(x, y) - 0.2,
        |x, y, _| hsh(x, y, 2.0, 27.0),
    );
    world_paint(
        world,
        &[TIMBER, LEAF3, TIMBER],
        x0,
        x1,
        y0,
        y1,
        -0.2,
        1.5,
        |x, y, z| on(x, y) && z >= hg(x, y) - 0.2 && z < hg(x, y),
        |x, y, _| hsh(x, y, 3.0, 27.0),
    );
}

// ---------------------------------------------------------------- full world assembly

/// Fills an empty world with the complete voxel farm world.
pub fn build(world: &mut World) {
    build_terrain(world);

    // Farmhouse section
    house().place(world, HOUSE_M.0, HOUSE_M.1, 0.0, 0);
    flowerbed(2.2, 51.0).place(world, HOUSE_M.0 - 4.5, HOUSE_M.1 - 4.4, 0.0, 0);
    flowerbed(2.2, 52.0).place(world, HOUSE_M.0 + 2.3, HOUSE_M.1 - 4.4, 0.0, 0);
    woodpile().place(world, HOUSE_M.0 + 5.2, HOUSE_M.1 + 1.0, 0.0, 90);
    mailbox().place(world, 25.2, 15.0, 0.0, 0);
    well().place(world, WELL_M.0, WELL_M.1, 0.0, 0);

    let apple = [leafy(60, LeafyKind::Apple), leafy(61, LeafyKind::Apple)];
    for (i, &(x, y)) in [(20.0, 22.5), (23.0, 25.0), (19.0, 25.8), (22.6, 20.2)].iter().enumerate() {
        apple[i % 2].place(world, x, y, 0.0, 90 * i as i32);
    }
    leafy(70, LeafyKind::Oak).place(world, 3.6, 9.0, 0.0, 0);
    leafy(71, LeafyKind::Birch).place(world, 2.6, 25.0, 0.0, 0);

    // Barnyard section
    barn().place(world, BARN_M.0, BARN_M.1, 0.0, 0);
    silo().place(world, SILO_M.0, SILO_M.1, 0.0, 0);
    let bale = haybale();
    for &(x, y, rot) in &[
        (24.2, 2.2, 0),
        (24.4, 9.6, 90),
        (22.9, 10.6, 0),
        (45.0, 23.6, 90),
        (44.4, 4.6, 0),
    ] {
        bale.place(world, x, y, 0.0, rot);
    }
    for (a, b) in [((0.6_f32, 0.6_f32), (25.4_f32, 0.6_f32)), ((0.6, 0.6), (0.6, 27.4))] {
        let len = (((b.0 - a.0).abs()).max((b.1 - a.1).abs()) * 10.0).round() / 10.0;
        let rot = if (b.0 - a.0).abs() > 0.01 { 0 } else { 90 };
        fence(len, false).place(world, a.0, a.1, 0.0, rot);
    }

    // Field section
    build_crops(world);
    scarecrow().place(world, 38.0, 14.0, 0.1, 0);
    for (a, b, gp) in [
        ((30.6_f32, 0.6_f32), (59.4_f32, 0.6_f32), false),
        ((30.6, 27.4), (59.4, 27.4), false),
        ((59.4, 0.6), (59.4, 27.4), false),
        ((30.6, 0.6), (30.6, 10.6), true),
        ((30.6, 15.4), (30.6, 27.4), false),
    ] {
        let len = (((b.0 - a.0).abs()).max((b.1 - a.1).abs()) * 10.0).round() / 10.0;
        let rot = if (b.0 - a.0).abs() > 0.01 { 0 } else { 90 };
        fence(len, gp).place(world, a.0, a.1, 0.0, rot);
    }

    // Forest section
    build_pond(world);
    let pines: Vec<Stamp> = (0..4).map(|i| pine(100 + i)).collect();
    let oaks: Vec<Stamp> = (0..3).map(|i| leafy(110 + i, LeafyKind::Oak)).collect();
    let birches: Vec<Stamp> = (0..3).map(|i| leafy(120 + i, LeafyKind::Birch)).collect();
    let bushes: Vec<Stamp> = (0..3).map(|i| bush(130 + i)).collect();
    let rocks: Vec<Stamp> = (0..4).map(|i| rock(140 + i)).collect();
    let mushrooms: Vec<Stamp> = (0..2).map(|i| mushroom(150 + i)).collect();
    let log_stamp = fallen_log();

    let mut r = Rng::new(7);
    let mut pts: Vec<(f32, f32)> = Vec::new();
    let is_free = |pts: &[(f32, f32)], x: f32, y: f32, gap: f32| {
        if (x - path_x(y)).abs() < 2.3 || pond_d(x, y, 1.6) < 1.0 {
            return false;
        }
        pts.iter().all(|&(px, py)| (x - px).powi(2) + (y - py).powi(2) > gap * gap)
    };

    let mut placed_trees = 0;
    let mut tries = 0;
    while placed_trees < 52 && tries < 6000 {
        tries += 1;
        let x = (r.uniform(1.6, 58.4) * 10.0).round() / 10.0;
        let y = (r.uniform(29.8, 42.8) * 10.0).round() / 10.0;
        if !is_free(&pts, x, y, 3.4) {
            continue;
        }
        pts.push((x, y));
        placed_trees += 1;
        let roll = r.f32();
        let stamp = if roll < 0.50 {
            &pines[r.range_usize(0, pines.len() - 1)]
        } else if roll < 0.78 {
            &oaks[r.range_usize(0, oaks.len() - 1)]
        } else {
            &birches[r.range_usize(0, birches.len() - 1)]
        };
        let z = (forest_h(x, y) - 0.1).max(0.0);
        let rot = 90 * r.range_usize(0, 3) as i32;
        stamp.place(world, x, y, z, rot);
    }

    let small_groups: [(&[Stamp], usize, f32, bool); 4] = [
        (&bushes, 14, 1.5, true),
        (&rocks, 10, 1.6, true),
        (&mushrooms, 12, 0.9, false),
        (std::slice::from_ref(&log_stamp), 3, 2.0, true),
    ];
    for &(stamps, count, gap, sink) in &small_groups {
        let mut c = 0;
        let mut t = 0;
        while c < count && t < 3000 {
            t += 1;
            let x = (r.uniform(1.2, 58.8) * 10.0).round() / 10.0;
            let y = (r.uniform(29.2, 43.2) * 10.0).round() / 10.0;
            if !is_free(&pts, x, y, gap) {
                continue;
            }
            pts.push((x, y));
            c += 1;
            let z = (forest_h(x, y) - if sink { 0.1 } else { 0.0 }).max(0.0);
            let rot = 90 * r.range_usize(0, 3) as i32;
            stamps[r.range_usize(0, stamps.len() - 1)].place(world, x, y, z, rot);
        }
    }

    for (i, &(x, y)) in [(40.6_f32, 33.6_f32), (51.4, 37.6), (49.0, 32.4)].iter().enumerate() {
        rocks[i].place(world, x, y, 0.0, 90 * i as i32);
    }
    bushes[0].place(world, 12.6, 22.6, 0.0, 0);
    bushes[1].place(world, 3.2, 15.2, 0.0, 0);
    rocks[1].place(world, 11.4, 10.6, 0.0, 0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_engine::Palette;

    fn yard() -> (World, Palette) {
        let mut palette = Palette::new();
        setup_palette(&mut palette);
        let mut world = World::new(WORLD_CHUNKS);
        build(&mut world);
        (world, palette)
    }

    fn count(world: &World, wanted: &[Voxel]) -> usize {
        let s = world.size();
        let mut n = 0;
        for y in 0..s.y {
            for z in 0..s.z {
                for x in 0..s.x {
                    n += wanted.contains(&world.get(IVec3::new(x, y, z))) as usize;
                }
            }
        }
        n
    }

    #[test]
    fn everything_in_the_farm_is_built() {
        let (w, _) = yard();
        assert!(count(&w, &[BARN1, BARN2, BARN3]) > 15_000, "barn walls");
        assert!(count(&w, &[PLASTER, PLASTER2]) > 10_000, "house walls");
        assert!(count(&w, &[METAL, METAL2]) > 5_000, "silo");
        assert!(count(&w, &[WHEAT1, WHEAT2, WHEAT3]) > 15_000, "wheat");
        assert!(count(&w, &[CABBAGE1, CABBAGE2]) > 5_000, "cabbage");
        assert!(count(&w, &[PUMPKIN, PUMPKIN2]) > 1_000, "pumpkins");
        assert!(count(&w, &[WATER, WATER2]) > 2_000, "pond");
        assert!(count(&w, &[PINE1, PINE2, PINE3, LEAF1, LEAF2, LEAF3]) > 100_000, "forest");
    }

    #[test]
    fn start_positions_are_clear() {
        let (w, _) = yard();
        let half = Vec3::new(2.5, 9.0, 2.5);
        assert!(!voxel_engine::overlaps_solid(&w, player_start(), half));
        assert!(voxel_engine::overlaps_solid(&w, player_start() - Vec3::Y * 0.2, half));
        let t = tractor_start();
        assert!(!voxel_engine::overlaps_solid(&w, t + Vec3::Y * 15.5, Vec3::new(12.0, 15.0, 19.0)));
    }

    #[test]
    fn the_same_yard_every_time() {
        let (a, _) = yard();
        let (b, _) = yard();
        let s = a.size();
        for y in (0..s.y).step_by(5) {
            for z in (0..s.z).step_by(5) {
                for x in (0..s.x).step_by(5) {
                    assert_eq!(a.get(IVec3::new(x, y, z)), b.get(IVec3::new(x, y, z)));
                }
            }
        }
    }

    #[test]
    fn trees_and_bushes_have_no_floating_voxels() {
        let stamps = [
            pine(100),
            leafy(110, LeafyKind::Oak),
            leafy(60, LeafyKind::Apple),
            leafy(120, LeafyKind::Birch),
            bush(130),
        ];
        for mut s in stamps {
            let before = s.data.iter().filter(|&&v| v != EMPTY).count();
            assert!(before > 50, "stamp unexpectedly empty: {before}");
            s.prune_to_base();
            let after = s.data.iter().filter(|&&v| v != EMPTY).count();
            assert_eq!(before, after, "disconnected floating voxels remained");
        }
    }
}
