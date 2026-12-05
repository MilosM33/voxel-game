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

    // ---- Farmhouse interior furniture & cozy details ----
    // Stone hearth & fireplace under chimney
    h.paint(&[STONE1, STONE2, STONE3], -3.6, -2.2, 0.4, 1.8, 0.5, 3.3, |_, _, _| true, |x, y, z| {
        cell_val(x, y, z, 0.3, 0.3, 0.2, 101.0)
    });
    h.fill(EMPTY, -3.3, -2.2, 0.7, 1.5, 0.6, 1.5); // firebox
    h.fill(COAL, -3.2, -2.5, 0.8, 1.4, 0.6, 0.75);
    h.paint(&[EMBER, ORANGE, COAL], -3.1, -2.6, 0.85, 1.35, 0.7, 0.95, |x, y, z| hsh(x, y, z, 102.0) < 0.6, |x, y, z| hsh(x, y, z, 103.0));
    h.fill(TIMBER, -3.7, -2.1, 0.3, 1.9, 1.6, 1.75); // mantel shelf
    h.fill(LANTERN_GLOW, -2.3, -2.2, 0.6, 0.7, 1.75, 2.0); // mantel candle

    // Woven living-room rug
    h.paint(&[FABRIC_R, FABRIC_W, FABRIC_B], -1.8, 1.4, -2.2, 0.4, 0.5, 0.6, |_, _, _| true, |x, y, _| {
        let border = x < -1.5 || x > 1.1 || y < -1.9 || y > 0.1;
        if border { 0.45 } else if ((x * 5.0).floor() as i32 + (y * 5.0).floor() as i32).rem_euclid(2) == 0 { 0.1 } else { 0.85 }
    });

    // Dining table + 4 chairs + plates & candle
    h.fill(WOOD_DARK, -1.0, 0.8, -1.5, -0.3, 1.2, 1.3);
    for &(lx, ly) in &[(-0.9_f32, -1.4_f32), (0.6, -1.4), (-0.9, -0.5), (0.6, -0.5)] {
        h.fill(WOOD_DARK, lx, lx + 0.15, ly, ly + 0.15, 0.5, 1.2);
    }
    h.fill(WHITE, -0.7, -0.4, -1.1, -0.8, 1.3, 1.4);
    h.fill(WHITE, 0.2, 0.5, -1.1, -0.8, 1.3, 1.4);
    h.fill(LANTERN_GLOW, -0.15, -0.05, -0.95, -0.85, 1.3, 1.55);
    for &(cx, cy, back_y) in &[
        (-0.7_f32, -1.95_f32, -2.05_f32),
        (0.2, -1.95, -2.05),
        (-0.7, -0.05, 0.15),
        (0.2, -0.05, 0.15),
    ] {
        h.fill(WOOD2, cx, cx + 0.4, cy, cy + 0.3, 0.9, 1.0);
        h.fill(WOOD_DARK, cx, cx + 0.1, cy, cy + 0.1, 0.5, 0.9);
        h.fill(WOOD_DARK, cx + 0.3, cx + 0.4, cy + 0.2, cy + 0.3, 0.5, 0.9);
        h.fill(WOOD2, cx, cx + 0.4, back_y, back_y + 0.1, 1.0, 1.5);
    }

    // Bed in NE corner + bedside nightstand
    h.fill(WOOD_DARK, 1.9, 4.1, 1.2, 3.1, 0.5, 0.9);
    h.fill(WOOD_DARK, 3.9, 4.1, 1.2, 3.1, 0.9, 1.6); // headboard
    h.fill(FABRIC_W, 2.0, 3.9, 1.3, 3.0, 0.9, 1.15); // mattress
    h.paint(&[FABRIC_B, FABRIC_W], 2.0, 3.3, 1.3, 3.0, 1.1, 1.25, |_, _, _| true, |x, y, _| {
        if ((x * 2.5).floor() as i32 + (y * 2.5).floor() as i32).rem_euclid(2) == 0 { 0.1 } else { 0.8 }
    });
    h.fill(WHITE, 3.4, 3.85, 1.5, 2.8, 1.15, 1.35); // pillows
    h.fill(WOOD2, 3.5, 4.1, 0.4, 1.0, 0.5, 1.1); // nightstand
    h.fill(LANTERN_GLOW, 3.7, 3.9, 0.6, 0.8, 1.1, 1.35);

    // Bookshelf / pantry on north wall
    h.fill(WOOD_DARK, -1.5, 1.1, 2.7, 3.3, 0.5, 2.7);
    for sz in [0.9_f32, 1.5, 2.1] {
        h.fill(EMPTY, -1.35, 0.95, 2.7, 3.15, sz, sz + 0.45);
        h.paint(
            &[FABRIC_R, FABRIC_B, TERRACOTTA, LEAF2, WHEAT1, FABRIC_G],
            -1.3,
            0.9,
            2.75,
            3.15,
            sz,
            sz + 0.35,
            |x, _, _| frac(x / 0.25) < 0.78,
            |x, _, z| hsh((x * 4.0).floor(), z, 0.0, 104.0),
        );
    }

    // Kitchen counter & copper sink along west wall
    h.fill(WOOD1, -4.2, -3.5, -2.8, -0.5, 0.5, 1.3);
    h.fill(STONE3, -4.2, -3.45, -2.8, -0.5, 1.3, 1.4);
    h.fill(COPPER, -4.05, -3.6, -2.1, -1.3, 1.25, 1.4);
    h.fill(WATER, -4.0, -3.65, -2.0, -1.4, 1.3, 1.4);

    // Ceiling joists & attic loft deck with ladder and crates
    for bx_pos in [-3.0_f32, -1.5, 0.0, 1.5, 3.0] {
        h.fill(TIMBER, bx_pos - 0.1, bx_pos + 0.1, -d + 0.2, d - 0.2, 3.25, 3.45);
    }
    h.paint(&[WOOD1, WOOD2], 0.8, w - 0.2, -d + 0.2, d - 0.2, 3.45, 3.6, |_, _, _| true, |x, y, z| cell_val(x, y, z, 0.3, 4.0, 1.0, 105.0));
    // Ladder up to attic
    h.fill(WOOD_DARK, 0.65, 0.8, -2.6, -2.5, 0.5, 3.6);
    h.fill(WOOD_DARK, 0.65, 0.8, -1.9, -1.8, 0.5, 3.6);
    h.paint(&[WOOD2], 0.65, 0.8, -2.5, -1.9, 0.8, 3.4, |_, _, z| frac(z / 0.35) < 0.3, |_, _, _| 0.0);
    // Attic crates
    h.fill(WOOD2, 2.2, 3.2, -2.4, -1.4, 3.6, 4.4);
    h.fill(WOOD3, 2.4, 3.1, -1.2, -0.5, 3.6, 4.2);

    // ---- Exterior porch bench, terracotta pots, copper gutters & rain barrel ----
    h.fill(WOOD2, -1.85, -0.95, -4.7, -4.1, 0.8, 0.9);
    h.fill(WOOD_DARK, -1.8, -1.0, -4.7, -4.1, 0.4, 0.8);
    h.fill(WOOD2, -1.85, -0.95, -4.7, -4.6, 0.9, 1.35);
    // Terracotta flower pots flanking porch stairs
    for px in [-1.1_f32, 0.8] {
        h.fill(TERRACOTTA, px, px + 0.3, -5.3, -5.0, 0.2, 0.55);
        h.paint(&[LEAF2, FLOWER_R, FLOWER_Y], px, px + 0.3, -5.3, -5.0, 0.55, 0.85, |x, y, z| hsh(x, y, z, 106.0) < 0.65, |x, y, z| hsh(x, y, z, 107.0));
    }
    // Copper eaves gutter & downspout into wooden rain barrel at SE corner
    h.fill(COPPER_PATINA, -w - 0.3, w + 0.3, -d - 0.5, -d - 0.35, 3.0, 3.15);
    h.fill(COPPER_PATINA, w + 0.1, w + 0.25, -d - 0.35, -d - 0.2, 1.0, 3.1);
    h.cyl(&[WOOD2, WOOD_DARK], w + 0.35, -d - 0.15, 0.4, 0.0, 0.95, |_, _, _| true, |_, _, z| if (z - 0.25).abs() < 0.06 || (z - 0.75).abs() < 0.06 { 0.9 } else { 0.1 });
    h.cyl(&[WATER2], w + 0.35, -d - 0.15, 0.3, 0.85, 0.95, |_, _, _| true, |_, _, _| 0.0);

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

    // ---- Barn interior: hayloft deck, ladder, stalls, workbench, lanterns & rafters ----
    // Support posts & loft floor on west half
    for &(px, py) in &[(-0.5_f32, -3.5_f32), (-0.5, -1.4), (-0.5, 1.4), (-0.5, 3.5)] {
        b.fill(TIMBER, px - 0.1, px + 0.1, py - 0.1, py + 0.1, 0.1, 3.5);
    }
    b.paint(&[WOOD1, WOOD2], -w + 0.2, -0.4, -d + 0.2, d - 0.2, 3.4, 3.6, |_, _, _| true, |x, y, z| cell_val(x, y, z, 0.3, 4.0, 1.0, 111.0));
    // Loft safety railing & stacked loft hay bales
    b.fill(WOOD2, -0.5, -0.4, -1.4, 3.6, 4.2, 4.35);
    b.paint(&[HAY, WHEAT1, WHEAT2], -4.5, -1.0, -3.4, 2.8, 3.6, 4.8, |x, y, z| {
        (x < -2.4 || y > 0.6) && (z < 4.3 || hsh(x, y, z, 112.0) < 0.7)
    }, |x, y, z| hsh(x, y, z, 113.0));
    // Wooden ladder up to hayloft
    b.fill(WOOD_DARK, -0.4, -0.25, -2.5, -2.4, 0.1, 3.6);
    b.fill(WOOD_DARK, -0.4, -0.25, -1.8, -1.7, 0.1, 3.6);
    b.paint(&[WOOD2], -0.4, -0.25, -2.4, -1.8, 0.4, 3.4, |_, _, z| frac(z / 0.35) < 0.28, |_, _, _| 0.0);

    // Three animal stalls along the south wall with feed troughs & straw
    for sx in [-2.6_f32, -0.4, 1.8] {
        b.fill(TIMBER, sx, sx + 0.15, -d + 0.2, -1.6, 0.1, 1.6);
        b.fill(WOOD2, sx + 0.15, sx + 1.8, -1.75, -1.6, 0.5, 1.3);
        b.fill(WOOD_DARK, sx + 0.3, sx + 1.7, -d + 0.3, -d + 0.9, 0.4, 0.85);
        b.fill(HAY, sx + 0.4, sx + 1.6, -d + 0.4, -d + 0.8, 0.75, 0.95);
    }

    // North-wall workshop bench, iron anvil & stacked barrels/crates
    b.fill(WOOD_DARK, 0.8, 3.6, 2.9, 3.8, 0.1, 1.0);
    b.fill(WOOD3, 0.75, 3.65, 2.85, 3.8, 1.0, 1.15);
    b.fill(BLACK, 1.4, 2.0, 3.1, 3.5, 1.15, 1.55); // anvil
    b.fill(STEEL, 1.3, 2.1, 3.15, 3.45, 1.45, 1.6);
    b.cyl(&[WOOD2, RUST1], 4.0, 3.1, 0.4, 0.1, 1.1, |_, _, _| true, |_, _, z| if (z - 0.35).abs() < 0.06 || (z - 0.85).abs() < 0.06 { 0.9 } else { 0.1 });
    b.fill(WOOD1, 3.6, 4.5, -3.5, -2.6, 0.1, 0.95);
    b.fill(WOOD3, 3.7, 4.4, -3.4, -2.7, 0.95, 1.65);

    // Roof rafters & hanging warm barn lanterns
    for rx in [-3.2_f32, -1.6, 0.0, 1.6, 3.2] {
        b.fill(TIMBER, rx - 0.1, rx + 0.1, -2.8, 2.8, 5.4, 5.6);
    }
    for lx in [-1.6_f32, 1.6] {
        b.fill(BLACK, lx - 0.05, lx + 0.05, -0.05, 0.05, 4.3, 5.4);
        b.fill(LANTERN_GLOW, lx - 0.15, lx + 0.15, -0.15, 0.15, 3.9, 4.3);
        b.fill(BLACK, lx - 0.2, lx + 0.2, -0.2, 0.2, 4.3, 4.4);
        b.fill(BLACK, lx - 0.2, lx + 0.2, -0.2, 0.2, 3.8, 3.9);
    }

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

// ---------------------------------------------------------------- dense structures & farmyard props

/// Tall timber trestle water-tower with iron-hooped stave tank, conical roof, and 4-blade windmill rotor.
fn windmill_tower() -> Stamp {
    let mut w = Stamp::new(-2.2, 2.2, -2.2, 2.2, 0.0, 11.4);
    // Stone footings at 4 corners
    for sx in [-1.0_f32, 1.0] {
        for sy in [-1.0_f32, 1.0] {
            w.paint(
                &[STONE1, STONE2, STONE3],
                sx * 1.4 - 0.35,
                sx * 1.4 + 0.35,
                sy * 1.4 - 0.35,
                sy * 1.4 + 0.35,
                0.0,
                0.5,
                |_, _, _| true,
                |x, y, z| cell_val(x, y, z, 0.3, 0.3, 0.2, 201.0),
            );
            // Tapered corner legs from z=0.4 up to platform z=5.2
            w.capsule(&[TIMBER, WOOD_DARK], [sx * 1.4, sy * 1.4, 0.4], [sx * 0.95, sy * 0.95, 5.2], 0.16);
        }
    }
    // Horizontal cross-braces & diagonal X-bracing on all 4 sides
    for &z in &[1.8_f32, 3.5, 5.0] {
        let r = 1.4 - (z - 0.4) * (0.45 / 4.8);
        w.capsule(&[WOOD2], [-r, -r, z], [r, -r, z], 0.10);
        w.capsule(&[WOOD2], [-r, r, z], [r, r, z], 0.10);
        w.capsule(&[WOOD2], [-r, -r, z], [-r, r, z], 0.10);
        w.capsule(&[WOOD2], [r, -r, z], [r, r, z], 0.10);
    }
    for (z0, z1) in [(0.6_f32, 1.8_f32), (1.8, 3.5), (3.5, 5.0)] {
        let r0 = 1.4 - (z0 - 0.4) * (0.45 / 4.8);
        let r1 = 1.4 - (z1 - 0.4) * (0.45 / 4.8);
        w.capsule(&[WOOD1], [-r0, -r0, z0], [r1, -r1, z1], 0.08);
        w.capsule(&[WOOD1], [r0, r0, z0], [-r1, r1, z1], 0.08);
        w.capsule(&[WOOD1], [-r0, -r0, z0], [-r1, r1, z1], 0.08);
        w.capsule(&[WOOD1], [r0, r0, z0], [r1, -r1, z1], 0.08);
    }
    // Wooden platform deck & safety railing
    w.paint(&[WOOD1, WOOD2, WOOD3], -1.45, 1.45, -1.45, 1.45, 5.1, 5.35, |_, _, _| true, |x, y, z| cell_val(x, y, z, 0.25, 3.0, 1.0, 202.0));
    // Ladder up the east side
    w.fill(WOOD_DARK, 1.25, 1.4, -0.35, -0.25, 0.4, 5.2);
    w.fill(WOOD_DARK, 1.25, 1.4, 0.25, 0.35, 0.4, 5.2);
    w.paint(&[WOOD2], 1.25, 1.4, -0.3, 0.3, 0.6, 5.0, |_, _, z| frac(z / 0.35) < 0.28, |_, _, _| 0.0);

    // Cylindrical wooden stave water tank with rusted iron hoops
    w.cyl(&[WOOD1, WOOD2, WOOD3], 0.0, 0.0, 1.25, 5.35, 7.6, |x, y, _| x.hypot(y) >= 1.0, |x, y, _| hsh((y.atan2(x) * 6.0).floor(), 0.0, 0.0, 203.0));
    w.cyl(&[WATER, WATER2], 0.0, 0.0, 1.0, 5.4, 7.2, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 204.0));
    for &hz in &[5.7_f32, 6.4, 7.1] {
        w.cyl(&[RUST1, BLACK], 0.0, 0.0, 1.32, hz, hz + 0.14, |x, y, _| x.hypot(y) >= 1.2, |x, y, z| hsh(x, y, z, 205.0));
    }
    // Conical copper-patina roof
    w.paint(
        &[COPPER_PATINA, SLATE1, COPPER_PATINA],
        -1.5,
        1.5,
        -1.5,
        1.5,
        7.6,
        9.1,
        |x, y, z| {
            let r = 1.45 * (1.0 - (z - 7.6) / 1.5).max(0.0);
            x.hypot(y) <= r
        },
        |x, y, z| hsh((y.atan2(x) * 4.0).floor(), (z * 3.0).floor(), 0.0, 206.0),
    );
    // Windmill mast, hub, tail vane & 4 slatted blades facing east (+X)
    w.fill(BLACK, -0.1, 0.1, -0.1, 0.1, 8.9, 9.7);
    w.fill(STEEL, -1.3, 1.3, -0.15, 0.15, 9.55, 9.85);
    // Tail vane on west (-X)
    w.fill(BARN1, -1.9, -1.1, -0.05, 0.05, 9.3, 10.1);
    w.fill(WHITE, -1.8, -1.2, -0.05, 0.05, 9.55, 9.85);
    // 4 blades on east face (x = 1.25..1.45)
    for (dy, dz) in [(0.0_f32, 1.0_f32), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0)] {
        w.capsule(&[TIMBER], [1.3, 0.0, 9.7], [1.3, dy * 1.7, 9.7 + dz * 1.7], 0.08);
        if dy.abs() > 0.5 {
            let y0 = if dy > 0.0 { 0.4 } else { -1.7 };
            let y1 = if dy > 0.0 { 1.7 } else { -0.4 };
            w.paint(&[FABRIC_W, WOOD_PALE], 1.25, 1.42, y0, y1, 9.7, 10.2, |_, y, _| frac(y / 0.25) < 0.72, |_, y, _| frac(y / 0.25));
        } else {
            let z0 = if dz > 0.0 { 10.1 } else { 8.0 };
            let z1 = if dz > 0.0 { 11.35 } else { 9.3 };
            w.paint(&[FABRIC_W, WOOD_PALE], 1.25, 1.42, 0.0, 0.5, z0, z1, |_, _, z| frac(z / 0.25) < 0.72, |_, _, z| frac(z / 0.25));
        }
    }
    w
}

/// Wooden chicken coop on stilts with pitched shingle roof, ramp, fenced pen, and voxel chickens.
fn chicken_coop() -> Stamp {
    let mut c = Stamp::new(-2.0, 2.0, -1.4, 1.4, 0.0, 2.6);
    // Coop stilts & raised floor on west side
    for &(px, py) in &[(-1.8_f32, -1.1_f32), (-0.4, -1.1), (-1.8, 0.9), (-0.4, 0.9)] {
        c.fill(TIMBER, px, px + 0.15, py, py + 0.15, 0.0, 0.65);
    }
    c.fill(WOOD2, -1.85, -0.25, -1.15, 1.05, 0.6, 0.75);
    // Coop walls (hollow interior)
    c.paint(&[WOOD1, WOOD3], -1.8, -0.3, -1.1, 1.0, 0.75, 1.85, |x, y, _| x < -1.65 || x > -0.45 || y < -0.95 || y > 0.85, |x, y, _| cell_val(x, y, 0.0, 0.25, 0.25, 1.0, 210.0));
    // Coop doorway & inclined wooden ramp down to pen
    c.fill(EMPTY, -0.5, -0.25, -0.35, 0.25, 0.75, 1.45);
    c.capsule(&[WOOD3], [-0.3, -0.05, 0.7], [0.55, -0.05, 0.1], 0.16);
    // Nesting box protruding on north side
    c.fill(WOOD2, -1.5, -0.6, 1.0, 1.35, 0.8, 1.35);
    c.fill(ROOF2, -1.55, -0.55, 0.95, 1.4, 1.35, 1.5);
    // Pitched shingle roof
    let rz = |y: f32| 1.8 + (1.2 - y.abs()).max(0.0) * 0.55;
    c.paint(&[ROOF1, ROOF2, ROOF3], -2.0, -0.1, -1.3, 1.2, 1.7, 2.6, |_, y, z| z >= rz(y) && z < rz(y) + 0.2, |x, y, _| hsh((x * 3.0).floor(), (y * 3.0).floor(), 0.0, 211.0));
    // Fenced chicken run on east side (x: -0.2..1.9, y: -1.2..1.1)
    for &(px, py) in &[(-0.2_f32, -1.2_f32), (0.85, -1.2), (1.8, -1.2), (1.8, 0.0), (1.8, 1.0), (0.85, 1.0), (-0.2, 1.0)] {
        c.fill(TIMBER, px, px + 0.15, py, py + 0.15, 0.0, 1.05);
    }
    for &z in &[0.35_f32, 0.85] {
        c.fill(WOOD1, -0.2, 1.9, -1.2, -1.1, z, z + 0.1);
        c.fill(WOOD1, -0.2, 1.9, 1.0, 1.1, z, z + 0.1);
        c.fill(WOOD1, 1.8, 1.9, -1.2, 1.1, z, z + 0.1);
    }
    // Straw bedding & water dish
    c.paint(&[HAY, WHEAT2], -0.1, 1.7, -1.0, 0.9, 0.0, 0.1, |x, y, _| hsh(x, y, 0.0, 212.0) < 0.45, |x, y, _| hsh(x, y, 0.0, 213.0));
    c.fill(METAL2, 1.1, 1.5, -0.8, -0.4, 0.0, 0.2);
    c.fill(WATER2, 1.15, 1.45, -0.75, -0.45, 0.1, 0.22);
    // Cute voxel chickens!
    for &(cx, cy, body) in &[(0.5_f32, 0.4_f32, WHITE), (1.2, 0.2, WOOD3), (0.8, -0.5, WHITE)] {
        c.fill(body, cx - 0.15, cx + 0.15, cy - 0.1, cy + 0.1, 0.15, 0.4);
        c.fill(ORANGE, cx - 0.05, cx + 0.05, cy - 0.05, cy + 0.05, 0.0, 0.15); // legs
        c.fill(body, cx + 0.1, cx + 0.25, cy - 0.08, cy + 0.08, 0.35, 0.55); // head
        c.fill(RED, cx + 0.14, cx + 0.24, cy - 0.05, cy + 0.05, 0.55, 0.65); // comb
        c.fill(SUNFLOWER, cx + 0.24, cx + 0.34, cy - 0.05, cy + 0.05, 0.4, 0.48); // beak
    }
    c
}

/// Classic wooden farm hay wagon with spoked wheels, slatted bed, hitch shafts, hay bales & crates.
fn farm_wagon() -> Stamp {
    let mut g = Stamp::new(-2.2, 1.9, -1.1, 1.1, 0.0, 2.2);
    // 4 spoked wheels
    for &wx in &[-1.0_f32, 0.9] {
        for &wy in &[-0.95_f32, 0.8] {
            let r = 0.45_f32;
            g.paint(
                &[WOOD_DARK, RUST1],
                wx - r,
                wx + r,
                wy,
                wy + 0.15,
                0.0,
                0.95,
                |x, _, z| {
                    let d = (x - wx).hypot(z - r);
                    (d <= r && d >= r - 0.12) || d <= 0.12 || (x - wx).abs() < 0.06 || (z - r).abs() < 0.06
                },
                |x, _, z| if (x - wx).hypot(z - r) > r - 0.06 { 0.9 } else { 0.1 },
            );
        }
        // Axles
        g.fill(BLACK, wx - 0.08, wx + 0.08, -0.95, 0.95, 0.4, 0.52);
    }
    // Wagon bed & slatted side rails
    g.paint(&[WOOD1, WOOD2], -1.5, 1.5, -0.8, 0.8, 0.55, 0.72, |_, _, _| true, |x, y, _| cell_val(x, y, 0.0, 3.0, 0.25, 1.0, 220.0));
    for &sy in &[-0.85_f32, 0.75] {
        for &z in &[0.95_f32, 1.3] {
            g.fill(WOOD2, -1.5, 1.5, sy, sy + 0.1, z, z + 0.15);
        }
        for px in [-1.45_f32, -0.5, 0.5, 1.35] {
            g.fill(TIMBER, px, px + 0.12, sy, sy + 0.1, 0.7, 1.5);
        }
    }
    g.fill(WOOD2, -1.55, -1.45, -0.85, 0.85, 0.7, 1.45); // tailgate
    // Hitch shafts extending west
    for &hy in &[-0.45_f32, 0.35] {
        g.capsule(&[TIMBER], [-1.5, hy, 0.65], [-2.15, hy, 0.15], 0.06);
    }
    // Cargo: hay bales, pumpkins & wooden crate
    g.paint(&[HAY, WHEAT1, WHEAT2], -1.3, 0.4, -0.7, 0.7, 0.72, 1.65, |_, _, _| true, |x, y, z| hsh(x, y, z, 221.0));
    g.paint(&[HAY, WHEAT3], -1.0, 0.1, -0.5, 0.5, 1.65, 2.15, |_, _, _| true, |x, y, z| hsh(x, y, z, 222.0));
    g.fill(WOOD3, 0.55, 1.35, -0.65, 0.05, 0.72, 1.35);
    g.ball(&[PUMPKIN, PUMPKIN2], 0.95, 0.4, 1.0, 0.28, 0.28, 0.24, 0.0, 0.0, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 223.0));
    g
}

/// Roadside farm stand with red-and-white striped awning, produce counter & chalkboard sign.
fn market_stall() -> Stamp {
    let mut m = Stamp::new(-1.1, 1.1, -1.5, 1.5, 0.0, 2.7);
    // 4 timber posts
    for &(px, py) in &[(-0.9_f32, -1.3_f32), (0.75, -1.3), (-0.9, 1.15), (0.75, 1.15)] {
        let top = if px < 0.0 { 2.55 } else { 2.15 };
        m.fill(TIMBER, px, px + 0.15, py, py + 0.15, 0.0, top);
    }
    // Wooden counter & front panelling
    m.paint(&[WOOD1, WOOD2], -0.8, 0.85, -1.25, 1.25, 0.0, 0.9, |x, y, _| x > 0.65 || y.abs() > 1.1, |x, y, _| cell_val(x, y, 0.0, 0.25, 0.25, 1.0, 230.0));
    m.fill(WOOD3, -0.85, 0.95, -1.3, 1.3, 0.9, 1.05);
    // Sloped red-and-white striped awning
    let awz = |x: f32| 2.35 - (x + 1.0) * 0.22;
    m.paint(
        &[FABRIC_R, FABRIC_W],
        -1.05,
        1.05,
        -1.45,
        1.45,
        1.8,
        2.65,
        |x, _, z| z >= awz(x) && z < awz(x) + 0.18,
        |_, y, _| if ((y * 2.5).floor() as i32).rem_euclid(2) == 0 { 0.1 } else { 0.9 },
    );
    // Produce crates on counter: pumpkins, cabbages, red apples
    m.fill(WOOD2, -0.4, 0.65, -1.1, -0.35, 1.05, 1.28);
    m.ball(&[PUMPKIN, PUMPKIN2], 0.1, -0.72, 1.42, 0.26, 0.26, 0.22, 0.0, 0.0, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 231.0));
    m.fill(WOOD2, -0.4, 0.65, -0.25, 0.45, 1.05, 1.28);
    m.ball(&[CABBAGE2, CABBAGE1], 0.1, 0.1, 1.38, 0.24, 0.24, 0.2, 0.0, 0.0, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 232.0));
    m.fill(WOOD2, -0.4, 0.65, 0.55, 1.15, 1.05, 1.28);
    m.paint(&[FLOWER_R, RED, LEAF2], -0.3, 0.55, 0.62, 1.08, 1.25, 1.48, |x, y, z| hsh(x, y, z, 233.0) < 0.72, |x, y, z| hsh(x, y, z, 234.0));
    // Hanging warm lantern & chalkboard sign
    m.fill(LANTERN_GLOW, 0.75, 0.95, 0.95, 1.15, 1.75, 2.0);
    m.fill(TIMBER, 0.75, 0.9, -1.45, -1.35, 0.0, 1.5);
    m.fill(SLATE2, 0.75, 0.95, -1.45, -0.75, 0.9, 1.45);
    m
}

/// Kitchen garden with raised timber beds (lavender & herbs), trellis, terracotta pots, and cold-frame greenhouse.
fn greenhouse_garden() -> Stamp {
    let mut g = Stamp::new(-2.4, 2.4, -1.6, 1.6, 0.0, 2.5);
    // Small glass-and-timber greenhouse on west side (x: -2.3..-0.2)
    g.paint(&[STONE1, STONE2], -2.3, -0.2, -1.4, 1.4, 0.0, 0.35, |x, y, _| x < -2.1 || x > -0.4 || y.abs() > 1.2, |x, y, z| cell_val(x, y, z, 0.3, 0.3, 0.2, 240.0));
    g.fill(SOIL1, -2.1, -0.4, -1.2, 1.2, 0.0, 0.25);
    // Timber frame + glass panes
    g.paint(&[GLASS], -2.25, -0.25, -1.35, 1.35, 0.35, 1.65, |x, y, _| x < -2.15 || x > -0.35 || y.abs() > 1.25, |_, _, _| 0.0);
    for &px in &[-2.25_f32, -1.3, -0.35] {
        for &py in &[-1.35_f32, 1.25] {
            g.fill(WHITE, px, px + 0.12, py, py + 0.12, 0.35, 1.75);
        }
    }
    g.fill(EMPTY, -0.4, -0.2, -0.4, 0.4, 0.35, 1.5); // doorway facing east
    // Pitched glass roof
    let grz = |y: f32| 1.65 + (1.4 - y.abs()).max(0.0) * 0.55;
    g.paint(&[GLASS], -2.3, -0.2, -1.4, 1.4, 1.6, 2.5, |_, y, z| z >= grz(y) && z < grz(y) + 0.15, |_, _, _| 0.0);
    g.fill(WHITE, -2.3, -0.2, -0.08, 0.08, 2.35, 2.5);
    // Potted herbs & flowers inside greenhouse
    for &(px, py) in &[(-1.8_f32, -0.8_f32), (-1.8, 0.0), (-1.8, 0.8), (-1.1, 0.8), (-1.1, -0.8)] {
        g.fill(TERRACOTTA, px - 0.15, px + 0.15, py - 0.15, py + 0.15, 0.25, 0.55);
        g.paint(&[LEAF2, FLOWER_R, FLOWER_Y], px - 0.18, px + 0.18, py - 0.18, py + 0.18, 0.55, 0.9, |x, y, z| hsh(x, y, z, 241.0) < 0.7, |x, y, z| hsh(x, y, z, 242.0));
    }

    // Two raised timber garden beds on east side (x: 0.3..2.3)
    for (y0, y1, is_lavender) in [(-1.4_f32, -0.2_f32, true), (0.2, 1.4, false)] {
        g.paint(&[TIMBER, WOOD2], 0.3, 2.3, y0, y1, 0.0, 0.4, |x, y, _| x < 0.45 || x > 2.15 || y < y0 + 0.15 || y > y1 - 0.15, |x, y, _| hsh(x, y, 0.0, 243.0));
        g.fill(SOIL1, 0.45, 2.15, y0 + 0.15, y1 - 0.15, 0.0, 0.35);
        if is_lavender {
            g.paint(&[LEAF1, LAVENDER, FLOWER_P], 0.5, 2.1, y0 + 0.2, y1 - 0.2, 0.35, 0.95, |x, y, z| {
                frac((y - y0) / 0.35) < 0.55 && hsh(x, y, z, 244.0) < (1.1 - z)
            }, |_, _, z| if z > 0.6 { 0.65 } else { 0.1 });
        } else {
            g.paint(&[CABBAGE1, CABBAGE2, LEAF2], 0.5, 2.1, y0 + 0.2, y1 - 0.2, 0.35, 0.8, |x, y, z| {
                hsh(x, y, z, 245.0) < 0.75
            }, |x, y, z| hsh(x, y, z, 246.0));
        }
    }
    g
}

/// Wooden fishing pier on pilings jutting into the forest pond, with lantern post and fishing rod.
fn fishing_pier() -> Stamp {
    let mut p = Stamp::new(0.0, 3.4, -0.9, 0.9, -0.6, 2.2);
    // Pilings sunk into pond floor
    for &px in &[0.3_f32, 1.5, 2.9] {
        for &py in &[-0.75_f32, 0.6] {
            p.fill(WOOD_DARK, px, px + 0.2, py, py + 0.2, -0.6, 0.65);
        }
    }
    // Planked deck
    p.paint(&[WOOD1, WOOD2, WOOD3], 0.0, 3.3, -0.8, 0.8, 0.15, 0.3, |x, _, _| frac(x / 0.3) < 0.85, |x, y, _| cell_val(x, y, 0.0, 0.3, 2.0, 1.0, 250.0));
    // Mooring bollard & lantern post at the end of the pier
    p.fill(TIMBER, 2.9, 3.1, 0.55, 0.75, 0.3, 1.9);
    p.fill(TIMBER, 2.9, 3.3, 0.55, 0.75, 1.75, 1.9);
    p.fill(LANTERN_GLOW, 3.1, 3.3, 0.55, 0.75, 1.45, 1.75);
    // Wooden crate & leaning fishing rod
    p.fill(WOOD3, 2.1, 2.6, -0.65, -0.15, 0.3, 0.75);
    p.capsule(&[WOOD_PALE], [2.4, -0.4, 0.5], [3.35, -0.6, 1.85], 0.04);
    p
}

/// Floating wooden rowboat with bench seats and oars.
fn rowboat() -> Stamp {
    let mut b = Stamp::new(-1.3, 1.3, -0.7, 0.7, -0.2, 0.7);
    let hull = |x: f32, y: f32| (x / 1.2).powi(2) + (y / 0.62).powi(2);
    b.paint(&[WOOD2, WOOD_DARK], -1.25, 1.25, -0.65, 0.65, -0.15, 0.05, |x, y, _| hull(x, y) <= 1.0, |x, y, _| hsh(x, y, 0.0, 255.0));
    b.paint(&[WOOD1, WOOD2], -1.25, 1.25, -0.65, 0.65, 0.05, 0.45, |x, y, _| {
        let h = hull(x, y);
        h <= 1.0 && h >= 0.58
    }, |x, y, _| cell_val(x, y, 0.0, 0.4, 0.4, 1.0, 256.0));
    // Bench seats
    b.fill(WOOD3, -0.15, 0.15, -0.5, 0.5, 0.2, 0.32);
    b.fill(WOOD3, -0.8, -0.55, -0.35, 0.35, 0.2, 0.32);
    // Oars resting inside
    b.capsule(&[WOOD_PALE], [-0.7, -0.35, 0.35], [0.8, -0.2, 0.45], 0.05);
    b.capsule(&[WOOD_PALE], [-0.7, 0.35, 0.35], [0.8, 0.2, 0.45], 0.05);
    b
}

/// Forest campfire ring with glowing embers, log benches, and stacked firewood.
fn campfire_site() -> Stamp {
    let mut f = Stamp::new(-2.0, 2.0, -2.0, 2.0, 0.0, 1.0);
    // Stone fire ring
    f.paint(&[STONE1, STONE2, STONE3], -0.8, 0.8, -0.8, 0.8, 0.0, 0.3, |x, y, _| {
        let r = x.hypot(y);
        r >= 0.42 && r <= 0.72
    }, |x, y, _| hsh((x * 4.0).floor(), (y * 4.0).floor(), 0.0, 260.0));
    // Charred logs & glowing embers
    f.cyl(&[COAL], 0.0, 0.0, 0.42, 0.0, 0.15, |_, _, _| true, |_, _, _| 0.0);
    f.capsule(&[BARK2, COAL], [-0.35, -0.25, 0.15], [0.35, 0.25, 0.38], 0.09);
    f.capsule(&[BARK2, COAL], [-0.35, 0.25, 0.15], [0.35, -0.25, 0.38], 0.09);
    f.paint(&[EMBER, ORANGE, LANTERN_GLOW], -0.3, 0.3, -0.3, 0.3, 0.15, 0.52, |x, y, z| x.hypot(y) < 0.32 - (z - 0.15) * 0.5 && hsh(x, y, z, 261.0) < 0.72, |x, y, z| hsh(x, y, z, 262.0));
    // Three log benches around the fire
    f.capsule(&[BARK1, BARK2], [-1.5, -1.1, 0.25], [-0.5, -1.6, 0.25], 0.22);
    f.capsule(&[BARK1, BARK2], [1.4, -0.8, 0.25], [1.4, 0.6, 0.25], 0.22);
    f.capsule(&[BARK1, BARK2], [-1.3, 1.3, 0.25], [-0.2, 1.5, 0.25], 0.22);
    f
}

/// Pitched canvas A-frame forest tent with sleeping roll inside.
fn forest_tent() -> Stamp {
    let mut t = Stamp::new(-1.5, 1.5, -1.4, 1.4, 0.0, 2.0);
    let tz = |y: f32| (1.2 - y.abs()).max(0.0) * 1.45;
    // Canvas sloped walls
    t.paint(
        &[FABRIC_G, FABRIC_W],
        -1.35,
        1.35,
        -1.25,
        1.25,
        0.0,
        1.85,
        |x, y, z| {
            let h = tz(y);
            let on_slope = z >= h - 0.16 && z <= h + 0.06;
            let back_wall = x < -1.15 && z <= h;
            on_slope || back_wall
        },
        |x, _, z| if z > 1.3 || x < -1.15 { 0.1 } else { 0.15 },
    );
    // Ridge pole & tent stakes
    t.fill(TIMBER, -1.4, 1.4, -0.06, 0.06, 1.72, 1.85);
    t.fill(TIMBER, 1.25, 1.35, -0.06, 0.06, 0.0, 1.8);
    // Sleeping roll inside
    t.fill(FABRIC_R, -1.0, 0.7, -0.5, 0.2, 0.0, 0.22);
    t.fill(WHITE, -0.95, -0.65, -0.45, 0.15, 0.22, 0.35);
    t
}

/// Cluster of wooden crates and iron-hooped barrels.
fn crate_stack(seed: u64) -> Stamp {
    let mut s = Stamp::new(-1.0, 1.0, -0.8, 0.8, 0.0, 1.7);
    let mut r = Rng::new(seed);
    // Large bottom crate
    s.paint(&[WOOD1, WOOD2], -0.9, -0.1, -0.6, 0.2, 0.0, 0.75, |_, _, _| true, |x, y, z| {
        if x < -0.78 || x > -0.22 || z < 0.12 || z > 0.62 { 0.9 } else { hsh(x, y, z, seed as f32) * 0.5 }
    });
    // Smaller angled/stacked crate on top
    s.paint(&[WOOD3, WOOD2], -0.75, -0.15, -0.45, 0.15, 0.75, 1.3, |_, _, _| true, |x, y, z| {
        if z < 0.85 || z > 1.2 { 0.9 } else { hsh(x, y, z, seed as f32 + 1.0) * 0.5 }
    });
    // Iron-hooped wooden barrel beside crates
    s.cyl(&[WOOD2, RUST1], 0.45, -0.15, 0.38, 0.0, 0.95, |_, _, _| true, |_, _, z| {
        if (z - 0.25).abs() < 0.06 || (z - 0.72).abs() < 0.06 { 0.9 } else { 0.1 }
    });
    // Optional apples or pumpkins overflowing an open crate
    if r.f32() < 0.65 {
        s.paint(&[RED, FLOWER_R, PUMPKIN], -0.65, -0.25, -0.35, 0.05, 1.25, 1.48, |x, y, z| hsh(x, y, z, seed as f32 + 2.0) < 0.75, |x, y, z| hsh(x, y, z, seed as f32 + 3.0));
    }
    s
}

/// Rustic timber lantern post with cross-arm and glowing warm lantern.
fn lantern_post() -> Stamp {
    let mut l = Stamp::new(-0.3, 0.9, -0.3, 0.3, 0.0, 3.2);
    l.fill(STONE2, -0.2, 0.2, -0.2, 0.2, 0.0, 0.25);
    l.fill(TIMBER, -0.1, 0.1, -0.1, 0.1, 0.25, 3.0);
    l.fill(TIMBER, 0.0, 0.75, -0.08, 0.08, 2.75, 2.9);
    l.capsule(&[TIMBER], [0.05, 0.0, 2.3], [0.45, 0.0, 2.8], 0.06);
    l.fill(BLACK, 0.55, 0.65, -0.05, 0.05, 2.55, 2.78);
    l.fill(LANTERN_GLOW, 0.48, 0.72, -0.12, 0.12, 2.25, 2.55);
    l.fill(BLACK, 0.45, 0.75, -0.15, 0.15, 2.52, 2.62);
    l.fill(BLACK, 0.45, 0.75, -0.15, 0.15, 2.18, 2.26);
    l
}

/// Wooden crossroads signpost with 3 directional boards.
fn signpost() -> Stamp {
    let mut s = Stamp::new(-0.8, 0.8, -0.8, 0.8, 0.0, 2.5);
    s.fill(STONE1, -0.2, 0.2, -0.2, 0.2, 0.0, 0.2);
    s.fill(TIMBER, -0.1, 0.1, -0.1, 0.1, 0.2, 2.4);
    s.fill(WOOD3, -0.7, 0.1, -0.05, 0.08, 1.95, 2.2);
    s.fill(WOOD1, -0.08, 0.08, -0.1, 0.7, 1.65, 1.9);
    s.fill(WOOD3, -0.05, 0.72, -0.08, 0.05, 1.35, 1.6);
    s
}

/// Wooden picnic table with benches and an apple basket.
fn picnic_table() -> Stamp {
    let mut p = Stamp::new(-1.1, 1.1, -0.9, 0.9, 0.0, 1.3);
    // Tabletop
    p.paint(&[WOOD1, WOOD2, WOOD3], -1.0, 1.0, -0.45, 0.45, 0.75, 0.88, |_, _, _| true, |_, y, _| cell_val(0.0, y, 0.0, 1.0, 0.2, 1.0, 270.0));
    // Red-and-white runner cloth
    p.paint(&[FABRIC_R, FABRIC_W], -0.25, 0.25, -0.46, 0.46, 0.86, 0.92, |_, _, _| true, |x, y, _| if ((x * 5.0).floor() as i32 + (y * 5.0).floor() as i32).rem_euclid(2) == 0 { 0.1 } else { 0.9 });
    // Apple basket on table
    p.fill(WOOD_DARK, -0.18, 0.18, -0.18, 0.18, 0.9, 1.12);
    p.paint(&[RED, FLOWER_R, LEAF2], -0.14, 0.14, -0.14, 0.14, 1.08, 1.24, |_, _, _| true, |x, y, z| hsh(x, y, z, 271.0));
    // A-frame legs & benches
    for &lx in &[-0.75_f32, 0.65] {
        p.capsule(&[TIMBER], [lx, -0.7, 0.0], [lx, -0.2, 0.75], 0.07);
        p.capsule(&[TIMBER], [lx, 0.7, 0.0], [lx, 0.2, 0.75], 0.07);
        p.fill(TIMBER, lx - 0.06, lx + 0.06, -0.82, 0.82, 0.35, 0.45);
    }
    p.fill(WOOD2, -1.0, 1.0, -0.85, -0.58, 0.45, 0.55);
    p.fill(WOOD2, -1.0, 1.0, 0.58, 0.85, 0.45, 0.55);
    p
}

/// Clothesline strung between two timber posts with colourful laundry.
fn clothesline() -> Stamp {
    let mut c = Stamp::new(-2.0, 2.0, -0.3, 0.3, 0.0, 2.3);
    for &px in &[-1.9_f32, 1.8] {
        c.fill(TIMBER, px, px + 0.15, -0.08, 0.08, 0.0, 2.15);
        c.fill(TIMBER, px, px + 0.15, -0.3, 0.3, 2.05, 2.18);
    }
    c.fill(WHITE, -1.8, 1.8, -0.04, 0.04, 2.0, 2.08); // line
    for &(x0, x1, col, drop) in &[
        (-1.45_f32, -0.85_f32, FABRIC_R, 1.25_f32),
        (-0.6, -0.05, FABRIC_W, 1.1),
        (0.15, 0.75, FABRIC_B, 1.3),
        (0.95, 1.45, FABRIC_G, 1.35),
    ] {
        c.fill(col, x0, x1, -0.05, 0.05, drop, 2.0);
    }
    c
}

/// Wooden wheelbarrow loaded with soil and pumpkins.
fn wheelbarrow() -> Stamp {
    let mut w = Stamp::new(-0.8, 0.8, -0.45, 0.45, 0.0, 0.9);
    // Front wheel
    w.paint(&[BLACK, RUST1], 0.4, 0.8, -0.08, 0.08, 0.0, 0.4, |x, _, z| (x - 0.6).hypot(z - 0.2) <= 0.2, |x, _, z| if (x - 0.6).hypot(z - 0.2) < 0.08 { 0.9 } else { 0.1 });
    // Handles & rear legs
    for &hy in &[-0.28_f32, 0.2] {
        w.capsule(&[TIMBER], [-0.75, hy, 0.45], [0.6, hy * 0.4, 0.22], 0.05);
        w.fill(TIMBER, -0.35, -0.25, hy, hy + 0.08, 0.0, 0.42);
    }
    // Tray
    w.fill(RUST1, -0.35, 0.4, -0.35, 0.35, 0.35, 0.65);
    w.fill(SOIL1, -0.28, 0.32, -0.28, 0.28, 0.52, 0.72);
    w.ball(&[PUMPKIN, PUMPKIN2], 0.02, 0.0, 0.72, 0.2, 0.2, 0.18, 0.0, 0.0, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 275.0));
    w
}

/// Farmyard stone & timber water trough with rusted iron hand pump.
fn watering_trough() -> Stamp {
    let mut t = Stamp::new(-1.0, 1.0, -0.5, 0.5, 0.0, 1.3);
    t.paint(&[STONE1, STONE2, MOSS], -0.9, 0.7, -0.45, 0.45, 0.0, 0.65, |x, y, z| x < -0.75 || x > 0.55 || y.abs() > 0.3 || z < 0.2, |x, y, z| hsh(x, y, z, 280.0));
    t.fill(WATER2, -0.75, 0.55, -0.3, 0.3, 0.2, 0.56);
    // Rusted iron hand pump at east end
    t.fill(RUST2, 0.65, 0.9, -0.15, 0.15, 0.0, 1.15);
    t.fill(RUST1, 0.45, 0.7, -0.06, 0.06, 0.85, 0.95); // spout
    t.capsule(&[BLACK], [0.85, 0.0, 0.95], [1.0, 0.0, 0.6], 0.05); // handle
    t
}

/// Three stacked white & wood beehives on timber stands.
fn beehive_cluster() -> Stamp {
    let mut b = Stamp::new(-0.9, 0.9, -0.5, 0.5, 0.0, 1.2);
    for &(bx, z_top) in &[(-0.55_f32, 0.95_f32), (0.0, 1.1), (0.55, 0.88)] {
        b.fill(TIMBER, bx - 0.22, bx + 0.22, -0.22, 0.22, 0.0, 0.22);
        b.paint(&[WHITE, WOOD_PALE], bx - 0.24, bx + 0.24, -0.24, 0.24, 0.22, z_top, |_, _, _| true, |_, _, z| if frac(z / 0.25) < 0.25 { 0.9 } else { 0.1 });
        b.fill(ROOF2, bx - 0.28, bx + 0.28, -0.28, 0.28, z_top, z_top + 0.12);
    }
    b
}

/// Chopping block stump with embedded iron axe and scattered wood chips.
fn chopping_block() -> Stamp {
    let mut c = Stamp::new(-0.5, 0.5, -0.5, 0.5, 0.0, 1.2);
    c.cyl(&[BARK1, BARK2], 0.0, 0.0, 0.32, 0.0, 0.65, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 285.0));
    c.cyl(&[WOOD_PALE, WOOD3], 0.0, 0.0, 0.24, 0.58, 0.68, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, 286.0));
    // Embedded axe head + handle
    c.fill(STEEL, -0.05, 0.12, -0.1, 0.1, 0.65, 0.88);
    c.capsule(&[WOOD2], [0.02, 0.0, 0.82], [-0.35, 0.12, 1.15], 0.05);
    c
}

/// Stacked hay-bale pyramid optionally draped with a blue waterproof tarp.
fn hay_pyramid(tarp: bool) -> Stamp {
    let mut h = Stamp::new(-1.4, 1.4, -1.1, 1.1, 0.0, 2.0);
    // Bottom layer (3x2 bales)
    h.paint(&[HAY, WHEAT1, WHEAT2], -1.3, 1.3, -0.95, 0.95, 0.0, 0.8, |_, _, _| true, |x, y, z| {
        if (x - 0.0).abs() < 0.06 || y.abs() < 0.06 { 0.9 } else { hsh(x, y, z, 290.0) }
    });
    // Middle layer
    h.paint(&[HAY, WHEAT1, WHEAT3], -0.95, 0.95, -0.7, 0.7, 0.8, 1.45, |_, _, _| true, |x, y, z| hsh(x, y, z, 291.0));
    // Top bale
    h.paint(&[HAY, WHEAT2], -0.55, 0.55, -0.45, 0.45, 1.45, 1.9, |_, _, _| true, |x, y, z| hsh(x, y, z, 292.0));
    if tarp {
        h.paint(&[TARP_BLUE, FABRIC_B], -1.0, 1.0, -0.75, 0.75, 1.15, 2.0, |x, y, z| {
            let cap = x.abs() < 0.62 && y.abs() < 0.52 && z >= 1.85;
            let drape = (x.abs() >= 0.52 || y.abs() >= 0.42) && x.abs() < 1.0 && y.abs() < 0.75 && z >= 1.35 && z < 1.55;
            cap || drape
        }, |x, y, _| hsh(x, y, 0.0, 293.0));
    }
    h
}

/// Mossy forest tree stump with bracket mushrooms.
fn tree_stump(seed: u64) -> Stamp {
    let mut s = Stamp::new(-0.6, 0.6, -0.6, 0.6, 0.0, 0.9);
    let mut r = Rng::new(seed);
    let h = r.uniform(0.45, 0.75);
    s.cyl(&[BARK1, BARK2, MOSS], 0.0, 0.0, 0.35, 0.0, h, |_, _, _| true, |x, y, z| if z < 0.25 && hsh(x, y, z, seed as f32) < 0.4 { 0.9 } else { hsh(x, y, z, seed as f32) * 0.6 });
    s.cyl(&[WOOD_PALE, WOOD3], 0.0, 0.0, 0.26, h - 0.08, h + 0.02, |_, _, _| true, |x, y, _| hsh(x, y, 0.0, seed as f32 + 1.0));
    // Bracket mushrooms on side
    s.fill(FLOWER_W, 0.28, 0.46, -0.1, 0.1, 0.22, 0.32);
    s.fill(FLOWER_R, 0.25, 0.42, 0.12, 0.28, 0.32, 0.42);
    s
}

/// Paints bright golden sunflowers along a horizontal or vertical strip.
fn paint_sunflowers(world: &mut World, x0: f32, x1: f32, y0: f32, y1: f32, seed: f32) {
    let mut x = x0;
    while x <= x1 {
        let mut y = y0;
        while y <= y1 {
            if hsh(x, y, 0.0, seed) < 0.62 {
                let h = 1.1 + (hsh(x, y, 1.0, seed) * 0.6);
                let px = (x * 10.0).round() / 10.0;
                let py = (y * 10.0).round() / 10.0;
                world_paint(world, &[LEAF1, LEAF3], px, px + 0.1, py, py + 0.1, 0.0, h, |_, _, _| true, |_, _, z| hsh(px, py, z, seed));
                world_paint(world, &[LEAF2], px - 0.1, px + 0.2, py, py + 0.1, h * 0.45, h * 0.55, |_, _, _| true, |_, _, _| 0.0);
                // Golden flower head with dark center
                world_paint(world, &[SUNFLOWER], px - 0.1, px + 0.2, py - 0.1, py + 0.2, h - 0.1, h + 0.2, |_, _, _| true, |_, _, _| 0.0);
                world_paint(world, &[SUNFLOWER_CENTER], px, px + 0.1, py - 0.1, py + 0.2, h, h + 0.1, |_, _, _| true, |_, _, _| 0.0);
            }
            y += 0.7;
        }
        x += 0.7;
    }
}

/// Paints cobblestone courtyard around the well and stepping stones to the farmhouse porch.
fn build_cobblestones(world: &mut World) {
    // Circular cobblestone apron around the well
    world_paint(
        world,
        &[COBBLE1, COBBLE2, STONE3],
        WELL_M.0 - 2.2,
        WELL_M.0 + 2.2,
        WELL_M.1 - 2.2,
        WELL_M.1 + 2.2,
        -0.1,
        0.0,
        |x, y, _| {
            let r = (x - WELL_M.0).hypot(y - WELL_M.1);
            r >= 0.9 && r <= 2.1 && hsh((x * 3.0).floor(), (y * 3.0).floor(), 0.0, 295.0) < 0.82
        },
        |x, y, _| cell_val(x, y, 0.0, 0.3, 0.3, 1.0, 296.0),
    );
    // Stepping stones from farmhouse porch south to the farm path
    for sy in [13.2_f32, 12.6, 12.0] {
        world_paint(
            world,
            &[COBBLE1, COBBLE2],
            HOUSE_M.0 - 0.7,
            HOUSE_M.0 + 0.7,
            sy - 0.22,
            sy + 0.22,
            -0.1,
            0.0,
            |_, _, _| true,
            |x, y, _| cell_val(x, y, 0.0, 0.35, 0.35, 1.0, 297.0),
        );
    }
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
    build_cobblestones(world);

    // Farmhouse section
    house().place(world, HOUSE_M.0, HOUSE_M.1, 0.0, 0);
    flowerbed(2.2, 51.0).place(world, HOUSE_M.0 - 4.5, HOUSE_M.1 - 4.4, 0.0, 0);
    flowerbed(2.2, 52.0).place(world, HOUSE_M.0 + 2.3, HOUSE_M.1 - 4.4, 0.0, 0);
    woodpile().place(world, HOUSE_M.0 + 5.2, HOUSE_M.1 + 1.0, 0.0, 90);
    chopping_block().place(world, HOUSE_M.0 + 5.2, HOUSE_M.1 - 0.5, 0.0, 0);
    mailbox().place(world, 25.2, 15.0, 0.0, 0);
    well().place(world, WELL_M.0, WELL_M.1, 0.0, 0);
    greenhouse_garden().place(world, 6.8, 25.0, 0.0, 0);
    clothesline().place(world, 12.6, 25.2, 0.0, 0);
    picnic_table().place(world, 17.6, 24.4, 0.0, 0);
    chicken_coop().place(world, 20.2, 16.6, 0.0, 0);
    market_stall().place(world, 24.7, 18.2, 0.0, 0);
    beehive_cluster().place(world, 24.1, 24.6, 0.0, 0);
    wheelbarrow().place(world, 13.6, 17.6, 0.0, 270);
    signpost().place(world, 25.6, 11.8, 0.0, 0);
    paint_sunflowers(world, 2.5, 3.1, 16.0, 22.0, 301.0);

    let apple = [leafy(60, LeafyKind::Apple), leafy(61, LeafyKind::Apple)];
    for (i, &(x, y)) in [(20.0, 22.5), (23.0, 25.0), (19.0, 25.8), (22.6, 20.2)].iter().enumerate() {
        apple[i % 2].place(world, x, y, 0.0, 90 * i as i32);
    }
    leafy(70, LeafyKind::Oak).place(world, 3.6, 9.0, 0.0, 0);
    leafy(71, LeafyKind::Birch).place(world, 2.6, 25.0, 0.0, 0);

    // Barnyard section
    barn().place(world, BARN_M.0, BARN_M.1, 0.0, 0);
    silo().place(world, SILO_M.0, SILO_M.1, 0.0, 0);
    windmill_tower().place(world, 4.5, 4.6, 0.0, 0);
    farm_wagon().place(world, 7.6, 10.2, 0.0, 0);
    watering_trough().place(world, 13.8, 10.8, 0.0, 0);

    let crate_stamps = [crate_stack(310), crate_stack(311), crate_stack(312)];
    for (i, &(x, y, rot)) in [
        (23.4_f32, 8.2_f32, 0),
        (23.4, 3.6, 90),
        (11.8, 6.2, 180),
        (13.4, 21.8, 270),
        (31.6, 9.8, 0),
        (31.6, 16.2, 90),
    ]
    .iter()
    .enumerate()
    {
        crate_stamps[i % crate_stamps.len()].place(world, x, y, 0.0, rot);
    }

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
    hay_pyramid(true).place(world, 2.2, 2.2, 0.0, 0);
    hay_pyramid(true).place(world, 56.6, 24.8, 0.0, 90);
    hay_pyramid(false).place(world, 33.2, 24.8, 0.0, 0);

    // Lantern posts along farm paths, dirt road & forest trail
    let lamp = lantern_post();
    for &(x, y, rot) in &[
        (25.7_f32, 11.0_f32, 0),
        (25.7, 21.5, 0),
        (25.7, 4.2, 0),
        (30.3, 15.6, 180),
        (30.3, 10.4, 180),
        (21.0, 14.6, 270),
        (12.2, 14.6, 270),
        (30.2, 32.0, 180),
        (33.4, 38.0, 180),
    ] {
        let z = if y > 28.0 { (forest_h(x, y) - 0.1).max(0.0) } else { 0.0 };
        lamp.place(world, x, y, z, rot);
    }

    for (a, b) in [((0.6_f32, 0.6_f32), (25.4_f32, 0.6_f32)), ((0.6, 0.6), (0.6, 27.4))] {
        let len = (((b.0 - a.0).abs()).max((b.1 - a.1).abs()) * 10.0).round() / 10.0;
        let rot = if (b.0 - a.0).abs() > 0.01 { 0 } else { 90 };
        fence(len, false).place(world, a.0, a.1, 0.0, rot);
    }

    // Field section
    build_crops(world);
    paint_sunflowers(world, 32.0, 42.2, 1.1, 1.3, 302.0);
    paint_sunflowers(world, 47.4, 58.0, 1.1, 1.3, 303.0);
    paint_sunflowers(world, 32.0, 42.2, 26.6, 26.8, 304.0);
    paint_sunflowers(world, 47.4, 58.0, 26.6, 26.8, 305.0);
    scarecrow().place(world, 38.0, 14.0, 0.1, 0);
    scarecrow().place(world, 52.5, 20.5, 0.1, 90);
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

    // Forest section: pond pier, rowboat, campfire & tent
    build_pond(world);
    fishing_pier().place(world, 40.8, 36.0, 0.0, 0);
    rowboat().place(world, 44.8, 34.4, 0.0, 0);
    crate_stamps[0].place(world, 40.2, 37.6, (forest_h(40.2, 37.6) - 0.1).max(0.0), 0);
    campfire_site().place(world, 37.2, 34.6, (forest_h(37.2, 34.6) - 0.1).max(0.0), 0);
    forest_tent().place(world, 34.8, 36.2, (forest_h(34.8, 36.2) - 0.1).max(0.0), 0);

    let pines: Vec<Stamp> = (0..4).map(|i| pine(100 + i)).collect();
    let oaks: Vec<Stamp> = (0..3).map(|i| leafy(110 + i, LeafyKind::Oak)).collect();
    let birches: Vec<Stamp> = (0..3).map(|i| leafy(120 + i, LeafyKind::Birch)).collect();
    let bushes: Vec<Stamp> = (0..3).map(|i| bush(130 + i)).collect();
    let rocks: Vec<Stamp> = (0..4).map(|i| rock(140 + i)).collect();
    let mushrooms: Vec<Stamp> = (0..2).map(|i| mushroom(150 + i)).collect();
    let stumps: Vec<Stamp> = (0..3).map(|i| tree_stump(170 + i)).collect();
    let log_stamp = fallen_log();

    let mut r = Rng::new(7);
    // Reserve space around campfire, tent & pier so trees don't spawn inside them
    let mut pts: Vec<(f32, f32)> = vec![(37.2, 34.6), (34.8, 36.2), (40.5, 36.2)];
    let is_free = |pts: &[(f32, f32)], x: f32, y: f32, gap: f32| {
        if (x - path_x(y)).abs() < 2.3 || pond_d(x, y, 1.6) < 1.0 {
            return false;
        }
        pts.iter().all(|&(px, py)| (x - px).powi(2) + (y - py).powi(2) > gap * gap)
    };

    let mut placed_trees = 0;
    let mut tries = 0;
    while placed_trees < 74 && tries < 9000 {
        tries += 1;
        let x = (r.uniform(1.6, 58.4) * 10.0).round() / 10.0;
        let y = (r.uniform(29.6, 42.8) * 10.0).round() / 10.0;
        if !is_free(&pts, x, y, 2.05) {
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

    let small_groups: [(&[Stamp], usize, f32, bool); 5] = [
        (&bushes, 36, 1.15, true),
        (&rocks, 24, 1.25, true),
        (&mushrooms, 30, 0.75, false),
        (&stumps, 14, 1.3, true),
        (std::slice::from_ref(&log_stamp), 6, 1.8, true),
    ];
    for &(stamps, count, gap, sink) in &small_groups {
        let mut c = 0;
        let mut t = 0;
        while c < count && t < 5000 {
            t += 1;
            let x = (r.uniform(1.2, 58.8) * 10.0).round() / 10.0;
            let y = (r.uniform(29.0, 43.2) * 10.0).round() / 10.0;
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
        assert!(count(&w, &[COPPER_PATINA]) > 200, "windmill roof & house gutters");
        assert!(count(&w, &[LANTERN_GLOW]) > 50, "lanterns & interior lights");
        assert!(count(&w, &[SUNFLOWER]) > 150, "sunflower borders");
        assert!(count(&w, &[FABRIC_R, FABRIC_B, FABRIC_G, FABRIC_W]) > 500, "interiors, awning, tent, laundry");
        assert!(count(&w, &[TARP_BLUE]) > 100, "hay pyramid tarps");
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
