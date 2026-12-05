//! Movable and floating voxel models: the high-detail tractor (body + 4 spinning/steering
//! wheels at 3x resolution), the player character, gun, grenade, and sky clouds.

use std::f32::consts::TAU;

use voxel_engine::{IVec3, Vec3, Voxel, VoxelGrid, EMPTY};

use crate::palette::*;

/// Tractor sub-voxels per world voxel (0.0333 m cubes in a 0.1 m world).
pub const TRACTOR_SUBDIV: i32 = 3;
pub const TRACTOR_SCALE: f32 = 1.0 / TRACTOR_SUBDIV as f32;

/// Design-space bounds of the tractor in world voxels (`u = 0.1 m`).
/// Design axes: +tx forward, +ty left (YC = 10.0), +tz up.
const X0: f32 = -2.0;
const X1: f32 = 36.0;
const Y0: f32 = -1.0;
const Y1: f32 = 21.0;
const Z0: f32 = 0.0;
const Z1: f32 = 30.0;
const YC: f32 = 10.0;
const V: f32 = 1.0 / TRACTOR_SUBDIV as f32;

/// Design X coordinate that maps to vehicle-local Z = 0.
pub const TRACTOR_MID_TX: f32 = 17.0;

/// Grid dimensions of the HD tractor body in sub-voxels: 66 wide (+X right), 90 tall (+Y up), 114 long (+Z back).
pub const TRACTOR_GRID_SIZE: IVec3 = IVec3::new(
    (Y1 - Y0) as i32 * TRACTOR_SUBDIV,
    (Z1 - Z0) as i32 * TRACTOR_SUBDIV,
    (X1 - X0) as i32 * TRACTOR_SUBDIV,
);

/// Offset from grid origin (0,0,0) to vehicle-local (0, ground, 0) in world units (`u`).
pub const TRACTOR_GRID_ORIGIN: Vec3 = Vec3::new(Y1 - YC, 0.0, X1 - TRACTOR_MID_TX);

/// Rear wheel (tx, tz, radius) and front wheel (tx, tz, radius) in design units `u`.
const RW: (f32, f32, f32) = (8.5, 7.5, 7.5);
const FW: (f32, f32, f32) = (27.5, 4.5, 4.5);

pub const FRONT_WHEEL_RADIUS: f32 = FW.2;
pub const FRONT_WHEEL_WIDTH: f32 = 3.0;
pub const REAR_WHEEL_RADIUS: f32 = RW.2;
pub const REAR_WHEEL_WIDTH: f32 = 4.0;

/// Wheel mounts in vehicle-local space relative to ground (`y = 0`):
/// (centre, is_rear, is_left). Order: FL, FR, RL, RR.
pub const WHEELS: [(Vec3, bool, bool); 4] = [
    (Vec3::new(YC - 17.5, FW.1, TRACTOR_MID_TX - FW.0), false, true),
    (Vec3::new(YC - 2.5, FW.1, TRACTOR_MID_TX - FW.0), false, false),
    (Vec3::new(YC - 18.0, RW.1, TRACTOR_MID_TX - RW.0), true, true),
    (Vec3::new(YC - 2.0, RW.1, TRACTOR_MID_TX - RW.0), true, false),
];

#[inline]
fn frac(a: f32) -> f32 {
    a - a.floor()
}

/// Painter for the HD tractor body in design coordinates `(tx, ty, tz)`.
struct TractorCanvas {
    grid: VoxelGrid,
}

impl TractorCanvas {
    fn new() -> Self {
        Self { grid: VoxelGrid::new(TRACTOR_GRID_SIZE) }
    }

    /// Paint voxels whose design-space centre `(tx, ty, tz)` lies in the box and satisfies `pred`.
    /// When `mirror` is true, also paints the mirrored box across `ty = YC`, flipping `ty` in `pred`.
    fn paint(
        &mut self,
        c: Voxel,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        z0: f32,
        z1: f32,
        mirror: bool,
        pred: impl Fn(f32, f32, f32) -> bool,
    ) {
        let s = TRACTOR_SUBDIV as f32;
        let sides: &[(f32, f32, bool)] = if mirror {
            &[(y0, y1, false), (2.0 * YC - y1, 2.0 * YC - y0, true)]
        } else {
            &[(y0, y1, false)]
        };
        let sz = self.grid.size;
        for &(ya, yb, flip) in sides {
            // gx = (Y1 - ty) * S -> ya..yb maps to (Y1 - yb)*S .. (Y1 - ya)*S
            let gx0 = ((Y1 - yb) * s - 1e-4).floor().max(0.0) as i32;
            let gx1 = ((Y1 - ya) * s + 1e-4).ceil().min(sz.x as f32) as i32;
            let gy0 = ((z0 - Z0) * s - 1e-4).floor().max(0.0) as i32;
            let gy1 = ((z1 - Z0) * s + 1e-4).ceil().min(sz.y as f32) as i32;
            let gz0 = ((X1 - x1) * s - 1e-4).floor().max(0.0) as i32;
            let gz1 = ((X1 - x0) * s + 1e-4).ceil().min(sz.z as f32) as i32;
            if gx0 >= gx1 || gy0 >= gy1 || gz0 >= gz1 {
                continue;
            }
            for gy in gy0..gy1 {
                let tz = Z0 + (gy as f32 + 0.5) / s;
                if tz < z0 || tz >= z1 {
                    continue;
                }
                for gz in gz0..gz1 {
                    let tx = X1 - (gz as f32 + 0.5) / s;
                    if tx < x0 || tx >= x1 {
                        continue;
                    }
                    for gx in gx0..gx1 {
                        let ty = Y1 - (gx as f32 + 0.5) / s;
                        if ty < ya || ty >= yb {
                            continue;
                        }
                        let py = if flip { 2.0 * YC - ty } else { ty };
                        if pred(tx, py, tz) {
                            self.grid.set(IVec3::new(gx, gy, gz), c);
                        }
                    }
                }
            }
        }
    }

    fn box_fill(&mut self, c: Voxel, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, mirror: bool) {
        self.paint(c, x0, x1, y0, y1, z0, z1, mirror, |_, _, _| true);
    }

    fn capsule(&mut self, c: Voxel, ax: f32, ay: f32, az: f32, bx: f32, by: f32, bz: f32, r: f32, mirror: bool) {
        let p = r + 0.4;
        let dx = bx - ax;
        let dy = by - ay;
        let dz = bz - az;
        let l2 = dx * dx + dy * dy + dz * dz;
        let r2 = r * r;
        self.paint(
            c,
            ax.min(bx) - p,
            ax.max(bx) + p,
            ay.min(by) - p,
            ay.max(by) + p,
            az.min(bz) - p,
            az.max(bz) + p,
            mirror,
            |x, y, z| {
                let t = (((x - ax) * dx + (y - ay) * dy + (z - az) * dz) / l2).clamp(0.0, 1.0);
                let ex = x - ax - t * dx;
                let ey = y - ay - t * dy;
                let ez = z - az - t * dz;
                ex * ex + ey * ey + ez * ez <= r2
            },
        );
    }

    fn cyl_z(&mut self, c: Voxel, cx: f32, cy: f32, r: f32, z0: f32, z1: f32, mirror: bool) {
        let r2 = r * r;
        self.paint(c, cx - r, cx + r, cy - r, cy + r, z0, z1, mirror, |x, y, _| {
            (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2
        });
    }

    fn cyl_y(&mut self, c: Voxel, cx: f32, cz: f32, r: f32, y0: f32, y1: f32, mirror: bool) {
        let r2 = r * r;
        self.paint(c, cx - r, cx + r, y0, y1, cz - r, cz + r, mirror, |x, _, z| {
            (x - cx) * (x - cx) + (z - cz) * (z - cz) <= r2
        });
    }

    fn cyl_x(&mut self, c: Voxel, cy: f32, cz: f32, r: f32, x0: f32, x1: f32, mirror: bool) {
        let r2 = r * r;
        self.paint(c, x0, x1, cy - r, cy + r, cz - r, cz + r, mirror, |_, y, z| {
            (y - cy) * (y - cy) + (z - cz) * (z - cz) <= r2
        });
    }

    fn rbox(&mut self, c: Voxel, x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32, r: f32, mirror: bool) {
        let (cx, cy, cz) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
        let (hx, hy, hz) = ((x1 - x0) * 0.5 - r, (y1 - y0) * 0.5 - r, (z1 - z0) * 0.5 - r);
        let r2 = r * r;
        self.paint(c, x0, x1, y0, y1, z0, z1, mirror, |x, y, z| {
            let qx = ((x - cx).abs() - hx).max(0.0);
            let qy = ((y - cy).abs() - hy).max(0.0);
            let qz = ((z - cz).abs() - hz).max(0.0);
            qx * qx + qy * qy + qz * qz <= r2
        });
    }
}

/// High-detail tractor body (chassis, fuel tanks, steps, engine hood, exhaust, cab with
/// hollow interior, seat, dashboard, steering wheel, levers, fenders, three-point hitch).
/// Wheels are built separately so they spin and steer.
pub fn tractor_body() -> VoxelGrid {
    let mut c = TractorCanvas::new();

    // ---- chassis ----
    c.box_fill(STEEL, 3.0, 31.0, 6.5, 13.5, 5.0, 9.0, false);
    c.box_fill(DARK, 3.0, 31.0, 6.5, 13.5, 5.0, 5.34, false);
    c.paint(BLACK, 3.5, 30.5, 6.5, 13.5, 6.8, 7.14, false, |x, y, _| {
        frac(x / 2.0) < 0.17 && (y - YC).abs() > 3.5 - V
    });
    c.box_fill(DARK, 17.0, 26.0, 7.5, 12.5, 3.9, 5.0, false);
    c.rbox(DARK, 10.0, 16.0, 7.0, 13.0, 3.6, 5.2, 0.6, false);
    c.cyl_y(STEEL, RW.0, RW.1, 1.5, 4.0, 16.0, false);
    c.cyl_y(DARK, RW.0, RW.1, 2.0, 4.0, 4.8, true);
    c.paint(STEEL, 5.5, 11.5, 6.5, 13.5, 4.5, 10.5, false, |x, _, z| {
        ((x - 8.5) / 3.0).powi(2) + ((z - 7.5) / 3.0).powi(2) <= 1.0
    });
    c.box_fill(STEEL, 26.7, 28.3, 4.0, 16.0, 3.9, 5.1, false);
    c.rbox(STEEL, 26.0, 29.0, 8.5, 11.5, 4.3, 6.2, 0.4, false);
    c.cyl_y(BLACK, FW.0, FW.1, 1.0, 3.7, 4.6, true);
    c.box_fill(DARK, 26.9, 28.1, 4.2, 5.0, 3.4, 6.4, true);
    c.box_fill(BLACK, 29.0, 29.34, 4.6, 15.4, 4.2, 4.54, false);
    c.capsule(CHROME, 25.5, 8.0, 5.6, 28.6, 5.0, 4.8, 0.22, true);

    // ---- fuel tanks + steps ----
    c.rbox(DARK, 16.6, 22.0, 4.3, 6.6, 5.2, 8.7, 0.6, true);
    c.box_fill(BLACK, 16.6, 22.0, 4.3, 4.3 + V, 6.6, 7.0, true);
    c.cyl_z(CHROME, 20.5, 5.3, 0.45, 8.7, 9.1, true);
    c.box_fill(STEEL, 17.2, 20.2, 2.6, 4.3, 4.4, 4.74, true);
    c.box_fill(STEEL, 17.2, 20.2, 3.0, 4.3, 6.6, 6.94, true);
    c.paint(BLACK, 17.2, 20.2, 2.6, 4.3, 4.74, 4.74 + V, true, |x, _, _| frac(x * 1.5) < 0.5);
    c.box_fill(STEEL, 17.2, 17.54, 3.0, 3.4, 4.4, 8.4, true);
    c.box_fill(STEEL, 19.87, 20.2, 3.0, 3.4, 4.4, 8.4, true);

    // ---- engine hood ----
    let (hx0, hx1, hr) = (15.0_f32, 32.0_f32, 1.7_f32);
    let hood_top = |x: f32| 16.9 - 0.9 * (x - hx0) / (hx1 - hx0);
    let hood = |x: f32, y: f32, z: f32| {
        let zt = hood_top(x);
        let dy = ((y - YC).abs() - (5.0 - hr)).max(0.0);
        let dz = (z - (zt - hr)).max(0.0);
        let nose = (x - (hx1 - 1.0)).max(0.0);
        let ny = ((y - YC).abs() - 4.0).max(0.0);
        z < zt && dy * dy + dz * dz <= hr * hr && ny * ny + nose * nose <= 1.0
    };
    c.paint(RED, hx0, hx1, 5.0, 15.0, 9.0, 17.0, false, hood);
    c.paint(DARKRED, hx0, hx1, 5.0, 15.0, 9.0, 9.67, false, hood);
    c.paint(WHITE, 16.0, 30.5, 9.4, 10.6, 15.0, 17.0, false, |x, y, z| {
        hood(x, y, z) && z >= hood_top(x) - 0.36
    });
    c.paint(BLACK, 16.0, 30.5, 9.4 - V, 10.6 + V, 15.0, 17.0, false, |x, y, z| {
        hood(x, y, z) && z >= hood_top(x) - 0.36 && (y - YC).abs() > 0.6
    });
    c.paint(WHITE, 16.0, 30.8, 5.0, 15.0, 13.5, 13.84, false, |_, y, _| (y - YC).abs() >= 5.0 - V);
    c.paint(BLACK, 18.0, 27.0, 5.0, 15.0, 10.2, 12.8, false, |_, y, _| (y - YC).abs() >= 5.0 - V);
    c.paint(STEEL, 18.0, 27.0, 5.0, 15.0, 10.2, 12.8, false, |x, y, _| {
        (y - YC).abs() >= 5.0 - V && frac(x) < 0.34
    });
    c.paint(STEEL, 17.67, 27.33, 5.0, 15.0, 9.87, 13.13, false, |x, y, z| {
        (y - YC).abs() >= 5.0 - V && (x < 18.0 || x >= 27.0 || z < 10.2 || z >= 12.8)
    });
    c.paint(BLACK, 22.3, 22.3 + V, 5.0, 15.0, 9.7, 16.5, false, |x, y, z| {
        hood(x, y, z) && (y - YC).abs() >= 3.2
    });
    // grille & headlights
    c.box_fill(BLACK, 32.0 - 2.0 * V, 32.0, 6.2, 13.8, 9.8, 14.9, false);
    c.paint(CHROME, 32.0 - V, 32.0, 6.2, 13.8, 9.8, 14.9, false, |_, y, z| {
        frac(z) < 0.34 || (y - YC).abs() < 0.2
    });
    c.paint(CHROME, 32.0 - V, 32.0, 5.9, 14.1, 9.5, 15.2, false, |_, y, z| {
        (y - YC).abs() >= 3.8 || z < 9.8 || z >= 14.9
    });
    for hy in [7.3_f32, 12.7_f32] {
        c.paint(CHROME, 32.0 - V, 32.0 + V, hy - 1.1, hy + 1.1, 12.6, 14.8, false, |_, y, z| {
            (y - hy).powi(2) + (z - 13.7).powi(2) <= 1.0
        });
        c.paint(LIGHT, 32.0 - V, 32.0 + 2.0 * V, hy - 1.1, hy + 1.1, 12.6, 14.8, false, |_, y, z| {
            (y - hy).powi(2) + (z - 13.7).powi(2) <= 0.55
        });
    }
    c.box_fill(WHITE, 32.0, 32.0 + V, 9.3, 10.7, 15.3, 15.9, false);
    // front weights + tow pin
    c.box_fill(STEEL, 31.0, 32.2, 7.0, 13.0, 5.8, 9.0, false);
    c.rbox(DARK, 32.2, 34.4, 5.8, 14.2, 5.2, 9.3, 0.4, false);
    c.paint(BLACK, 32.2, 34.4, 5.8, 14.2, 5.2, 9.3, false, |x, y, z| {
        frac(y - 5.8 + 0.1) < 0.3 && (x >= 34.4 - V || z >= 9.3 - V)
    });
    c.cyl_z(CHROME, 33.3, 10.0, 0.35, 9.3, 10.0, false);
    // exhaust
    c.cyl_z(DARK, 21.5, 12.6, 0.45, 15.5, 24.2, false);
    c.cyl_z(STEEL, 21.5, 12.6, 0.9, 17.2, 20.8, false);
    c.cyl_z(DARK, 21.5, 12.6, 0.9, 18.8, 19.14, false);
    c.paint(BLACK, 21.1, 22.8, 12.15, 13.05, 23.7, 24.5, false, |_, y, z| {
        (y - 12.6).powi(2) + (z - 24.1).powi(2) <= 0.2
    });
    // air pre-cleaner
    c.cyl_z(BLACK, 25.5, 7.4, 0.4, 15.5, 18.4, false);
    c.cyl_z(CHROME, 25.5, 7.4, 0.95, 18.4, 19.6, false);
    c.cyl_z(BLACK, 25.5, 7.4, 1.1, 19.6, 19.94, false);
    // front mudguards
    c.paint(RED, FW.0 - 5.6, FW.0 + 5.6, 0.7, 4.3, FW.1 + 1.8, FW.1 + 5.6, true, |x, _, z| {
        let r = (x - FW.0).hypot(z - FW.1);
        (4.95..5.3).contains(&r)
    });
    c.paint(BLACK, FW.0 - 5.6, FW.0 + 5.6, 0.7, 0.7 + V, FW.1 + 1.8, FW.1 + 5.6, true, |x, _, z| {
        let r = (x - FW.0).hypot(z - FW.1);
        (4.6..5.3).contains(&r)
    });
    c.capsule(STEEL, 27.5, 4.5, 9.6, 27.5, 5.2, 9.6, 0.2, true);

    // ---- cab ----
    c.box_fill(RED, 2.0, 15.0, 4.0, 16.0, 9.0, 15.0, false);
    c.box_fill(DARKRED, 2.0, 15.0, 4.0, 16.0, 9.0, 9.67, false);
    c.box_fill(GLASS, 2.0, 15.0, 4.0, 16.0, 15.0, 24.0, false);
    let post = 0.67;
    for px in [2.0, 15.0 - post] {
        c.box_fill(BLACK, px, px + post, 4.0, 4.0 + post, 15.0, 24.0, true);
    }
    c.box_fill(BLACK, 8.2, 8.9, 4.0, 16.0, 15.0, 24.0, false);
    c.box_fill(BLACK, 2.0, 15.0, 4.0, 16.0, 15.0, 15.34, false);
    c.box_fill(BLACK, 2.0, 15.0, 4.0, 16.0, 23.66, 24.0, false);
    c.box_fill(BLACK, 2.0, 2.0 + V, 4.0, 16.0, 19.3, 19.64, false);
    c.box_fill(EMPTY, 2.0 + V, 15.0 - V, 4.0 + V, 16.0 - V, 11.0, 24.0, false); // hollow interior
    c.box_fill(DARK, 2.0 + V, 15.0 - V, 4.0 + V, 16.0 - V, 11.0, 11.34, false);
    c.box_fill(BLACK, 9.3, 10.6, 4.0 - V, 4.0, 14.2, 14.54, true);
    c.box_fill(BLACK, 8.9, 8.9 + V, 4.0 - V, 4.0, 9.7, 15.0, true);
    c.paint(BLACK, 15.0, 15.0 + V, 6.5, 12.0, 15.3, 20.5, false, |_, y, z| {
        ((z - 15.5) - (y - 6.8) * 0.95).abs() < 0.22
    });
    c.box_fill(WHITE, 2.0 - V, 2.0, 8.4, 11.6, 11.4, 12.9, false);
    c.paint(BLACK, 2.0 - V, 2.0, 8.4, 11.6, 11.4, 12.9, false, |_, y, z| {
        y < 8.4 + V || y >= 11.6 - V || z < 11.4 + V || z >= 12.9 - V
    });
    // roof, beacon, antenna, work lights, mirrors
    c.rbox(RED, 1.0, 16.0, 3.0, 17.0, 24.0, 26.3, 0.9, false);
    c.box_fill(BLACK, 1.4, 15.6, 3.4, 16.6, 24.0, 24.34, false);
    c.box_fill(WHITE, 2.4, 14.6, 4.4, 15.6, 26.3 - V, 26.3, false);
    c.paint(BLACK, 2.4, 14.6, 4.4, 15.6, 26.3 - V, 26.3, false, |x, _, _| frac(x / 3.0) < 0.12);
    c.cyl_z(BLACK, 7.5, 10.0, 0.85, 26.3, 26.7, false);
    c.paint(ORANGE, 6.8, 8.2, 9.3, 10.7, 26.7, 27.9, false, |x, y, z| {
        (x - 7.5).powi(2) + (y - 10.0).powi(2) + (z - 27.2).max(0.0).powi(2) <= 0.62 * 0.62
    });
    c.box_fill(BLACK, 3.0, 3.0 + V, 14.5, 14.5 + V, 26.3, 29.6, false);
    for wy in [4.6_f32, 7.0_f32] {
        c.box_fill(STEEL, 15.7, 16.4, wy, wy + 1.4, 24.6, 25.7, true);
        c.box_fill(LIGHT, 16.4 - V, 16.4 + V, wy + V, wy + 1.4 - V, 24.6 + V, 25.7 - V, true);
    }
    c.box_fill(STEEL, 0.6, 1.3, 4.6, 6.0, 24.6, 25.7, true);
    c.box_fill(LIGHT, 0.6 - V, 0.6 + V, 4.6 + V, 6.0 - V, 24.6 + V, 25.7 - V, true);
    c.box_fill(BLACK, 14.4, 14.74, 2.2, 4.0, 20.6, 20.94, true);
    c.rbox(BLACK, 14.2, 14.9, 1.4, 2.4, 19.2, 22.2, 0.3, true);
    c.box_fill(GLASS, 14.2 - V, 14.2 + V, 1.6, 2.2, 19.5, 21.9, true);
    // interior: seat, dashboard, steering wheel, levers
    c.box_fill(BLACK, 5.0, 7.0, 9.0, 11.0, 11.34, 12.0, false);
    c.rbox(SEAT, 4.4, 7.8, 8.1, 11.9, 12.0, 13.1, 0.4, false);
    c.rbox(SEAT, 3.7, 4.8, 8.1, 11.9, 12.7, 17.6, 0.4, false);
    c.rbox(SEAT, 3.6, 4.5, 9.1, 10.9, 17.7, 19.0, 0.3, false);
    c.box_fill(BLACK, 4.6, 7.2, 7.5, 8.0, 14.0, 14.4, true);
    c.paint(BLACK, 12.0, 15.0 - V, 6.5, 13.5, 11.34, 16.2, false, |x, _, z| z < 13.2 + (x - 12.0) * 1.2);
    c.paint(LIGHT, 12.2, 13.6, 8.6, 11.4, 13.2, 16.2, false, |x, _, z| {
        let top = 13.2 + (x - 12.0) * 1.2;
        z >= top - 0.34 && z < top
    });
    c.capsule(DARK, 12.4, 10.0, 14.6, 10.9, 10.0, 16.6, 0.25, false);
    c.paint(BLACK, 8.5, 13.0, 8.0, 12.0, 14.5, 19.0, false, |x, y, z| {
        let (px, py, pz) = (x - 10.75, y - 10.0, z - 16.8);
        let a = px * -0.6 + pz * 0.8;
        let rad = (px * px + py * py + pz * pz - a * a).max(0.0).sqrt();
        let ring = (rad - 1.45).powi(2) + a * a <= 0.09;
        let spokes = a.abs() < 0.2 && rad < 1.45 && (py.abs() < 0.2 || (px * 0.8 + pz * 0.6).abs() < 0.2);
        ring || spokes
    });
    for (lx, ly, lz) in [(9.0_f32, 12.9_f32, 14.2_f32), (9.9, 13.4, 13.6), (8.2, 7.0, 13.4)] {
        c.capsule(CHROME, lx + 0.6, ly, 11.34, lx, ly, lz, 0.14, false);
        c.box_fill(TAIL, lx - 0.34, lx + 0.34, ly - 0.34, ly + 0.34, lz, lz + 0.67, false);
    }

    // ---- rear fenders ----
    let fr = |x: f32, z: f32| (x - RW.0).hypot(z - RW.1);
    c.paint(RED, -1.0, 18.0, -0.3, 4.0, 8.6, 17.2, true, |x, _, z| {
        let r = fr(x, z);
        (8.25..8.95).contains(&r)
    });
    c.paint(RED, -1.0, 18.0, 3.34, 4.0, 8.6, 17.2, true, |x, _, z| {
        let r = fr(x, z);
        (7.9..8.95).contains(&r) && z >= 13.5
    });
    c.paint(BLACK, -1.0, 18.0, -0.3, -0.3 + V, 8.6, 17.2, true, |x, _, z| {
        let r = fr(x, z);
        (7.8..8.95).contains(&r)
    });
    c.paint(TAIL, -1.0, 1.2, 0.5, 2.9, 10.2, 12.4, true, |x, _, z| {
        let r = fr(x, z);
        (8.6..9.3).contains(&r)
    });
    c.paint(ORANGE, -1.0, 1.6, 0.5, 2.9, 12.7, 13.7, true, |x, _, z| {
        let r = fr(x, z);
        (8.6..9.3).contains(&r)
    });
    c.paint(WHITE, 16.0, 18.0, 0.5, 2.9, 10.6, 12.2, true, |x, _, z| {
        let r = fr(x, z);
        (8.6..9.3).contains(&r)
    });
    c.capsule(CHROME, 6.0, 0.6, 16.4, 11.0, 0.6, 16.4, 0.18, true);
    c.capsule(CHROME, 6.0, 0.6, 16.4, 6.0, 0.6, 15.9, 0.18, true);
    c.capsule(CHROME, 11.0, 0.6, 16.4, 11.0, 0.6, 15.9, 0.18, true);

    // ---- three-point hitch ----
    c.capsule(DARK, 3.5, 7.2, 5.4, -1.0, 6.6, 4.4, 0.3, true);
    c.paint(CHROME, -1.6, -0.6, 6.0, 7.2, 3.9, 4.9, true, |x, y, z| {
        (x + 1.1).powi(2) + (y - 6.6).powi(2) + (z - 4.4).powi(2) <= 0.25
    });
    c.capsule(DARK, 3.2, 7.2, 9.6, 0.8, 7.0, 7.0, 0.25, true);
    c.capsule(CHROME, 0.8, 7.0, 7.0, 0.9, 6.8, 4.9, 0.16, true);
    c.capsule(DARK, 3.0, 10.0, 9.4, -0.6, 10.0, 7.6, 0.28, false);
    c.paint(CHROME, -1.1, -0.1, 9.5, 10.5, 7.1, 8.1, false, |x, y, z| {
        (x + 0.6).powi(2) + (y - 10.0).powi(2) + (z - 7.6).powi(2) <= 0.25
    });
    c.box_fill(DARK, -1.2, 3.5, 9.4, 10.6, 3.7, 4.2, false);
    c.box_fill(EMPTY, -1.0, -0.4, 9.8, 10.2, 3.7, 4.2, false);
    c.cyl_x(CHROME, 10.0, 6.2, 0.4, 1.9, 3.0, false);
    c.box_fill(STEEL, 2.4, 3.0, 7.5, 12.5, 4.6, 9.2, false);

    c.grid
}

/// High-detail wheel (chevron tread lugs, dished yellow rim, rim holes, hub, lug bolts, outer chrome cap).
/// Axle runs along X through the centre of the grid; `left` puts the outer cap on `-X`, otherwise `+X`.
fn build_wheel(radius: f32, width: f32, lugs: f32, left: bool) -> VoxelGrid {
    let s = TRACTOR_SUBDIV as f32;
    let half_w = width * 0.5;
    let gx_n = ((width + 1.0) * s).ceil() as i32; // extra room for outer hub cap
    let gr_n = (radius * 2.0 * s).ceil() as i32;
    let mut g = VoxelGrid::new(IVec3::new(gx_n, gr_n, gr_n));
    let k = radius / 7.5;
    let rim_r = 0.60 * radius;

    for gy in 0..gr_n {
        let dz = (gy as f32 + 0.5) / s - radius;
        for gz in 0..gr_n {
            // Vehicle -Z is forward (+tx in design space)
            let dx = radius - (gz as f32 + 0.5) / s;
            let r = dx.hypot(dz);
            if r > radius {
                continue;
            }
            let th = dz.atan2(dx);
            for gx in 0..gx_n {
                // Vehicle +X is right; `out_x` is positive toward the outer face of this wheel.
                let lx = (gx as f32 + 0.5) / s - gx_n as f32 * 0.5 / s;
                let out_x = if left { -lx } else { lx };
                // Outer chrome hub cap extends past half_w
                if out_x >= half_w - 0.3 && out_x < half_w + 0.34 && r < 0.7 * k.sqrt() {
                    g.set(IVec3::new(gx, gy, gz), CHROME);
                    continue;
                }
                if lx.abs() >= half_w {
                    continue;
                }
                let t = lx.abs() / half_w;
                let mut vox = EMPTY;
                // Carcass
                if r <= (radius - 0.75) - 1.1 * t.powi(4) {
                    vox = TIRE;
                }
                // Chevron tread lugs
                let ph = th * lugs / TAU - 0.9 * t + if out_x < 0.0 { 0.5 } else { 0.0 };
                if r <= radius - 0.55 * t.powi(3) && r > radius - 1.2 && frac(ph) < 0.42 && t > 0.04 {
                    vox = TIRE;
                }
                // Inner rim recess
                if r < rim_r {
                    vox = EMPTY;
                    let depth = if r < rim_r - 0.45 { 0.9 } else { 0.25 };
                    if lx.abs() < half_w - depth {
                        vox = RIM;
                    }
                    let face_hole = lx.abs() >= half_w - 0.9 - V && lx.abs() < half_w - 0.9;
                    if face_hole
                        && (r - 0.66 * rim_r).abs() < 0.14 * rim_r
                        && (frac(th * 6.0 / TAU) - 0.5).abs() < 0.24
                    {
                        vox = DARK;
                    }
                    if r < 1.45 * k.sqrt() && lx.abs() < half_w - 0.2 {
                        vox = HUB;
                    }
                    let face_bolt = lx.abs() >= half_w - 0.9 && lx.abs() < half_w - 0.9 + V;
                    if face_bolt
                        && (r - 2.3 * k.sqrt()).abs() < 0.3
                        && (frac(th * 8.0 / TAU) - 0.5).abs() < 0.13
                    {
                        vox = CHROME;
                    }
                }
                if vox != EMPTY {
                    g.set(IVec3::new(gx, gy, gz), vox);
                }
            }
        }
    }
    g
}

pub fn tractor_wheel(rear: bool, left: bool) -> VoxelGrid {
    if rear {
        build_wheel(REAR_WHEEL_RADIUS, REAR_WHEEL_WIDTH, 22.0, left)
    } else {
        build_wheel(FRONT_WHEEL_RADIUS, FRONT_WHEEL_WIDTH, 16.0, left)
    }
}

/// Fluffy voxel cloud (at 0.2 m voxel scale -> render with `scale: 2.0`).
pub fn cloud(seed: u64) -> VoxelGrid {
    // 12m x 3.6m x 8m at 0.2m voxels -> 60 x 18 x 40
    let mut g = VoxelGrid::new(IVec3::new(60, 18, 40));
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut next_f = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let cols = [CLOUD, CLOUD, CLOUD2];
    for _ in 0..6 {
        let cx = -3.4 + next_f() * 6.8;
        let cy = -1.6 + next_f() * 3.2;
        let rr = 1.3 + next_f() * 1.0;
        let (rx, ry, rz) = (rr, rr * 0.8, rr * 0.7);
        for gy in 0..18 {
            let z = (gy as f32 + 0.5) * 0.2;
            if z <= 0.6 {
                continue;
            }
            for gz in 0..40 {
                let y = -4.0 + (gz as f32 + 0.5) * 0.2;
                for gx in 0..60 {
                    let x = -6.0 + (gx as f32 + 0.5) * 0.2;
                    let d = ((x - cx) / rx).powi(2) + ((y - cy) / ry).powi(2) + ((z - 1.0) / rz).powi(2);
                    if d <= 1.0 {
                        let s = (1.1 - z / 2.2).clamp(0.0, 0.99);
                        let k = ((s * cols.len() as f32) as usize).min(cols.len() - 1);
                        g.set(IVec3::new(gx, gy, gz), cols[k]);
                    }
                }
            }
        }
    }
    g
}

fn fill(
    g: &mut VoxelGrid,
    x: std::ops::RangeInclusive<i32>,
    y: std::ops::RangeInclusive<i32>,
    z: std::ops::RangeInclusive<i32>,
    v: Voxel,
) {
    for yy in y {
        for zz in z.clone() {
            for xx in x.clone() {
                g.set(IVec3::new(xx, yy, zz), v);
            }
        }
    }
}

/// A person 18 cubes tall, facing -Z.
pub fn person() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(8, 18, 4));
    fill(&mut g, 2..=3, 0..=1, 0..=3, BOOTS);
    fill(&mut g, 4..=5, 0..=1, 0..=3, BOOTS);
    fill(&mut g, 2..=5, 2..=7, 1..=3, TROUSERS);
    fill(&mut g, 2..=5, 8..=12, 1..=3, SHIRT);
    fill(&mut g, 0..=1, 9..=12, 1..=3, SHIRT);
    fill(&mut g, 6..=7, 9..=12, 1..=3, SHIRT);
    fill(&mut g, 0..=1, 6..=8, 1..=3, PLAYER_SKIN);
    fill(&mut g, 6..=7, 6..=8, 1..=3, PLAYER_SKIN);
    fill(&mut g, 2..=5, 13..=16, 0..=3, PLAYER_SKIN);
    fill(&mut g, 2..=5, 17..=17, 0..=3, HAIR);
    fill(&mut g, 2..=5, 14..=16, 3..=3, HAIR);
    g.set(IVec3::new(2, 15, 0), BOOTS);
    g.set(IVec3::new(5, 15, 0), BOOTS);
    g
}

/// A stubby rifle pointing along -Z.
pub fn gun() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(2, 4, 12));
    fill(&mut g, 0..=1, 2..=3, 4..=11, GUNMETAL);
    fill(&mut g, 0..=1, 3..=3, 0..=3, GUNMETAL);
    fill(&mut g, 0..=1, 0..=1, 8..=9, GRIP);
    fill(&mut g, 0..=1, 1..=1, 10..=11, GRIP);
    g
}

pub fn grenade() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(2, 3, 2));
    fill(&mut g, 0..=1, 0..=1, 0..=1, SHELL);
    fill(&mut g, 0..=1, 2..=2, 0..=1, SHELL_BAND);
    g
}

/// A wider twin-barrel wooden-stock shotgun pointing along -Z.
pub fn shotgun() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(3, 4, 13));
    // Twin barrels + centre rib
    fill(&mut g, 0..=0, 2..=3, 0..=7, GUNMETAL);
    fill(&mut g, 2..=2, 2..=3, 0..=7, GUNMETAL);
    fill(&mut g, 1..=1, 2..=2, 0..=7, STEEL);
    // Wooden pump forend
    fill(&mut g, 0..=2, 1..=1, 3..=6, WOOD2);
    // Receiver
    fill(&mut g, 0..=2, 1..=3, 7..=9, DARK);
    // Grip & wooden stock
    fill(&mut g, 1..=1, 0..=1, 9..=10, GRIP);
    fill(&mut g, 0..=2, 0..=2, 10..=12, WOOD1);
    g
}

/// An olive/dark bazooka rocket launcher pointing along -Z.
pub fn rocket_launcher() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(4, 5, 16));
    // Main olive tube
    fill(&mut g, 0..=3, 2..=4, 1..=14, SHELL);
    // Warning band
    fill(&mut g, 0..=3, 2..=4, 3..=3, SHELL_BAND);
    // Dark front muzzle & rear exhaust bell
    fill(&mut g, 0..=3, 2..=4, 0..=0, DARK);
    fill(&mut g, 1..=2, 3..=3, 0..=0, BLACK);
    fill(&mut g, 0..=3, 2..=4, 15..=15, DARK);
    fill(&mut g, 1..=2, 3..=3, 15..=15, BLACK);
    // Grips & side sight
    fill(&mut g, 1..=2, 0..=1, 7..=8, BLACK);
    fill(&mut g, 1..=2, 0..=1, 3..=4, DARK);
    fill(&mut g, 0..=0, 4..=4, 5..=6, RED);
    g
}

/// A compact warhead rocket projectile pointing along -Z.
pub fn rocket() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(3, 3, 7));
    // Red warhead nose
    g.set(IVec3::new(1, 1, 0), RED);
    fill(&mut g, 0..=2, 1..=1, 1..=1, RED);
    fill(&mut g, 1..=1, 0..=2, 1..=1, RED);
    // Olive/steel fuselage
    fill(&mut g, 0..=2, 1..=1, 2..=4, SHELL);
    fill(&mut g, 1..=1, 0..=2, 2..=4, SHELL);
    fill(&mut g, 1..=1, 1..=1, 2..=5, STEEL);
    // Rear fins + orange thruster
    fill(&mut g, 0..=2, 1..=1, 5..=6, DARK);
    fill(&mut g, 1..=1, 0..=2, 5..=6, DARK);
    g.set(IVec3::new(1, 1, 6), ORANGE);
    g
}

/// A handheld C4 radio detonator with a red trigger button.
pub fn c4_detonator() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(3, 5, 4));
    // Handheld radio body
    fill(&mut g, 0..=2, 0..=3, 1..=3, DARK);
    // Yellow guard strip
    fill(&mut g, 0..=2, 3..=3, 1..=1, SHELL_BAND);
    // Red trigger button
    g.set(IVec3::new(1, 4, 2), TAIL);
    // Chrome antenna & status light
    g.set(IVec3::new(2, 4, 1), CHROME);
    g.set(IVec3::new(0, 2, 0), LIGHT);
    g
}

/// A brick C4 explosive charge with straps and red/yellow detonator pack.
pub fn c4_charge() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(4, 3, 5));
    // Explosive brick
    fill(&mut g, 0..=3, 0..=1, 0..=4, SHELL);
    // Binding straps
    fill(&mut g, 0..=3, 0..=1, 1..=1, BLACK);
    fill(&mut g, 0..=3, 0..=1, 3..=3, BLACK);
    // Yellow pack + blinking red LED on top
    fill(&mut g, 1..=2, 2..=2, 2..=2, SHELL_BAND);
    g.set(IVec3::new(1, 2, 2), TAIL);
    g
}

/// A sleek dark-metal railgun with glowing blue/cyan accelerator coils pointing along -Z.
pub fn railgun() -> VoxelGrid {
    let mut g = VoxelGrid::new(IVec3::new(3, 4, 15));
    // Dual dark metal rails
    fill(&mut g, 0..=0, 2..=3, 0..=10, DARK);
    fill(&mut g, 2..=2, 2..=3, 0..=10, DARK);
    // Glowing cyan/blue coils down the centre channel
    for z in 1..=9 {
        let c = if z % 2 == 1 { GLASS } else { WATER2 };
        fill(&mut g, 1..=1, 2..=3, z..=z, c);
    }
    // Receiver & capacitor core
    fill(&mut g, 0..=2, 1..=3, 10..=13, GUNMETAL);
    fill(&mut g, 0..=0, 2..=2, 11..=12, GLASS);
    fill(&mut g, 2..=2, 2..=2, 11..=12, GLASS);
    // Pistol grip & rear stock
    fill(&mut g, 1..=1, 0..=1, 10..=11, BLACK);
    fill(&mut g, 0..=2, 1..=2, 13..=14, DARK);
    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_are_built_from_many_cubes() {
        let body = tractor_body().solid_count();
        let rw = tractor_wheel(true, true).solid_count();
        let fw = tractor_wheel(false, true).solid_count();
        let total = body + 2 * rw + 2 * fw;
        assert!(body > 80_000, "body {body}");
        assert!(rw > 10_000, "rear wheel {rw}");
        assert!(fw > 3_000, "front wheel {fw}");
        assert!(total > 100_000, "total {total}");
        assert!(person().solid_count() > 200);
        assert!(gun().solid_count() > 30);
        assert!(shotgun().solid_count() > 40);
        assert!(rocket_launcher().solid_count() > 100);
        assert!(rocket().solid_count() > 15);
        assert!(c4_detonator().solid_count() > 20);
        assert!(c4_charge().solid_count() > 30);
        assert!(railgun().solid_count() > 60);
        assert!(cloud(160).solid_count() > 500);
    }

    #[test]
    fn the_cab_is_hollow_and_the_wheels_are_separate() {
        let t = tractor_body();
        // Cab interior around tx=9, ty=10, tz=20
        let gx = ((Y1 - 10.0) * TRACTOR_SUBDIV as f32) as i32;
        let gy = (20.0 * TRACTOR_SUBDIV as f32) as i32;
        let gz = ((X1 - 9.0) * TRACTOR_SUBDIV as f32) as i32;
        assert_eq!(t.get(IVec3::new(gx, gy, gz)), EMPTY, "cab interior should be hollow");
        // No wheels baked into the body (rear wheel footprint at tx=8.5, ty=2.0, tz=2.0)
        let wg_x = ((Y1 - 2.0) * TRACTOR_SUBDIV as f32) as i32;
        let wg_y = (2.0 * TRACTOR_SUBDIV as f32) as i32;
        let wg_z = ((X1 - 8.5) * TRACTOR_SUBDIV as f32) as i32;
        assert_eq!(t.get(IVec3::new(wg_x, wg_y, wg_z)), EMPTY, "no wheel baked into body");
        // Both wheel sizes are round, have tyre/rim/hub/chrome, and are non-empty at bottom
        for rear in [true, false] {
            let w = tractor_wheel(rear, false);
            let mid_x = w.size.x / 2;
            let mid_y = w.size.y / 2;
            let mid_z = w.size.z / 2;
            assert_eq!(w.get(IVec3::new(mid_x, 0, 0)), EMPTY, "corner of round wheel");
            assert_eq!(w.get(IVec3::new(mid_x, mid_y, mid_z)), HUB, "hub at wheel centre");
            assert!((0..3).any(|y| w.get(IVec3::new(mid_x, y, mid_z)) == TIRE), "tyre reaches bottom");
        }
    }
}
