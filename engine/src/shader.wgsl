// All drawing:
// 1. Shadow pass (depth only from the active light: sun by day, moon at night)
// 2. Sky LUT pass (physically-based Rayleigh + Mie + ozone atmosphere)
// 3. Scene pass (linear HDR terrain, models, debris with directional horizon fog)
// 4. Final pass (sky, sun disc, moon, stars, clouds, HDR volumetric beams,
//    exposure, ACES filmic tone map, dither, sRGB output)
// 5. Overlay pass (crosshair and FPS counter in authored sRGB after tone mapping)

const PI: f32 = 3.14159265;
const TAU: f32 = 6.28318531;
const SKY_W: f32 = 256.0;
const SKY_H: f32 = 128.0;

// Atmosphere constants (metres, matching sky.rs).
const PLANET_R: f32 = 6360000.0;
const ATMOS_R: f32 = 6460000.0;
const VIEW_ALT: f32 = 200.0;
const H_RAYLEIGH: f32 = 8000.0;
const H_MIE: f32 = 1200.0;
const BETA_R: vec3<f32> = vec3<f32>(5.802e-6, 13.558e-6, 33.1e-6);
const BETA_MS: vec3<f32> = vec3<f32>(5.200e-6, 5.200e-6, 5.200e-6);
const BETA_ME: vec3<f32> = vec3<f32>(5.800e-6, 5.800e-6, 5.800e-6);
const BETA_O: vec3<f32> = vec3<f32>(0.650e-6, 1.881e-6, 0.085e-6);
const SUN_INTENSITY: f32 = 22.0;

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // World to active light's view; xy in -1..1 across the shadow map, z depth 0..1.
    light_view_proj: mat4x4<f32>,
    // xyz: camera position, w: elapsed seconds (for cloud drift)
    camera_pos: vec4<f32>,
    // xyz: unit sun direction, w: night_factor (0 day .. 1 deep night)
    sun_dir: vec4<f32>,
    // xyz: unit moon direction, w: cloud cover 0..1
    moon_dir: vec4<f32>,
    // xyz: active shadow-casting light direction, w: final exposure multiplier
    light_dir: vec4<f32>,
    // rgb: active light HDR colour, w: 1 if final target is hardware sRGB (expects linear)
    light_color: vec4<f32>,
    // rgb: sky overhead fill HDR colour, w: engine.ambient
    ambient_sky: vec4<f32>,
    // rgb: ground bounce fill HDR colour, w: haze density
    ambient_ground: vec4<f32>,
    // rgb: atmospheric transmittance to the sun, w: haze_range
    sun_transmittance: vec4<f32>,
    // x: distance-fog start, y: distance-fog end, z: shadow depth bias, w: shadow texel uv
    fog: vec4<f32>,
    // xyz: world size in chunks. w is unused.
    world_chunks: vec4<u32>,
};

// The world volume, so a merged face can be painted per cube. Stored as (x, z, y):
// a chunk's memory order is x, then z, then y, and this matches that without a transpose.
@group(2) @binding(0) var voxel_vol: texture_3d<u32>;
struct Palette {
    colors: array<vec4<f32>, 256>,
};
@group(2) @binding(1) var<uniform> palette: Palette;
// One texel per 2³ cubes: 0 when that block is empty, so a ray jumps it in one step.
// Wheat is spaced wider than this, so a ray through the field skips most of the air.
@group(2) @binding(2) var brick_vol: texture_3d<u32>;

@group(0) @binding(0) var<uniform> globals: Globals;

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
@group(1) @binding(2) var sky_lut: texture_2d<f32>;
@group(1) @binding(3) var sky_sampler: sampler;
// Only bound for the final pass:
@group(1) @binding(4) var scene_color: texture_2d<f32>;
@group(1) @binding(5) var scene_depth: texture_depth_2d;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    // Per object: where it stands in the world (identity for terrain).
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

// ---- colour helpers ----

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x / 12.92;
    let hi = pow((x + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, x <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = max(c, vec3<f32>(0.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---- sky LUT parameterization (non-linear near horizon for crisp sunsets) ----

fn sky_dir(uv: vec2<f32>) -> vec3<f32> {
    let phi = (uv.x - 0.5) * TAU;
    let s = uv.y * 2.0 - 1.0;
    let elev = sign(s) * s * s * (PI * 0.5);
    let ce = cos(elev);
    return vec3<f32>(cos(phi) * ce, sin(elev), sin(phi) * ce);
}

fn sky_uv(dir: vec3<f32>) -> vec2<f32> {
    let phi = atan2(dir.z, dir.x);
    let u = phi / TAU + 0.5;
    let elev = asin(clamp(dir.y, -1.0, 1.0));
    let s = sign(elev) * sqrt(abs(elev) / (PI * 0.5));
    let v = clamp(s * 0.5 + 0.5, 0.5 / SKY_H, 1.0 - 0.5 / SKY_H);
    return vec2<f32>(u, v);
}

fn sample_sky(dir: vec3<f32>) -> vec3<f32> {
    return textureSampleLevel(sky_lut, sky_sampler, sky_uv(dir), 0.0).rgb;
}

// ---- world voxel lookup (merged terrain faces) ----

fn load_voxel(p: vec3<i32>) -> u32 {
    if (any(p < vec3<i32>(0))) {
        return 0u;
    }
    let edge = globals.world_chunks.xyz * 32u;
    if (any(vec3<u32>(p) >= edge)) {
        return 0u;
    }
    return textureLoad(voxel_vol, vec3<i32>(p.x, p.z, p.y), 0).r;
}

struct FaceAxes {
    u: vec3<i32>,
    v: vec3<i32>,
}

fn face_axes(normal: vec3<f32>) -> FaceAxes {
    // Must match mesher::FACES: (u, v) with u × v = normal.
    if (normal.x > 0.5) { return FaceAxes(vec3<i32>(0, 1, 0), vec3<i32>(0, 0, 1)); }
    if (normal.x < -0.5) { return FaceAxes(vec3<i32>(0, 0, 1), vec3<i32>(0, 1, 0)); }
    if (normal.y > 0.5) { return FaceAxes(vec3<i32>(0, 0, 1), vec3<i32>(1, 0, 0)); }
    if (normal.y < -0.5) { return FaceAxes(vec3<i32>(1, 0, 0), vec3<i32>(0, 0, 1)); }
    if (normal.z > 0.5) { return FaceAxes(vec3<i32>(1, 0, 0), vec3<i32>(0, 1, 0)); }
    return FaceAxes(vec3<i32>(0, 1, 0), vec3<i32>(1, 0, 0));
}

const AO_BRIGHTNESS: array<f32, 4> = array<f32, 4>(1.0, 0.8, 0.65, 0.5);

fn ao_level(side_u: bool, side_v: bool, diagonal: bool) -> u32 {
    if (side_u && side_v) {
        return 3u;
    }
    var level = 0u;
    if (side_u) { level += 1u; }
    if (side_v) { level += 1u; }
    if (diagonal) { level += 1u; }
    return level;
}

// Same corner darkening the mesher used to bake, evaluated per voxel on a merged face.
// The eight samples are the ring around the open cell in front of the face; the four
// corners share them, so each voxel face costs eight volume reads rather than twelve.
fn ao_brightness(ip: vec3<i32>, normal: vec3<f32>, world: vec3<f32>) -> f32 {
    let axes = face_axes(normal);
    let frac = world - vec3<f32>(ip);
    let fu = clamp(dot(frac, vec3<f32>(axes.u)), 0.0, 1.0);
    let fv = clamp(dot(frac, vec3<f32>(axes.v)), 0.0, 1.0);
    let o = ip + vec3<i32>(normal);
    let u = axes.u;
    let v = axes.v;
    let n_u = load_voxel(o - u) != 0u;
    let p_u = load_voxel(o + u) != 0u;
    let n_v = load_voxel(o - v) != 0u;
    let p_v = load_voxel(o + v) != 0u;
    let b00 = AO_BRIGHTNESS[ao_level(n_u, n_v, load_voxel(o - u - v) != 0u)];
    let b10 = AO_BRIGHTNESS[ao_level(p_u, n_v, load_voxel(o + u - v) != 0u)];
    let b01 = AO_BRIGHTNESS[ao_level(n_u, p_v, load_voxel(o - u + v) != 0u)];
    let b11 = AO_BRIGHTNESS[ao_level(p_u, p_v, load_voxel(o + u + v) != 0u)];
    // fu runs along both edges; fv blends the two edges. Using fv on the
    // upper edge pins that whole edge to b11.
    return mix(mix(b00, b10, fu), mix(b01, b11, fu), fv);
}

// ---- atmosphere scattering (sky LUT pass) ----

fn ray_sphere_exit(origin: vec3<f32>, dir: vec3<f32>, radius: f32) -> f32 {
    let b = dot(origin, dir);
    let c = dot(origin, origin) - radius * radius;
    let disc = max(b * b - c, 0.0);
    return -b + sqrt(disc);
}

fn hits_planet(origin: vec3<f32>, dir: vec3<f32>) -> bool {
    let b = dot(origin, dir);
    if (b >= 0.0) {
        return false;
    }
    let c = dot(origin, origin) - PLANET_R * PLANET_R;
    return (b * b - c) > 0.0;
}

fn sun_transmittance_from(origin: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    if (hits_planet(origin, dir)) {
        return vec3<f32>(0.0);
    }
    let dist = ray_sphere_exit(origin, dir, ATMOS_R);
    const STEPS: i32 = 8;
    let step_len = dist / f32(STEPS);
    var od = vec3<f32>(0.0);
    for (var i = 0; i < STEPS; i++) {
        let t = (f32(i) + 0.5) * step_len;
        let alt = max(length(origin + dir * t) - PLANET_R, 0.0);
        let d_r = exp(-alt / H_RAYLEIGH);
        let d_m = exp(-alt / H_MIE);
        let d_o = max(0.0, 1.0 - abs(alt - 25000.0) / 15000.0);
        od += vec3<f32>(d_r, d_m, d_o) * step_len;
    }
    let tau = BETA_R * od.x + BETA_ME * od.y + BETA_O * od.z;
    return exp(-tau);
}

fn phase_rayleigh(cos_theta: f32) -> f32 {
    return (3.0 / (16.0 * PI)) * (1.0 + cos_theta * cos_theta);
}

fn phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * pow(denom, 1.5));
}

fn compute_atmosphere(raw_dir: vec3<f32>) -> vec3<f32> {
    let sun = normalize(globals.sun_dir.xyz);
    let moon = normalize(globals.moon_dir.xyz);
    // For rays below the horizon, evaluate at the horizon and softly darken into earth haze.
    let below = clamp(-raw_dir.y, 0.0, 1.0);
    let dir = normalize(vec3<f32>(raw_dir.x, max(raw_dir.y, 0.002), raw_dir.z));

    let origin = vec3<f32>(0.0, PLANET_R + VIEW_ALT, 0.0);
    let dist = ray_sphere_exit(origin, dir, ATMOS_R);

    const STEPS: i32 = 20;
    var od_v = vec3<f32>(0.0);
    var sum_r = vec3<f32>(0.0);
    var sum_m = vec3<f32>(0.0);
    var sum_multi = vec3<f32>(0.0);

    for (var i = 0; i < STEPS; i++) {
        // Quadratic spacing packs samples near the dense lower atmosphere.
        let f0 = f32(i) / f32(STEPS);
        let f1 = f32(i + 1) / f32(STEPS);
        let t0 = dist * f0 * f0;
        let t1 = dist * f1 * f1;
        let dt = t1 - t0;
        let t = 0.5 * (t0 + t1);

        let p = origin + dir * t;
        let alt = max(length(p) - PLANET_R, 0.0);
        let d_r = exp(-alt / H_RAYLEIGH);
        let d_m = exp(-alt / H_MIE);
        let d_o = max(0.0, 1.0 - abs(alt - 25000.0) / 15000.0);

        let seg_od = vec3<f32>(d_r, d_m, d_o) * dt;
        let mid_od = od_v + seg_od * 0.5;
        let t_v = exp(-(BETA_R * mid_od.x + BETA_ME * mid_od.y + BETA_O * mid_od.z));
        od_v += seg_od;

        let t_s = sun_transmittance_from(p, sun);
        let scatter = t_v * t_s * dt;
        sum_r += scatter * d_r;
        sum_m += scatter * d_m;
        // Soft isotropic multiple-scattering approximation keeps twilight and zenith rich.
        let sun_up = smoothstep(-0.18, 0.25, sun.y);
        sum_multi += t_v * (BETA_R * d_r + BETA_MS * d_m) * dt * sun_up * 0.08;
    }

    let cos_sun = dot(dir, sun);
    let pr = phase_rayleigh(cos_sun);
    let pm = phase_hg(cos_sun, 0.78);
    var sky = SUN_INTENSITY * (BETA_R * pr * sum_r + BETA_MS * pm * sum_m + sum_multi);

    // Night sky: deep indigo airglow + faint moonlit Rayleigh scatter.
    let night_grad = mix(vec3<f32>(0.0045, 0.0085, 0.022), vec3<f32>(0.0008, 0.0018, 0.006), pow(dir.y, 0.45));
    let moon_up = smoothstep(-0.05, 0.25, moon.y);
    let cos_moon = dot(dir, moon);
    let moon_glow = vec3<f32>(0.006, 0.009, 0.018) * moon_up * (0.35 + 2.2 * phase_hg(cos_moon, 0.65));
    sky += (night_grad + moon_glow) * (0.15 + 0.85 * globals.sun_dir.w);

    // Below-horizon atmospheric mist blend (no harsh seam at the horizon).
    if (below > 0.0) {
        let mist = sky * 0.45 + globals.ambient_sky.rgb * 0.06;
        sky = mix(sky, mist, smoothstep(0.0, 0.45, below));
    }
    return sky;
}

// ---- shadow lookup ----

fn sunlight(world: vec3<f32>, offset: vec2<f32>) -> f32 {
    let clip = globals.light_view_proj * vec4<f32>(world, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) + offset;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || clip.z <= 0.0 || clip.z >= 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, clip.z - globals.fog.z);
}

// ---- pass 1: shadow pass ----

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    return globals.light_view_proj * (model * vec4<f32>(in.pos, 1.0));
}

// ---- full-screen triangle vertex shader (shared by sky LUT and final pass) ----

@vertex
fn vs_screen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

// ---- pass 2: sky LUT ----

@fragment
fn fs_sky(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = frag.xy / vec2<f32>(SKY_W, SKY_H);
    let dir = sky_dir(uv);
    return vec4<f32>(compute_atmosphere(dir), 1.0);
}

// ---- pass 3: scene pass (linear HDR) ----

const FACE_NORMAL: array<vec3<f32>, 6> = array<vec3<f32>, 6>(
    vec3<f32>(1.0, 0.0, 0.0),
    vec3<f32>(-1.0, 0.0, 0.0),
    vec3<f32>(0.0, 1.0, 0.0),
    vec3<f32>(0.0, -1.0, 0.0),
    vec3<f32>(0.0, 0.0, 1.0),
    vec3<f32>(0.0, 0.0, -1.0),
);

fn shade(albedo: vec3<f32>, normal: vec3<f32>, world_pos: vec3<f32>) -> vec4<f32> {
    let light_dir = globals.light_dir.xyz;
    let facing = max(dot(normal, light_dir), 0.0);

    // One hardware 2x2 comparison. The shadow map is already about one voxel per
    // texel, so extra taps mostly re-read the same neighbourhood.
    var lit = 0.0;
    if (facing > 0.0 && dot(globals.light_color.rgb, globals.light_color.rgb) > 1e-8) {
        lit = sunlight(world_pos + normal * 0.35, vec2<f32>(0.0));
    }

    // Hemisphere sky fill: upward faces catch sky colour, downward faces catch ground bounce.
    let hemi = mix(globals.ambient_ground.rgb, globals.ambient_sky.rgb, normal.y * 0.5 + 0.5);
    let ambient_light = hemi * globals.ambient_sky.w;
    let direct_light = globals.light_color.rgb * facing * lit;
    var color = albedo * (ambient_light + direct_light);

    // Distance fog blends into the simulated sky colour in the view direction.
    let to_surf = world_pos - globals.camera_pos.xyz;
    let dist = length(to_surf);
    let fog = smoothstep(globals.fog.x, globals.fog.y, dist);
    if (fog > 0.0) {
        let view_dir = to_surf / max(dist, 1e-4);
        let fog_sky = sample_sky(view_dir);
        color = mix(color, fog_sky, fog);
    }

    return vec4<f32>(color, 1.0);
}

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let world = model * vec4<f32>(in.pos, 1.0);
    out.clip = globals.view_proj * world;
    out.world_pos = world.xyz;
    var normal = (model * vec4<f32>(in.normal, 0.0)).xyz;
    if (dot(normal, normal) > 1e-12) {
        normal = normalize(normal);
    }
    out.normal = normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return shade(srgb_to_linear(in.color), normalize(in.normal), in.world_pos);
}

// xyz: voxel-edge position (exact integers, so 16-bit is lossless), w: face index.
struct SurfaceIn {
    @location(0) packed: vec4<u32>,
};

@vertex
fn vs_world(in: SurfaceIn) -> VertexOut {
    var out: VertexOut;
    let pos = vec3<f32>(in.packed.xyz);
    let normal = FACE_NORMAL[in.packed.w];
    out.clip = globals.view_proj * vec4<f32>(pos, 1.0);
    out.world_pos = pos;
    out.normal = normal;
    out.color = vec3<f32>(1.0);
    return out;
}

@vertex
fn vs_shadow_world(in: SurfaceIn) -> @builtin(position) vec4<f32> {
    return globals.light_view_proj * vec4<f32>(vec3<f32>(in.packed.xyz), 1.0);
}

// A far cluster is one box. The fragment walks the voxel volume, so every cube is
// still there, but the cluster is a handful of triangles instead of a million.
struct ProxyIn {
    @location(0) corner: vec4<f32>,
    @location(1) origin: vec4<f32>,
    @location(2) mask: vec4<u32>,
};

struct ProxyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) @interpolate(flat) origin: vec3<f32>,
    @location(2) @interpolate(flat) mask0: u32,
    @location(3) @interpolate(flat) mask1: u32,
};

struct ProxyFrag {
    @builtin(frag_depth) depth: f32,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_proxy(in: ProxyIn) -> ProxyOut {
    var out: ProxyOut;
    let world = in.origin.xyz + in.corner.xyz * 128.0;
    out.clip = globals.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    out.origin = in.origin.xyz;
    out.mask0 = in.mask.x;
    out.mask1 = in.mask.y;
    return out;
}

// The box face the ray actually entered. An oblique ray's longest axis is often a
// different one, and using that axis lights and shadows the wrong side of the cube.
fn box_face_normal(enter: vec3<f32>, origin: vec3<f32>) -> vec3<f32> {
    let rel = enter - origin;
    var best = rel.x;
    var normal = vec3<f32>(-1.0, 0.0, 0.0);
    if (rel.y < best) { best = rel.y; normal = vec3<f32>(0.0, -1.0, 0.0); }
    if (rel.z < best) { best = rel.z; normal = vec3<f32>(0.0, 0.0, -1.0); }
    let far = vec3<f32>(128.0) - rel;
    if (far.x < best) { best = far.x; normal = vec3<f32>(1.0, 0.0, 0.0); }
    if (far.y < best) { best = far.y; normal = vec3<f32>(0.0, 1.0, 0.0); }
    if (far.z < best) { normal = vec3<f32>(0.0, 0.0, 1.0); }
    return normal;
}

const BRICK: i32 = 2;

fn brick_empty(cell: vec3<i32>) -> bool {
    let b = cell / BRICK;
    return textureLoad(brick_vol, vec3<i32>(b.x, b.z, b.y), 0).r == 0u;
}

struct Skip {
    t: f32,
    normal: vec3<f32>,
}

// Step out through the far side of an axis-aligned block. `normal` is the face crossed.
fn skip_box(enter: vec3<f32>, dir: vec3<f32>, base: vec3<f32>, size: f32) -> Skip {
    var best = 1e20;
    var normal = vec3<f32>(0.0, 1.0, 0.0);
    if (dir.x > 1e-6) {
        let tt = (base.x + size - enter.x) / dir.x;
        if (tt < best) { best = tt; normal = vec3<f32>(-1.0, 0.0, 0.0); }
    } else if (dir.x < -1e-6) {
        let tt = (base.x - enter.x) / dir.x;
        if (tt < best) { best = tt; normal = vec3<f32>(1.0, 0.0, 0.0); }
    }
    if (dir.y > 1e-6) {
        let tt = (base.y + size - enter.y) / dir.y;
        if (tt < best) { best = tt; normal = vec3<f32>(0.0, -1.0, 0.0); }
    } else if (dir.y < -1e-6) {
        let tt = (base.y - enter.y) / dir.y;
        if (tt < best) { best = tt; normal = vec3<f32>(0.0, 1.0, 0.0); }
    }
    if (dir.z > 1e-6) {
        let tt = (base.z + size - enter.z) / dir.z;
        if (tt < best) { best = tt; normal = vec3<f32>(0.0, 0.0, -1.0); }
    } else if (dir.z < -1e-6) {
        let tt = (base.z - enter.z) / dir.z;
        if (tt < best) { best = tt; normal = vec3<f32>(0.0, 0.0, 1.0); }
    }
    return Skip(best + 0.02, normal);
}

fn chunk_occupied(mask0: u32, mask1: u32, chunk: vec3<i32>) -> bool {
    let bit = u32(chunk.x + 4 * chunk.z + 16 * chunk.y);
    let word = select(mask0, mask1, bit >= 32u);
    return ((word >> (bit & 31u)) & 1u) != 0u;
}

struct March {
    hit: bool,
    pos: vec3<f32>,
    normal: vec3<f32>,
}

fn march_cluster(enter: vec3<f32>, dir: vec3<f32>, origin: vec3<f32>, mask0: u32, mask1: u32) -> March {
    let origin_i = vec3<i32>(floor(origin + vec3<f32>(0.5)));
    let end = origin_i + vec3<i32>(128);
    var t = 0.02;
    var normal = box_face_normal(enter, origin);
    for (var hop = 0; hop < 64; hop++) {
        let pos = enter + dir * t;
        let cell0 = vec3<i32>(floor(pos));
        if (any(cell0 < origin_i) || any(cell0 >= end)) { break; }
        let chunk = (cell0 - origin_i) / 32;
        if (!chunk_occupied(mask0, mask1, chunk)) {
            let skipped = skip_box(enter, dir, vec3<f32>(origin_i + chunk * 32), 32.0);
            if (!(skipped.t > t)) { break; }
            t = skipped.t;
            normal = skipped.normal;
            continue;
        }
        let chunk_min = origin_i + chunk * 32;
        let chunk_max = chunk_min + vec3<i32>(32);
        // Empty 2³ blocks are one hop. A straight line crosses at most 32+32+32 cells.
        var stepped_out = false;
        for (var step = 0; step < 128; step++) {
            let p = enter + dir * t;
            let cell = vec3<i32>(floor(p));
            if (any(cell < chunk_min) || any(cell >= chunk_max) || any(cell < origin_i) || any(cell >= end)) {
                stepped_out = true;
                break;
            }
            if (brick_empty(cell)) {
                let skipped = skip_box(enter, dir, vec3<f32>((cell / BRICK) * BRICK), f32(BRICK));
                if (!(skipped.t > t)) { break; }
                t = skipped.t;
                normal = skipped.normal;
                continue;
            }
            if (load_voxel(cell) != 0u) {
                // The face we crossed into this cell. +Z sits on cell.z + 1, -Z on cell.z.
                let face = vec3<f32>(cell) + vec3<f32>(0.5) + normal * 0.5;
                return March(true, face, normal);
            }
            var best = 1e20;
            var axis = 0;
            if (abs(dir.x) > 1e-6) {
                let plane = select(f32(cell.x), f32(cell.x + 1), dir.x > 0.0);
                let tt = (plane - enter.x) / dir.x;
                if (tt > t && tt < best) { best = tt; axis = 0; }
            }
            if (abs(dir.y) > 1e-6) {
                let plane = select(f32(cell.y), f32(cell.y + 1), dir.y > 0.0);
                let tt = (plane - enter.y) / dir.y;
                if (tt > t && tt < best) { best = tt; axis = 1; }
            }
            if (abs(dir.z) > 1e-6) {
                let plane = select(f32(cell.z), f32(cell.z + 1), dir.z > 0.0);
                let tt = (plane - enter.z) / dir.z;
                if (tt > t && tt < best) { best = tt; axis = 2; }
            }
            if (best > 1e19) { break; }
            t = best + 0.001;
            if (axis == 0) { normal = vec3<f32>(-sign(dir.x), 0.0, 0.0); }
            else if (axis == 1) { normal = vec3<f32>(0.0, -sign(dir.y), 0.0); }
            else { normal = vec3<f32>(0.0, 0.0, -sign(dir.z)); }
        }
        // The walk already crossed into the next chunk. Jumping back to this
        // chunk's exit would stop the ray and leave a hole.
        if (stepped_out) { continue; }
        let skipped = skip_box(enter, dir, vec3<f32>(chunk_min), 32.0);
        if (!(skipped.t > t)) { break; }
        t = skipped.t;
        normal = skipped.normal;
    }
    return March(false, enter, normal);
}

@fragment
fn fs_proxy(in: ProxyOut) -> ProxyFrag {
    let eye = globals.camera_pos.xyz;
    let dir = normalize(in.world_pos - eye);
    let hit = march_cluster(in.world_pos, dir, in.origin, in.mask0, in.mask1);
    if (!hit.hit) {
        discard;
    }
    let normal = normalize(hit.normal);
    let ip = vec3<i32>(floor(hit.pos - normal * 0.5));
    let rgb = palette.colors[load_voxel(ip)].rgb;
    let ao = ao_brightness(ip, normal, hit.pos);
    let clip = globals.view_proj * vec4<f32>(hit.pos, 1.0);
    var out: ProxyFrag;
    out.depth = clip.z / max(clip.w, 1e-6);
    out.color = shade(srgb_to_linear(rgb * ao), normal, hit.pos);
    return out;
}

@fragment
fn fs_world(in: VertexOut) -> @location(0) vec4<f32> {
    let normal = normalize(in.normal);
    // Half a voxel into the solid, so the sample stays on this cube at the face boundary.
    let ip = vec3<i32>(floor(in.world_pos - normal * 0.5));
    let voxel = load_voxel(ip);
    let rgb = palette.colors[voxel].rgb;
    let ao = ao_brightness(ip, normal, in.world_pos);
    return shade(srgb_to_linear(rgb * ao), normal, in.world_pos);
}

// ---- procedural sky details (stars, clouds, sun & moon discs) ----

fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.yxz + 33.33);
    return fract((q.xxy + q.yxx) * q.zyx);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i + vec2<f32>(0.0, 0.0));
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm_clouds(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var a = 0.5;
    var q = p;
    let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
    for (var i = 0; i < 5; i++) {
        v += a * value_noise(q);
        q = rot * q * 2.04 + vec2<f32>(17.3, 9.2);
        a *= 0.5;
    }
    return v;
}

fn render_stars(dir: vec3<f32>) -> vec3<f32> {
    let night = globals.sun_dir.w;
    if (night <= 0.005 || dir.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    // Rotate celestial sphere using an angle derived from sun_dir so stars turn with the hour
    // and never depend on stale time_of_day.
    let sun = globals.sun_dir.xyz;
    let theta = atan2(sun.y, -sun.x);
    let ct = cos(theta);
    let st = sin(theta);
    let cel = vec3<f32>(dir.x * ct + dir.y * st, -dir.x * st + dir.y * ct, dir.z);

    let scale = 170.0;
    let cell = floor(cel * scale);
    let local = fract(cel * scale) - 0.5;
    let rnd = hash33(cell);
    // Keep only sparse cells as stars.
    if (rnd.x < 0.965) {
        return vec3<f32>(0.0);
    }
    let offset = (rnd - 0.5) * 0.6;
    let d = length(local - offset);
    let mag = (rnd.x - 0.965) / 0.035;
    let spot = smoothstep(0.22, 0.02, d) * (0.25 + 0.75 * mag * mag);
    let tint = mix(vec3<f32>(0.75, 0.86, 1.0), vec3<f32>(1.0, 0.92, 0.78), rnd.y);
    let horizon_fade = smoothstep(0.0, 0.22, dir.y);
    return tint * spot * night * horizon_fade * 0.95;
}

fn render_sky_pixel(dir: vec3<f32>) -> vec3<f32> {
    var sky = sample_sky(dir);
    let sun = normalize(globals.sun_dir.xyz);
    let moon = normalize(globals.moon_dir.xyz);
    let above_horizon = smoothstep(-0.015, 0.015, dir.y);

    // Stars behind sun, moon and clouds.
    sky += render_stars(dir);

    // Sun disc with soft limb, reddened and dimmed near horizon by the same atmosphere.
    let cos_sun = dot(dir, sun);
    let sun_disc = smoothstep(cos(0.018), cos(0.011), cos_sun);
    if (sun_disc > 0.0 && above_horizon > 0.0) {
        sky += globals.sun_transmittance.rgb * 85.0 * sun_disc * above_horizon;
    }

    // Moon disc with subtle surface mottling; naturally hidden by bright daylight.
    let cos_moon = dot(dir, moon);
    let moon_disc = smoothstep(cos(0.024), cos(0.017), cos_moon);
    if (moon_disc > 0.0 && above_horizon > 0.0) {
        let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(moon.y) > 0.95);
        let right = normalize(cross(up_ref, moon));
        let up = cross(moon, right);
        let local = vec2<f32>(dot(dir - moon, right), dot(dir - moon, up)) / 0.024;
        let maria = 0.78 + 0.22 * value_noise(local * 3.8 + vec2<f32>(4.2, 1.7));
        let moon_col = vec3<f32>(0.55, 0.62, 0.74) * maria;
        sky = mix(sky, sky * 0.2 + moon_col, moon_disc * above_horizon);
    }

    // Flat procedural cloud layer overhead, drifting slowly and thinning into horizon haze.
    let cover = clamp(globals.moon_dir.w, 0.0, 1.0);
    if (cover > 0.005 && dir.y > 0.012) {
        let cloud_t = 1.0 / dir.y;
        let drift = vec2<f32>(globals.camera_pos.w * 0.0045, globals.camera_pos.w * 0.0018);
        let uv = dir.xz * cloud_t * 0.32 + drift;
        let n = fbm_clouds(uv);
        let threshold = mix(0.82, 0.30, cover);
        let density = smoothstep(threshold, threshold + 0.28, n);
        if (density > 0.001) {
            // Subtle self-shading by sampling noise slightly towards the active light.
            let ldir = globals.light_dir.xyz;
            let n_lit = fbm_clouds(uv + ldir.xz * 0.07);
            let shade = clamp(0.65 + (n - n_lit) * 2.2, 0.35, 1.0);
            let silver = 0.5 + 1.4 * phase_hg(max(dot(dir, ldir), 0.0), 0.55);
            let cloud_direct = globals.light_color.rgb * 0.28 * shade * (0.7 + 0.3 * silver);
            let cloud_amb = globals.ambient_sky.rgb * 0.55;
            let cloud_col = cloud_direct + cloud_amb;
            let horizon_fade = smoothstep(0.012, 0.22, dir.y);
            let alpha = density * horizon_fade * 0.88;
            sky = mix(sky, cloud_col, alpha);
        }
    }

    return sky;
}

// ---- pass 4: final pass (sky + HDR volumetric beams + tone map + dither) ----

const HAZE_STEPS: i32 = 8;

@fragment
fn fs_screen(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    let depth = textureLoad(scene_depth, pixel, 0);
    let size = vec2<f32>(textureDimensions(scene_color));
    let uv = frag.xy / size;
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let eye = globals.camera_pos.xyz;

    let is_sky = depth >= 0.999999;
    let world_h = globals.inv_view_proj * vec4<f32>(ndc, select(depth, 1.0, is_sky), 1.0);
    let world_pt = world_h.xyz / world_h.w;
    let to_pt = world_pt - eye;
    let dir = normalize(to_pt);

    var color: vec3<f32>;
    if (is_sky) {
        color = render_sky_pixel(dir);
    } else {
        color = textureLoad(scene_color, pixel, 0).rgb;
    }

    // HDR volumetric light beams (energy-conserving ray march with forward scattering).
    let haze = globals.ambient_ground.w;
    if (haze > 0.0) {
        let range = globals.sun_transmittance.w;
        let max_walk = range * 4.0;
        let reach = select(length(to_pt), max_walk, is_sky);
        let walk = min(reach, max_walk);
        let dt = walk / f32(HAZE_STEPS);

        let jitter = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
        let cos_light = dot(dir, globals.light_dir.xyz);
        // Dual-lobe phase: warm forward glow towards the sun without blinding washout,
        // plus clean side visibility for shafts through gaps.
        let phase = min(0.55 * phase_hg(cos_light, 0.50) * 4.0 * PI + 0.45, 3.0);
        let direct_scatter = globals.light_color.rgb * phase * 0.42;
        let ambient_scatter = globals.ambient_sky.rgb * 0.05;

        var in_scatter = vec3<f32>(0.0);
        var transmittance = 1.0;
        for (var i = 0; i < HAZE_STEPS; i++) {
            let t = (f32(i) + jitter) * dt;
            let sigma = haze * exp(-t / range);
            let step_tau = sigma * dt;
            let step_trans = exp(-step_tau);
            let lit = sunlight(eye + dir * t, vec2<f32>(0.0));
            let scatter = direct_scatter * lit + ambient_scatter;
            in_scatter += transmittance * scatter * (1.0 - step_trans);
            transmittance *= step_trans;
        }
        color = color * transmittance + in_scatter;
    }

    // Exposure + ACES filmic tone map.
    color = aces_filmic(color * globals.light_dir.w);

    // Convert to sRGB, apply small triangular dither to eliminate sky banding,
    // and convert back to linear only if the presentation target is hardware sRGB.
    let d1 = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
    let d2 = fract(52.9829189 * fract(dot(frag.xy + vec2<f32>(11.0, 23.0), vec2<f32>(0.06711056, 0.00583715))));
    let dither = (d1 - d2) / 255.0;
    var srgb = clamp(linear_to_srgb(color) + dither, vec3<f32>(0.0), vec3<f32>(1.0));
    if (globals.light_color.w > 0.5) {
        srgb = srgb_to_linear(srgb);
    }
    return vec4<f32>(srgb, 1.0);
}

// ---- pass 5: overlay pass (crosshair & FPS counter, post tone-mapping) ----

struct OverlayIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct OverlayOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_overlay(in: OverlayIn) -> OverlayOut {
    var out: OverlayOut;
    out.clip = globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_overlay(in: OverlayOut) -> @location(0) vec4<f32> {
    var c = in.color;
    if (globals.light_color.w > 0.5) {
        c = srgb_to_linear(c);
    }
    return vec4<f32>(c, 1.0);
}
