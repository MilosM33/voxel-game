// All drawing: a shadow pass seen from the sun, the scene itself, and a
// full-screen pass that adds sunlit haze (the light shafts).

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    // World to the sun's view; xy in -1..1 across the shadow map, z depth 0..1.
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sky: vec4<f32>,
    // x: distance-fog start, y: distance-fog end, z: 1 if the screen wants linear colour, w: haze density
    fog: vec4<f32>,
    // x: ambient light, y: shadow depth bias, z: size of one shadow-map texel in uv, w: view distance
    light: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;

@group(1) @binding(0) var shadow_map: texture_depth_2d;
@group(1) @binding(1) var shadow_sampler: sampler_comparison;
// Only bound for the haze pass:
@group(1) @binding(2) var scene_color: texture_2d<f32>;
@group(1) @binding(3) var scene_depth: texture_depth_2d;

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

// How much sunlight reaches a point: 1 lit, 0 shadowed. `offset` is in shadow-map uv.
fn sunlight(world: vec3<f32>, offset: vec2<f32>) -> f32 {
    let clip = globals.light_view_proj * vec4<f32>(world, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) + offset;
    // Anything the shadow map does not cover is in the open.
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || clip.z <= 0.0 || clip.z >= 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(shadow_map, shadow_sampler, uv, clip.z - globals.light.y);
}

// ---- shadow pass: depth only, seen from the sun ----

@vertex
fn vs_shadow(in: VertexIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    return globals.light_view_proj * (model * vec4<f32>(in.pos, 1.0));
}

// ---- scene pass ----

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let model = mat4x4<f32>(in.model_0, in.model_1, in.model_2, in.model_3);
    let world = model * vec4<f32>(in.pos, 1.0);
    out.clip = globals.view_proj * world;
    out.world_pos = world.xyz;
    // Turn the normal with the object; a zero normal (overlay geometry) stays zero.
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
    var color = in.color;
    // A zero normal marks overlay geometry (the crosshair): no light, no fog.
    if (dot(in.normal, in.normal) > 0.25) {
        let normal = normalize(in.normal);
        let facing = max(dot(normal, globals.sun_dir.xyz), 0.0);
        var lit = 0.0;
        if (facing > 0.0) {
            // Look the shadow up a little off the surface, and blur its edge over 3x3 texels.
            let lifted = in.world_pos + normal * 0.35;
            let texel = globals.light.z;
            for (var y = -1; y <= 1; y++) {
                for (var x = -1; x <= 1; x++) {
                    lit += sunlight(lifted, vec2<f32>(f32(x), f32(y)) * texel);
                }
            }
            lit = lit / 9.0;
        }
        let ambient = globals.light.x * (0.85 + 0.15 * normal.y);
        color = color * (ambient + (1.0 - globals.light.x) * facing * lit);
        let dist = distance(in.world_pos, globals.camera_pos.xyz);
        let fog = smoothstep(globals.fog.x, globals.fog.y, dist);
        color = mix(color, globals.sky.rgb, fog);
    }
    return vec4<f32>(color, 1.0);
}

// ---- haze pass: one triangle covering the screen ----

@vertex
fn vs_screen(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let x = f32((index << 1u) & 2u);
    let y = f32(index & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

const HAZE_STEPS: i32 = 32;
const SUN_COLOR: vec3<f32> = vec3<f32>(1.0, 0.94, 0.78);

@fragment
fn fs_screen(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(frag.xy);
    var color = textureLoad(scene_color, pixel, 0).rgb;
    let haze = globals.fog.w;
    if (haze > 0.0) {
        // Where in the world is this pixel's surface?
        let depth = textureLoad(scene_depth, pixel, 0);
        let size = vec2<f32>(textureDimensions(scene_color));
        let uv = frag.xy / size;
        let far = globals.inv_view_proj * vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
        let surface = far.xyz / far.w;
        let eye = globals.camera_pos.xyz;
        let reach = distance(surface, eye);
        let dir = normalize(surface - eye);

        // The haze thins out with distance from the eye (to nothing at a few times
        // `range`), so beams close by are strong while far scenery is not fogged out.
        // Walk through the air between the eye and the surface and measure how much of
        // the haze is in sunlight. Starting each pixel at a different offset hides the steps.
        let range = globals.light.w;
        let walk = min(reach, range * 4.0);
        let jitter = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
        var sunlit = 0.0;
        var weight = 0.0;
        for (var i = 0; i < HAZE_STEPS; i++) {
            let t = (f32(i) + jitter) / f32(HAZE_STEPS) * walk;
            let w = exp(-t / range);
            sunlit += w * sunlight(eye + dir * t, vec2<f32>(0.0));
            weight += w;
        }
        sunlit = sunlit / weight;

        // Sunlit haze glows, more so looking towards the sun; shaded haze is dim sky.
        let towards_sun = max(dot(dir, globals.sun_dir.xyz), 0.0);
        let glow = mix(globals.sky.rgb, SUN_COLOR, 0.35) * (0.85 + 0.9 * pow(towards_sun, 6.0));
        let air = mix(globals.sky.rgb * 0.35, glow, sunlit);
        let through = exp(-haze * range * (1.0 - exp(-reach / range)));
        color = color * through + air * (1.0 - through);
    }
    // Colours are authored as ordinary sRGB; an sRGB screen expects linear values.
    if (globals.fog.z > 0.5) {
        color = pow(color, vec3<f32>(2.2));
    }
    return vec4<f32>(color, 1.0);
}
