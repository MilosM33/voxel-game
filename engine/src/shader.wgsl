// One shader for everything: terrain, models, debris and the crosshair.

struct Globals {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sky: vec4<f32>,
    // x: fog start distance, y: fog end distance, z: 1 if the target wants linear colour
    fog: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

struct VertexOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip = globals.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.normal = in.normal;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    var color = in.color;
    // A zero normal marks overlay geometry (the crosshair): no light, no fog.
    if (dot(in.normal, in.normal) > 0.25) {
        let sun = max(dot(normalize(in.normal), globals.sun_dir.xyz), 0.0);
        color = color * (0.45 + 0.55 * sun);
        let dist = distance(in.world_pos, globals.camera_pos.xyz);
        let fog = smoothstep(globals.fog.x, globals.fog.y, dist);
        color = mix(color, globals.sky.rgb, fog);
    }
    // Colours are authored as ordinary sRGB; an sRGB target expects linear values.
    if (globals.fog.z > 0.5) {
        color = pow(color, vec3<f32>(2.2));
    }
    return vec4<f32>(color, 1.0);
}
