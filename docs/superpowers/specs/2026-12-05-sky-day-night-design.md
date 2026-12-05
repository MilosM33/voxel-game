# Realistic sky, day/night cycle and stronger light beams — design

Date: 2026-12-05. Builds on `2026-12-05-fine-voxels-design.md` (sun shadow map and
ray-marched haze pass, both already in `engine/src/renderer.rs` and `shader.wgsl`).

## Intent

The engine's lighting works but looks flat: the sky is one colour, the sun never moves,
and the light shafts are weak and washed out. The user wants the picture to look
**realistic**: a sky that looks like a real sky, time passing from day to night, and
light beams that are strong and good looking.

In the user's words: the beams lack "strength and look", and they want a "better skybox
so it looks realistic".

## Goals

- A sky that reads as real at every hour: deep blue overhead and paler at the horizon by
  day, orange/red around the sun at sunrise and sunset, a dusk glow, and a dark starry
  night with a moon. A visible sun disc with a glow around it. Drifting clouds.
- A day/night cycle: a clock a game can run, stop or set. The sun and moon move with it,
  and light colour, shade, fog and sky all follow.
- Light beams that are clearly visible and strong in hazy air, glow when looking towards
  the sun, and take the light's colour (warm at sunset, pale blue under the moon).
- Lighting of the world that matches the sky: warm low sun, bluish shade, dark but
  playable nights.
- Both demo games show all of it, with keys to move the clock by hand.

## Non-goals

- Volumetric (3D) clouds, cloud shadows on the ground, weather, rain.
- Point lights, lamps, torches. Sun and moon only.
- Moon phases, real star charts, seasons, latitude settings.
- Cascaded shadow maps or other shadow rework beyond what the beams need.
- Reflections, water, bloom/lens flares, temporal anti-aliasing.
- Skybox image files. No assets are added.

## Anti-goals

- A view fogged out by haze. Commit `23d2927` deliberately made haze thin with distance;
  far scenery must stay clear while beams nearby are strong.
- Nights too dark to play. At midnight the player can still see the ground, buildings
  and the tractor.
- A "game sky": banded gradients, a sun that does not line up with the shadows, colours
  that jump when the hour changes.
- The frame rate dropping noticeably in Wreck Yard (see Constraints).

## Constraints

- Rust, `wgpu` 31, `glam`, no new dependencies, no asset files.
- One WGSL file and one renderer today; the full-screen haze pass already has scene
  colour, scene depth and the shadow map bound.
- Tests render offscreen through `voxel_engine::snapshot` and skip when no GPU is
  present. Existing snapshot tests assert pixel values and will need new expectations
  where the look changes; the behaviours they check (sky is drawn, a pillar casts a
  shadow away from the sun, haze shows a shaft through a window) must still hold.
- Wreck Yard's frame rate at its default window size on the user's Mac must be no lower
  than it is today (builder's call on the bar). The on-screen counter is capped by vsync
  (`PresentMode::AutoVsync`) and the default window is 2560x1440 physical on a Retina
  screen, so the counter alone does not show headroom: the builder measures frame time
  before and after with vsync temporarily off, and keeps the new frame inside the
  display's refresh interval. If headroom is short, half-resolution beams and a sky
  texture redrawn only when the light moves are the first things to reach for.
- The crosshair and the FPS number must keep their authored colours whatever the hour.

## Approaches

**Sky**
1. **Simulated atmosphere (chosen).** Sunlight scattered through air (Rayleigh, Mie and
   ozone, single scattering), computed in the shader from the sun's direction. Every
   hour comes out of the same maths and always agrees with the shadows. Costs one small
   extra pass per frame.
2. Photo skybox images. Most photographic when still, but a moving sun needs many images
   blended, the pictured sun never matches the shadows, and it adds asset files.
3. Hand-tuned gradients per hour. Cheapest, but it is the "game sky" the user wants to
   leave behind.

**Beams**
1. **Bright-range (HDR) rendering with real in-scattering (chosen).** The scene is drawn
   into a float target in linear light and compressed for the screen by a tone mapper.
   Beams add light, are shaped by a forward-scattering phase function, and take the
   light's colour. Changes the whole picture, for the better.
2. Tune the existing blend. Quick, but the picture cannot go brighter than white, so
   beams stay washed out.

The user described outcomes and left the how; both choices above are the builder's calls,
stated to the user before this document was written.

## Design

### What a game sees (`Engine`)

- `sun_dir: Vec3` stays, and stays the single source of truth for drawing: sky, light
  colour, shadows and beams are all derived from it. A game that sets `sun_dir` by hand
  and never touches the clock gets a sky that matches.
- `moon_dir: Vec3`, new. Direction towards the moon.
- `time_of_day: f32`, new. Hours, 0..24. Default 10.0.
- `day_length: f32`, new. Real seconds for a full day. 0 (the default) stops the clock.
- `set_time_of_day(hours)`, new. Wraps into 0..24 and sets `sun_dir` and `moon_dir` from
  the hour. Sunrise is at 6:00, noon at 12:00, sunset at 18:00. The sun's path is a
  tilted arc, so it peaks around 60° up, not overhead. The moon is roughly opposite the
  sun, on a slightly different arc so it is not exactly opposite.
- The clock advances once per update tick when `day_length > 0`, inside the engine, so
  games do not have to drive it. It also runs correctly when a game is stepped in a test
  without a window.
- The clock ticks in `Engine::step_effects` (builder's call); Crystal Dig's test harness
  does not call it today and needs to.
- If a game sets `sun_dir` by hand, `time_of_day` may be stale. Exposure, stars and
  everything else drawn follow the sun's height, never the hour.
- `clouds: f32`, new. Cloud cover 0..1; 0 is a clear sky. Default 0.35.
- `haze` and `haze_range` keep their meaning (how thick the air is, how far it reaches).
  Their useful numeric range may shift with the new maths; defaults and both games are
  retuned.
- `ambient` keeps its place as the amount of fill light in shade, but now scales light
  taken from the sky's colour instead of being a flat grey fraction. Today it also dims
  direct light by `1 - ambient`; whether that stays is decided while retuning.
- `sky: [f32; 3]` is removed. The sky is no longer one colour. Both games and the README
  stop using it.
- `exposure: f32`, new. A brightness multiplier on top of the automatic one, default 1.0.

### The light

- One directional light casts shadows and beams at a time, using the one existing shadow
  map: the sun while it is above the horizon, the moon after it has set. Each one's
  strength fades to nothing as it nears the horizon, so the hand-over happens while the
  direct light is close to zero and no shadow visibly jumps.
- The sun's colour is what is left of sunlight after passing through the atmosphere
  towards the camera's position: white-ish high up, orange then red near the horizon.
  The moon's light is dim and slightly blue.
- Shade is lit by the sky: a colour taken from the simulated sky (blue by day, orange-
  tinted at dusk, dim blue at night), stronger on faces that point up.
- Exposure follows the hour automatically (bright scenes are exposed down, night is
  exposed up), smoothly, so that noon is not blown out and midnight is dim but readable.
  Night is a stylised film night, not physically dark.

### The picture pipeline

1. **Shadow pass** — unchanged in principle; lit from whichever light is active.
2. **Sky pass**, new — renders the simulated atmosphere into a small float texture
   covering all directions. Everything else looks the sky up there, so the expensive
   scattering maths runs on a few thousand texels, not on every screen pixel.
3. **Scene pass** — draws into a float (HDR) target. Palette colours are converted from
   sRGB to linear, lit by the active light and the sky, and distant terrain fades into
   the sky colour *in the direction it is seen* (so far hills meet the horizon colour
   behind them, at any hour).
4. **Final pass** (today's haze pass) — for sky pixels, draws the sky, sun disc, moon,
   stars and clouds; for all pixels, adds the beams; then applies exposure, a filmic
   tone map, and a small dither to stop banding in the sky; then writes sRGB or linear
   as the screen needs (as today).
5. **Overlay** — crosshair and FPS number are drawn after tone mapping so they keep
   their colours.

### The sky's parts

- **Atmosphere:** as above. Earth-like air; the camera is treated as standing near the
  ground whatever its height in cubes.
- **Sun disc:** a small bright disc with a soft edge, dimmed and reddened near the
  horizon by the same atmosphere, with the wide glow coming from the Mie scattering.
- **Moon:** a pale disc, visible when above the horizon, hidden by daylight naturally.
- **Stars:** procedural points, fixed to the sky and turning with the hour, fading in as
  the sky darkens. No twinkling.
- **Clouds:** one flat procedural layer high overhead, drifting slowly, lit by the
  active light's colour and the sky (white by day, orange/pink at sunset, dark grey at
  night), thinning into the horizon haze. `clouds` sets the cover.

### The beams

- Walk the air between the eye and the surface as today, but accumulate light properly:
  at each step, haze that the light reaches adds light of the light's colour, weighted
  by a forward-scattering phase function (much brighter looking towards the sun); all
  haze adds a little sky light; and haze dims what is behind it.
- Haze still thins with distance from the eye by `haze_range`, as it does today.
- For sky pixels the walk covers the same distance as far scenery, so beams do not stop
  at the skyline.
- Step count, jitter and shadow-map size are tuned so beam edges are clean, without
  breaking the frame-rate constraint.

### The games

- Both games run the clock. Wreck Yard starts in the late afternoon so the low sun rakes
  through the barn; Crystal Dig starts mid-morning. A full day takes about ten minutes.
- In both games `[` and `]` move the clock back and forward while held, and `T` pauses
  or resumes it. (None of these keys is used today.) The README's key list gains them.
- Haze is on in both, tuned so beams are strong near gaps and the distance stays clear.

### Tests

Unit tests (no GPU):
- `set_time_of_day` puts the sun up at noon, on the horizon at 6:00 and 18:00, and below
  it at midnight; the moon is up at midnight; hours wrap at 24.
- The clock advances by the right amount per tick for a given `day_length`, and stands
  still at 0.

Snapshot tests (skip without GPU), each also saving a picture for a person to look at:
- Noon: sky overhead is blue and darker than the horizon; the sun disc is the brightest
  thing in the picture.
- Sunset: the sky near the sun is warm (red above blue) and brighter than the sky
  opposite.
- Midnight: the sky is dark; lit ground is still distinguishable from shadow.
- A beam through the window (existing test scene) is brighter than the air beside it,
  and warmer at sunset than at noon.
- Crosshair pixels have the same colour at noon and at midnight.
- The existing shadow and draw tests keep their meaning with updated numbers.

### Left to the builder

- The exact scattering constants, tone-map curve, exposure curve, cloud noise, star
  density, and all tuning numbers. The target is "looks real in the saved pictures at
  noon, sunset, dusk and midnight"; the builder looks at the pictures and tunes.
- Sky texture layout and size, whether it is redrawn every frame or only when the light
  moves, and whether light and shade colours are computed on the CPU or read from it.
- How the overlay is separated from the scene pass.
- Internal structure: new files or modules, uniform layout, how the shader file is
  split if it grows too long.
- Step counts, shadow-map size, and any half-resolution tricks, within the frame-rate
  constraint.
- How fast `[` and `]` move the clock, and which compass direction the sun's arc faces
  (chosen so the late-afternoon sun comes through the Wreck Yard barn).
- README updates for the new fields and keys.
