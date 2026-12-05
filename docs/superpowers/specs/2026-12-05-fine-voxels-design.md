# Fine voxels, breakable objects and volumetric light — design

Date: 2026-12-05. Builds on `2026-12-05-voxel-engine-design.md`.

## Intent

Turn the engine into "pixel art, but in 3D": everything in a game — tractor, gun, walls,
barn, trees — is modelled from many small cubes, and comes apart cube by cube when it is
shot or rammed. Add volumetric lighting so sunlight throws shadows and visible shafts
through the holes.

## Goals

- Small cubes: a person is about 18 cubes tall instead of 2. Worlds of several hundred cubes a side stay smooth.
- Objects are their own blocks of cubes that can move, turn (around the vertical axis) and lose cubes.
- Shooting chips holes in the world and in objects. Driving a vehicle into a breakable wall knocks out the cubes in its path and slows it.
- A part of a structure cut loose from the ground falls, tumbles and rolls as one solid chunk, then comes to rest.
- Sun shadows, and light shafts in hazy air (volumetric lighting).
- A new demo: a yard with buildings to wreck, a gun, and a tractor to drive.
- The first demo (Crystal Dig) keeps working.

## Non-goals

- Loose chunks colliding with each other, with the player or with vehicles; they collide with the world only. (Once a chunk has come to rest it is part of the world again and everything collides with it.)
- Chunks breaking apart further on impact.
- Pieces breaking off moving objects: cubes shot off a tractor just fly away as debris.
- Objects tilting (pitch/roll); the tractor stays upright and follows the ground height.
- Falling pieces hitting the player or vehicles.
- Loading models from files; all models are built in code.
- Point lights, night, coloured light. One sun.

## Approaches

**Broken-off parts** (the user's decision):
1. Stay floating — cheapest, looks wrong with detailed objects.
2. Fall straight down and land — moderate work.
3. **Tumble and roll as solid chunks (chosen by the user).** Best looking; needs rigid-body physics.

**Volumetric light:**
1. **Shadow map + ray-marched haze in a screen pass (chosen).** Real shafts through real holes; one extra depth pass and one full-screen pass.
2. Screen-space "god rays" smeared from the sun's screen position — cheap, but only works when the sun is on screen and ignores holes behind the camera.
3. A 3D light grid per voxel — fits voxels, but heavy to update when things break.

## Decisions (Claude's calls unless noted)

- **Scale:** one engine unit stays one cube; games simply use more of them. Chunks grow to 32×32×32.
- **Mesher:** merges neighbouring faces of the same colour into larger rectangles ("greedy meshing") wherever corner darkening is uniform, so big flat areas cost few triangles.
- **Anchors:** each palette entry can be marked as ground. After an edit, structure next to the removed cubes is checked: a connected part that touches no ground cube (and is at most 60,000 cubes) is cut out of the world and becomes a falling piece. Larger loose parts stay put.
- **Loose chunks:** each is a rigid body with position, rotation, speed and spin; mass and balance come from its cubes. It collides with the world at sample points on its surface (at most 256), bouncing a little and gripping by friction. A chunk that has lain nearly still for half a second, or has lived 12 seconds, is written back into the world where it lies and stops being simulated. Chunks of fewer than 8 cubes just become debris. A chunk that falls out of the world is removed.
- **Objects (models):** keep their cubes and can be edited; each has its own mesh on the GPU, placed by a matrix (any rotation), so many detailed objects are cheap. Rays can hit objects, and spheres can be carved out of them.
- **Walking over rubble:** bodies can step up small ledges automatically.
- **Ramming:** the engine offers "carve everything inside this turned box that is weak enough", which a vehicle uses each update; what it cannot break stops it.
- **Lighting:** sun shadow map (2048², fitted to the world), soft-edged shadows on everything, and a full-screen pass that marches through the air between camera and scene, adding light where the air is lit. Games set sun direction and haze strength.
- **Demo — Wreck Yard:** a 384×96×384 yard with a barn, brick walls, a fence, a water tower on legs, trees and crates. On foot: gun (left button), grenade (right button). E climbs into / out of the tractor; the tractor rams through wood and brick. The title shows how many cubes have been wrecked. No win or lose.

## Left to the builder

- Exact shader maths, shadow filtering, march step count.
- Model shapes, yard layout, tuning of speeds and strengths.
