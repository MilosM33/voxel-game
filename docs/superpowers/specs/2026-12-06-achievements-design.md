# Achievements with an in-game preview — design

Date: 2026-12-06.

## Intent

The user wants an achievement system, and to be able to look through the achievements
from inside the game. In their words the achievements are a "long term goal, but also
early events, like cut first wheat, ... cut 1000 wheat, play time 5 minutes, enter
tractor".

So there are two kinds: quick ones a new player trips over in the first minutes, and
long ones that take many sessions. Long ones only make sense if progress survives
closing the game.

## Goals

- A game can declare achievements and report what the player did; the engine decides
  when one unlocks.
- A banner on screen when an achievement unlocks.
- A panel, opened with a key, listing every achievement of the running game: unlocked or
  locked, what it asks for, and how far along the player is.
- Progress and unlocks are saved to disk and survive restarts and world rebuilds (`R`).
- Micro Yard ships with a first set (below).
- The engine can draw text on screen. Nothing in it can today: the only glyphs are the
  3×5 digits of the FPS counter, and games put their status in the window title.

## Non-goals

- Achievements for Wreck Yard and Crystal Dig. The system is in the engine so they can
  be added later, but this work does not add any.
- Hidden/secret achievements. Every locked one shows its condition and progress.
- Scrolling or paging in the panel. One screen; the Micro Yard set must fit at 1280×720.
- Pausing the game while the panel is open. The engine has no pause; the game keeps
  running under the panel.
- Sounds, icons, rewards, points, online/Steam integration.
- A reset key. Deleting the save file resets progress.
- Moving the existing window-title HUD onto the screen.
- Lower-case letters, accents, translation.

## Anti-goals

- Tests or headless `Engine::new` runs writing into the player's real save file.
- Losing progress to a crash: a save that only happens on a clean exit.
- A per-frame cost that shows up in the frame rate when the panel is closed.
- New crate dependencies. The workspace has five; this adds none.

## Constraints

- Rust workspace: `engine/` (`voxel_engine`) and `games/*`. `wgpu` + `winit`.
- The overlay pass (`fs_overlay` in `shader.wgsl`, `Engine::overlay_mesh` in
  `engine.rs`) draws opaque coloured quads after tone mapping, no depth, no alpha
  blending. Quads are placed with the private `Engine::append_overlay`, in fractions of
  half the view height. `append_fps` shows how to snap cells to whole pixels
  (`cell = round(height / 180)`).
- `snapshot` pictures go through `Renderer::draw` and so through `overlay_mesh`; the
  panel shows up in them with no extra work. `Engine::dynamic_mesh` is only used by
  engine unit tests and does not need the panel.
- `voxel_engine::run(config, game)` builds the `Engine` itself, so a game's `main()`
  never holds one. Anything `main()` must switch on travels in `Config`. Every
  `Config { .. }` literal in the three games and the tests is written out in full.
- The game loop (`app.rs`) calls `game.update`, then `engine.step_effects(TICK)`, then
  `input.end_update()`, 60 times a second. Key presses are still readable inside
  `step_effects`.
- Game rules are tested without a window (`Engine::new`, call `update`, check state).
  GPU picture tests skip silently when no adapter is available.

## Approaches

1. **In the engine, shared by all games — chosen.** A new engine module holds the
   achievement list, counters, unlock logic, banner queue and save file; a second holds
   the pixel font. The engine draws the banner and panel in the overlay and toggles the
   panel itself. A game declares achievements in `init` and reports counters.
   Costs some engine surface; every game gets the feature for a few lines.
2. **Inside Micro Yard only.** Text drawing would still have to be added to the engine
   (games cannot reach the overlay), so it saves little and leaves the other two games
   with nothing.
3. **Window title only.** No engine work, but a one-line title is not a preview.

The user described outcomes and left the how to me; approach 1 is my call.

## Design

Everything in this section is my call unless marked as the user's.

### Model: counters and goals

An achievement is "counter X reached N". The game never unlocks anything directly.

- A **stat** is a named counter (`&'static str` key → number) that only goes up.
- An **achievement** has an id, a title, a one-line description, the stat it watches and
  the goal value.
- The game reports with one call, roughly `engine.achievements.add("wheat_cut", 3.0)`.
  The engine compares the counters against the goals and unlocks what was reached.
- Several achievements may watch the same stat (first wheat / 100 / 1000).
- One built-in stat, `play_seconds`, is advanced by the engine in `step_effects`, so any
  game gets play-time achievements without code.
- "One of each" style goals are a stat too: the game bumps `crops_harvested_kinds` the
  first time each kind is harvested. To do that across restarts the game needs a
  per-kind stat (`harvested_wheat`, …) it can read back; so stats must be readable
  (`get(stat)`), not write-only.

Unlocked is derived: `value >= goal`. The save file stores the counters only, plus the
set of ids already announced so a banner is not shown again after a restart.

### On screen

**Banner.** Top centre, for about four seconds, one at a time; further unlocks queue.
While the panel is open the banner is hidden and its clock waits.

```
        ┌──────────────────────────────────────┐
        │ ACHIEVEMENT UNLOCKED                 │
        │ FIRST CUT                            │
        └──────────────────────────────────────┘
```

**Panel.** `Tab` opens and closes it. A dark opaque rectangle over the middle of the
screen with a lighter border; the game keeps running behind it.

```
┌────────────────────────────────────────────────────────────────┐
│ ACHIEVEMENTS                                            5 / 15 │
│                                                                │
│ ■ FIRST CUT            CUT YOUR FIRST WHEAT                    │
│ ■ BEHIND THE WHEEL     CLIMB INTO THE TRACTOR                  │
│ □ REAPER               CUT 1000 WHEAT                 37 / 1000│
│ □ OLD HAND             PLAY FOR 1 HOUR                 12 / 60 │
│ …                                                              │
│                                                  TAB TO CLOSE  │
└────────────────────────────────────────────────────────────────┘
```

Unlocked rows are bright (title in the pale yellow of the FPS counter), locked rows
grey. Unlocked rows show no progress number. Rows are in the order the game declared
them. Time-based progress is shown in minutes.

**Font.** 5×7 pixel glyphs: `A–Z`, `0–9`, space and `. , : / - ' ! %`. Text is
upper-cased when drawn; an unknown character draws as a blank. One quad per lit cell,
cells a whole number of pixels like the FPS digits, so text stays crisp at any window
size. The panel's cell must be smaller than the FPS counter's (4 px at 720 high): about
64 columns at a 6-cell pitch only fit 1280 wide at 3 px or less. On a window too narrow
for that, the description column is cut short rather than drawn off screen. The FPS counter keeps its own 3×5 digits and its place.

The panel is toggled by the engine (in `step_effects`), only when the game has declared
at least one achievement, so the two games without achievements are unaffected. The key
is a public field a game can change.

### Saving

- Plain text, one `name value` per line; no serialisation crate.
- Location: the platform's per-user data directory, folder named after the game:
  `~/Library/Application Support/<game>/achievements.txt` on macOS,
  `$XDG_DATA_HOME` or `~/.local/share` on Linux, `%APPDATA%` on Windows. Resolved from
  environment variables.
- Saving is **off by default**. A game turns it on by implementing `Game::save_name`
  (the game folder); `run` applies it after `Engine::new`. Tests point the
  achievements at a full path in a temp directory instead. `Engine::new` never touches
  the disk.
- Written when something unlocks, and otherwise at most every ~10 seconds while counters
  have changed. Written to a temp file and renamed, so a crash mid-write cannot corrupt
  it. Write errors are reported once on stderr and never stop the game.
- A missing or unreadable file means a fresh start. Unknown names in the file are kept
  and written back, so removing an achievement from the code does not erase history.

### Micro Yard's set

The first four examples are the user's; the rest are my proposal. Numbers are as built,
after measuring: one scythe swing in tall wheat cuts about 1 100 wheat cubes, the
tractor mows about 1 000 cubes a second on open ground, and the yard starts with about
9.4 million wild wheat cubes.

| Title | Condition | Stat |
|---|---|---|
| First Cut | cut your first wheat *(user)* | `wheat_cubes_cut` ≥ 1 |
| Behind the Wheel | climb into the tractor *(user)* | `tractor_entered` ≥ 1 |
| Green Thumb | plant your first seed | `seeds_planted` ≥ 1 |
| First Harvest | harvest a ripe plant | `plants_harvested` ≥ 1 |
| Settling In | play for 5 minutes *(user)* | `play_seconds` ≥ 300 |
| Field Hand | cut 100 wheat | `wheat_cubes_cut` ≥ 4 000 |
| Reaper | cut 1000 wheat *(user)* | `wheat_cubes_cut` ≥ 40 000 |
| Harvest King | cut 10 000 wheat | `wheat_cubes_cut` ≥ 400 000 |
| Bare Fields | cut 100 000 wheat | `wheat_cubes_cut` ≥ 4 000 000 |
| Sower | plant 50 seeds | `seeds_planted` ≥ 50 |
| One of Each | harvest all five crops | `crop_kinds_harvested` ≥ 5 |
| Full Barn | harvest 100 ripe plants | `plants_harvested` ≥ 100 |
| Mower | mow a million cubes by tractor | `tractor_mowed` ≥ 1 000 000 |
| Wrecker | break 3 million cubes | `cubes_wrecked` ≥ 3 000 000 |
| Old Hand | play for 1 hour | `play_seconds` ≥ 3600 |

**What "wheat" counts.** The barn's number is not usable: `Farm::note_wild_wheat` gives
`(cubes / 40).max(1)` bundles per call and the tractor calls it every tick, so it runs
at about 60 a second. Achievements count wheat honestly and apart from the barn:
`wheat_cubes_cut` counts every wild wheat cube removed, one wheat is 40 cubes
(`WHEAT_PER_BUNDLE`), and a ripe planted wheat counts as the grain it gives (two wheat).
The barn and seed numbers in the title are unchanged. Even so the user's 1000 wheat is
only about 36 scythe swings, so it sits in the middle of a ladder and the long-term
goals are the two rungs above it. Wrecker counts every cube broken by any means, as
the `wrecked` counter does.

**Where the events are** in `games/micro_yard/src`: `Farm::collect` and `try_plant`
(`farm.rs`) for wheat, planting and harvests; `toggle_tractor` (`main.rs`) for entering
the tractor; the `wrecked +=` sites in `main.rs` for cubes broken and mowed. `Farm` has
no access to the engine, so it should report what happened (return values or counters
the game diffs) rather than call the achievements itself.

`R` rebuilds the world and resets `wrecked` and the farm, but never the achievement
counters.

The title bar hint gains `Tab achievements`. The README's Micro Yard section and
"Writing a game" section get a short entry each.

### Testing

- Unlock logic, queueing of banners, several achievements on one stat: unit tests on the
  achievements module, no engine needed.
- Save and load round trip, missing file, garbage file, unknown names kept: against a
  temp directory.
- Font: every supported character has a glyph; a known string lays out left to right
  (same style as `fps_digits_are_laid_out_left_to_right`).
- Overlay: no extra quads when no achievements are declared or the panel is closed and
  no banner is up; quads appear when the panel opens; all quads stay inside the screen
  at 1280×720 and at a narrow window.
- Micro Yard: headless tests that cutting wheat, planting, harvesting and entering the
  tractor move the right counters, and that `R` does not reset them.
- One GPU snapshot of the open panel for a human to look at, skipping without an
  adapter like the existing picture tests. It must not write outside the repo's target
  or a temp directory.

## Left to the builder

- Exact names and signatures of the engine API, module layout, number type of counters.
- Glyph bitmaps, exact colours, sizes and margins of the banner and panel, within the
  sketches above.
- How `Farm` surfaces its events to the game.
- Whether the panel is one mesh rebuilt each frame while open or cached.
