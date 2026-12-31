# src/scene: the 3D picture

The engine's experts, cards and requests as one moving picture behind every page. Which file does what is listed in `ui/README.md`.

- A page marks the area for it with `data-stage`: there it stands in full, elsewhere it is dim, less sharp and drawn at a third of the frames (at rest half of all these), When another page opens it stands still for a moment (`Scene.yield`), so that the page is drawn first. A card gets no further frame while three are not done, one behind a page: a slow one would have a queue which the page must wait for. `data-stage="calm"` shows it in full at half the frames, for a place beside a text that is being written (Chat).
  Chat and the answers of a comparison want nothing behind them (`useNoGround` in `away.ts`): the picture darkens, and then its effects are ended (`<Activity>` in `backdrop.tsx`): no loop, no frame, no memory of the graphics card. It is made anew when it is wanted again.
- The blocks have two programs (`blockVs`, `blockFs` in `glsl.ts`): the plain one at work, the one with moods while the engine sleeps, loads, wakes or has just come up. A look that only one state needs goes into `MOODS`,
  so that it costs nothing at work: the Overview may not take more than 10 % longer a frame than before a change.
- Without WebGL there is no picture, and a marked area stays empty.

The slot of the engine's own decisions (`Stream.system`) has the colour `--sys`; while it decides, quick bright beats run through the bowl.

The 2-bit copies (`SceneData.copies`) are a thin shell of tiles that turns around the blocks. `shell.ts` works it out without WebGL: where the tiles are and how bright (`paint`), the waves that leave them (`fronts`) and
the light these bring to the blocks (`light`); `scene.ts` draws its far half before the blocks and its near half after them. The tiles are one plain mesh that is written anew each frame: as instances they cost more than all the rest of the picture.
- Measured (`expert_copies`): how large the store is (the share of the shell that stands), how much of it is filled (the tiles in the colour of RAM) and how many copies are used a second (how many waves, how strong).
- Derived: the layers the waves go to. The engine counts the use for the whole model only, so `copyLayers` weighs a layer by how much its sampled experts that live in RAM (`experts_map.tier` 2) were used lately (`recent`). Without that reading all weigh the same.
- Made up: the place on its ring a wave leaves from.
- With reduced motion the shell stands still and has no waves, only the brighter layers. Preview: `dev/show.html?play=chat&copies=grow`, and `play=idle&copies=busy` for the waves without the slots.

Search vectors that are made while nobody asks (`SceneData.index`, from `indexed` in `feed.ts`): `vectors.ts` works out without WebGL which rays are under way and which blocks light up; the shaders place a ray and its motes from its age alone.
- Measured (`live.indexing`): how many passages get their vector a second (how often a volley of eight comes, at most 1.5 a second), and how many layers are computed (in which the blocks light up). A ray goes through all layers either way.
- Made up: the lane of a ray, and where its three motes float at the ring.
- A request takes it away in under half a second, and without it nothing is drawn or worked out. With reduced motion it is one picture that stands. Preview: `dev/show.html?play=idle&index=45`.

What a slot at work shows of its experts and adapters (`Stream.keep`, `k`, `loras`): blocks it may not pick stay dark and strands that would go there end at the mouth; a light goes through the layers when the number changes;
lightning (`arcs.ts`) that jumps between the blocks of one layer for a word that uses as many experts as it needs; a braid with LoRA adapters, one thread for the slot and one for each. The numbers are the server's (`SlotRow.experts`, `loras`); which block is meant is made up. Preview: `dev/show.html?play=experts`.

The tiles on the floor (`benches.ts`, from `sandboxes` of the engine frame, `monitor.benches()` on the server): one for each conversation whose tools ran within five minutes. Measured: that there is one, whether a tool runs in it now, and how old its last use is. Made up: its place, and which of its small squares change places. Preview: `dev/show.html?play=chat&boxes=7`.

The webs of the device guard: `shield.ts` (pure) turns what `lib/guard.ts` says into how far the two rings close and where they flare; `scene.ts` draws them in the rings at the ends of the pipe (`SHIELD_VS`/`SHIELD_FS` in `glsl.ts`), `sketch.ts` the flat one. At rest nothing of them is there; they spread inwards from the rims the more the engine rests, and close the rings at a third of its time.
