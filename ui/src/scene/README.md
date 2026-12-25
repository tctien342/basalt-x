# src/scene: the 3D picture

The engine's experts, cards and requests as one moving picture behind every page. Which file does what is listed in `ui/README.md`.

- A page marks the area for it with `data-stage`: there it stands in full, elsewhere it is dim and drawn at half the frames. `data-stage="calm"` shows it in full at half the frames, for a place beside a text that is being written (Chat).
  `data-stage="off"` takes the picture away as long as it is there: Chat on a narrow window while a reply is written.
- The blocks have two programs (`blockVs`, `blockFs` in `glsl.ts`): the plain one at work, the one with moods while the engine sleeps, loads, wakes or has just come up. A look that only one state needs goes into `MOODS`,
  so that it costs nothing at work: the Overview may not take more than 10 % longer a frame than before a change.
- Without WebGL there is no picture, and a marked area stays empty.

The slot of the engine's own decisions (`Stream.system`) has the colour `--sys`; while it decides, quick bright beats run through the bowl.
