# src/scene: the 3D picture

The engine's experts, cards and requests as one moving picture behind every page. Which file does what is listed in `ui/README.md`.

- A page marks the area for it with `data-stage`: there it stands in full, elsewhere it is dim and drawn at half the frames. `data-stage="calm"` shows it in full at half the frames, for a place beside a text that is being written (Chat).
  `data-stage="off"` takes the picture away as long as it is there: Chat on a narrow window while a reply is written.
- The blocks have two programs (`blockVs`, `blockFs` in `glsl.ts`): the plain one at work, the one with moods while the engine sleeps, loads, wakes or has just come up. A look that only one state needs goes into `MOODS`,
  so that it costs nothing at work: the Overview may not take more than 10 % longer a frame than before a change.
- Without WebGL there is no picture, and a marked area stays empty.

The slot of the engine's own decisions (`Stream.system`) has the colour `--sys`; while it decides, quick bright beats run through the bowl.

The 2-bit copies (`SceneData.copies`): `copySheets` and `flights` in `training.ts` say where the sheets stand and how many fly, `feed` in `scene.ts` moves them, and they are drawn with the program of the blocks (`bindBlock("sheet")`), so they sleep, wake and load with them.
The sizes and the use are the engine's (`expert_copies`); which copy goes to which block is made up, one that lies in RAM if there is any. Preview: `dev/show.html?play=chat&copies=grow`.

What a slot at work shows of its experts and adapters (`Stream.keep`, `fan`, `loras`): blocks it may not pick stay dark and strands that would go there end at the mouth; a light goes through the layers when the number changes;
a fan from above for a word that uses as many experts as it needs; a braid with LoRA adapters, one thread for the slot and one for each. The numbers are the server's (`SlotRow.experts`, `loras`); which block is meant is made up. Preview: `dev/show.html?play=experts`.
