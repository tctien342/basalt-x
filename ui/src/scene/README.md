# src/scene: the 3D picture

The engine's experts, cards and requests as one moving picture behind every page. Which file does what is listed in `ui/README.md`.

- A page marks the area for it with `data-stage`: there it stands in full, elsewhere it is dim and drawn at half the frames. `data-stage="calm"` shows it in full at half the frames, for a place beside a text that is being written (Chat).
  `data-stage="off"` takes the picture away as long as it is there: Chat on a narrow window while a reply is written.
- Without WebGL there is no picture, and a marked area stays empty.
