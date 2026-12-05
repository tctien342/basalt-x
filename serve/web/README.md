# BASALT-X console

`index.html` loads `basalt-x.js`, `basalt-x.css`, and the existing local fonts and mark. The Scheduler, Requests, Memory Detail, Slots and Logs views use same-origin read-only polls to `/metrics`, `/slots`, `/api/logs`, `/health` and `/v1/models`. The selected tab and any manually entered API key are kept in session storage. No build step or added runtime dependency.

Slot context is logical, not physical KV pool allocation. `/metrics.kv_pool` (`used_cells`, `free_cells`, `total_cells`) is the engine's physical K/V cell pool when it reports one: Scheduler and Memory Detail show it in its own box, never folded into the logical slot context, and it stays absent on engines without a pool. Device memory measurements are whole-card NVML readings; only the separately labeled expert bytes are attributed to the engine. Draft acceptance is accepted / offered, combined across draft sources. The startup wide-thinking row is conditional on a log near this worker's reported start time. Request timing and identity are displayed only where reported: the reported `model`, `n_ctx` and `reasoning_effort` (including `max`, `default` and `off`) become request badges and the active slot's identity line.

`/metrics.vision_policy` names the server's image routing policy (for example `auto`) in the Scheduler's Engine policy box. A request's `vision_route` (`cpu`, `gpu`, `cache`) is a badge in Requests and in the active Slots row; the optional `vision_encode_ms` appears in that badge's tooltip and is labelled as the encoder's own time, never as request wall time.

`decode_mode` (`GEN`, `SGEN`, `BGEN`) is the last dispatched native command, so it is shown only while that slot decodes; its tooltip carries `native_slot`, the zero-based native slot from the same dispatch. Neither is current GPU kernel telemetry or proof that a transition happened. The API monitor uses its own `monitor.html`, `monitor.js` and upstream `app.css`.

The request Variant badge shows the alias the request named. The header's LoRA chips list the aliases /v1/models reports with adapters, each with its active count. Without configured aliases they fall back to the `-ucen` alias.
