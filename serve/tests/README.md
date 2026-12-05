# serve/tests

`test_webui_telemetry.py` exercises the physical pool INFO contract, live and finished request identity, and auto vision routes using fake encoder replies. `test_webui_dispatch.py` exercises dispatch ownership without model weights.

`test_ucen_bridge.py` uses a mock native worker to verify alias dispatch, startup capability checks and mixed-profile prefix isolation. It does not load model weights or use CUDA. `test_room_admission.py` covers priority after a slot end, bounded backfill probes and cancellation promotion without a GPU.
