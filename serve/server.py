"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    basalt serve --model FILE.basalt [--alias NAME] [--host H] [--port P] [--gpu 0,1] [--api-key KEY] ...
    basalt serve FILE.basalt [--vision dynamic] ... --gpu-plan  (one JSON plan, no API listener)
    python -m serve.server --model FILE.basalt --engine-bin bin/basalt ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids. ProcessEngine keeps
one `basalt --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import faulthandler
import functools
import json
import os
import secrets
import signal
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

if sys.version_info < (3, 12):
    print("[server] error: Python 3.12 or newer is required", file=sys.stderr)
    raise SystemExit(2)

faulthandler.enable()   # a segfault leaves a Python traceback on stderr, before the serve imports can crash too

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve.engine import early_start  # noqa: E402
if __name__ == "__main__":
    early_start.begin(sys.argv[1:])     # the engine of the last start, before the imports and checks below take their time
from serve import ROOT, chat_templates, expert_modes, model_choice, scratch, service, thinking_templates  # noqa: E402
from serve.config import (build_parser, check_engine_flags,  # noqa: E402
                          engine_build_of, engine_flags_of, grammar_words, model_line, model_settings, more_samplers_on, settings_view,
                          sampling_defaults_from_config, sampling_items, shared_line, slots_text,
                          start_items, with_spec)
from serve.engine import process as engine_process  # noqa: E402
from serve.engine import lifeline  # noqa: E402
from serve.engine import suspend  # noqa: E402
from serve.device_guard import DeviceGuard, guard_path_of
from serve.engine_settings import EngineSettings, settings_path_of  # noqa: E402
from serve import helper as helper_mod  # noqa: E402
from serve import system_tools as system_tools_mod  # noqa: E402
from serve.sandbox import NetSandbox  # noqa: E402
from serve.tool_runner import HostRunner  # noqa: E402
from serve.util.telemetry import machine_cards  # noqa: E402
from serve.totals import totals_path_for_model, totals_path_of, totals_reset_file  # noqa: E402
from serve.start_checks import check_model_cache, check_settings, check_start, model_file_problems, pack_model  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_int, flag_value  # noqa: E402
from serve.engine.lora import MOST_PASSES  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.config_edit import ConfigEditor  # noqa: E402
from serve.config_text import ConfigText
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (AutoVision, EngineVision, Vision, child_env, engine_args, flag_refused, flags_taken, gpu_card_name,  # noqa: E402
                                 VIDEO_MAX_TOKENS, gpu_text, gpus_in_play, model_plan, vision_card, vision_env, vision_item)
from serve.adapted import adapted_services  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, listen_socket, serve  # noqa: E402
from serve.security import (LOOPBACK_NAMES, allowed_hosts_of, api_key_from_file, api_key_of,  # noqa: E402
                            exposed_without_key, lan_addresses, origins_of, url_host)
from serve.router import Router  # noqa: E402
from serve.startup import Registry, Shared  # noqa: E402
from serve.util.ram import meminfo_mib  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.engine.progress import load_progress                             # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.loglevel import ERR, WARN, LevelReader                     # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.lazy import Lazy  # noqa: E402
from serve.util.native_tokenizer import native_tokenizer  # noqa: E402
from serve.util.parallel import parallel_map  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


SWAP_START_TRIES = 2      # a swap's load: a second try for VRAM still being released, not a third for clients to wait on


class ModelError(Exception):
    """One model's checks failed: the server goes on without it, and says why."""


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def check_listener(host: str, port: int, flag: str) -> None:
    """Probe the same socket the server uses, including its address family and bind options."""
    if not 0 <= port <= 65535:
        raise ValueError(f"{flag} {port} must be between 0 and 65535")
    Server((host, port), BaseHTTPRequestHandler).server_close()


def check_web_listener(a) -> str:
    """Check the page's own listener when configured and return its bind address, for both serve and doctor."""
    if a.web_host is not None and a.web_port is None:
        raise ValueError("--web-host needs --web-port N")
    if a.web_port == a.port:
        raise ValueError("--web-port must differ from --port")
    web_host = a.web_host or "127.0.0.1"                # the page stays on this PC unless --web-host says otherwise
    if a.web_port is not None:
        try:                                             # fail fast if the web port is taken
            check_listener(web_host, a.web_port, "--web-port")
        except OSError:
            raise ValueError(f"port {a.web_port} is in use (--web-port N)") from None
    return web_host


def pool_plans(engine_bin, model, gpu, words) -> list[dict]:
    """Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation."""
    requested = gpu_text(gpu)
    if requested == "all":
        first = model_plan(engine_bin, model, "0", words)
        count = first.get("visible_count", 0)
        if count < 2:
            raise ValueError("gpu-mode pool: gpu all needs two or more visible GPUs")
        plans = [first] + [model_plan(engine_bin, model, str(i), words) for i in range(1, count)]
    else:
        plans = [model_plan(engine_bin, model, card.strip(), words) for card in requested.split(",")]
    cards = [plan["cards"][0] for plan in plans]
    identities = [card["smi"] if card["smi"] >= 0 else card["token"] for card in cards]
    if len(set(identities)) != len(cards):
        raise ValueError("gpu-mode pool: GPU selections must refer to distinct physical GPUs")
    return plans


def replica_configs(cfg: dict) -> list[dict]:
    """Give each replica its own CUDA view, engine log and disk conversation cache."""
    if "pool_plans" not in cfg:
        return [cfg]
    share = f"pool-{os.getpid()}-{secrets.token_hex(6)}"
    replicas = []
    cards = cfg.get("max_running_cards")                # per-card slot counts, checked in check_model
    for i, plan in enumerate(cfg["pool_plans"]):
        card = plan["cards"][0]
        suffix = f"gpu-{card['smi'] if card['smi'] >= 0 else card['visible']}"
        log = Path(cfg["log"])
        args = cfg["args"] + ["--gpu", "0"]
        if cards:
            # this card's own slot count in place of the shared (largest) one
            args = list(args)
            if "--max-running" in args:
                args[args.index("--max-running") + 1] = str(cards[i])
            else:
                args += ["--max-running", str(cards[i])]
        where = flag_value(args, "--conversation-cache-dir")
        if where:
            args += ["--conversation-cache-dir", str(Path(where) / suffix)]
        replicas.append({**cfg, "gpu": plan["devices"], "gpu_smi": [card["smi"]], "args": args,
                         "ram_table_share": share,
                         "log": str(log.with_stem(f"{log.stem}-{suffix}")),
                         "start_lines": plan.get("notes") or [],
                         "items": [*cfg["items"], f"pool replica {suffix}"]})
    return replicas


def plan_of(a, file_engine: list[str], cli_engine: list[str]):
    """The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to
    ask. It runs the engine, so the models' plans are asked for at once."""
    if not pack_model(a) or a.mock_engine:
        return None
    try:
        if gpu_text(a.gpu_mode) == "pool":
            return pool_plans(a.engine_bin, a.model, a.gpu, file_engine + cli_engine)
        return model_plan(a.engine_bin, a.model, a.gpu, file_engine + cli_engine, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        return e


def print_gpu_plan(settings) -> int:
    """Print the native engine's plan for an explicit one-model serving command before opening the API listener."""
    a, _, file_engine, cli_engine = settings[0]
    if a.config or a.mock_engine or not a.model or gpu_text(a.gpu_mode) == "pool":
        fail("--gpu-plan needs one explicit --model, without --config, --mock-engine or --gpu-mode pool")
    if a.max_running_cards:
        fail("--gpu-plan takes one --max-running count for this model")
    problems = model_file_problems(settings)
    if problems:
        fail(problems[0])
    words = [word for word in cli_engine if word != "--gpu-plan"]
    try:
        check_settings(a, file_engine, words)
    except ValueError as e:
        fail(str(e))
    words = ["--serve", *words]
    if a.vision != "off":
        words.append("--vision" if a.vision == "dynamic" else "--vision-external")
    try:
        answer = model_plan(a.engine_bin, a.model, a.gpu, words, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    print(json.dumps(answer))
    return 0


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known, plan) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything: its
    `plan` (plan_of) is the engine's answer. ModelError for what keeps the model from starting."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    pack = pack_model(a)
    if pack:
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            raise ModelError(str(e)) from None
        mode = a.vision
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine),
                                   vision_exe=a.vision_exe)
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            raise ModelError(f"{a.model}: {e}") from None
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            if isinstance(plan, ValueError):
                from serve.config import engine_groups
                groups = engine_groups(file_engine + cli_engine)
                kv = next((v for k, *v in reversed(groups) if k == "--kv"), [])
                hint = f" (requested --kv {kv[0]})" if kv else ""
                raise ModelError(f"{a.model}: {plan}{hint}")
            if isinstance(plan, list):
                cfg["pool_plans"], plan = plan, plan[0]
            # a per-card slot list ("max-running": "16,8") is a pool setting: one count per replica, in gpu order
            cards = getattr(a, "max_running_cards", None)
            if isinstance(cards, list) and cards:
                if "pool_plans" not in cfg:
                    raise ModelError(f"{a.model}: max-running {','.join(map(str, cards))}: one count per card needs "
                                     "gpu-mode pool; other modes take one number")
                if len(cards) != len(cfg["pool_plans"]):
                    raise ModelError(f"{a.model}: max-running names {len(cards)} counts for "
                                     f"{len(cfg['pool_plans'])} pool cards: give one per card, in the order of gpu")
                cfg["max_running_cards"] = list(cards)
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    raise ModelError(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            cfg["kv"] = plan.get("kv")                          # the model's --kv formats, if it takes the flag
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            if "pool_plans" not in cfg:
                cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
                for flag, value in (("--gpu-mode", gpu_text(a.gpu_mode)), ("--gpu-share", gpu_text(a.gpu_share))):
                    if value:
                        cfg["args"] += [flag, value]
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    if "--ucen-artifact" in file_engine + cli_engine and cfg["model_name"] + "-ucen" == Path(a.model).name:
        raise ModelError("--ucen-artifact: the -ucen alias would shadow the model file name; choose a different --alias")
    if a.lora_plan is not None:
        lora_words(a, cfg, file_engine + cli_engine)
    if getattr(a, "skills_root", None):
        cfg["skills_root"] = a.skills_root
    loop_words(a, cfg)
    if "lora_live" in cfg:     # more adapters than the engine has bits: it starts with a set, the others are seated on request
        from serve.engine import lora_seats
        cfg["args"] = lora_seats.trim_start(cfg["args"], cfg["lora_files"], cfg.pop("lora_live"))
    return cfg


def model_geometry(a):
    """The model's geometry for the adapter and loop conversions: its pack's meta."""
    file = os.stat(a.model)
    return geometry_of(a.model, file.st_size, file.st_mtime_ns)


@functools.lru_cache(maxsize=8)
def geometry_of(path: str, size: int, mtime_ns: int):
    """The geometry in the pack `path` as it is now: a start asks several times, and the meta is megabytes of JSON."""
    from serve.engine import lora
    from serve.engine.modelfile import ModelFile
    return lora.Geometry.from_meta(json.loads(ModelFile(path).read("meta")))


def loop_words(a, cfg: dict) -> None:
    """The config's loop in the engine's words (loop_args), and `cfg["loop_depth"]`: its passes, 0 without one."""
    cfg["loop_depth"] = 0
    if a.loop_dir is None:
        if a.loop_depth not in (None, 1):
            raise ModelError(f'loop-depth {a.loop_depth} needs the model\'s "loop" folder')
        return
    depth = a.loop_depth or (2 if Path(a.loop_dir).is_file() else 3)
    if depth == 1:
        return
    if a.mock_engine:
        raise ModelError("loop needs the engine, not --mock-engine")
    cfg["args"] += loop_args(a, cfg, depth)
    cfg["loop_depth"] = depth


def loop_args(a, cfg: dict, depth: int) -> list[str]:
    """A model\'s loop (serve.engine.loop), given to the engine as `--loop FILE --loop-depth N`; nothing at depth 1 or without a
    "loop". Looped Qwen4: "loop" is the folder of the MLX sidecars, the depth's converted (cached), depth 3 unless set. Looped FN:
    "loop" is the checkpoint file (`ckpt_final.safetensors`, its json beside it): the version 2 loop file and the hidden pass and
    coda adapters (one `--loop-lora pass<p>=FILE` per pass, `coda=FILE`) converted (cached), depth 2 unless set. ModelError for
    what cannot be. The Engine page's own number of passes comes here too, before a start (EngineSettings.into_start)."""
    if depth < 2:
        return []
    fn = Path(a.loop_dir).is_file()
    from serve.engine import loop, lora
    cache = str(Path(cfg["log"]).parent / "loop")
    extra: list[str] = []
    try:
        if fn:
            path, hidden = loop.fn_files(a.loop_dir, depth, model_geometry(a), str(Path(cfg["log"]).parent))
            for name, file in hidden.items():
                extra += ["--loop-lora", f"{name}={file}"]
        elif (Path(a.loop_dir) / "loop_sidecar.json").is_file():   # Adaptive-Looped (loop.is_rapid): one folder, any depth; exit = --exp loop_exit
            path = loop.rapid_engine_file(a.loop_dir, depth, cache)
        else:
            src = Path(a.loop_dir) / f"default_t{depth}"
            if not src.is_dir():
                raise ModelError(f"loop: no folder {src} for loop-depth {depth}")
            path = loop.engine_file(str(src), depth, cache)
    except (OSError, ValueError, lora.AdapterError) as e:
        raise ModelError(f"loop: {e}") from None
    return ["--loop", path, "--loop-depth", str(depth), *extra]


def loop_of(a, cfg: dict) -> tuple | None:
    """What the Engine page's loop settings go by: (the config's passes, the words of another number of them); None: no loop file."""
    return (cfg.get("loop_depth") or 1, lambda depth: loop_args(a, cfg, depth)) if a.loop_dir is not None and not a.mock_engine else None


def loop_most(a) -> int:
    """The most passes an alias can name with this model: 3, or 2 when its loop files have no third (the Flash-Next json's
    `max_passes`, the Adaptive-Looped `T_max`, a Looped Qwen4 folder without `default_t3`)."""
    if a.loop_dir is None:
        return MOST_PASSES
    src = Path(a.loop_dir)
    try:
        if src.is_file():
            top = json.loads(src.with_suffix(".json").read_text())["loop_config"].get("max_passes")
        elif (src / "loop_sidecar.json").is_file():
            top = json.loads((src / "loop_sidecar.json").read_text()).get("T_max")
        else:
            return 3 if (src / "default_t3").is_dir() else 2
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 2                                   # a json that says nothing readable offers no third pass
    return top if type(top) is int and 2 <= top < MOST_PASSES else MOST_PASSES


def takes_adapters(a) -> bool:
    """Whether the model can have LoRA adapters: its pack says the sizes they are converted for. The registry of another model
    holds aliases only."""
    from serve.engine.lora import AdapterError
    try:
        model_geometry(a)
    except AdapterError:
        return False
    return True


def lora_words(a, cfg: dict, words: list[str]) -> None:
    """A model's adapters and aliases (serve.engine.lora): each lora adapter converted (cached) and given to the engine
    as --lora NAME=FILE in declared order, the ucen adapter's file as --ucen-artifact; ModelError for what cannot be."""
    from serve.engine import lora
    plan = a.lora_plan
    base = plan.aliases.get(cfg["model_name"])
    if base is None or base.adapters:
        raise ModelError(f"aliases: the model's alias {cfg['model_name']!r} must be one of them, with no adapters")
    if Path(a.model).name in plan.aliases:
        raise ModelError(f"aliases: {Path(a.model).name!r} would shadow the model file name")
    if a.lora_registry and not a.mock_engine and not takes_adapters(a):
        if plan.loras or plan.ucen is not None:
            raise ModelError("lora_registry: this model takes no adapters, its registry can hold aliases only")
        cfg["lora_registry"], cfg["lora_plan"], cfg["lora_kv"], cfg["lora_files"] = a.lora_registry, plan, {}, {}
        return
    ucen = plan.ucen
    if ucen is not None:
        given = flag_value(words, "--ucen-artifact")
        if ucen.path and given and os.path.abspath(given) != os.path.abspath(ucen.path):
            raise ModelError(f"adapters.{ucen.name}: --ucen-artifact names another file")
        if ucen.path and not given:
            try:
                cfg["args"] += ["--ucen-artifact", ucen.path if a.mock_engine else
                                lora.ucen_file(ucen.path, model_geometry(a), Path(cfg["log"]).parent / "lora")]
            except lora.AdapterError as e:
                raise ModelError(str(e)) from None
        elif not given:
            raise ModelError(f"adapters.{ucen.name}: no \"path\" and no --ucen-artifact")
    kv, files = {}, {}
    if not a.lora_registry and len(plan.loras) > lora.MAX_ADAPTERS:
        raise ModelError(f"adapters: at most {lora.MAX_ADAPTERS} lora adapters")
    if plan.loras or (a.lora_registry and not a.mock_engine):
        if a.mock_engine:
            raise ModelError("lora adapters need the engine, not --mock-engine")
        try:
            geo = model_geometry(a)
            cache = Path(cfg["log"]).parent / "lora"
            for ad in plan.loras:
                path, kv[ad.name] = lora.converted(ad, geo, cache)
                files[ad.name] = str(path)
                cfg["args"] += ["--lora", f"{ad.name}={path}"]
            if a.lora_registry:     # the console adds adapters later: the start has to set both LoRA kinds up
                from serve.engine import lora_seats
                zero = lora_seats.start_zero(files.values(), geo, cache)
                if zero is not None:
                    files[lora_seats.START_ZERO], kv[lora_seats.START_ZERO] = str(zero), True
                    cfg["args"] += ["--lora", f"{lora_seats.START_ZERO}={zero}"]
        except lora.AdapterError as e:
            raise ModelError(str(e)) from None
    if a.lora_registry and not a.mock_engine:     # a registry entry: adapters load lazily, the pinned ones at start, idle ones unload
        from serve.engine import lora_library
        try:
            registry = lora_library.load_registry(a.lora_registry)
            cfg["args"] += lora_library.launch_words(registry)
            cfg["lora_live"] = lora_library.live_names(registry)
        except (OSError, ValueError, lora.AdapterError) as e:
            raise ModelError(f"lora_registry: {e}") from None
        cfg["lora_registry"] = a.lora_registry
    cfg["lora_plan"], cfg["lora_kv"], cfg["lora_files"] = plan, kv, files


TOKENIZER_NEEDED = ("vocab.json", "merges.txt", "token_type.json")


def merge_lines(raw: bytes) -> list[str]:
    """The merges of a model file's merges.txt, one per line; a file written with CRLF reads like one written with LF."""
    return raw.decode("utf-8").replace("\r\n", "\n").split("\n")


def tokenizer_of(files: dict):
    """The tokenizer the files describe: the byte one for none, the engine's own where its library knows the pack's rule,
    else the reference one."""
    if "vocab.json" not in files:
        return ByteTokenizer()
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    native = native_tokenizer(files, pre)
    if native is not None:
        return native
    import tokenizer as ST
    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = merge_lines(files["merges.txt"])
    types = json.loads(files["token_type.json"])
    return ST.Tokenizer(tokens, merges, types, pre=pre)


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def engine_echo(engine):
    """The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's
    report) in the server window once the engine is ready; what it wrote while loading is the load bars' business."""
    level = LevelReader()
    in_err_block = False

    def echo_engine_line(text: str, end_pos: int) -> None:
        nonlocal in_err_block
        lvl = level.read(text)
        if lvl == ERR:
            in_err_block = True
            echo = True
        elif in_err_block and text.startswith(("  ", "\t")) and text.strip():
            echo = True
        else:
            in_err_block = False
            echo = lvl == WARN
        if echo and getattr(engine, "known_ctx", 0) > 0 and not engine.loading and end_pos > getattr(engine, "log_ready_pos", 0):
            out = getattr(sys.stdout, "_stream", sys.stdout)
            out.write(text.rstrip() + "\n")
            out.flush()

    return echo_engine_line


def debug_gap_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--gap-warnings" not in known:
        return []
    return [] if any(w == "--gap-warnings" or w.startswith("--gap-warnings=") for w in margs) else ["--gap-warnings"]


def debug_trace_words(debug: bool, known, margs: list[str]) -> list[str]:
    """The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know
    the flag or the model's own args already carry one."""
    if not debug or known is None or "--trace-ring" not in known:
        return []
    return [] if any(w == "--trace-ring" or w.startswith("--trace-ring=") for w in margs) else ["--trace-ring"]


def scratch_of(a):
    """What keeps the /tmp of a conversation (serve/scratch.py); None where it cannot: each run has an empty one then."""
    if a.mock_engine or os.geteuid() != 0:
        return None
    try:
        kept = scratch.Scratch()
    except OSError as exc:
        print(tagged("warning", f"tools: /tmp is not kept between runs: {exc}"), flush=True)
        return None
    kept.start()
    return kept


def mini_sandbox_of(a):
    """The one python sandbox of this bridge (--mini-tools-python with --mini-tools-helper), None for none. It is tried beside
    the engine's start; an unusable one is logged once and python items go off (`ServiceCore.mini_sandbox`)."""
    if not a.mini_tools_helper or not a.mini_tools_python:
        return None
    from serve.sandbox import Sandbox
    sandbox = Sandbox(**{k: v for k, v in a.mini_tools_python.items() if k != "browser"})

    def attempt():
        problem = sandbox.problem()
        if not problem:
            print(tagged("engine", f"mini tools: python items on (sandbox {a.mini_tools_python['venv']})"), flush=True)
            return
        print(tagged("warning", f"mini tools: python items are off: {problem}"), flush=True)
        sandbox.unusable = True
    threading.Thread(target=attempt, daemon=True, name="sandbox-check").start()
    return sandbox


def lora_library_of(a, cfg: dict, svc, engine, skills=None):
    """The LoRA library of a model started from a registry (serve.engine.lora_library), None for none; its periodic HF revision
    check starts here."""
    if not cfg.get("lora_registry") or a.mock_engine:
        return None
    from serve.engine import lora_library
    from serve.service_core import replan_lora
    host = "127.0.0.1" if a.host in ("", "0.0.0.0", "::") else a.host
    adapters = takes_adapters(a)        # without: aliases only, and an engine that knows no LORA command is not asked
    lib = lora_library.LoraLibrary(
        cfg["lora_registry"], engine if adapters else None, replan=lambda plan, kv: replan_lora(svc, plan, kv), plan=lambda: svc.lora_plan,
        kv=lambda: svc.lora_kv, ask=lora_library.http_ask(host, a.port, lambda: a.api_key), skills=skills, **library_side(a, cfg))
    lib.background = svc.background
    if adapters:
        lib.packs = packs_of(lib, a.model)
        expert_modes_of(lib, engine, Path(cfg["log"]).parent / "expert-modes", model_geometry(a))
    lib.writer = lora_writer_of(a, svc, lib, host, skills)
    lib.tests_by = svc.helper.job("lora-tests", lambda: svc.model)
    lib.start_checks()
    if adapters:
        lib.prime()
    lib.writer.start_backfill()
    return lib


def library_side(a, cfg: dict) -> dict:
    """What a LoRA library takes from the model's pack and its start."""
    from serve.engine import lora_audit
    cache = Path(cfg["log"]).parent / "lora"
    return {"geometry": lambda: model_geometry(a), "cache": cache, "pack": lambda: lora_audit.Pack(a.model, cache / "pack-norms.json"),
            "engine_args": cfg.get("args") or [], "files": cfg.get("lora_files")}


def expert_modes_of(lib, engine, scratch: Path, geometry) -> None:
    """The lists of experts of a LoRA library's model (serve/expert_modes.py)."""
    expert_modes.LIBRARY = expert_modes.Library(lib.models_dir / "expert-modes", engine, scratch, geometry.n_layers, geometry.n_expert)


def packs_of(lib, model: str):
    """The knowledge packs of a LoRA library's model (serve.engine.ple_packs); None for a model file without a Q8_0 n-gram table."""
    from serve.engine import lora_audit, ple_pack_file, ple_packs
    file = lora_audit.Pack(model)
    if (file.tensors.get(ple_pack_file.TENSOR) or {}).get("type") != "Q8_0":
        return None
    return ple_packs.PackLibrary(lib, file)


def lora_writer_of(a, svc, lib, host: str, skills):
    """What the base model (or who was chosen for it, serve/helper.py) writes for the library (serve.engine.lora_writer): through this server's own port, behind the
    requests."""
    from serve import dream
    from serve.engine import lora_writer
    jobs = {key: svc.helper.job(key, lambda: svc.model) for key in ("lora-about", "lora-alias")}
    ask = lambda key, effort, temperature, max_tokens, hub=None: dream.http_ask(host, a.port, jobs[key].turn, lambda: a.api_key, effort=effort,
                                                                                temperature=temperature, max_tokens=max_tokens, hub=hub, what="Adapters and aliases", own=jobs[key].own)
    busy = dream.busy_of(svc)
    return lora_writer.Writer(lib, ask("lora-about", "none", 0.3, 400), ask("lora-alias", "low", 0.6, 8192), ask_own=ask("lora-about", "none", 0.3, 400, svc.background), jobs=jobs, skills=skills, free=lambda owner=False: busy(force=owner),
                              ready=lambda: svc.loaded() and getattr(svc.engine, "asleep", False) is not True and not svc.external_sleep)


def notes_of(a, svc):
    """The note store of one model (--mini-tools-notes with --mini-tools-helper), None for none; an unusable one is
    logged once and the tools stay off."""
    if not svc.mini_tools_helper or not a.mini_tools_notes:
        return None
    from serve.notes import Notes
    cfg = a.mini_tools_notes
    svc.notes_embed_layer, svc.notes_embed_pool = cfg["layer"], cfg["pool"]
    store = Notes(cfg["path"], svc.notes_embed, cfg["fusion"], cfg["weight"], cfg["max_notes"],
                  count_tokens=lambda text: len(svc.tok.encode(text, parse_special=False)), near=cfg["near"])
    problem = store.problem()
    if problem:
        print(tagged("warning", f"mini tools: notes are off: {problem}"), flush=True)
        return None
    print(tagged("engine", f"mini tools: notes on ({cfg['path']}, {store.count()} notes, embed layer {cfg['layer']} {cfg['pool']})"), flush=True)
    from serve import curator, dream, facts, note_search, note_spaces
    svc.note_spaces = spaces = note_spaces.Spaces(store, used=lambda: svc.lora_library.note_spaces() if getattr(svc, "lora_library", None) else {})
    host = "127.0.0.1" if a.host in ("", "0.0.0.0", "::") else a.host
    facts_by = svc.helper.job("notes-facts", lambda: svc.model)
    job = svc.helper.job("notes-curator", lambda: curator.model_of(svc, cfg.get("curator_model")))
    svc.curator = curator.Curator(store, dream.http_ask(host, a.port, job.turn, lambda: a.api_key,
                                                        effort=curator.EFFORT, temperature=curator.TEMPERATURE,
                                                        max_tokens=curator.MAX_TOKENS, hub=svc.background, what="Notes: curator", own=job.own), job=job, stores=spaces.all,
                                  facts=facts.Splitter(*(dream.http_ask(host, a.port, facts_by.turn, lambda: a.api_key, effort=effort, temperature=facts.TEMPERATURE, own=facts_by.own,
                                                                        max_tokens=facts.MAX_TOKENS, hub=svc.background, what="Notes: facts") for effort in (facts.EFFORT, facts.CHECKED)), svc.fact_stores))
    asks = f"alias {cfg['curator_model']}, else {svc.model}" if cfg.get("curator_model") else f"base alias {svc.model}"
    print(tagged("engine", f"mini tools: notes curator on ({asks}, up to {curator.BATCH} notes a call, "
                           f"thinking {curator.EFFORT}, temperature {curator.TEMPERATURE:g}, poll {curator.POLL:g} s, retry {curator.RETRY_S:g} s, {curator.MAX_TRIES} attempts)"), flush=True)
    job = svc.helper.job("notes-search", lambda: None)     # nobody, until the owner chooses
    ask = dream.http_ask(host, a.port, job.turn, lambda: a.api_key, max_tokens=note_search.TOKENS, effort="none", temperature=note_search.TEMPERATURE, own=job.own)

    def wire(one):
        one.on_inbox = svc.curator.wake
        one.searcher = note_search.Searcher(one, searches, ask, lambda: note_search.free_places(svc))
    searches, spaces.wire = job, wire
    wire(store)                                        # take_notes wakes the curator at once: its call joins the normal queue
    svc.curator.start()
    if cfg["dream"]:
        job = svc.helper.job("notes-dream", lambda: svc.model)
        svc.dream = dream.Dream(store, dream.http_ask(host, a.port, job.turn, lambda: a.api_key, hub=svc.background, own=job.own), busy=dream.busy_of(svc), job=job,
                                hub=svc.background, stores=spaces.all, **cfg["dream"])
        svc.dream.start()
        print(tagged("engine", f"mini tools: notes dream on ({cfg['dream']['window']} {cfg['dream']['tz']}, idle {cfg['dream']['idle_min']:g} min)"), flush=True)
    return store


def folds_of(a, svc):
    """What folds long conversations (serve/folds.py), one for the whole server, beside the notes' database; None without one."""
    if a.mock_engine or not a.mini_tools_notes:
        return None
    from serve import dream, folds
    path, busy = os.path.join(os.path.dirname(os.path.abspath(a.mini_tools_notes["path"])), "context.sqlite"), dream.busy_of(svc)
    try:
        out = folds.Folds(svc, path, lambda: busy(requests=False), svc.helper.job("chat-folds", lambda: None))
    except (OSError, sqlite3.Error) as exc:
        print(tagged("warning", f"context size Infinity is off: {path}: {exc}"), flush=True)
        return None
    out.start()
    return out


def guard_of(a, svc) -> None:
    """What looks at the pages that an alias reads (serve/web_guard.py); it judges by this server's own decisions."""
    if a.mock_engine or not a.decisions:
        return
    from serve import dream, thinking_circles, web_guard
    from serve.api.systemone import BUILT_IN
    host = "127.0.0.1" if a.host in ("", "0.0.0.0", "::") else a.host
    job = svc.helper.job("web-guard", lambda: None)        # nobody, until the owner chooses
    ask = dream.http_ask(host, a.port, job.turn, lambda: a.api_key, max_tokens=web_guard.TOKENS, effort="none", temperature=0.0, own=job.own)
    svc.system_tools.guard = web_guard.Guard(job, ask, web_guard.http_decide(host, a.port, lambda: a.api_key, decider="web-check"))
    svc.decides = web_guard.http_decide(host, a.port, lambda: a.api_key, seconds=thinking_circles.WAIT_S)
    for key in ("web-check", "agent-check"):
        svc.helper.job(key, lambda: BUILT_IN)
    svc.helper.job("thinking-pick", lambda: svc.decision_choice()[0] or BUILT_IN)


def warm_of(a, svc, settings: str | None):
    """What reads the server's own part of the prompt ahead (serve/warm.py), beside the settings file; None where the
    prompt has no such part."""
    if a.mock_engine or not svc.mini_tools_helper or not svc.dialect.own_part_before:
        return None
    from serve import dream, warm
    path = settings.removesuffix(".settings.json") + ".warm.json" if settings and settings.endswith(".settings.json") else None
    out = warm.Warm(svc, path, dream.busy_of(svc))
    out.start()
    return out


RANK_S = 25.0           # the second ranking of a search of the knowledge sources; then the first one stands


TRAINED_ARCH = "qwen4exp"      # the architecture that the trainer knows (train/pack.py)


def measured_of(a, svc, choice) -> None:
    """The benchmark's runs and the closeness tests: what was measured is a pack's own (serve/model_choice.py); the first entry keeps the plain file."""
    from serve.alias_check import AliasCheck
    from serve.benchmarks import Benchmarks
    from serve.totals import totals_path_for_model
    svc.benchmarks = Benchmarks(os.path.join(a.train["path"], "benchmarks.sqlite"), base=svc.model, pack=os.path.basename(a.model or ""), first=choice is None or choice.plain,
                                size=os.path.getsize(a.model) if a.model and os.path.isfile(a.model) else 0)
    checks = os.path.join(a.train["path"], "alias-checks.json")
    svc.alias_check = AliasCheck(svc, checks if choice is None or choice.index == 0 else totals_path_for_model(checks, choice.name), os.path.join(a.train["path"], "guards"))


def train_of(a, router):
    """The training pages (--train, serve/train) over the first model, None without; every loaded engine gives up the
    cards to a training job and takes them back for a request."""
    if not a.train:
        return None
    from serve.chats import Chats
    from serve.compare.center import Center
    from serve.compare.check import Checker
    from serve.compare.store import Store
    from serve.grounds.check import Check as GroundCheck
    from serve.grounds.grounds import Grounds
    from serve.grounds.store import Store as GroundStore
    from serve.request_log import RequestLog
    from serve.knowledge.center import KnowledgeCenter
    from serve.prepare import jail
    from serve.train.manager import TrainCenter
    host = "127.0.0.1" if a.host in ("", "0.0.0.0", "::") else a.host
    svc = router.services[0]
    try:
        measured_of(a, svc, router.choice)
        svc.train = TrainCenter(a.train, svc, lambda: list(router.engines), host=host, port=a.port, key=lambda: a.api_key, helper=svc.helper,
                                sandbox=jail(a.mini_tools_python["venv"]) if a.mini_tools_python else None)
        svc.chats = Chats(os.path.join(a.train["path"], "chats.sqlite"))
        jailed = a.mini_tools_python or {}
        svc.comparisons = Center(Store(a.train["path"]), svc, router, host, a.port, key=lambda: a.api_key, check=Checker(jailed.get("venv"), jailed.get("browser")))
        svc.grounds = Grounds(GroundStore(a.train["path"]), svc.comparisons, GroundCheck(svc.comparisons.check), svc.helper.job("compare-backgrounds", lambda: svc.model))
        svc.request_log = RequestLog(os.path.join(a.train["path"], "requests.sqlite"))
        svc.knowledge = svc.system_tools.knowledge = KnowledgeCenter(os.path.join(a.train["path"], "knowledge"), train=svc.train, helper=svc.helper)
    except (OSError, ValueError, sqlite3.Error) as exc:
        svc.train = None
        print(tagged("warning", f"training is off: {exc}"), flush=True)
        return None
    for replica in router.engines:
        replica.gpu_tenant = svc.train.runner
        replica.engine.before_read = svc.train.runner.before_read
    if a.decisions and not a.mock_engine:
        from serve.web_guard import BUILT_IN, http_answers
        svc.knowledge.answers = http_answers(host, a.port, lambda: a.api_key, seconds=RANK_S, decider="knowledge-rank")
        svc.helper.job("knowledge-rank", lambda: BUILT_IN)
    if getattr(svc, "arch", None) in (None, TRAINED_ARCH):    # else the jobs wait until that model is in use again
        svc.train.start()
    svc.knowledge.start()
    svc.comparisons.start()
    svc.grounds.start()
    print(tagged("engine", f"training jobs on ({a.train['path']}, trainer {a.train['module']})"), flush=True)
    return svc.train


def notes_engine_line(engine) -> tuple[str, str]:
    """(log tag, text) of the engine's embed command as the bridge sees it after a load: the engine's own `INFO embed=` fact
    (texts per call, tokens per text, dim, layers, pack tag), or a warning that the notes are found by words only."""
    raw = (getattr(engine, "info", None) or {}).get("embed")
    if isinstance(raw, str) and getattr(engine, "embed_info", lambda: None)():
        return "engine", f"notes: engine embed={raw}"
    return "warning", ("notes: the engine has no embed command (INFO embed= absent: --embed-batch missing or the engine logged "
                       "'EMB is off' / 'pockets are off'); notes are found by words only")


def build_model(a, cfg: dict, logs, multi: bool, known, mini_sandbox=None, helper=None, system_tools=None) -> Service:
    """The Service of one checked model, unloaded. With several models a numbered vision sidecar waits for its model's
    turn too."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine:
        missing = [n for n in TOKENIZER_NEEDED if n not in files]
        if missing:                                     # check the pack before deferring tokenizer construction
            raise ModelError(f"tokenizer missing: {', '.join(missing)}" if cfg.get("tokenizer") is not None
                             else f"tokenizer missing: {a.tokenizer}/vocab.json")
        try:
            import tokenizer  # noqa: F401  # the same goes for a package the tokenizer imports
        except ModuleNotFoundError as e:
            if e.name == "tokenizer":                   # Basalt's own file, not a package uv installs
                raise ModelError(f"{ROOT / 'tools' / 'tokenizer.py'} is missing: the Basalt tree is incomplete") from None
            raise ModelError(f"the tokenizer needs the Python package {e.name} "
                             f"(`uv sync` in {ROOT})") from None
        tok = Lazy(lambda: tokenizer_of(files))
    else:
        tok = tokenizer_of(files)
    has_grammar = False
    more_samplers, gbnf_grammar = a.more_samplers == "on", a.gbnf_grammar == "on"
    if not a.mock_engine:
        vision = None
        env = child_env(cfg)
        sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
        if a.lazy and not multi:
            drop_sidecar_vision(cfg)
        shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
        shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
        from serve.config import unfiltered_penalty
        if unfiltered_penalty(sampling_defaults):
            print(tagged("warning", f"{cfg['model_name']} repetition penalty without a tail filter can degrade "
                         "sampled text. Try --top-p 0.95 or --top-k 40."), flush=True)
        print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
        for line in cfg["start_lines"]:
            print(line, flush=True)
        if cfg.get("vision"):
            mode = cfg["vision"].get("mode")
            if mode == "dynamic":
                vision = EngineVision({**cfg["vision"], "media_cache": a.media_cache})
            elif mode == "auto":
                vision = AutoVision(cfg["vision"], log=cfg.get("log"), env=env, start=not multi)
            else:
                vision = Vision(cfg["vision"], log=cfg.get("log"), env=vision_env(env, mode), start=not multi)
            vision.cache_limit = a.vision_cache_mib << 20
        if a.lazy and not multi:
            print(tagged("model", "unloaded, the first request loads it"), flush=True)
        has_grammar = known is not None and "--grammar" in known
        if a.grammar and not has_grammar:
            print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
        if not more_samplers and more_samplers_on(sampling_defaults):
            raise ModelError("--more-samplers is off: a default that sets " + ", ".join(more_samplers_on(sampling_defaults))
                             + " needs --more-samplers on")
        if more_samplers and (known is None or "--more-samplers" not in known):
            print(tagged("warning", "--more-samplers is on but this engine has no --more-samplers; a request that sets "
                         "one is refused"), flush=True)
            more_samplers = False
        if gbnf_grammar and not has_grammar:
            print(tagged("warning", "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"),
                  flush=True)
        cdir = flag_value(engine_args(cfg), "--conversation-cache-dir")
        cmib = flag_value(engine_args(cfg), "--conversation-cache-disk-mib") or "0"
        if cdir and cmib != "0" and a.debug:
            print(tagged("disk", f"conversations={cdir} disk-mib={cmib}"), flush=True)
        # always built unloaded: the load itself is the lazy path's, started by the caller instead of by a request
        engine = ProcessEngine(cfg["engine_bin"], start_words(a, cfg, known), log=cfg.get("log"), env=env, lazy=True)
        if cfg.get("log"):                              # follow the engine's log file
            print(f"[server] engine log: {cfg['log']}", flush=True)
            follow_log(logs, cfg["log"], engine, early_start.log_start(cfg["log"]))
        else:
            ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        if isinstance(vision, EngineVision):
            vision.attach(engine)
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."], batch=a.max_running or 0), None, dict(a.sampling_launch)
        engine.info = {"settings": 1, "matrix": 1}      # the console's Engine page over the mock's rows and matrix
        has_grammar = True
    dialect, template = prompt_side(files, cfg)
    if cfg.get("tokenizer") is not None and "chat_template.jinja" not in files and dialect.uses_template_source:
        print(tagged("model", f"{cfg.get('model_name', 'basalt')}: no chat template in pack; using bundled template"), flush=True)
    svc = Service(engine, tok, template,
                  model_name=cfg.get("model_name", "basalt"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  grammar_engine=bool(a.mock_engine or has_grammar), dialect=dialect,
                  video_max_tokens=a.video_max_tokens or dialect.video_max_tokens or VIDEO_MAX_TOKENS,
                  more_samplers=more_samplers, gbnf_grammar=gbnf_grammar)
    svc.logs = logs
    if helper is not None:
        svc.helper = helper
    if system_tools is not None:
        svc.system_tools = system_tools
        system_tools.web, system_tools.sees = svc.web_tools, lambda: svc.vision is not None
    svc.helper.services.append(svc)
    svc.lora_plan, svc.lora_kv = cfg.get("lora_plan"), cfg.get("lora_kv") or {}
    from serve.skills import SkillsLibrary, DEFAULT_ROOT
    svc.skills = SkillsLibrary(cfg.get("skills_root") or DEFAULT_ROOT)
    if not a.mock_engine:
        svc.skills.start_checks()
    svc.lora_library = lora_library_of(a, cfg, svc, engine, svc.skills)
    if svc.lora_library is not None:
        svc.lora_library.system_tools = svc.system_tools
        svc.lora_library.loop_guard = svc.guard_mode
        svc.lora_library.loop_choices = svc.loop_choices
        svc.lora_library.thinking_switch = svc.can_switch_thinking      # asked later: the notes store comes below
    svc.loop_depth, engine.loop_of, engine.loop_most = cfg.get("loop_depth") or 0, loop_of(a, cfg), loop_most(a)
    svc.decisions = a.decisions
    svc.engine.own_slot = bool(a.decisions and a.decisions.own_slot)
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
    svc.reasoning_wrap_up_mode = a.reasoning_wrap_up
    svc.answer_room = a.answer_room
    svc.reasoning_effort = a.reasoning_effort
    svc.terse = a.terse
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.loop_guard_mode = a.loop_guard_mode
    svc.thinking_max_codeblocks = a.thinking_max_codeblocks
    svc.force_call_on_reopen = a.force_call_on_reopen
    svc.mini_tools_helper = bool(a.mini_tools_helper) and dialect.mini_turns is not None
    svc.mini_sandbox = mini_sandbox if svc.mini_tools_helper else None
    svc.notes = notes_of(a, svc)
    guard_of(a, svc)
    show_card(a, cfg, svc)
    svc.vision_card = vision_card(cfg["vision"].get("mode")) if cfg.get("vision") else None   # a numbered sidecar's card
    svc.arch = cfg.get("arch")
    if multi:
        svc.start_tries = SWAP_START_TRIES
    return svc


def show_card(a, cfg: dict, svc) -> None:
    """The cards a model runs on, and what the console's model menu shows of it."""
    svc.gpu_indices = gpus_in_play(cfg, engine_args(cfg) if not a.mock_engine else [])   # the cards /metrics reads
    svc.gpu_index = svc.gpu_indices[0]
    svc.kv_formats = cfg.get("kv")
    # what the console's model menu shows: the cards and whether it reads video, and in its tooltip the KV type and slots;
    # the cards' nvidia-smi numbers name them for the chat's Salty
    svc.card = {k: v for k, v in {"gpus": len(svc.gpu_indices), "gpu_ids": list(svc.gpu_indices),
                                  "kv": flag_value(engine_args(cfg), "--kv") if not a.mock_engine else None,
                                  # with per-card counts the pool's slots are their sum, not the largest
                                  "slots": sum(cfg["max_running_cards"]) if isinstance(cfg.get("max_running_cards"), list)
                                  else (a.max_running or None),
                                  "video": svc.vision is not None and bool(svc.dialect.video_pad)}.items() if v}   # reads video, known before a load


def start_words(a, cfg: dict, known) -> list[str]:
    """The engine's whole command line after its model checks; --debug turns its decode-gap warnings and flight recorder on, unless
    the model's args carry one."""
    margs = engine_args(cfg)
    more = ["--more-samplers", "on"] if a.more_samplers == "on" and known is not None and "--more-samplers" in known else []
    return margs + grammar_words(known) + more + debug_gap_words(a.debug, known, margs) + debug_trace_words(a.debug, known, margs)


def follow_log(logs, log: str, engine, start: int | None) -> None:
    """The engine's log file into the server's, from `start` or its end; a file that is followed already goes on."""
    followed = engine.__dict__.setdefault("followed_logs", set())
    if log not in followed:
        followed.add(log)
        threading.Thread(target=tail_file, args=(logs, log, "eng"),
                         kwargs={"on_line": engine_echo(engine), "start": start, "skip": lambda line: load_progress(line) is not None}, daemon=True).start()


def prompt_side(files: dict, cfg: dict):
    """(dialect, its template, built on first use): the model's exported chat template, else the bundled one."""
    source = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    dialect = dialect_for(cfg.get("arch"), source, cfg.get("chat_protocol"))
    template = Lazy(lambda: dialect.template(source))
    dialect.load_template = template.get
    return dialect, template


def put_pack(a, cfg: dict, svc, known, logs) -> None:
    """Another pack of the model in the place of the one that `svc` served, whose engine has ended (serve/model_choice.py): from the next load on
    the service is what build_model makes of that pack. What the service knows of the model itself, its aliases, notes and clients, stays."""
    if a.mock_engine:
        return
    from serve.engine.modelfile import ModelFile
    engine, files, before = svc.engine, cfg["tokenizer"], svc.engine.model_path
    if svc.vision is not None:
        projector = [ModelFile(path).sections.get("vision/mmproj", (None,) * 3)[2] for path in (before, a.model)] if os.path.isfile(before) else [None, 0]
        if projector[0] != projector[1]:
            svc.vision.forget_all()             # pictures that another projector encoded
        svc.vision.other_model(os.path.abspath(a.model))
    follow_log(logs, cfg["log"], engine, None)
    engine.other_command(start_words(a, cfg, known), cfg["log"], child_env(cfg))
    svc.loop_depth, engine.loop_of, engine.loop_most = cfg.get("loop_depth") or 0, loop_of(a, cfg), loop_most(a)
    svc.tok = Lazy(lambda: tokenizer_of(files))
    svc.dialect, svc.template = prompt_side(files, cfg)
    svc._prompt_prefix_cache = None
    svc.sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
    svc.kv_formats = cfg.get("kv")
    show_card(a, cfg, svc)
    svc.engine_settings.other_start()
    svc.notes_current = False                   # their vectors are made anew after the load
    if (lib := svc.lora_library) is not None:
        lib.other_pack(**library_side(a, cfg))
        if takes_adapters(a):
            lib.packs = packs_of(lib, a.model)
            expert_modes_of(lib, engine, Path(cfg["log"]).parent / "expert-modes", model_geometry(a))


def check_models(services: list[Service], pools: dict[Service, list[Service]] | None = None) -> None:
    """Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget. The model file's name is a request route too (docs/configuration/models.md), not an identity:
    several profiles of one file each have their own alias, so only the alias is checked here. ModelError names the
    last of the models given, the one that clashes with those before it."""
    pools = pools or {}
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        if seen.setdefault(svc.model, svc) is not svc:
            raise ModelError(f"--config: {svc.model!r} names two models: give each its own alias")
        for replica in pools.get(svc, [svc]):
            args = getattr(replica.engine, "spawn", (None, []))[1]
            where = flag_value(args, "--conversation-cache-dir")
            if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                    folders.setdefault(where, svc.model) != svc.model:
                raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


RAM_FLOOR_BEAT_MIB = 1024    # kept free above the engines' own RAM reserve while models are parked
RAM_RESERVE_DEFAULT_MIB = 2048


def co_resident_refusal(max_loaded: int, cards: dict[str, frozenset]) -> str | None:
    """Why `max-loaded-models` above 1 cannot work with these models (name -> the cards it uses), or None. Two loaded
    models never share a card: no engine setting caps what an engine takes of a card's VRAM, so a second engine on it
    would take what the first needs. With no two models on separate cards, a second one could never load beside the first."""
    if max_loaded < 2:
        return None
    names = list(cards)
    if any(not cards[x] & cards[y] for i, x in enumerate(names) for y in names[i + 1:]):
        return None
    used = ",".join(str(c) for c in sorted(set().union(*cards.values())))
    return (f"--max-loaded-models {max_loaded}: no two models run on separate cards (GPU {used}), and two loaded models "
            f"never share a card, as no engine setting caps a model's VRAM; give the models separate cards (\"gpu\") "
            f"or leave the setting at 1")


def model_cache_plan(a, services: list[Service]) -> tuple[int, int]:
    """The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when
    off. The floor is the highest reserve of any model and a margin, so the cache ends a parked model before the
    engines' own RAM guard acts. A setting that cannot work stops the start."""
    try:
        check_model_cache(a, len(services))
    except ValueError as e:
        fail(str(e))
    if not a.model_cache_mib:
        return 0, 0
    reserves = [flag_int(getattr(s.engine, "spawn", (None, []))[1], "--ram-reserve-mib") for s in services]
    reserve = max(RAM_RESERVE_DEFAULT_MIB if r is None else r for r in reserves)
    floor, total = reserve + RAM_FLOOR_BEAT_MIB, meminfo_mib("MemTotal")
    if total is not None and a.model_cache_mib > total - floor:
        fail(f"--model-cache-mib {a.model_cache_mib} is more than this machine can park: {total} MiB of RAM, "
             f"{floor} MiB of it kept free (ram-reserve-mib {reserve})")
    print(tagged("parking", f"up to {a.model_cache_mib} MiB of switched-away models, least recently used out first; "
                            f"ends one when RAM available drops under {floor} MiB"), flush=True)
    return a.model_cache_mib, floor


def _use_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def configured_max_context(cli: list[str], file: list[str]) -> int:
    """The configured --max-context: the command line wins, including an explicit 0; 0 when none is given."""
    value = flag_int(cli, "--max-context")
    if value is None:
        value = flag_int(file, "--max-context")
    return 0 if value is None else value


def main() -> int:
    _use_utf8_streams()
    ap = build_parser()
    engine_bin = ap.parse_known_args(sys.argv[1:])[0].engine_bin
    try:                                                # the engine's say on each flag comes with the registration below
        settings = model_settings(ap, sys.argv[1:])
    except ValueError as e:
        fail(f"--config: {e}")
    if "--gpu-plan" in settings[0][3]:
        return print_gpu_plan(settings)
    try:
        choice = model_choice.of(settings[0][0], settings)  # one model out of several, chosen on the Engine page
    except ValueError as e:
        fail(f"--config: {e}")
    if choice is not None:
        settings = choice.pick(settings)
    a = settings[0][0]                                  # the options every model shares read the same in each
    multi = len(settings) > 1
    if (multi or a.mock_engine) and any("--ucen-artifact" in fw + cw for _, _, fw, cw in settings):
        fail("--ucen-artifact requires exactly one native model")
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    color_mode = a.log_colors or os.environ.get("BASALT_LOG_COLORS") or "auto"
    if color_mode not in ("auto", "on", "off"):
        fail(f"BASALT_LOG_COLORS: expected auto, on, or off, got {color_mode!r}")
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout, mode=color_mode), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr, mode=color_mode), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    # everything the settings alone can say is checked before the server listens, so a bad start exits at once; what
    # needs the engine is checked after, while the page is already up
    try:
        check_start(settings)
    except ValueError as e:
        fail(str(e))
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        image_sources = image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))
    shared = Shared(logs)
    shared.image_sources = image_sources
    shared.settings_view = settings_view(a.config, sys.argv[1:])
    shared.build = engine_build_of(engine_bin) if engine_bin else None   # the console shows it before any model loads
    used_argv = settings[0][1]
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        # an empty key would silently disable authentication
        print("[server] error: --api-key is empty (give a key, or leave it out)", file=sys.stderr)
        return 2
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    shared.max_payload = a.max_payload_mib << 20
    shared.health_loading_503 = a.health_loading == "503"
    if a.api_key_file:
        if a.api_key:
            print("[server] error: give --api-key or --api-key-file, not both", file=sys.stderr)
            return 2
        try:
            a.api_key = api_key_from_file(a.api_key_file)
        except ValueError as e:
            print(f"[server] error: {e}", file=sys.stderr)
            return 2
    try:
        shared.api_key = api_key_of(a.api_key)
    except ValueError as e:
        print(f"[server] error: {e}: give a key, or leave --api-key out", file=sys.stderr)
        return 2
    try:
        shared.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        shared.session_headers = tuple(h.strip().lower() for h in (a.session_headers or "").split(",") if h.strip())
        shared.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    listen = None
    try:
        if a.listen_fd is not None:                     # a socket passed in: its address replaces --host and --port
            listen = listen_socket(a.listen_fd)
            host, port = listen.getsockname()[:2]
            ignored = [f"--{k} {v}" for k, v, got in (("host", a.host, host), ("port", a.port, port))
                       if v != ap.get_default(k) and v != got]
            if ignored:
                print(tagged("warning", f"{' and '.join(ignored)} not used: --listen-fd {a.listen_fd} is on "
                                        f"{url_host(host)}:{port}"), flush=True)
            a.host, a.port = host, port
        else:                                           # fail fast if the port is taken
            check_listener(a.host, a.port, "--port")
        web_host = check_web_listener(a)
    except OSError:
        fail(f"port {a.port} is in use (--port N)")
    except ValueError as e:
        fail(str(e))
    split = a.web_port is not None
    if shared.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in shared.allowed_hosts
              else tagged("hosts", ",".join(shared.allowed_hosts)), flush=True)
    if shared.cors_origins:
        print(tagged("cors", ",".join(shared.cors_origins)), flush=True)
        if "*" in shared.cors_origins and not shared.api_key:
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)
    if image_sources.url_hosts or image_sources.dirs or image_sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if image_sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(image_sources.dirs) or '-'}"), flush=True)
    registry = Registry([(m.alias or (Path(m.model).name if m.model else "basalt"),
                          Path(m.model).name if m.model else "basalt",
                          configured_max_context(cli_engine, file_engine), [e.alias for e, _ in m.adapters])
                         for m, _, file_engine, cli_engine in settings])
    shared.config_editor = ConfigEditor(a.config, sys.argv[1:], engine_bin, lambda: [(s.name, s.file) for s in registry.slots],
                                        cards=list if a.mock_engine else machine_cards)
    shared.config_text = ConfigText(shared.config_editor)
    router = Router([], shared=shared, registry=registry, max_loaded=a.max_loaded_models, max_queue=a.max_queue,
                    queue_timeout=a.queue_timeout, pool_spread=a.pool_spread)
    if choice is not None:
        choice.router, router.choice = router, choice
        choice.fetch.resume()
    # the first entry keeps the plain names of the files beside the config, so that a second one changes nothing for it
    own_files = multi or choice is not None and choice.index > 0
    own_settings = own_files and not (choice is not None and choice.plain)      # another pack of the first entry's model goes on with its settings
    httpd = serve(router, host=a.host, port=a.port, web_host=web_host, web_port=a.web_port, sock=listen)
    page_host, page_port = (web_host, a.web_port) if split else (a.host, a.port)
    here, page = url_host(a.host), f"http://{url_host(page_host)}:{page_port}/"
    # the one place the addresses and the APIs are printed: the server listens before the models are checked
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats {page}"
                 + (" api-key=on" if shared.api_key else "") + (f" listen-fd={a.listen_fd}" if listen else "")), flush=True)
    # reachable from other devices: print the addresses
    listeners = [(a.host, a.port, "/v1")] + ([(web_host, a.web_port, "/")] if split else [])
    for host, port, path in [x for x in listeners if x[0] not in LOOPBACK_NAMES]:
        ips = lan_addresses()
        for ip in ips:
            print(tagged("network", f"http://{url_host(ip)}:{port}{path}"), flush=True)
        if not ips:
            print(tagged("network", f"port={port}"), flush=True)
    if any(exposed_without_key(host, shared.api_key) for host, _, _ in listeners):
        print(tagged("warning", "no api key, open to the network (--api-key KEY)"), flush=True)

    def announcer(s: Service, m):
        said_pack, said_video = [None], [False]

        def announce():
            """After every weights load: the slot table once a pack, then the weights line (no URL)."""
            engine = s.engine
            pack, said_pack[0] = said_pack[0], getattr(engine, "model_path", "")
            if pack != said_pack[0]:
                if not a.mock_engine:
                    warn_tight_ram(engine.info.get("arena_mib"))
                    if (s.booting or pack is not None) and not multi and not s.min_free_vram_mib and s.vision_card is None and s not in router.pools:
                        early_start.keep(sys.argv[1:], engine.spawn, a.host, a.port)     # nothing has to come before this start
                if getattr(engine, "batch", 0):
                    requested = None if m.max_running_cards else m.max_running
                    print(tagged("slots", slots_text(engine.batch, engine.max_context, m.kv_pool, requested) + ", others queue"),
                          flush=True)
            print(tagged("weights", f"loaded{f' {s.model}' if multi else ''}, ctx={engine.max_context} "
                                    f"images={'on' if s.vision else 'off'}"), flush=True)
            if s.notes is not None:
                print(tagged(*notes_engine_line(engine)), flush=True)
                if not s.notes_current and getattr(engine, "embed_info", lambda: None)():
                    s.notes_current = True              # the vectors another pack left are made anew: a few dozen notes, seconds
                    threading.Thread(target=lambda: [store.reembed_all() for store in s.note_spaces.all()], name="notes-vectors", daemon=True).start()
            # with image input on, whether video works too: the encoder's own word (FFmpeg found or not), once
            video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
            if video and not said_video[0]:
                said_video[0] = True
                state, _, why = video.partition(" ")
                print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"),
                      flush=True)
        return announce

    stopped = threading.Event()

    def count_into(s: Service, path, pricing_cli: set, reset: bool = False) -> None:
        """The saved totals and prices of a model: its file at `path`, None for this start only."""
        s.cost_input_per_million = a.cost_in
        s.cost_output_per_million = a.cost_out
        s.cost_cache_write_per_million = a.cost_cache_write
        s.cost_cache_hit_per_million = a.cost_cache_hit
        if path:
            if reset:
                prev = totals_reset_file(path)
                if prev:
                    print(tagged("totals", f"reset {s.model}, previous saved to {prev}"), flush=True)
            s.totals_path = path
            s.load_totals(pricing_cli)

    def register() -> None:
        """Check each model with the engine and put its Service on the router, in the config's order. A model that fails
        is named and left out; the others serve."""
        refused = (lambda path, group: flag_refused(engine_bin, path, group)) if engine_bin else None
        try:
            checked = model_settings(ap, sys.argv[1:], refused, lambda path, words: True)
        except ValueError as e:
            return give_up(f"--config: {e}")
        try:
            known = engine_flags_of(engine_bin) if engine_bin else None
        except ValueError as e:
            return give_up(str(e))
        if choice is not None:
            checked = choice.pick(checked)
        plans = parallel_map(lambda m: plan_of(m[0], m[2], m[3]), checked)
        if engine_bin and any(p is None or isinstance(p, ValueError) for p in plans):
            # a plan says that its model has every flag; without one, ask which flags a model does not have
            checked = model_settings(ap, sys.argv[1:], refused, lambda path, words: flags_taken(engine_bin, path, words))
            if choice is not None:
                checked = choice.pick(checked)
            plans = parallel_map(lambda m: plan_of(m[0], m[2], m[3]), checked)
        cfgs: list[dict | None] = []
        for i, ((m, used, file_engine, cli_engine), plan) in enumerate(zip(checked, plans)):
            try:
                cfgs.append(check_model(m, file_engine, cli_engine, used, known, plan))
            except ModelError as e:
                cfgs.append(None)
                refuse(i, str(e))
        ok = [i for i, c in enumerate(cfgs) if c is not None]
        if not ok:
            return no_models()
        width = max(len(cfgs[i].get("model_name") or "") for i in ok) + 1
        shared_items = [x for x in cfgs[ok[0]].get("items", []) if all(x in cfgs[i].get("items", []) for i in ok[1:])] \
            if len(ok) > 1 else []
        line, shared_sleep = shared_line(shared_items, [checked[i][0].idle_sleep for i in ok])
        if line:
            print(tagged("engine", line), flush=True)
        pricing_cli = getattr(a, "pricing_cli", set())
        totals_owner: dict[str, str] = {}
        folds = None
        mini_sandbox = mini_sandbox_of(checked[ok[0]][0])
        helper = helper_mod.Helper(helper_mod.path_of(a.config))
        system_tools = system_tools_mod.Tools(system_tools_mod.path_of(a.config), system=HostRunner(), scratch=scratch_of(a), net=NetSandbox(**({"venv": a.mini_tools_python["venv"]} if a.mini_tools_python else {})), helper=helper)
        try:
            thinking_templates.LIBRARY = thinking_templates.Library(thinking_templates.path_of(a.config))
        except OSError as e:                            # a folder that cannot be made: the shipped ones, and none is saved
            print(f"[server] warning: thinking templates: {e}", flush=True)
            thinking_templates.LIBRARY = thinking_templates.Library(None)
        chat_templates.LIBRARY = chat_templates.Library(chat_templates.path_of(a.config))
        for i in ok:
            if stopped.is_set():
                return
            m = checked[i][0]
            cfgs[i]["shared_items"], cfgs[i]["name_width"] = shared_items, width
            try:
                configs = replica_configs(cfgs[i])
                replicas = [build_model(m, cfg, logs, multi or len(configs) > 1, known, mini_sandbox, helper, system_tools) for cfg in configs]
                s = replicas[0]
                pool = replicas if len(replicas) > 1 else []
                check_models([*router.services, s], {**router.pools, s: replicas})
                try:
                    adapted = adapted_services(s, m, cfgs[i])
                except ValueError as e:
                    raise ModelError(str(e)) from None
                for replica in replicas[1:]:
                    replica.share_model_state(s)
                tp = totals_path_of(a.totals_file, a.config)
                if tp and own_files:
                    try:
                        tp = totals_path_for_model(tp, choice.name if choice is not None else s.model)
                    except ValueError as e:
                        raise ModelError(str(e)) from None
                    if tp in totals_owner:
                        raise ModelError(f"models {totals_owner[tp]!r} and {s.model!r} would share the totals file {tp}; "
                                         "rename one of them")
                    totals_owner[tp] = s.model
            except ModelError as e:
                refuse(i, str(e))
                continue
            count_into(s, tp, pricing_cli, reset=a.totals_reset)
            s.engine_settings = EngineSettings(settings_path_of(a.config, s.model if own_settings else None))
            s.engine_settings.attach(s)
            s.warm = warm_of(a, s, s.engine_settings.path)
            folds = s.folds = folds or folds_of(a, s)
            if s.lora_library is not None:
                s.lora_library.folds = folds is not None
                s.lora_library.chat_templates = s.chat_templates
            for replica in replicas:
                replica.engine_settings = s.engine_settings
                replica.warm = s.warm
                replica.folds = s.folds
                replica.start_idle_unload(unloader=lambda idle_for=None, r=replica: router.unload(r, idle_for=idle_for))
                replica.start_idle_sleep(announce=not shared_sleep, name=s.model if multi else None)
                replica.on_loaded = announcer(replica, m)
            router.add_service(s, i, pool, adapted)
        services = list(router.services)
        if not services:
            return no_models()
        if choice is not None and services[0] not in router.pools:
            choice.packs = packs_beside(services[0], refused, known, pricing_cli)
        refusal = co_resident_refusal(a.max_loaded_models, {s.model: router.cards(s) for s in services})
        if refusal:
            return give_up(refusal)
        if a.max_loaded_models > 1:
            print(tagged("models", f"up to {a.max_loaded_models} loaded at once, one per card; the least recently used "
                                   f"idle one makes room"), flush=True)
        try:
            if a.model_cache_mib and len(services) > 1:
                router.set_cache(*model_cache_plan(a, services))
        except SystemExit:                              # fail() printed why
            return give_up(None)
        router.device_guard = DeviceGuard(guard_path_of(settings_path_of(a.config)), router.guarded_engines)
        router.start_telemetry()
        train_of(a, router)
        if router.cache is not None:
            router.start_guard()
        registry.finish()
        first = registry.slots[0].svc
        if a.mock_engine:
            for s in services:
                s.on_loaded()
        # A fast engine can finish while the registration thread prepares the tokenizer.
        if a.open:
            open_when_ready(router.front, page, now=bool(a.mock_engine or a.lazy))
        if not a.mock_engine and (not a.lazy or choice is not None and choice.trial) and first is not None:
            if multi or first in router.pools:
                router.preload(first)                   # the first entry; a failed load leaves the others servable
            else:
                first.start_load()                      # the page and the API are up; requests wait for the load

    def packs_beside(s: Service, refused, known, pricing_cli: set):
        """The two steps of a change between packs of the model that `s` serves (serve/model_choice.py)."""
        def prepare(name: str):
            """The entry `name` checked as a start checks it, the engine and the registry asked anew, while the present pack serves; None when
            only a new start of the server can change to it."""
            m, used, file_engine, cli_engine = next(e for e in model_settings(ap, sys.argv[1:], refused, lambda path, words: True) if model_choice.name_of(e) == name)
            cfg = check_model(m, file_engine, cli_engine, used, known, plan_of(m, file_engine, cli_engine))
            return (m, cfg) if a.mock_engine or cfg.get("arch") == s.arch and bool(cfg.get("vision")) == (s.vision is not None) else None

        def put(pack) -> None:
            """After `choice` is the new pack's and the engine has ended."""
            m, cfg = pack
            put_pack(m, cfg, s, known, logs)
            slot = registry.slots[0]
            slot.file, slot.names = Path(m.model).name, s.served_names()
            path = totals_path_of(a.totals_file, a.config)
            s.forget_totals()
            count_into(s, totals_path_for_model(path, choice.name) if path and choice.index else path, pricing_cli)
            if s.train is not None:
                measured_of(m, s, choice)
        return prepare, put

    def refuse(index: int, why: str) -> None:
        name = registry.slots[index].name
        print(f"[server] error: model '{name}': {why}", file=sys.stderr, flush=True)
        registry.failed(index, why)

    def no_models() -> None:
        reasons = " | ".join(slot.error for slot in registry.slots if slot.error)
        give_up(f"no model passed its checks: {reasons}")

    def give_up(why) -> None:
        if why:
            print(f"[server] error: {why}", file=sys.stderr, flush=True)
        registry.abort(why or "start failed")

    def register_guarded() -> None:
        try:
            register()
        except Exception:
            import traceback
            traceback.print_exc()
            give_up("the model checks crashed")

    threading.Thread(target=register_guarded, daemon=True, name="register").start()
    # SIGTERM takes Ctrl+C's path (QUIT to the engine) so a container stop does not orphan it
    def on_sigterm(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        # a shell that starts the server in the background leaves SIGINT ignored, and Python then raises no
        # KeyboardInterrupt for it: Ctrl+C's path is installed whatever the server inherited
        signal.signal(signal.SIGINT, signal.default_int_handler)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    rc = 0
    try:
        while True:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
            first = registry.slots[0].svc
            if choice is not None and choice.look(registry):
                raise KeyboardInterrupt
            if registry.fatal is not None:              # the checks of the whole start failed
                rc = 2
                raise KeyboardInterrupt
            if first is not None and first.boot_error is not None:   # the start-up load failed: requests waiting on it get the error
                time.sleep(2)
                rc = 1
                raise KeyboardInterrupt
    except KeyboardInterrupt:
        stopped.set()
        if not rc:
            print("[server] stopping (Ctrl+C again to force)", flush=True)
        services = list(router.services)
        closers = [s.train.close for s in services if s.train]     # first: the cards are the engine's again
        closers += [s.comparisons.close for s in services if s.comparisons] + [s.grounds.close for s in services if s.grounds]
        closers += [s.knowledge.close for s in services if s.knowledge]
        closers += [router.stop, httpd.shutdown]
        for s in router.engines:
            closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # second Ctrl+C: do not wait for the engine
                for s in router.engines:
                    if getattr(s.engine, "proc", None):
                        s.engine.proc.kill()
            except Exception as exc:                    # an engine that would not end (EngineStuck): the rest still close
                print(f"[server] warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        # no engine outlives a server that says it stopped: whatever one an engine object no longer holds ends here
        if lifeline.reap():
            print("[server] an engine was still running and was ended", file=sys.stderr, flush=True)
        print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    code = model_choice.run(main)
    # a thread still busy with a late request must not keep a server that has stopped alive
    exiter = threading.Timer(10.0, os._exit, [code if isinstance(code, int) else 1])
    exiter.daemon = True
    exiter.start()
    sys.exit(code)
