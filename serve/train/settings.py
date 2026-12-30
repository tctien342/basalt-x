"""What a training job can be set to, described once: `SETTINGS` gives the defaults, the checks, and the text that the page and
the chat show (GET /v1/train/defaults). A job keeps its settings as the trainer's job.json has them (`config`); outside,
a key inside an object is written with a dot (`early_stop.patience`). Stdlib only."""
from __future__ import annotations

import copy
import math

from serve import expert_modes
from serve.train.store import DEFAULT_QUEUE, RESUME_S, VERSION, Invalid, number_error

TARGETS = [
    {"value": "attention", "label": "Attention layers", "help": "How the model looks back at the text. Good for behaviour, tone and format."},
    {"value": "gdn", "label": "Recurrent (GDN) layers", "help": "What it carries along while it reads. Works together with attention; keep both for most adapters."},
    {"value": "shared_expert", "label": "Shared experts", "help": "The part of every layer that all text passes through. Adds room for style and knowledge."},
    {"value": "lm_head", "label": "Output layer (lm_head)", "help": "The score of every word it can write. Only for wrong words or the wrong language."},
]
# group: "targets", "common" and "advanced" are the page's; "other" is set by the server or by continuing from a version
SETTINGS = [
    {"key": "targets", "group": "targets", "type": "list", "default": ["attention", "gdn"], "choices": TARGETS,
     "label": "What to train", "help": "The parts of the model the adapter changes. More parts learn more, take longer and need more examples."},
    {"key": "rank", "group": "common", "type": "int", "min": 1, "max": 64, "default": 16,
     "label": "Rank", "help": "Size of the change. Higher learns more, takes more memory, and learns a small set by heart sooner."},
    {"key": "alpha", "group": "common", "type": "number", "min": 0.1, "max": 512, "default": 16.0,
     "label": "Alpha", "help": "Scale of the change: alpha divided by rank. Usually the rank or twice it."},
    {"key": "lr", "group": "common", "type": "number", "min": 1e-7, "max": 1e-2, "default": 1e-4,
     "label": "Learning rate", "help": "How big each step is. Too high and the loss jumps, too low and little is learned."},
    {"key": "epochs", "group": "common", "type": "number", "min": 0.1, "max": 100, "default": 3.0,
     "label": "Passes over the data", "help": "More passes learn the examples better, and can learn them by heart."},
    {"key": "max_steps", "group": "common", "type": "int", "min": 1, "max": 100000, "default": 1000,
     "label": "Step limit", "help": "It ends here even when the passes are not done."},
    {"key": "max_len", "group": "common", "type": "int", "min": 128, "max": 16384, "default": 4096,
     "label": "Longest example, in tokens", "help": "Longer rows are left out when the data is prepared, and cut off when this is lowered later."},
    {"key": "batch_tokens", "group": "common", "type": "int", "min": 256, "max": 32768, "default": 4096,
     "label": "Batch, in tokens", "help": "How much text is computed at once. Larger is steadier and needs more card memory."},
    {"key": "expert_mode", "group": "common", "type": "experts", "default": expert_modes.FULL,
     "label": "Experts", "help": "Train on the whole model, or on the part of its experts that an alias with the same setting uses. The version's own alias gets the setting too."},
    {"key": "grad_accum", "group": "advanced", "type": "int", "min": 1, "max": 64, "default": 1,
     "label": "Batches a step", "help": "Batches added up before the weights change: a larger step without more card memory."},
    {"key": "warmup", "group": "advanced", "type": "int", "min": 0, "max": 10000, "default": 20,
     "label": "Warm-up, in steps", "help": "The learning rate rises to its value over these first steps, then falls slowly."},
    {"key": "dropout", "group": "advanced", "type": "number", "min": 0, "max": 0.5, "default": 0.0,
     "label": "Dropout", "help": "Share of the adapter's input left out at random, against learning by heart. 0 is off."},
    {"key": "weight_decay", "group": "advanced", "type": "number", "min": 0, "max": 1, "default": 0.01,
     "label": "Weight decay", "help": "Pulls the change back towards zero a little at every step. 0 is off."},
    {"key": "clip", "group": "advanced", "type": "number", "min": 0, "max": 100, "default": 1.0,
     "label": "Gradient limit", "help": "Caps a single step, so that one odd batch cannot throw the run off. 0 is off."},
    {"key": "eval_every", "group": "advanced", "type": "int", "min": 1, "max": 100000, "default": 50,
     "label": "Check every, in steps", "help": "How often it is measured on the rows held back. The best check becomes the version."},
    {"key": "early_stop.patience", "group": "advanced", "type": "int", "min": 0, "max": 100, "default": 5,
     "label": "Stop early after", "help": "Checks in a row without improvement before it stops by itself. 0 never stops early."},
    {"key": "early_stop.min_delta", "group": "advanced", "type": "number", "min": 0, "max": 1, "default": 0.002,
     "label": "Smallest improvement", "help": "How much the eval loss must fall to count as better."},
    {"key": "save_every", "group": "advanced", "type": "int", "min": 1, "max": 100000, "default": 50,
     "label": "Save every, in steps", "help": "How often a checkpoint is written. After a crash it goes on from the last one; a pause always saves."},
    {"key": "seed", "group": "advanced", "type": "int", "min": 0, "max": 2**31 - 1, "default": 42,
     "label": "Seed", "help": "The same seed gives the same start and the same order of the rows."},
    {"key": "schedule", "group": "other", "type": "choice", "default": "cosine", "choices": [{"value": "cosine", "label": "Cosine"}],
     "label": "Schedule", "help": "How the learning rate falls after the warm-up."},
    {"key": "base", "group": "other", "type": "model", "default": None,
     "label": "Base model", "help": "The model name the version is tested against and published on. Null is the served model."},
    {"key": "init_from", "group": "other", "type": "version", "default": None,
     "label": "Start from version", "help": "Go on from the weights of one of this job's versions, such as v1: targets and rank must be the ones it was trained with; "
     "another alpha rescales what it learned. Null starts from the base model."},
]
BY_KEY = {s["key"]: s for s in SETTINGS}
LEAST = {"careful": 384, "balanced": 320, "specialist": 256}      # the fewest experts a layer that an expert list's job may propose; all counts from the first down to it are measured
# ... of an expert list's job (store.is_list), which trains nothing
LIST_SETTINGS = [
    {"key": "size", "group": "common", "type": "choice", "default": "careful", "choices": [
        {"value": "careful", "label": "Careful", "help": "At least 384 of the 512 experts in each layer. For an alias that talks about anything, in languages other than English too."},
        {"value": "balanced", "label": "Balanced", "help": "At least 320. For one kind of work."},
        {"value": "specialist", "label": "Specialist", "help": "Down to 256. For one narrow task: general knowledge will suffer."}],
     "label": "How small", "help": "Fewer experts answer faster, as more of them are on the cards. The smallest list that passes the check is proposed."},
    {"key": "guard_share", "group": "advanced", "type": "number", "min": 0.2, "max": 0.8, "default": 0.8,
     "label": "Share of the general texts", "help": "How much general texts count beside your data: multilingual chat, tool calls, code and general knowledge. Less fits your data better and loses more of everything else."},
    {"key": "tokens", "group": "advanced", "type": "int", "min": 16000, "max": 1000000, "default": 32000,
     "label": "Tokens measured", "help": "How much is read of your data, and as much of each kind of general text. More is steadier and takes longer, also for the answers that the model writes first."},
    {"key": "max_len", "group": "other", "type": "int", "min": 128, "max": 16384, "default": 4096,
     "label": "Longest example, in tokens", "help": "Longer rows are left out, and an answer that the model writes ends there."},
    {"key": "batch_tokens", "group": "other", "type": "int", "min": 256, "max": 32768, "default": 4096,
     "label": "Batch, in tokens", "help": "How much text is computed at once."},
    {"key": "seed", "group": "other", "type": "int", "min": 0, "max": 2**31 - 1, "default": 42,
     "label": "Seed", "help": "The same seed holds the same rows back."},
    {"key": "base", "group": "other", "type": "model", "default": None,
     "label": "Base model", "help": "The model name that writes the answers. Null is the served model."},
]
# of the server, for the knowledge packs' jobs and their data: kept beside the night window (`store.check_queue`) and changed there, also while a job runs
SERVER_SETTINGS = [
    {"key": "on_request", "group": "server", "type": "choice", "default": DEFAULT_QUEUE["on_request"], "choices": [
        {"value": "pause", "label": "Pause the training", "help": "The chat gets the full speed; the training goes on later."},
        {"value": "keep", "label": "Keep training", "help": "It goes on beside one request, whose answer comes about 40 % slower."}],
     "label": "When a chat arrives", "help": "Pause: the chat gets the full speed and the training goes on later. Keep training: one request at a time runs beside it on one card, so answers come about 40 % slower and long prompts are read slower. Either way the training gives its card back while more than one request runs, and for a picture. What the server does by itself (notes, preparing data) counts as a request like any other and never waits for a pack, but one alone does not pause it."},
    {"key": "resume_after_s", "group": "server", "type": "int", "min": RESUME_S[0], "max": RESUME_S[1], "default": DEFAULT_QUEUE["resume_after_s"],
     "label": "Go on after, in seconds", "help": "How long a paused job waits: with Pause since the last request, with Keep training since more than one ran. It then takes the card between two requests."},
    {"key": "night_cards", "group": "server", "type": "choice", "default": DEFAULT_QUEUE["night_cards"], "choices": [
        {"value": "both", "label": "Use both cards", "help": "About 1.5 times as fast. The engine sleeps, and the next request wakes it."},
        {"value": "one", "label": "Stay on one card", "help": "The engine stays awake on the other."}],
     "label": "At night", "help": "Inside the training hours. Both cards: once nobody has asked for the idle time, the engine sleeps and the training runs about 1.5 times as fast. The next request wakes the engine, which took 23 to 93 seconds when measured, and the training goes back to one card."},
    {"key": "prepare", "group": "server", "type": "choice", "default": DEFAULT_QUEUE["prepare"], "choices": [
        {"value": "idle", "label": "When idle, day and night", "help": "Whenever nobody has asked for a while."},
        {"value": "night", "label": "At night only", "help": "Inside the training hours."}, {"value": "ask", "label": "Only when I start it", "help": "Nothing runs by itself."}],
     "label": "Prepare data by itself", "help": "Learning texts of new and changed sources, and what their scripts ask a model. Your requests go first, a sleeping engine is woken for it only at night, and training keeps its own hours."},
]
PACK_BATCH_TOKENS = 3072        # of a pack's job, from its creation on: what one card holds. Same round, half the rows each (2026-12-24): 192 tok/s, 162 with 2,048; 4,096 does not fit
PACK_BATCH_TWO = 6144           # ... and with both cards at night: about 300 tok/s with 6,144 and with 8,192 (2026-12-24, 7 batches)
BATCH_FILL = 0.88               # how full batches are: 87 and 88 % in the two real runs of 2026-12-22
FIRST_SAVE = 10                 # the trainer's early checkpoint (train/run.py)
_KINDS = {"int": int, "number": float}


def flat(config: dict) -> dict:
    """A job's config with `early_stop` as dotted keys."""
    out = {k: v for k, v in config.items() if k != "early_stop"}
    out.update({f"early_stop.{k}": v for k, v in (config.get("early_stop") or {}).items() if k != "metric"})
    return out


def nested(config: dict) -> dict:
    out = {"early_stop": {"metric": "eval_loss"}}
    for key, value in copy.deepcopy(config).items():
        if key.startswith("early_stop."):
            out["early_stop"][key.partition(".")[2]] = value
        else:
            out[key] = value
    return out


DEFAULT_CONFIG = nested({s["key"]: s["default"] for s in SETTINGS})
DEFAULT_LIST = {s["key"]: s["default"] for s in LIST_SETTINGS}


def _error(s: dict, value) -> str | None:
    if s["type"] in _KINDS:
        return number_error(value, _KINDS[s["type"]], s["min"], s["max"])
    names = [c["value"] for c in s.get("choices", ())]
    if s["type"] == "list":
        ok = isinstance(value, list) and value and all(isinstance(v, str) and v in names for v in value)
        return None if ok else "one or more of " + ", ".join(names)
    if s["type"] == "experts":
        return None if expert_modes.listed(value) else "one of " + ", ".join(c["value"] for c in expert_modes.choices())
    if s["type"] == "choice":
        return None if value in names else "one of " + ", ".join(names)
    if value is None:
        return None
    if s["type"] == "version":
        return None if isinstance(value, str) and VERSION.fullmatch(value) else 'null or a version such as "v1"'
    return None if isinstance(value, str) and 0 < len(value) <= 120 else "a model alias"


def _changed(spec: dict, old: dict, known: dict, every: bool) -> tuple[dict, dict]:
    """(what `spec` changes of `old`, with `every` all of it; {key: what is wrong with it}). `known`: the settings by their keys."""
    new = {k: v for k, v in spec.items() if k not in old or v != old[k] or isinstance(v, bool)}
    if every:
        new = {**old, **new}
    errors = {}
    for key, value in new.items():
        if why := _error(known[key], value) if key in known else "unknown setting":
            errors[key] = why
    return new, errors


def check_list(spec, current: dict | None = None, *, every: bool = False) -> dict:
    """`check` for the job of an expert list."""
    if spec is not None and not isinstance(spec, dict):
        raise Invalid({"config": "an object"})
    old = {**DEFAULT_LIST, **(current or {})}
    new, errors = _changed(spec or {}, old, {s["key"]: s for s in LIST_SETTINGS}, every)
    if errors:
        raise Invalid(errors)
    return {**old, **new}


def check(spec, current: dict | None = None, *, rank_cap: int | None = None, head: str | None = None,
          versions: dict | None = None, every: bool = False) -> dict:
    """`spec` (dotted keys, or `early_stop` as an object) over `current`, else over the defaults; Invalid names every bad key.
    What stays as it was is not checked again, but with `every` (before a run) all of it is. `rank_cap`:
    the highest rank the engine can load beside the base model's adapters; `head`: the one of those that changes lm_head already.
    `versions`: the job's, {"v1": the config it was trained with, None when that is not known}; the trainer loads one (`init_from`)
    only into the same targets and rank."""
    if spec is None:
        spec = {}
    if not isinstance(spec, dict):
        raise Invalid({"config": "an object"})
    stop = spec.get("early_stop", {})
    if not isinstance(stop, dict) or stop.get("metric", "eval_loss") != "eval_loss":
        raise Invalid({"early_stop": "{patience, min_delta}: it watches the eval loss"})
    old = flat({**DEFAULT_CONFIG, **(current or {})})
    new, errors = _changed(flat(spec), old, BY_KEY, every)
    if "targets" in new and "targets" not in errors:
        new["targets"] = [c["value"] for c in TARGETS if c["value"] in new["targets"]]
    out = {**old, **new}
    if not errors:
        if out["max_len"] > out["batch_tokens"] and new.keys() & {"max_len", "batch_tokens"}:
            errors["max_len" if "max_len" in new else "batch_tokens"] = \
                f"the longest example ({out['max_len']} tokens) must fit into one batch ({out['batch_tokens']} tokens)"
        if rank_cap is not None and out["rank"] > rank_cap and "rank" in new:
            errors["rank"] = f"at most {rank_cap}: the engine cannot load a larger one beside the base model's adapters"
        if head and "lm_head" in out["targets"] and "targets" in new:
            errors["targets"] = f"lm_head: the base model's adapter {head} changes it already, and only one can"
        start = out["init_from"]
        if (spec or every) and start:                      # also when it stays: the run would end at its start, with the engine asleep
            if start not in (versions or {}):
                errors["init_from"] = f"there is no version {start}"
            elif versions[start]:
                was, other = versions[start], ", or init_from to null to start from the base model"
                if out["rank"] != was["rank"]:
                    errors["rank"] = f"{start} was trained with rank {was['rank']}: set rank to {was['rank']}{other}"
                if set(out["targets"]) != set(was["targets"]):
                    errors["targets"] = f"{start} was trained with {', '.join(was['targets'])}: set targets to exactly these{other}"
    if errors:
        raise Invalid(errors)
    return nested(out)


def parts(config: dict) -> list[str]:
    return [t["label"] for t in TARGETS if t["value"] in (config.get("targets") or [])]


PACK_S: tuple[float, float] | None = None      # seconds of a knowledge pack's training: (once, for each name); None: not measured yet


def pack_seconds(names: int) -> int | None:
    return None if PACK_S is None else round(PACK_S[0] + PACK_S[1] * names)


USUAL_TOK_S = 200.0         # of the trainer on this machine's two cards (196-216 measured on 2026-12-23), until a run of the present one says better


def plan(config: dict, data: dict, tok_s: float | None, ran: int) -> dict:
    """What a run with these settings comes to: {"parts": [label], "steps", "tokens", "seconds", "tok_s", "measured", "warnings": [{"key",
    "message"}]}. The numbers are estimates without the checks on the way, None while the data is not known.
    `tok_s`: what a run of the present trainer measured, None for the usual speed ("measured" false).
    `ran`: the largest batch a finished run here has had."""
    c = flat({**DEFAULT_CONFIG, **config})
    measured, tok_s = tok_s is not None, tok_s or USUAL_TOK_S
    rows, steps, tokens = data.get("train_tokens") or data.get("tokens"), None, None
    if rows:
        a_step = c["batch_tokens"] * c["grad_accum"] * BATCH_FILL
        steps = min(c["max_steps"], max(1, math.ceil(rows * c["epochs"] / a_step)))
        tokens = round(min(rows * c["epochs"], steps * a_step))
    warnings = []

    def warn(key: str, message: str) -> None:
        warnings.append({"key": key, "message": message})
    if "lm_head" in c["targets"]:
        warn("targets", "The output layer moves the score of every word, in every language: test other languages and ordinary questions too.")
    if c["targets"] == ["lm_head"] and c["lr"] <= DEFAULT_CONFIG["lr"]:     # measured on the toy set: loss 3.64 -> 1.73 in 15 steps
        warn("lr", f"The output layer alone learns very slowly at {c['lr']:g}: raise the learning rate step by step and watch the loss on the held-back rows.")
    if steps and c["warmup"] >= steps:
        warn("warmup", f"The warm-up ({c['warmup']} steps) is not shorter than the run (about {steps} steps): the learning rate does not reach its value.")
    if steps and c["eval_every"] >= steps:
        warn("eval_every", f"The run has about {steps} steps and is checked every {c['eval_every']}: only its end is measured, and it cannot stop early.")
    if steps and c["save_every"] >= steps > FIRST_SAVE:
        warn("save_every", f"The run has about {steps} steps and is saved every {c['save_every']}: after a crash most of it runs again.")
    if c["batch_tokens"] > max(ran, DEFAULT_CONFIG["batch_tokens"]):
        warn("batch_tokens", f"No run here has finished with a batch over {max(ran, DEFAULT_CONFIG['batch_tokens'])} tokens: it may run out of card memory.")
    had = data.get("max_len")
    if had and c["max_len"] > had:
        warn("max_len", f"The data was prepared for {had} tokens: longer rows were left out. Prepare it again to take them in.")
    elif had and c["max_len"] < had:
        warn("max_len", f"The data was prepared for {had} tokens: rows over {c['max_len']} are cut off, which can cut the end of an answer.")
    return {"parts": parts(c), "steps": steps, "tokens": tokens,
            "seconds": round(tokens / tok_s) if tokens else None, "tok_s": tok_s, "measured": measured, "warnings": warnings}
