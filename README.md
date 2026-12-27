<p align="center"><img src="docs/img/hero.svg" alt="Basalt-X: a 98 GB model on two small cards. Qwen3.8-Flash-Next for a handful of agents at once, on two RTX 5060 Ti." width="100%"></p>

**Basalt-X** is an inference engine and its web console, tuned for one home server. It keeps a large mixture-of-experts model split over two 16 GB graphics cards and
system RAM, serves it to several agents through the OpenAI and Anthropic APIs, and lets the same machine teach the model new things. Non-commercial and open source.

<p align="center"><img src="docs/img/bento.svg" alt="What Basalt-X does, around a picture of its console: experts chosen for each prompt, a second pass while thinking, quick decisions, five conversations of 512K tokens, documentation it reads and searches, training on the same cards, 2-bit copies, thinking templates, aliases, notes and tools." width="100%"></p>

## The machine

Everything here is built for, and measured on, one container:

| | |
|---|---|
| **Cards** | 2 × RTX 5060 Ti, 16 GB each, held at 150 W, no direct link between them |
| **CPU** | 56 threads on two Xeon E5-2683 v4 (AVX2) |
| **RAM** | 200 GB of DDR4 |
| **Model** | Qwen3.8-Flash-Next, IQ4_XS, a 98 GB file |

| Measured | |
|---|---|
| One conversation | 61 to 82 tokens/s |
| Four conversations together | 116 to 133 tokens/s |
| Reading a prompt of 26,000 tokens | 1,830 tokens/s |
| A quick decision | 0.6 s |

<sub>25 December 2026. The decision was measured in Performance mode, with less RAM in the machine.</sub>

## What it does

### Runs a model that does not fit

- **Experts where they pay:** the busiest on the cards, the rest in RAM, computed by both processors, each on its own memory.
- **2-bit stand-ins:** when an expert is missing on the cards, a small copy can answer in its place. An alias allows it for drafts, for every token or not at all.
- **Quality or Performance**, for the whole engine, an alias or a single request.
- **Conversations that fork:** a new one goes on from what another has read, pictures included.
- **Its own work gives way:** notes, facts and tests stop in the middle of a sentence when you ask something, and go on afterwards.

### Thinks differently for each task

- **Expert lists:** an alias uses only part of the experts, by a ready-made list, one made from your own texts, or one chosen for each prompt.
- **Adaptive K:** more experts for the tokens that need them, and more of them while thinking at maximum effort.
- **Looped layers:** the middle of the model runs a second time while it thinks.
- **Thinking templates** and a studio to try them side by side. Give an alias several, and the model picks one for each message.
- **Decisions:** the odds of each answer to a multiple-choice question, for clients and for the server itself.
- **A loop guard** ends a reply that only repeats itself.

### Knows your material

- **[Knowledge](serve/knowledge/README.md):** a link to a site, a GitHub folder, a dataset or your files. Several sites are read at once and checked again by themselves. The model searches them by word and by meaning, and a question in one language finds text in another.
- **Knowledge packs:** facts trained into the model's n-gram table, a pack for each source, switched on and off for each alias.
- **Notes:** what agents learn is kept for all, for a project or for one alias, checked before it is stored and tidied at night.

### Learns on the same cards

- **[LoRA adapters and knowledge packs](train/README.md)** from Hugging Face datasets or your own files, at once or in a night queue. A pack can train on one card while the other serves.
- **Data prepared in blocks:** ready-made steps, or Python of your own.
- **Tested before it goes live**, and mixed into an alias with a weight.

### Acts, within limits

- **Tools on the server:** web search, pages, PDFs and video transcripts, a closer look at a picture, and your own tools in Python that remember their state.
- **Text from outside is checked** for hidden instructions before the model reads it.
- **Helper and advisor:** a second model takes the small jobs, another reviews your training data.

### Shows what it is doing

[The console](docs/console.md) draws the engine as it works: experts, cards, training and indexing in 3D, a reader for every request, and a chat whose agent can work the whole console with your approval.

## Start

You need Linux, an NVIDIA Blackwell card (RTX 50 series) with driver R580 or newer, the CUDA 13 toolkit, CMake 3.30+, Ninja and GCC 13+.

Use a **v0.8.0 or newer** prebuilt archive for the commands below. Replace `X.Y.Z` and the platform with the
folder name you unpacked. Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.
If uv cannot find `pyproject.toml`, check whether you are inside `bin/` or one level above the extracted folder.

The v0.7.3 archive ships `requirements.txt`. Follow the [v0.7.3 instructions](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)
for that release or extract the newer archive into a fresh folder. Copying individual files from main mixes versions.

```sh
git clone https://github.com/tctien342/basalt-x
cd basalt-x
cmake --workflow --preset release       # bin/basalt and the server's Python environment
bin/basalt doctor                       # names whatever is missing, with its fix
uv tool run --from huggingface-hub hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-IQ4_XS.basalt --local-dir models
```

`basalt_config.json`, for two cards of 16 GB:

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen3.8-FN-UD-IQ4_XS.basalt",
    "alias": "qwen3.8-flash-next",
    "gpu": "0,1", "gpu-mode": "peer",
    "kv": "int8", "max-context": 262144, "max-running": 4
  }],
  "engine": { "kv-resident": 20480, "vram-reserve-mib": 640 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

Then open `http://127.0.0.1:8080`. Every setting is explained on the console's *Engine* page.

> [!WARNING]
> The console has no password, and its *Tools* page can run commands as a low-privilege user. Keep the server on a network you trust.

## Read on

[Console](docs/console.md) · [Configuration](docs/configuration/index.md) · [API](docs/api.md) · [Knowledge](serve/knowledge/README.md) · [Training](train/README.md) · [The page's source](ui/README.md) · [Building](docs/building.md)

## Credits

Basalt-X stands on [Basalt](https://github.com/jesdga95/basalt) and, before it, [Strata](https://github.com/Niko1221/Strata). The model is [Qwen](https://huggingface.co/Qwen)'s, the quantized experts are [Unsloth](https://huggingface.co/unsloth)'s and
[ISTA DASLab](https://huggingface.co/ISTA-DASLab)'s, the looped layers [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)'s. Everything else it borrows is named in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

[MIT licence](LICENSE).
