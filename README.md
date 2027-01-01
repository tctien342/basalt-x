<p align="center"><a href="https://basalt-x.botlm.app"><img src="docs/img/hero.webp" alt="An ultra mega banana vibe-coded engine that just works. A fork of Basalt, tuned for Qwen3.8-Flash-Next." width="100%"></a></p>

<p align="center"><b><a href="https://basalt-x.botlm.app">basalt-x.botlm.app</a></b>: what it does, in 3D</p>

**Basalt-X** is a fork of [Basalt](https://github.com/jesdga95/basalt), with more features and optimizations on top. It is tuned for **Qwen3.8-Flash-Next** and runs it even where it does not fit on the graphics cards: the busiest experts on the cards, the others in system RAM. It serves several agents at once through the OpenAI and Anthropic APIs, has a web console of its own, and can teach the model new things on the same cards. Non-commercial and open source.

<p align="center"><img src="docs/img/bento.svg" alt="What Basalt-X does, around a picture of its console: experts chosen for each prompt, a second pass while thinking, quick decisions, five conversations of 512K tokens, documentation it reads and searches, training on the same cards, 2-bit copies, thinking templates, aliases, notes, tools and a sandbox." width="100%"></p>

## Models

The engine is optimized for Qwen3.8-Flash-Next, and what stands here was made and tested with it. Other models have run on our server too, each with a part of it:

| Model | Here | Not supported yet |
|---|---|---|
| **Qwen3.8-Flash-Next** | The model everything is built around | |
| **[Agnes 3.1 Pro](docs/models/agnes-31-pro.md)** | Runs. It is Flash-Next fine-tuned, with 56 layers; an alias chooses how often its repeated layers run | Training, the looped form, Flash-Next's expert lists, 2-bit copies, context sizes that change the RoPE scaling |
| **[Qwen4 35B A3B](docs/models/qwen4-35b-a3b.md)** | Ran our server until 22 December 2026, with adapters and the looped form | Unknown for all that came after that day |
| **[Muse Glimmer](docs/models/museglimmer.md)** | Tried in December 2026 | Live adapters, knowledge packs, search by meaning, thinking templates, thinking off, training, the looped form |
| **[NemoChonk 95B](docs/models/mistral5.md)** | Tried in December 2026 | The same as Muse Glimmer, and expert lists, Performance, 2-bit copies, video |

One runs at a time. Basalt itself runs [more models](docs/models/index.md); those were not tried here.

## Measured

On our own server:

| | |
|---|---|
| **Cards** | 2 × RTX 5060 Ti, 16 GB each, PCIe 3.0 x8, held at 150 W |
| **CPU** | 56 threads on two Xeon E5-2683 v4 (AVX2) |
| **RAM** | 200 GB of DDR4 |
| **Model** | Qwen3.8-Flash-Next, NVFP4-DQ8, a 132 GB file |

| Measured | |
|---|---|
| One conversation | 57 tokens/s in Vietnamese, 81 in English, 119 for code |
| Four conversations together | 111 to 117 tokens/s |
| Reading a prompt of 13,000 tokens | 1,290 tokens/s |
| A quick decision | 0.5 s |
| Start with the experts still in RAM | 41 to 50 s |

<sub>28 December 2026, all with this file. One conversation: 300 tokens, greedy, mean of two rounds. Four: 140 tokens each, four rounds, with 2-bit copies. The prompt is the mean of five reads after a warm-up, the decision the median of ten, with nothing else running.</sub>

## What it does

### Runs a model that does not fit

- **Experts where they pay:** the busiest on the cards, the rest in RAM, computed by both processors, each on its own memory.
- **2-bit stand-ins:** when an expert is missing on the cards, a small copy can answer in its place. An alias allows it for drafts, for every token or not at all.
- **Quality or Performance**, for the whole engine, an alias or a single request.
- **Conversations that fork:** a new one goes on from what another has read, pictures included.
- **Its own work gives way:** notes, facts and tests stop in the middle of a sentence when you ask something, and go on afterwards.
- **Another model from the page:** a second pack of the same model, changed while the server goes on, or another model, each with a part of what stands here ([Models](#models)). One runs at a time; a missing file is fetched when you choose it.
- **Kept cool:** the engine rests just enough to hold cards, processors, RAM and SSDs below the heat at which they slow themselves down.

### Thinks differently for each task

- **Fewer experts for easy words:** an alias can let a sure word use 2 (Fast) or 1 (Faster) of its 10 experts a layer. Single code questions were written 10% and 21% faster on our server; long chats gain less, and Faster is less exact outside code.
- **Expert lists:** an alias uses only part of the experts, by a ready-made list, one made from your own texts, or one chosen for each prompt.
- **Adaptive K:** more experts for the tokens that need them, and more of them while thinking at maximum effort.
- **Looped layers:** the middle of the model runs a second time while it thinks.
- **Thinking modes:** an alias has its own, and a decision or the model itself changes them as the work needs. A change does not make it read the chat again.
- **Thinking templates** and a studio to try them side by side. Give an alias several, and the model picks one for each message.
- **Decisions:** the odds of each answer to a multiple-choice question, for clients and for the server itself.
- **A loop guard** ends a reply that only repeats itself.
- **A closeness test** says how far the speed settings of an alias move it from the full model.
- **Context size for each alias:** 64K to 1M tokens, or **Infinity**: the old part of a long conversation is folded into notes in the background, and the model looks up what it needs from the part that was folded. In our test it answered 14 of 14 questions about folded chats of 130K and 264K tokens; it does not remember every word.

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
- **A working folder** for each conversation, in a sandbox: the model runs commands, works on the files you attach and gives you files and pictures back, large ones as links to your S3 storage.
- **One script, many tools:** the model writes a script that calls your client's tools and the server's, and reads only what it prints.
- **Slow tools become jobs** that go on beside the reply.
- **Skills:** fetched, or your own from the Skill studio, whose scripts the model can run. Tools and skills get the environment variables you pick for them, and no others.
- **Text from outside is checked** for hidden instructions before the model reads it.
- **Helper and advisor:** a second model takes the small jobs, another reviews your training data.

You choose for each alias which of these it has.

### Shows what it is doing

[The console](docs/console.md) draws the engine as it works: experts, cards, training and indexing in 3D, and every session step by step.

- **Where the time goes:** a profile of what one token costs on each card, the CPU and the SSD, and a benchmark with one, two or four requests at once.
- **Every expert in one picture,** and every cache with its size, its use and a reset.
- **A chat** that shows code, diagrams, charts and pages, takes files, and whose agent can work the whole console with your approval. Edit any question and the chat goes on from there as a fork; chats of thousands of messages open at once.

## Quick start

You need Linux, an NVIDIA Blackwell card (RTX 50 series) with driver R580 or newer, the CUDA 13 toolkit, CMake 3.30+, Ninja and GCC 13+. Basalt-X is built from source; [Building](docs/building.md) says more.

```sh
git clone https://github.com/tctien342/basalt-x
cd basalt-x
cmake --workflow --preset release       # bin/basalt and the server's Python environment
bin/basalt doctor                       # names whatever is missing, with its fix
uv tool run --from huggingface-hub hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ8.basalt --local-dir models
```

The file is 132 GB. `Qwen3.8-FN-UD-IQ4_XS.basalt` from the same place has 98 GB and suits a machine with less RAM.

`basalt_config.json`, for two cards of 16 GB:

```json
{
  "version": 2,
  "models": [{
    "model": "models/Qwen3.8-FN-NVFP4-DQ8.basalt",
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

Then open `http://127.0.0.1:8080`, or ask it something:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": "Hello"}]}'
```

Every setting is explained on the console's *Engine* page. Python and commands of the model need the [sandbox](tools/sandbox/README.md), installed once.

> [!WARNING]
> The console has no password, and its *Tools* and *Models* pages can run commands as a low-privilege user. A tool with a network also reaches your local one. Keep the server on a network you trust.

## Read on

[Console](docs/console.md) · [Configuration](docs/configuration/index.md) · [API](docs/api.md) · [Knowledge](serve/knowledge/README.md) · [Training](train/README.md) · [The page's source](ui/README.md) · [Building](docs/building.md)

## Credits

Basalt-X is a fork of [Basalt](https://github.com/jesdga95/basalt) by jesdga95, which itself goes back to [Strata](https://github.com/Niko1221/Strata). The model is [Qwen](https://huggingface.co/Qwen)'s, the quantized experts are [NVIDIA](https://huggingface.co/nvidia)'s, [Unsloth](https://huggingface.co/unsloth)'s and
[ISTA DASLab](https://huggingface.co/ISTA-DASLab)'s, the looped layers [sliderforthewin](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)'s. Everything else it borrows is named in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

[MIT licence](LICENSE).
