# Agnes-3.1-Pro

[Agnes-AI/Agnes-3.1-Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) is [Flash-Next](qwen38-flash-next.md) fine-tuned, with layers 20 to 23
written out three times: 56 layers where Flash-Next has 48, every width the same. It runs on Flash-Next's code and kernels (`qwen4exp`).

**Nothing here has run on the released weights yet.** The converter, the chat template and the RoPE are tested on small models with random weights.

## Pack

```sh
python3 tools/convert/convert.py --checkpoint Agnes-3.1-Pro --name "Agnes-3.1-Pro NVFP4-DQ8" --out Agnes-3.1-Pro-NVFP4-DQ8.basalt
```

- The checkpoint is a 396 GB download. The pack is estimated at 145 GB.
- The release has no draft layer. `basalt serve` runs such a pack with `--spec 0`, one token per window.
- `--sections-from Qwen3.8-FN-NVFP4-DQ8.basalt` puts Flash-Next's MTP drafter into the pack, and nothing else of that file. How many of its drafts
  this model accepts is not measured. A drafter changes the speed, not the text.

`basalt serve` fills the experts' VRAM from an expert profile, and none is shipped for this model. Make the first one from Flash-Next's, and let the
server learn its own from there:

```sh
python3 tools/agnes_profile.py data/profiles/qwen4exp-48x512.prof agnes-56x512.prof
basalt serve Agnes-3.1-Pro-NVFP4-DQ8.basalt --spec 0 --kv int8 --expert-profile agnes-56x512.prof --expert-profile-save agnes-learned-56x512.prof
```

## Architecture

42 gated delta-net layers and 14 QSA layers with an indexer (every fourth), hidden size 2,560, 4 hyper-connection streams of rank 320, the n-gram
embedding (PLE) on the second layer, 512 routed experts per layer (top-10) plus one shared. The config calls the two kinds
`agnes_delta_attention` and `agnes_global_attention`. Layers 24-27 and 28-31 hold the same weights as 20-23.

RoPE is YaRN x4 over 262,144 positions **at every length**. The converter writes it into the pack (`qwen4exp.rope.scaling.*`), so do not pass
`--rope-scaling none`, and leave out `rope_context_profiles`: the RoPE tick of an alias's context size is Flash-Next's and is refused here. The
sizes themselves and Infinity work, all under this one RoPE.

## Chat

Flash-Next's format: thinking efforts, `<tool_call>` tools, pictures. The model's own template also puts a text about the model (who it is, who made it)
into every system turn. The server keeps it, in the first lines of the original on the Templates page
(`forced_system`). For an alias without it, make a template of its own with `""` there and choose it for the alias.

## Files made for Flash-Next

Adapters, expert profiles, expert lists, 2-bit copies and the loop file of Flash-Next are for 48 layers and are refused. The features work with files
made for this model, except the loop, which exists for Flash-Next's layers only, and training here: the trainer knows the plain RoPE
only and refuses this pack. Adapters trained elsewhere on this model load. An adapter is told by the base model it names: one that names none, or
names something else, is not recognised as Flash-Next's. PLE packs change the n-gram table, which is the same in both models.
