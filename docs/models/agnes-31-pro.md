# Agnes-3.1-Pro

[Agnes-AI/Agnes-3.1-Pro](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) is [Flash-Next](qwen38-flash-next.md) fine-tuned, with layers 20 to 23
written out three times: 56 layers where Flash-Next has 48, every width the same. It runs on Flash-Next's code and kernels (`qwen4exp`).

**It runs on two 16 GB cards here since 1 January 2027,** from the published pack below. The converter was tested on the CPU only.

## Pack

From a GGUF (its first shard; llama.cpp's names, as Flash-Next's GGUFs have them), with the MTP drafter of a Flash-Next pack:

```sh
python3 tools/convert/convert.py --gguf Agnes-3.1-Pro-Q4_K_M-00001-of-00004.gguf --mmproj mmproj.gguf \
    --sections-from Qwen3.8-FN-NVFP4-DQ8.basalt --out Agnes-3.1-Pro-Q4_K_M.basalt      # --dry-run first: the sections and sizes, nothing written
```

- Of a pack with another layer count only the drafter is taken, so the vision tower is this model's own `--mmproj` (or `--no-vision`). How many of
  Flash-Next's drafts this model accepts is not measured; a drafter changes the speed, not the text. A pack made without `--sections-from` has none and runs with `--spec 0`.
- `--ngram-from-base` takes the n-gram table from that pack too (samples of the two models' tables were the same). A table in the GGUF is compared with it
  first, by SHA-256 or, when the types differ, by the values of 4,096 rows; another table is refused. The shard that holds only the table need not be there.
- A GGUF under another architecture name is read as `qwen4exp` when its keys have exactly Flash-Next's widths, else refused.
- Without YaRN keys a 56-layer GGUF is refused: its writer dropped them. `--rope-yarn 4:262144` writes them into the pack.
- `--verify PACK --gguf ...` reads the pack back against the GGUF.

The released safetensors convert as well (`--checkpoint DIR --dense-q8-0`, with or without `--sections-from`): a 396 GB download, a pack of about 145 GB.

`basalt serve` fills the experts' VRAM from an expert profile, and none is shipped for this model. Make the first one from Flash-Next's, and let the
server learn its own from there:

```sh
python3 tools/agnes_profile.py data/profiles/qwen4exp-48x512.prof agnes-56x512.prof
basalt serve Agnes-3.1-Pro-Q4_K_M.basalt --kv int8 --expert-profile agnes-56x512.prof --expert-profile-save agnes-learned-56x512.prof
```

A finished pack is published by somebody else: [d0p3/Agnes-3.1-Pro-NVFP4-Basalt](https://huggingface.co/d0p3/Agnes-3.1-Pro-NVFP4-Basalt) (118 GB, with a profile
`qwen4exp-56x512.prof`). Its meta has the YaRN keys and the released chat template. Its drafter is DFlash2, made for Flash-Next, with its taps moved to
layers 5, 15, 33, 43 and 53; it has no MTP. The pack's record names those layers as block inputs (`target_layers`), but the drafter was trained on
the mean of the layers' hyper-connection streams (`mean_layers`, the converter's `--drafter-hc-mean`), so far fewer of its drafts are right than could be.
`--drafter-pack FILE` takes the drafter from a small `.basalt` of its own (the same `dflash2` section, a record with `mean_layers`) and leaves the pack as it is.
Measured 2027-01-02 on two cards and the CPU, the same given tokens, tokens/s before and after the mean taps, one head read for all slots' drafts and the
higher bar for drafts (`kPartialResidencyBlockScale`): four chats 90.2 -> 122.4 (thinking) and 75.2 -> 99.0 (answers, prose, a tool call) with three runs
of the repeated layers, 97.6 -> 132.7 with one; one chat 48.9 -> 58.9 and 68.4 -> 84.1. Four chats, the bar over its base: 1.4 and 2.8 are slower than 2.0 on thinking. DFlash2 runs beside K/V streamed from RAM
(`--kv-resident` with several slots). A layer split with that K/V is refused. `--spec 0` starts without the drafter and writes one token a step, prompt lookup off too.

Its n-gram table (28.8 GB, IQ4_NL) is Flash-Next's: same rows, same hash, finer in Flash-Next's NVFP4-DQ8 pack (Q8_0). `--ple-pack FILE` reads it from
there, so a disk with both packs needs it once; the start refuses a table of another size or hash. A row then takes 170 bytes of RAM in `ple-row-cache`, not 90.
A pack whose own table was freed (a hole in the file) is refused without `--ple-pack`.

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

LoRA adapters and the ucen artifact of Flash-Next are put on this model's layers when they are loaded: 0-23 go to 0-23, 24-47 to 32-55, and 20-23 to each of
their three runs. What writes to the residual stream there (`o_proj`, `out_proj`, the experts' and the shared expert's `down_proj`) is added at a third, for the model's own
weights there are a third of Flash-Next's (measured: 0.33, the routed experts' included; 1.0 in the other layers). Whose an adapter is its base model's name says, else its last
layer, 47 or 55; when neither does it is refused. This model is fine-tuned, so an adapter may fit it less well: how well is not measured.

Expert profiles, expert lists, 2-bit copies and the loop file of Flash-Next are for 48 layers and are refused; leave them out of this model's entry. The features work with
files made for this model (2-bit copies: a GGUF of all 56 layers with Q2_0 experts, as `--q2-experts`), except the loop, which exists for Flash-Next's layers only, and training
here: the trainer knows the plain RoPE only and refuses this pack. PLE packs change the n-gram table and are accepted by its identity.
