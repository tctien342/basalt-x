/**
 * What was measured for each setting and each switch of `exp`. Kept apart from the words because it goes out of date by itself.
 * Every figure comes from the measurement's own report and names what it was compared with. "No difference" is a result.
 * A new setting must choose: a measurement or `NOT_MEASURED` (`__tests__/settings-text.test.ts`). Never an estimate.
 */
export interface Measurement {
  /** What against what, and by how much: the line that is always visible. */
  result: string
  /** Local day of the run. */
  date: string
  /** Model file, what ran, how often. */
  setup: string
  /** Exact figures and the other values tried. */
  more?: string
  /** Why it may not hold today; said in the visible line. */
  old?: "older set-up" | "another model"
}
export const NOT_MEASURED = "not measured"
export type Measured = Measurement | typeof NOT_MEASURED

/*
 * The set-up of today: Flash-Next IQ4_XS (since 24 Dec), eight RAM modules over two processors (since the evening of 25 Dec),
 * the other card first (since 26 Dec). What ran before the evening of 25 Dec is an older set-up.
 */
const IQ4 = "Flash-Next IQ4_XS", IQ4_SIX = "Flash-Next IQ4_XS with six RAM modules", IQ3 = "Flash-Next IQ3_S, the smaller model file used before"
const EARLY = "Flash-Next IQ4_XS on the engine of early December", QWEN4 = "Qwen4-35B, the model used before Flash-Next"
const older = "older set-up", other = "another model"
const NOISE = "Two runs of the same set-up differ by 3 to 5%."

const SWEEP = `${IQ3}. Four chats at once and one multilingual reply, two runs each, medians.`, SWEPT = "against 131.2 and 60.7; runs of one set-up varied by 5%"

const LOANS = "Qwen4-35B, the model used before Flash-Next. Six switches and larger reading steps together, on the engine that brought them, against the engine before. One run."

const SEARCHES = `${IQ4}. 60 questions, each with its right passage fixed beforehand, 40 English and 20 multilingual about English documents, over 5,477 passages of four manuals and our own documents.`

export const MEASURED: Record<string, Measured> = {
  /* ---- speed ---- */
  "adapt-every": {
    result: "every 4 windows instead of 1 made no difference", date: "23 Dec", old: older, setup: SWEEP,
    more: `132.3 tokens/s with four and 61.5 with one, ${SWEPT}.`,
  },
  "adapt-swaps": {
    result: "12 or 32 instead of 96 made no difference", date: "23 Dec", old: older, setup: SWEEP,
    more: `12: 131.0 tokens/s with four and 61.0 with one, 32: 132.6 and 61.2, ${SWEPT}. With Qwen4-35B, 0 (nothing is swapped) wrote 74.7 tokens/s where swapping wrote 125.5 (14 Dec).`,
  },
  "peer-adapt-swaps": NOT_MEASURED,
  "fast-start": NOT_MEASURED,
  "expert-preload": NOT_MEASURED,
  "expert-preload-all": NOT_MEASURED,
  "adapt-decay": {
    result: "0.93 or 0.97 instead of 0.85 made no difference", date: "23 Dec", old: older, setup: SWEEP,
    more: `0.93: 129.4 tokens/s with four and 60.3 with one, 0.97: 131.4 and 61.1, ${SWEPT}.`,
  },
  "quality-mode": {
    result: "Performance writes about 8% faster with one chat and about 25 to 45% with four; about 97% of its first choices are those of the full model", date: "1 Jan",
    setup: "Flash-Next NVFP4-DQ8, against Quality on the same given text. One chat: 8 texts. Four chats: 2 rounds. Closeness: 8 texts of 200 tokens.",
    more: "One chat: good to 2 points, most in code, none to be seen in prose. Mean KL divergence 0.011, a second run of the full model 0.001; prose is the weakest at about 0.02.",
  },
  "decision-mode": {
    result: "Performance answers in 0.5 s instead of 1.2 s and chose the same in 24 of 24 easy questions", date: "2 Jan",
    setup: "Flash-Next NVFP4-DQ8. 24 questions made for the test, 8 of them one at a time (time: their median), 16 at once.",
    more: "530 against 1,247 ms; 16 at once were done after 3.1 against 6.6 s. The odds of an answer differed by 1.4 points on average and by 15 at most. Beside four chats 0.4 to 0.9 s against 0.9 to 1.7 s. Harder questions were not compared.",
  },
  "decision-alias": NOT_MEASURED,
  "light-expert-cpu": {
    result: "0.75 against 1: code 3% faster, prose 0.5% slower, four chats 2% faster", date: "22 Dec", old: older, setup: `${IQ3}. Medians of five.`,
    more: `Differences this small are within the noise. 0.5 (23 Dec): 130.0 tokens/s with four and 61.8 with one, ${SWEPT}.`,
  },
  "q2-score": {
    result: "0.4, 0.5, 0.6 and 0.7 wrote about equally fast", date: "26 Dec", setup: `${IQ4}, copies allowed for every token. Alone and four at once, all cases added up.`,
    more: `458.0, 459.6, 448.6 and 441.1 tokens/s. ${NOISE} How the value changes the answers was not compared.`,
  },
  "q2-cache-gib": {
    result: "24 GiB had a copy ready for 56% of the missing experts, 8 GiB for 38%", date: "26 Dec", setup: `${IQ4}, replies that may use copies.`,
    more: "With 24 GiB, copies for every token wrote 457.0 tokens/s against 422.3 without (all cases added up; other pairs of runs gave 4.7 and 10.6% more). Copies for drafts only: 436.2. 98.9% of the first choices were those of the full model. " +
      "Short prompts in performance mode were read in 10 to 18% less time. Changing the size under a running reply paused it for 50 ms at most, against 41 ms without a change.",
  },
  "cpu-node-share": {
    result: "0.5 writes 4 to 8% faster than 0.44 and reads equally fast", date: "25 Dec", setup: `${IQ4}, eight RAM modules. One start for each value, median of three rounds. Only the order of the cards has changed since.`,
    more: "0.5 against two runs of 0.44, in tokens/s: four chats 133.3 against 125.7 and 122.8, four others 115.8 against 107.4 and 107.6, one multilingual reply 61.2 against 58.4 and 58.7, thinking 82.1 against 76.9 and 78.4. " +
      "A read of 26,000 tokens: 1,830 against 1,825 and 1,832. 0.54 was no better than 0.5. Off was not compared on this set-up.",
  },
  "vram-reserve-mib": {
    result: "128 MiB crashed on a prompt in 4 of 4 starts, 256 and 384 ran", date: "8 Dec", old: older, setup: `${EARLY}, four conversations at a time.`,
    more: "384 left 2,818 expert places instead of 2,873 (2% fewer) and was not measurably slower. With a large adapter 384 ran out of memory too, 640 did not. Less than 640 was not tried since.",
  },

  /* ---- reading prompts ---- */
  "prompt-decode-share": {
    result: "15% read a long prompt at 1,163 tokens/s, 50% at 908", date: "8 Dec", old: older, setup: `${EARLY}. One reply beside a read of about 90,000 tokens, in slices of one step. One run each.`,
    more: "The longest pause of the reply was 10.3 s in both. In slices of two steps, as it is now, 15% read 1,423 tokens/s with a pause of 15.9 s.",
  },
  "prompt-alone-rows": {
    result: "with 3,000 a turn of four agents took 12.1 s instead of 14.8 s with it off", date: "25 Dec", old: older, setup: `${IQ4_SIX}. Replayed agent turns, 24 with four agents and 32 with eight; medians.`,
    more: "Four agents wrote 28.4 instead of 23.1 tokens/s; the longest pause was 2.4 instead of 3.0 s. Eight agents: 16.7 instead of 22.9 s a turn, but the slowest first word came after 54.5 instead of 36.2 s. " +
      "6,000: 11.2 s a turn with four agents and pauses up to 3.4 s. Turns vary by about 7% between runs.",
  },
  "prompt-joint-rows": {
    result: "short prompts were answered 1.3 to 3.3 times as fast, but two of 3,000 tokens waited 6% longer", date: "25 Dec", old: older, setup: `${IQ4_SIX}. Prompts that arrive together at a resting engine, against off.`,
    more: "In the replay of four and eight agents no prompt was ever read together, so it changed nothing there.",
  },
  "prompt-turn-ms": {
    result: "60 ms was no gain: 15.3 instead of 15.4 s a turn with four agents, 23.5 instead of 20.8 s with eight", date: "25 Dec", old: older, setup: `${IQ4_SIX}. Replayed agent turns, against off; medians.`,
    more: "Turns vary by about 7% between runs, so neither gain nor loss is proven. A short prompt itself was read 1.7 to 2.5 times as fast, with pauses of the replies up to 0.53 s.",
  },
  "prefill-link-cost": {
    result: "60 reads a prompt of 200 tokens in 0.8 s, off in 1.2 s", date: "23 Dec", old: older, setup: `${IQ3}. Against the release before, which had only the fixed share; median of four.`,
    more: "450 tokens 1.09 instead of 1.60 s, 1,200 tokens 1.72 instead of 2.22 s, 2,300 tokens 2.71 instead of 3.40 s, 15 agent turns 20.4 instead of 26.8 s. 40 and 80 were about as fast as 60. With IQ4_XS, 45 and 80 gained nothing over 60 (25 Dec).",
  },
  "prefill-cpu-share": {
    result: "0.4 to 1 made no steady difference, 0.2 was slower", date: "23 Dec", old: older, setup: `${IQ3}, with the cost above at 0.`,
    more: "Four prompts of 200 tokens took 6.2 s at 0.2 and 3.6 s at 0.6.",
  },
  "ple-io": {
    result: "in RAM was no faster than from the drive", date: "8 Dec", old: older, setup: `${EARLY}. One run each.`, more: "In RAM took 49 GiB more RAM. Differences in writing and reading were within the noise.",
  },
  "ple-row-cache": NOT_MEASURED,
  exp: {
    result: "six of these with larger reading steps: four replies wrote 219 instead of 189 tokens/s", date: "20 Dec", old: other, setup: LOANS,
    more: "219.3 against 188.7 tokens/s with four replies, 125.4 against 119.5 with one, and a read of 64,000 tokens at 4,313 against 3,477 tokens/s. The six: loan_async_any, defer_room, loan_takeover, own_headroom_alone_mib, stage_cells, split_min.",
  },

  /* ---- the switches of exp ---- */
  window_rows: {
    result: "12 instead of 8 made no difference", date: "8 Dec", old: older, setup: `${EARLY}. One run each.`,
    more: "One reply 77.5 against 76.1 tokens/s, four replies 136.9 in both. With Qwen4-35B, 32 wrote no faster and read a prompt of 238,000 tokens at 2,193 instead of 4,402 tokens/s.",
  },
  stage_cells: NOT_MEASURED,
  split_min: {
    result: "2,048 read a prompt of 10,000 tokens 43% faster than 4,096", date: "20 Dec", old: other, setup: `${QWEN4}. One run each.`,
    more: "2,599 against 1,816 tokens/s; 64,000 tokens 4,087 against 3,656; 4,000 tokens 1,653 against 1,668, no difference.",
  },
  own_headroom_alone_mib: NOT_MEASURED,
  beside_cap: {
    result: "2,432 instead of 1,216: replies beside a read wrote 72 instead of 60 tokens/s", date: "20 Dec", old: other, setup: `${QWEN4}. Three replies beside a read of 32,000 tokens. One run each.`,
    more: "The read took 14.5 instead of 18.4 s and the longest pause was 0.15 instead of 0.44 s. 3,648 gained nothing more.",
  },
  ovl_beside: {
    result: "off wrote more with four agents, 33.7 against 24.0 tokens/s, but paused replies for up to 8.2 s instead of 3.0 s", date: "25 Dec", old: older, setup: `${IQ4_SIX}. Replayed agent turns, off against 2, 24 turns each.`,
    more: "A turn took 13.6 s with it off and 15.4 s with 2 (medians).",
  },
  ovl_prio: {
    result: "on: replies beside a long read wrote 39 instead of 16 tokens/s", date: "20 Dec", old: other, setup: `${QWEN4}. Three replies beside a read of 64,000 tokens. One run each.`,
    more: "38.9 against 15.5 tokens/s; the read took 33.2 instead of 30.1 s, the longest pause stayed at about 4 s.",
  },
  loan_async_any: NOT_MEASURED,
  loan_takeover: NOT_MEASURED,
  defer_room: {
    result: "on its own it gained nothing", date: "19 Dec", old: other, setup: `${QWEN4}. One run each.`,
    more: "A prompt of 4,000 tokens was read at 1,833 against 1,869 tokens/s without it.",
  },
  park_pool_keep: {
    result: "the next message of a 30,000-token conversation began after 0.65 s instead of 0.85 s", date: "20 Dec", old: other, setup: `${QWEN4}, with 2 GiB of RAM made ready. Median of three.`,
    more: "With 90,000 tokens 1.08 against 1.10 s.",
  },
  dual_peer: {
    result: "one reply wrote 6.2% faster, four 4.7%", date: "21 Dec", old: other, setup: `${QWEN4}. Together with a start list of experts made for it, against two runs without.`,
    more: "A read of 16,000 tokens was 1.6% faster, one of 64,000 0.4% slower.",
  },
  slot_sparse: {
    result: "four replies wrote 116 instead of 107 and 108 tokens/s, one 92 instead of 86", date: "24 Dec", old: older, setup: `${IQ4_SIX}. One start with it, one before and one after without; medians of four rounds.`,
    more: "116.1 against 107.0 and 108.2 with four, 91.7 against 86.2 and 86.1 with one. With Qwen4-35B it gained about nothing.",
  },
  pd_alone: {
    result: "3,000: see Short prompts read alone", date: "25 Dec", old: older, setup: "The same measurement: this is the start value of that setting.",
  },

  /* ---- writing answers ---- */
  "mtp-max-t": {
    result: "3 instead of 2 wrote 0.5 to 8% faster, by kind of text", date: "6 Dec", old: other, setup: "Qwen4-35B, an earlier file of it. One to four replies, two runs against one.",
    more: "With Flash-Next only 5% of the steps held four or more guesses, and limits of 6 or 7 guesses for one reply were equal (8 Dec).",
  },
  "suffix-draft": {
    result: "off instead of 3 made no difference on prose", date: "8 Dec", old: older, setup: `${EARLY}. One run each.`,
    more: "One reply 78.5 against 80.25 tokens/s, four 134.1 against 141.9; four vary by 6 to 10% between runs. Code and quotes, where it should help, were not tried.",
  },
  "target-k-thinking-num": {
    result: "16 writes 23% slower than the model's own 10 while it thinks", date: "8 Dec", old: older, setup: `${EARLY}. Max effort against high effort on the same prompt, 16 layers. Two pairs of runs.`,
    more: "64.2 against 83.6 and 65.4 against 85.0 tokens/s. Whether the thinking gets better was not measured with this model.",
  },
  "target-k-last-layer-num": {
    result: "16 layers with 16 experts write 23% slower than normal thinking", date: "8 Dec", old: older, setup: `${EARLY}. Max effort against high effort on the same prompt. Two pairs of runs.`,
    more: "64.2 against 83.6 and 65.4 against 85.0 tokens/s. No other number of layers was compared.",
  },
  "loop-auto": NOT_MEASURED,
  "loop-from": NOT_MEASURED,
  "loop-guard-mode": NOT_MEASURED,
  "loop-seats": NOT_MEASURED,
  "loop-depth": {
    result: "2 passes write 27% slower than a plain reply, 3 passes 40% slower", date: "1 Jan", setup: "Flash-Next NVFP4-DQ8. One chat, 6 given texts of 250 to 300 tokens, each once with 1, 2 and 3 passes.",
    more: "68 and 56 against 94 tokens/s; over the texts -27 ± 3% and -40 ± 2%. Two new prompts of 5,150 tokens each: read at 729 and 523 against 1,421 tokens/s. An engine started for 3 passes holds 2,696 experts on the main card instead of 2,875; plain chats were not slower for it (+1 ± 1%). Quality was not measured here. On 9 Dec, with another model file, 50 of 50 tasks were right with 1 and with 2 passes, so a gain was not shown.",
  },
  drafter: {
    result: "the block drafter wrote 35 to 45% slower than the draft layer", date: "19 Oct", old: older, setup: "Flash-Next on the engine used before this one. Three prompts, 256 tokens each.",
    more: "On code 38 to 48 tokens/s with 7 guesses against 62 to 67. Shorter blocks came closer and stayed slower.",
  },
  spec: {
    result: "5 instead of 8 was no faster", date: "8 Dec", old: older, setup: `${EARLY}. One run each.`,
    more: "With Qwen4-35B, guessing off wrote 103.0 tokens/s where 8 wrote 128.7 (17 Dec).",
  },
  "mtp-window": {
    result: "4,096 instead of 8,192 made no difference", date: "14 Nov", old: older, setup: "Flash-Next on the engine of November. Two conversations, 65,536 and 8,192 tokens long. One run each.",
    more: "61.7 against 61.4 tokens/s, with exactly the same answers.",
  },
  grammar: NOT_MEASURED,
  "decision-batch": {
    result: "with eight at once, 23.5 decisions a second instead of 8.4 one by one", date: "8 Dec", old: other, setup: "Qwen4-35B, an earlier file of it, at 16 against the engine before. The two runs were hours apart.",
    more: "One at a time 10.4 against 8.0 a second. For Flash-Next, 16 take 84 MiB of graphics memory while they are read (the engine's log of 2 Jan).",
  },
  "decision-cap": NOT_MEASURED,

  /* ---- conversations and memory ---- */
  "conversation-cache-mib": {
    result: "13,800 tokens that were in the cache: first word after 0.75 s, read anew 16.4 s", date: "25 Dec", old: older, setup: `${IQ4_SIX}. One run each. It shows what the cache saves; no two sizes were compared.`,
  },
  "conversation-cache-slots": NOT_MEASURED,
  "conversation-cache-disk-mib": {
    result: "after a restart an app's next chat began after 1.0 s from the disk, read anew 6.3 s", date: "23 Dec", old: older, setup: `${IQ3}. 4,954 tokens, 4,855 of them stored. One run each. It shows what the disk saves; no two sizes were compared.`,
  },
  "conversation-cache-idle-hours": NOT_MEASURED,
  "conversation-cache-prompt-days": NOT_MEASURED,
  "conversation-cache-disk-queue-mib": NOT_MEASURED,
  "conversation-idle-seconds": NOT_MEASURED,
  "max-running": {
    result: "1, 4 and 6 chats at once wrote 53, 93 and 99 tokens/s in all", date: "25 Dec", old: older, setup: `${IQ4_SIX}, set to 6. Replies of 350 tokens without thinking, reading included. One run each.`,
    more: "It shows how the places share the engine. What more places cost when they are empty was not compared.",
  },
  "max-context": NOT_MEASURED,
  "rope-scaling": {
    result: "None found 36 of 36 hidden codes in long texts, YaRN 33 of 36", date: "9 Dec", old: older, setup: `${EARLY}. Texts of 300,000, 400,000 and 500,000 tokens, YaRN at twice the length.`,
    more: "Questions that need several places in the text: no proven difference (50 for each length). On short texts YaRN moved the answers about three times as much as a repeated run does.",
  },
  kv: {
    result: "INT8 wrote 86 tokens/s, FP16 76", date: "9 Nov", old: older, setup: "Flash-Next IQ4_XS on the engine of November, one conversation at a time. Median of three replies of 400 tokens.",
    more: "86.3 against 76.0. A prompt of 51,000 tokens was read in 23.2 instead of 28.7 s, one of 2,800 in 8.5 instead of 8.6 s. The engine's makers found no loss of quality on other cards (KL divergence +0.0000, from -0.0010 to +0.0010).",
  },
  "kv-resident": {
    result: "24,576 read a prompt of 8,000 tokens at 764 tokens/s, 20,480 at 916 and 936", date: "8 Dec", old: older, setup: `${EARLY}. One run, against two.`,
    more: "It also left 3% fewer expert places. Writing was equal within the noise.",
  },
  "kv-pool-cells": NOT_MEASURED,
  "prompt-cache": {
    result: "after an edit in a 56,000-token conversation, 6 read on after 1.3 s, 0 after 9.2 s", date: "6 Dec", old: other, setup: "Qwen4-35B, an earlier file of it. One run each.",
    more: "6 read 4,007 tokens again, 0 all 56,407. In this engine's log the points take 150 MiB each, 4.0 GiB in all (26 Dec).",
  },
  "conversation-cache-prefault-mib": {
    result: "2 GiB: the next message of a 90,000-token conversation began after 1.1 s instead of 1.7 s", date: "20 Dec", old: other, setup: `${QWEN4}. Against off, median of three.`,
    more: "With 30,000 tokens 0.85 against 0.87 s. 4 GiB was slower than 2 GiB in every short test.",
  },

  /* ---- adapters ---- */
  "lora-idle-s": NOT_MEASURED,
  "lora-lazy": {
    result: "an adapter of 22 MiB loaded in 8 ms, one of 244 MiB in 88 ms", date: "20 Dec", old: other, setup: `${QWEN4}. One load each. It shows the wait at the first use; it was not compared with loading all at the start.`,
  },
  "lora-arena-mib": {
    result: "480 and 240 MiB ran out of memory, 256 and 112 ran", date: "21 Dec", old: other, setup: `${QWEN4}, with looped replies. One start each.`,
    more: "The value set now was not compared with another.",
  },
  "lora-r-cap": NOT_MEASURED,

  /* ---- notes ---- */
  "notes-dream-start": NOT_MEASURED,
  "notes-dream-end": NOT_MEASURED,
  "notes-dream-idle-min": NOT_MEASURED,
  "embed-batch": NOT_MEASURED,
  "embed-cap": NOT_MEASURED,

  /* ---- knowledge ---- */
  "knowledge-candidates": {
    result: "10 instead of 5 put the right passage first in 37 of 60 searches instead of 26, for 2.0 s more a search", date: "26 Dec",
    setup: `${SEARCHES} 5 passages given; with 5 compared nothing is put in order again. Times are medians.`,
    more: "The right passage was among the 5 given in 41 searches with 5 compared, in 43 with 10 and in 46 with 20. 20 put it first as often as 10 and took 2.9 s. More than 20 was not run. 20 multilingual questions searched as they were asked: among the 5 given 10 times with 10 compared, 3 times with 5.",
  },
  "knowledge-passages": {
    result: "5 held the right passage in 43 of 60 searches, 3 in 41 and 1 in 37; more than 5 found no more", date: "26 Dec",
    setup: `${SEARCHES} 10 passages compared.`,
    more: "2 held it in 40, 7 and 10 in 43. Five passages are about 4,000 characters (median), at most 5,400 here.",
  },

  /* ---- model and cards ---- */
  gpu: {
    result: "which of the two cards comes first made no difference", date: "26 Dec", setup: `${IQ4}. Alone and four at once, all cases added up, two pairs of runs.`,
    more: `418.6 against 429.6 tokens/s, and with 2-bit copies 463.1 against 449.9. ${NOISE} One card alone was not compared.`,
  },
  "gpu-mode": {
    result: "divided layers wrote 2, 14 and 5% faster with 1, 2 and 4 replies", date: "17 Dec", old: other, setup: `${QWEN4}. Against the second card helping, without the memory that conversations share.`,
    more: "With that memory in INT8, as it is set here, the layers cannot be divided.",
  },
  vision: NOT_MEASURED,
}
