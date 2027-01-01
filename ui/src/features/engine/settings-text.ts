/**
 * Every engine setting in words, in the order the page shows them. A new field of the server gets its entry here:
 * `__tests__/settings-text.test.ts` fails without one. Say only what the code or docs/configuration say.
 * Figures that somebody measured are not said here but in `settings-measured.ts`, once.
 */
import type { SettingValue } from "@/api/types"
import { MEASURED, type Measured } from "./settings-measured"

export type GroupId = "speed" | "reading" | "writing" | "loop" | "loopguard" | "conversations" | "adapters" | "notes" | "knowledge" | "guard" | "helper" | "access" | "cards"

export interface SettingText {
  group: GroupId
  label: string
  /** What it does, in one line that is always visible. */
  line: string
  more?: string
  less?: string
  /** The values of a list or switch: [name, what it means]. */
  choices?: Record<string, [string, string]>
  /** VRAM, RAM, speed, quality. */
  cost: string
  /** When one would change it. */
  when: string
  /** Fixed at start: what the engine takes when the config does not say. */
  own?: string
  /** For the start words, which the server lists without one. */
  unit?: string
  read?(value: string): string
  /** What 0 means, when it is not a small amount. */
  zero?: string
  /** Hours of the day: 1.5 is 01:30. */
  clock?: boolean
  /** A list of switches in one flag. */
  switches?: Record<string, { label: string; line: string; own: string; unit?: string; measured?: Measured }>
  /** Put in below, from `settings-measured.ts`. */
  measured?: Measured
}

const ONOFF = (on: string, off: string): SettingText["choices"] => ({ true: ["On", on], on: ["On", on], false: ["Off", off], off: ["Off", off] })
const perCard = (unit: string) => (v: string) => v.split(",").map((x, i) => `${x}${unit} on card ${i}`).join(", ")

const WORDS: Record<string, SettingText> = {
  /* ---- speed ---- */
  "adapt-every": {
    group: "speed", label: "Windows between expert swaps", line: "How often the most used experts move onto the graphics cards, counted in decode windows.",
    more: "Fewer, later rounds: less traffic to the cards, but after a change of topic the engine stays slower for longer.",
    less: "The cards follow the conversation sooner and more is copied over PCIe.",
    cost: "PCIe and RAM bandwidth. No memory, and no effect on the answers' quality.", when: "Raise it when copying takes time from writing; at 1 every window is followed.",
  },
  "adapt-swaps": {
    group: "speed", label: "Experts swapped a round", line: "The most experts one round moves to the first card.",
    more: "The cards catch up faster after a change of topic; each round moves more.", less: "Each round is lighter and the cards follow more slowly.",
    cost: "PCIe and RAM bandwidth. In RAM the copy keeps four free places for each expert of a round.", when: "Lower it when swap rounds slow the writing down, raise it when new topics stay slow for long.",
  },
  "peer-adapt-swaps": {
    group: "speed", label: "Experts swapped a round, second card", line: "The same for the second card: -1 follows the first card's count, 0 keeps the experts it has.",
    more: "The second card follows the conversation faster.", less: "Less traffic to the second card. At 0 its experts stay as they are.",
    choices: { "-1": ["As the first card", "The first card's count (-1)."] },
    cost: "Bandwidth of the second card's PCIe link and of the RAM.", when: "When the two cards sit on links of different speed.", zero: "0 (keeps its experts)",
  },
  "adapt-decay": {
    group: "speed", label: "Routing memory", line: "How much of the past use counts when the engine picks the experts to keep on the cards.",
    more: "A steadier set that fits the long run.", less: "Follows a change of topic sooner and forgets the usual work sooner.",
    cost: "No memory. Only how often the needed expert is already on a card.", when: "Lower it for work that jumps between topics, raise it for one kind of work all day.",
  },
  "quality-mode": {
    group: "speed", label: "Quality mode", line: "How a reply is written when neither the request nor its alias names a mode.",
    choices: {
      "0": ["Quality", "Every expert the model picks is computed. This is how the engine has always answered."],
      "2": ["Performance", "Experts that weigh little in a word are left out, sooner where no graphics card holds them, so the reply waits less for the CPU. The prompt, max thinking, tool calls and JSON answers stay in full quality."],
    },
    cost: "No memory. Performance is faster and changes the answers.",
    when: "Leave it on Quality and choose Performance for one alias or one request where speed matters more. A reply keeps the mode it began with.",
  },
  "decision-mode": {
    group: "speed", label: "Mode of quick decisions", line: "How a one-word decision is made when its request names no mode.",
    choices: {
      "0": ["Quality", "Every expert the model picks is computed. Those that are on no graphics card are copied there first."],
      "2": ["Performance", "Between two experts of nearly the same weight the one on a graphics card is taken, and one that is on none is left out where it weighs next to nothing. What is on the cards changes, so the odds may be a little different later."],
    },
    cost: "No memory. Performance is faster and moves the odds a little.",
    when: "Performance suits sorting, filtering and routing. Choose Quality where the odds themselves count. A request can ask for either one. It holds for every alias that decides; an alias's own mode is not asked.",
  },
  "decision-alias": {
    group: "speed", label: "Who makes quick decisions", line: "The alias that makes one-word decisions when a request names none. The checks of web pages and of the agent's changes, and thinking on Auto, have a choice of their own under Helper model and jobs.",
    choices: {
      "built-in": ["Built in", "The one in the server's config, with its calibration if it has one."],
      "an alias": ["An alias", "Decides with its adapters and its expert list. Its instructions, notes, tools, own mode and automatic expert count (auto-384) are left out, and its chances are not calibrated."],
    },
    cost: "No memory. An alias with an expert list or knowledge packs answers its questions one after another, so many questions at once take longer.",
    when: "After training an alias for decisions. Its chances may lie elsewhere than the built-in one's: try it on known cases first.",
  },
  "light-expert-cpu": {
    group: "speed", label: "Cheap experts on the CPU", line: "Leaves experts that are cheap for the CPU to it, so that the cards hold more of the costly ones.",
    more: "Towards 1 this preference gets weaker; at 1 every expert is judged by use alone.",
    less: "The CPU computes more of the cheap layers' experts and the cards hold more of the others. The hottest experts stay on a card either way.",
    cost: "CPU time against room on the cards. No extra memory. While the engine runs only its expert swaps follow it; the places of each layer are dealt out at the start.", when: "After a change of the model file or the CPU: try a few values and compare the writing speed.", zero: "Off",
  },
  "q2-score": {
    group: "speed", label: "When a 2-bit copy may serve a miss", line: "For aliases and requests that use 2-bit copies: how much of a token's weight its better experts must hold before the rest may come from a copy.",
    more: "Fewer experts come from the copies. Closer to the full model, and slower.", less: "More experts come from the copies. Faster, and further from the full model.",
    cost: "No memory. It trades speed against exactness.", when: "Raise it when answers with 2-bit copies get worse, lower it when speed matters more.",
  },
  "q2-cache-gib": {
    group: "speed", label: "Memory for 2-bit copies", line: "RAM that holds thin 2-bit copies of experts, for aliases and requests that may use them.",
    more: "More experts have a copy ready. The new places fill up while the engine runs.", less: "More RAM stays free, and fewer experts have a copy.",
    cost: "This much RAM. One copy of an expert of Flash-Next is about 1.3 MiB.", when: "Lower it when the machine needs the RAM for something else.",
    own: "8 GiB", unit: "GiB", zero: "0 (no copies)",
  },
  "expert-preload": {
    group: "speed", label: "Fetch an automatic list ahead", line: "When a reply uses an automatic list of experts, the ones it will likely need move to the cards as it begins.",
    more: "More weight on what is expected against what was used lately.", less: "The cards follow what is used, a little later.",
    cost: "PCIe traffic at the start of a reply. Only while one reply runs.", when: "Set it to 0 to compare the writing speed without it.", unit: "tokens", zero: "Off",
  },
  "expert-preload-all": {
    group: "speed", label: "Fetch experts ahead without a list", line: "The same for replies that may use every expert. The answers stay the same.",
    more: "More weight on what is expected against what was used lately.", less: "The cards follow what is used, a little later.",
    cost: "PCIe traffic at the start of a reply. Only while one reply runs.", when: "Try it when single replies change topic often, and compare the writing speed.", unit: "tokens", zero: "Off",
  },
  "fast-start": {
    group: "speed", label: "Fast restart", line: "Keeps the experts in RAM when the engine stops, so the next start does not read them from the SSD again.",
    choices: {
      "1": ["On", "The next start checks the copy in RAM and uses it."],
      "0": ["Off", "The RAM is given back when the engine stops, and the next start reads the model file."],
    },
    cost: "While the engine is stopped its experts still hold their RAM, 57 GiB for Flash-Next. No extra RAM while it runs.",
    when: "Turn it off before a long stop, when something else needs the RAM. It counts at the next stop.",
  },
  "cpu-node-share": {
    group: "speed", label: "First processor's share of the experts", line: "On a machine with two processors, the part of every expert that lies in the first one's memory and is computed there.",
    more: "More work and memory for the first processor.", less: "More for the second one.",
    cost: "No extra RAM; each side needs room for its part. The answers are the same bytes.", when: "Set it to the first processor's part of the combined memory speed of both: 0.5 when they are equal.",
    own: "Off", zero: "Off",
  },
  "vram-reserve-mib": {
    group: "speed", label: "Free memory kept on the first card", line: "Graphics memory left free for what a request needs. The experts take all the rest.",
    more: "Safer against running out of memory, with fewer experts on the card, so slower.", less: "More experts on the card. Too little, and a request may find no room for its buffers.",
    cost: "About 2.5 MiB of it is one expert of this model.", when: "Raise it when the log reports failed allocations or another program needs the card.",
    own: "each model's own (700 MiB for Flash-Next)", unit: "MiB",
  },

  /* ---- reading prompts ---- */
  "prompt-decode-share": {
    group: "reading", label: "Replies' share during a prompt read", line: "How much time running replies get while a long prompt is read.",
    more: "Running replies keep flowing; the new prompt is ready later.", less: "The prompt is read faster; other replies slow down until it is done.",
    cost: "Only how the time is shared. No memory.", when: "Raise it when replies stall while somebody sends a long text.",
  },
  "prompt-alone-rows": {
    group: "reading", label: "Short prompts read alone", line: "A prompt with at most this many new tokens is read at full speed while running replies wait a moment.",
    more: "Longer prompts are read this way too, and running replies pause for longer.", less: "Fewer prompts pause the replies, and short prompts take longer to read.",
    cost: "A short pause of the other replies.", when: "Lower it when replies must never pause.", zero: "Off",
  },
  "prompt-joint-rows": {
    group: "reading", label: "Prompts read together", line: "Prompts that wait at the same moment are read in one go, up to this many new tokens together.",
    more: "Longer prompts can share a read.", less: "Fewer prompts share a read.",
    cost: "No memory. The shorter of the prompts may wait for the longer one.", when: "When many short questions reach a resting engine at once.", zero: "Off",
  },
  "prompt-turn-ms": {
    group: "reading", label: "Turns of a short prompt with replies", line: "How long a short prompt reads before the running replies write one step.",
    more: "The prompt is ready sooner and the replies slow down more.", less: "The replies slow down less and the prompt takes longer.",
    cost: "Speed of the running replies.", when: "Leave it off, except to try it out.", zero: "Off",
  },
  "prefill-link-cost": {
    group: "reading", label: "Cost of streaming a prompt expert", line: "Balances the CPU and the cards' links for a short prompt: how costly it is to send one expert to a card.",
    more: "Sending counts as slower, so the CPU computes more of the missing experts.", less: "More of them are sent to the cards. 0 uses the fixed CPU share below instead.",
    cost: "Speed of short prompts only. Long prompts stream every expert and do not use it.", when: "After a change of the CPU, the PCIe slots or the model file.", zero: "Off (fixed share)",
  },
  "prefill-cpu-share": {
    group: "reading", label: "CPU share of prompt experts", line: "The fixed part of a short prompt's missing experts that the CPU computes. Used only while the cost above is 0.",
    more: "More for the CPU, less over PCIe.", less: "More for the cards. 0 leaves all of it to them.",
    cost: "Speed of short prompts only.", when: "Only with the cost above at 0.", zero: "0 (cards only)",
  },
  "ple-io": {
    group: "reading", label: "Word table (PLE)", line: "Where the model's large table of word pieces is read from while text goes through it.",
    choices: { direct: ["From the drive", "Rows are read from the SSD when needed; the table takes no RAM of its own."], ram: ["In RAM", "The whole table is locked in RAM at the start and its rows are read faster."] },
    cost: "RAM for the whole table against reads from the SSD.", when: "Use RAM when the model lies on a slow or spinning disk and there is room for the table.", own: "from the drive",
  },
  "ple-row-cache": {
    group: "reading", label: "Word table rows kept in RAM", line: "Rows of that table which stay in RAM after they were read from the drive.",
    more: "Fewer reads from the drive for text like the one before.", less: "Less RAM and more reads. 0 keeps none.",
    cost: "At this model's 170 bytes a row, 7,864,320 rows are about 1.25 GiB of RAM. It fills as rows are used.", when: "Raise it when the drive is slow or busy; lower it when RAM is short.", own: "1,048,576 rows", unit: "rows", zero: "Off",
  },
  exp: {
    group: "reading", label: "Extra switches", line: "Newer behaviour that is switched on one by one. Most of it lets a long prompt be read without stopping the replies beside it.",
    cost: "Each switch says its own.", when: "Only together with a new engine build.", own: "all off",
    choices: {},
    switches: {
      window_rows: { label: "Rows in a shared window", line: "Upper limit for the tokens of all replies in one decode window. Its buffers leave more room for reading prompts.", own: "no limit of its own" },
      stage_cells: { label: "Step of the reading buffers", line: "Reading buffers are sized to the prompt's end, rounded up to this many tokens, so short conversations borrow less from the experts.", own: "sized for the whole context", unit: "tokens" },
      split_min: { label: "Smallest piece read by both cards", line: "Prompt pieces from this size on are read by both cards together, smaller ones by the first card alone.", own: "4,096 tokens", unit: "tokens" },
      own_headroom_alone_mib: { label: "Memory left free by a lone read", line: "Free graphics memory, on top of the reserve, that a read with no reply beside it leaves when it uses buffers of its own.", own: "1 GiB", unit: "MiB" },
      beside_cap: { label: "Expert places a shared read may borrow", line: "The most expert places a prompt read may borrow while replies run. More reads faster and leaves the replies fewer experts meanwhile.", own: "1,216", unit: "places" },
      ovl_beside: { label: "Read beside running replies", line: "Reads a prompt at the same time as replies are written. 1: only with buffers of its own; 2: also when it borrows expert places.", own: "off" },
      ovl_prio: { label: "Replies go first on the card", line: "Gives the replies' work the highest priority on the graphics card over a prompt read beside it.", own: "off" },
      loan_async_any: { label: "Experts return in the background", line: "After a read, the experts whose places it borrowed are copied back between windows, also with several conversations and a second card.", own: "off" },
      loan_takeover: { label: "A new read takes over a return", line: "A read that comes while experts are still being copied back uses their places at once instead of waiting.", own: "off" },
      defer_room: { label: "No refill just before a read", line: "The expert cache does not grow back right before a read that would borrow the same places again.", own: "off" },
      park_pool_keep: { label: "Keep the buffers for leaving conversations", line: "Keeps the prepared RAM buffers for conversations that leave the card, as long as there is RAM to spare. Moving one out is then faster.", own: "off" },
      dual_peer: { label: "Shared experts run on the second card", line: "While writing, an expert that both cards hold is computed by the second card. The first card keeps its copy for reading prompts.", own: "off" },
      slot_sparse: { label: "Conversations take only the room they need", line: "A running conversation takes graphics memory as it grows, not for its full length at once. The rest holds experts.", own: "off" },
      pd_alone: { label: "Short prompts read alone, at the start", line: "The value the setting of that name has when the engine starts.", own: "off", unit: "tokens" },
    },
  },

  /* ---- writing answers ---- */
  "mtp-max-t": {
    group: "writing", label: "Draft window", line: "The most tokens one step holds: the guesses and the one the model adds itself.",
    more: "Faster on text that is easy to guess, such as code; more wasted work when the guesses are wrong.", less: "Steadier speed on text that is hard to guess.",
    cost: "Speed only: every guess is checked by the full model.", when: "Lower it when the Drafting panel on Control shows that few guesses are kept.",
  },
  "suffix-draft": {
    group: "writing", label: "Copy drafting: shortest match", line: "Text that repeats is guessed from its earlier copy once this many tokens match.",
    more: "Guesses less often and is right more often.", less: "Guesses more often with more misses. 0 turns it off.",
    cost: "RAM for an index by context size: 64 MiB for each conversation at 262,144 tokens.", when: "Lower it for editing code or long quotes.", zero: "Off",
  },
  "target-k-thinking-num": {
    group: "writing", label: "Max thinking experts", line: "How many experts each token asks in the last layers while the model thinks at max effort.",
    more: "Each token hears more experts, and thinking is slower.", less: "0 uses the model's own count, which is faster.",
    cost: "Speed while thinking at max effort. Other requests are not touched.", when: "Set 0 when max thinking is too slow for you.", zero: "The model's own",
  },
  "target-k-last-layer-num": {
    group: "writing", label: "Layers with max thinking experts", line: "How many of the last layers ask the larger number of experts at max effort.",
    more: "More layers with the wider choice, slower thinking.", less: "Faster, closer to normal thinking.",
    cost: "Speed while thinking at max effort.", when: "Together with the setting above, when max thinking is measured again.", own: "10 layers", unit: "layers",
  },
  /* ---- the loop ---- */
  "loop-auto": {
    group: "loop", label: "Loop by itself", line: "Any name loops when a message is thought about at least this hard, so hard work gets the extra passes and the rest stays fast.",
    choices: {
      "0": ["Never", "Only names with :looped loop."],
      "2": ["From high", "Messages at high, xhigh or max effort."],
      "3": ["From xhigh", "Messages at xhigh or max effort."],
      "4": ["Max only", "Messages at max effort."],
    },
    cost: "Speed of those replies. A looped reply keeps a conversation of its own: when a chat goes from plain to looped or back, the part that the other form has not read yet is read first.",
    when: "Together with a thinking level that is picked for each message. While all places for looped replies are taken, a reply runs plain instead of waiting. An alias whose looped form is turned off never loops by itself.",
  },
  "loop-from": {
    group: "loop", label: "Names with :looped loop", line: "How hard a message under a name with :looped has to be thought about before it loops.",
    choices: {
      "0": ["Always", "Replies without thinking loop too. The loop file was made for thinking."],
      "1": ["When thinking", "Every reply that thinks, at any effort."],
      "2": ["From high", "Below high effort the reply runs plain."],
      "3": ["From xhigh", "Below xhigh effort the reply runs plain."],
      "4": ["Max only", "Below max effort the reply runs plain."],
    },
    cost: "Speed of the replies that loop. A chat that changes between plain and looped reads the part it missed.", when: "When easy messages under a looped name should be answered faster.",
  },
  "loop-guard-mode": {
    group: "loopguard", label: "Loop guard mode", line: "What happens when a reply says the same again and again.",
    choices: {
      "full": ["Full", "Closes thinking that repeats itself, so that the answer begins, and ends an answer that repeats itself for 2,048 tokens. A tool call that repeats itself is dropped and written again."],
      "observe": ["Watch only", "Writes each repeat to the log and leaves the reply alone."],
      "off": ["Off", "Watches nothing: a reply that repeats itself runs to its token limit."],
    },
    cost: "No memory. Only replies that repeat themselves change.",
    when: "Lower it when repeats are wanted, as in long tables or test data. An alias or a request can lower it for itself, never raise it. A reply keeps the mode it began with. In code blocks and tool calls only exact repeats count. JSON answers are left alone in every mode.",
  },
  "loop-depth": {
    group: "loop", label: "Passes of a looped reply", line: "How often the middle layers run for each token of a looped reply, for aliases that name no number of their own.",
    choices: {
      "1": ["1 (off)", "Nothing loops, and the loop's graphics memory goes back to the experts."],
      "2": ["2 passes", "What the loop file of Flash-Next was trained with."],
      "3": ["3 passes", "Slower again, with more graphics memory for each looped conversation."],
    },
    cost: "Speed of looped replies, and graphics memory for each conversation that can loop. Other replies are not touched.", when: "To give the loop's memory back, or to try another number of passes. A number the running engine can do counts at once; a greater one, or 1, from its next start.", own: "2 with the loop file of Flash-Next",
  },
  "loop-seats": {
    group: "loop", label: "Looped replies at once", line: "How many conversations can loop at the same time. One more under a :looped name waits for a place.",
    choices: {
      "0": ["The engine's choice", "One with the loop file of Flash-Next."], "1": ["1", "One at a time."], "2": ["2", "Two at once."],
      "3": ["3", "Three at once."], "4": ["4", "The most the engine takes."],
    },
    cost: "Graphics memory: about 250 MiB for each place with Flash-Next at two passes, which the experts on the cards give up.", when: "When looped replies wait for each other. It counts from the engine's next start.", own: "1 with the loop file of Flash-Next",
  },
  drafter: {
    group: "writing", label: "Drafting method", line: "What makes the guesses that the model then checks.",
    choices: {
      mtp: ["Built-in draft layer", "The model's own extra layer (MTP) guesses one token after the other."],
      dflash2: ["Block drafter", "A small second network (DFlash 2) guesses a block at once."],
      dmtp: ["Both", "The draft layer guesses the first token and the block drafter the rest."],
    },
    cost: "Speed and some graphics memory. The answers are checked either way.", when: "Only with a model file that carries more than one of them.", own: "the best one the model file has",
  },
  spec: {
    group: "writing", label: "Largest draft window", line: "The most tokens one step may hold, for every way of guessing. The live draft window cannot go above it.",
    more: "Room for longer guesses.", less: "Smaller buffers. 0 or 1 turns guessing off.",
    cost: "Graphics memory for the windows' buffers.", when: "When the draft window above should go higher than it can.", own: "8 with a built-in draft layer", unit: "tokens", zero: "Off",
  },
  "mtp-window": {
    group: "writing", label: "What the draft layer looks back on", line: "The draft layer reads only this many of the last tokens when it guesses.",
    more: "It sees more of the conversation and does more work for each guess.", less: "Lighter guesses that know less of the text before. 0 means all of it.",
    cost: "Speed only: the full model still reads everything.", when: "When guesses get worse in long conversations.", own: "32,768 tokens", unit: "tokens", zero: "Everything",
  },
  grammar: {
    group: "writing", label: "Exact tool calls and JSON", line: "Holds tool calls and JSON answers to the form the program asked for while they are written.",
    choices: ONOFF("Tool calls and JSON schemas are enforced inside the engine.", "The form is not enforced, and requests that ask for a JSON format may be refused."),
    cost: "Some work for each token of such an answer.", when: "Only to compare answers without it.", own: "on",
  },
  "decision-batch": {
    group: "writing", label: "Quick decisions read together", line: "One-word decisions (a pick among given labels) that are read in one pass, without taking a conversation's place.",
    more: "More of them at a time.", less: "They wait for each other. 0 reads them like other requests.",
    cost: "Graphics memory for each of them, only while they are read.", when: "It follows the decision limit in the server's config.", own: "Off", zero: "Off",
  },
  "decision-cap": {
    group: "writing", label: "Longest question read together", line: "The most tokens a quick decision may have to be read in one pass with others. A longer one is read by itself.",
    more: "Longer questions share a pass.", less: "Less graphics memory while decisions are read.",
    cost: "Graphics memory, only while decisions are read.", when: "When many questions come at once and most of them are longer than this. The engine takes 64 to 2,048.", own: "256 tokens", unit: "tokens",
  },

  /* ---- conversations and memory ---- */
  "conversation-cache-mib": {
    group: "conversations", label: "Conversation cache in RAM", line: "RAM for conversations that left the card, so that their next message is not read from the start again.",
    more: "More and longer conversations come back at once.", less: "Frees RAM at once; the conversations unused for the longest leave it.",
    cost: "RAM, up to this amount. A guard stops it before the machine runs full.", when: "Raise it when long conversations are often read again; lower it when other programs need the RAM.",
  },
  "conversation-cache-slots": {
    group: "conversations", label: "Conversations kept in RAM", line: "The most conversations that cache holds. The one unused for the longest leaves first.",
    more: "More conversations return quickly, as far as the RAM above reaches.", less: "Fewer, so each may be longer.",
    cost: "RAM, within the limit above. What an idle slot keeps for itself is not counted.", when: "When many agents or people take turns.",
  },
  "conversation-cache-disk-mib": {
    group: "conversations", label: "Conversation cache on disk", line: "Disk space for stored conversations. They outlive a restart.",
    more: "Older conversations can still come back without being read again.", less: "Deletes the files unused for the longest at once.",
    cost: "Disk space, and writes to the drive.", when: "Raise it when people come back to long conversations after days.",
  },
  "conversation-cache-idle-hours": {
    group: "conversations", label: "Delete unused conversations after", line: "A stored conversation nobody continued for this long is deleted, in RAM and on disk.",
    more: "Older conversations still come back without being read again.", less: "The cache stays small.",
    cost: "The next message of a deleted conversation reads all of it again. The chat itself is not lost.", when: "Raise it when you often return to long conversations after a day or more.", zero: "Never",
  },
  "conversation-cache-prompt-days": {
    group: "conversations", label: "Keep unused system prompts for", line: "The system prompts and tools that new chats begin with are read ahead and stored. This counts from their last use.",
    more: "An app you open now and then still answers its first message quickly.", less: "Their disk space is free sooner.",
    cost: "Disk space. They are the last to go when the cache is full.", when: "Raise it for apps you use less than once a week.", zero: "Never delete",
  },
  "conversation-cache-disk-queue-mib": {
    group: "conversations", label: "RAM for disk writes", line: "RAM that conversations may hold while they wait to be written to the disk.",
    more: "Several can leave at the same time and all are stored.", less: "When several leave together, some are not written.",
    cost: "RAM, only while writing.", when: "When the drive is slow and conversations go missing from the disk cache.",
  },
  "conversation-idle-seconds": {
    group: "conversations", label: "Idle conversation expiry", line: "A conversation without a new message for this long gives its graphics memory back.",
    more: "It stays ready on the card for longer.", less: "Memory is free for others and for experts sooner. It comes back from the cache at its next message.",
    cost: "Graphics memory while it stays, a short wait when it returns.", when: "Set it when many conversations are left open.", zero: "Never",
  },
  "max-running": {
    group: "conversations", label: "Conversations at the same time", line: "How many requests are answered side by side. Others wait in line.",
    more: "Fewer requests wait; each one is slower while all run.", less: "Each one is faster and more experts fit on the cards.",
    cost: "Graphics memory for each place, reserved at the start.", when: "When requests often wait, or when only one person uses the engine.", own: "1",
  },
  "max-context": {
    group: "conversations", label: "Longest conversation", line: "The most tokens one conversation can hold. Every place reaches all of it.",
    more: "Longer texts and histories fit.", less: "Less memory is needed.",
    cost: "Memory as a conversation grows. What is not kept on the card lies in RAM.", when: "When a request is refused for being too long.", own: "8,192 tokens", unit: "tokens",
  },
  "rope-scaling": {
    group: "conversations", label: "Stretching past the trained length", line: "Changes how positions are counted so that a conversation can be longer than the model was trained for.",
    choices: { none: ["None", "Positions as in training."], linear: ["Linear", "All positions are squeezed evenly."], yarn: ["YaRN", "A mixed squeeze made for long texts."] },
    cost: "Quality: it changes every position, so short prompts are touched as well.", when: "Only to go past the model's trained length.", own: "the model's, else none",
  },
  kv: {
    group: "conversations", label: "Precision of conversation memory", line: "The number format in which a conversation is kept while it runs.",
    choices: {
      fp16: ["FP16", "Full precision, twice the memory of INT8."], int8: ["INT8", "Half the memory of FP16."], nvfp4: ["NVFP4", "About a quarter of the memory of FP16."],
      k8v5: ["K8V5", "Between INT8 and K8V4. Experimental."], k8v4: ["K8V4", "Smaller than K8V5. Conversations take turns on the card with it."],
    },
    cost: "Memory for each token against precision.", when: "When long conversations do not fit, or to compare quality.", own: "FP16",
  },
  "kv-resident": {
    group: "conversations", label: "Conversation kept on the card", line: "How many tokens of each conversation stay in graphics memory. The rest is read from RAM.",
    more: "Less traffic to RAM in long conversations, less room for experts.", less: "More room for experts. This model needs at least 20,480.",
    cost: "Graphics memory for each conversation. The answers are the same.", when: "When long conversations are slow and there is graphics memory to spare.", own: "all of it", unit: "tokens", zero: "All of it",
  },
  "kv-pool-cells": {
    group: "conversations", label: "Room for all conversations together", line: "The tokens all running conversations share in RAM.",
    more: "Several very long conversations fit side by side.", less: "Less RAM. It cannot be below the longest conversation.",
    cost: "Page-locked RAM.", when: "At conversations at the same time × longest conversation, all fit in full; that is how it is set here.", own: "the longest conversation", unit: "tokens",
  },
  "prompt-cache": {
    group: "conversations", label: "Return points in a conversation", line: "Places in each conversation to which the engine can go back, for example after an edited message.",
    more: "Less is read again after an edit or a new branch.", less: "Less RAM. 0 reads every prompt from the start.",
    cost: "Page-locked RAM for each of them.", when: "When edited or branched conversations take long to continue.", own: "6", unit: "for each conversation", zero: "None",
  },
  "conversation-cache-prefault-mib": {
    group: "conversations", label: "RAM made ready for leaving conversations", line: "Prepares RAM in the background, so that a conversation leaves the card faster.",
    more: "Longer conversations leave without a wait.", less: "The move waits for memory. 0 prepares nothing.",
    cost: "RAM, counted within the conversation cache.", when: "When changing between long conversations takes long.", own: "Off", unit: "MiB", zero: "Off",
  },

  /* ---- adapters ---- */
  "lora-idle-s": {
    group: "adapters", label: "Unload an idle LoRA after", line: "An adapter nobody used for this long leaves graphics memory and loads again when it is next asked for.",
    more: "Adapters stay ready for longer.", less: "Their memory is free sooner; the next use waits for the load.",
    cost: "Room in the adapter memory below.", when: "When you change between more adapters than fit.", zero: "Never",
  },
  "lora-lazy": {
    group: "adapters", label: "Load adapters when used", line: "An adapter loads at its first use and leaves when it is idle or another one needs the room.",
    choices: ONOFF("Loaded at the first use, unloaded when idle or when the room is needed.", "Every adapter loads at the start and stays."),
    cost: "The first request with an adapter waits for it.", when: "Turn it off with a few small adapters that must answer at once.", own: "off",
  },
  "lora-arena-mib": {
    group: "adapters", label: "Adapter memory on the cards", line: "Graphics memory set aside on each card for loaded adapters.",
    more: "More or larger adapters fit side by side.", less: "More room for experts. An adapter that does not fit borrows expert places.",
    cost: "Graphics memory, held from the start even with no adapter loaded.", when: "When large adapters keep pushing each other out.", own: "256 MiB and 112 MiB", read: perCard(" MiB"),
  },
  "lora-r-cap": {
    group: "adapters", label: "Largest combined adapter size", line: "The ranks of the adapters that work together on one part of the model may add up to this.",
    more: "Larger adapters, or more of them in one alias.", less: "Smaller work buffers.",
    cost: "Graphics memory for the work buffers.", when: "When an alias is refused because its ranks add up to too much.", own: "1,024", unit: "ranks",
  },

  /* ---- notes ---- */
  "notes-dream-start": {
    group: "notes", label: "Dream window start", line: "From this time the notes are tidied up at night, in the time zone the server was set to.",
    more: "It starts later.", less: "It starts earlier. A wider window gives it more chances to run.",
    cost: "Time of the engine, or of the helper model when it does this job.", when: "Move it to hours in which you do not work.", clock: true,
  },
  "notes-dream-end": {
    group: "notes", label: "Dream window end", line: "No tidy-up starts after this time. The window may cross midnight.",
    more: "More time for it.", less: "The morning is free earlier.",
    cost: "The same time of the engine or helper.", when: "When it is still at work as you begin.", clock: true,
  },
  "notes-dream-idle-min": {
    group: "notes", label: "Dream idle wait", line: "Minutes without a request before the tidy-up starts.",
    more: "It keeps further away from your work.", less: "It starts sooner, between your requests.",
    cost: "None while it waits.", when: "Raise it when it starts during short breaks.",
  },
  "embed-batch": {
    group: "notes", label: "Notes indexed together", line: "How many texts the engine turns into search vectors in one pass. The notes' search by meaning uses them.",
    more: "Many notes are indexed faster.", less: "Smaller buffers. 0 turns it off, and notes are found by words only.",
    cost: "Work buffers in graphics memory.", when: "After importing many notes, if indexing is slow.", own: "Off", unit: "texts", zero: "Off",
  },
  "embed-cap": {
    group: "notes", label: "Longest text for the index", line: "The most tokens of one text that go into its search vector.",
    more: "Longer notes are covered in full.", less: "Smaller buffers; only a part of a long note counts.",
    cost: "Work buffers in graphics memory.", when: "When long notes are not found by what they say. The engine takes 16 to 1,024.", own: "256 tokens", unit: "tokens",
  },

  /* ---- knowledge ---- */
  "knowledge-candidates": {
    group: "knowledge", label: "Passages compared", line: "How many passages a search hands to the model that puts them in order, best first.",
    more: "A passage that the search itself ranked low can still come first. Every one takes reading time in each search.",
    less: "The search answers sooner. With no more than are given to the model, nothing is put in order again.",
    cost: "Reading time in every search, beside the replies that run.", when: "Raise it when the right passage is in the source and is not found; lower it when searches take too long. Try it with a search on the Knowledge page.",
  },
  "knowledge-passages": {
    group: "knowledge", label: "Passages given to the model", line: "How many of them the model then reads for its answer.",
    more: "The answer is more likely among them. They take room in the conversation, and the model reads longer before it goes on.",
    less: "Shorter prompts and a sooner answer, but what was asked may be missing.",
    cost: "Room in the conversation and reading time, for every search.", when: "Raise it when answers miss what the source says elsewhere. A request that names its own number keeps it.",
  },

  /* ---- model and cards ---- */
  gpu: {
    group: "cards", label: "Graphics cards used", line: "The cards the engine runs on, by number. The first one is the main card.",
    choices: {}, cost: "Everything on these cards that no other program holds.", when: "After adding or removing a card.", own: "card 0 alone", read: (v) => v.split(",").join(" and "),
  },
  "gpu-mode": {
    group: "cards", label: "How the cards work together", line: "What the second card does.",
    choices: {
      peer: ["Second card helps", "The main card runs every layer; the other holds and computes experts and helps to read long prompts."],
      split: ["Layers divided", "Each card holds a part of the layers with their memory."], pool: ["Separate", "Requests are shared out between the cards."],
    },
    cost: "Speed; which one is faster depends on the model and the links.", when: "With other cards or another model.", own: "none; needed with two cards",
  },
  vision: {
    group: "cards", label: "Pictures in requests", line: "Whether a request may carry pictures.",
    choices: ONOFF("Requests may carry pictures.", "The picture encoder is not set up."),
    cost: "Expert places on a card, borrowed while a picture is read.", when: "Turn it off when nobody sends pictures.", own: "off",
  },
}

const withMeasured = <T extends object>(words: Record<string, T>) => Object.fromEntries(Object.entries(words).map(([key, t]) => [key, { ...t, measured: MEASURED[key] }]))
/** The words with what was measured beside them, so that the page's search finds that too. */
export const SETTING_TEXT: Record<string, SettingText> = withMeasured(WORDS)
SETTING_TEXT.exp.switches = withMeasured(WORDS.exp.switches!)

/** A value of `exp`: "a=1,b=2" as rows, with the words for the ones known. */
export function switchesOf(text: SettingText, value: SettingValue): { name: string; value: string; label: string; line: string; own?: string; unit?: string; measured?: Measured }[] {
  return String(value).split(",").filter(Boolean).map((part) => {
    const [name, v = "1"] = part.split("="), t = text.switches?.[name]
    return { name, value: v, label: t?.label ?? name, line: t?.line ?? "This console does not know this switch.", own: t?.own, unit: t?.unit, measured: t?.measured }
  })
}

type Say = (key: string) => string | undefined
/** The groups in the page's order: what each is for, and its state in one line. The helper's and the token's come from their own feeds. */
export const GROUPS: { id: GroupId; title: string; line: string; words?: string; state?(say: Say): string }[] = [
  { id: "speed", title: "Speed", line: "Which experts are on the cards and what the CPU does.", state: (v) => join(v("adapt-swaps") && `up to ${v("adapt-swaps")} swapped every ${v("adapt-every") === "1 window" ? "window" : v("adapt-every")}`, v("vram-reserve-mib") && `${v("vram-reserve-mib")} kept free`) },
  { id: "reading", title: "Reading prompts", line: "How a prompt is read, and what running replies get meanwhile.", state: (v) => join(v("prompt-decode-share") && `running replies keep ${v("prompt-decode-share")} of the time`) },
  { id: "writing", title: "Writing answers", line: "Guessing ahead, max thinking and exact formats.", state: (v) => join(v("mtp-max-t") && `drafts in windows of ${v("mtp-max-t")}`, v("target-k-thinking-num") && `max thinking: ${v("target-k-thinking-num")}`) },
  { id: "loop", title: "Loop", line: "Hard thinking can run the middle layers more than once for each token. Slower, for problems that need it.", words: "looped passes adaptive think harder", state: (v) => {
    const [passes, auto] = [v("loop-depth"), v("loop-auto")]
    return !passes ? "" : passes.startsWith("1") ? "Off" : join(passes, auto && (auto === "Never" ? "only names with :looped" : `by itself: ${auto.toLowerCase()}`))
  } },
  { id: "loopguard", title: "Loop guard", line: "Watches for replies that say the same again and again.", words: "repeat repeats repetition endless stuck", state: (v) => v("loop-guard-mode") ?? "" },
  { id: "conversations", title: "Conversations and memory", line: "How many, how long, and where they wait for their next message.", state: (v) => join(v("conversation-cache-mib") && `${v("conversation-cache-mib")} RAM`, v("conversation-cache-disk-mib") && `${v("conversation-cache-disk-mib")} disk`, v("conversation-cache-slots") && `${v("conversation-cache-slots")} kept`, v("max-running") && `${v("max-running")} at the same time`) },
  { id: "adapters", title: "Adapters (LoRA)", line: "When adapters load and leave, and the memory they get.", state: (v) => join(v("lora-idle-s") && (v("lora-idle-s") === "Never" ? "idle ones stay loaded" : `idle ones leave after ${v("lora-idle-s")}`)) },
  { id: "notes", title: "Notes", line: "When the notes are tidied up, and their search index.", state: (v) => join(v("notes-dream-start") && `tidied up between ${v("notes-dream-start")} and ${v("notes-dream-end")}`) },
  { id: "knowledge", title: "Knowledge", line: "What a search in the knowledge sources compares, and what the model gets of it.", words: "look up rerank reranker top-k select-k", state: (v) => {
    const [all, kept] = [v("knowledge-candidates"), v("knowledge-passages")].map((x) => parseInt(x ?? "", 10))
    return all && kept ? (all > kept ? `best ${kept} of ${all} compared` : `the first ${all} found, not compared`).replace(/^./, (c) => c.toUpperCase()) : ""
  } },
  { id: "guard", title: "Device guard", line: "Holds every device just below the heat at which it slows itself down, by letting the engine rest a little. The answers do not change.", words: "temperature heat throttle throttling cooling fan ram cpu gpu card ssd limit alarm rest" },
  { id: "helper", title: "Helper model and jobs", line: "A second model, and who does which small job.", words: "helper model second jobs curator gate datasets questions alias token address judge facts infinity backgrounds guard decisions" },
  { id: "access", title: "Access", line: "The tokens for downloads from Hugging Face and GitHub, the web search of the chat, and the storage for files a model gives.", words: "s3 minio bucket file storage links web search internet address source router hugging face github token hf gated private download secret limit" },
  { id: "cards", title: "Model and cards", line: "What runs, on which hardware. All of it is fixed at the start.", words: "version commit driver address processor pcie quantisation hardware disk" },
]
/** The group of a field this console has no words for, by the server's own group. */
export const GROUP_OF: Record<string, GroupId> = { cpu: "cards", draft: "writing", thinking: "writing", loop: "loop", "loop-guard": "loopguard", prompt: "reading", cache: "conversations", lora: "adapters", notes: "notes", knowledge: "knowledge" }

const join = (...parts: (string | undefined | "")[]): string => parts.filter(Boolean).join(", ").replace(/^./, (c) => c.toUpperCase())
