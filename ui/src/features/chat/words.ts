// A tool call as one line a person can read.
import { errText, isObj, WRITES, type Obj } from "./tools"

export interface ToolLine { text: string; tone: "ok" | "failed" | "declined" }

const SETTING_WORDS: Record<string, [asked: string, done: string]> = {
  vram_reserve: ["change the VRAM reserve", "Changed the VRAM reserve"],
  pricing: ["change the prices", "Changed the prices"],
  totals_reset: ["reset the totals", "Reset the totals"],
  sleep: ["put the engine to sleep", "Sent the engine to sleep"],
  wake: ["wake the engine", "Woke the engine"],
  unload: ["unload the model", "Unloaded the model"],
  load: ["load the model", "Loaded the model"],
  monitor_clear: ["clear the request list", "Cleared the request list"],
  dream_run: ["start a dream", "Started a dream"],
  dream_cancel: ["cancel the dream", "Cancelled the dream"],
}

const TRAIN_WORDS: Record<string, [waiting: string, asked: string, done: string]> = {
  start: ["start training", "start the training job", "Started training job"],
  pause: ["pause training", "pause the training job", "Paused training job"],
  resume: ["resume training", "resume the training job", "Resumed training job"],
  queue: ["queue a training job", "queue the training job", "Queued training job"],
  unqueue: ["remove a job from the queue", "remove the job from the queue", "Removed from the queue: training job"],
}

export function parse(json: string): Obj {
  try {
    const v: unknown = JSON.parse(json)
    return isObj(v) ? v : {}
  } catch {
    return {}
  }
}

const count = (v: unknown, one: string, many = `${one}s`) => {
  const n = Array.isArray(v) ? v.length : typeof v === "number" ? v : 0
  return n === 0 ? `no ${many}` : `${n} ${n === 1 ? one : many}`
}

/** What went wrong, if the call did not work. Note writes answer 200 with the refusal inside. */
export function failure(result: Obj): string {
  const inner = isObj(result.result) ? result.result : Array.isArray(result.results) && isObj(result.results[0]) ? result.results[0] : {}
  const said = errText(result) || errText(inner)
  if (said) return said
  if (Array.isArray(result.errors) && result.errors.length) return result.errors.join("; ")
  if (result.ok === false || (typeof result.http === "number" && result.http >= 400)) return `the engine answered ${String(result.http ?? "no")}`
  return ""
}

/** `[while running, what was attempted, when done]` */
function phrases(name: string, a: Obj, r: Obj): [string, string, string] {
  const who = String(a.name ?? ""), id = String(r.id ?? a.id ?? ""), query = String(a.query ?? "")
  switch (name) {
    case "get_stats": return ["Checking the engine", "check the engine", `Checked the engine${a.section ? `: ${String(a.section)}` : ""}`]
    case "notes_list": return ["Looking up notes", "look up notes",
      query ? `Searched notes for “${query}”, found ${count(r.notes, "note")}` : `Looked up ${count(r.notes, "note")}`]
    case "note_read": return ["Reading a note", `read note ${id}`, `Read note ${id}`]
    case "note_create": return ["Saving a note", "save the note", `Saved note ${id}`]
    case "note_edit": return ["Changing a note", `change note ${id}`, `Changed note ${id}`]
    case "note_delete": return ["Deleting a note", `delete note ${id}`, `Deleted note ${id}`]
    case "note_restore": return ["Restoring a note", `restore note ${id}`, `Restored note ${id}`]
    case "change_setting": {
      const [asked, done] = SETTING_WORDS[String(a.setting)] ?? ["change a setting", "Changed a setting"]
      return [`Waiting to ${asked}`, asked, done]
    }
    case "get_engine_settings": return ["Reading the engine settings", "read the engine settings", `Read ${count(r.settings, "engine setting")}`]
    case "set_engine_settings": {
      const moved = (Array.isArray(r.applied) ? r.applied.filter(isObj) : []).map((x) => `${String(x.key)} from ${String(x.from)} to ${String(x.to)}`)
      return ["Waiting to change engine settings", "change the engine settings", moved.length ? `Changed ${moved.join(", ")}` : "Changed no engine setting"]
    }
    case "list_adapters": return ["Looking up adapters", "look up adapters", `Looked up ${count(r.adapters, "adapter")}`]
    case "list_aliases": return ["Looking up aliases", "look up aliases", `Looked up ${count(r.aliases, "alias", "aliases")}`]
    case "validate_alias": return ["Checking an alias", `check alias ${who}`, `Checked alias ${who}: it is valid`]
    case "create_alias": return ["Creating an alias", `create alias ${who}`, `Created alias ${who}`]
    case "update_alias": return ["Updating an alias", `update alias ${who}`, `Updated alias ${who}`]
    case "delete_alias": return ["Waiting to delete an alias", `delete alias ${who}`, `Deleted alias ${who}`]
    case "test_alias": return ["Testing an alias", `test alias ${who}`, `Tested alias ${who}`]
    case "suggest_test_prompts": return ["Asking for test prompts", "get test prompts", "Asked for test prompts"]
    case "search_loras": return ["Searching Hugging Face", "search Hugging Face", `Searched Hugging Face${query ? ` for “${query}”` : ""}, found ${count(r.loras, "adapter")}`]
    case "inspect_lora": return ["Looking into a repository", `look into ${String(a.repo ?? "")}`, `Looked into ${String(r.repo ?? a.repo ?? "")}${r.runs ? `: runs ${String(r.runs)}` : ""}`]
    case "add_lora": return ["Adding an adapter", `add adapter ${id}`,
      r.state === "running" ? `Adapter ${id} is still being added` : `Added adapter ${id}${r.alias ? `, to try as ${String(r.alias)}` : ""}`]
    case "set_lora": {
      const bits = isObj(r.new) && isObj(r.old) && r.new.bits !== r.old.bits ? r.new.bits : undefined
      const status = isObj(r.new) && isObj(r.old) && r.new.status !== r.old.status ? r.new.status : undefined
      return ["Changing an adapter", `change adapter ${id}`, r.state === "running" ? `Adapter ${id} is still being converted`
        : bits ? `Switched adapter ${id} to ${String(bits)}-bit` : status ? `Marked adapter ${id} ${String(status)}` : `Changed adapter ${id}`]
    }
    case "remove_lora": return ["Removing an adapter", `remove adapter ${id}`, r.state === "running" ? `Adapter ${id} is still being removed` : `Removed adapter ${id}`]
    case "list_training_jobs": return ["Looking up training jobs", "look up training jobs", `Looked up ${count(r.jobs, "training job")}`]
    case "read_training_job": return ["Reading a training job", `read training job ${id}`, `Read training job ${String(r.name ?? id)}`]
    case "search_datasets": return ["Searching Hugging Face for datasets", "search Hugging Face for datasets", `Searched Hugging Face${query ? ` for “${query}”` : ""}, found ${count(r.datasets, "dataset")}`]
    case "inspect_dataset": return ["Looking into a dataset", `look into ${String(a.repo ?? "")}`, `Looked into ${String(a.repo ?? "")}`]
    case "create_training_set": {
      const set = String(r.name ?? a.name ?? a.job ?? ""), rows = isObj(r.data) ? (Number(r.data.train) || 0) + (Number(r.data.eval) || 0) : 0
      return ["Making a training set", `make training set ${set}`, r.state === "preparing" ? `Training set ${set} is still being prepared` : `Made training set ${set} with ${count(rows, "row")}`]
    }
    case "get_training_options": return ["Looking up the training settings", "look up the training settings", `Looked up ${count(r.settings, "training setting")}`]
    case "set_training_config": {
      const moved = isObj(r.new) ? Object.entries(r.new).map(([k, v]) => `${k} to ${Array.isArray(v) ? v.join(" + ") : String(v)}`) : []
      return ["Setting up a training job", "set up the training job", moved.length ? `Set ${moved.join(", ")} for training job ${String(r.name ?? id)}` : `Changed nothing in training job ${String(r.name ?? id)}`]
    }
    case "control_training": {
      const [running, asked, done] = TRAIN_WORDS[String(a.action)] ?? ["change a training job", "change a training job", "Changed training job"]
      return [`Waiting to ${running}`, asked, `${done} ${String(r.name ?? id)}`]
    }
    case "set_training_beside_chats": return ["Waiting to change the settings for training", "change the settings for training", "Changed the settings for training"]
    case "list_knowledge": return ["Looking up knowledge sources", "look up knowledge sources", `Looked up ${count(r.sources, "knowledge source")}`]
    case "add_knowledge_source": return ["Adding a knowledge source", `add ${String(a.link ?? "a source")}`, `Added ${String(r.name ?? a.link)}${r.pages ? ` with ${count(r.pages, r.dataset ? "row" : "page")}` : ", still being read"}`]
    case "search_knowledge": return [`Searching the knowledge sources for “${query}”`, "search the knowledge sources", `Searched the knowledge sources for “${query}”, found ${count(r.passages, "passage")}`]
    case "set_alias_knowledge": return ["Waiting to change what an alias looks things up in", `change what ${String(a.alias ?? "")} looks things up in`, `Changed what ${String(a.alias ?? "")} looks things up in`]
    case "check_knowledge_source": return ["Asking for a check", `check ${id}`, `Asked to read ${String(r.name ?? id)} again`]
    case "todo_write": return ["Writing the list of steps", "write the list of steps", `List of steps: ${String(r.list ?? "")}`]
    case "ask_user": return ["Asking you", "ask you", r.skipped ? "Asked you, no answer" : `Asked you ${count(a.questions, "question")}`]
    case "ask_advisor": return ["Asking the advisor", "ask the advisor", `The advisor says: ${r.verdict === "go" ? "start as it is" : r.verdict === "stop" ? "do not start this" : "change something first"}`]
    case "find_library": return ["Looking for a library", "look for the library", r.links ? `Found the documentation of ${String(r.name)}` : `Found ${count(r.libraries, "library", "libraries")} for “${String(a.name ?? "")}”`]
    case "list_knowledge_packs": return ["Looking up knowledge packs", "look up knowledge packs", `Looked up ${count(r.packs, "knowledge pack")}`]
    case "set_alias_packs": return ["Waiting to change the packs of an alias", `change the packs of ${String(a.alias ?? "")}`, `Changed the packs of ${String(a.alias ?? "")}`]
    case "set_job_model": return ["Waiting to change who does a job", "change who does a job", `Changed who does ${String(a.job)}`]
    case "write_learning_text": return ["Waiting to write learning text", `write the learning text of ${id}`, `Started the learning text of ${String(r.name ?? id)}`]
    case "script_read": return ["Reading the blocks", "read the blocks", `Read ${count(r.blocks, "code block")} and ${count(r.rows, "row")}`]
    case "script_write": {
      const moved = Array.isArray(r.changed) ? r.changed.map(String) : []
      return ["Changing the page", "change the blocks", [r.version !== undefined ? "Changed the blocks" : "", moved.length ? `Changed ${moved.join(", ")}` : ""].filter(Boolean).join(". ") || "Changed nothing"]
    }
    case "script_try": return ["Trying the blocks on some rows", "try the blocks", `Tried the blocks: ${String(r.counts ?? r.error ?? "")}`]
    case "load_skill": return ["Loading a skill", "load a skill", "Loaded"]
    case "add_comparisons": {
      const n = Array.isArray(a.tests) ? a.tests.length : 1, all = n === 1 ? "a comparison" : `${n} comparisons`
      return [`Waiting to add ${all}`, `add ${all}`, `Added ${all}`]
    }
    case "list_comparisons": return ["Looking up comparisons", "look up comparisons", `Looked up ${count(r.comparisons, "comparison")}`]
    case "read_comparison": return ["Reading a comparison", "read the comparison", isObj(r.answer) ? `Read the answer of ${String(r.answer.alias)} in ${String(r.title)}` : `Read the comparison ${String(r.title)}`]
    case "set_comparisons_beside_requests": return ["Waiting to change what comparisons do beside other requests", "change what comparisons do beside other requests", String(r.now ?? "Changed what comparisons do beside other requests")]
    case "control_comparison": {
      const [asked, done] = ({ add_aliases: ["add to", `Added ${Array.isArray(r.added_aliases) ? r.added_aliases.join(", ") : "aliases"} to`], pause: ["pause", "Paused"], resume: ["resume", "Resumed"], stop: ["stop", "Stopped"], delete: ["delete", "Deleted"] } as Record<string, string[]>)[String(a.action)] ?? ["change", "Changed"], what = a.id ? `the comparison${r.title ? ` ${String(r.title)}` : ""}` : "the queue of comparisons"
      return [`Waiting to ${asked} ${what}`, `${asked} ${what}`, `${done} ${what}`]
    }
    case "thinking_list": return ["Looking up thinking templates", "look up thinking templates", `Looked up ${count(r.templates, "thinking template")}`]
    case "thinking_read": return ["Reading a thinking template", "read the thinking template", `Read the thinking template${r.name ? ` ${String(r.name)}` : ""}`]
    case "thinking_save": return ["Waiting to save a thinking template", `save the thinking template ${who}`, `Saved the thinking template ${who}`]
    case "thinking_delete": return ["Waiting to delete a thinking template", `delete the thinking template ${who}`, `Deleted the thinking template ${who}`]
    case "thinking_try": {
      const moved = isObj(r.change) ? String(r.change.thinking_tokens || "") : ""
      return ["Trying a thinking template against none", "try the thinking template", `Tried the thinking template ${String(r.template ?? "")}${moved ? `, thinking tokens ${moved}` : ""}`]
    }
    case "thinking_write": return ["Changing the template in the editor", "change the thinking template in the editor", "Changed the thinking template in the editor, not saved yet"]
    case "skill_read": return ["Reading the open skill", "read the open skill", `Read the skill ${String(r.name ?? "")}`]
    case "skill_write": return ["Changing the skill in the studio", "change the skill in the studio", "Changed the skill in the studio, not saved yet"]
    case "skill_try": return ["Trying the skill", "try the skill", `Tried a command of the skill: it worked${typeof r.ms === "number" ? ` after ${r.ms} ms` : ""}`]
    case "skill_save": return ["Waiting to save the skill", "save the skill", `Saved the skill ${String(r.name ?? "")}`]
    case "tool_read": return ["Reading the open tool", "read the open tool", `Read the tool ${String(r.name ?? "")}`]
    case "tool_write": return ["Changing the tool in the editor", "change the tool in the editor", "Changed the tool in the editor, not saved yet"]
    case "tool_try": return ["Trying the tool", "try the tool", `Tried the tool: it worked${typeof r.ms === "number" ? ` after ${r.ms} ms` : ""}`]
    case "tool_save": return ["Waiting to save the tool", "save the tool", `Saved the tool ${String(r.name ?? "")}`]
    case "list_skills": return ["Looking up skills", "look up skills", `Looked up ${count(r.skills, "skill")}`]
    case "add_skill": return ["Adding a skill", "add the skill",
      Array.isArray(r.choices) ? `Found ${count(r.choices, "skill")} to choose from` : `Added ${Array.isArray(r.added) ? count(r.added, "skill") : "a skill"}`]
    case "search_skills": return ["Searching skills.sh", "search skills.sh", `Searched skills.sh for “${query}”, found ${count(r.skills, "skill")}`]
    case "web_search": return [`Searching the web for “${query}”`, "search the web", `Searched the web for “${query}”, found ${count(r.results, "page")}${r.source ? ` with ${String(r.source)}` : ""}`]
    case "web_fetch": {
      const where = String(r.url ?? a.url ?? "").replace(/^https?:\/\//, ""), parts = Number(r.parts) || 0
      return [`Reading ${where}`, `read ${where}`, `Read ${where}${a.find ? `, looking for “${String(a.find)}”` : parts > 1 ? `, part ${String(r.part)} of ${parts}` : ""}`]
    }
    default: return [`Running ${name}`, `run ${name}`, `Ran ${name}`]
  }
}

/** `result` is null while the call runs. */
export function toolLine(name: string, args: string, result: Obj | null): ToolLine {
  const [running, asked, done] = phrases(name, parse(args), result ?? {})
  if (!result) return { text: `${running}…`, tone: "ok" }
  if (result.rejected || result.declined) return { text: `You declined: ${asked}`, tone: "declined" }
  const why = failure(result)
  if (why === "stopped" || why === "interrupted") return { text: `Stopped: did not ${asked}`, tone: "declined" }
  return why ? { text: `Could not ${asked}: ${why}`, tone: "failed" } : { text: done, tone: "ok" }
}

/** Did this call change something that stays changed? */
export function changedSomething(name: string, result: string): boolean {
  const r = parse(result)
  return Object.hasOwn(WRITES, name) && !r.rejected && !r.declined && !r.choices && !failure(r)
}
