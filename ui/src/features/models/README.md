# Models page

Routes: `/models` (alias list), `/models/aliases/:name` (one alias, or `new`; `?from=` starts a copy, `?adapter=` one with that adapter in it: `newAliasWith` in `domain.ts` makes the link), `/models/adapters`.
`SkillsPage.tsx` is a view of the Tools page: `/skills`, `/skills/:id` (the Skill studio for an own skill, or `new`).

- `index.tsx`: Aliases and Adapters (Training is `features/train`) and the polls (aliases and skills 10 s, adapters 5 s, 1 s during an operation).
- `domain.ts`: types and rules without React (grouping, the alias form, server message sections, adapter states, add form).
- `AutoAlias.tsx`: "Auto generate" (the dialog on the new-alias form and the strip that follows the server's job, polled by `index.tsx`: Open, Make live, Discard).
- `AliasEditor` has a tab for each part (`PartTabs` in `components/ui`): General, Model, Context, Adapters, Instructions, Skills, Knowledge, Notes, Tools (`?part=knowledge` opens that one). One draft and one save bar for all; a tab shows a dot for a change and a red one for a problem (`sectionOf`, `changedSections`).
  `Art.tsx`: over each part a small picture that draws its present settings; it moves with the `art-*` classes of `motion.css` and is right standing still.
- `AliasList`, `AliasEditor`, `TryIt`, `Adapters`, `Skills`: the views. The lists are plates: an alias shows what it is made of as a stack (`Mix.tsx`) in the colour of the slot it works in, an adapter its size at 16 and 8 bits on one scale and who uses it, over them the room set aside on the card; a skill its files by size. `use.ts` finds what an alias does now and when it was last asked in the engine's frame. `Strength.tsx` is the one strength control; `TableBits.tsx` the 16/8-bit choice (the adapter's dialog, which follows the conversion, and the add form's control); `stream.ts` reads
  one test reply; `bits.tsx` has copy, Markdown, `Clamp` (a long description in a list: two lines, "More" shows the rest), the adapter status write and the offer to mark an alias's testing adapters live.

Aliases of several models (`OtherModels.tsx`, the rules in `domain.ts`; tests `__tests__/models.test.tsx`): `/v1/lora/aliases` names the model in use (`model`) and has the others' aliases under `others`. The list shows a group for each of those models, its plates switched off, with "Activate for this model"; the search covers all. An alias is one definition at its home model, active for one model or more.
Its address is `/models/aliases/:name?model=<id>`, as two models may have an alias of one name; the form keeps the model it was opened for and sends it with every write, also when another model is started meanwhile.
The form of a model that is not in use gets `awayData` instead of the running engine's facts, so every control that depends on the engine gives way to one list with its reason (`Shut`); the rest is changed as usual. Trying, the closeness test, the prompt's blocks, packs and Duplicate are off there.
On an alias of several models, what the model in use lacks (`lacks`, `kept`) is shown shut and goes back to the server unchanged with each save. At another model than its home it can be deactivated, not deleted; deleted at home it is gone for all, and the dialog says so.

Writes go through `api.lora` and `api.skills`; every delete, remove, adapter update and leaving an unsaved alias asks first.
An adapter is switched between Testing and Live in the list, and its description is edited or written again from its model card there.
An adapter's default strength is saved without asking, with Undo; an alias stores a weight only where it differs from it.
Switching an adapter's table bits is an operation of the engine (the old file serves until the new one passed), so it is chosen in a dialog that shows its progress; the list tags an 8-bit one.
The server's rules are in `serve/engine/lora_library.py` and `serve/skills.py`.

`SkillStudio.tsx` (rules in `skillDraft.ts`, without React): an own skill's name, description, files (SKILL.md is `body`, edited as text with a preview; other files in the Tools page's code editor), where its commands run, the limits, "Try a command" with the files as they are on the page (`/v1/skills/try`, nothing saved, Stop aborts the run), its tokens, and the aliases that have it (a switch each, saved at once). A new one starts from a small working template. Save sends the whole skill with its `rev`; a 409 offers to take the newer one or to save over it. After "Create" the same studio stays (`state.kept` keeps the route's key). Fetched skills are read in a sheet and can be copied to an own one.

"Uses the notes" (on unless turned off) decides whether an alias gets the notes block, the followed preferences and the note tools.
"Notes of its own" (`note_space`) names a store that only the aliases with that name use; shown when the server knows the field.
`PromptBlocks.tsx` shows what the model reads before a message of an alias, block by block with tokens, as one bar in the order it is read, beside the form, from `GET /v1/lora/aliases/<name>/prompt`;
the size of an attached skill (`tokens` of `/v1/skills`) stands beside its "always in the prompt" switch.

`AliasTools.tsx`: a switch for each of the server's own tools (`/v1/tools`), and how many calls of them one reply may make (`defaults.max_tool_calls`, not stored at the default of 16; the web chat has no limit then, `features/chat/limits.tsx`). The alias's field `tools` holds only what differs from the default; it is sent only when the server knows it, and the section is hidden on a server without tools.
The tool "Notes" and "Uses the notes" are one switch to the server, so turning either turns both (`toolsOf`, `withTools`).

`AliasKnowledge.tsx`: each set with two switches, "Look up" (`knowledge` of the alias) and "Pack" with its strength (`/v1/ple`, the engine's). One save does both: the alias first, then the packs, put onto what the alias has at that moment; when only the packs fail, their changes stay unsaved in the form. Hidden on a server whose aliases have no `knowledge`. Its tool `internal_search_knowledge` follows from the list, so it is not among the tools.

Marking an adapter live asks one question when it has a testing alias of its own (one naming no other lora adapter): make that alias live too, ticked when there is exactly one. The chat tool `set_lora` answers with `testing_aliases`.

The Model tab: `thinking_switch` (a switch, shown when `/v1/aliases` says `thinking_switch: true`; only `off` is stored), `expert_mode` (`ExpertMode.tsx`; the bounds of `auto-<least>-<most>` are two selects; below a fixed list a switch for `expert_reads: full`, which goes when another kind is picked), `adaptive_k` (`AdaptiveK`: always ten, as needed with a limit of 10 to 16, `fast`, `faster`, in a table with what was measured for each; a new measurement changes `COUNTS` and `COUNT_NOTES` together) and `missed_q2` (`MissedExperts`, disabled unless the server's list says `missed_q2`: the engine has the 2-bit copies) and `prompt_mode` (`PromptMode`, how short prompts are read; disabled likewise), each with its picture in `Art.tsx`. They live in the draft's `defaults` and are left out when off.

`expert_prior` (`ExpertPrior` in `ExpertMode.tsx`, shown on an engine with quality modes): off, light, medium, strong; `off` is not stored. Its figures are in `measured.ts` like all others, with the run they come from. No other setting locks or hides it.

`layer_runs` (`LayerRuns` in `ExpertMode.tsx`, shown when `/v1/lora/aliases` has `layer_runs: M`, a model whose file holds some layers M times): 1 to M passes; M is not stored. Not the looped form, which goes through other layers again.

`loop_guard` (`LoopGuard.tsx`, Model tab): what happens to a reply that repeats itself, as the engine (not stored), `observe` or `off`. The engine's own mode comes as `loop_guard` of `/v1/lora/aliases`; when it is lower, the field says so, and without it there is no control.

`looped` (Model tab): Off, 2 or 3 passes. A stored `true` shows as the setting's number (`loop.default` of `/v1/lora/aliases`) and stays `true` unless another is picked; 3 is offered unless `loop.most` is 2. What the running engine does otherwise comes as a warning of the check.

The Context tab (`ContextSize.tsx`, rules in `context.ts`): `defaults.context`, that is `size` (64K to 1M, or `infinity`), `base` (Infinity only: what it reads at a time) and `rope` (a stretch of 2 at 512K, 4 at 1M). The usual 512K without a stretch is not stored. What the running engine can do comes as `context_choices` of `/v1/lora/aliases`; what it cannot is shut with its reason (`whyNot`), and without that field there is no tab. A new measurement changes the words in `ContextSize.tsx`.
`avatar` (General tab, "Another one"): one that no other alias has, sent with the save; empty follows from the name, and a copy starts with that. The button is hidden on a server that does not know the field. The rules are in `src/lib/avatar.ts`.
`ContextPicture.tsx` draws the choice: the window on a scale of 1M with the model's positions as marks, and for Infinity a lane for each thing that is kept, as wide as its budget (`budgetsOf`, the same formulas as the server's, with an example of 8K for system prompt and tools). It moves with the `fold-*` classes of `motion.css`, stands still out of sight, and is right standing still.
`ClientSetup.tsx`: what Claude Code and pi are to be set to for Infinity, and why Codex cannot be; from their documentation and source of 30 December 2026, so look again when they change.

`measured.ts` (Model tab): what each optimisation was measured to give and to cost, with its pack, engine and day; the only place with these figures. The line (`MEASURED`) stands under a setting that is on, and the same in a few words (`SHORT`, `withShort`) before the description of each choice in its list; on another pack (`/v1/model-choice`) it says that it was not measured there.
`Closeness.tsx` (Model tab): "Compared with the full model", the server's closeness test of the form's speed settings (`/v1/alias-check`): start (quick or full), progress, cancel, and the last result for reading, writing and both, each beside its noise; out of date once a speed setting of the form differs from the measured one. Hidden on a server without the test. Under the figures, also while the test runs: the places where the next word changes, with how sure each side is. Below it `SideBySide.tsx`: one prompt answered by the full model and by the form's settings, one after the other, with a limit and the differing words marked (`words.ts`). The 2-bit copies have two switches, `missed_q2` (writing) and `prompt_mode` (reading); the alias uses none only with both off.

`thinking_modes`, `reasoning_effort` and `auto_thinking` (`ThinkingModes.tsx`, the rules in `features/thinking/modes.ts`): the modes the alias has, its default, and Auto with who chooses. What the model can do comes from `reasoning.levels` of `/v1/models`; hidden where that is missing. A change keeps the three together: the default moves to the closest mode that is left, Auto goes with fewer than two, and choosing Auto with no modes picks all but `max`. Auto needs `thinking_switch`: choosing it asks to turn both on, turning the switch off asks to turn Auto off.

`thinking_template` (`ThinkingTemplate.tsx`): which templates of the Thinking page lead the thinking: None (the default), one, or up to 8 of which the engine picks one for each message (`defaults.thinking_template` is then a list). Hidden on a server without templates; a name that is gone is said to be gone.

`chat_template` (`ChatTemplate.tsx`): the original or one from the Chat templates page. One that a check stops, or that was made for another family, is greyed with the reason. `chat_template_problem` of the alias (the server uses the original instead) stands under the choice. Hidden on a server without templates and for a model whose prompt is not made by one.
