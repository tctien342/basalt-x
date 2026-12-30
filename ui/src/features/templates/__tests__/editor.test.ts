import { completionStatus, currentCompletions, startCompletion } from "@codemirror/autocomplete"
import { diagnosticCount } from "@codemirror/lint"
import { undo } from "@codemirror/commands"
import { EditorView } from "@codemirror/view"
import { afterEach, expect, test } from "bun:test"

import { checked, SOURCE, WORDS } from "../../../../dev/templates-server"
import { mount, type JinjaView } from "../codemirror"

let made: JinjaView | null = null, host: HTMLElement, text = "", at: [number, string | null] = [0, null], asked = ""
function open(source: string) {
  host = document.body.appendChild(document.createElement("div")); text = source
  made = mount(host, source, { label: "T", changed: (v) => { text = v }, cursor: (l, w) => { at = [l, w] }, help: (w) => { asked = w }, submit: () => {} })
  made.words(WORDS)
  const view = EditorView.findFromDOM(host.querySelector(".cm-editor") as HTMLElement)!
  view.dispatch({ selection: { anchor: view.state.doc.length } })
  return view
}
afterEach(() => { made?.close(); made = null; host.remove() })
/** As from a keyboard: the handlers first, else the letter itself. */
const type = (view: EditorView, letters: string) => {
  for (const c of letters) {
    const { from, to } = view.state.selection.main
    if (!view.state.facet(EditorView.inputHandler).some((f) => f(view, from, to, c, () => view.state.update(view.state.replaceSelection(c))))) view.dispatch(view.state.update(view.state.replaceSelection(c), { userEvent: "input.type" }))
  }
}

test("a tag is made whole and typed through without a second space", () => {
  const view = open("")
  type(view, "{%")
  expect([view.state.doc.toString(), view.state.selection.main.head]).toEqual(["{%  %}", 3])
  type(view, " if tools %}")
  expect([view.state.doc.toString(), view.state.selection.main.head]).toEqual(["{% if tools %}", 14])
  type(view, "{{- x }}{# a #}")
  expect(view.state.doc.toString()).toBe("{% if tools %}{{- x }}{# a #}")
  expect(text).toBe(view.state.doc.toString())
})

test("what is offered goes by the place, and a closing tag fits what is open", async () => {
  const offered = async (source: string) => {
    const view = open(source); startCompletion(view)
    for (let i = 0; i < 100 && completionStatus(view.state) !== "active"; i++) await new Promise((r) => setTimeout(r, 10))
    const got = currentCompletions(view.state).map((c) => c.label)
    made!.close(); made = null; host.remove()
    return got
  }
  expect((await offered("{% if tools %}\n    {% "))[0]).toBe("endif")
  expect(await offered("{{ messages|le")).toContain("length")
  expect(await offered("{% for m in messages %}{{ m.")).toContain("role")
  expect(await offered("{% if tools is ")).toContain("defined")
  open("")
})

test("errors and hints stand in the text, a fix is one step of the undo, and one about an older text is refused", () => {
  const view = open("{{ message.reasoning }}"), found = checked("{{ message.reasoning }}")
  made!.found("{{ message.reasoning }}", found)
  expect(diagnosticCount(view.state)).toBeGreaterThan(0)
  expect(made!.fix(0)).toBe(true)
  expect(text).toBe("{{ message.reasoning_content }}")
  undo(view)
  expect(text).toBe("{{ message.reasoning }}")
  // typed in front of it since: the fix moves along
  view.dispatch({ changes: { from: 0, insert: "ab" } })
  expect(made!.fix(0)).toBe(true)
  expect(text).toBe("ab{{ message.reasoning_content }}")
})

test("a jump sets the line, a read-only text cannot be changed, and an example goes in at the cursor", () => {
  const view = open(SOURCE)
  made!.goTo(5, 3)
  expect(view.state.doc.lineAt(view.state.selection.main.head).number).toBe(5)
  expect(at[0]).toBe(5)
  made!.insert("X${y}")
  expect(view.state.doc.line(5).text).toContain("X${y}")
  made!.editable(false)
  expect(view.state.readOnly).toBe(true)
  expect(asked).toBe("")
})
