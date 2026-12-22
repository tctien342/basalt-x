/**
 * AliasesPage against a mocked fetch: the registry table (weight chips,
 * flags, protected disables, limits), the editor (validate-first sequence,
 * adapter stack + weight clamp, instructions counter, create/update POSTs),
 * delete behind ConfirmDialog, and the skills sections (editor attach/force/
 * detach, add-from-skills choices, library pack rules).
 */
import { afterEach, beforeEach, describe, expect, it } from "bun:test"
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react"

import AliasesPage from "../AliasesPage"

/* ---- fetch mock ---- */

interface Captured {
  method: string
  url: string
  body: unknown
}

type Responder = (method: string, url: string, body: unknown) => { status?: number; body?: unknown }

function installFetch(respond: Responder): Captured[] {
  const calls: Captured[] = []
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? "GET"
    const body = init?.body != null ? JSON.parse(String(init.body)) : undefined
    calls.push({ method, url, body })
    const out = respond(method, url, body)
    return new Response(JSON.stringify(out.body ?? {}), { status: out.status ?? 200, headers: { "content-type": "application/json" } })
  }) as typeof fetch
  return calls
}

const postsTo = (calls: Captured[], url: string) => calls.filter((c) => c.method === "POST" && c.url === url)
const lastBody = (calls: Captured[], url: string) => postsTo(calls, url).at(-1)?.body

/* ---- fixtures (serve/tests/test_web_aliases.cjs rows) ---- */

const evil = "<img src=x onerror=alert(1)>"

const aliasRows = [
  { name: "base", status: "live", served: true, hidden: false, adapters: [] },
  {
    name: "mix",
    status: "live",
    served: true,
    hidden: false,
    adapters: ["a", "b"],
    weights: { b: 1.5 },
    prefill: "ucen",
    looped: true,
    instructions: "Be brief",
    skills: ["s1", { id: "s2", force: true }],
    display: evil,
    about: evil,
  },
  { name: "prot", status: "live", served: true, hidden: false, adapters: [], protected: "the model's base alias" },
  { name: "gone", status: "removed", served: false, adapters: ["x"] },
]

const adapterRows = [
  { id: "a", status: "live", kind: "lora", rank: 16, targets: "q_proj×10", engine_bytes: 1048576, revision: "a".repeat(40), source: { repo: "o/r", subfolder: "" } },
  { id: "b", status: "live", kind: "lora", rank: 32, targets: "lm_head×1", engine_bytes: 2097152, revision: "b".repeat(40), source: { repo: "o/r", subfolder: "" } },
]

const skills = [
  { id: "s1", name: "find-skills", description: "Find skills", pack: "o/r", source: { commit: "a".repeat(40) }, files: [{ path: "SKILL.md" }], bytes: 4096, skill_md_bytes: 2048, update: { available: true, checked_at: "now" }, users: [] },
  { id: "s2", name: "react", description: "React rules", pack: "o/r", source: { commit: "a".repeat(40) }, files: [{ path: "SKILL.md" }], bytes: 2048, update: { available: false }, users: ["pol"] },
  { id: "s3", name: "next", description: "Next rules", pack: "", source: { commit: "c".repeat(40) }, files: [{ path: "SKILL.md" }], bytes: 1024, update: { available: false, checked_at: "now" }, users: [] },
]

const defaultValidate = { ok: true, errors: [], warnings: [], packed_rank: { q_proj: 64 }, r_cap: 1536 }

function defaultResponder(overrides: Partial<Record<string, Responder>> = {}): Responder {
  const base: Responder = (method, url) => {
    if (url === "/v1/lora/aliases") return { body: { aliases: aliasRows, base: "base", r_cap: 1536, arena: [{ dev: 0, total_mib: 256 }, { dev: 1, total_mib: 112 }] } }
    if (url === "/v1/lora") return { body: { adapters: adapterRows, engine_up: true, operation: null } }
    if (url === "/v1/skills") return { body: { root: "/skills", skills } }
    if (url === "/v1/lora/aliases/validate") return { body: defaultValidate }
    if (method === "POST" && url === "/v1/lora/aliases") return { body: { alias: { name: "new" } } }
    if (method === "POST" && /^\/v1\/lora\/aliases\/.+/.test(url)) return { body: { alias: {} } }
    return { body: {} }
  }
  return (method, url, body) => {
    for (const key of Object.keys(overrides)) {
      if (url === key || (key.endsWith("*") && url.startsWith(key.slice(0, -1)))) return overrides[key]!(method, url, body)
    }
    return base(method, url, body)
  }
}

beforeEach(() => cleanup())
afterEach(() => cleanup())

/* ---- tests ---- */

describe("AliasTable", () => {
  it("renders the registry: weight chips, flags, protected disables, limits", async () => {
    installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    expect(screen.getByText("r cap 1536 · CUDA0 256 MiB · CUDA1 112 MiB")).toBeTruthy()

    const mixRow = screen.getAllByText("mix")[0]!.closest("tr")!
    expect(within(mixRow).getByText("b ×1.5")).toBeTruthy() // weighted chip
    expect(within(mixRow).queryByText("a ×1")).toBeNull() // default weight not shown
    expect(within(mixRow).getByText("prefill ucen")).toBeTruthy()
    expect(within(mixRow).getByText("looped")).toBeTruthy()
    expect(within(mixRow).getByText("instructions")).toBeTruthy()
    expect(within(mixRow).getByText("2 skills")).toBeTruthy()
    expect(mixRow.textContent).toContain(evil) // display/about as text

    const protRow = screen.getByText("prot").closest("tr")!
    const protButtons = within(protRow).getAllByRole("button")
    expect(protButtons.every((b) => (b as HTMLButtonElement).disabled)).toBe(true)
    expect(protButtons[0]!.getAttribute("title")).toBe("the model's base alias")
    expect(protRow.textContent).toContain("the model's base alias")

    const goneRow = screen.getByText("gone").closest("tr")!
    expect(within(goneRow).getByText("removed")).toBeTruthy()
  })
})

describe("AliasEditor", () => {
  it("validate-first: opening posts validate(creating), edits debounce, save posts create", async () => {
    const calls = installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText("New alias")
    await waitFor(() => expect(postsTo(calls, "/v1/lora/aliases/validate").length).toBeGreaterThanOrEqual(1))
    expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ creating: true, name: "", status: "live" })

    const nameInput = screen.getByLabelText("Name")
    fireEvent.change(nameInput, { target: { value: "mix2" } })
    await waitFor(() => {
      const validates = postsTo(calls, "/v1/lora/aliases/validate")
      expect(validates.length).toBeGreaterThanOrEqual(2)
      expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ name: "mix2", creating: true })
    })

    fireEvent.click(screen.getByRole("button", { name: "Create alias" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/aliases").length).toBe(1))
    expect(lastBody(calls, "/v1/lora/aliases")).toMatchObject({ name: "mix2", adapters: [], weights: {}, skills: [], status: "live", looped: false })
    await waitFor(() => expect(screen.queryByText("New alias")).toBeNull())
  })

  it("the adapter stack: add, weights clamp, move, remove clears the weight", async () => {
    const calls = installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText("New alias")

    const picker = await screen.findByLabelText("Add adapter")
    expect(within(picker as HTMLSelectElement).getAllByRole("option").map((o) => o.textContent)).toContain("a · r16 · q_proj×10 · 1.0 MiB")
    fireEvent.change(picker, { target: { value: "a" } })
    fireEvent.click(screen.getByRole("button", { name: "Add adapter" }))
    const stackRow = await waitFor(() => screen.getByText("q_proj×10").closest("[data-weight]"))
    expect(stackRow!.getAttribute("data-id")).toBe("a")
    expect(stackRow!.getAttribute("data-weight")).toBe("1")
    // the picker now excludes the added adapter
    expect(within(picker as HTMLSelectElement).getAllByRole("option").map((o) => o.textContent).join(" ")).not.toContain("a · r16")

    // the range commits a clamped weight; the numeric box rewrites "9" to "4"
    const range = screen.getAllByLabelText("Weight for a").find((i) => (i as HTMLInputElement).type === "range") as HTMLInputElement
    fireEvent.input(range, { target: { value: "0.5" } })
    await waitFor(() => expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ weights: { a: 0.5 } }))
    const numInput = screen
      .getAllByLabelText("Weight for a")
      .find((input) => (input as HTMLInputElement).type === "number") as HTMLInputElement
    fireEvent.input(numInput, { target: { value: "9" } })
    fireEvent.change(numInput, { target: { value: "9" } })
    expect(numInput.value).toBe("4")
    await waitFor(() => expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ weights: { a: 4 } }))

    // remove clears the weight ({} clear)
    fireEvent.click(screen.getByRole("button", { name: "Remove a" }))
    await waitFor(() => expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ adapters: [], weights: {} }))
  })

  it("instructions carry the 8000 cap counter", async () => {
    installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText("New alias")
    const instr = screen.getByLabelText("Instructions")
    expect(screen.getByText("0 / 8000")).toBeTruthy()
    fireEvent.change(instr, { target: { value: "abc" } })
    expect(screen.getByText("3 / 8000")).toBeTruthy()
    expect(instr.getAttribute("maxlength")).toBe("8000")
  })

  it("editing an alias posts to its name with the name locked", async () => {
    const calls = installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(within(screen.getAllByText("mix")[0]!.closest("tr")!).getByRole("button", { name: "Edit" }))
    await screen.findByText("Edit mix")
    expect((screen.getByLabelText("Name") as HTMLInputElement).readOnly).toBe(true)
    await waitFor(() => expect(lastBody(calls, "/v1/lora/aliases/validate")).toMatchObject({ name: "mix", creating: false }))
    fireEvent.click(screen.getByRole("button", { name: "Save alias" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/aliases/mix").length).toBe(1))
    expect(lastBody(calls, "/v1/lora/aliases/mix")).toMatchObject({ name: "mix", adapters: ["a", "b"], weights: { b: 1.5 } })
  })

  it("validation messages render errors, warnings and the OK rank line", async () => {
    installFetch(defaultResponder({ "/v1/lora/aliases/validate": () => ({ body: { ok: false, errors: ["packed rank for q_proj is 1600, over the engine's --lora-r-cap 1536"], warnings: ["the engine reports no LoRA arena; the stack's table fit was not checked"] } }) }))
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText("packed rank for q_proj is 1600, over the engine's --lora-r-cap 1536")
    expect(screen.getByText("the engine reports no LoRA arena; the stack's table fit was not checked")).toBeTruthy()
    cleanup()

    installFetch(defaultResponder()) // ok: true + packed_rank
    render(<AliasesPage />)
    fireEvent.click(await screen.findByRole("button", { name: "+ New alias" }))
    expect(await screen.findByText("OK · packed q_proj rank 64 / 1536")).toBeTruthy()
  })
})

describe("alias delete", () => {
  it("sits behind the ConfirmDialog and POSTs delete", async () => {
    const calls = installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(within(screen.getAllByText("mix")[0]!.closest("tr")!).getByRole("button", { name: "Delete" }))
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).getByText(/Delete alias mix\?/)).toBeTruthy()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(postsTo(calls, "/v1/lora/aliases/mix/delete").length).toBe(1))
  })
})

describe("skills", () => {
  it("the library card enforces the pack + used-by rules", async () => {
    const calls = installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("Skills library")).toBeTruthy())
    expect(screen.getByText("find-skills")).toBeTruthy()
    expect(screen.getByText("o/r")).toBeTruthy()
    expect(screen.getByText("update available")).toBeTruthy()
    expect(screen.getByText("used by pol")).toBeTruthy()

    const reactRow = screen.getByText("react").closest("[data-id]") as HTMLElement
    const reactRemove = within(reactRow).getByRole("button", { name: "Remove" }) as HTMLButtonElement
    expect(reactRemove.disabled).toBe(true)
    expect(reactRemove.getAttribute("title")).toBe("used by pol")

    fireEvent.click(screen.getByRole("button", { name: "Update pack" }))
    await waitFor(() => expect(postsTo(calls, "/v1/skills/s1/update").length).toBe(1))
    expect(lastBody(calls, "/v1/skills/s1/update")).toEqual({ pack: true })

    const libSection = screen.getByLabelText("Skills library").closest("section") as HTMLElement
    const nextRow = within(libSection).getByText("next").closest("[data-id]") as HTMLElement
    fireEvent.click(within(nextRow).getByRole("button", { name: "Remove" }))
    const dialog = await screen.findByRole("dialog")
    expect(within(dialog).getByText(/Remove skill next from the library\?/)).toBeTruthy()
    fireEvent.click(within(dialog).getByRole("button", { name: "Remove" }))
    await waitFor(() => expect(postsTo(calls, "/v1/skills/s3/delete").length).toBe(1))
  })

  it("the editor attaches, force-loads and detaches skills", async () => {
    installFetch(defaultResponder())
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText(/No skills attached/)

    const picker = screen.getByLabelText("Attach skill")
    fireEvent.change(picker, { target: { value: "s3" } })
    fireEvent.click(screen.getByRole("button", { name: "Attach skill" }))
    const dialog = screen.getByRole("dialog")
    const chipRow = (await waitFor(() => within(dialog).getAllByText("next")[0]!.closest("[data-id]"))) as HTMLElement
    expect(chipRow).toBeTruthy()
    const force = within(chipRow!).getByRole("checkbox")
    fireEvent.click(force)
    expect((force as HTMLButtonElement).getAttribute("data-state")).toBe("checked")
    fireEvent.click(within(chipRow!).getByRole("button", { name: /Detach next/ }))
    await waitFor(() => expect(screen.getByText(/No skills attached/)).toBeTruthy())
  })

  it("add-from-skills.sh posts the source, then the chosen pick", async () => {
    let first = true
    const calls = installFetch(
      defaultResponder({
        "/v1/skills*": (method, url) => {
          if (method === "POST" && url === "/v1/skills") {
            if (first) {
              first = false
              return { body: { choices: [{ name: "ca", description: "A", path: "skills/ca" }, { name: "cb", description: "B", path: "skills/cb" }], truncated: false, total: 2 } }
            }
            return { body: { added: [{ id: "ca" }] } }
          }
          return { body: { root: "/skills", skills } }
        },
      }),
    )
    render(<AliasesPage />)
    await waitFor(() => expect(screen.getByText("3 / 4")).toBeTruthy())
    fireEvent.click(screen.getByRole("button", { name: "+ New alias" }))
    await screen.findByText("Skills")

    const source = screen.getByLabelText("Add from skills.sh")
    fireEvent.change(source, { target: { value: "https://skills.sh/o/r" } })
    fireEvent.click(screen.getByRole("button", { name: "Add from skills.sh" }))
    await screen.findByText("Pick the skills to add")
    expect(screen.getByText("2 skills found: pick the ones to add.")).toBeTruthy()

    // uncheck cb, add the selected
    const cbRow = screen.getByText("cb").closest("label")!
    fireEvent.click(within(cbRow).getByRole("checkbox"))
    fireEvent.click(screen.getByRole("button", { name: "Add selected" }))
    await waitFor(() => expect(postsTo(calls, "/v1/skills").length).toBe(2))
    expect(lastBody(calls, "/v1/skills")).toMatchObject({ source: "https://skills.sh/o/r", pick: ["ca"] })
    await waitFor(() => expect(screen.getByText("Added 1 skill(s) to the library.")).toBeTruthy())
  })
})
