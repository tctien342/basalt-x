/** Where a new tool can begin: each of these works as it stands. */
import type { Kind, Param } from "./domain"

export interface Start {
  id: string; title: string; does: string
  tool: { name: string; label: string; description: string; kind: Kind; params: Param[]; code: string }
  /** What the try begins with. */ values: Record<string, string>
}
const text = (name: string, about: string): Param => ({ name, type: "string", about, required: true, choices: null })

export const STARTS: Start[] = [
  {
    id: "page", title: "Read a web page", does: "Gives the text of an address, without the menus and scripts.", values: { url: "https://example.com" },
    tool: {
      name: "read_page", label: "Read a web page", kind: "system", params: [text("url", "the address, with https://")],
      description: "Gives the text of a web page. Use it when the user names an address or asks what a page says.",
      code: 'def run(url: str):\n    page = sh(["fetch", url])\n    if page.code:\n        raise RuntimeError(page.err.strip() or "the page could not be read")\n    return page.out\n',
    },
  },
  {
    id: "service", title: "Ask a web service", does: "Gets data from an address that answers in JSON; here the weather.", values: { city: "Hanoi" },
    tool: {
      name: "weather", label: "Weather", kind: "system", params: [text("city", "the name of the city, in English")],
      description: "The temperature and wind in a city now. Use it when the user asks about the weather.",
      code: 'import requests\n\n\ndef get(url, **params):\n    answer = requests.get(url, params=params, timeout=20)\n    answer.raise_for_status()\n    return answer.json()\n\n\ndef run(city: str):\n'
        + '    found = get("https://geocoding-api.open-meteo.com/v1/search", name=city, count=1).get("results")\n    if not found:\n        return f"There is no city named {city}"\n    place = found[0]\n'
        + '    now = get("https://api.open-meteo.com/v1/forecast", latitude=place["latitude"], longitude=place["longitude"], current="temperature_2m,wind_speed_10m")["current"]\n'
        + '    return {"city": place["name"], "country": place.get("country"), "celsius": now["temperature_2m"], "wind_km_h": now["wind_speed_10m"]}\n',
    },
  },
  {
    id: "news", title: "Tell what is new", does: "Remembers what it saw last; here the newest release of a project on GitHub.", values: { project: "oven-sh/bun" },
    tool: {
      name: "new_release", label: "New release", kind: "system", params: [text("project", "owner and name on GitHub, such as oven-sh/bun")],
      description: "Tells whether a GitHub project has a new release since the tool was last asked about it, by anyone, and what changed. Use it when the user asks what is new in a project.",
      code: 'import requests\n\n\ndef run(project: str):\n    answer = requests.get(f"https://api.github.com/repos/{project}/releases/latest", timeout=20)\n    answer.raise_for_status()\n    newest = answer.json()\n\n'
        + '    before = state.get(project)          # what the last run left here\n    state[project] = newest["tag_name"]\n    if before == newest["tag_name"]:\n        return f"Nothing new: {project} is still at {before}"\n'
        + '    return {"new": newest["tag_name"], "before": before, "date": newest["published_at"][:10], "changes": newest["body"]}\n',
    },
  },
  {
    id: "command", title: "Run a command", does: "Gives what a command of this machine prints; here the free disk space.", values: {},
    tool: {
      name: "disk_space", label: "Free disk space", kind: "system", params: [],
      description: "How full the disks of the server are. Use it when the user asks about disk space.",
      code: 'COMMAND = "df -h /"\n\n\ndef run():\n    done = sh(COMMAND)\n    if done.code:\n        raise RuntimeError(done.err)\n    return done.out\n',
    },
  },
  {
    id: "text", title: "Work on a text", does: "Takes a text and gives something back; here how long it is.", values: { text: "The quick brown fox jumps over the lazy dog." },
    tool: {
      name: "text_length", label: "Text length", kind: "sandbox", params: [text("text", "the whole text")],
      description: "Counts the words, characters and lines of a text. Use it when the length of a text matters.",
      code: 'def run(text: str):\n    return {"words": len(text.split()), "characters": len(text), "lines": len(text.splitlines())}\n',
    },
  },
]
/** The name, with a number behind it when there is such a tool already. */
export const freeName = (name: string, taken: readonly string[]): string => { let one = name; for (let i = 2; taken.includes(one); i++) one = `${name}_${i}`; return one }
