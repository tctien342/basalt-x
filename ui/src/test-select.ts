/** For tests: what a person does with a `Select` (components/ui/select.tsx). */
import { act, fireEvent } from "@testing-library/react"

const shown = () => [...document.querySelectorAll<HTMLElement>("[role=option]")]
/** Opens the select and picks the option with this value. */
export async function pickOption(select: Element, value: string) {
  await act(async () => { fireEvent.click(select) })
  const option = shown().find((o) => o.dataset.option === value)
  if (!option) throw new Error(`no option "${value}" among ${shown().map((o) => o.dataset.option).join(", ")}`)
  await act(async () => { fireEvent.click(option) })
}
/** The options as they are read, title and description; the list is closed again. */
export async function optionsOf(select: Element): Promise<{ value: string; text: string; disabled: boolean }[]> {
  await act(async () => { fireEvent.click(select) })
  const all = shown().map((o) => ({ value: o.dataset.option ?? "", text: o.querySelector("span > span")?.firstChild?.textContent ?? "", disabled: o.getAttribute("aria-disabled") === "true" }))
  await act(async () => { fireEvent.click(select) })
  return all
}
