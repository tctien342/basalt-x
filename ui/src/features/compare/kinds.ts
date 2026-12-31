/** The kinds of a comparison, and what goes behind the prompt of each: shown on the page and changed there, sent as it is by the web agent. */
export type Kind = "text" | "html" | "svg"
export const NOTES: Record<Kind, string> = {
  text: "",
  html: "Answer with one complete, self-contained HTML file: its CSS and JavaScript inside, nothing loaded from the internet. Give only the code.",
  svg: "Answer with one self-contained SVG with a viewBox, nothing loaded from the internet. Give only the code.",
}
