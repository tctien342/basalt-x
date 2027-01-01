/** The mark of Basalt-X: five square blocks that make an X in a grid of nine places. The one source of its shape and colours: the
 *  menu, the tab's icon and the shared pictures draw from here. In hex, as a canvas and a file need them; nothing else has these colours. */
export const MARK_BOX = 64, MARK_BLOCK = 18
/** The left or top edge of each column or row. */
export const MARK_AT = [0, 23, 46] as const
/** The outer blocks clockwise from the upper left, the block in the middle, the four empty places. */
export interface MarkTone { corners: readonly [string, string, string, string]; middle: string; empty: string }
export const MARK_TONES: Readonly<Record<"dark" | "light", MarkTone>> = {
  dark: { corners: ["#fbc044", "#fd9330", "#d33c33", "#f26829"], middle: "#fff6e6", empty: "#35322f" },
  light: { corners: ["#e69812", "#e36a00", "#aa1f1b", "#cc4104"], middle: "#24211e", empty: "#e2dfdb" },
}
/** The eight places round the middle that the outer blocks step along, clockwise from the upper left. */
export const MARK_RING = [[0, 0], [23, 0], [46, 0], [46, 23], [46, 46], [23, 46], [0, 46], [0, 23]] as const
/** Where the project is to be found. It stands beside the mark in every picture that is made to be shared. */
export const ADDRESS = "basalt-x.botlm.app"
