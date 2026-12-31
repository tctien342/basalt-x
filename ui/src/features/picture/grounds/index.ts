// All grounds of the house, in the order of the list. A new one: a function in one of the files and a line here.
import type { Ground } from "../ground"
import { blueprint, ember, stone } from "./basalt"
import { causeway } from "./causeway"
import { denim, dots, flow, forms, marble, paper, rings, terrazzo, waves } from "./materials"
import { aurora, contour, dunes, ridge, stars } from "./scenes"
import { blocks, circuit, facets, graph, isometric } from "./technical"

/** `slab`: how the cards stand on it. `accent`: for the line over the title and the bars; without one it is ember. */
export interface Own { id: string; name: string; draw: Ground; slab?: "lit" | "print" | "plan"; accent?: string }
export const GROUNDS: readonly Own[] = [
  { id: "ember", name: "Ember", draw: ember, slab: "lit" }, { id: "stone", name: "Stone", draw: stone, slab: "print" }, { id: "blueprint", name: "Blueprint", draw: blueprint, slab: "plan", accent: "#ffb46b" },
  { id: "causeway", name: "Causeway", draw: causeway },
  { id: "blocks", name: "Blocks", draw: blocks }, { id: "isometric", name: "Block town", draw: isometric },
  { id: "aurora", name: "Aurora", draw: aurora, accent: "#5fe0a8" }, { id: "paper", name: "Folded paper", draw: paper }, { id: "circuit", name: "Circuit", draw: circuit, accent: "#e0b85c" },
  { id: "contour", name: "Map", draw: contour, accent: "#a33a20" }, { id: "ridge", name: "Night ridge", draw: ridge, accent: "#d9c69a" }, { id: "dunes", name: "Dunes", draw: dunes, accent: "#a2431f" },
  { id: "waves", name: "Waves", draw: waves, accent: "#e8b765" }, { id: "graph", name: "Squared paper", draw: graph, accent: "#b8303f" }, { id: "flow", name: "Current", draw: flow, accent: "#e8b04a" },
  { id: "marble", name: "Marble", draw: marble, accent: "#8a6414" }, { id: "stars", name: "Star chart", draw: stars, accent: "#e8d6a0" }, { id: "terrazzo", name: "Terrazzo", draw: terrazzo, accent: "#a8412a" },
  { id: "facets", name: "Facets", draw: facets, accent: "#ff9c86" }, { id: "forms", name: "Plain forms", draw: forms, accent: "#b83220" }, { id: "denim", name: "Denim", draw: denim, accent: "#f0a860" },
  { id: "rings", name: "Tree rings", draw: rings, accent: "#8a3d12" }, { id: "dots", name: "Print dots", draw: dots, accent: "#b03a1c" },
]
