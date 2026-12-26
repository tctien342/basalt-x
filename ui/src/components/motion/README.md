# The motion kit

Every movement of the console comes from here, so that all pages move alike. Motion tells what happened or what goes on; nothing moves
only to look busy. No library: CSS animations (`motion.css`, imported by `src/index.css`), the browser's own `element.animate`, one clock.

What you get without doing anything: a `Panel` comes in (one after the other, its corners close in on it), `Page` titles come in, `Segmented`
and the menu have a mark that glides, `Skeleton` has a light passing, `TimeChart` is drawn once and then flows, `Status live` sends out rings,
a `Meter` grows once (class `grow-in`), an `ErrorNote` and a failed `toast` shake once.

| You want | Use |
| --- | --- |
| something of its own comes in | class `arrive` with `style={useArrival()}`; a plate: `arrive-plate` (`Panel` has its corners close in with `closing` instead, which moves lines and never paints the plate anew); all children of a box in turn: class `stagger` |
| something is opened | class `unfold` on a box with one child: `[details[open]>&]:unfold` inside a `details` |
| readings side by side | `Columns` (`components/ui/columns.tsx`); a column of your own: class `rise` with `--i` for its turn |
| the content of a tab changes | `<Swap id={tab} order={index}>`: comes from the side its tab lies on. A new `id` begins its content anew |
| your own tabs or choice | `<Glider className="…look of the mark…" />` first in a `relative` box, `data-on` on the chosen child |
| a number changes | `<Roll>{int(v)}</Roll>`: any formatted text with one number in it |
| rows arrive, leave, change place | `<Rows as="ul" className="…">` around keyed rows (`tbody` for a table). The `key` must stay the row's own, never the index |
| a chart | `TimeChart`. Your own svg: class `draw` on its box, or `stroke-draw` with `pathLength="1"` on a path |
| a panel lights up when its data change | `<Panel signal={idOrCount} light="var(--ok)">`; for other boxes `usePulse(ref, signal)` with a `panel-light` element inside. For things that happen now and then, never for a reading that changes every second |
| loading | `Skeleton`; the light alone: class `sweep` |
| work on its way | `<Progress value={0..1 or null} label="…">`; `Meter live` while it fills; `Status live` for the word |
| it worked, it failed | `<Outcome ok />` or `<Outcome ok={false} />` beside the word; class `shake` for a field that refuses |

Times and curves are the variables at the top of `motion.css` (`--t-tap`, `--t-move`, `--t-arrive`, `--ease-out`, `--ease-back`).

## Rules

- What runs on and on moves only `transform` and `opacity`. Anything else (a width, a colour, a clip) at most once per event, under a second.
- What moves is not cut by a `clip-path` or a round `overflow-hidden` around it: each costs a picture of its own in every frame. A straight edge is free: `overflow-clip`.
- `prefers-reduced-motion` and a hidden tab: CSS is taken care of in `motion.css`; before `element.animate` or a timer of your own ask `still()`
  from `clock.ts`. A value must be right when nothing moves.
- Words and numbers are never late: a rolling number ends on the real text, and screen readers get words, not movement.
- `Roll` is for the few large readings of a page. A small number in a row that changes every second just changes: rolling ten of them
  draws their panels anew twenty times a second and made the Overview's frames 13 % longer.
- A streaming answer is not a `Rows` or `Roll`: text that is being read stays where it is.

`clock.ts` has the parts without React (tests beside it), `hooks.ts` the hooks, `index.tsx` the components.
- What moves again and again has a layer that lasts (`will-change-transform`, as the lines of `TimeChart`), or moves without a transition when it is some pixels a second: a layer made anew for each short glide has the panels around it painted again as well.
  Measure a change to the Overview against the page before it with a browser opened anew for each round; the same page against itself was up to 1.22 in a single round.
