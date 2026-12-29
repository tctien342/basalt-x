/** What the hidden panel of figures (`?perf` in the address) counts. Off, nothing is measured. */
export const perf = {
  on: typeof location !== "undefined" && /[?&]perf\b/.test(location.search + location.hash),
  /** The 3D picture: frames drawn, its size, the graphics card's time for the last frame in ms (null: the browser does not say), and the card's name. */
  frames: 0, size: "", gpu: null as number | null, card: "",
  /** Readings of the engine that came, and those that were passed on. */
  came: 0, used: 0,
}

/** Times the card's work of a frame. Asks for one answer at a time; null where the browser has no such clock. */
export function gpuClock(gl: WebGL2RenderingContext): { begin(): void; end(): void } | null {
  if (!perf.on) return null
  const names = gl.getExtension("WEBGL_debug_renderer_info"), ext = gl.getExtension("EXT_disjoint_timer_query_webgl2") as { TIME_ELAPSED_EXT: number; GPU_DISJOINT_EXT: number } | null
  perf.card = String(gl.getParameter(names ? names.UNMASKED_RENDERER_WEBGL : gl.RENDERER))
  let asked: WebGLQuery | null = null, open = false
  return {
    begin() {
      if (!ext) return
      if (asked && gl.getQueryParameter(asked, gl.QUERY_RESULT_AVAILABLE)) {
        if (!gl.getParameter(ext.GPU_DISJOINT_EXT)) perf.gpu = gl.getQueryParameter(asked, gl.QUERY_RESULT) / 1e6
        gl.deleteQuery(asked); asked = null
      }
      if (!asked && (asked = gl.createQuery())) { gl.beginQuery(ext.TIME_ELAPSED_EXT, asked); open = true }
    },
    end() {
      perf.frames++; perf.size = `${gl.drawingBufferWidth} x ${gl.drawingBufferHeight}`
      if (ext && open) { gl.endQuery(ext.TIME_ELAPSED_EXT); open = false }
    },
  }
}
