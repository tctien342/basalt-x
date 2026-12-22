// bun test DOM environment: register the happy-dom globals once for every
// test file (see bunfig.toml [test] preload). @testing-library/react renders
// into them; TypeScript stays strict via tsconfig. The URL matters: react-
// router's createBrowserRouter reads window.location, and the registrator's
// default "about:blank" has no usable origin.
import { GlobalRegistrator } from "@happy-dom/global-registrator"

GlobalRegistrator.register({ url: "http://localhost:3000/" })
// happy-dom ships an incomplete TransformStream (its `readable` is a flag, not
// a stream); the AI SDK pipes the chat transport's stream through one, so the
// native node streams take over the stream globals for the whole test run.
// Browser runs are untouched — this is the test environment only.
import { ReadableStream, TransformStream, WritableStream } from "stream/web"

globalThis.ReadableStream = ReadableStream as unknown as typeof ReadableStream
globalThis.TransformStream = TransformStream as unknown as typeof TransformStream
globalThis.WritableStream = WritableStream as unknown as typeof WritableStream
