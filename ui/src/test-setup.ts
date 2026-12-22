// The DOM for every test (bunfig.toml preload). The address matters: the router reads it.
import { GlobalRegistrator } from "@happy-dom/global-registrator"
import { ReadableStream, TransformStream, WritableStream } from "stream/web"

GlobalRegistrator.register({ url: "http://localhost:3000/" })
Object.assign(globalThis, { ReadableStream, TransformStream, WritableStream })   // happy-dom's own are incomplete
