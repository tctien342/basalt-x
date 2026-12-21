// bun test DOM environment: register the happy-dom globals once for every
// test file (see bunfig.toml [test] preload). @testing-library/react renders
// into them; TypeScript stays strict via tsconfig. The URL matters: react-
// router's createBrowserRouter reads window.location, and the registrator's
// default "about:blank" has no usable origin.
import { GlobalRegistrator } from "@happy-dom/global-registrator"

GlobalRegistrator.register({ url: "http://localhost:3000/" })