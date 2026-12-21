// bun test DOM environment: register the happy-dom globals once for every
// test file (see bunfig.toml [test] preload). @testing-library/react renders
// into them; TypeScript stays strict via tsconfig.
import { GlobalRegistrator } from "@happy-dom/global-registrator"

GlobalRegistrator.register()