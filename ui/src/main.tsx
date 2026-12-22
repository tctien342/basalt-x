import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import { adoptPageUrl } from "@/app/routes"
import "./index.css"

adoptPageUrl()   // before the router reads the address
const { default: App } = await import("./App")
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>)
