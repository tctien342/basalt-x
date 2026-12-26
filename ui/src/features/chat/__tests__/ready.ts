// A conversation in which every skill of the agent is loaded, for the tests of what its tools do. It begins with a message of the user's that carries them.
import { SKILLS } from "../skills"
import { createChat as create, kept, type Message } from "../store"

export const READY: Message = { role: "user", content: "hello", meta: { skills: Object.keys(SKILLS) } }
/** As `createChat` without a seat; a conversation that was kept stays as it is. */
export function createChat() {
  const start = kept()
  return create({ start: start.messages.length ? start : { ...start, messages: [READY] } })
}
