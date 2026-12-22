# features/chat: the Chat page and the quick chat

One conversation with the engine, with tools that read the engine and change notes, aliases, skills and settings.

- Entry points: `index.tsx` (`#/chat`, `#/chat?new=1` starts empty) and `quick.tsx` (`<QuickChat/>`, mounted once by the
  shell; it loads `panel.tsx` and the rest only when opened).
- `store.ts` the conversation, streaming and the tool loop; `tools.ts` tool schemas and calls; `words.ts` a call as one line;
  `status.ts` what the round button shows; `conversation.tsx`, `composer.tsx`, `chat.css` the view.
- Depends on `api.chat.stream`, `api.models`, `api.skills`, `lib/md`, `lib/storage`.
- Side effects: saves to localStorage `basalt.chat.v1` (the engine's wire messages, at most 200, plus a `meta` field that is
  not sent). Note and alias writes are sent at once; settings and alias deletion only after Approve.
- Tests: `scripts/test-ram.sh 512 45 src/features/chat/__tests__/chat.test.ts` (fake `fetch`, no engine).
