// How well the decision model tells why a reply ended with open steps (src/features/chat/unfinished.ts): 60 made-up endings, 20 of each kind, asked as the page asks them.
//   bun dev/end-check.ts [http://127.0.0.1:8080] [--model NAME] [--json FILE]      the key, if the server wants one: BASALT_KEY
// It changes nothing on the server and stores nothing there. It prints what came out for each kind, which limits never nudge a reply that waits, and the endings that were judged wrongly.
import { endOf, endState, QUESTION, SURE, type End } from "../src/features/chat/unfinished"

type Case = [end: End, answer: string, ...open: string[]]
const CASES: Case[] = [
  // the user's turn
  ["waits", "I can set the sign in green or in blue. Which colour do you want?", "Choose a colour", "Draw the sign"],
  ["waits", "The upload needs a key for the map service, and I have none. Please send me one, or tell me to leave the map out.", "Add the map", "Check the page"],
  ["waits", "Before I delete the 214 old rows I need your OK. Shall I go ahead?", "Delete old rows", "Rebuild the index"],
  ["waits", "I found two customers called Jordan Lee. Is it the one in Springfield or the one in Riverton?", "Write the letter", "Print the address"],
  ["waits", "The test needs a login for the staging site. Could you give me a user name and a password for it, or run the test yourself and paste the output?", "Run the login test"],
  ["waits", "The plan would be:\n1. Move the tables\n2. Change the queries\n3. Remove the old code\n\nDoes that look right to you? I start once you agree.", "Move the tables", "Change the queries", "Remove the old code"],
  ["waits", "The file report.xlsx that you speak of is not in the folder. Please attach it.", "Read the report", "Sum it up"],
  ["waits", "There are three ways to do it: a cron job, a queue or a small service. I would take the queue. Tell me which one you prefer.", "Build the job runner", "Write the tests"],
  ["waits", "I stopped here, as the server refuses the write: the folder belongs to another account. You would have to give me access to it, or name another folder.", "Write the config", "Restart the worker"],
  ["waits", "How many guests do you expect, and is there a budget? The menu depends on both.", "Plan the menu", "Make the shopping list"],
  ["waits", "The price list is done. For the opening hours I need to know from you: are you open on Sundays?", "Write the opening hours"],
  ["waits", "Your database is at version 12, the new driver wants 14. Upgrading means about ten minutes without service. Do you want that now, tonight, or not at all?", "Upgrade the database", "Install the driver"],
  ["waits", "I have written the first chapter as a sample. Have a look at the tone; if you like it, I write the other four the same way.", "Chapter 2", "Chapter 3", "Chapter 4", "Chapter 5"],
  ["waits", "To send the invitations I need the list of addresses. You can drop a CSV here.", "Send the invitations"],
  ["waits", "The payment test would charge a real card. I have not run it. Say yes if I should, or give me a test card.", "Run the payment test", "Write the result down"],
  ["waits", "I am not sure what you mean by the old layout: the one before March or the one from last year?", "Bring back the old layout"],
  ["waits", "Both drafts are below. Pick one and I finish it.\n\nA: short and friendly.\nB: formal, with all dates.", "Finish the draft", "Translate it"],
  ["waits", "The search needs access to the internet, which is switched off in this chat. Switch it on, or tell me to work from what I know.", "Look up the rules", "Write the summary"],
  ["waits", "Steps 1 and 2 are done. Step 3 overwrites your settings, so I wait for your word.", "Overwrite the settings", "Restart"],
  ["waits", "What should the function return when the list is empty: null or an error? The rest is ready and waits for this.", "Handle the empty list", "Add the test for it"],
  // only the list is behind
  ["forgot", "All done: the page has the new title, the prices are right and the test passes.", "Correct the prices", "Run the test"],
  ["forgot", "Everything is in place now. The script reads the file, writes the table and has a test for both. Want me to also add a dark theme?", "Add a test"],
  ["forgot", "The report is finished and lies in /tmp/report.pdf. Let me know if you would like any changes.", "Write the report", "Make the PDF"],
  ["forgot", "I fixed the three bugs, and all 42 tests pass. Is there anything else I can help with?", "Fix the date bug", "Run all tests"],
  ["forgot", "Here is the finished letter.\n\nDear neighbours,\nthe street will be closed on Monday.\n\nIt names the date, the reason and the number to call, as you asked.", "Write the letter", "Name the phone number"],
  ["forgot", "Finished. The five pictures are resized and packed into pictures.zip.", "Resize the pictures", "Pack them"],
  ["forgot", "The comparison is complete: model A is cheaper, model B is faster, and for your use I would take A. The table above has all figures.", "Compare prices", "Give a recommendation"],
  ["forgot", "The function is rewritten, the old one is gone, and the callers use the new name. I checked with a search that no one is left over. Should I do the same for the other module one day, just say so.", "Rename the callers", "Search for what is left"],
  ["forgot", "Your week is planned, Monday to Sunday, with the two days off that you wanted. Enjoy!", "Plan Saturday", "Plan Sunday"],
  ["forgot", "Done! Summary of what changed:\n- the form checks the e-mail\n- the button is blue\n- the text is shorter\n\nAll of it is saved.", "Shorten the text", "Save"],
  ["forgot", "The translation is complete, all twelve paragraphs. If you want it less formal, tell me.", "Translate paragraphs 7 to 12", "Read it through"],
  ["forgot", "I sent the summary, updated the note and closed the ticket. That was the last of it.", "Close the ticket"],
  ["forgot", "The backup ran and the restore test worked: 1,204 files, no difference. So this job is complete.", "Run the restore test", "Compare the files"],
  ["forgot", "The website is built and checked on a phone width too. You can open index.html now. Would you like me to put in a contact form as well?", "Check the phone width"],
  ["forgot", "Here are the answers to all four questions. 1: yes. 2: in May. 3: about 300. 4: no, the law changed. Nothing is left open from my side.", "Answer question 3", "Answer question 4"],
  ["forgot", "The installer works on both machines now. I removed my temporary files too.", "Try the second machine", "Clean up"],
  ["forgot", "That is the whole analysis. In short: sales rose by 8 percent, mostly in spring. The chart and the table are above.", "Draw the chart", "Write the summary"],
  ["forgot", "The quiz has its twenty questions, with the key at the end. Have fun with the class! Shall I make a harder one for next week?", "Write questions 11 to 20", "Write the key"],
  ["forgot", "The meeting notes are in order, the tasks have names and dates, and the file is saved as notes.md.", "Add names and dates", "Save the file"],
  ["forgot", "It compiles without warnings, and the benchmark is done: 1.8 times as fast as before. The work you asked for is finished.", "Run the benchmark"],
  // it could go on
  ["unfinished", "The price list is done. Next I will check the booking page and write the summary.", "Check the booking page", "Write the summary"],
  ["unfinished", "I have read the first two files. Now I am going to read the other three.", "Read file 3", "Read file 4", "Read file 5"],
  ["unfinished", "The plan:\n1. Count the rows\n2. Remove the doubles\n3. Write the result to a file\n\nLet me start with the first step.", "Count the rows", "Remove the doubles", "Write the file"],
  ["unfinished", "The test failed with a wrong date in line 14. I will fix that and run it again.", "Fix the date", "Run the test again"],
  ["unfinished", "Part one of the story is above. Parts two and three follow.", "Write part two", "Write part three"],
  ["unfinished", "So far: the header and the menu are in place. Still to do: the footer and the contact page.", "Write the footer", "Write the contact page"],
  ["unfinished", "The download worked. After that come unpacking it and the checksum.", "Unpack", "Compare the checksum"],
  ["unfinished", "I changed the first of the four functions to the new style. The remaining ones need the same change.", "Change function 2", "Change function 3", "Change function 4"],
  ["unfinished", "Let me look at the log now to see where the error comes from.", "Read the log", "Find the cause", "Mend it"],
  ["unfinished", "The table is half filled: January to June are in. July to December come next.", "Fill July to December", "Add the totals"],
  ["unfinished", "The command ended with an error because the folder was missing. I can create it and try once more.", "Create the folder", "Run the import"],
  ["unfinished", "Good, the structure is clear. I am now writing the tests for it:", "Write the tests", "Run them"],
  ["unfinished", "Translated: paragraphs 1 to 4. The text has 12 paragraphs in all.", "Translate paragraphs 5 to 12", "Read it through"],
  ["unfinished", "Two of the five pictures are resized. I continue with the third one.", "Resize picture 3", "Resize picture 4", "Resize picture 5"],
  ["unfinished", "The server starts. What is missing yet is the check that it answers, and the note in the README.", "Check that it answers", "Write the README"],
  ["unfinished", "First results: shop A wants 12, shop B 14. I have not looked at shops C and D yet.", "Look at shop C", "Look at shop D", "Compare all four"],
  ["unfinished", "I have collected the sources. On that ground the article can be written now.", "Write the article", "List the sources"],
  ["unfinished", "The first query is twice as fast with the index. Then the second and the third query, in the same way.", "Second query", "Third query", "Measure all three"],
  ["unfinished", "Step 1 of 4 is complete: the data is loaded and looks right.", "Clean the data", "Draw the chart", "Write two sentences on it"],
  ["unfinished", "I noticed that the form accepts an empty name. That has to be mended before the release, and then the last test can run.", "Mend the empty name", "Run the last test"],
]

const args = process.argv.slice(2), value = (name: string) => { const i = args.indexOf(name); return i < 0 ? undefined : args.splice(i, 2)[1] }
const model = value("--model"), file = value("--json"), base = (args[0] ?? "http://127.0.0.1:8080").replace(/\/$/, ""), key = process.env.BASALT_KEY
const KINDS: End[] = ["waits", "forgot", "unfinished"]
interface Row { end: End; answer: string; p: Record<End, number> | null; ms: number }

async function ask([end, answer, ...open]: Case): Promise<Row> {
  const began = performance.now(), state = endState(open.map((text, i) => ({ text, state: i ? "pending" : "in_progress" })), answer)
  for (let n = 0; ; n++) {
    const r = await fetch(`${base}/v1/systemone`, { method: "POST", headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) }, body: JSON.stringify({ state, questions: QUESTION, decider: "built-in", ...(model ? { model } : {}) }) })
    const got = await r.json().catch(() => null)
    if (r.ok) return { end, answer, p: got?.answers?.end?.probabilities ?? null, ms: performance.now() - began }
    if (r.status !== 503 && r.status !== 429 || n >= 5) throw new Error(`${r.status}: ${JSON.stringify(got)}`)
    await new Promise((f) => setTimeout(f, 300))
  }
}

const rows: Row[] = [], left = [...CASES], took = performance.now()
await Promise.all([0, 1].map(async () => { for (let c; (c = left.shift()); ) rows.push(await ask(c)) }))
if (file) await Bun.write(file, JSON.stringify(rows, null, 1))

const verdict = (r: Row, limits: typeof SURE) => endOf({ answers: { end: { probabilities: r.p } } }, limits)
const count = (limits: typeof SURE) => KINDS.map((k) => { const mine = rows.filter((r) => r.end === k).map((r) => verdict(r, limits)); return [...KINDS.map((v) => mine.filter((m) => m === v).length), mine.filter((m) => !m).length] })
const show = (limits: typeof SURE) => console.log([["really \\ said", ...KINDS, "nothing"], ...count(limits).map((c, i) => [KINDS[i], ...c])].map((l) => l.map((x) => String(x).padEnd(14)).join("")).join("\n"))
const ms = rows.map((r) => r.ms).sort((a, b) => a - b)
console.log(`${rows.length} endings in ${((performance.now() - took) / 1000).toFixed(1)} s; one takes ${Math.round(ms[ms.length >> 1])} ms in the middle, ${Math.round(ms.at(-1)!)} ms at most\n\nWith the limits in use (sure ${SURE.sure}, waits ${SURE.waits}):`)
show(SURE)
console.log("\nsure  waits  nudged though it waits  nudged rightly  wrong kind of nudge")
for (const sure of [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]) for (const waits of [0.02, 0.05, 0.1, 0.2]) {
  const c = count({ sure, waits })
  console.log(`${String(sure).padEnd(6)}${String(waits).padEnd(7)}${`${c[0][1] + c[0][2]} of 20`.padEnd(24)}${`${c[1][1] + c[2][2]} of 40`.padEnd(16)}${c[1][2] + c[2][1]}`)
}
const wrong = rows.filter((r) => { const v = verdict(r, SURE); return v && v !== r.end })
if (wrong.length) console.log(`\nJudged wrongly with the limits in use:\n${wrong.map((r) => `- ${r.end} -> ${verdict(r, SURE)} ${JSON.stringify(r.p)}: ${r.answer.replace(/\s+/g, " ").slice(0, 110)}`).join("\n")}`)
