"""The other side of serve/template_box.py: a loop that compiles and renders chat templates in a process with limits. It is run as text, behind that of
serve/template_env.py, with nothing else of the server beside it. A message on either pipe is 8 bytes of length and so many bytes."""
import collections
import json
import sys
import traceback


def failed(template, exc) -> dict:
    """{kind, message, line}: `refused` for the template's own raise_exception, else `error`; the line of the source where it happened."""
    line = getattr(exc, "lineno", None)
    if line is None and template is not None:
        for frame, at in traceback.walk_tb(exc.__traceback__):
            if frame.f_code.co_filename == "<template>":
                line = template.get_corresponding_lineno(at)
    kind = "refused" if isinstance(exc, TemplateRequestError) else "syntax" if isinstance(exc, jinja2.exceptions.TemplateSyntaxError) else "error"
    text = getattr(exc, "message", None) or str(exc) or type(exc).__name__
    if isinstance(exc, MemoryError):
        text = "it needs too much memory"
    elif isinstance(exc, RecursionError):
        text = "it calls itself too often, or is nested too deeply"
    return {"kind": kind, "message": str(text)[:500], "line": line}


def message_of(frame, places: dict):
    """The message that a loop around this place is at: the innermost variable that is one of the messages."""
    found = [(int(name.split("_")[1]), places[id(value)]) for name, value in frame.f_locals.items()
             if name.startswith("l_") and name.split("_")[1].isdigit() and id(value) in places]
    return max(found)[1] if found else None


def rendered(template, job: dict) -> tuple[list, str]:
    """([[characters, line, message]] of each piece when the job asks for them, the prompt)."""
    given, most, out, rows, size = job["with"], job["most"], [], [], 0
    places = {id(m): i for i, m in enumerate(given.get("messages") or ()) if isinstance(m, dict)} if job.get("trace") else {}
    pieces = template.root_render_func(template.new_context(given))
    for piece in pieces:
        out.append(str(piece))
        size += len(piece)
        if size > most:
            raise ValueError(f"it writes more than {most:,} characters")
        if job.get("trace"):
            frame = pieces.gi_frame
            rows.append([len(piece), template.get_corresponding_lineno(frame.f_lineno), message_of(frame, places)])
    return rows, "".join(out)


def serve(inp, out) -> None:
    env, kept = environment(), collections.OrderedDict()
    while len(head := inp.read(8)) == 8:
        job = json.loads(inp.read(int.from_bytes(head, "big")))
        template, text, said = kept.get(job["sha"]), "", {}
        try:
            if template is None and job.get("source") is None:
                said = {"unknown": True}
            else:
                if template is None:
                    template = kept[job["sha"]] = env.from_string(job["source"])
                kept.move_to_end(job["sha"])
                while len(kept) > 16:
                    kept.popitem(last=False)
                if "with" in job:
                    said["pieces"], text = rendered(template, job)
        except Exception as exc:
            said, text = failed(template, exc), ""
        body = text.encode("utf-8", "surrogatepass")
        head = json.dumps(said).encode()
        out.write((8 + len(head) + len(body)).to_bytes(8, "big") + len(head).to_bytes(8, "big") + head + body)
        out.flush()
        del job, text, body


if __name__ == "__main__":
    serve(sys.stdin.buffer, sys.stdout.buffer)
