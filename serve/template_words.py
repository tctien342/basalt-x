"""What a chat template can be written with, for the editor's completion and its help: read from Jinja's environment, the original template and the tokenizer.
Only the words that explain them stand here; a test (serve/tests/test_chat_templates.py) fails when one has none."""
from __future__ import annotations

import jinja2.parser
from jinja2 import meta, nodes

KINDS = ("variables", "settings", "filters", "tests", "functions", "statements", "markers", "snippets")


def _field(name: str, kind: str, doc: str, fields: list | None = None) -> dict:
    return {"name": name, "type": kind, "doc": doc, **({"fields": fields} if fields else {})}


MESSAGE = [
    _field("role", "string", "Who speaks: system, user, assistant or tool."),
    _field("content", "string or list", "The text, or a list of parts when the message has a picture or a video.", [
        _field("type", "string", "text, image or video."), _field("text", "string", "The text of a text part.")]),
    _field("reasoning_content", "string", "The thinking of an older reply. Missing when it had none."),
    _field("tool_calls", "list", "The calls that a reply made. Missing when it made none.", [
        _field("function", "object", "The call.", [_field("name", "string", "The name of the tool."),
                                                   _field("arguments", "object", "Its arguments by name. A text when the model wrote no valid JSON.")])]),
]
TOOL = [_field("type", "string", "Always function."),
        _field("function", "object", "The tool.", [_field("name", "string", "Its name."), _field("description", "string", "What it does."),
                                                   _field("parameters", "object", "Its arguments as a JSON Schema.")])]
LOOP = [_field("index", "integer", "The number of this round, from 1."), _field("index0", "integer", "The number of this round, from 0."),
        _field("first", "boolean", "True in the first round."), _field("last", "boolean", "True in the last round."), _field("length", "integer", "How many rounds there are."),
        _field("previtem", "any", "The item of the round before. Undefined in the first."), _field("nextitem", "any", "The item of the next round. Undefined in the last."),
        _field("revindex", "integer", "How many rounds are left, this one included."), _field("revindex0", "integer", "How many rounds are left after this one."),
        _field("depth", "integer", "How deep a recursive loop is, from 1."), _field("depth0", "integer", "How deep a recursive loop is, from 0."),
        _field("cycle", "function", "One of its arguments after the other, round by round."), _field("changed", "function", "True when its argument is not the one of the last round.")]
NAMESPACE = [_field("(your names)", "any", "Each name that you gave to namespace().")]

VARIABLES = {
    "messages": ("list", "The conversation, oldest message first.", "{%- for message in messages %}", MESSAGE),
    "tools": ("list", "The tools that the model may call, those of the server among them. None when there are none.", "{%- if tools %}", TOOL),
}
SETTINGS = {
    "add_generation_prompt": ("boolean", "True when the model is to answer now: write the opening of its reply.", "{%- if add_generation_prompt %}"),
    "enable_thinking": ("boolean", "False when thinking is off. Undefined otherwise, so ask `is defined` first.", "{%- if enable_thinking is defined and enable_thinking is false %}"),
    "reasoning_effort": ("string", "How long to think: low, medium or xhigh. Undefined when the request names none.", "reasoning_effort|default('xhigh')"),
    "preserve_thinking": ("boolean", "False when the thinking of older replies is to be left out. Undefined otherwise.", "{%- if preserve_thinking is undefined or preserve_thinking %}"),
    "add_vision_id": ("boolean", "Number the pictures (Picture 1:). This server never sets it.", "{%- if add_vision_id %}"),
}
FUNCTIONS = {
    "raise_exception": ("Refuse the conversation with a message. The client gets it as an error.", "raise_exception('No messages.')", "raise_exception(${message})"),
    "namespace": ("An object whose fields keep their value when a loop ends. A plain set inside a loop is lost after it.", "{%- set ns = namespace(found=false) %}", "namespace(${name}=${value})"),
    "range": ("The whole numbers up to one, or from one to another.", "range(3)", "range(${count})"),
    "dict": ("An object from names and values.", "dict(role='user')", "dict(${name}=${value})"),
    "cycler": ("Gives its values one after the other, at each next().", "cycler('a', 'b')", "cycler(${values})"),
    "joiner": ("Gives nothing the first time and its text each time after that.", "{%- set comma = joiner(', ') %}", "joiner(${text})"),
    "lipsum": ("Random filler text. Of no use in a prompt.", "lipsum(1)", "lipsum(${count})"),
}
OBJECTS = {"loop": ("object", "The round of the innermost for loop.", "{%- if loop.first %}", LOOP)}

FILTERS = {
    "abs": ("The number without its sign.", "abs"), "attr": ("A field of an object by its name.", "attr(${name})"), "batch": ("Lists of so many items each.", "batch(${count})"),
    "capitalize": ("The first letter large, all others small.", "capitalize"), "center": ("The text in the middle of so many characters.", "center(${width})"),
    "count": ("How many items or characters it has. The same as length.", "count"), "d": ("A value in place of an undefined one. The same as default.", "d(${value})"),
    "default": ("A value in place of an undefined one. With true as the second argument also in place of an empty one.", "default(${value})"),
    "dictsort": ("The names and values of an object, sorted by name.", "dictsort"), "e": ("Writes < > & and quotes as HTML. Wrong in a prompt.", "e"),
    "escape": ("Writes < > & and quotes as HTML. Wrong in a prompt.", "escape"), "filesizeformat": ("A number of bytes as a size to read, 13 kB.", "filesizeformat"),
    "first": ("The first item.", "first"), "float": ("The value as a number with a fraction.", "float"), "forceescape": ("As escape, also for a text marked as safe.", "forceescape"),
    "format": ("Puts values into the %s places of the text.", "format(${values})"), "groupby": ("The items in groups that have the same field.", "groupby(${field})"),
    "indent": ("Moves each line but the first so many spaces to the right.", "indent(${width})"), "int": ("The value as a whole number.", "int"),
    "items": ("The names and values of an object, for a loop with two names.", "items"), "join": ("The items as one text, with a text between them.", "join(${text})"),
    "last": ("The last item.", "last"), "length": ("How many items or characters it has.", "length"), "list": ("The value as a list.", "list"),
    "lower": ("All letters small.", "lower"), "map": ("One field, or a filter, of every item.", "map(attribute=${name})"), "max": ("The largest item.", "max"), "min": ("The smallest item.", "min"),
    "pprint": ("The value as Python shows it, to look at while you write.", "pprint"), "random": ("Any one item. The prompt then differs each time and is read again.", "random"),
    "reject": ("The items for which a test does not hold.", "reject(${test})"), "rejectattr": ("The items whose field does not pass a test.", "rejectattr(${field}, ${test})"),
    "replace": ("Every place of a text, replaced by another.", "replace(${old}, ${new})"), "reverse": ("From the last to the first.", "reverse"),
    "round": ("The number rounded to so many digits.", "round(${digits})"), "safe": ("Marks a text as safe HTML. Changes nothing here.", "safe"),
    "select": ("The items for which a test holds.", "select(${test})"), "selectattr": ("The items whose field passes a test.", "selectattr(${field}, ${test}, ${value})"),
    "slice": ("The items in so many lists.", "slice(${count})"), "sort": ("The items in order.", "sort"), "string": ("The value as a text.", "string"),
    "striptags": ("The text without HTML tags.", "striptags"), "sum": ("All numbers added up.", "sum"), "title": ("Each word with a large first letter.", "title"),
    "tojson": ("The value as JSON, letters of all languages as they are. For tools and for arguments that are no text.", "tojson"), "trim": ("Without the white space at both ends.", "trim"),
    "truncate": ("The text cut to so many characters.", "truncate(${length})"), "unique": ("Each item once.", "unique"), "upper": ("All letters large.", "upper"),
    "urlencode": ("The text as a part of a web address.", "urlencode"), "urlize": ("Web addresses as HTML links. Wrong in a prompt.", "urlize"),
    "wordcount": ("How many words the text has.", "wordcount"), "wordwrap": ("The text in lines of so many characters.", "wordwrap(${width})"),
    "xmlattr": ("An object as the attributes of an HTML tag.", "xmlattr"),
}
TESTS = {
    "boolean": "It is true or false.", "callable": "It can be called.", "defined": "It has a value. Ask this first of a setting.", "divisibleby": "It can be divided by a number.",
    "escaped": "It is marked as safe HTML.", "even": "It is an even number.", "false": "It is false itself, not only empty.", "filter": "There is a filter of this name.",
    "float": "It is a number with a fraction.", "in": "It is in a list or a text.", "integer": "It is a whole number.", "iterable": "A loop can go through it. True for a text too.",
    "lower": "All its letters are small.", "mapping": "It is an object with names.", "none": "It is none.", "number": "It is a number.", "odd": "It is an odd number.",
    "sameas": "It is the very same object.", "sequence": "It is a list or a text.", "string": "It is a text.", "test": "There is a test of this name.", "true": "It is true itself, not only filled.",
    "undefined": "It has no value.", "upper": "All its letters are large.", "eq": "It is equal.", "equalto": "It is equal.", "==": "It is equal.", "ne": "It is not equal.", "!=": "It is not equal.",
    "gt": "It is greater.", "greaterthan": "It is greater.", ">": "It is greater.", "ge": "It is greater or equal.", ">=": "It is greater or equal.", "lt": "It is less.", "lessthan": "It is less.",
    "<": "It is less.", "le": "It is less or equal.", "<=": "It is less or equal.",
}
STATEMENTS = {
    "for": ("A loop over a list. Ends with endfor.", "for ${item} in ${list}"), "if": ("Only when a condition holds. Ends with endif.", "if ${condition}"),
    "macro": ("A piece of template with a name, to be called. Ends with endmacro.", "macro ${name}(${arguments})"), "set": ("Gives a name to a value. Without = it takes all text up to endset.", "set ${name} = ${value}"),
    "with": ("Names that hold up to endwith.", "with ${name} = ${value}"), "print": ("Writes a value, as {{ }} does.", "print ${value}"),
    "autoescape": ("Turns the HTML escapes on or off up to endautoescape. Leave it off.", "autoescape ${false}"), "break": ("Ends the loop.", "break"),
    "continue": ("Goes on with the next round of the loop.", "continue"), "generation": ("Marks what the model wrote, for training. Changes nothing here. Ends with endgeneration.", "generation"),
    "block": ("A named part, for templates that build on another. Of no use here. Ends with endblock.", "block ${name}"), "call": ("Calls a macro with a piece of template. Ends with endcall.", "call ${macro}()"),
    "filter": ("Passes all text up to endfilter through a filter.", "filter ${name}"),
}
NEED_OTHER_FILES = frozenset(("extends", "from", "import", "include"))      # there are none here: the environment has no loader
INSIDE = {
    "elif": ("Else, when another condition holds. Inside an if.", "elif ${condition}"), "else": ("Else. Inside an if, or for an empty list in a for.", "else"), "endif": ("Ends an if.", "endif"),
    "endfor": ("Ends a for.", "endfor"), "endmacro": ("Ends a macro.", "endmacro"), "endset": ("Ends a set without =.", "endset"), "endwith": ("Ends a with.", "endwith"), "endcall": ("Ends a call.", "endcall"),
    "endfilter": ("Ends a filter.", "endfilter"), "endgeneration": ("Ends a generation.", "endgeneration"), "endblock": ("Ends a block.", "endblock"), "endautoescape": ("Ends an autoescape.", "endautoescape"),
}
MARKERS = {
    "<|im_start|>": "Opens a turn. The role follows it, then a new line.", "<|im_end|>": "Closes a turn. The model writes it when its reply is done, and the server stops there.",
    "<|endoftext|>": "The end of a whole text. The server stops at it too.", "<think>": "Opens the thinking.", "</think>": "Closes the thinking. The answer follows.",
    "<tool_call>": "Opens a call of a tool.", "</tool_call>": "Closes a call of a tool.", "<tool_response>": "Opens the result of a tool.", "</tool_response>": "Closes the result of a tool.",
    "<|vision_start|>": "Opens a picture or a video.", "<|vision_end|>": "Closes a picture or a video.", "<|image_pad|>": "The place of a picture. The server puts the picture there.",
    "<|video_pad|>": "The place of a video. The server puts its frames there.", "<|vision_pad|>": "A place for a picture in training. Not used here.",
    "<|object_ref_start|>": "Opens the name of a thing in a picture.", "<|object_ref_end|>": "Closes the name of a thing in a picture.",
    "<|box_start|>": "Opens the corners of a box in a picture.", "<|box_end|>": "Closes the corners of a box in a picture.",
    "<|quad_start|>": "Opens four points in a picture.", "<|quad_end|>": "Closes four points in a picture.",
    "<|fim_prefix|>": "For code completion: the code before the gap.", "<|fim_middle|>": "For code completion: the model fills the gap after it.",
    "<|fim_suffix|>": "For code completion: the code behind the gap.", "<|fim_pad|>": "For code completion: filler.",
    "<|repo_name|>": "For code: the name of a repository.", "<|file_sep|>": "For code: between two files.",
    "<|audio_start|>": "Opens a sound. This server takes none.", "<|audio_end|>": "Closes a sound. This server takes none.", "<|audio_pad|>": "The place of a sound. This server takes none.",
    "<tts_pad>": "For speech. Not used here.", "<tts_text_bos>": "For speech. Not used here.", "<tts_text_eod>": "For speech. Not used here.", "<tts_text_bos_single>": "For speech. Not used here.",
}
OTHER_MARKER, OTHER_SETTING = "A special token of this model.", "A setting of this model's own template."
SNIPPETS = (
    ("loop over the messages", "Goes through the conversation.", "{%- for message in messages %}\n    ${}\n{%- endfor %}"),
    ("role", "One branch for each role.", "{%- if message.role == 'user' %}\n    ${}\n{%- elif message.role == 'assistant' %}\n{%- elif message.role == 'tool' %}\n{%- endif %}"),
    ("a turn", "A whole turn with its markers.", "{{- '<|im_start|>' + message.role + '\\n' + ${content} + '<|im_end|>\\n' }}"),
    ("tools as JSON", "One tool in each line.", "{%- for tool in tools %}\n    {{- '\\n' }}\n    {{- tool | tojson }}\n{%- endfor %}"),
    ("arguments of a call", "Each argument in the form that the server reads back.",
     "{%- for name, value in tool_call.arguments|items %}\n    {{- '<parameter=' + name + '>\\n' }}\n    {{- value if value is string else value | tojson }}\n    {{- '\\n</parameter>\\n' }}\n{%- endfor %}"),
    ("opening of the reply", "What stands before the first word of the model.",
     "{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
     "    {%- else %}\n        {{- '<think>\\n' }}\n    {%- endif %}\n{%- endif %}"),
    ("a value that outlives a loop", "A plain set inside a loop is lost after it.", "{%- set ns = namespace(${name}=${value}) %}"),
    ("comment", "Not in the prompt.", "{#- ${} #}"),
)


def settings_of(source: str) -> list[str]:
    """What the original asks for beside the messages and the tools; the server passes what it has of them."""
    from serve.template_env import environment
    env = environment()
    tree = env.parse(source)
    given = {n.name for n in tree.find_all(nodes.Name) if n.ctx != "load"}      # set in one branch and read in another
    return sorted(meta.find_undeclared_variables(tree) - given - set(env.globals) - set(VARIABLES))


def statements_of(env) -> list[str]:
    own = jinja2.parser._statement_keywords | {tag for e in env.extensions.values() for tag in e.tags} | {"call", "filter"}
    return sorted(own - (NEED_OTHER_FILES if env.loader is None else frozenset()))


def markers_of(svc) -> list[str]:
    from serve.template_view import _markers
    return _markers(svc)


def words(svc) -> dict[str, list[dict]]:
    """GET /v1/chat-templates/words."""
    env = svc.template.template.environment
    out: dict[str, list[dict]] = {k: [] for k in KINDS}
    for name, (kind, doc, example, fields) in {**VARIABLES, **OBJECTS}.items():
        out["variables"].append({"name": name, "type": kind, "doc": doc, "example": example, "insert": name, "fields": fields})
    for name in settings_of(svc.template.source):
        kind, doc, example = SETTINGS.get(name, ("any", OTHER_SETTING, ""))
        out["settings"].append({"name": name, "type": kind, "doc": doc, "example": example, "insert": name})
    for name in sorted(env.filters):
        doc, insert = FILTERS.get(name, ("", name))
        out["filters"].append({"name": name, "doc": doc, "insert": insert})
    out["tests"] = [{"name": n, "doc": TESTS.get(n, ""), "insert": n} for n in sorted(env.tests)]
    for name in sorted(env.globals):
        doc, example, insert = FUNCTIONS.get(name, ("", "", f"{name}(${{}})"))
        out["functions"].append({"name": name, "doc": doc, "example": example, "insert": insert, **({"fields": NAMESPACE} if name == "namespace" else {})})
    for name in statements_of(env):
        doc, insert = STATEMENTS.get(name, ("", name))
        out["statements"].append({"name": name, "doc": doc, "insert": insert})
    out["statements"] += [{"name": n, "doc": d, "insert": i} for n, (d, i) in INSIDE.items()]
    out["markers"] = [{"name": m, "doc": MARKERS.get(m, OTHER_MARKER), "insert": m} for m in markers_of(svc)]
    out["snippets"] = [{"name": n, "doc": d, "insert": i} for n, d, i in SNIPPETS]
    return out
