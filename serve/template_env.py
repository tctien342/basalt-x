"""The Jinja environment of a chat template: that of transformers' apply_chat_template. Jinja and the standard library alone: serve/template_box.py runs this text
in a process of its own too, so a template means the same in both."""
import json

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


class _Generation(Extension):
    """transformers' `{% generation %}` block (it marks the assistant's tokens for training masks): its body renders as
    it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def environment() -> ImmutableSandboxedEnvironment:
    def raise_exception(message):
        raise TemplateRequestError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _Generation])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env
