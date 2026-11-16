"""TwIL/Granite tool-call emission parser - the antml scheme.

The format is verified against actual run artifacts (wiring-v1
s2_rows.json, probe-v3 toolcall_results.json): the model emits

    <tool_call>
      <function=name>
        <parameter=key>value
      </parameter>
    </function>
  </tool_call>
</step>

Think traces may contain example markup; callers must parse the
post-think region only (the wiring-v2 lesson: reasoning text
false-positives otherwise).

Name grammar (postmortem 2025-11-16): ToolACE tool names contain
spaces ("Get Hot Products"), slashes ("/stock/get_research_and_development"),
dots ("CaseOutcomeAnalysis.predictOutcome"), hyphens
("find-non-secure-pages"), digits first ("1 Hour / Minutely Forecast
(Nowcast)"), and even parenthesised suffixes. The pre-fix CALL_RE used
[\\w.-]+ which rejected spaces and slashes, silently discarding ~45% of
valid <think> emissions in depth-probe v1/v2/v3 and wiring-v1 as
format_valid=False; the pre-fix kernel parse_gold regex
([A-Za-z][A-Za-z0-9_ ]*?)\\( truncated gold names at '.', '-', '/', '('
and falsely marked 18-25% of answerable items unanswerable. Both are
fixed here and shared via norm_name / parse_gold /
resolve_canonical_tool so no kernel script needs its own copy.
"""
import re

CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>",
    re.S)
PARAM_RE = re.compile(
    r"<parameter=([^>\n]+)>\s*(.*?)\s*</parameter>", re.S)

_GOLD_BRACKET_RE = re.compile(r"\[([^\]]*)\]")
_PAREN_RE = re.compile(r"\(")


def norm_name(s):
    """Canonical comparison key: lowercase alphanumeric only. Used by every
    eval arm (depth_probe, wiring, headtohead) for pred==gold equality."""
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def parse_calls(text):
    """Emission text -> [{"name": str, "args": {k: v}}, ...]."""
    out = []
    for m in CALL_RE.finditer(text):
        name, body = m.group(1).strip(), m.group(2)
        args = {k.strip(): v.strip() for k, v in PARAM_RE.findall(body)}
        out.append({"name": name, "args": args})
    return out


def post_think(text):
    """The generation after the think block - the only region where
    calls may be parsed."""
    marker = '</think>'
    return text.rsplit(marker, 1)[-1] if marker in text else text


def _free_parse_name(body):
    """Best-effort `name(` extraction inside one bracketed call body.

    Names containing '(' itself (e.g. `... (Nowcast)(args)`) are resolved
    canonically against the offered tool list in parse_gold /
    resolve_canonical_tool; free parse takes the segment before the last
    arg-looking '('.

    The arg-list '(' is the LAST '(' whose interior looks like arguments
    (contains '=' or ',', or is empty). Falls back to the last '(' when no
    arg-looking interior exists. A paren-free body like `get_weather`
    returns the body itself."""
    if "(" not in body:
        return body.strip() or None
    idx = None
    for m in _PAREN_RE.finditer(body):
        close = body.find(")", m.end())
        inner = body[m.end():close if close != -1 else len(body)]
        if "=" in inner or "," in inner or inner.strip() == "":
            idx = m.start()
    if idx is None:
        idx = body.rfind("(")
    if idx is None or idx <= 0:
        return None
    name = body[:idx].strip()
    return name or None


def resolve_canonical_tool(raw_name, tool_names):
    """Resolve an emitted/extracted name against the offered tool list.

    Returns (canonical_name, status): 'exact' | 'recovered' | 'unanswerable'.
    'recovered' covers prefix-noise ("please call Get Hot Products") and
    suffix-truncated ("predictOutcome" -> "CaseOutcomeAnalysis.predictOutcome")
    names when exactly one offered tool matches."""
    gn = norm_name(raw_name)
    names = [str(t) for t in (tool_names or [])]
    for tn in names:
        if norm_name(tn) == gn:
            return tn, "exact"
    matches = [tn for tn in names
               if norm_name(tn).endswith(gn) or gn.endswith(norm_name(tn))
               or (len(gn) >= 4 and gn in norm_name(tn))]
    if len(matches) == 1:
        return matches[0], "recovered"
    return None, "unanswerable"


def parse_gold(answer_text, tool_names=None):
    """Gold tool name from an assistant turn like `[name(k=v, ...)]`.

    Canonical path: resolve against `tool_names` (the offered schema), which
    handles dots/hyphens/slashes/spaces and parenthesised names like
    `1 Hour / Minutely Forecast (Nowcast)`. Without a tool list, falls back
    to _free_parse_name on the first bracketed call."""
    m = _GOLD_BRACKET_RE.search(answer_text or "")
    if not m:
        return None
    body = m.group(1)
    if tool_names:
        names = sorted((str(t) for t in tool_names), key=len, reverse=True)
        for tn in names:
            if body.startswith(tn + "(") or body.startswith(tn + " ("):
                return tn
        head = body.split("(", 1)[0]
        canon, status = resolve_canonical_tool(head, names)
        if canon is not None:
            return canon
        free = _free_parse_name(body)
        if free is not None:
            canon, _ = resolve_canonical_tool(free, names)
            if canon is not None:
                return canon
        return free
    if tool_names is not None:
        return None
    return _free_parse_name(body)
