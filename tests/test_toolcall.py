"""Regression tests for the TwIL/Granite tool-call parser.

Fixtures are built with chr(60) so the format is constructed, not typed —
the shape below is the one observed in wiring-v1 s2_rows.json and
probe-v3 toolcall_results.json. The think-trace guard is the wiring-v2
lesson: markup inside <think> must not parse.

Run: python -m pytest tests/test_toolcall.py -q
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.toolcall import (parse_calls, post_think, parse_gold,
                          resolve_canonical_tool, norm_name)

LT = chr(60)


def emit(name, **args):
    body = LT + "tool_call>" + chr(10) + LT + "function=" + name + ">"
    for k, v in args.items():
        body += (chr(10) + LT + "parameter=" + k + ">" + chr(10) + v
                 + chr(10) + LT + "/parameter>")
    body += (chr(10) + LT + "/function>" + chr(10) + LT + "/tool_call>"
             + chr(10) + LT + "/step>")
    return body


def test_single_call_parses():
    calls = parse_calls(emit("get_weather", city="Paris"))
    assert calls == [{"name": "get_weather", "args": {"city": "Paris"}}]


def test_multi_call_parses():
    text = emit("f_one", x="1") + chr(10) + emit("f_two", y="2")
    calls = parse_calls(text)
    assert [c["name"] for c in calls] == ["f_one", "f_two"]
    assert calls[1]["args"] == {"y": "2"}


def test_multiline_value_parses():
    calls = parse_calls(emit("f", code="line1" + chr(10) + "line2"))
    assert calls[0]["args"]["code"] == "line1" + chr(10) + "line2"


def test_no_call_returns_empty():
    assert parse_calls("just prose, no markup") == []


def test_think_trace_markup_does_not_leak():
    # the wiring-v2 failure: reasoning text containing example markup
    text = (LT + "think>" + chr(10) + "maybe " + LT + "function=foo>("
            + LT + "/think>" + chr(10) + emit("bar"))
    calls = parse_calls(post_think(text))
    assert [c["name"] for c in calls] == ["bar"]


def test_post_think_without_think_block_is_identity():
    t = emit("f")
    assert post_think(t) == t


# --- 2025-11-16 postmortem regressions: the [\w.-]+ grammar silently
# discarded valid emissions and truncated gold names (see toolcall.py
# module docstring). ---

def test_space_name_parses():
    calls = parse_calls(emit("Get Hot Products", max_price="100"))
    assert calls[0]["name"] == "Get Hot Products"
    assert calls[0]["args"]["max_price"] == "100"


def test_slash_and_dot_and_hyphen_names_parse():
    for name in ("/stock/get_research_and_development",
                 "CaseOutcomeAnalysis.predictOutcome",
                 "find-non-secure-pages"):
        calls = parse_calls(emit(name))
        assert calls[0]["name"] == name


def test_parenthesised_and_digit_first_name_parses():
    calls = parse_calls(emit("1 Hour / Minutely Forecast (Nowcast)",
                             time="now"))
    assert calls[0]["name"] == "1 Hour / Minutely Forecast (Nowcast)"


def test_parse_gold_dotted_prefixed_name():
    a = "[CaseOutcomeAnalysis.predictOutcome(case='guilty')]"
    tools = ["CaseOutcomeAnalysis.predictOutcome", "other_tool"]
    assert parse_gold(a, tools) == "CaseOutcomeAnalysis.predictOutcome"


def test_parse_gold_hyphenated_name():
    a = "[find-non-secure-pages(url='x')]"
    tools = ["find-non-secure-pages"]
    assert parse_gold(a, tools) == "find-non-secure-pages"


def test_parse_gold_parenthesised_name_resolves_canonically():
    a = "[1 Hour / Minutely Forecast (Nowcast)(latitude='1')]"
    tools = ["1 Hour / Minutely Forecast (Nowcast)", "Daily Forecast"]
    assert parse_gold(a, tools) == "1 Hour / Minutely Forecast (Nowcast)"


def test_parse_gold_truncated_name_recovers_against_tools():
    # the v1/v2 parse_gold regex produced gold='predictOutcome'; the
    # harness then scored the right answer wrong.
    a = "[predictOutcome(case='x')]"
    tools = ["CaseOutcomeAnalysis.predictOutcome", "other_tool"]
    assert parse_gold(a, tools) == "CaseOutcomeAnalysis.predictOutcome"


def test_parse_gold_free_parse_without_tools():
    assert parse_gold("[get_weather(city='Paris')]") == "get_weather"
    assert parse_gold("[1 Hour / Minutely Forecast (Nowcast)(t='x')]") \
        == "1 Hour / Minutely Forecast (Nowcast)"
    assert parse_gold("no bracket here") is None


def test_resolve_canonical_tool_prefix_noise_and_unanswerable():
    tools = ["Get Hot Products", "Daily Forecast"]
    canon, st = resolve_canonical_tool("please call Get Hot Products",
                                       tools)
    assert (canon, st) == ("Get Hot Products", "recovered")
    canon, st = resolve_canonical_tool("no such tool", tools)
    assert canon is None and st == "unanswerable"


def test_norm_name_strips_everything_non_alnum():
    assert norm_name("Get Hot-Products/2.0") == "gethotproducts20"


def test_emit_eval_parse_call_and_schemas_accept_full_names():
    from src.emit_eval import parse_call, tool_schemas
    c = parse_call("[Get Hot Products(max_price='100', "
                   "search_value='gadgets')]")
    assert c["name"] == "Get Hot Products"
    assert dict(c["args"])["max_price"] == "'100'"
    schemas = tool_schemas('"name": "Get Hot Products", "description": '
                           '"d", "parameters": {"properties": '
                           '{"max_price": {}, "search_value": {}}}')
    assert "Get Hot Products" in schemas
