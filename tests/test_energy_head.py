"""Regression tests for src/energy_head.py (SchemaDecisionEnergy).

Contracts guarded (postmortem 2025-11-16, mirrored from
field/tests/test_s2_bridge.py):
- forced 1-candidate items must NOT be auto-trusted (softmax gives
  conf=1.0 there; the frozen tau_noul certificate refuses them)
- an ungrounded S1 pick escalates to s2_settle; a grounded confident
  S1 pick stays auto (no bag-of-words override of a correct fast pass)
- a valid anchored S2 proposal receives the -3.5 nats clamp
- calibration fits on a held-out split and freezes

Run: python -m pytest tests/test_energy_head.py -q
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.energy_head import (SchemaDecisionEnergy, ROUTE_AUTO,
                             ROUTE_NOUL, ROUTE_S2_SETTLE)

USER = ("Role definition:\n Inquirer: human seeking assistance\n "
        "Response assistant: AI\n Historical dialog data is as follows:\n "
        "Inquirer: I need earthquake data for my region")


def _tools():
    return [
        {"name": "Earthquakes",
         "description": "Get recent earthquakes near a location",
         "parameters": {"properties": {"latitude": {}, "longitude": {}}}},
        {"name": "Earthquake Availability Check",
         "description": "Check whether the earthquake endpoint is up",
         "parameters": {"properties": {}}},
        {"name": "Stock Screener",
         "description": "Screen equities by financial ratios",
         "parameters": {"properties": {"pe_ratio": {}}}},
    ]


def _fit_items():
    return [{"gold_tool": "Earthquakes", "user": USER,
             "tools": _tools()}]


def test_forced_single_candidate_never_auto_certified():
    head = SchemaDecisionEnergy()
    head.fit_calibration(_fit_items())
    # OOD: only an unrelated tool is offered; softmax would give 1.0
    v = head.decide(USER, [_tools()[2]],
                    {"Stock Screener": 1.0})
    assert v.abstain is True
    assert v.route == ROUTE_NOUL
    assert v.certified is False
    assert v.pred is None


def test_confident_grounded_s1_stays_auto():
    head = SchemaDecisionEnergy()
    head.fit_calibration(_fit_items())
    v = head.decide(USER, _tools(),
                    {"Earthquakes": 0.85,
                     "Earthquake Availability Check": 0.10,
                     "Stock Screener": 0.05})
    assert v.route == ROUTE_AUTO
    assert v.pred == "Earthquakes"
    assert v.certified is True
    assert v.s2_used is False


def test_ungrounded_s1_pick_escalates_and_settles_to_grounded():
    head = SchemaDecisionEnergy(w_schema=0.6)
    head.fit_calibration(_fit_items())
    # S1 picks Stock Screener (zero lexical grounding for earthquakes);
    # Earthquakes is strongly grounded -> schema conflict -> settle.
    v = head.decide(USER, _tools(),
                    {"Stock Screener": 0.50,
                     "Earthquakes": 0.30,
                     "Earthquake Availability Check": 0.20})
    assert v.route == ROUTE_S2_SETTLE
    assert v.pred == "Earthquakes"
    assert v.s1_pred == "Stock Screener"
    assert v.s2_used is True


def test_anchored_s2_proposal_clamp_wins_settle():
    head = SchemaDecisionEnergy()
    head.fit_calibration(_fit_items())
    v = head.decide(USER, _tools(),
                    {"Earthquake Availability Check": 0.46,
                     "Earthquakes": 0.44,
                     "Stock Screener": 0.10},
                    s2_proposal="Earthquakes")
    assert v.pred == "Earthquakes"
    assert v.s2_used is True


def test_calibration_freezes_tau_and_weight():
    head = SchemaDecisionEnergy()
    fit = _fit_items() * 4
    rows = [{"probs": {"Earthquakes": 0.9,
                       "Earthquake Availability Check": 0.05,
                       "Stock Screener": 0.05}}] * 4
    out = head.fit_calibration(fit, rows)
    assert head.calibrated is True
    assert "w_schema" in out and "tau_noul" in out
    assert head.tau_noul <= 0.0
