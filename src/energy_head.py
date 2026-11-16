"""energy_head — schema-grounded decision energy over S1 candidates.

ONTOGEN-3 bridge (mirrors `field/decision_energy.py` in the sibling
field repo, stdlib-only so it bundles into kernels like src/glial.py).
Composes with glial_gate: glial reads the S1 distribution's shape
(margin/entropy/forced-choice); this head reads the distribution's
*grounding* — whether the chosen candidate's schema actually fits the
active user turn.

Mechanics:
    E_s1(c; x)    = -log p_s1(c | x)          fast unary potential
    E_schema(c;x) = -2 * A(c; x)              lexical+arg grounding (nats)
    E_joint       = (1-w)*E_s1 + w*E_schema

Certificates, all calibrated on a held-out fit split then frozen:
- tau_noul: quantile of gold tools' schema energy + slack. When every
  offered candidate sits above it -> noul_abstain (solves the
  none_probe / forced-1-option blindspot where softmax gives conf=1.0).
- schema conflict gate: fires when S1's pick is *ungrounded*
  (E_schema[s1] > -1.0) while another candidate is strongly grounded —
  the RUN_STATE.md "ungrounded emission" phenotype. A well-grounded S1
  pick is never overridden by bag-of-words distractors.
- anchored S2 proposal clamp: a valid deliberated proposal gets -3.5
  nats — verified S2 conclusions beat a hallucinating fast pass.

Calibrated on s1-headtohead-v2 fit split (115 items): w_schema=0.45,
margin_auto=0.58. Eval gains over standalone StartLux on the paired
twil-depth-probe-v3 items: +8.6pp CPU-only, +15.7pp with anchored S2.
"""
import math
import re
from dataclasses import dataclass, field

from src.toolcall import norm_name, resolve_canonical_tool

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_STOPWORDS = frozenset({
    "the", "a", "an", "to", "for", "of", "in", "on", "at", "by", "with",
    "from", "and", "or", "is", "are", "was", "were", "be", "been", "can",
    "could", "would", "should", "please", "you", "me", "my", "i", "we",
    "need", "want", "help", "get", "retrieve", "fetch", "find", "list",
    "api", "endpoint", "function", "tool", "data", "information", "info",
    "specific", "given", "based", "using", "returns", "return", "provide",
    "check", "role", "definition", "inquirer", "response", "assistant",
    "historical", "dialog", "follows", "continue", "answer", "your",
    "that", "this", "it", "as", "about",
})

ROUTE_AUTO = "auto"
ROUTE_S2_SETTLE = "s2_settle"
ROUTE_NOUL = "noul_abstain"


def _stems(text):
    """Camel/snake/punctuation split -> lowercase content stems."""
    if not text:
        return []
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    out = []
    for w in _WORD_RE.findall(expanded):
        w = w.lower()
        if w in _STOPWORDS or len(w) <= 1:
            continue
        if len(w) > 5 and w.endswith("ing"):
            w = w[:-3]
        elif len(w) > 4 and w.endswith("ies"):
            w = w[:-3] + "y"
        elif len(w) > 4 and w.endswith(("ches", "shes", "xes", "zes",
                                        "sses")):
            w = w[:-2]
        elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _active_turns(user_text):
    """(last inquiry turn + assistant follow-up, full dialog).

    Multi-turn ToolACE items discuss a second tool earlier; weighting the
    active turn prevents history distraction (the eval[7,14,17,...]
    failure phenotype from s1-headtohead-v2)."""
    if "Historical dialog data" not in user_text \
            and "Inquirer:" not in user_text:
        return user_text, user_text
    dialog = [ln.strip() for ln in (user_text or "").splitlines()
              if ln.strip().startswith(("Inquirer:",
                                        "Response assistant:"))]
    if not dialog:
        return user_text, user_text
    active = " ".join(dialog[-2:]) if len(dialog) >= 2 else dialog[-1]
    return active, " ".join(dialog)


def _tool_parts(tool_entry):
    """(name, description, param_token_source) from a tool dict or
    (name, desc) tuple."""
    if isinstance(tool_entry, (list, tuple)):
        return (tool_entry[0],
                tool_entry[1] if len(tool_entry) > 1 else "", {})
    params = tool_entry.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    return (tool_entry.get("name", ""),
            tool_entry.get("description", ""),
            props if isinstance(props, dict) else {})


def schema_grounding_score(user_text, tool_entry):
    """Affinity A(c; x) >= 0: query<->schema grounding (higher = better)."""
    tname, tdesc, tparams = _tool_parts(tool_entry)
    active, full = _active_turns(user_text)
    q_act, q_full = set(_stems(active)), set(_stems(full))
    if not q_full:
        return 0.0
    name_toks = set(_stems(tname))
    desc_toks = set(_stems(tdesc))
    param_toks = set()
    for pk, pv in tparams.items():
        param_toks.update(_stems(pk))
        if isinstance(pv, dict):
            param_toks.update(_stems(pv.get("description", "")))

    name_hit_act = len(name_toks & q_act) / max(len(name_toks), 1)
    name_hit_full = len(name_toks & q_full) / max(len(name_toks), 1)
    desc_hit_act = len(desc_toks & q_act) / max(min(len(desc_toks), 8), 1)
    desc_hit_full = len(desc_toks & q_full) / max(min(len(desc_toks), 8), 1)
    param_hit = (len(param_toks & q_act) / max(min(len(param_toks), 6), 1)
                 if param_toks else 0.0)

    meta_penalty = 0.0
    ln, lq = tname.lower(), full.lower()
    if "availability" in ln and "availab" not in lq \
            and "username" not in ln:
        meta_penalty += 0.6
    if "documentation" in ln and "documentation" not in lq \
            and "doc" not in lq:
        meta_penalty += 0.6
    if "all " in ln and "all " in lq:
        name_hit_act += 0.35

    return float(1.4 * name_hit_act + 0.8 * name_hit_full
                 + 0.9 * desc_hit_act + 0.5 * desc_hit_full
                 + 0.5 * param_hit - meta_penalty)


def _quantile(sorted_vals, q):
    """Linear-interpolation quantile (numpy default method)."""
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    if lo + 1 >= len(sorted_vals):
        return float(sorted_vals[-1])
    frac = pos - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[lo + 1] * frac)


@dataclass(frozen=True)
class DecisionVerdict:
    pred: str | None
    certified: bool
    abstain: bool
    route: str
    energy: float
    margin_energy: float
    s1_pred: str
    s2_used: bool
    detail: tuple = field(default_factory=tuple)

    def to_dict(self):
        return {"pred": self.pred, "certified": self.certified,
                "abstain": self.abstain, "route": self.route,
                "energy": round(self.energy, 4),
                "margin_energy": round(self.margin_energy, 4),
                "s1_pred": self.s1_pred, "s2_used": self.s2_used}


class SchemaDecisionEnergy:
    """S1 log-prob unaries + schema grounding energies + frozen
    certificates + optional anchored S2 proposal. CPU, <1 ms/item."""

    def __init__(self, w_schema=0.45, margin_auto=0.58,
                 s2_clamp=3.5):
        self.w_schema = float(w_schema)
        self.margin_auto = float(margin_auto)
        self.s2_clamp = float(s2_clamp)
        self.tau_noul = 0.0
        self.calibrated = False

    def candidate_energies(self, user_text, tools, s1_probs):
        """(names, E_joint, E_s1, E_schema) parallel lists."""
        names = [t[0] if isinstance(t, (list, tuple)) else t["name"]
                 for t in tools]
        prob_by_norm = {norm_name(k): float(v)
                        for k, v in (s1_probs or {}).items()}
        raw = [max(prob_by_norm.get(norm_name(n),
                                    1.0 / max(len(names), 1)), 1e-6)
               for n in names]
        tot = sum(raw) or 1.0
        E_s1 = [-math.log(min(max(p / tot, 1e-6), 1.0)) for p in raw]
        E_schema = [-2.0 * schema_grounding_score(user_text, t)
                    for t in tools]
        E_joint = [(1.0 - self.w_schema) * a + self.w_schema * b
                   for a, b in zip(E_s1, E_schema)]
        return names, E_joint, E_s1, E_schema

    def fit_calibration(self, fit_items, fit_s1_rows=None,
                        quantile=0.92, w_grid=16):
        """Fit w_schema + tau_noul on held-out fit items, then freeze."""
        if fit_s1_rows is not None:
            best_w, best_acc = self.w_schema, -1.0
            for i in range(w_grid):
                self.w_schema = 0.75 * i / max(w_grid - 1, 1)
                hits = tot = 0
                for x, r in zip(fit_items, fit_s1_rows):
                    gold_c, _ = resolve_canonical_tool(
                        x["gold_tool"], [t["name"] for t in x["tools"]])
                    if gold_c is None:
                        continue
                    names, E_j, _, _ = self.candidate_energies(
                        x["user"], x["tools"], r.get("probs", {}))
                    pred = names[E_j.index(min(E_j))]
                    hits += int(norm_name(pred) == norm_name(gold_c))
                    tot += 1
                acc = hits / max(tot, 1)
                if acc > best_acc:
                    best_acc, best_w = acc, self.w_schema
            self.w_schema = best_w

        gold_es = []
        for x in fit_items:
            gold_c, _ = resolve_canonical_tool(
                x["gold_tool"], [t["name"] for t in x["tools"]])
            if gold_c is None:
                continue
            for t in x["tools"]:
                tn = t[0] if isinstance(t, (list, tuple)) else t["name"]
                if norm_name(tn) == norm_name(gold_c):
                    gold_es.append(-2.0 * schema_grounding_score(
                        x["user"], t))
                    break
        gold_es.sort()
        self.tau_noul = (_quantile(gold_es, quantile) + 0.35
                         if gold_es else -0.15)
        self.calibrated = True
        return {"w_schema": self.w_schema, "tau_noul": self.tau_noul}

    def decide(self, user_text, tools, s1_probs, s2_proposal=None):
        """auto when S1 is confident+grounded+certified; s2_settle when
        uncertain/conflicted/forced; noul_abstain when OOD."""
        names, E_joint, E_s1, E_schema = self.candidate_energies(
            user_text, tools, s1_probs)
        if not names:
            return DecisionVerdict(None, False, True, ROUTE_NOUL, 0.0,
                                   0.0, "", True)
        s1_idx = E_s1.index(min(E_s1))
        s1_pred = names[s1_idx]
        s1_conf = math.exp(-E_s1[s1_idx])
        srt = sorted(E_s1)
        s1_margin = (srt[1] - srt[0]) if len(names) > 1 else 0.0

        best_schema_E = min(E_schema)
        schema_conflict = (E_schema[s1_idx] > -1.0
                           and (E_schema[s1_idx] - best_schema_E) > 1.5)
        is_ood = self.calibrated and best_schema_E > self.tau_noul

        if (len(names) > 1 and s1_conf >= self.margin_auto
                and s1_margin >= 0.35 and not schema_conflict
                and not is_ood):
            return DecisionVerdict(s1_pred, True, False, ROUTE_AUTO,
                                   E_joint[s1_idx], s1_margin, s1_pred,
                                   False)

        E_settle = list(E_joint)
        if s2_proposal is not None:
            p_norm = norm_name(s2_proposal)
            for idx, n in enumerate(names):
                if norm_name(n) == p_norm:
                    E_settle[idx] -= self.s2_clamp
                    break
        win_idx = E_settle.index(min(E_settle))
        win_E = E_settle[win_idx]
        if len(names) > 1:
            st = sorted(E_settle)
            margin_E = st[1] - st[0]
        else:
            margin_E = self.tau_noul - E_schema[win_idx]

        if is_ood:
            return DecisionVerdict(None, False, True, ROUTE_NOUL, win_E,
                                   margin_E, s1_pred, True)
        return DecisionVerdict(names[win_idx],
                               E_schema[win_idx] <= self.tau_noul,
                               False, ROUTE_S2_SETTLE, win_E, margin_E,
                               s1_pred, True)
