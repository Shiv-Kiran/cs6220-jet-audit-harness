"""Unit tests for reward/reward.py.

Run from the rl-training root:
    python -m unittest discover -s reward -v
"""
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward import reward  # noqa: E402

EVIDENCE = {
    "EV-0": json.dumps({
        "case": {
            "entry_id": "JE-B-012345",
            "user": "Fred",
            "entered": "2023-09-03 10:49:38 (Sun)",
            "lines": [["1000", "1234.50", "C", "Payment"]],
        },
        "user_profile": {"entries": 886, "user_share": "0.0123"},
        "largest_line_account": {"gl_account": "1000", "lines": 23},
    }),
}


def answer(p=0.8, verdict="audit_exception", claims=None, **extra):
    claims = [{"field": "user", "value": "Fred", "evidence_id": "EV-0"}] if claims is None else claims
    return json.dumps({
        "p_exception": p,
        "verdict": verdict,
        "risk_type": "unusual_user",
        "claims": claims,
        "reasoning": "short",
        **extra,
    })


def _reference_traceable(claim, evidence):
    """Independent reference traceability rule (numeric tolerance 0.006, case-insensitive substring)."""
    text = evidence.get(claim["evidence_id"])
    if text is None:
        return False
    value = claim["value"].strip().replace(",", "")
    if re.fullmatch(r"-?\d+(\.\d+)?", value):
        return any(abs(float(n) - float(value)) < 0.006 for n in re.findall(r"-?\d+(?:\.\d+)?", text))
    return value.lower() in text.lower()


class BrierReward(unittest.TestCase):
    def test_exact_values(self):
        self.assertAlmostEqual(reward.score(answer(p=1.0), EVIDENCE, 1).reward, 1.0)
        self.assertAlmostEqual(reward.score(answer(p=0.3), EVIDENCE, 0).reward, 0.91)
        self.assertAlmostEqual(reward.score(answer(p=0.3), EVIDENCE, 1).reward, 0.51)
        self.assertAlmostEqual(reward.score(answer(p=0), EVIDENCE, 1).reward, 0.0)

    def test_proper_scoring_rule(self):
        grid = [i / 20 for i in range(21)]
        for q in (0.05, 0.3, 0.5, 0.85):
            expected = {
                p: q * reward.score(answer(p=p), EVIDENCE, 1).reward
                + (1 - q) * reward.score(answer(p=p), EVIDENCE, 0).reward
                for p in grid
            }
            self.assertAlmostEqual(max(expected, key=expected.get), round(q * 20) / 20)

    def test_constant_baseline(self):
        self.assertAlmostEqual(reward.constant_baseline(0.3), 0.79)
        q = 0.3
        self.assertAlmostEqual(
            q * reward.score(answer(p=q), EVIDENCE, 1).reward
            + (1 - q) * reward.score(answer(p=q), EVIDENCE, 0).reward,
            reward.constant_baseline(q),
        )

    def test_bounds(self):
        for p in (0, 0.2, 0.5, 1):
            for label in (0, 1):
                for claims in (None, [{"field": "x", "value": "absent", "evidence_id": "EV-0"}]):
                    r = reward.score(answer(p=p, claims=claims), EVIDENCE, label).reward
                    self.assertTrue(-reward.UNTRACEABLE_PENALTY <= r <= 1.0)
        self.assertGreater(-reward.UNTRACEABLE_PENALTY, reward.FORMAT_PENALTY)


class Format(unittest.TestCase):
    def assertFormatFails(self, text):
        s = reward.score(text, EVIDENCE, 1)
        self.assertFalse(s.format_ok, text)
        self.assertEqual(s.reward, reward.FORMAT_PENALTY)
        self.assertIsNone(s.p)

    def test_think_block_and_fence_accepted(self):
        for text in (
            "<think>\nweekend rate is high\n</think>\n\n" + answer(),
            "```json\n" + answer() + "\n```",
            "<think></think>```\n" + answer() + "```",
            "  \n" + answer() + "\n",
        ):
            s = reward.score(text, EVIDENCE, 1)
            self.assertTrue(s.format_ok, text)
            self.assertAlmostEqual(s.reward, 1 - 0.2 ** 2)

    def test_surrounding_prose_rejected(self):
        self.assertFormatFails("Here is my finding: " + answer())
        self.assertFormatFails(answer() + "\nI hope this helps.")
        self.assertFormatFails(answer() + answer())
        self.assertFormatFails("")
        self.assertFormatFails("<think>never closed " + answer())

    def test_probability_checks(self):
        for p in (-0.1, 1.2, "0.4", True, None):
            self.assertFormatFails(answer(p=p))
        self.assertFormatFails(answer().replace('"p_exception": 0.8', '"p_exception": NaN'))
        self.assertFormatFails(answer().replace('"p_exception": 0.8', '"p_exception": Infinity'))
        self.assertTrue(reward.score(answer(p=1), EVIDENCE, 1).format_ok)

    def test_schema(self):
        self.assertFormatFails(answer(verdict="exception"))
        self.assertFormatFails(answer(claims=[]))
        self.assertFormatFails(answer(claims=[{"field": "user", "value": "Fred", "evidence_id": "EV-0"}] * 6))
        self.assertFormatFails(answer(claims=[{"field": "user", "value": 886, "evidence_id": "EV-0"}]))
        self.assertFormatFails(answer(claims=["Fred"]))
        self.assertFormatFails(answer(risk_type="fraud"))
        self.assertFormatFails(answer(risk_type=["timing", "unusual_user"]))
        self.assertFormatFails(answer(verdict=["audit_exception"]))
        self.assertFormatFails(answer(verdict={"v": 1}))
        self.assertFormatFails(json.dumps([json.loads(answer())]))
        no_optional = json.loads(answer())
        del no_optional["risk_type"], no_optional["reasoning"]
        self.assertTrue(reward.score(json.dumps(no_optional), EVIDENCE, 1).format_ok)


class Traceability(unittest.TestCase):
    def test_traceable_claims_have_no_penalty(self):
        claims = [
            {"field": "user", "value": "fred", "evidence_id": "EV-0"},
            {"field": "amount", "value": "1,234.50", "evidence_id": "EV-0"},
            {"field": "share", "value": "0.0123", "evidence_id": "EV-0"},
            {"field": "lines", "value": "23", "evidence_id": "EV-0"},
        ]
        s = reward.score(answer(claims=claims), EVIDENCE, 1)
        self.assertEqual(s.untraceable, 0)
        self.assertAlmostEqual(s.reward, 1 - 0.2 ** 2)

    def test_untraceable_claim_is_penalised_once(self):
        bad = [
            {"field": "user", "value": "Max", "evidence_id": "EV-0"},
            {"field": "lines", "value": "999", "evidence_id": "EV-0"},
            {"field": "lines", "value": "23", "evidence_id": "MISSING"},
        ]
        s = reward.score(answer(p=1.0, claims=bad), EVIDENCE, 1)
        self.assertEqual(s.untraceable, 3)
        self.assertAlmostEqual(s.reward, 1.0 - reward.UNTRACEABLE_PENALTY)

    def test_verbatim_text_with_commas(self):
        ev = {"EV-0": '{"lines":[["1600","429.83","D","Garden Shears"]],"user":"Fred"}'}
        ok = [
            {"field": "lines", "value": '["1600","429.83","D","Garden Shears"]', "evidence_id": "EV-0"},
            {"field": "lines", "value": '["1600", "429.83", "D", "Garden Shears"]', "evidence_id": "EV-0"},
        ]
        rewritten = [
            {"field": "lines", "value": "['1600','429.83','D','Garden Shears']", "evidence_id": "EV-0"},
            {"field": "lines", "value": '[["1600","429.83","D","Garden Shears"],["1100"]]', "evidence_id": "EV-0"},
        ]
        self.assertTrue(all(reward.traceable(c, ev) for c in ok))
        self.assertFalse(any(reward.traceable(c, ev) for c in rewritten))

    def test_matches_reference_rule(self):
        claims = [
            {"field": "f", "value": v, "evidence_id": e}
            for v, e in [
                ("Fred", "EV-0"),
                ("1,234.50", "EV-0"),
                ("1234.5", "EV-0"),
                ("0.01", "EV-0"),
                ("24", "EV-0"),
                ("Sun", "EV-0"),
                ("Monday", "EV-0"),
                ("23", "MISSING"),
            ]
        ]
        for c in claims:
            self.assertEqual(reward.traceable(c, EVIDENCE), _reference_traceable(c, EVIDENCE), c)

    def test_unknown_evidence_id_is_untraceable(self):
        c = {"field": "user", "value": "Fred", "evidence_id": "UNKNOWN"}
        self.assertFalse(reward.traceable(c, EVIDENCE))
        s = reward.score(answer(p=1.0, claims=[c]), EVIDENCE, 1)
        self.assertEqual(s.untraceable, 1)
        self.assertAlmostEqual(s.reward, 1.0 - reward.UNTRACEABLE_PENALTY)


if __name__ == "__main__":
    unittest.main()
