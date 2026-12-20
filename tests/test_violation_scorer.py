"""Regression tests for violation-detection scoring and answer parsing."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nbc_benchmark.evaluation.scorer import (  # noqa: E402
    DEFAULT_GATED_RULES, RULE_GROUPS, aggregate_violation_detection, score_rule_group,
    score_violation_detection,
)
from nbc_benchmark.nbc_rules import rules as engine  # noqa: E402
from nbc_benchmark.llm_clients.base import _last_answer_object  # noqa: E402


def entry(rule="RD-AREA", target="bedroom_0", value=7.0, threshold=9.5, **kw):
    return {"rule_id": rule, "target": target, "value": value,
            "threshold": threshold, "compliant": False, **kw}


def response(*violations, overall=False):
    return {"raw": "", "error": None,
            "parsed": {"overall_compliant": overall, "violations_found": list(violations)}}


LEGAL = {"is_illegal": False, "mutations_applied": []}
ILLEGAL = {"is_illegal": True, "difficulty": "subtle", "mutations_applied": [
    {"rule_id": "FS-DOORWIDTH", "target": "door_2", "category": "fire_safety_egress",
     "mutated_value": 0.7, "threshold": 0.9}]}
GT = [entry("FS-DOORWIDTH", "door_2", 0.7, 0.9)]
PASSING = entry("RD-RATIO", "living_0", 1.38, 2.5, compliant=True)


@pytest.mark.parametrize("flag", [True, "true", "True"])
def test_entry_marked_compliant_is_not_a_violation(flag):
    s = score_violation_detection(LEGAL, response({**PASSING, "compliant": flag}), [])
    assert s["mutation_only_llm_says_illegal"] is False
    assert s["mutation_only_binary_correct"] is True
    assert s["mutation_only_false_positives"] == 0
    assert s["self_negated_entries"] == 1


def test_original_behaviour_is_still_reproducible():
    s = score_violation_detection(LEGAL, response(PASSING), [], count_self_negated=True)
    assert s["mutation_only_llm_says_illegal"] is True


def test_compliant_entry_earns_no_detection_credit():
    s = score_violation_detection(
        ILLEGAL, response(entry("FS-DOORWIDTH", "door_2", 0.7, 0.9, compliant=True)), GT)
    assert s["mutation_only_mutations_detected"] == 0
    assert s["strict_mutations_detected"] == 0
    assert s["mutation_only_binary_correct"] is False


@pytest.mark.parametrize("extra", [{}, {"compliant": None}])
def test_missing_compliant_field_still_counts(extra):
    v = entry("FS-DOORWIDTH", "door_2", 0.7, 0.9)
    del v["compliant"]
    s = score_violation_detection(ILLEGAL, response({**v, **extra}), GT)
    assert s["strict_mutations_detected"] == 1


def test_strict_matching_needs_the_right_door():
    s = score_violation_detection(ILLEGAL, response(entry("FS-DOORWIDTH", "door_5", 0.7, 0.9)), GT)
    assert s["mutation_only_mutations_detected"] == 1  # lenient: any door
    assert s["strict_mutations_detected"] == 0
    assert (s["strict_true_positives"], s["strict_flags"]) == (0, 1)


def test_strict_counts_duplicates_once_and_ignores_plan_level_targets():
    gt = [entry("VL-BATH-WINDOW", "bathrooms", 0, 1)]
    v = entry("VL-BATH-WINDOW", "plan", 0, 1)
    s = score_violation_detection({"is_illegal": True, "mutations_applied": []}, response(v, v), gt)
    assert (s["strict_true_positives"], s["strict_flags"]) == (1, 1)
    assert s["strict_exact_match"] is True


def test_gated_rules_do_not_drive_the_verdict():
    s = score_violation_detection(LEGAL, response(entry("VL-RATIO", "living_0", 0.01, 0.1)), [])
    assert s["mutation_only_llm_says_illegal"] is False
    assert s["strict_flags"] == 0


def test_value_check_is_only_a_diagnostic():
    s = score_violation_detection(LEGAL, response(entry(value=17.13, threshold=7.5)), [])
    assert s["mutation_only_llm_says_illegal"] is True  # the model's error stands
    assert s["value_checked_says_illegal"] is False
    # RD-RATIO is a maximum, so the direction flips.
    s = score_violation_detection(LEGAL, response(entry("RD-RATIO", "living_0", 3.1, 2.5)), [])
    assert s["value_checked_says_illegal"] is True


def test_unparsed_response_is_wrong_on_both_classes():
    bad = {"raw": "", "parsed": None, "error": "boom"}
    agg = aggregate_violation_detection(
        [score_violation_detection(LEGAL, bad, []), score_violation_detection(ILLEGAL, bad, GT)])
    assert agg["mutation_only"]["confusion_matrix"] == {"tp": 0, "tn": 0, "fp": 1, "fn": 1}
    assert agg["confusion_matrix"] == {"tp": 0, "tn": 0, "fp": 1, "fn": 1}
    assert agg["mutation_only"]["binary_accuracy"] == 0.0
    assert agg["strict"]["recall"] == 0.0


def test_strict_aggregate():
    a = score_violation_detection(ILLEGAL, response(GT[0], entry()), GT)
    b = score_violation_detection(LEGAL, response(), [])
    st = aggregate_violation_detection([a, b])["strict"]
    assert (st["precision"], st["recall"], st["f1_score"]) == (0.5, 1.0, 0.6667)
    assert st["exact_match_rate"] == 0.5


def test_parser_keeps_the_final_answer():
    text = ('{"overall_compliant": false, "violations_found": [{"rule_id": "RD-AREA"}]}\n'
            'Wait, rechecking {that}:\n{"overall_compliant": true, "violations_found": []}')
    assert _last_answer_object(text) == {"overall_compliant": True, "violations_found": []}
    assert _last_answer_object('{"a": 1} trailing') == {"a": 1}
    assert _last_answer_object("no json") is None


def test_rule_groups_cover_every_engine_rule_once():
    with open(engine.__file__, encoding="utf-8") as f:
        emitted = set(re.findall(r'rule_id="([A-Z-]+)"', f.read()))
    grouped = [r for group in RULE_GROUPS.values() for r in group]
    assert len(grouped) == len(set(grouped))
    assert set(grouped) | DEFAULT_GATED_RULES == emitted
    assert not set(grouped) & DEFAULT_GATED_RULES


def test_group_score_only_sees_its_own_rules():
    # The plan breaks only the door rule; the model flags the door and, wrongly, a room.
    r = response(entry("FS-DOORWIDTH", "door_2", 0.7, 0.9), entry("RD-AREA", "bedroom_0"))
    door = score_rule_group(ILLEGAL, r, GT, RULE_GROUPS["door"])
    nbc = score_rule_group(ILLEGAL, r, GT, RULE_GROUPS["nbc"])
    design = score_rule_group(ILLEGAL, r, GT, RULE_GROUPS["design"])
    assert (door["is_illegal"], door["mutation_only_binary_correct"]) == (True, True)
    assert (door["strict_true_positives"], door["strict_flags"]) == (1, 1)
    assert (nbc["is_illegal"], nbc["mutation_only_binary_correct"]) == (False, False)
    assert (nbc["strict_true_positives"], nbc["strict_flags"]) == (0, 1)
    assert (design["is_illegal"], design["mutation_only_binary_correct"]) == (False, True)


def test_unparsed_response_is_wrong_in_every_group():
    for rules in RULE_GROUPS.values():
        s = score_rule_group(LEGAL, {"raw": "", "error": "x", "parsed": None}, [], rules)
        assert s["mutation_only_binary_correct"] is False
