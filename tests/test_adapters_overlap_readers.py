import pytest
from leap import checks, overlap, readers


def test_wrong_patient_adapter_rejected(tmp_path):
    r = checks.adapter_switching_synthetic(str(tmp_path))
    assert r["passed"], r


def test_overlap_flags_question_style_expression():
    idx = overlap.OverlapIndex(["What dose of aspirin was continued after the admission?"], ["aspirin"])
    assert idx.check("What dose of aspirin was continued after", 0.8)["flag"]
    assert not idx.check("aspirin", 0.8)["flag"]                       # short record entity equal to an answer
    assert not idx.check("dose of aspirin", 0.8, containment=False)["flag"]


def test_answer_extraction_rule():
    assert readers.extract_answer("reasoning\nFINAL ANSWER: 10 mg")["answer"] == "10 mg"
    assert readers.extract_answer("Just 10 mg daily.")["branch"] == "full_text"
    assert readers.extract_answer("   ")["branch"] == "empty"


def test_invalid_mcq_is_incorrect():
    s = readers.score_mcq("I am not sure", "B")
    assert s["invalid"] and s["correct"] == 0.0
    assert readers.score_mcq("B", "B")["correct"] == 1.0


def test_token_f1_squad_normalisation():
    assert readers.token_f1("The Aspirin.", "aspirin") == 1.0
