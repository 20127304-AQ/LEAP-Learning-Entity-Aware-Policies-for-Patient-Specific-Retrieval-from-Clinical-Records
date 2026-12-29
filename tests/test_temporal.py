import numpy as np
from leap import checks, temporal as T


def test_date_suite_explicit_rules():
    r = checks.date_parsing("explicit_v1")
    bad = [c for c in r["cases"] if not c["passed"]]
    assert r["passed"], bad


def test_missing_document_dates_never_match():
    assert checks.date_parsing("explicit_v1")["missing_dates_never_match"]


def test_dataset_date_format_is_used():
    ids, L = checks._links(checks.DOC_DATES, "forge")
    m_dmy, _ = T.question_mask("What changed after 05/02/2019?", ids, L, "dmy", "explicit_v1")   # 5 Feb
    m_mdy, _ = T.question_mask("What changed after 05/02/2019?", ids, L, "mdy", "explicit_v1")   # 2 May
    assert [i + 1 for i in np.flatnonzero(m_dmy)] == [2, 3, 4, 5, 7]
    assert [i + 1 for i in np.flatnonzero(m_mdy)] == [5, 7]


def test_no_date_no_mask():
    ids, L = checks._links(checks.DOC_DATES, "forge")
    m, info = T.question_mask("Which antihypertensive was prescribed?", ids, L, "dmy", "explicit_v1")
    assert m is None and not info["active"]


def test_mask_takes_question_only():
    import inspect
    sig = inspect.signature(T.question_mask)
    assert list(sig.parameters)[:1] == ["question"]
