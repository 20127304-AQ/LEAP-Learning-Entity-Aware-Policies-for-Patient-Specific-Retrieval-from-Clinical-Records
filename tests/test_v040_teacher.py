"""v0.4.0 `trace-cap teacher generate`: prompts byte-identical to the frozen generator, the 4-phase port runs end to
end with a deterministic stub engine (local path, resume, export -> offload -> import rounds), Chat/DS rendering.
Synthetic data only; the stub engine is NOT a model (no result here is a teacher output)."""
import hashlib
import json
import os
import re
import types

import pytest

from leap import teacher_gen as TG

# sha256 of the frozen prompt templates (frozen stage-1 teacher + demo MAP/REDUCE), recorded for v0.4.0
FROZEN_BODY_SHA = {"teacher_prompts.py": "cb83d30453a3784a1d665fa07ac2741f9db87e2f1e07bb5169ba2fcc9ef068b6",
                   "cap_teacher_prompts.py": "6068a4c8455443dd6f1f14ec0c5176907fc008e0d3f9415ee78a18388eb7336f"}


def test_vendored_teacher_prompt_bodies_byte_identical():
    d = os.path.join(os.path.dirname(TG.__file__), "vendored")
    for f, sha in FROZEN_BODY_SHA.items():
        body = "\n".join(open(os.path.join(d, f), encoding="utf-8").read().split("\n")[2:])
        assert hashlib.sha256(body.encode()).hexdigest() == sha
    from leap.checks import vendored
    assert vendored()["passed"]


def test_template_hashes_recorded():
    h = TG.template_sha()
    assert set(TG.USED_TEMPLATES) <= set(h) and all(len(v) == 64 for v in h.values())
    assert h == TG.PROMPT_TEMPLATE_SHA256


def test_chat_ds_rendering_iso_headers(tmp_path):
    """Visit headers are rendered from visit_datetime (ISO in all datasets); month-day-year dates inside note text are
    passed through untouched (never parsed)."""
    from leap.vendored import cap_teacher_prompts as C
    v = {"visit_order": 1, "visit_datetime": "2138-06-07", "text": "Admission Date: [**2138-6-7**] seen 06/07/2138."}
    assert C.render_visit(v).startswith("[Visit 1 | 2138-06-07]\n") and "06/07/2138" in C.render_visit(v)
    v2 = {"visit_order": 2, "visit_datetime": "2161-01-12 00:00:00", "text": "x"}
    assert C.render_visit(v2).startswith("[Visit 2 | 2161-01-12 00:00]")


# ---------------------------------------------------------------- deterministic stub engine (tests only)
class FakeTok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "<BOS><User>" + msgs[0]["content"] + "<Assistant><think>\n"

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]


def fake_qtok(s, add_special_tokens=True):
    return {"input_ids": s.split() + ([0, 0] if add_special_tokens else [])}


class FakeLLM:
    def __init__(self):
        self.n_calls = 0

    @staticmethod
    def sampling_params_factory(**kw):
        return kw

    def respond(self, prompt, sp):
        if sp.get("stop") == ["</think>"]:
            return "Let me think about the record.", "stop"
        u = prompt
        if "window_summary" in u and "Respond with ONLY a JSON object" in u and "key_events" in u and "REDUCE" not in u \
                and "building a patient profile" not in u:
            return json.dumps({"window_summary": "The patient was seen and treated in these visits.",
                               "key_events": [{"date": "2020-01-01", "event": "visit"}],
                               "entities": [{"name": "aspirin", "type": "medication"}]}), "stop"
        if "building a patient profile" in u:
            ents = [{"name": f"entity number {i}", "type": "other"} for i in range(12)]
            return json.dumps({"background": "Adult patient followed for chronic problems in clinic.",
                               "main_problems": ["Hypertension reviewed at several visits with stable values."],
                               "key_hospital_course": " ".join(["The patient was followed and treated."] * 12),
                               "recent_status": "Stable at the latest visit.",
                               "key_dates": [{"date": "2020-01-01", "event": "first visit"}], "entities": ents}), "stop"
        if "list EVERY clinical mention" in u:
            lines = []
            for m in re.finditer(r"\[Visit (\d+) \|[^\]]*\]\n([^\[]*)", u):
                k, txt = m.group(1), m.group(2)
                for w in ("aspirin", "metformin", "lisinopril", "warfarin", "insulin", "furosemide", "atorvastatin",
                          "amoxicillin"):
                    if w in txt.lower():
                        lines.append(f"V{k} | confirmed | medication | {w} | {w}")
                for w in ("hypertension", "diabetes", "pneumonia", "anemia", "cellulitis"):
                    if w in txt.lower():
                        lines.append(f"V{k} | confirmed | diagnosis | {w} | {w}")
            return "\n".join(lines), "stop"
        if "numbered list of clinical concepts" in u:
            return "[]", "stop"
        if "=== Target entity ===" in u:
            ent = re.search(r"Entity: (.+?) \(", u).group(1)
            return json.dumps({"keywords": [ent], "search_trajectories": [ent], "question_expressions": [ent + " therapy"]}), "stop"
        return "unrecognised", "stop"

    def generate(self, prompts, sps, use_tqdm=False):
        out = []
        for p, sp in zip(prompts, sps):
            text = "".join(chr(c) for c in p["prompt_token_ids"])
            t, fr = self.respond(text, sp)
            self.n_calls += 1
            out.append(types.SimpleNamespace(prompt_token_ids=p["prompt_token_ids"],
                                             outputs=[types.SimpleNamespace(text=t, token_ids=list(range(len(t.split()))),
                                                                            finish_reason=fr)]))
        return out


@pytest.fixture()
def tworld(settings, tmp_path):
    pytest.importorskip("pydantic")          # the frozen MAP/REDUCE validators use pydantic (env `infer`)
    import copy
    from leap import synthetic
    synthetic.build(str(tmp_path))
    S = copy.deepcopy(settings)
    for k in ("datasets", "teacher", "adapters", "runs", "exchange", "manifests"):
        S.profile["paths"][k] = str(tmp_path / k)
    return S


def _engine(S, export=False, root=None):
    return TG.TeacherEngine(S, export=export, cache_root=root, tokenizer=FakeTok(), query_tokenizer=fake_qtok,
                            llm=None if export else FakeLLM())


def test_teacher_generate_local_resume_import(tworld, tmp_path):
    from leap.teacher import import_outputs, verify_outputs
    S = tworld
    out = str(tmp_path / "gen")
    E = _engine(S)
    r = TG.generate(S, "forge", ["900001"], out, engine=E)
    assert r["n_finished_now"] == 1 and r["n_failed"] == 0 and E.n_generated > 0
    info = verify_outputs(os.path.join(out, "900001"), "900001")
    assert info["n_entities"] > 0 and info["n_policies"] > 0
    done = json.load(open(os.path.join(out, "900001", "done.json")))
    assert done["prompt_template_sha256"] == {k: TG.PROMPT_TEMPLATE_SHA256[k] for k in TG.USED_TEMPLATES}
    assert done["model"] == S.model("teacher")["id"] and done["revision"] == S.model("teacher")["revision"]
    # resume: everything comes from the generation cache (keyed by prompt sha + decoding incl. seed)
    E2 = _engine(S)
    r2 = TG.generate(S, "forge", ["900001"], out, engine=E2, force=True)
    assert r2["n_finished_now"] == 1 and E2.n_generated == 0
    assert TG.generate(S, "forge", ["900001"], out, engine=_engine(S))["n_already_done"] == 1
    imp = import_outputs(S, "forge", out, ["900001"], S.path("datasets"), force=True)
    assert imp["n_imported"] == 1


def test_teacher_generate_export_rounds_equal_local(tworld, tmp_path):
    from leap.common import read_jsonl, write_jsonl
    from leap.exchange import import_results
    S = tworld
    local = str(tmp_path / "local")
    TG.generate(S, "forge", ["900001"], local, engine=_engine(S, root=str(tmp_path / "c1")))
    exp_out, cache2 = str(tmp_path / "exp"), str(tmp_path / "c2")
    llm, rounds = FakeLLM(), 0
    while True:
        E = _engine(S, export=True, root=cache2)
        S.profile["paths"]["exchange"] = str(tmp_path / f"exch{rounds}")
        r = TG.generate(S, "forge", ["900001"], exp_out, export=True, engine=E)
        if r["n_finished_now"] == 1:
            break
        assert r["n_pending"] == 1 and r["exported_batches"]
        for b in r["exported_batches"]:
            ex = json.load(open(os.path.join(b["batch_dir"], "EXPORT.json")))
            assert ex["prompt_format"] == "token_ids_no_special" and ex["engine"]["tensor_parallel_size"] == 2
            jobs = read_jsonl(os.path.join(b["batch_dir"], "jobs.jsonl"))
            res = []
            for j in jobs:                    # what `offload run` does, with the stub engine
                dec = dict(ex["decoding"], seed=j["seed"])
                t, fr = llm.respond(j["prompt"], dec)
                res.append({"job_id": j["job_id"], "prompt_sha256": j["prompt_sha256"], "text": t,
                            "n_prompt_tokens": len(j["prompt"]), "n_output_tokens": len(t.split()), "finish_reason": fr,
                            "model": ex["model"], "revision": ex["revision"]})
            write_jsonl(os.path.join(b["batch_dir"], "results.jsonl"), res)
            import_results(b["batch_dir"], cache2)
        rounds += 1
        assert rounds < 20
    assert 2 <= rounds <= 16
    for f in ("entities.jsonl", "policies.jsonl", "expressions.jsonl"):
        a = [{k: v for k, v in r.items()} for r in read_jsonl(os.path.join(local, "900001", f))]
        b = [{k: v for k, v in r.items()} for r in read_jsonl(os.path.join(exp_out, "900001", f))]
        assert a == b, f


@pytest.mark.parametrize("dataset", ["chat", "ds"])
def test_teacher_generate_chat_ds(tworld, tmp_path, dataset):
    from leap.data import load_questions
    S = tworld
    pid = sorted({q["pid"] for q in load_questions(S.path("datasets"), dataset)})[-1]
    r = TG.generate(S, dataset, [pid], str(tmp_path / dataset), engine=_engine(S))
    assert r["n_finished_now"] + r["n_failed"] == 1
