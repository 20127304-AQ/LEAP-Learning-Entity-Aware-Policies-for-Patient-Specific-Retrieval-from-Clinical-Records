# Vendored frozen modules (bodies unmodified)

| file | origin | body sha256 (everything after the 2 header lines) |
|---|---|---|
| temporal.py | frozen TRACE-Lite / LEAP preflight module (internal) | `9f21cf84e4d381c8d896c30c4c02fc222da08ff9662d6f392cf3e8f0bf1b2d78` |
| links.py | frozen TRACE-Lite / LEAP preflight module (internal) | `eaa519f6f3c3a0b1a9a9d642309f8d02364d22f4b1513f91077619312a61d8ab` |
| sections.py | frozen TRACE-Lite / LEAP preflight module (internal) | `71928109851652927f7daad770dde0474a1d2df373b7722e0917e64a1e2bb727` |
| teacher_prompts.py | frozen TRACE demo teacher prompts (MAP/REDUCE summary prompts, validators; used unchanged by the frozen CAP teacher) | `cb83d30453a3784a1d665fa07ac2741f9db87e2f1e07bb5169ba2fcc9ef068b6` |
| cap_teacher_prompts.py | frozen TRACE-CAP teacher prompts (MENTION/MERGE/POLICY, parsers, validators) | `6068a4c8455443dd6f1f14ec0c5176907fc008e0d3f9415ee78a18388eb7336f` |

Headers were rewritten in v0.3.0 to remove internal paths; bodies are byte-identical to v0.2.0 (`leap check vendored`).

v0.4.0: `teacher_prompts.py` and `cap_teacher_prompts.py` added for `leap teacher generate` (bodies byte-identical to the frozen generator's prompt modules; `teacher_prompts.py` imports pydantic, available in the `infer` environment).
