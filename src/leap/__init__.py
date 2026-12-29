"""LEAP Portable UIT Package (LEAP = Learning Entity-Aware Policies).

Patient-specific retrieval policies for longitudinal clinical QA — portable research code for a Slurm GPU server.
Paper: "LEAP: Learning Entity-Aware Policies for Patient-Specific Retrieval from Clinical Records".
One research manifest (scientific settings) + one machine profile (paths/resources).
No network access at runtime except the explicit `leap models download` command.

v0.5.0 renamed the project from TRACE-CAP to LEAP (rename only). Backward compatibility:
  * CLI `leap`; `trace-cap` stays installed as an alias of the same entry point;
  * Python package `leap`; `import tracecap` / `tracecap.<module>` resolve to the SAME module objects (shim);
  * environment LEAP_* wins; TRACECAP_* accepted as fallback (warning when both are set and differ), see envcompat;
  * identifiers that are hashed into or stored in existing artifacts keep their legacy bytes (CHANGELOG v0.5.0,
    "legacy identifier retained for artifact compatibility"): manifest_version `tracecap-research-1`, adapter metadata
    file `tracecap_adapter.json`, score-cache format `tracecap-score-cache-1`, system key `trace_cap` (CLI alias
    `leap`), and the label written into generated teacher outputs (LEGACY_LABEL).
"""
LABEL = "LEAP Portable UIT Package"
# Legacy identifier retained for artifact compatibility: written into generated teacher outputs (summary.json,
# entities.jsonl, policies.jsonl), whose file hashes form teacher_sha256 (adapter verification).
LEGACY_LABEL = "TRACE-CAP Portable UIT Package"
LEGACY_NAME = "tracecap"
__version__ = "0.5.0"
