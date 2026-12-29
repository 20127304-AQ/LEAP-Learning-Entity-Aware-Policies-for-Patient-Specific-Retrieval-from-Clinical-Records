"""LEAP Portable UIT Package — pytest fixtures (synthetic data only)."""
import os
import pytest

# The tests create their own temporary data roots (several suites deliberately use the legacy TRACECAP_* names to test the
# fallback). Variables inherited from the user's shell (e.g. LEAP_DATA_ROOT set in ~/.bashrc on UIT, which would WIN over
# the tests' TRACECAP_* values) must never redirect test output into the real data root: drop them for the test session.
for _k in [k for k in os.environ if k.startswith(("LEAP_", "TRACECAP_"))]:
    os.environ.pop(_k)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


@pytest.fixture(scope="session")
def settings(tmp_path_factory):
    from leap import config
    d = tmp_path_factory.mktemp("dataroot")
    os.environ["TRACECAP_PROJECT_ROOT"] = ROOT
    os.environ["TRACECAP_DATA_ROOT"] = str(d)
    return config.load(os.path.join(ROOT, "configs", "research_manifest.yaml"), os.path.join(ROOT, "configs", "machine_local.yaml"))


@pytest.fixture(scope="session")
def smoke(settings, tmp_path_factory):
    from leap import checks
    return checks.synthetic_smoke(settings, str(tmp_path_factory.mktemp("syn")), quiet=True)
