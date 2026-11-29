"""Tests run against real models and real signal processing; anything whose weights are missing is skipped, not faked.

Each run gets a throwaway AEGIS_HOME (keys, registry, jobs) but reuses already-downloaded weights."""
import os
import pathlib
import tempfile

import pytest

_real = pathlib.Path(os.environ.get("AEGIS_HOME", pathlib.Path.home() / ".aegisshield"))
_tmp = pathlib.Path(tempfile.mkdtemp(prefix="aegis-test-"))
if (_real / "models").is_dir():
    (_tmp / "models").symlink_to(_real / "models")
os.environ["AEGIS_HOME"] = str(_tmp)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs an optimisation or a large model (seconds to minutes on CPU)")


def need(*keys):
    from aegis.models import registry
    missing = [k for k in keys if not registry.is_installed(k)]
    return pytest.mark.skipif(bool(missing), reason=f"engine(s) not installed: {', '.join(missing)} (python scripts/fetch_models.py)")


@pytest.fixture(scope="session")
def astronaut():
    cv2 = pytest.importorskip("cv2")
    from skimage import data
    return cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)
