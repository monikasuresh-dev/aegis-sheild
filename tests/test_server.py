import io

import cv2
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from aegis.server.app import app

client = TestClient(app)


def test_capabilities_lists_every_engine():
    r = client.get("/api/capabilities").json()
    keys = {m["key"] for m in r["models"]}
    assert {"scrfd", "arcface", "inswapper", "ge2e", "dfdc_b7", "aasist"} <= keys
    assert all("installed" in m and "ready" in m for m in r["models"])


def test_capabilities_without_torch(monkeypatch):
    from aegis.server import app as server_app

    have = server_app.models._have
    monkeypatch.setattr(server_app.models, "_have", lambda pkg: False if pkg == "torch" else have(pkg))
    r = client.get("/api/capabilities")

    assert r.status_code == 200
    assert r.json()["device"] == "none"


def test_origin_guard_blocks_foreign_sites():
    assert client.get("/api/capabilities", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.get("/api/capabilities", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
    assert client.get("/api/capabilities", headers={"Origin": "chrome-extension://" + "a" * 32}).status_code == 200


def test_unknown_job_is_404():
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_verify_unsigned_file_says_nothing_about_authenticity():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype("uint8")
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/api/verify", files={"file": ("x.png", buf.tobytes(), "image/png")}).json()
    assert r["credential"]["status"] == "none"
    assert "says nothing about whether the media is real" in r["meaning"]


def test_evidence_verify_rejects_garbage():
    r = client.post("/api/evidence/verify", files={"file": ("e.zip", b"junk", "application/zip")}).json()
    assert r["ok"] is False


def test_warmup_and_samples_endpoints():
    w = client.get("/api/warmup").json()
    assert {"done", "steps"} <= set(w) and all("state" in s for s in w["steps"])
    assert isinstance(client.get("/api/samples").json(), list)
    assert client.get("/api/samples/..%2f..%2fetc%2fpasswd").status_code == 404
