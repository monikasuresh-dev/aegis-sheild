"""AegisShield API server (FastAPI). Every number the UI shows is computed here, from the real models.

Run:  python -m aegis.server            (serves the UI at http://127.0.0.1:8765)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .. import __version__, config, media
from ..evidence import locker
from ..models import registry as models
from . import jobs, warmup

app = FastAPI(title="AegisShield", version=__version__)

ORIGIN_OK = re.compile(r"^(https?://(localhost|127\.0\.0\.1)(:\d+)?|chrome-extension://[a-p]{32}|moz-extension://[0-9a-f-]+)$")
MAX_UPLOAD = 600 * 1024 * 1024


@app.middleware("http")
async def _origin_guard(request: Request, call_next):
    """The server only talks to the UI it serves and to the browser extension, never to arbitrary websites."""
    o = request.headers.get("origin")
    if o and not ORIGIN_OK.match(o):
        return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
    resp = await call_next(request)
    if o:
        resp.headers["Access-Control-Allow-Origin"] = o
        resp.headers["Access-Control-Allow-Headers"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "*"
    return resp


@app.options("/{path:path}")
async def _preflight(path: str) -> Response:
    return Response(status_code=204)


# ----------------------------------------------------------------------------------------- helpers
async def _save(job: jobs.Job, up: UploadFile, name: str) -> Path:
    suffix = Path(up.filename or "").suffix.lower()[:8]
    dest = job.dir / f"{name}{suffix}"
    size = 0
    with dest.open("wb") as f:
        while chunk := await up.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "File too large (limit 600 MB).")
            f.write(chunk)
    return dest


def _need(*keys: str) -> None:
    for k in keys:
        if not models.is_installed(k):
            raise HTTPException(409, {"code": "model_missing", "model": k,
                                      "message": f"Engine '{models.SPECS[k].title}' is not installed yet."})


def _sha(p: Path) -> str:
    from ..provenance.registry import sha256_file
    return sha256_file(p)


def _read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read this image. Use JPG, PNG or WebP.")
    h, w = img.shape[:2]
    if max(h, w) > 4096:
        s = 4096 / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


# ----------------------------------------------------------------------------------------- status
@app.get("/api/capabilities")
def capabilities() -> dict:
    import importlib.metadata as md
    from ..models import identity
    def ver(p):
        try:
            return md.version(p)
        except Exception:
            return None
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
    except Exception:
        providers = []
    return {"version": __version__, "device": str(identity.device()) if models._have("torch") else "none",
            "ffmpeg": bool(media.ffmpeg_path()), "c2pa": ver("c2pa-python"), "torch": ver("torch"),
            "onnxruntime_providers": providers, "models": models.status(), "home": str(config.HOME)}


@app.on_event("startup")
def _warm_engines() -> None:
    warmup.start()


@app.get("/api/warmup")
def warmup_status() -> dict:
    return warmup.status()


_SAMPLE_KINDS = {".jpg": "image", ".jpeg": "image", ".png": "image", ".webp": "image",
                 ".wav": "audio", ".mp3": "audio", ".flac": "audio", ".m4a": "audio", ".ogg": "audio",
                 ".mp4": "video", ".mov": "video", ".webm": "video"}


def _samples() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for d in config.SAMPLES_DIRS:
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in _SAMPLE_KINDS and p.name not in found:
                    found[p.name] = p
    return found


@app.get("/api/samples")
def list_samples() -> list[dict]:
    return [{"name": n, "kind": _SAMPLE_KINDS[p.suffix.lower()], "mb": round(p.stat().st_size / 1e6, 1)} for n, p in _samples().items()]


@app.get("/api/samples/{name}")
def get_sample(name: str) -> FileResponse:
    p = _samples().get(name)          # only files inside the samples folders, looked up by exact name
    if p is None:
        raise HTTPException(404, "Unknown sample")
    return FileResponse(p)


@app.post("/api/models/{key}/install")
def install_model(key: str) -> dict:
    if key not in models.SPECS:
        raise HTTPException(404, "Unknown model")
    job = jobs.create("install")

    def run(j: jobs.Job) -> dict:
        def prog(label: str, done: int, total: int) -> None:
            j.set(done / total if total else 0.0, f"Downloading {label} ({done / 1e6:.0f} MB)")
        models.ensure(key, prog)
        return {"key": key, "installed": models.is_installed(key)}
    jobs.submit(job, run)
    return job.public()


@app.get("/api/jobs/{jid}")
def job_status(jid: str) -> dict:
    j = jobs.get(jid)
    if not j:
        raise HTTPException(404, "Unknown job")
    return j.public()


@app.get("/api/jobs/{jid}/files/{name}")
def job_file(jid: str, name: str, download: bool = False):
    j = jobs.get(jid)
    if not j or name not in j.files:
        raise HTTPException(404, "No such file")
    p = j.dir / j.files[name]
    return FileResponse(p, filename=p.name if download else None)


# ----------------------------------------------------------------------------------------- shield: image
@app.post("/api/shield/image")
async def shield_image(file: UploadFile = File(...), strength: float = Form(8.0), steps: int = Form(30),
                       ensemble: bool = Form(False), fmt: str = Form("png"), sign: bool = Form(True),
                       creator: str = Form(""), title: str = Form(""), do_not_train: bool = Form(True)) -> dict:
    _need("scrfd", "arcface")
    job = jobs.create("shield_image")
    src = await _save(job, file, "input")
    eps, steps = float(min(max(strength, 2.0), 16.0)), int(min(max(steps, 10), 100))
    fmt = "jpg" if fmt.lower() in ("jpg", "jpeg") else "png"
    surrogates = ("arcface", "facenet") if (ensemble and models.is_installed("facenet")) else ("arcface",)

    def run(j: jobs.Job) -> dict:
        from ..provenance import c2pa_sign, certs
        from ..provenance.registry import AssetRegistry, face_hash
        from ..models.faces import get_analyzer
        from ..shield import evaluate
        from ..shield.image import CloakParams, cloak_image
        img = _read_image(src)
        j.set(0.02, "Finding faces")
        res = cloak_image(img, CloakParams(eps=eps, steps=steps, surrogates=surrogates),
                          progress=lambda p, m: j.set(0.05 + 0.80 * p, m))
        j.set(0.86, "Writing the protected file")
        raw = j.dir / f"protected_raw.{fmt}"
        if fmt == "jpg":
            cv2.imwrite(str(raw), res.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(str(raw), res.image)
        out_name = f"{Path(file.filename or 'photo').stem}_protected.{fmt}"
        out = j.dir / out_name
        cred = None
        if sign:
            ident = certs.load_identity(creator or "AegisShield creator")
            cred = c2pa_sign.sign_file(raw, out, title=title or Path(file.filename or "photo").stem, identity=ident,
                                       source_type="capture", do_not_train=do_not_train,
                                       protection={"summary": "Adversarial identity cloak against face-swap encoders",
                                                   "method": "MI-FGSM/EOT vs " + "+".join(surrogates),
                                                   "budget_levels": eps, "steps": steps, "faces": len(res.faces)})
        else:
            raw.replace(out)
        posted = cv2.imread(str(out))
        j.set(0.90, "Measuring protection under re-encoding")
        ev = evaluate.evaluate_cloak(img, posted, attacked=surrogates)
        heat = evaluate.diff_heatmap(img, posted)
        cv2.imwrite(str(j.dir / "difference.png"), heat)
        cv2.imwrite(str(j.dir / "original.png"), img)
        j.files.update({"original": "original.png", "protected": out_name, "difference": "difference.png"})
        # register for later recognition of replays
        reg = AssetRegistry()
        fa = get_analyzer()
        f0 = fa.largest(img, with_landmarks=False, thresh=0.4)
        fh = face_hash(img, f0) if f0 is not None else None
        sha = _sha(out)
        reg.add("image", sha, title or Path(file.filename or "photo").stem, (creator or "AegisShield creator"), fh,
                {"protected": True})
        j.meta.update(original=str(j.dir / "original.png"), protected=str(out))
        return {"faces": res.faces, "seconds": res.seconds, "eval": ev, "credential": cred, "sha256": sha,
                "format": fmt, "surrogates": list(surrogates), "strength": eps, "steps": steps,
                "size": [img.shape[1], img.shape[0]]}
    return jobs.submit(job, run).public()


@app.post("/api/shield/image/{jid}/stress")
async def stress(jid: str, target: UploadFile = File(...)) -> dict:
    src = jobs.get(jid)
    if not src or src.status != "done" or "protected" not in src.meta and "original" not in src.meta:
        raise HTTPException(404, "Protect a photo first.")
    _need("inswapper", "scrfd", "arcface")
    job = jobs.create("stress")
    tpath = await _save(job, target, "target")

    def run(j: jobs.Job) -> dict:
        from ..shield.stress import stress_test
        orig = cv2.imread(src.meta["original"])
        prot = cv2.imread(src.meta["protected"])
        tgt = _read_image(tpath)
        j.set(0.1, "Running a real face-swapper on both photos")
        r = stress_test(orig, prot, tgt, attacked=tuple(src.result["surrogates"]))
        for k, im in r.pop("images").items():
            cv2.imwrite(str(j.dir / f"swap_{k}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            j.files[f"swap_{k}"] = f"swap_{k}.jpg"
        return r
    return jobs.submit(job, run).public()


# ----------------------------------------------------------------------------------------- shield: voice
@app.post("/api/shield/voice")
async def shield_voice(file: UploadFile = File(...), snr_db: float = Form(22.0), steps: int = Form(80),
                       sign: bool = Form(True), creator: str = Form(""), title: str = Form("")) -> dict:
    _need("ge2e")
    job = jobs.create("shield_voice")
    src = await _save(job, file, "input")
    snr, steps = float(min(max(snr_db, 12.0), 40.0)), int(min(max(steps, 20), 200))

    def run(j: jobs.Job) -> dict:
        from ..provenance import c2pa_sign, certs
        from ..provenance.registry import AssetRegistry
        from ..shield import audio as A, audio_eval
        j.set(0.03, "Decoding audio")
        x, sr = media.decode_audio(src)
        if len(x) < sr * 3:
            raise ValueError("Need at least 3 seconds of speech.")
        res = A.cloak_voice(x, sr, A.VoiceCloakParams(snr_db=snr, steps=steps),
                            progress=lambda p, m: j.set(0.05 + 0.75 * p, m))
        j.set(0.82, "Writing the protected file")
        raw = j.dir / "protected_raw.wav"
        media.write_wav(raw, res.audio, res.sr)
        out_name = f"{Path(file.filename or 'voice').stem}_protected.wav"
        out = j.dir / out_name
        cred = None
        if sign:
            ident = certs.load_identity(creator or "AegisShield creator")
            cred = c2pa_sign.sign_file(raw, out, title=title or Path(file.filename or "voice").stem, identity=ident,
                                       source_type="capture",
                                       protection={"summary": "Adversarial speaker-identity cloak against voice-cloning encoders",
                                                   "method": "PGD vs GE2E, speech-envelope-shaped",
                                                   "snr_db": round(res.snr_db, 1), "steps": steps})
        else:
            raw.replace(out)
        j.set(0.86, "Measuring protection under real codecs")
        ev = audio_eval.evaluate_voice_cloak(x, res.audio, res.sr)
        # waveform preview (min/max per bin) of the original and of the added perturbation
        n = 900
        def env(a):
            b = np.array_split(a, n)
            return [[float(c.min()), float(c.max())] if len(c) else [0.0, 0.0] for c in b]
        j.files["protected"] = out_name
        AssetRegistry().add("audio", _sha(out), title or Path(file.filename or "voice").stem,
                            creator or "AegisShield creator", None, {"protected": True})
        return {"snr_db": round(res.snr_db, 1), "seconds_audio": round(len(x) / sr, 1), "seconds": res.seconds,
                "eval": ev, "credential": cred, "wave": {"original": env(x), "added": env(res.audio - x[:len(res.audio)]),
                                                       "sr": res.sr}, "info": res.info}
    return jobs.submit(job, run).public()


# ----------------------------------------------------------------------------------------- scan
def _open_video(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open this video. Try MP4, MOV or WebM.")
    return cap


@app.post("/api/scan")
async def scan(file: UploadFile = File(...), neural: bool = Form(True)) -> dict:
    _need("scrfd", "landmarks68")
    job = jobs.create("scan")
    src = await _save(job, file, "media")
    j_name = src.name

    def run(j: jobs.Job) -> dict:
        from ..forensics.analyzer import Analyzer
        info = media.video_info(src)
        if info["duration"] <= 0:
            raise ValueError("This file has no video frames.")
        if info["duration"] > 600:
            raise ValueError("Files longer than 10 minutes are not supported in this build.")
        an = Analyzer(live=False, use_neural=neural)
        cap = _open_video(src)
        fps = info["fps"] or 25.0
        stride = max(1, int(round(fps / 8.0)))               # analyse ~8 frames per second
        i, total = 0, max(1, info["frames"])
        best: dict[int, tuple[float, np.ndarray]] = {}
        t_start = time.time()
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % stride == 0:
                ok, fr = cap.retrieve()
                if ok:
                    if fr.shape[1] > 960:
                        s = 960 / fr.shape[1]
                        fr = cv2.resize(fr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    t = i / fps
                    rec = an.push_frame(t, fr)
                    if rec.ok and int(t) not in best:
                        best[int(t)] = (t, fr)               # one still per second for evidence/thumbnails
            i += 1
            if i % 15 == 0:
                j.set(0.02 + 0.88 * i / total, f"Analysing frame {i} of {total}")
        cap.release()
        if media.has_audio(src):
            j.set(0.92, "Reading the audio track")
            a, _ = media.decode_audio(src, sr=16000)
            an.push_audio(0.0, a)
        j.set(0.95, "Combining the evidence")
        snap = an.snapshot(timeline=True)
        snap["media"] = {"name": file.filename, "sha256": _sha(src), **info, "analysed_fps": round(fps / stride, 1),
                         "seconds_to_analyse": round(time.time() - t_start, 1)}
        snap["has_audio"] = an.audio_t0 is not None
        # keep stills at flagged peaks for the evidence bundle
        stills = []
        for seg in snap.get("flagged", [])[:12]:
            tk = int(round((seg["start"] + seg["end"]) / 2))
            if tk in best:
                t, fr = best[tk]
                stills.append((f"flag_{seg['start']:.0f}s-{seg['end']:.0f}s", fr))
        j.meta["stills"] = stills
        j.meta["media"] = snap["media"]
        j.files["media"] = j_name
        return snap
    return jobs.submit(job, run).public()


@app.post("/api/jobs/{jid}/evidence")
def export_evidence(jid: str, notes: str = Form("")) -> Response:
    j = jobs.get(jid)
    if not j or j.kind != "scan" or j.status != "done":
        raise HTTPException(404, "Run a scan first.")
    m = j.meta["media"]
    data = locker.build_bundle(j.result, m["sha256"], m["name"], j.meta.get("stills"), notes)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="evidence_{jid}.zip"'})


@app.post("/api/evidence/verify")
async def verify_evidence(file: UploadFile = File(...)) -> dict:
    return locker.verify_bundle(await file.read())


# ----------------------------------------------------------------------------------------- verify provenance
@app.post("/api/verify")
async def verify(file: UploadFile = File(...)) -> dict:
    job = jobs.create("verify")
    src = await _save(job, file, "check")
    from ..provenance import c2pa_sign
    from ..provenance.registry import AssetRegistry, face_hash
    cred = c2pa_sign.read_credentials(src)
    reg = AssetRegistry()
    sha = _sha(src)
    exact = reg.find_exact(sha)
    similar = []
    if src.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and models.is_installed("scrfd"):
        from ..models.faces import get_analyzer
        img = cv2.imread(str(src))
        if img is not None:
            f = get_analyzer().largest(img, with_landmarks=False, thresh=0.4)
            if f is not None:
                similar = [h for h in reg.find_face(face_hash(img, f), 8) if not exact or h["id"] != exact["id"]]
    status = cred["status"]
    if status == "tampered":
        meaning = "The file was edited after it was signed. Do not trust its contents as the creator's original."
    elif status in ("valid_untrusted", "valid_trusted"):
        meaning = ("The signature is valid and the file is exactly as signed. "
                   + ("The signer is on a trust list." if status == "valid_trusted"
                      else "The signer is not on a public trust list, so this proves integrity, not who the signer really is."))
    elif similar:
        meaning = ("There is no credential in this file, but the face matches an asset you protected. Re-uploads, screenshots "
                   "and re-encoding strip credentials, so this is expected for a copy.")
    else:
        meaning = "No credential and no match in your registry. That says nothing about whether the media is real or fake."
    return {"filename": file.filename, "sha256": sha, "credential": cred, "registry_exact": exact,
            "registry_similar": similar, "meaning": meaning}


@app.get("/api/registry")
def registry_list() -> dict:
    from ..provenance.registry import AssetRegistry
    return {"assets": AssetRegistry().list(100)}


# ----------------------------------------------------------------------------------------- live
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    origin = ws.headers.get("origin")
    if origin and not ORIGIN_OK.match(origin):
        await ws.close(code=1008)
        return
    await ws.accept()
    if not (models.is_installed("scrfd") and models.is_installed("landmarks68")):
        await ws.send_json({"type": "error", "message": "Face engines are not installed. Open Engines in the app."})
        await ws.close()
        return
    from ..forensics.analyzer import Analyzer
    from ..forensics.liveness import Challenge
    loop = asyncio.get_running_loop()
    out: asyncio.Queue = asyncio.Queue()
    an = Analyzer(live=True, use_neural=True)
    stop = threading.Event()
    slot: dict = {"frame": None}
    slot_lock = threading.Lock()
    wake = threading.Event()
    ctl: dict = {"challenge": None, "reset": False, "stills": [], "last_band": "inconclusive", "evidence": None}

    def emit(msg: dict) -> None:
        loop.call_soon_threadsafe(out.put_nowait, msg)

    def worker() -> None:
        nonlocal an
        last_emit, n, t_win, fps = 0.0, 0, time.time(), 0.0
        last_still = -1e9
        while not stop.is_set():
            wake.wait(0.2)
            wake.clear()
            if ctl["reset"]:
                an = Analyzer(live=True, use_neural=True)
                ctl.update(reset=False, challenge=None, last_band="inconclusive")
            with slot_lock:
                item, slot["frame"] = slot["frame"], None
            if item is None:
                continue
            t, jpeg = item
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            try:
                rec = an.push_frame(t, img)
            except Exception as e:  # keep the stream alive on a bad frame
                emit({"type": "warning", "message": f"Frame skipped: {e}"})
                continue
            n += 1
            if time.time() - t_win >= 2.0:
                fps, n, t_win = n / (time.time() - t_win), 0, time.time()
            ch = ctl["challenge"]
            chal = ch.update(an.frames, t) if ch else None
            if time.time() - last_emit >= 0.5:
                last_emit = time.time()
                try:
                    snap = an.snapshot(timeline=False)
                except Exception as e:
                    emit({"type": "warning", "message": f"Analysis error: {e}"})
                    continue
                snap.pop("faces", None)
                face = None
                if rec.ok:
                    h, w = img.shape[:2]
                    sp = an.spatial_model.score(rec.spatial) if rec.spatial else None
                    face = {"box": [float(rec.bbox[0] / w), float(rec.bbox[1] / h), float(rec.bbox[2] / w), float(rec.bbox[3] / h)],
                            "hull": rec.hull.round(4).tolist() if rec.hull is not None else None,
                            "local": None if sp is None else round(sp, 2)}
                band = snap["verdict"]["band"]
                if band in ("suspicious", "strong") and time.time() - last_still > 5 and len(ctl["stills"]) < 12:
                    last_still = time.time()
                    ctl["stills"].append((f"t{t:.1f}s_{band}", img.copy()))
                alert = band in ("suspicious", "strong") and ctl["last_band"] not in ("suspicious", "strong")
                ctl["last_band"] = band
                emit({"type": "state", "t": t, "fps": round(fps, 1), "face": face, "challenge": chal, "alert": alert, **snap})

    th = threading.Thread(target=worker, daemon=True)
    th.start()

    async def sender() -> None:
        while True:
            await ws.send_json(await out.get())

    send_task = asyncio.create_task(sender())
    try:
        await ws.send_json({"type": "ready", "version": __version__, "neural": an.use_neural})
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                b = msg["bytes"]
                if len(b) < 10:
                    continue
                kind, t = b[0], float(np.frombuffer(b[1:9], dtype=">f8")[0])
                if kind == 1:
                    with slot_lock:
                        slot["frame"] = (t, b[9:])
                    wake.set()
                elif kind == 2:
                    an.push_audio(t, np.frombuffer(b[9:9 + (len(b) - 9) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0)
            elif msg.get("text"):
                try:
                    cmd = json.loads(msg["text"])
                except ValueError:
                    continue
                if cmd.get("type") == "challenge":
                    ctl["challenge"] = Challenge()
                elif cmd.get("type") == "reset":
                    ctl["reset"] = True
                elif cmd.get("type") == "export":
                    snap = an.snapshot(timeline=False)
                    data = locker.build_bundle(snap, None, "live session", ctl["stills"], "Live session export")
                    eid = hashlib.sha256(data).hexdigest()[:16]
                    _EVIDENCE[eid] = data
                    await ws.send_json({"type": "evidence", "id": eid, "url": f"/api/evidence/{eid}"})
    except WebSocketDisconnect:
        pass
    finally:
        stop.set()
        send_task.cancel()


_EVIDENCE: dict[str, bytes] = {}


@app.get("/api/evidence/{eid}")
def get_live_evidence(eid: str) -> Response:
    data = _EVIDENCE.get(eid)
    if data is None:
        raise HTTPException(404, "Unknown evidence id")
    return Response(data, media_type="application/zip", headers={"Content-Disposition": f'attachment; filename="evidence_{eid}.zip"'})


# ----------------------------------------------------------------------------------------- static UI
if config.FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True), name="ui")
