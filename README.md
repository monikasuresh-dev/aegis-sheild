# Aegis Shield

Two-way defence against face-swap and voice-clone fraud, running on your own computer.

- **Protect** a photo or a voice clip before you post it. It adds a change that is hard to see or hear but that confuses the identity models inside real face-swappers and voice cloners, then signs the file with a real C2PA Content Credential.
- **Scan** a video, or watch a **Live** camera or call, for signs of a swapped face: a trained fake-face classifier, face-versus-scene sharpness, blinking, lip-sync and skin-colour pulse, each weighted by how clean its data is. A voice anti-spoofing model is shown for reference but never counted, because it misfired on real speech.
- **Verify** a file's signature and history, and check the signed evidence bundles the scanner exports.

Everything is computed by real models on real data. Nothing in the interface is a placeholder number. Where a cue is weak, the interface says so.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build; install all three together
pip install -r requirements-ml.txt
python scripts/fetch_models.py --skip-swapper      # face, voice and detector weights, checked against pinned SHA-256
python -m aegis.server                             # http://127.0.0.1:8765
```

The first page load shows which engines are installed. Missing ones can be installed from **Engines** in the sidebar. Weights are never bundled: they come from their publishers (InsightFace, facenet-pytorch, OpenCV Zoo, Resemblyzer, TaoRuijie, selimsef, clovaai).

Use Python 3.12 or 3.13 (3.14 has no wheels for onnx or Pillow yet) and needs ffmpeg (or `imageio-ffmpeg`). A GPU is used if PyTorch finds one; on two CPU cores a photo takes about a minute and a short video scans at about half real time.

### Demo tips

- The server loads and warms every installed engine at start-up, and a loading screen shows its progress. Start it a minute before you record.
- Put your own demo photos, voice clips and videos in `samples/`. They appear as one-click "Or try a sample" buttons on the drop zones.
- The progress bar shows the real optimisation step and the time left. **Fast** (15 steps) takes roughly half as long as **Balanced** (30). Check the protection you give up with `scripts/benchmark_cloak.py` before choosing it.

### Browser extension

`chrome://extensions` → Developer mode → Load unpacked → `extension/`. Click its icon on a call page, choose **Pick a video on this page**, then click the participant's video. See `extension/README.md`.

### Tests

```bash
pip install -r requirements-dev.txt
pytest -m "not slow"     # seconds
pytest                   # also runs the cloak optimisers on real models
```

Tests use real models and skip, rather than fake, anything whose weights are missing.

## What was measured

See `docs/EVALUATION.md` for the full tables, the exact commands, and the limits. In short:

- Image cloak: on four public photos swapped by the real inswapper_128, the swapped face's ArcFace similarity to the source fell from about 0.88 to below 0, and it also fell on two encoders the cloak never targeted (FaceNet 0.71 → 0.28, SFace 0.75 → 0.18). Four photos, one swapper family: an effect size, not a rate.
- Voice cloak: on one 11 s clip it lowers the match of the targeted speaker encoder (GE2E) and a held-out one (ECAPA-TDNN) from 1.0 to between 0.54 and 0.67, including after Opus, MP3 and AAC. ECAPA's value is still close to its same-speaker level (0.64), and no voice cloner was run end to end, so this is a measurement of encoders, not proof against cloning.
- Live early warning: on a 260 px face the amber heads-up fired about 1.5 s into a swapped clip and never fired on the real clip. It needs a large face, and it is a hint, not a verdict.
- Detector: on one paired real/swapped clip the neural check separates the two at AUC 0.82 and the sharpness cue at 0.80 to 0.87 on large faces, but the sharpness cue is a coin flip below 100 px. The scan flags a stretch of the swapped clip and calls neither clip overall. Treat every cue as a hint.

## Layout

```
aegis/models/       face pipeline (SCRFD, 68-point landmarks, ArcFace), identity encoders, swapper, speaker encoders, registry
aegis/shield/       image cloak, voice cloak, differentiable JPEG, evaluation, swapper stress test
aegis/provenance/   C2PA signing and reading, local certificate authority, perceptual-hash registry
aegis/forensics/    signals (pulse, blink, lip-sync), analyser, spatial cue, fusion, liveness
aegis/evidence/     signed evidence bundles
aegis/server/       FastAPI app and job runner
frontend/           the web UI (no build step)
extension/          Chrome extension (Manifest V3)
scripts/            model fetch, red-team clip generator, benchmarks
tests/
```

## Responsible use

Use it on your own media and on calls you take part in. A clean result is never proof that media is authentic, and a flag is a reason to verify through a second channel, not a finding. The cloak was tested against specific tools and will not stop every one. The swapper weights are licensed for non-commercial research and are used only as a test fixture.
