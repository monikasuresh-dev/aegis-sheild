import { h, fmt, notice, segmented, toast, clamp } from "./ui.js";
import { verdictBlock, cueList, gaugeLegend } from "./readout.js";

const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const SEND_W = 720, SEND_FPS = 8;

export function liveView(ctx) {
  const S = { source: "camera", ws: null, stream: null, ac: null, timer: null, running: false, last: null, file: null };
  const video = h("video", { playsinline: true, muted: true, style: { maxHeight: "520px", maxWidth: "100%", background: "#000" } });
  const cv = h("canvas", { style: { position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }, "aria-hidden": "true" });
  const frameBox = h("div", { style: { position: "relative", lineHeight: 0, maxWidth: "100%" }, hidden: true }, video, cv);
  const alertBox = h("div", { hidden: true });
  const idle = h("div", { style: { textAlign: "center", maxWidth: "46ch" } },
    h("h2", { style: { font: "600 26px/1.15 var(--f-head)", fontStretch: "75%", marginBottom: "8px" } }, "Point it at a camera or a video"),
    h("p", {}, "Frames and sound go to the analyser on this computer, about eight frames a second. Nothing is uploaded anywhere else."));
  const stage = h("div", { class: "stage tall" }, alertBox, idle, frameBox);
  const readout = h("section", {}, verdictBlock(null));
  const cues = h("section", {}, h("h2", {}, "What the cues see"), h("p", { class: "muted" }, "Start a session to see live readings."));
  const chal = h("section", {});
  const stats = h("p", { class: "small muted", style: { margin: "8px 0" } }, "");
  const startBtn = h("button", { class: "btn shield block" }, "Start");
  const err = h("div", {});
  const file = h("input", { type: "file", accept: "video/*", class: "sr", "aria-label": "Choose a video file" });
  const fileBtn = h("button", { class: "btn quiet", onclick: () => file.click(), hidden: true }, "Choose a video file");
  file.addEventListener("change", () => { S.file = file.files[0] || null; fileBtn.textContent = S.file ? S.file.name : "Choose a video file"; });
  const srcSeg = segmented([["camera", "Camera and microphone"], ["file", "Video file"]], S.source, v => { S.source = v; fileBtn.hidden = v !== "file"; });
  const ctl = h("section", {}, h("h2", {}, "Session"), h("div", { class: "field" }, h("div", { class: "lbl" }, "Source"), srcSeg), h("div", { class: "field" }, fileBtn, file), startBtn, err, stats);
  const inst = h("div", { class: "inst" }, ctl, readout, chal, cues);
  const exportBtn = h("button", { class: "btn quiet block", hidden: true }, "Export signed evidence");
  ctl.append(exportBtn);

  // ---------------------------------------------------------------- drawing
  let raf = 0;
  function draw() {
    const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    const f = S.last?.face;
    if (f?.hull) {
      const col = f.local == null ? "#ffffff" : f.local > 0.25 ? css("--flag") : f.local < -0.25 ? css("--shield") : "#ffffff";
      g.lineWidth = 2.5; g.strokeStyle = col; g.fillStyle = col + "26";
      g.beginPath(); f.hull.forEach(([x, y], i) => (i ? g.lineTo(x * W, y * H) : g.moveTo(x * W, y * H))); g.closePath(); g.fill(); g.stroke();
    }
    raf = requestAnimationFrame(draw);
  }

  // ---------------------------------------------------------------- session
  const now = () => (S.source === "camera" ? performance.now() / 1000 : video.currentTime);
  function header(kind, t, n) { const b = new Uint8Array(9 + n); b[0] = kind; new DataView(b.buffer).setFloat64(1, t, false); return b; }

  async function start() {
    err.replaceChildren(); startBtn.disabled = true;
    try {
      if (S.source === "file") {
        if (!S.file) throw new Error("Choose a video file first.");
        video.srcObject = null; video.src = URL.createObjectURL(S.file); video.muted = false; video.loop = false;
        await video.play();
      } else {
        S.stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
        video.srcObject = S.stream; video.muted = true; await video.play();
      }
      frameBox.hidden = false; idle.hidden = true;
      const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
      ws.binaryType = "arraybuffer"; S.ws = ws;
      await new Promise((res, rej) => { ws.onopen = res; ws.onerror = () => rej(new Error("The live connection to the analyser failed. In the terminal running the server, run: python -m pip install websockets, then restart it. If you see no warning there, check the server is still running.")); });
      ws.onmessage = ev => onMsg(JSON.parse(ev.data));
      ws.onclose = () => { if (S.running) stop("The analyser closed the connection."); };
      await startAudio();
      startFrames();
      S.running = true; startBtn.textContent = "Stop"; startBtn.classList.remove("shield"); exportBtn.hidden = false;
      raf = requestAnimationFrame(draw);
      chal.replaceChildren(h("h2", {}, "Liveness check"), h("p", { class: "muted", style: { marginBottom: "10px" } }, "Ask the person on screen to do three random things. A recording or a weak fake will often fail. A strong real-time swapper can pass, so a pass is not proof."),
        h("button", { class: "btn quiet block", onclick: () => S.ws?.send(JSON.stringify({ type: "challenge" })) }, "Start a liveness check"), h("div", { id: "chal-out", style: { marginTop: "10px" } }));
    } catch (e) {
      const msg = e.name === "NotAllowedError" ? "The browser blocked the camera or microphone. Allow access and try again." : e.name === "NotFoundError" ? "No camera was found on this computer." : e.message;
      err.replaceChildren(notice("bad", msg)); stop();
    }
    startBtn.disabled = false;
  }

  async function startAudio() {
    try {
      const ac = new AudioContext({ latencyHint: "interactive" }); S.ac = ac;
      await ac.audioWorklet.addModule("js/pcm-worklet.js");
      const src = S.source === "camera" ? (S.stream.getAudioTracks().length ? ac.createMediaStreamSource(S.stream) : null) : ac.createMediaElementSource(video);
      if (!src) return;
      const node = new AudioWorkletNode(ac, "pcm16k", { numberOfOutputs: 0 }); src.connect(node);
      node.port.onmessage = e => {
        if (S.ws?.readyState !== 1) return;
        const pcm = new Uint8Array(e.data), hd = header(2, now() - pcm.length / 2 / 16000, pcm.length); hd.set(pcm, 9); S.ws.send(hd);
      };
    } catch (e) { toast("Audio could not start, so lip-sync and voice checks are off."); }
  }

  function startFrames() {
    const off = document.createElement("canvas"); const g = off.getContext("2d");
    let busy = false;
    S.timer = setInterval(() => {
      if (busy || !video.videoWidth || S.ws?.readyState !== 1 || S.ws.bufferedAmount > 1.5e6 || video.paused && S.source === "file") return;
      busy = true;
      const w = Math.min(SEND_W, video.videoWidth), hgt = Math.round(w * video.videoHeight / video.videoWidth);
      off.width = w; off.height = hgt; g.drawImage(video, 0, 0, w, hgt);
      const t = now();
      off.toBlob(async b => {
        if (b && S.ws?.readyState === 1) { const buf = new Uint8Array(await b.arrayBuffer()), hd = header(1, t, buf.length); hd.set(buf, 9); S.ws.send(hd); }
        busy = false;
      }, "image/jpeg", 0.72);
    }, 1000 / SEND_FPS);
    video.onended = () => stop("The video file ended.");
  }

  function onMsg(m) {
    if (m.type === "state") {
      S.last = m;
      readout.replaceChildren(verdictBlock(m.verdict));
      cues.replaceChildren(h("h2", {}, "What the cues see"), cueList(m.cues), gaugeLegend());
      stats.textContent = `Analysing ${m.fps} frames/s. Face found in ${m.face_visible_pct}% of the last ${Math.round(m.duration)} s.`;
      const bad = m.verdict.band === "suspicious" || m.verdict.band === "strong";
      S.early = m.early?.active ? (S.early || 0) + 1 : 0;           // needs two readings in a row, so one glitch does not alarm
      const early = !bad && S.early >= 2, esc = early && m.early.escalated;
      alertBox.hidden = !(bad || early);
      if (bad || esc) alertBox.replaceChildren(h("div", { class: "live-alert", role: "alert" }, esc ? m.early.text : m.verdict.band === "strong" ? "Strong cues of a fake face or voice" : "Possible fake: some cues look synthetic"));
      else if (early) alertBox.replaceChildren(h("div", { class: "live-alert early", role: "alert" }, m.early.text));
      if (m.challenge) renderChallenge(m.challenge);
    } else if (m.type === "evidence") {
      const a = h("a", { href: m.url, download: "evidence.zip" }); document.body.append(a); a.click(); a.remove(); toast("Evidence bundle saved. Check it in Verify.");
    } else if (m.type === "error" || m.type === "warning") toast(m.message);
  }

  function renderChallenge(c) {
    const box = document.getElementById("chal-out"); if (!box) return;
    const total = c.of || (c.results?.length ?? 0);
    const steps = h("div", { class: "steps", "aria-hidden": "true" }, Array.from({ length: Math.max(total, c.results.length) || 3 }, (_, i) => h("i", { class: i < c.results.length ? (c.results[i].passed ? "pass" : "fail") : i === c.results.length ? "cur" : "" })));
    if (c.done) {
      const ok = c.results.filter(r => r.passed).length;
      box.replaceChildren(h("div", { class: "challenge" }, steps, h("p", { style: { marginTop: "8px" } }, h("b", {}, `${ok} of ${c.results.length} completed. `), ok === c.results.length ? "The video followed every request. That is expected of a real person and of a good real-time fake." : "The video did not follow every request. Not conclusive: lighting, framing or frame rate can cause misses.")));
    } else {
      box.replaceChildren(h("div", { class: "challenge" }, steps, h("div", { class: "do" }, c.text), h("div", { class: "small muted" }, `Step ${c.step} of ${c.of}${c.remaining != null ? `, ${Math.ceil(c.remaining)} s left` : ""}`)));
    }
  }

  function stop(msg) {
    S.running = false; clearInterval(S.timer); cancelAnimationFrame(raf);
    S.ws?.readyState === 1 && S.ws.close(); S.ws = null;
    S.stream?.getTracks().forEach(t => t.stop()); S.stream = null;
    S.ac?.close().catch(() => {}); S.ac = null;
    video.pause(); if (msg === undefined) { frameBox.hidden = true; idle.hidden = false; } startBtn.textContent = "Start"; startBtn.classList.add("shield");
    if (msg) toast(msg);
  }
  startBtn.addEventListener("click", () => (S.running ? stop() : start()));
  exportBtn.addEventListener("click", () => S.ws?.send(JSON.stringify({ type: "export" })));
  ctx.onLeave(() => { stop(); });
  // when a run ends, keep the last readout on screen so it can still be exported or read
  return h("div", { class: "cols" }, h("div", { class: "stack" }, stage, h("div", { class: "panel" }, h("h2", {}, "How fast is it?"),
    h("p", { class: "sub" }, "The analyser needs a few seconds of footage before it can say anything. Face-versus-scene detail and the neural check speak first, at about two to four seconds. Blinking needs about twelve seconds, and pulse and lip-sync about ten. Until a cue has clean data it shows “Not enough clean data” and counts for nothing."))), inst);
}
