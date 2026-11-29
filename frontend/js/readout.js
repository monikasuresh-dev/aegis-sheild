// Shared verdict + cue readouts used by Scan and Live.
import { h, fmt, BAND, clamp } from "./ui.js";

export function verdictBlock(v) {
  if (!v) return h("div", { class: "verdict", "data-band": "waiting" }, h("div", { class: "band" }, "Waiting"), h("p", { class: "muted" }, "Collecting frames."));
  const quality = Math.round(v.evidence * 100);
  return h("div", { class: "verdict", "data-band": v.band, "aria-live": "polite" },
    h("div", { class: "band" }, BAND[v.band] || v.band),
    h("p", { class: "head" }, v.headline),
    h("div", { class: "meter", title: "How much usable evidence stood behind this reading" },
      h("span", {}, "Evidence quality"), h("div", { class: "track" }, h("i", { style: { width: `${quality}%` } })), h("span", { class: "num" }, `${quality}%`)),
    v.reasons?.length ? h("ul", { class: "reasons" }, v.reasons.map(r => h("li", {}, r))) : null,
    h("div", { class: "small muted" }, v.caveats?.map(c => h("p", { style: { marginTop: "6px" } }, c))));
}

const VALUE_TEXT = {
  pulse: v => `${v.bpm} bpm, signal ${v.snr_db} dB, regions agree ${Math.round(v.agree * 100)}%`,
  blink: v => `${v.count} blinks, ${v.rate_per_min} per minute at ${v.fps} analysed frames/s`,
  lipsync: v => `correlation ${v.corr}, ${v.z} standard deviations above chance, lag ${v.lag_ms} ms`,
  resolution: v => `face is ${v.softer_than_scene} times softer than the scene, face about ${v.face_px} px wide`,
  neural: v => `${Math.round(v.fake_probability * 100)}% fake over ${v.checks} checks`,
  voice: v => `${Math.round(v.bonafide_probability * 100)}% real over ${v.windows} windows`,
};

export function cueList(cues) {
  return h("div", {}, cues.map(c => {
    const counted = c.counted;
    const pos = 50 + clamp(c.suspicion, -1, 1) * 50;
    const why = c.weight === 0 ? "Shown, not counted" : c.reliability <= 0.15 ? "Not enough clean data" : null;
    return h("div", { class: "cue" },
      h("div", { class: "cue-top" }, h("b", {}, c.label), why ? h("span", { class: "badge off" }, why) : h("span", { class: "num small muted" }, `reliability ${Math.round(c.reliability * 100)}%`)),
      h("div", { class: "gauge" + (counted ? "" : " dim"), role: "img", "aria-label": `Suspicion ${fmt(c.suspicion)} on a scale from -1 to 1` }, h("i", { style: { left: `${pos}%` } })),
      h("p", {}, c.note),
      c.value && typeof c.value === "object" && VALUE_TEXT[c.name] ? h("div", { class: "vals" }, VALUE_TEXT[c.name](c.value)) : null);
  }));
}

export function gaugeLegend() {
  return h("p", { class: "small muted", style: { marginTop: "8px" } }, "Each bar runs from consistent with a live person on the left to consistent with synthetic media on the right.");
}
