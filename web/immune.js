"use strict";
/* Immune Protocol demo — in-browser simulation, simulated attacks.
   Mirrors core rules: negative-selection detectors, memory checked first,
   learn on detection, vaccination shares memory with neighbours,
   autoimmune false positives counted. 2-D projection of [0,1]^d traffic. */
const COLS = 12, ROWS = 10, N = COLS * ROWS;
const DETECTORS_PER_NODE = 14, DETECTOR_RADIUS = 0.16, MEMORY_RADIUS = 0.20;
const SELF_CENTRE = [0.30, 0.35];
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const clamp01 = (v) => Math.min(0.98, Math.max(0.02, v));

let rng, nodes, tick, strain, strainCentre, counters, timer = null;

function gauss() { // approx normal, deterministic via rng
  return (rng() + rng() + rng() + rng() - 2) / 2;
}
function selfPoint() {
  return [clamp01(SELF_CENTRE[0] + gauss() * 0.14),
          clamp01(SELF_CENTRE[1] + gauss() * 0.14)];
}
function attackPoint() {
  return [clamp01(strainCentre[0] + gauss() * 0.10),
          clamp01(strainCentre[1] + gauss() * 0.10)];
}
/* Negative selection: candidate detector rejected if it matches any self point. */
function generateDetectors() {
  const selfSample = Array.from({ length: 40 }, selfPoint);
  const detectors = [];
  let guard = 0;
  while (detectors.length < DETECTORS_PER_NODE && guard++ < 5000) {
    const centre = [rng(), rng()];
    if (selfSample.some((s) => dist(centre, s) <= DETECTOR_RADIUS)) continue;
    detectors.push(centre);
  }
  return detectors;
}
function neighbours(i) {
  const x = i % COLS, y = Math.floor(i / COLS), out = [];
  if (x > 0) out.push(i - 1);
  if (x < COLS - 1) out.push(i + 1);
  if (y > 0) out.push(i - COLS);
  if (y < ROWS - 1) out.push(i + COLS);
  return out;
}
/* Node.inspect: memory checked first, then detectors. True = flagged. */
function inspect(node, point) {
  if (node.memory.some((m) => dist(m, point) <= MEMORY_RADIUS)) return "memory";
  if (node.detectors.some((d) => dist(d, point) <= DETECTOR_RADIUS)) return "detector";
  return null;
}
function learn(node, point) {
  if (!node.memory.some((m) => dist(m, point) <= MEMORY_RADIUS)) {
    node.memory.push(point.slice());
    if (node.memory.length > 6) node.memory.shift();
  }
  if (node.state !== "infected") node.state = "immune";
}
function vaccinateNeighbours(i, point) {
  if (!document.getElementById("vaccinate").checked) return 0;
  let shared = 0;
  for (const j of neighbours(i)) {
    const n = nodes[j];
    if (n.state === "infected") continue;
    const had = n.memory.some((m) => dist(m, point) <= MEMORY_RADIUS);
    learn(n, point); // Node.vaccinate: merge shared memory
    if (!had) shared++;
  }
  counters.vaccinations += shared;
  return shared;
}

function reset() {
  stop();
  rng = mulberry32(12345);
  tick = 0; strain = 1; strainCentre = [0.75, 0.70];
  counters = { detected: 0, missed: 0, fp: 0, self: 0, vaccinations: 0 };
  nodes = Array.from({ length: N }, (_, i) => ({
    id: i, state: "healthy", memory: [], detectors: generateDetectors(),
    infectedAge: 0, fpFlash: false,
  }));
  // Seed three simulated infections.
  for (const i of [14, 57, 103]) { nodes[i].state = "infected"; nodes[i].infectedAge = 0; }
  render("Simulation reset. Three nodes start infected with simulated strain 1. Press Play or Step.");
}

function attackNode(i, events) {
  const node = nodes[i], point = attackPoint();
  const hit = inspect(node, point);
  if (hit) {
    counters.detected++; events.detected++;
    const wasInfected = node.state === "infected";
    learn(node, point);
    if (!wasInfected) node.state = "immune";
    events.vaccinated += vaccinateNeighbours(i, point);
  } else {
    counters.missed++; events.missed++;
    if (node.state !== "infected") { node.state = "infected"; node.infectedAge = 0; }
  }
}

function step() {
  tick++;
  const events = { detected: 0, missed: 0, fp: 0, vaccinated: 0 };
  for (const n of nodes) n.fpFlash = false;
  // Strain centre drifts (mutation over time).
  strainCentre = [clamp01(strainCentre[0] + gauss() * 0.02),
                  clamp01(strainCentre[1] + gauss() * 0.02)];
  // Infection spread: infected nodes probe neighbours; plus external probes.
  const infectedNow = nodes.filter((n) => n.state === "infected").map((n) => n.id);
  for (const i of infectedNow)
    for (const j of neighbours(i))
      if (nodes[j].state !== "infected" && rng() < 0.16) attackNode(j, events);
  for (let k = 0; k < 2; k++) attackNode(Math.floor(rng() * N), events);
  // Infected nodes eventually learn (incident response) and can vaccinate.
  for (const n of nodes) {
    if (n.state !== "infected") continue;
    if (++n.infectedAge >= 6) {
      n.state = "immune"; n.infectedAge = 0;
      const point = attackPoint();
      learn(n, point);
      events.vaccinated += vaccinateNeighbours(n.id, point);
    }
  }
  // Self traffic: flagged self points are autoimmune false positives.
  for (let k = 0; k < 24; k++) {
    const node = nodes[Math.floor(rng() * N)];
    counters.self++;
    if (inspect(node, selfPoint())) {
      counters.fp++; events.fp++; node.fpFlash = true;
    }
  }
  const c = counts();
  render(`Tick ${tick}: ${events.detected} attacks detected, ${events.missed} missed, ` +
    `${events.fp} autoimmune false positives, ${events.vaccinated} neighbours vaccinated. ` +
    `Now ${c.immune} immune, ${c.infected} infected, ${c.healthy} healthy.`);
}

function counts() {
  const c = { healthy: 0, infected: 0, immune: 0 };
  for (const n of nodes) c[n.state]++;
  return c;
}

const gridEl = document.getElementById("grid");
const cells = [];
for (let i = 0; i < N; i++) {
  const d = document.createElement("div");
  d.className = "cell healthy"; d.textContent = "·";
  gridEl.appendChild(d); cells.push(d);
}
const SYMBOL = { healthy: "·", infected: "✕", immune: "✓" };
function setText(id, text) { document.getElementById(id).textContent = text; }
function render(status) {
  const c = counts();
  nodes.forEach((n, i) => {
    const cell = cells[i];
    cell.className = "cell " + (n.fpFlash ? "fp" : n.state);
    cell.textContent = n.fpFlash ? "!" : SYMBOL[n.state];
    cell.title = `Node ${i + 1}: ${n.state}` +
      (n.memory.length ? `, ${n.memory.length} memory cell(s)` : ", no memory") +
      (n.fpFlash ? ", autoimmune false positive this tick" : "");
  });
  setText("tick", `— tick ${tick}`);
  setText("c-healthy", `${c.healthy} of ${N}`);
  setText("c-infected", `${c.infected} of ${N}`);
  setText("c-immune", `${c.immune} of ${N}`);
  setText("c-detected", String(counters.detected));
  setText("c-missed", String(counters.missed));
  const attacks = counters.detected + counters.missed;
  setText("c-rate", attacks ? `${Math.round(100 * counters.detected / attacks)}% of ${attacks} attacks` : "no attacks yet");
  setText("c-fp", String(counters.fp));
  setText("c-self", String(counters.self));
  setText("c-fprate", counters.self ? `${(100 * counters.fp / counters.self).toFixed(1)}% of self traffic` : "no self traffic yet");
  setText("c-vacc", String(counters.vaccinations));
  setText("c-strain", `strain ${strain} (centre drifts each tick)`);
  if (status) setText("status", status);
  gridEl.setAttribute("aria-label",
    `Grid of ${N} nodes: ${c.immune} immune, ${c.infected} infected, ${c.healthy} healthy at tick ${tick}.`);
}

const playBtn = document.getElementById("play");
function stop() {
  if (timer) { clearInterval(timer); timer = null; }
  playBtn.textContent = "▶ Play"; playBtn.setAttribute("aria-pressed", "false");
}
function play() {
  if (timer) { stop(); return; }
  timer = setInterval(step, reducedMotion ? 900 : 450);
  playBtn.textContent = "⏸ Pause"; playBtn.setAttribute("aria-pressed", "true");
}
playBtn.addEventListener("click", play);
document.getElementById("step").addEventListener("click", () => { stop(); step(); });
document.getElementById("reset").addEventListener("click", reset);
document.getElementById("strain").addEventListener("click", () => {
  strain++;
  // Jump the strain centre away from self; old memory may stop matching.
  strainCentre = [clamp01(0.15 + rng() * 0.8), clamp01(0.55 + rng() * 0.4)];
  if (dist(strainCentre, SELF_CENTRE) < 0.45) strainCentre[0] = clamp01(strainCentre[0] + 0.5);
  for (const i of [30, 88]) if (nodes[i].state !== "infected") {
    nodes[i].state = "infected"; nodes[i].infectedAge = 0;
  }
  render(`Mutated strain ${strain} introduced (simulated). Existing memory may no longer match it.`);
});
document.getElementById("vaccinate").addEventListener("change", (e) => {
  render(e.target.checked
    ? "Vaccination on: learning nodes will share memory with neighbours."
    : "Vaccination off: each node must learn on its own; immunity will spread more slowly.");
});
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (e.key === " " && tag !== "button" && tag !== "input") { e.preventDefault(); play(); }
  else if (e.key.toLowerCase() === "s" && tag !== "input") { stop(); step(); }
  else if (e.key.toLowerCase() === "r" && tag !== "input") reset();
  else if (e.key.toLowerCase() === "v" && tag !== "input") {
    const box = document.getElementById("vaccinate");
    box.checked = !box.checked;
    box.dispatchEvent(new Event("change"));
  }
});

/* Small read-only hook for automated verification. */
window.__immune = () => ({ tick, strain, counts: counts(), counters: { ...counters },
  vaccination: document.getElementById("vaccinate").checked });

reset();
if (reducedMotion) setText("status",
  "Simulation ready (reduced motion respected: nothing auto-plays, transitions off). Press Play or Step.");
document.getElementById("loading").classList.add("done");
