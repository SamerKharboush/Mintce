// Molecular Intelligence — static workflow demo.
// Structure parsing is APPROXIMATE and in-browser for the demo; every ADMET/target/
// structure score is synthetic and illustrative. Not real model output. Not an affinity.
// Attribution: Samer Kharboush.

const LABEL = { pass: "Predict", caution: "Caution", abstain: "Abstain", fail: "Invalid", review: "Review" };
const RANK = { fail: 0, abstain: 1, caution: 2, pass: 3 };

// P1: meet in the safety lattice; P2: abstention never becomes a pass.
function meet(admet, target, struct) {
  const axes = [admet, target, struct];
  if (axes.some((a) => !(a in RANK))) throw new Error("bad axis verdict");
  if (axes.includes("fail")) return "fail";
  if (axes.includes("abstain")) return "abstain";
  return Math.min(...axes.map((a) => RANK[a])) === 2 ? "caution" : "pass";
}

// Deterministic RNG seeded by a string (FNV-1a + mulberry32).
function seededRand(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  let a = h >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Approximate, illustrative structure parse. NOT a real cheminformatics engine.
const ATOMS = ["Cl", "Br", "Si", "Na", "Li", "Mg", "Ca", "Zn", "S", "P", "N", "O", "C", "F", "I", "H"];
const MASS = { C: 12.011, N: 14.007, O: 15.999, S: 32.06, P: 30.974, F: 18.998, Cl: 35.45, Br: 79.904, I: 126.9, H: 1.008, Si: 28.085, Na: 22.99, Li: 6.94, Mg: 24.305, Ca: 40.08, Zn: 65.38 };

function approxParse(smiles) {
  if (!smiles || smiles.length > 400) return null;
  if (!/^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\.%*]+$/.test(smiles)) return null;
  let depth = 0;
  for (const ch of smiles) {
    if (ch === "(" || ch === "[") depth++;
    if (ch === ")" || ch === "]") depth--;
    if (depth < 0) return null;
  }
  if (depth !== 0) return null;
  // Count atoms greedily (two-letter first).
  let counts = {}, i = 0, heavy = 0;
  while (i < smiles.length) {
    const two = smiles.slice(i, i + 2);
    if (ATOMS.includes(two)) { counts[two] = (counts[two] || 0) + 1; heavy++; i += 2; continue; }
    const one = smiles[i];
    if (ATOMS.includes(one)) { counts[one] = (counts[one] || 0) + 1; heavy++; }
    i++;
  }
  if (heavy === 0) return null;
  let mw = 0;
  for (const [el, n] of Object.entries(counts)) mw += (MASS[el] || 12) * n;
  const hbd = (counts.N || 0) + (counts.O || 0);
  const tpsa = (counts.N || 0) * 28 + (counts.O || 0) * 20 + (counts.S || 0) * 25;
  // Canonical-ish: element-sorted atom multiset string (illustrative only).
  const canonical = Object.keys(counts).sort().map((el) => el + counts[el]).join("");
  return { mw: Math.round(mw * 10) / 10, hbd, tpsa: Math.round(tpsa * 10) / 10, canonical: canonical || smiles };
}

function illustrativeAxes(rng) {
  const pick = (pairs) => {
    const r = rng(); let acc = 0;
    for (const [v, w] of pairs) { acc += w; if (r <= acc) return v; }
    return pairs[pairs.length - 1][0];
  };
  const reasons = [];
  const admet = pick([["pass", 0.5], ["caution", 0.3], ["abstain", 0.2]]);
  if (admet === "abstain") reasons.push("shift_weight_high");
  const target = pick([["pass", 0.55], ["caution", 0.3], ["abstain", 0.15]]);
  const struct = pick([["pass", 0.4], ["caution", 0.35], ["abstain", 0.25]]);
  if (struct === "abstain") reasons.push("applicability_domain_out");
  return { admet, target, struct, reasons };
}

function standardise(smiles, index) {
  const p = approxParse(smiles);
  if (!p) return null;
  const rng = seededRand(p.canonical + "-" + index);
  const { admet, target, struct, reasons } = illustrativeAxes(rng);
  const overall = meet(admet, target, struct);
  const docking = struct === "abstain" ? null : Math.round((-11 + rng() * 7) * 10) / 10;
  const sa = Math.round((1 + rng() * 5) * 10) / 10;
  const similarity = Math.round((0.1 + rng() * 0.8) * 100) / 100;
  return {
    index, compound_id: "CMP-" + String(index).padStart(5, "0"), smiles,
    canonical: p.canonical, mw: p.mw, hbd: p.hbd, tpsa: p.tpsa,
    admet, target, struct, overall, reasons, docking_score: docking, sa, similarity,
  };
}

function parseLibrary(text) {
  const lines = text.split(/\r?\n/).map((s) => s.trim()).filter(Boolean).slice(0, 10000);
  const records = [], rejected = [];
  lines.forEach((line, k) => {
    const smiles = line.split(",")[0].split(/\s+/)[0];
    const rec = standardise(smiles, k + 1);
    if (rec) records.push(rec); else rejected.push("row " + (k + 1) + ": " + line + " — invalid structure");
  });
  return { records, rejected };
}

// Pareto: non-dominated rows only, no weighted sum.
function paretoFront(rows) {
  const front = [];
  for (const cand of rows) {
    let dominated = false;
    for (const o of rows) {
      if (o === cand) continue;
      const noWorse = o.sim >= cand.sim && o.sa <= cand.sa;
      const better = o.sim > cand.sim || o.sa < cand.sa;
      if (noWorse && better) { dominated = true; break; }
    }
    if (!dominated) front.push(cand);
  }
  return front;
}

const $ = (id) => document.getElementById(id);
let STATE = [];

function badge(v) { return '<span class="badge b-' + v + '">' + LABEL[v] + "</span>"; }

function renderRows(records) {
  const frontIds = new Set(paretoFront(records.map((r) => ({ sim: r.similarity, sa: r.sa, ref: r }))).map((x) => x.ref.compound_id));
  const tb = $("results").querySelector("tbody");
  tb.innerHTML = "";
  records.forEach((r) => {
    const tr = document.createElement("tr");
    tr.innerHTML =
      "<td>" + r.compound_id + "</td><td>" + r.canonical + "</td><td>" + r.mw + "</td>" +
      "<td>" + badge(r.admet) + "</td><td>" + badge(r.target) + "</td><td>" + badge(r.struct) + "</td>" +
      "<td>" + badge(r.overall) + "</td><td>" + (r.docking_score ?? "—") + "</td>" +
      "<td>" + (r.reasons.join(",") || "—") + "</td>";
    if (!frontIds.has(r.compound_id)) tr.style.opacity = "0.55";
    tr.onclick = () => {
      document.querySelectorAll("tbody tr").forEach((x) => x.classList.remove("sel"));
      tr.classList.add("sel");
      showDossier(r);
    };
    tb.appendChild(tr);
  });
  return frontIds.size;
}

function showDossier(r) {
  $("dossierWrap").classList.remove("hidden");
  $("dossier").textContent =
    "Compound dossier · " + r.compound_id + "\n" +
    "Canonical SMILES (approx): " + r.canonical + "\n" +
    "MW " + r.mw + " · HBD " + r.hbd + " · TPSA " + r.tpsa + "\n\n" +
    "ADMET axis: " + LABEL[r.admet] + " (illustrative)\n" +
    "Target axis: " + LABEL[r.target] + " · EGFR wild-type · biochemical IC50\n" +
    "Structure axis: " + LABEL[r.struct] + " · docking_score " + r.docking_score + " (not an affinity)\n" +
    "Applicability similarity: " + r.similarity + " · SA score " + r.sa + " (heuristic)\n" +
    "Overall verdict: " + LABEL[r.overall] + "\n" +
    "Abstention reasons: " + (r.reasons.join(", ") || "none") + "\n\n" +
    "Traceability: screening_demo · dataset_version=synthetic-fixture · model_version=illustrative\n" +
    "No abstain/invalid prediction exposes a confident point estimate. Scores are not experimental evidence.";
  $("dossierWrap").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function animateStages(counts, nRec, nRej, nFront) {
  const stages = [
    "Stage 1 · Chemical quality — " + nRec + " valid, " + nRej + " rejected",
    "Stage 2 · ADMET risk (illustrative) — predict " + counts.pass + ", caution " + counts.caution + ", abstain " + counts.abstain,
    "Stage 3 · Target activity — EGFR wild-type · biochemical IC50 (illustrative)",
    "Stage 4 · Structure-aware scoring — docking + pose plausibility (illustrative)",
    "Stage 5 · Pareto prioritisation — " + nFront + " non-dominated of " + nRec,
  ];
  const ol = $("stages");
  ol.innerHTML = "";
  $("progress").classList.remove("hidden");
  stages.forEach((s, k) => {
    const li = document.createElement("li");
    li.style.animationDelay = k * 0.28 + "s";
    li.innerHTML = '<span class="dot"></span><span class="txt">' + s + "</span>";
    ol.appendChild(li);
  });
}

function run() {
  const file = $("file").files[0];
  const reader = new FileReader();
  const go = (text) => {
    const { records, rejected } = parseLibrary(text);
    if (!records.length) { alert("No valid structures found. Paste SMILES or drop a file."); return; }
    STATE = records;
    const counts = { pass: 0, caution: 0, abstain: 0, fail: 0 };
    records.forEach((r) => counts[r.overall]++);
    const nFront = renderRows(records);
    animateStages(counts, records.length, rejected.length, nFront);
    $("resultsWrap").classList.remove("hidden");
    $("rejected").textContent = rejected.join("\n") || "No rejected inputs.";
    $("rejBox").classList.toggle("hidden", rejected.length === 0);
    $("resultsWrap").scrollIntoView({ behavior: "smooth", block: "start" });
  };
  if (file) reader.onload = (e) => go(e.target.result); else go($("smiles").value);
  if (file) reader.readAsText(file);
}

const drop = $("drop"), fileInput = $("file");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("hover"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("hover"); }));
drop.addEventListener("drop", (e) => {
  if (e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; $("smiles").value = "[loaded " + e.dataTransfer.files[0].name + "]"; }
});
$("run").addEventListener("click", run);
