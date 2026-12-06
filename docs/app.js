import { ParseError, anthropicLLM, openAICompatLLM, boardOn, describe, equity, parseHand, potByStreet, reviewHand,
         scriptedDemoLLM, streetsPlayed } from "./engine.js";

const $ = (id) => document.getElementById(id);
const SAMPLES = [
  ["sample_1.txt", "#1001 · AK, river fold vs bet"],
  ["sample_2.txt", "#1002 · JJ in a 3-bet pot"],
  ["sample_3.txt", "#1003 · 76s check-raise, rivers a straight"],
];
const C = { panel: "#1c1c1c", line: "#3a3a3a", fg: "#f5f5f5", muted: "#a3a3a3", blue: "#7cb5ff",
            green: "#4ade80", red: "#fb7185", purple: "#c4a7ff", orange: "#fbbf24" };
const SUITS = { h: ["♥", "r"], d: ["♦", "r"], s: ["♠", "b"], c: ["♣", "b"] };
let mode = "demo", sample1 = "", hand = null, running = false;
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const money = (x) => `$${+x}`;

// -- key handling (never leaves the browser except to api.anthropic.com) ----------------
try { const k = localStorage.getItem("phr_key"); if (k) { $("key").value = k; $("remember").checked = true; } } catch { /* storage blocked */ }
$("remember").addEventListener("change", () => {
  try { $("remember").checked ? localStorage.setItem("phr_key", $("key").value) : localStorage.removeItem("phr_key"); } catch { /* ignore */ }
});
$("key").addEventListener("input", () => { try { if ($("remember").checked) localStorage.setItem("phr_key", $("key").value); } catch { /* ignore */ } });

document.querySelectorAll("#mode button").forEach((b) => b.addEventListener("click", () => {
  mode = b.dataset.m;
  document.querySelectorAll("#mode button").forEach((x) => x.classList.toggle("on", x === b));
  $("live-opts").style.display = mode === "live" ? "" : "none";
  hint();
}));
$("rounds").addEventListener("input", () => { $("v-rounds").textContent = $("rounds").value; });

function hint() {
  const isS1 = $("hand").value.trim() === sample1.trim();
  $("modehint").textContent = mode === "demo"
    ? (isS1 ? "demo replays tests/test_graph.py: flop passes, river gets rejected then fixed, turn ends unresolved."
            : "demo mode only replays hand #1001. Switch to real model to review this hand.")
    : "a review makes about 4–8 model calls.";
  $("go").disabled = running || !hand || (mode === "demo" && !isS1);
}

// -- table ------------------------------------------------------------------------------
const card = (c) => { const [sym, col] = SUITS[c.slice(-1)] || ["?", "b"]; return `<div class="pc ${col}">${esc(c.slice(0, -1).replace("T", "10"))}<span>${sym}</span></div>`; };
function renderTable() {
  if (!hand) { $("felt").innerHTML = '<div class="empty">no hand parsed</div>'; return; }
  const pots = potByStreet(hand);
  const streets = streetsPlayed(hand).map((s) => {
    const b = boardOn(hand, s), shown = s === "flop" ? b : s === "preflop" ? [] : b.slice(-1);
    const acts = hand.actions[s].map((a) => `<div class="${a.player === hand.hero ? "h" : ""}">${esc(a.player)} ${a.verb}${a.amount ? `${a.verb === "raises" ? " to" : ""} ${money(a.amount)}` : ""}</div>`).join("");
    const eq = equity(hand.heroCards, b), pct = Math.round(eq * 100);
    const col = pct >= 65 ? "var(--green)" : pct >= 45 ? "var(--orange)" : "var(--red)";
    return `<div class="st"><h4>${s} · pot ${money(pots[s])}</h4><div class="cards">${shown.map(card).join("")}</div>
      <div class="made">${esc(describe(hand.heroCards, b))}</div>
      <div class="eq" title="hero equity vs a uniformly random hand"><div style="width:${pct}%;background:${col}"></div><span>${pct}% vs random</span></div>
      <div class="acts">${acts}</div></div>`;
  }).join("");
  $("felt").innerHTML = `<div class="st"><h4>${esc(hand.hero)} (hero) · ${money(hand.smallBlind)}/${money(hand.bigBlind)}</h4><div class="cards">${hand.heroCards.map(card).join("")}</div>
    <div class="acts">${Object.entries(hand.stacks).map(([n, s]) => `<div class="${n === hand.hero ? "h" : ""}">${esc(n)} ${money(s)}</div>`).join("")}</div></div>${streets}`;
}

function parse() {
  try {
    hand = parseHand($("hand").value);
    $("parse").className = "parse ok";
    $("parse").textContent = `✓ parsed hand #${hand.id}: ${Object.keys(hand.stacks).length} players, ${streetsPlayed(hand).join(" → ")}`;
  } catch (e) {
    hand = null;
    $("parse").className = "parse bad";
    $("parse").textContent = e instanceof ParseError ? `✗ ${e.message}` : `✗ ${e.message}`;
  }
  renderTable(); drawGraph({}); hint();
}
$("hand").addEventListener("input", parse);

// -- pipeline graph ----------------------------------------------------------------------
function drawGraph(st) {
  const streets = hand ? streetsPlayed(hand) : ["flop", "turn", "river"];
  const W = 900, H = 250, ys = streets.map((_, i) => H / 2 + (i - (streets.length - 1) / 2) * 52);
  const color = (s) => ({ run: C.blue, ok: C.green, bad: C.red, warn: C.orange, skip: C.line }[s] || C.line);
  const node = (x, y, w, label, sub, s) => `<g><rect x="${x - w / 2}" y="${y - 21}" width="${w}" height="42" rx="9" fill="${s && s !== "skip" ? color(s) + "26" : C.panel}" stroke="${color(s)}" stroke-width="${s === "run" ? 2.5 : 1.5}">${s === "run" ? '<animate attributeName="stroke-opacity" values="1;.35;1" dur="1s" repeatCount="indefinite"/>' : ""}</rect>
      <text x="${x}" y="${y + (sub ? -3 : 5)}" text-anchor="middle" font-size="14" font-weight="700" fill="${s === "skip" ? C.muted : C.fg}">${label}</text>${sub ? `<text x="${x}" y="${y + 13}" text-anchor="middle" font-size="11" fill="${C.muted}">${esc(sub)}</text>` : ""}</g>`;
  const edge = (x1, y1, x2, y2, c = C.line) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="1.4" marker-end="url(#ah)"/>`;
  let svg = `<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="${C.line}"/></marker></defs>`;
  streets.forEach((s, i) => { svg += edge(170, H / 2, 290, ys[i]) + edge(450, ys[i], 550, H / 2); });
  svg += edge(730, H / 2, 768, H / 2);
  svg += `<path d="M 640 ${H / 2 - 24} C 630 18, 430 6, 390 ${ys[0] - 26}" fill="none" stroke="${C.red}" stroke-dasharray="5 4" stroke-opacity=".6" marker-end="url(#ah)"/><text x="560" y="24" font-size="11" fill="${C.red}" fill-opacity=".8">retry rejected streets</text>`;
  svg += node(88, H / 2, 164, "plan", st.planSub, st.plan);
  streets.forEach((s, i) => { svg += node(370, ys[i], 160, `review ${s}`, st.sub?.[s], st[s] || (st.focus && !st.focus.includes(s) ? "skip" : undefined)); });
  svg += node(640, H / 2, 180, "judge", st.judgeSub, st.judge);
  svg += node(834, H / 2, 120, "finalize", st.finSub, st.fin);
  $("graph").innerHTML = svg;
}

// -- run ---------------------------------------------------------------------------------
function log(msg, cls = "") { $("log").insertAdjacentHTML("beforeend", `<div class="${cls}">${esc(msg)}</div>`); $("log").scrollTop = 1e9; }

$("go").addEventListener("click", async () => {
  if (!hand || running) return;
  const live = mode === "live";
  if (live && PROVIDERS[$("provider").value].key && !PROVIDERS[$("provider").value].custom && !$("key").value.trim()) { $("modehint").textContent = "paste an API key for this provider first."; return; }
  running = true; hint();
  $("log").innerHTML = ""; $("report").innerHTML = '<div class="empty">running…</div>';
  $("demotag").innerHTML = live ? "" : '<span class="demo-tag">scripted test model, not AI</span>';
  const usage = {}, st = { sub: {} }, t0 = performance.now();
  const llm = live ? liveLLM(usage) : scriptedDemoLLM();
  const ts = () => `${((performance.now() - t0) / 1000).toFixed(1)}s`;
  const emit = (e) => {
    if (e.node === "plan") {
      st.plan = e.phase === "start" ? "run" : "ok";
      if (e.focus) { st.focus = e.focus; st.planSub = `focus: ${e.focus.join(", ")}`; log(`${ts()} plan → review ${e.focus.join(", ")}`, "ok"); }
      else log(`${ts()} plan: picking streets worth reviewing…`, "run");
    } else if (e.node === "review") {
      if (e.phase === "start") { st[e.street] = "run"; st.sub[e.street] = `round ${e.round + 1}`; log(`${ts()} review ${e.street} (round ${e.round + 1})${e.feedback ? ` with judge feedback: "${e.feedback}"` : ""}`, "run"); }
      if (e.phase === "retry") { st[e.street] = "warn"; log(`${ts()} review ${e.street}: ${e.why}, retrying`, "warn"); }
      if (e.phase === "end") { st[e.street] = "ok"; st.sub[e.street] = `grade: ${e.review.grade}`; log(`${ts()} review ${e.street} → ${e.review.grade}`, "ok"); }
      if (e.phase === "error") { st[e.street] = "bad"; st.sub[e.street] = "failed"; log(`${ts()} review ${e.street} failed: ${e.error}`, "bad"); }
    } else if (e.node === "judge") {
      st.judge = e.rejected.length ? "bad" : "ok";
      st.judgeSub = e.rejected.length ? `round ${e.round}: reject ${e.rejected.join(", ")}` : `round ${e.round}: all ok`;
      for (const s of e.rejected) { st[s] = "bad"; st.sub[s] = "rejected"; log(`${ts()} judge rejects ${s}: ${e.feedback[s]}`, "bad"); }
      if (!e.rejected.length) log(`${ts()} judge round ${e.round}: all reviews pass`, "ok");
    } else if (e.node === "finalize") {
      st.fin = e.report.unresolved.length ? "warn" : "ok";
      st.finSub = `${e.report.rounds} round${e.report.rounds > 1 ? "s" : ""}`;
      log(`${ts()} finalize: ${e.report.reviews.length} reviews, ${e.report.unresolved.length} unresolved`, e.report.unresolved.length ? "warn" : "ok");
    }
    drawGraph(st);
  };
  try {
    const report = await reviewHand(hand, llm, { maxRounds: +$("rounds").value, emit });
    renderReport(report, usage, live, ts());
  } catch (e) {
    $("report").innerHTML = `<div class="unres">${e.name === "AuthError" ? "API key rejected: " : ""}${esc(e.message)}</div>`;
    log(`${ts()} stopped: ${e.message}`, "bad");
  }
  running = false; hint();
});

function renderReport(r, usage, live, took) {
  const g = (x) => ["good", "ok", "mistake", "blunder"].includes(x) ? `g-${x}` : "g-bad";
  const cards = r.reviews.map((v) => `<div class="rv"><div class="top"><b>${esc(v.street)}</b><span class="grade ${g(v.grade)}">${esc(v.grade)}</span></div>
      <div class="k">hero action</div><p>${esc(v.hero_action)}</p><div class="k">why</div><p>${esc(v.reason)}</p>
      ${String(v.better_line || "").trim() ? `<div class="k">better line</div><p>${esc(v.better_line)}</p>` : ""}</div>`).join("");
  const unres = r.unresolved.length ? `<div class="unres">⚠ unresolved after ${r.rounds} judge rounds: <b>${r.unresolved.join(", ")}</b>. Reported, not silently passed.</div>` : "";
  const errs = r.errors.length ? `<div class="unres">errors: ${esc(r.errors.join(" · "))}</div>` : "";
  const meta = `<div class="small" style="margin-top:10px">${took} · ${r.rounds} judge round${r.rounds > 1 ? "s" : ""}${live ? ` · ${usage.input || 0} in / ${usage.output || 0} out tokens` : " · scripted demo"}</div>`;
  $("report").innerHTML = `<div class="reviews">${cards || '<div class="empty">no reviews produced</div>'}</div>${unres}${errs}${meta}<details><summary>raw report JSON</summary><pre>${esc(JSON.stringify(r, null, 2))}</pre></details>`;
}

// -- model selection ---------------------------------------------------------------------
// Keys never leave the browser except to the provider you pick.
const PROVIDERS = {
  anthropic: { key: "Anthropic API key", hint: "sk-ant-…", models: ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"] },
  openrouter: { base: "https://openrouter.ai/api/v1", key: "OpenRouter API key", hint: "sk-or-…", models: ["meta-llama/llama-3.3-70b-instruct:free"] },
  groq: { base: "https://api.groq.com/openai/v1", key: "Groq API key", hint: "gsk_…", models: ["llama-3.3-70b-versatile"] },
  llm7: { base: "https://api.llm7.io/v1", fixedKey: "unused", models: ["gpt-4.1-nano-2025-04-14"] },
  custom: { custom: true, key: "API key (if the endpoint needs one)", hint: "", models: [] },
};
function providerChanged() {
  const p = PROVIDERS[$("provider").value];
  $("key-row").style.display = p.fixedKey ? "none" : "";
  $("base-row").style.display = p.custom ? "" : "none";
  $("key-label").textContent = p.key || ""; $("key").placeholder = p.hint || "";
  $("model-ids").innerHTML = p.models.map((m) => `<option value="${m}">`).join("");
  $("model").value = p.models[0] || ""; $("model").placeholder = p.custom ? "model id" : "";
}
$("provider").addEventListener("change", providerChanged);
providerChanged();
function liveLLM(usage) {
  const id = $("provider").value, p = PROVIDERS[id], key = p.fixedKey || $("key").value.trim(), model = $("model").value.trim();
  if (id === "anthropic") return anthropicLLM(key, model, 1024, usage);
  return openAICompatLLM(p.custom ? $("base").value.trim() : p.base, key, model, 1024, usage);
}

// -- benchmark leaderboard (docs/benchmark.json, written by `handreview-bench report`) -----
fetch("benchmark.json").then((r) => (r.ok ? r.json() : null)).then((b) => {
  if (!b) return;
  const rows = Object.entries(b.baselines).map(([name, s]) => ({ name, s, cls: name.startsWith("oracle") ? "oracle" : "" }));
  for (const m of b.models) for (const [cond, s] of Object.entries(m.conditions || {})) rows.push({ name: `${m.model} · ${cond}`, s, cls: "model" });
  rows.sort((x, y) => x.s.ev_loss_bb - y.s.ev_loss_bb);
  const max = Math.max(...rows.map((r) => r.s.ev_loss_bb));
  $("bench-note").textContent = `Hero faces a river bet from one of max-exploit's five bots and must call or fold. The bots are explicit strategies, so the range behind each bet, and the value of calling, are exact. A model is scored by the big blinds it gives up per decision.` +
    (b.models.some((m) => Object.keys(m.conditions || {}).length) ? " Each model is run three ways: on the hand alone (history), with computed facts added (facts), and with a one-line read on the opponent (read)." : " No model has been run yet; the rows below are baselines that need no model.");
  $("bench-rows").innerHTML = rows.map((r) => `<div class="brow ${r.cls}"><span>${esc(r.name)}</span><span class="t"><i style="width:${(100 * r.s.ev_loss_bb) / max}%"></i></span><span class="n">${(100 * r.s.accuracy).toFixed(1)}%, ${r.s.ev_loss_bb.toFixed(2)} bb</span></div>`).join("");
  $("bench").style.display = "";
}).catch(() => {});

// -- boot ------------------------------------------------------------------------------
async function loadSample(file) {
  $("hand").value = await fetch(`hands/${file}`).then((r) => r.text());
  document.querySelectorAll("#samples .chip").forEach((c) => c.classList.toggle("on", c.dataset.f === file));
  parse();
}
$("samples").innerHTML = SAMPLES.map(([f, label]) => `<span class="chip" data-f="${f}">${label}</span>`).join("");
document.querySelectorAll("#samples .chip").forEach((c) => c.addEventListener("click", () => loadSample(c.dataset.f)));
sample1 = await fetch("hands/sample_1.txt").then((r) => r.text());
await loadSample("sample_1.txt");
if (mode === "demo" && !$("go").disabled) $("go").click();  // show the pipeline working on arrival
