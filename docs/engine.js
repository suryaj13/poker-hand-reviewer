// JS port of handreview's parser (src/handreview/parser.py) and review pipeline
// (src/handreview/graph.py + llm.py): plan -> parallel street reviews -> judge -> retry
// rejected streets -> finalize. Same prompts, same judge rules, same retry/timeout handling.
// tests/test_web_parity.py checks the parser against the Python one.

export const STREETS = ["preflop", "flop", "turn", "river"];
// thousands come with commas ("1,000/2,000", "raises 2,000 to 4,000"); see parser.py
const NUM = String.raw`(?<![\d,.])\d[\d,]*(?:\.\d+)?`;
const num = (x) => +x.replaceAll(",", "");
const HEADER = new RegExp(String.raw`Hand #(?<id>\w+).*?\$?(?<sb>${NUM})\/\$?(?<bb>${NUM})`);
const SEAT = new RegExp(String.raw`^Seat (?<seat>\d+): (?<name>.+?) \(\$?(?<stack>${NUM})`);
const DEALT = /^Dealt to (?<name>.+?) \[(?<cards>[^\]]+)\]/;
const BOARD = /^\*\*\* (?<street>FLOP|TURN|RIVER) \*\*\*(?<cards>.*)/;
const ANTE = new RegExp(String.raw`^(?<name>[^:]+): posts the ante \$?(?<a>${NUM})`);
const ACTION = new RegExp(String.raw`^(?<name>[^:]+): (?<verb>posts|folds|checks|calls|bets|raises)(?: (?:small|big) blind)?(?: \$?(?<a>${NUM}))?(?: to \$?(?<to>${NUM}))?`);

export class ParseError extends Error {}

// The browser does hold'em math only. Omaha plays exactly two hole cards, so its equity and
// made hands would come out wrong here: refuse it, and every game parser.py refuses too.
const NOT_HOLDEM = /Omaha|Hi\/Lo|5 Card|6 Card|Courchevel|Stud|Razz|Draw|Badugi|HORSE|8-Game|Mixed/i;

const fmt = (x) => String(+x);  // Python's :g for these amounts

export function parseHand(text) {
  const lines = text.trim().split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const m0 = lines.length ? lines[0].match(HEADER) : null;
  if (!m0) throw new ParseError("missing 'Hand #<id> ... <sb>/<bb>' header");
  const game = lines[0].match(NOT_HOLDEM);
  if (game) throw new ParseError(`the web app reviews hold'em only ('${game[0]}' in the header); 4-card Omaha works in the Python CLI: handreview <file>`);
  const hand = { id: m0.groups.id, smallBlind: num(m0.groups.sb), bigBlind: num(m0.groups.bb), stacks: {},
                 hero: null, heroCards: [], board: [], actions: Object.fromEntries(STREETS.map((s) => [s, []])) };
  let street = "preflop", m;
  for (const line of lines.slice(1)) {
    if ((m = line.match(SEAT))) hand.stacks[m.groups.name] = num(m.groups.stack);
    else if ((m = line.match(DEALT))) { hand.hero = m.groups.name; hand.heroCards = m.groups.cards.split(/\s+/); }
    else if ((m = line.match(BOARD))) {
      street = m.groups.street.toLowerCase();
      hand.board = [...m.groups.cards.matchAll(/\[([^\]]+)\]/g)].map((x) => x[1]).join(" ").split(/\s+/).filter(Boolean);
    } else if (line.startsWith("***")) continue;
    else if ((m = line.match(ANTE) || line.match(ACTION))) {
      if (!(m.groups.name in hand.stacks)) throw new ParseError(`action by unseated player: '${m.groups.name}'`);
      const raw = m.groups.to || m.groups.a;
      hand.actions[street].push({ player: m.groups.name, verb: m.groups.verb || "antes", amount: raw ? num(raw) : 0 });
    }
  }
  if (hand.hero === null) throw new ParseError("no 'Dealt to' line, can't tell who hero is");
  return hand;
}

export const streetsPlayed = (h) => STREETS.filter((s) => h.actions[s].length);
export const boardOn = (h, s) => h.board.slice(0, { preflop: 0, flop: 3, turn: 4, river: 5 }[s]);
export function streetSummary(h, s) {
  const acts = h.actions[s].map((a) => `${a.player} ${a.verb}${a.amount ? ` ${fmt(a.amount)}` : ""}`).join(", ");
  return `${s} | board: ${boardOn(h, s).join(" ") || "-"} | ${acts}`;
}

export function potByStreet(h) {
  let pot = 0;
  const out = {};
  for (const s of STREETS) {
    const committed = {};
    for (const a of h.actions[s]) {
      if (a.verb === "antes") pot += a.amount;  // dead money: not part of anyone's street bet
      else if (a.verb === "raises") committed[a.player] = a.amount;
      else if (["posts", "calls", "bets"].includes(a.verb)) committed[a.player] = (committed[a.player] || 0) + a.amount;
    }
    const live = Object.values(committed).sort((x, y) => y - x).concat([0]);
    const acts = h.actions[s];
    if (acts.length && acts[acts.length - 1].verb === "folds") live[0] = live[1];
    pot += live.reduce((x, y) => x + y, 0);
    if (acts.length) out[s] = pot;
  }
  return out;
}

// -- pot math at hero's decisions (mirrors pot.py) -----------------------------------------
export function decisions(h) {
  const total = Object.fromEntries(Object.keys(h.stacks).map((p) => [p, 0]));
  const folded = new Set();
  const out = [];
  for (const street of STREETS) {
    const streetIn = Object.fromEntries(Object.keys(h.stacks).map((p) => [p, 0]));
    for (const a of h.actions[street]) {
      if (a.player === h.hero && a.verb !== "posts" && a.verb !== "antes") {
        const behind = h.stacks[h.hero] - total[h.hero];
        const call = Math.min(Math.max(...Object.values(streetIn)) - streetIn[h.hero], behind);
        const cap = h.stacks[h.hero];
        const pot = Object.values(total).reduce((x, y) => x + y, 0);
        let winnable = total[h.hero] + call;
        for (const [p, v] of Object.entries(total)) if (p !== h.hero) winnable += Math.min(v, cap);
        const live = Object.keys(h.stacks).filter((p) => p !== h.hero && !folded.has(p)).map((p) => h.stacks[p] - total[p]);
        out.push({ street, verb: a.verb, pot, toCall: call, winnable: call ? winnable : pot, behind,
                   effective: Math.min(behind, live.length ? Math.max(...live) : 0) });
      }
      if (a.verb === "folds") folded.add(a.player);
      else if (a.verb === "antes") total[a.player] += a.amount;
      else if (a.verb === "raises") { total[a.player] += a.amount - streetIn[a.player]; streetIn[a.player] = a.amount; }
      else if (["posts", "calls", "bets"].includes(a.verb)) { total[a.player] += a.amount; streetIn[a.player] += a.amount; }
    }
  }
  return out;
}

const pct = (x) => `${Math.floor(x * 100 + 0.5)}%`;
const oneDp = (x) => (Number.isFinite(x) ? (Math.floor(x * 10 + 0.5) / 10).toFixed(1) : "-");

export function potLine(h, street) {
  const parts = decisions(h).filter((d) => d.street === street).map((d) => {
    const facing = d.toCall
      ? `facing ${fmt(d.toCall)} to call into ${fmt(d.pot)} (pot ${fmt(d.winnable)} after the call), a call needs ${pct(d.toCall / d.winnable)} equity`
      : `pot ${fmt(d.pot)}, nothing to call`;
    return `before hero ${d.verb}: ${facing}; effective stack ${fmt(d.effective)} (SPR ${oneDp(d.pot ? d.effective / d.pot : Infinity)})`;
  });
  return parts.length ? `Pot math: ${parts.join("; ")}.` : "";
}

// -- LLM plumbing (mirrors llm.call_json) -------------------------------------------------
export class LLMError extends Error {
  constructor(reasons) { super(reasons.join("; ")); this.reasons = reasons; }
}

function stripFences(text) {
  text = text.trim();
  if (text.startsWith("```")) {
    text = text.includes("\n") ? text.split("\n").slice(1).join("\n") : "";
    const i = text.lastIndexOf("```");
    if (i >= 0) text = text.slice(0, i);
  }
  return text.trim();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function callJson(llm, prompt, required, { retries = 2, timeoutS = 30, backoffS = 0.5, onAttempt } = {}) {
  const reasons = [];
  for (let attempt = 0; attempt <= retries; attempt++) {
    const full = reasons.length ? `${prompt}\n\nYour last answer failed: ${reasons[reasons.length - 1]}. Fix it.` : prompt;
    try {
      let timer;
      const timeout = new Promise((_, rej) => { timer = setTimeout(() => rej(new Error("__timeout")), timeoutS * 1000); });
      let raw;
      try { raw = await Promise.race([llm(full), timeout]); } finally { clearTimeout(timer); }
      let data;
      try { data = JSON.parse(stripFences(raw)); } catch (e) { throw new Error(`invalid JSON: ${e.message}`); }
      if (typeof data !== "object" || data === null || Array.isArray(data)) throw new Error("expected a JSON object");
      const missing = [...required].filter((k) => !(k in data)).sort();
      if (missing.length) throw new Error(`missing keys [${missing.map((k) => `'${k}'`).join(", ")}]`);
      return data;
    } catch (e) {
      if (e.name === "AuthError") throw e;
      reasons.push(`attempt ${attempt + 1}: ${e.message === "__timeout" ? `timed out after ${timeoutS}s` : e.message}`);
      onAttempt?.(reasons[reasons.length - 1]);
    }
    if (attempt < retries) await sleep(backoffS * 2 ** attempt * 1000);
  }
  throw new LLMError(reasons);
}

export function anthropicLLM(apiKey, model = "claude-sonnet-5-5", maxTokens = 1024, usage = {}) {
  return async (prompt) => {
    const res = await fetch("https://api.anthropic.com/v1/messages", {
      method: "POST",
      headers: { "content-type": "application/json", "x-api-key": apiKey, "anthropic-version": "2023-06-01",
                 "anthropic-dangerous-direct-browser-access": "true" },
      body: JSON.stringify({ model, max_tokens: maxTokens, messages: [{ role: "user", content: prompt }] }),
    });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401 || res.status === 403) {
      const e = new Error(body?.error?.message || "API key rejected"); e.name = "AuthError"; throw e;
    }
    if (!res.ok) throw new Error(`API ${res.status}: ${body?.error?.message || res.statusText}`);
    usage.input = (usage.input || 0) + (body.usage?.input_tokens || 0);
    usage.output = (usage.output || 0) + (body.usage?.output_tokens || 0);
    return body.content?.[0]?.text ?? "";
  };
}

// Any OpenAI-compatible chat-completions endpoint (OpenRouter, Groq, a keyless gateway, a local Ollama).
export function openAICompatLLM(baseUrl, apiKey, model, maxTokens = 1024, usage = {}) {
  return async (prompt) => {
    const res = await fetch(`${baseUrl.replace(/\/+$/, "")}/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", ...(apiKey ? { authorization: `Bearer ${apiKey}` } : {}) },
      body: JSON.stringify({ model, max_tokens: maxTokens, temperature: 0, messages: [{ role: "user", content: prompt }] }),
    });
    const body = await res.json().catch(() => ({}));
    if (res.status === 401 || res.status === 403) {
      const e = new Error(body?.error?.message || "API key rejected"); e.name = "AuthError"; throw e;
    }
    if (!res.ok) throw new Error(`API ${res.status}: ${body?.error?.message || res.statusText}`);
    usage.input = (usage.input || 0) + (body.usage?.prompt_tokens || 0);
    usage.output = (usage.output || 0) + (body.usage?.completion_tokens || 0);
    return body.choices?.[0]?.message?.content ?? "";
  };
}

// -- the graph -----------------------------------------------------------------------------
export const REVIEW_KEYS = ["street", "hero_action", "grade", "reason", "better_line"];
export const GRADES = ["blunder", "good", "mistake", "ok"];
const pyList = (xs) => `[${xs.map((x) => `'${x}'`).join(", ")}]`;
const pyDict = (o) => `{${Object.entries(o).map(([k, v]) => `'${k}': ${Number.isInteger(v) ? v.toFixed(1) : v}`).join(", ")}}`;

export async function reviewHand(hand, llm, { maxRounds = 2, timeoutS = 30, emit = () => {} } = {}) {
  const errors = [];
  const played = streetsPlayed(hand);
  // plan
  emit({ node: "plan", phase: "start" });
  let focus;
  try {
    const prompt = "You are a poker coach. Given this NLHE hand, list which streets contain hero " +
      "decisions worth reviewing.\n" + `Hero: ${hand.hero} holding ${hand.heroCards.join(" ")}\n` +
      played.map((s) => streetSummary(hand, s)).join("\n") + '\nReturn JSON: {"focus": ["preflop", ...]}';
    focus = (await callJson(llm, prompt, ["focus"], { timeoutS })).focus.filter((s) => played.includes(s));
    if (!focus.length) focus = played;
  } catch (e) {
    if (e.name === "AuthError") throw e;
    errors.push(`plan: ${e.message}`);
    focus = played;
  }
  emit({ node: "plan", phase: "end", focus });

  const reviews = {};
  let feedback = {}, rejected = [], round = 0, targets = focus;
  for (;;) {
    // review_street, fanned out in parallel (LangGraph Send)
    await Promise.all(targets.map(async (street) => {
      emit({ node: "review", street, round, phase: "start", feedback: feedback[street] });
      const prompt = `Review hero's play on the ${street} only.\n` +
        `Hero: ${hand.hero} holding ${hand.heroCards.join(" ")}, blinds ${fmt(hand.smallBlind)}/${fmt(hand.bigBlind)}, stacks ${pyDict(hand.stacks)}\n` +
        `${streetSummary(hand, street)}\n` +
        `${equityLine(hand, street)}\n` +
        (potLine(hand, street) ? `${potLine(hand, street)}\n` : "") +
        (feedback[street] ? `A judge rejected your previous review: ${feedback[street]}\n` : "") +
        `grade must be one of ${pyList(GRADES)}.\n` + 'Return JSON: {"street", "hero_action", "grade", "reason", "better_line"}';
      try {
        const review = await callJson(llm, prompt, REVIEW_KEYS, { timeoutS,
          onAttempt: (why) => emit({ node: "review", street, round, phase: "retry", why }) });
        review.street = street;
        reviews[street] = review;
        emit({ node: "review", street, round, phase: "end", review });
      } catch (e) {
        if (e.name === "AuthError") throw e;
        errors.push(`review ${street}: ${e.message}`);
        emit({ node: "review", street, round, phase: "error", error: e.message });
      }
    }));
    // judge
    feedback = {};
    for (const street of focus) {
      const r = reviews[street];
      if (!r) feedback[street] = "no review produced";
      else if (!GRADES.includes(r.grade)) feedback[street] = `grade '${r.grade}' not in ${pyList(GRADES)}`;
      else if (["mistake", "blunder"].includes(r.grade) && !String(r.better_line ?? "").trim()) feedback[street] = "graded a mistake but gave no better line";
      else if (String(r.reason ?? "").trim().split(/\s+/).filter(Boolean).length < 5) feedback[street] = "reason too short to be useful";
    }
    rejected = Object.keys(feedback);
    round += 1;
    emit({ node: "judge", round, rejected, feedback });
    if (rejected.length && round < maxRounds) { targets = rejected; continue; }
    break;
  }
  const report = { hand_id: hand.id, reviews: focus.filter((s) => reviews[s]).map((s) => reviews[s]),
                   unresolved: rejected, rounds: round, errors };
  emit({ node: "finalize", report });
  return report;
}

// The scripted model from tests/test_graph.py, for the no-key demo of sample hand #1001.
export function scriptedDemoLLM({ delayMs = 600 } = {}) {
  const good = (street, grade = "ok") => JSON.stringify({ street, hero_action: "x", grade,
    reason: "standard play given ranges and stack depth", better_line: "" });
  const reviews = {
    flop: [good("flop")],
    turn: [JSON.stringify({ street: "turn", hero_action: "check", grade: "meh", reason: "?", better_line: "" })],
    river: [JSON.stringify({ street: "river", hero_action: "fold", grade: "mistake", reason: "bad fold", better_line: "" }),
            good("river", "mistake").replace('"better_line":""', '"better_line":"call, villain bluffs missed draws here"')],
  };
  const calls = {};
  return async (prompt) => {
    if (delayMs) await sleep(delayMs * (0.8 + Math.random() * 0.8));
    if (prompt.startsWith("You are a poker coach")) return JSON.stringify({ focus: ["flop", "turn", "river"] });
    const street = prompt.match(/on the (\w+) only/)[1];
    const n = calls[street] = (calls[street] ?? -1) + 1;
    const script = reviews[street] || [good(street)];
    return script[Math.min(n, script.length - 1)];
  };
}

// -- hand evaluation + equity (mirrors src/handreview/equity.py) ----------------------------
const RANKS = "23456789TJQKA", SUITS = "cdhs";
const CATEGORIES = ["high card", "one pair", "two pair", "three of a kind", "straight", "flush",
  "full house", "four of a kind", "straight flush"];
export const DECK = [...RANKS].flatMap((r) => [...SUITS].map((s) => r + s));
const cardOf = (c) => [RANKS.indexOf(c[0].toUpperCase()), SUITS.indexOf(c[1].toLowerCase())];

function straightHigh(mask) {
  const bits = (mask << 1) | ((mask >> 12) & 1);
  for (let hi = 12; hi >= 3; hi--) if (((bits >> (hi - 3)) & 0b11111) === 0b11111) return hi;
  return -1;
}

export function evaluate7(cards) {
  const counts = new Array(13).fill(0), suits = [[], [], [], []];
  for (const c of cards) { const [r, s] = cardOf(c); counts[r]++; suits[s].push(r); }
  const score = (cat, kick) => { let v = cat; const k = [...kick, 0, 0, 0, 0, 0].slice(0, 5); for (const x of k) v = v * 16 + x; return v; };
  for (const s of suits) if (s.length >= 5) { const hi = straightHigh(s.reduce((m, r) => m | (1 << r), 0)); if (hi >= 0) return score(8, [hi]); }
  const byCount = [];
  for (let r = 12; r >= 0; r--) if (counts[r]) byCount.push([counts[r], r]);
  byCount.sort((a, b) => b[0] - a[0] || b[1] - a[1]);
  if (byCount[0][0] === 4) {
    const quad = byCount[0][1];
    let kick = -1; for (let r = 12; r >= 0; r--) if (counts[r] && r !== quad) { kick = r; break; }
    return score(7, [quad, kick]);
  }
  const trips = byCount.filter(([c]) => c === 3).map(([, r]) => r), pairs = byCount.filter(([c]) => c === 2).map(([, r]) => r);
  if (trips.length && (trips.length > 1 || pairs.length)) return score(6, [trips[0], Math.max(...trips.slice(1), ...pairs)]);
  for (const s of suits) if (s.length >= 5) return score(5, [...s].sort((a, b) => b - a).slice(0, 5));
  const hi = straightHigh(counts.reduce((m, c, r) => (c ? m | (1 << r) : m), 0));
  if (hi >= 0) return score(4, [hi]);
  const singles = []; for (let r = 12; r >= 0; r--) if (counts[r] === 1) singles.push(r);
  if (trips.length) return score(3, [trips[0], ...singles.slice(0, 2)]);
  if (pairs.length >= 2) {
    const rest = []; for (let r = 12; r >= 0; r--) if (counts[r] && r !== pairs[0] && r !== pairs[1]) rest.push(r);
    return score(2, [pairs[0], pairs[1], ...rest.slice(0, 1)]);
  }
  if (pairs.length) return score(1, [pairs[0], ...singles.slice(0, 3)]);
  return score(0, singles.slice(0, 5));
}

export function drawsOf(hole, board) {
  if (!board.length || board.length >= 5) return [];
  const cards = [...hole, ...board].map(cardOf), out = [];
  for (let s = 0; s < 4; s++) if (cards.filter(([, x]) => x === s).length === 4 && hole.some((c) => cardOf(c)[1] === s)) out.push("flush draw");
  const mask = cards.reduce((m, [r]) => m | (1 << r), 0);
  if (straightHigh(mask) < 0) {
    const completing = [...Array(13).keys()].filter((r) => !((mask >> r) & 1) && straightHigh(mask | (1 << r)) >= 0);
    if (completing.length >= 2) out.push("open-ended straight draw"); else if (completing.length) out.push("gutshot straight draw");
  }
  return out;
}

function made(hole, board) {
  const v = evaluate7([...hole, ...board]), cat = Math.floor(v / 2 ** 20), top = Math.floor(v / 2 ** 16) % 16;
  if ([1, 3, 7].includes(cat)) return `${CATEGORIES[cat]} (${RANKS[top]}s)`;
  if (cat === 2) return `two pair (${RANKS[top]}s and ${RANKS[Math.floor(v / 2 ** 12) % 16]}s)`;
  if (cat === 4 || cat === 8) return `${CATEGORIES[cat]} (${RANKS[top]}-high)`;
  return CATEGORIES[cat];
}

export function describe(hole, board) {
  if (!board.length) {
    const [a, b] = hole.map((c) => cardOf(c)[0]).sort((x, y) => y - x);
    const kind = a === b ? "pocket pair" : cardOf(hole[0])[1] === cardOf(hole[1])[1] ? "suited" : "offsuit";
    return `${RANKS[a]}${RANKS[b]} ${kind}`;
  }
  const extra = drawsOf(hole, board);
  return made(hole, board) + (extra.length ? ` + ${extra.join(" + ")}` : "");
}

function combos(arr, k, start = 0, cur = [], out = []) {
  if (cur.length === k) { out.push([...cur]); return out; }
  for (let i = start; i < arr.length; i++) { cur.push(arr[i]); combos(arr, k, i + 1, cur, out); cur.pop(); }
  return out;
}

export function equity(hero, board, iters = 3000, seed = 0) {
  const dead = new Set([...hero, ...board]), deck = DECK.filter((c) => !dead.has(c)), need = 5 - board.length;
  let win = 0, total = 0;
  const tally = (v, b) => { const h = evaluate7([...hero, ...b]), w = evaluate7([...v, ...b]); win += h > w ? 1 : h === w ? 0.5 : 0; total++; };
  if (need <= 1) {
    // exact, as equity.py does it: hero scored once per runout, villain hands grouped by
    // (ranks, which cards are the one suit that can flush) and each group scored once
    for (const run of combos(deck, need)) {
      const b = [...board, ...run], rest = deck.filter((c) => !run.includes(c));
      const h = evaluate7([...hero, ...b]);
      const perSuit = [0, 0, 0, 0];
      for (const c of b) perSuit[cardOf(c)[1]]++;
      const fs = perSuit.findIndex((n) => n >= 3);
      const code = rest.map((c) => { const [r, s] = cardOf(c); return r * 2 + (s === fs ? 1 : 0); });
      const groups = new Map();
      for (let i = 0; i < rest.length; i++) {
        for (let j = i + 1; j < rest.length; j++) {
          const x = code[i], y = code[j], key = x <= y ? x * 32 + y : y * 32 + x, g = groups.get(key);
          if (g) g.n++; else groups.set(key, { v: [rest[i], rest[j]], n: 1 });
        }
      }
      for (const { v, n } of groups.values()) {
        const w = evaluate7([...v, ...b]);
        win += n * (h > w ? 1 : h === w ? 0.5 : 0);
        total += n;
      }
    }
    return win / total;
  }
  let a = (seed + 1) >>> 0;
  const rnd = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  for (let i = 0; i < iters; i++) {
    const d = [...deck];
    for (let j = 0; j < 2 + need; j++) { const k = j + Math.floor(rnd() * (d.length - j)); [d[j], d[k]] = [d[k], d[j]]; }
    tally(d.slice(0, 2), [...board, ...d.slice(2, 2 + need)]);
  }
  return win / total;
}

export const equityLine = (hand, street) => {
  const board = boardOn(hand, street);
  return `Computed: hero has ${describe(hand.heroCards, board)}; equity vs a random hand ${Math.round(100 * equity(hand.heroCards, board))}%. Use these numbers, don't guess.`;
};
