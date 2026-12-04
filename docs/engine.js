// JS port of handreview's parser (src/handreview/parser.py) and review pipeline
// (src/handreview/graph.py + llm.py): plan -> parallel street reviews -> judge -> retry
// rejected streets -> finalize. Same prompts, same judge rules, same retry/timeout handling.
// tests/test_web_parity.py checks the parser against the Python one.

export const STREETS = ["preflop", "flop", "turn", "river"];
const HEADER = /Hand #(?<id>\w+).*?\$?(?<sb>[\d.]+)\/\$?(?<bb>[\d.]+)/;
const SEAT = /^Seat (?<seat>\d+): (?<name>.+?) \(\$?(?<stack>[\d.]+)/;
const DEALT = /^Dealt to (?<name>.+?) \[(?<cards>[^\]]+)\]/;
const BOARD = /^\*\*\* (?<street>FLOP|TURN|RIVER) \*\*\*(?<cards>.*)/;
const ACTION = /^(?<name>[^:]+): (?<verb>posts|folds|checks|calls|bets|raises)(?: (?:small|big) blind)?(?: \$?(?<a>[\d.]+))?(?: to \$?(?<to>[\d.]+))?/;

export class ParseError extends Error {}

const fmt = (x) => String(+x);  // Python's :g for these amounts

export function parseHand(text) {
  const lines = text.trim().split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const m0 = lines.length ? lines[0].match(HEADER) : null;
  if (!m0) throw new ParseError("missing 'Hand #<id> ... <sb>/<bb>' header");
  const hand = { id: m0.groups.id, smallBlind: +m0.groups.sb, bigBlind: +m0.groups.bb, stacks: {},
                 hero: null, heroCards: [], board: [], actions: Object.fromEntries(STREETS.map((s) => [s, []])) };
  let street = "preflop", m;
  for (const line of lines.slice(1)) {
    if ((m = line.match(SEAT))) hand.stacks[m.groups.name] = +m.groups.stack;
    else if ((m = line.match(DEALT))) { hand.hero = m.groups.name; hand.heroCards = m.groups.cards.split(/\s+/); }
    else if ((m = line.match(BOARD))) {
      street = m.groups.street.toLowerCase();
      hand.board = [...m.groups.cards.matchAll(/\[([^\]]+)\]/g)].map((x) => x[1]).join(" ").split(/\s+/).filter(Boolean);
    } else if (line.startsWith("***")) continue;
    else if ((m = line.match(ACTION))) {
      if (!(m.groups.name in hand.stacks)) throw new ParseError(`action by unseated player: '${m.groups.name}'`);
      hand.actions[street].push({ player: m.groups.name, verb: m.groups.verb, amount: +(m.groups.to || m.groups.a || 0) });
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
      if (a.verb === "raises") committed[a.player] = a.amount;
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
