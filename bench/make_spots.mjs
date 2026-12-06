// node bench/make_spots.mjs  ->  bench/spots.json
//
// Builds the bluff-catching benchmark: river spots where hero faces a bet and must call or fold.
// The opponent is one of max-exploit's five archetype bots, which are explicit policies, so its
// range at the decision is exact (Bayes over every action it took) and so is the EV of calling:
//   EV(call) = equity_vs_range * (pot + call) - call,   EV(fold) = 0
// Hands are bot-vs-bot (a Balanced hero), seeded, and the set is balanced per opponent type between
// spots where calling is right and spots where folding is right, so "always call" scores 50%.
import { writeFileSync } from "node:fs";
import { ARCHETYPES, candidates, policy } from "./vendor/max-exploit-core/bots.js";
import { COMBOS, cardStr, categoryOf, evaluate } from "./vendor/max-exploit-core/cards.js";
import { BB, legal, mulberry32, pot } from "./vendor/max-exploit-core/holdem.js";
import { equityVsRange, posterior, replay } from "./vendor/max-exploit-core/reader.js";
import { simulate } from "./vendor/max-exploit-core/sim.js";

const PER_SIDE = 20;                       // per opponent type: 20 "call is right" + 20 "fold is right"
const MIN_EDGE_BB = 0.5;                   // skip coin flips: |EV(call)| must be at least this
const STREETS = ["preflop", "flop", "turn", "river"];
const bb = (chips) => +(chips / BB).toFixed(2);
const uniform = new Float64Array(COMBOS.length).fill(1);

function narrate(rec, upTo) {
  // one line per street in big blinds; "to" is the street total, like a hand history
  const lines = STREETS.map(() => []);
  replay({ ...rec, log: rec.log.slice(0, upTo) }, (s, e) => {
    const who = e.seat === rec.heroSeat ? "hero" : "villain";
    const facing = s.bet[1 - e.seat] > s.bet[e.seat];
    const verb = e.type === "bet" || e.type === "raise"
      ? (facing || s.street === 0 ? `raises to ${bb(e.to)}bb` : `bets ${bb(e.to)}bb`)
      : e.type === "call" ? `calls ${bb(legal(s).owe)}bb` : `${e.type}s`;
    lines[e.street].push(`${who} ${verb}`);
  });
  return lines;
}

const spots = [];
for (const [vi, villain] of Object.keys(ARCHETYPES).entries()) {
  const prof = ARCHETYPES[villain], want = { call: PER_SIDE, fold: PER_SIDE };
  const recs = simulate("balanced", [villain], 60000, mulberry32(9000 + vi));
  for (const rec of recs) {
    if (!want.call && !want.fold) break;
    // the first river decision where hero faces a bet (cheap to find; only then read the range)
    let state = null, at = -1;
    replay(rec, (s, e, i) => { if (at < 0 && e.seat === rec.heroSeat && s.street === 3 && legal(s).owe > 0) { state = s; at = i; } });
    if (at < 0) continue;
    const L = legal(state), P = pot(state);
    const range = posterior(rec, 1 - rec.heroSeat, prof, at, [...rec.hole[rec.heroSeat], ...state.board]);
    const eq = equityVsRange(rec.hole[rec.heroSeat], state.board, range).eq;
    // same formula as reader.grade: pot already holds villain's bet
    const d = { i: at, pot: P, owe: L.owe, eq, need: L.owe / (P + L.owe), evCall: eq * (P + L.owe) - L.owe };
    if (Math.abs(d.evCall) < MIN_EDGE_BB * BB) continue;
    const best = d.evCall > 0 ? "call" : "fold";
    if (!want[best]) continue;
    const hole = rec.hole[rec.heroSeat], board = state.board;
    // what each archetype would do in hero's seat here (probability of continuing)
    const bots = {};
    for (const [k, p] of Object.entries(ARCHETYPES)) {
      const c = candidates(state, p), pr = policy(state, hole, p, c);
      bots[k] = +(1 - (pr[c.findIndex((x) => x.type === "fold")] ?? 0)).toFixed(4);
    }
    const lines = narrate(rec, d.i);
    want[best] -= 1;
    spots.push({
      id: `${villain}-${rec.id}`,
      villain, villain_name: prof.name, villain_style: `${prof.tag}: ${prof.blurb}`,
      hero_position: rec.button === rec.heroSeat ? "button (small blind, in position postflop)" : "big blind (out of position postflop)",
      stacks_bb: 100,
      hero: hole.map(cardStr), board: board.map(cardStr),
      made_hand: categoryOf(evaluate([...hole, ...board])),
      streets: Object.fromEntries(STREETS.map((s, i) => [s, lines[i]])),
      pot_bb: bb(d.pot), to_call_bb: bb(d.owe),          // pot already includes villain's bet
      need_equity: +d.need.toFixed(4),
      equity_vs_range: +d.eq.toFixed(4),
      equity_vs_random: +equityVsRange(hole, board, uniform).eq.toFixed(4),
      ev_call_bb: +(d.evCall / BB).toFixed(3),
      best, bots,
    });
  }
  if (want.call || want.fold) throw new Error(`not enough spots vs ${villain}: ${JSON.stringify(want)}`);
}
writeFileSync(new URL("./spots.json", import.meta.url), JSON.stringify({
  description: "River bluff-catching spots vs max-exploit's archetype bots. EV(call) is exact against the bot's Bayesian range.",
  seed: 9000, per_side: PER_SIDE, min_edge_bb: MIN_EDGE_BB, spots,
}, null, 1) + "\n");
console.log(`${spots.length} spots`, Object.fromEntries(Object.keys(ARCHETYPES).map((k) => [k, spots.filter((s) => s.villain === k).length])));
