// node bench/make_train_spots.mjs --shard 0 --per-villain 400 --out train-0.jsonl
//
// Training spots for a small local model: the same river call-or-fold spots as the benchmark
// (bench/make_spots.mjs), from different seeds, written one JSON object per line. Nothing is
// balanced here: every qualifying spot is kept, so the natural call/fold mix is visible and the
// trainer decides how to sample. bench/check_train_spots.py drops any spot that also appears in the
// 200-spot test set before anything is trained on it.
import { createWriteStream } from "node:fs";
import { ARCHETYPES, candidates, policy } from "./vendor/max-exploit-core/bots.js";
import { COMBOS, cardStr, categoryOf, evaluate } from "./vendor/max-exploit-core/cards.js";
import { BB, legal, mulberry32, pot } from "./vendor/max-exploit-core/holdem.js";
import { equityVsRange, posterior, replay } from "./vendor/max-exploit-core/reader.js";
import { simulate } from "./vendor/max-exploit-core/sim.js";

const arg = (name, dflt) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? dflt : process.argv[i + 1]; };
const SHARD = +arg("shard", 0), PER_VILLAIN = +arg("per-villain", 400), OUT = arg("out", `train-${SHARD}.jsonl`);
const CHUNK = 2000;                        // hands simulated per batch
const MIN_EDGE_BB = 0.5;                   // same cut as the benchmark: skip coin flips
const TEST_SEEDS = [9000, 9001, 9002, 9003, 9004];   // the benchmark's seeds; never reused here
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


const out = createWriteStream(OUT);
const made = {};
for (const [vi, villain] of Object.keys(ARCHETYPES).entries()) {
  const prof = ARCHETYPES[villain];
  made[villain] = 0;
  for (let chunk = 0; made[villain] < PER_VILLAIN; chunk++) {
    const seed = 1_000_000 + SHARD * 100_000 + vi * 10_000 + chunk;
    if (TEST_SEEDS.includes(seed)) throw new Error("seed collides with the benchmark");
    for (const rec of simulate("balanced", [villain], CHUNK, mulberry32(seed))) {
      if (made[villain] >= PER_VILLAIN) break;
      let state = null, at = -1;
      replay(rec, (s, e, i) => { if (at < 0 && e.seat === rec.heroSeat && s.street === 3 && legal(s).owe > 0) { state = s; at = i; } });
      if (at < 0) continue;
      const L = legal(state), P = pot(state);
      const range = posterior(rec, 1 - rec.heroSeat, prof, at, [...rec.hole[rec.heroSeat], ...state.board]);
      const eq = equityVsRange(rec.hole[rec.heroSeat], state.board, range).eq;
      const evCall = eq * (P + L.owe) - L.owe;
      if (Math.abs(evCall) < MIN_EDGE_BB * BB) continue;
      const hole = rec.hole[rec.heroSeat], board = state.board, lines = narrate(rec, at);
      made[villain] += 1;
      out.write(JSON.stringify({
        id: `${villain}-s${seed}-${rec.id}`,
        villain, villain_name: prof.name, villain_style: `${prof.tag}: ${prof.blurb}`,
        hero_position: rec.button === rec.heroSeat ? "button (small blind, in position postflop)" : "big blind (out of position postflop)",
        stacks_bb: 100,
        hero: hole.map(cardStr), board: board.map(cardStr),
        made_hand: categoryOf(evaluate([...hole, ...board])),
        streets: Object.fromEntries(STREETS.map((s, i) => [s, lines[i]])),
        pot_bb: bb(P), to_call_bb: bb(L.owe),
        need_equity: +(L.owe / (P + L.owe)).toFixed(4),
        equity_vs_range: +eq.toFixed(4),
        equity_vs_random: +equityVsRange(hole, board, uniform).eq.toFixed(4),
        ev_call_bb: +(evCall / BB).toFixed(3),
        best: evCall > 0 ? "call" : "fold",
      }) + "\n");
    }
  }
}
out.end(() => console.log(`shard ${SHARD}:`, JSON.stringify(made)));
