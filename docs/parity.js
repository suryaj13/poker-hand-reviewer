// node docs/parity.js <hand files...> -> parsed hands as JSON, plus a scripted pipeline run
import { readFileSync } from "node:fs";
import { STREETS, parseHand, potByStreet, potLine, reviewHand, scriptedDemoLLM } from "./engine.js";

const hands = process.argv.slice(2).map((f) => {
  const h = parseHand(readFileSync(f, "utf8"));
  return { id: h.id, small_blind: h.smallBlind, big_blind: h.bigBlind, stacks: h.stacks, hero: h.hero,
           hero_cards: h.heroCards, board: h.board, pots: potByStreet(h),
           pot_lines: Object.fromEntries(STREETS.map((s) => [s, potLine(h, s)])),
           actions: Object.fromEntries(Object.entries(h.actions).map(([s, as]) => [s, as.map((a) => [a.player, a.verb, a.amount])])) };
});
const report = await reviewHand(parseHand(readFileSync(process.argv[2], "utf8")), scriptedDemoLLM({ delayMs: 0 }), { maxRounds: 2 });
console.log(JSON.stringify({ hands, report }));
