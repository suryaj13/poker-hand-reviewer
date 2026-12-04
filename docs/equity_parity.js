// echo '{"hands":[[...7 cards]], "spots":[[hole, board]]}' | node docs/equity_parity.js
import { readFileSync } from "node:fs";
import { describe, equity, evaluate7 } from "./engine.js";

const inp = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify({
  scores: inp.hands.map((h) => evaluate7(h)),
  spots: inp.spots.map(([hole, board]) => [describe(hole, board), board.length >= 4 ? equity(hole, board) : equity(hole, board, 20000)]),
}));
