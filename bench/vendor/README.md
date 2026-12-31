`max-exploit-core/` is a copy of `web/src/core` from [max-exploit](https://github.com/suryaj13/max-exploit)
(the heads-up engine, the five archetype bots, exact Bayesian range reading and the river grader).
It is only used by `bench/make_spots.mjs` to build `bench/spots.json`; nothing at runtime imports it.
