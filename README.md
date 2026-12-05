# Undervisited Radar

[![Competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/fahrimoh004-stack/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/fahrimoh004-stack/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [Undervisited Radar bounty on make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
rank the games under 25,000 total visits that are likeliest to pass 100,000
visits within 30 days, at most 10 picks, likeliest first.

## Approach

A game breaks out by compounding, not by already being big. A single spike
that is fading looks large today and goes nowhere; a small game doubling
every few days covers the gap to 100,000 inside the month. So each eligible
game is described by:

- the log-linear trend of its 14 daily visit counts (overall and last
  week) and the fitted current daily level;
- 30-day projections of that trend under two growth-decay rates, divided
  by the visits still needed to reach 100,000;
- staying power, proxied by the share of visits that became favorites and
  by average session length, interacted with the projection;
- age and launch shape: new launches, spike height, how far the last day
  has fallen from the peak, and trend-fit residuals;
- the platform drift of the week, the median trend of established games
  (25,000+ visits), which separates the week kinds cleanly in the public
  practice snapshots: viral weeks drift up about +0.027/day, normal weeks
  are flat, quiet weeks drift down about -0.01/day, and weeks where
  nothing broke out drift down about -0.023/day.

A gradient-boosted ensemble of 150 depth-2 trees (`trees.py`, fitted
offline on the 12 public practice snapshots with class-weighted logistic
loss) scores every eligible game. The shortlist length follows the week
kind inferred from the drift: empty when the platform is sinking (only an
empty list scores in a nothing-broke-out week), 4 picks in a quiet week
(2-4 breakouts), 6 in a normal week (4-8), 10 in a viral week (11-18).
Extra wrong picks cost score once the list is longer than the number of
breakouts, so the list stays short when few games can plausibly break out.

Leave-one-snapshot-out validation on the practice snapshots: mean score
0.71, 11 of 12 snapshots at or above the 0.4 bar, and all three
nothing-broke-out weeks answered with an empty list. On the full practice
set the program passes every public example, including the brief's example
(`g114` alone).

## Running

Standard library only, Python 3.13, no network, deterministic. Reads every
`/input/<id>.in` (`MAKEFUN_INPUT_DIR` overrides) and writes
`/output/<id>.out` (`MAKEFUN_OUTPUT_DIR` overrides) as
`{"ranked": ["g123", ...]}`.

## License

MIT, see [LICENSE](LICENSE).
