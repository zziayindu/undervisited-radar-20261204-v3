[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zziayindu/undervisited-radar-20261204-v3/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/zziayindu/undervisited-radar-20261204-v3/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

My entry for the [Undervisited Radar competition](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500): a pure-stdlib Python program that reads one snapshot of Roblox game records and ranks the under-25,000-visit games most likely to pass 100,000 visits within the next 30 days.

## How it works

1. **Week shape.** The platform's drift — the median ratio of last-7-days to first-7-days visits over the established games — tells which kind of week this is. A falling platform means nothing breaks out; a flat one a few; a rising one a flood. The pick count follows the shape at the low end of each type's range (0 / 3 / 5 / 10), because every extra pick past the true breakout count only grows the score's denominator.
2. **Two rankers.** A logistic model over twelve per-game features (recent level vs the rate still needed, growth slopes, favorites share, session length, spike size, history coverage, visits, age, peak recency), fitted on the 12 public practice snapshots; and a forward projection of 30-day visits from the recent daily level times a growth multiplier, with spike games capped. The final order blends the two rankings by average rank (0.7 logistic, 0.3 projection).
3. **Output.** The top picks for the week shape, as `{"ranked": [...]}`.

## Practice results

On the kit's 12 public practice snapshots: mean nDCG **0.6723**, 10 of 12 above the 0.4 bar, and the worked example scores 1.0. Each case runs in about 0.05–0.09 s locally, far inside the 2 s cap, and repeated runs write identical bytes.

## Run it

```sh
python3 main.py <snapshot.in> [output-dir]
```

With no arguments it reads `/input/<id>.in` and writes `/output/<id>.out`, as the grader does. No third-party packages, no network, no randomness.
