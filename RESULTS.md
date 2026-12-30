# Results: Honest odds before a robot moves

**Round 1 is done. Round 2 is running, so there is no verdict yet.** Everything below happened in simulation. The plan was frozen before these test sites existed: [PLAN.md](PLAN.md).

## In short

- The world model's odds are honest: of the grabs it calls 30 to 40%, about 32% really fail.
- But an ordinary method says better odds with the same few local attempts. So far the idea loses.
- The forecast, the heart of the idea, did not help. It made the strongest networks slightly worse.

## Round 1

80 new simulated sites, 8,000 grabs, 3 world models with different random starts. Each method got the same 50, 100 or 250 labelled attempts from the new site. The least gain that counts is 0.005 in Brier score. A minus sign means the world model is worse.

| Mark | World model against | Gain with 95% interval | Passed? |
|---|---|---|---|
| 1. Useful, 50 attempts | "label the logs yourself" | -0.014 [-0.017, -0.012] | **No, worse** |
| 2. Honest | of the grabs called 30 to 40%, 32 to 33% fail | | **Yes** |
| 3. Lasts, 100 attempts | the same rival | -0.014 [-0.016, -0.011] | **No, worse** |
| 4. Beats an engineer with only local attempts | 21 exact measurements | -0.008 [-0.012, -0.005] | **No, worse** |
| | the site's own failure rate | +0.027 [+0.023, +0.031] | Yes |
| 5. The forecast helps | the same network without it | -0.005 [-0.006, -0.004] | **No, slightly worse** |
| 6. A new question (reported only) | network trained on the other sites' labels | -0.018 [-0.022, -0.015] | **No, worse** |
| Lead at 250 attempts | the rival of mark 1 | -0.013 [-0.016, -0.011] | **No, worse** |

![How much each method knows](results/charts/round1_known.png)

In this chart, "best rival" also reads the world model's site memory.

**In plain words** (worked out afterwards, not a mark): say a person takes over the riskiest fifth of the grabs. Then the world model catches 36% of all failures and the best rival 40%. Guessing at random catches 20%, and knowing the true odds 52%.

![Every comparison](results/charts/gains.png)
