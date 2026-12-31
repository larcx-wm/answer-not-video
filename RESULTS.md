# Results: Honest odds before a robot moves

Verdict: fails

**Why:** an ordinary method gave better odds than the world model from the same few local attempts. The world model's odds were honest, but on two of the three sets of sites every ordinary method that was checked was honest too.

Rounds 1 and 2a happened **in simulation**. Round 2b uses recordings of real robots. The [plan](PLAN.md) was frozen before any simulated test site was made, and before any picture-based method was scored on a real test site. Each set of sites was scored once.

## In short

- **The best rival won on all three sets of new sites**, with 50, 100 and 250 local attempts. It learns from the local attempts what a failure looks like, labels all the old recordings with that, and trains an ordinary network on them.
- **That rival is partly the world model.** It also reads the world model's memory of the site, which was learned without labels. Against the best rival without any part of the world model it was about equal: -0.002 [-0.004, +0.001].
- **The forecast, the heart of the idea, did not help.** Added to the strongest network it made the odds slightly worse. It did help a weaker network, the one that sees through the world model's own eye.
- **An ordinary network with the same logs was not shown to be worse.** With the other sites' labels it did better than everything built on the forecast.
- **An engineer with the logs was much better** than all of them, with exact measurements that a real robot would first have to get.
- **On real robots** the test was too weak to say anything.

## How to read the numbers

A **gain** is how much better the world model's odds are than the rival's (Brier score, averaged over fresh tries of the same grab). **A minus sign means the world model is worse.** The least gain that counts is 0.005, about 4% of the way from "always say the site's own failure rate" to "know the true odds". Brackets are 95% intervals over sites. Everybody gets the same 50 labelled attempts from the new site, unless a line says otherwise.

## Round 1

80 new sites from the same ranges as the training sites, 8,000 grabs, 3 world models with different random starts.

| Mark | World model against | Gain | Passed? |
|---|---|---|---|
| 1. Useful | the best rival | -0.014 [-0.017, -0.012] | **No, worse** |
| 2. Honest | of the grabs it calls 30 to 40%, 32 to 33% fail | | **Yes** |
| 3. Lasts | the same rival, 100 attempts | -0.014 [-0.016, -0.011] | **No, worse** |
| 4. Beats an engineer with only local attempts | 21 exact measurements | -0.008 [-0.012, -0.005] | **No, worse** |
| | the site's own failure rate | +0.027 [+0.023, +0.031] | Yes |
| 5. The forecast helps | the strongest network without it | -0.005 [-0.006, -0.004] | **No, slightly worse** |
| 6. A new question (reported only) | a network trained on the other sites' labels | -0.018 [-0.022, -0.015] | **No, worse** |
| Lead at 250 | the best rival, 250 attempts | -0.013 [-0.016, -0.011] | **No, worse** |

It did beat the small classifiers that only see the local attempts: +0.014 [+0.011, +0.017].

![How much each method knows](results/charts/round1_known.png)

"Best rival" in this chart also reads the world model's site memory.

**In plain words.** Say a person takes over the riskiest fifth of the grabs at each site. This share of all failures is then caught. (Thought of after round 1 was scored, so it is not a mark.)

| | Round 1 | Physics outside | Looks outside |
|---|---|---|---|
| Picking at random | 20% | 20% | 20% |
| World model | 36% | 24% | 31% |
| Best rival | 40% | 25% | 34% |
| Engineer with the logs | 50% | 30% | 49% |
| Knowing the true odds | 52% | 31% | 51% |

**Work at a new site** (mark 7, reported only). On one processor thread, without a graphics card, the world model needs about 2.5 minutes before it can answer. The best rival needs about 3 hours, because it trains three networks with their own eyes (worked out from a short timed run). That is the one clear advantage of the world model. But the same quick method without the forecast was slightly better in round 1 (by 0.002).

## Round 2

### 2a. Sites outside the training range, in simulation

The strongest objection to round 1 is that its new sites look like the training sites. So here are 40 sites with friction, weights, grip, calibration and shakiness outside the training range, and 40 with the camera, light and table colour outside it. No choice was made again.

| World model against | Physics outside | Looks outside |
|---|---|---|
| **1. The best rival** | -0.004 [-0.006, -0.002], **slightly worse** | -0.007 [-0.011, -0.004], **worse** |
| The site's own failure rate | +0.012 [+0.007, +0.017] | +0.016 [+0.012, +0.020] |
| Small classifiers on the local attempts | 0.000 [-0.005, +0.005] | +0.005 [+0.001, +0.008] |
| 21 exact measurements | -0.009 [-0.015, -0.003] | -0.018 [-0.024, -0.013] |
| **2. Honest:** of the grabs it calls 30 to 40% | 39 to 42% fail, **yes, just** | 33% fail, **yes** |

- **In the idea's favour:** with physics outside the range the world model still passed the honesty test, and its best rival just missed it. The tape measure passed too.
- **But careful:** at those sites its low odds are too rosy. Of the grabs it calls about 16%, 27% fail. The mark does not test that range.
- With physics outside the range it did no better than the small classifiers, which it beat in round 1.

![When it says 35%, do 35% fail?](results/charts/honesty.png)

![Every comparison](results/charts/gains.png)

### 2b. Real robots

[RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026) has thousands of real attempts by robot policies. Seven sites were held out one at a time. The question was whether a forecast from the first picture helps to say "this will get less than half done". The forecaster here is a small network, not the world model of rounds 1 and 2a.

**Too weak to say:** +0.001 [-0.002, +0.003], where 0.002 would count. Even the *real* later pictures hardly helped at these sites: +0.001 [-0.005, +0.007]. So there was almost nothing for a forecast to win, and this round says little about the idea.

![Real robots](results/charts/round2b_real.png)

## Why it lost

These are measurements beside the marks, so take them as hints.

- **The eye matters more than the forecast.** The same ordinary network with an eye trained on labels beats the one with the world model's eye by 0.025 in round 1, and by 0.011 to 0.012 in round 2. The world model learns without labels, so nobody tells it which details decide a grab.
- **The forecast adds a little only where the eye is weak:** +0.007 [+0.005, +0.008] on the world model's own eye in round 1, and less than counts in round 2.
- **The forecast hardly uses the site.** With the attempts of a wrong site in its memory, the odds get only 0.001 worse, which can't be told from zero.
- **The site memory seems to be the useful part.** It improved the best rival by 0.013 [+0.011, +0.015] in round 1 and by 0.004 and 0.009 in round 2. Those two versions also differ in how their eye was trained, so this needs a test of its own.

## What this does not show

- It is one simulated grab that lasts a second, and one small world model that squeezes a picture into 128 numbers. A larger one, or a longer task, could do better.
- The forecast was not tuned on the new site's own attempts. That might help.
- The intervals cover new sites for these 3 trained models, not new training runs. The best rival's three eyes are the same in all 3 comparisons.
- Whether a company would want this needs people to ask, not a test.

More limits are in the [plan](PLAN.md#limits-known-before-the-start).

## Changed after the plan was frozen

No pass mark, choice or model changed. One chart label was corrected ("worse" became "slightly worse" where the plan says so), and `code/afterwards.py` was added for the numbers in plain words. The plan's log has the times.
