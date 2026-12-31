# Results: Honest odds before a robot moves

Verdict: fails

**Why:** another method gave better odds from the same few local attempts. It borrows the world model's memory of the site. The best method that borrows nothing was about as good as the world model, not better and not worse. The world model's odds were honest, but on two of the three sets of sites so were those of every other method that was checked.

Rounds 1 and 2a happened **in simulation**. Round 2b uses recordings of real robots. The [plan](PLAN.md) was frozen before any of the simulated sites scored here was made (earlier ones were thrown away unscored), and before any picture-based method was scored on a real test site. Each set of sites was scored once.

## In short

What we call "the world model" is its best version. It uses the same trick as the best rival: learn from the local attempts what a failure looks like, label all the old recordings with that, and train a network on them. But it does so with the world model's own eye, its site memory and its forecast.

Round 1, 50 local attempts. **A minus sign means the world model is worse**, brackets are 95% intervals, and 0.005 is the least gain that counts.

- Against the best rival: **worse**, -0.014 [-0.017, -0.012]. That rival also reads the world model's site memory. It won on all three sets of new sites, with 50, 100 and 250 local attempts.
- Against the best rival without any part of the world model: **about equal**, -0.002 [-0.004, +0.001].
- Against small classifiers that see only the local attempts: **better**, +0.014 [+0.011, +0.017].
- The world model with its forecast against the same without it: **slightly worse**, -0.0017 [-0.0030, -0.0005].
- The forecast added to the strongest network: **slightly worse**, -0.0048 [-0.0059, -0.0038]. Added to a weaker network that sees through the world model's eye: **better**, +0.0067 [+0.0053, +0.0082].

And:

- **An ordinary network with the same logs was not shown to be worse.** With the other sites' labels it did better than everything built on the forecast.
- **An engineer with the logs was much better** than all of them, with exact measurements that a real robot would first have to get.
- **On real robots** the test was too weak to say anything.

## How to read the numbers

A **gain** is how much better the world model's odds are than the rival's (Brier score, averaged over fresh tries of the same grab). The least gain that counts, 0.005, is about 4% of the way from "always say the site's own failure rate" to "know the true odds". The intervals are over sites. Everybody gets the same 50 labelled attempts from the new site, unless a line says otherwise.

The methods that label the old recordings train one network for all new sites at once. A check on 21 sites found no sign that this flatters the world model.

## Round 1

80 new sites from the same ranges as the training sites, 8,000 grabs, 3 world models with different random starts.

| Mark | World model against | Gain | Passed? |
|---|---|---|---|
| 1. Useful | the best rival | -0.014 [-0.017, -0.012] | **No, worse** |
| 2. Honest | of the grabs it calls 30 to 40%, 32 to 33% fail | | **Yes** |
| 3. Lasts | the same rival, 100 attempts | -0.014 [-0.016, -0.011] | **No, worse** |
| 4. Beats an engineer with only local attempts | 21 exact measurements | -0.008 [-0.012, -0.005] | **No, worse** |
| | the site's own failure rate | +0.026 [+0.023, +0.030] | Yes |
| 5. The forecast helps | the strongest network, which is also the same network without it | -0.0048 [-0.0059, -0.0038] | **No, slightly worse** (just under 0.005) |
| 6. A new question (reported only) | a network trained on the other sites' labels | -0.018 [-0.022, -0.014] | **No, worse** |
| Lead at 250 | the best rival, 250 attempts | -0.013 [-0.016, -0.011] | **No, worse** |

The lead over the small classifiers shrinks with more local attempts, from 0.014 to 0.007 at 250. The exact measurements pull ahead of the world model, from 0.008 to 0.030.

![How much each method knows](results/charts/round1_known.png)

**In plain words.** Say a person takes over the riskiest fifth of the grabs at each site. This share of all failures is then caught. (Thought of after round 1 was scored, so it is not a mark.)

| | Round 1 | Physics outside | Looks outside |
|---|---|---|---|
| Picking at random | 20% | 20% | 20% |
| World model | 36% | 24% | 31% |
| Best rival without any part of the world model | 36% | 24% | 30% |
| Best rival | 40% | 25% | 34% |
| Engineer with the logs | 50% | 30% | 49% |
| Knowing the true odds | 52% | 31% | 51% |

The last row is up to 1 point too high, because the same redraws rank the grabs and count the failures.

**Work at a new site** (mark 7, reported only), on one processor thread and without a graphics card. The long times are worked out from short timed runs.

| | Time before it can answer |
|---|---|
| World model | about 2.5 minutes |
| The same without the forecast | about 3 minutes |
| Best rival | about 3 hours |
| Best rival without any part of the world model | about 4 hours |

**That is the one clear advantage of the world model:** it is about as good as the best rival that borrows nothing, and about a hundred times quicker at a new site. But the speed comes from its ready-made picture code, not from the forecast. The version without the forecast does about as well: -0.002, +0.003 and +0.001 on the three sets as scored, and within about 0.001 on each when both get the same one of the settings that were picked (checked afterwards).

A simpler version, a small classifier on the forecast, answers in about 6 seconds. In round 1 it beat the ordinary small classifiers by 0.011. Outside the training range it did not. (Compared afterwards, not a mark.)

## Round 2

### 2a. Sites outside the training range, in simulation

The strongest objection to round 1 is that its new sites look like the training sites. So here are 40 sites with friction, weights, grip, calibration and shakiness outside the training range, and 40 with the camera, light and table colour outside it. No choice was made again.

| World model against | Physics outside | Looks outside |
|---|---|---|
| **1. The best rival** | -0.004 [-0.006, -0.002], **slightly worse** | -0.007 [-0.011, -0.004], **worse** |
| Best rival without any part of the world model | 0.000 [-0.002, +0.003] | +0.001 [-0.002, +0.006] |
| The site's own failure rate | +0.012 [+0.007, +0.017] | +0.016 [+0.012, +0.020] |
| Small classifiers on the local attempts | 0.000 [-0.004, +0.005] | +0.0047 [+0.0014, +0.0078], just short of what counts |
| 21 exact measurements | -0.009 [-0.015, -0.003] | -0.018 [-0.024, -0.013] |
| **2. Honest:** of the grabs it calls 30 to 40% | 39 to 42% fail, **yes, just** | 33% fail, **yes** |

- **The honest pass with physics outside is thin.** One of the three models reached 44.6% where 45% is allowed. The ten groups of the test are weighted by their number of grabs. A plain average would miss.
- **It says little for the idea.** The tape measure passed there too. So did the small classifiers and the rival without any part of the world model (checked afterwards). The best rival just missed. Two networks that missed would have passed with the world model's correction setting.
- **Its low odds are too rosy there.** Of the grabs it calls about 16%, 27% fail. The other methods show the same, the tape measure least. Only about 4% of the grabs fall in that range, so the mark hardly notices.
- **With 250 attempts the lead over the small classifiers is gone:** -0.005 with physics outside, about equal with looks outside.

![When it says 35%, do 35% fail?](results/charts/honesty.png)

![The world model against the others](results/charts/gains.png)

### 2b. Real robots

[RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026) has thousands of real attempts by robot policies. Seven sites were held out one at a time. The question was whether a forecast from the first picture helps to say "this will get less than half done". The forecaster here is a small network, not the world model of rounds 1 and 2a. The settings picked on the practice site don't use the local attempts, so this tests a forecast at a new site, not learning from a few local attempts.

**Too weak to say:** +0.001 [-0.002, +0.003], where 0.002 would count. With the simple reader used here, even the *real* later pictures did not clearly help: +0.001 [-0.005, +0.007]. So this test could hardly have shown a gain, and it says little about the idea.

![Real robots](results/charts/round2b_real.png)

## Why it lost

These are measurements beside the marks, some of them made afterwards. Take them as hints.

- **The eye matters more than the forecast.** The same ordinary network with an eye trained on labels beats the one with the world model's eye by 0.024 in round 1, and by 0.011 to 0.012 in round 2. The world model learns without labels, so nobody tells it which details decide a grab.
- **Most of the loss comes from one of five kinds of object,** a bar with a heavy head on one end: 64%, 82% and 86% on the three sets, from about a fifth of the grabs. The world model's eye reads poorly where that head points. On the other four kinds it was 0.007 worse in round 1 and about level in round 2.
- **The forecast brings no new measurement.** It is worked out from the same picture, plan and past attempts that the network sees anyway. So it can make learning easier, but that is all. It helped one network, the one with everyone's labels and the world model's eye: +0.007 in round 1, less than counts in round 2. With an eye trained on labels it always made the odds worse, by 0.003 to 0.013.
- **The forecast hardly uses the site.** With the attempts of a wrong site in its memory, the odds get only 0.001 worse, which can't be told from zero. This was measured in round 1 on a small separate network, not on the version that counts.
- **The site memory may help, but the clean gain is small.** Where only the memory differs it adds 0.004 in round 1, 0.004 with physics outside and nothing with looks outside, less than counts. The best rival is ahead of its version without the memory by 0.013, 0.004 and 0.009, but its eye was also trained in another way. About half of that comes from the object with the heavy head, so much of it may be the eye.
- **The honesty comes from a simple correction, not from the world model.** Two numbers fitted on the local attempts shift the odds. Without them the world model misses the honesty mark on all three sets. With physics outside, 55 to 57% of the grabs it calls 30 to 40% would then fail. (Checked afterwards.)

## Independent check

Four AI agents checked the work separately, with their own code: one worked the numbers out again from the raw files, one looked for leaks and broken rules, one tried to save the idea, and one checked round 2b and every sentence here. A fifth then tried to prove their findings wrong. They are the same kind of AI that ran the test, so this is no outside review.

**The verdict stands.** 35 of 37 findings held. None changes a mark.

- **Numbers:** every gain, interval and start came out the same. Five printed numbers were rounded wrongly and are corrected.
- **Leaks:** none found. The freeze was kept, and four test sites made again from their seeds matched.
- **Trying to save the idea:** the best version of the world model picked with hindsight still loses to the best rival at 50 and 100 attempts, on all three sets. No setting of the correction lets it pass mark 1. Averaging the world model with the best rival gains nothing. Each of the rival's three eyes won on its own in round 1, by 0.007 to 0.012. In round 2 a single eye was ahead by only 0.002 to 0.005, not always clearly.
- **What the page got wrong:** it was unfair both ways. It called the winner "an ordinary method", though it borrows part of the world model. It gave the site memory more credit than the clean comparison allows. It showed the rosy low odds as the world model's own flaw, and hid that its lead over the small classifiers fades. This page and the charts are corrected.
- **What did not hold:** that the forecast helped with physics outside (+0.003), and that being honest there speaks for the idea. Both come from different settings of the correction. Only with a weak correction or none did the forecast help there, by 0.003 to 0.011, and then no network's odds are honest.

`code/recheck.py` works out most of these extra numbers from the files in `results/`.

**The strongest doubt that is left** is what "fails" means. The forecast added nothing that counts. But the world model as a whole was not beaten by a method that borrows nothing from it, and it is much quicker at a new site.

## What this does not show

- It is one simulated grab that lasts a second, and one small world model that squeezes a picture into 128 numbers. A larger one, or a longer task, could do better.
- The forecast was not tuned on the new site's own attempts. That might help.
- The intervals cover new sites for these 3 trained models, not new training runs. The best rival's three eyes are the same in all 3 comparisons.
- Whether a company would want this needs people to ask, not a test.

More limits are in the [plan](PLAN.md#limits-known-before-the-start).

## Changed after the plan was frozen

No pass mark, choice or model changed, and nothing was scored twice. Charts were relabelled, and scripts were added for the numbers marked "afterwards". The plan's log has the times.
