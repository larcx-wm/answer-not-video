# Honest odds before a robot moves

**Written on 28 to 30 December 2026, after several loophole checks. No site that decides existed when it was frozen.** For round 2 on real robots, see the note at the end: some labels were read to plan it.

Frozen: 2026-12-30 13:16 UTC

## The question

A robot arm is about to grab something at a site it has never worked in. Can a world model say how likely the grab is to fail, more honestly than ordinary methods that get the same few local attempts?

**Example.** The tool says "35% chance this fails", so the robot calls a person. The promise to prove: of all the grabs it calls 35%, about 35% really fail.

In round 1 a new site is a fresh draw from the **same ranges** as the training sites. That is the easy case. Round 2 goes outside those ranges.

## Round 1: a simulated grab, where the true odds are known

**Why simulation first.** On a real robot each grab happens once, so nobody knows its true odds. In a simulator the same grab can be repeated 40 times with everything hidden drawn again. That gives the true odds to compare with.

**The world** (`code/sim.py`, MuJoCo). Two fingers close on one of five kinds of object, lift it, swing it sideways and hold it. Every *site* has its own pad friction, object weights, grip strength, calibration error, shakiness, camera position, light, table colour and mix of objects. Before the grab a method sees one 64 x 64 picture and the plan (where, which turn, how deep, how much force, how fast). Weight, slipperiness and the arm's small errors stay hidden. Of everything that decides a grab, about 44% is luck, 19% is the site and 38% is the object and the plan.

**The recordings** (`code/gen.py`).

| | Sites | Attempts per site | Grabs scored per site |
|---|---|---|---|
| Other sites, for training | 320 | 240 | |
| Practice sites, for all choices | 40 | 250 | 60 |
| Test sites, made after freezing and opened once | 80 | 250 | 100 |

Every attempt has a picture before, after closing and at the end, and whether it failed. The outcomes and true odds of scored grabs are in a separate truth file that only `score.py` opens, and their later pictures are blanked out.

**The world model** (`code/nets.py`, `code/train.py`): a small JEPA in two steps, like V-JEPA 2-AC and DINO-WM.

1. **The code of a picture** has two halves. 64 numbers come from an eye of its own, trained here: two versions of a picture in other colours must get the same code, and codes must be spread evenly. The other 64 come from DINOv2 (its smallest version), a frozen picture model trained on many ordinary photos.
2. **The forecast.** With the eyes fixed, a second network forecasts the codes after closing and at the end from the code before, the plan and a memory of past attempts at the site. Two more forecast networks are trained on one half of the other sites each. At a new site the forecast is the average of all three, because that misses less on the practice sites. Where a reader learns from real later pictures and is applied to the forecast, the forecast's average miss on the local attempts is taken off first, which needs no labels.

It is trained on the other sites without any labels. 3 models with different random starts.

### What gets compared, each with the same 50, 100 or 250 local attempts

*Labels only from the local site* (the draft idea):

1. **Doing nothing:** the site's own failure rate, pulled towards the other sites' rate.
2. **Simplest fix:** a small Bayesian classifier on the plan alone, or on the picture before the grab plus the plan. The picture is described by the world model's own code, by DINOv2 on the whole picture, or by DINOv2 on a close-up turned to the planned grab.
3. **Label the logs yourself** (`code/auto.py`): learn from the local attempts what a failed ending looks like, let that label all 76,800 recordings from the other sites, and train an ordinary network on them. It uses the same recordings as the world model, but no forecast. Endings may be read from the world model's codes, from DINOv2, or from the 64 strongest directions of DINOv2. Five versions: the plan alone; the plan and the world model's code of the picture; the same with the world model's site memory; an eye of its own; and an eye of its own with the world model's site memory. The two with the site memory lack only the forecast. They are partly the world model itself, but they stay in as rivals, and the results say when one of them is the one that counts. Each is the average of three networks from different random starts, because the forecast is an average of three too. All scored sites are trained in one run, with a shared network and one output per site, question and number of attempts.
4. **Engineer with a tape measure:** the small classifier on 21 exact measurements (how far off centre, how wide where the fingers close, and so on). Generous, because a real engineer has to estimate them.
5. **World model:** the small classifier on the forecast codes; or a reader that learns what failure looks like in the real later pictures and is applied to the forecast; or method 3 with the site memory and the forecast on top, either on the world model's code or on an eye of its own. The versions of method 3 with an eye of its own and the site memory, with and without the forecast, share that eye: it is trained with both at once. The two versions that were kept come from different runs (without the forecast 14,000 steps stopped at 4,000, with it 7,000 stopped at 1,000), so in the end their eyes differ.

*Labels from the other sites too* (what a company with logs would do):

6. **Direct network:** the same parts and data as the world model, but trained to say the failure odds. It has its own eye, the world model's code or both, with and without a memory of labelled local attempts. Also a network with a hidden code per site that is worked out from the local labels with Bayes' rule.
7. **Direct network + forecast:** exactly the direct network on the world model's code, or on its own eye, plus the forecast of the asked grab. The better of the two on the practice sites counts. The forecast is the only difference from its twin: both see the same batches in the same order. While it learns, every site is forecast by the half-trained network that never saw that site.
8. **Engineer with the logs** (`code/engineer.py`): boosted trees, the memory network and the Bayes-rule network on exact measurements, also after correcting for the aim error seen on local attempts. This is the best an engineer could do here.

Methods 3 and 6 to 8, and the world model's version of method 3, may get the same two-number correction from the local attempts, unless they already use the local labels with Bayes' rule. One number shifts the stated odds, the other makes them bolder or milder, and both only as far as the local attempts justify. Every setting, and **one winner per group and number of attempts**, is picked on the practice sites and written to `code/choices.json` before freezing. Only those winners count for the marks. Every network after the eyes is trained with three different numbers of steps, the same list for both sides, and the best moment on the practice sites is kept. If the longest of the three does best, one twice as long is tried too. Rival 3 and the world model's version of it are judged after their two-number correction, the others before it. Three exceptions. Rival 3's version with only its own eye tries 1,750, 3,500, 7,000 and 14,000 steps. The two versions that share an eye try 3,500, 7,000 and 14,000. All three may stop at seven moments per length, and at 14,000 steps those two were not trained past 8,000, because the rival got worse there. The Bayes-rule networks have one fixed length each, picked on the practice sites, and are the average of three fits. Tried per number of attempts: 586 settings for the world model, 311 for doing nothing and the small classifiers, 16 for the engineer with a tape measure, 25 for "label the logs yourself" plus 288 for its labeller (which the world model's versions of it share), 36 for the direct networks, 10 for the two with the forecast, 18 for the engineer with the logs. For scale: the true odds themselves, and a network that reads the world model's forecast made with another site's memory.

### Pass marks

**The score** is the Brier score a method would get on average over fresh tries of the same grab: (p - m)² + m(1 - m), where p is the stated odds and m the share of the 40 redraws that failed. Lower is better. The noise in m cancels out.

**A passes against B** when, for each of the 3 world models, the 95% interval of the gain stays above zero, and the average gain is at least 0.005. That is about 4.5% of the way from the site average to the true odds. Whole sites are resampled 10,000 times. It is "no useful gain" when the interval of the average gain stays below 0.005, and "unclear" otherwise. With 80 sites a true gain of 0.010 passes at least 95% of the time and 0.0075 about 90%, but a true gain of exactly 0.005 only about half the time.

1. **Useful.** With 50 local attempts and only local labels, the world model passes against the best of 1, 2 and 3.
2. **Honest.** With 50 local attempts, for each model: the average gap between stated and true odds over ten bins is at most 5 points (upper 95% limit); the average gap per site is at most 1 point worse than the site average's (upper 95% limit); and of the grabs given 30 to 40%, at least 200 per pick of local attempts, the 95% interval of the true rate lies inside 25 to 45%. On the practice sites the site's own failure rate and most rivals pass this mark too. So passing it shows that the odds can be trusted, not that they are better than others.
3. **Lasts.** Mark 1 also holds at 100 attempts.
4. **Beats an engineer who has only the local attempts.** With 50 local attempts it passes against 4 and against 1.
5. **It is the forecast that helps.** When everyone may use the other sites' labels, 7 passes (a) against its own twin without the forecast and (b) against the best of 6, at 50 local attempts. Both are needed, and the results give (a) on its own as well.
6. **A new question** (reported, not part of the verdict). "Dropped, or tilted more than 20 degrees?" is labelled only at the local site. With 50 local attempts the world model passes against the best of 1, 2, 3 and the direct networks of 6, corrected with the same 50 labels.
7. **Work at a new site** (reported, not part of the verdict). How many minutes of computing the two winners of mark 1 need before they can answer at a new site, measured on one practice site, one question, networks with one output and one processor thread. Rival 3 has to train networks again for every site and every question. So does the world model when its winner is rival 3 with the forecast on top. Its versions with a small classifier don't, so one of those is timed as well.

`code/marks.py` works out marks 1 to 6, and prints beside it how the world model compares with 8, with exact measurements at 100 and 250 attempts. It also prints how much worse the odds get with another site's memory. That is measured on a small network that turns the forecast into odds, not on the winner. If the engineer with the logs is better, the opening summary says so.

**The verdict** comes from one rule in the code:

- **Fails** if mark 1 is not passed, or mark 2 is missed, or the lead of mark 1 is "no useful gain" at 250 attempts, or mark 1 is "no useful gain" on both sets of sites in round 2a.
- **Holds** if marks 1 to 5 pass, the lead at 250 passes, marks 1 and 2 pass on both sets of round 2a, and round 2b does not disagree.
- **Mixed** otherwise.

"Fails" can mean three things: worse, equal, or too close to call. So the results always open with why it failed, and with the gain and interval of mark 1, against the small classifiers alone, against rivals that answer without any part of the world model, of rival 3 with the forecast against the same without it (this can be mark 1 itself), and of mark 5a. They also say on which sets of sites the odds were honest and which other methods passed the same test. If the best rival is partly the world model, they say that too. If mark 5 is not passed, they also say that an ordinary network with the same logs was not shown to be worse. The words are fixed: "worse" needs an interval below zero and an average loss of at least 0.005, "slightly worse" is a smaller loss with its interval below zero, and "about equal" means that the whole interval lies between -0.005 and +0.005.

**What I expect: the idea fails.** This is what the practice sites say, with the winners that are now frozen (gain with its 95% interval, 40 sites). A minus sign means the world model is worse:

| Mark | World model against | Gain on practice sites | On the test sites I expect |
|---|---|---|---|
| 1 | "label the logs yourself" with an eye of its own and the site memory, 50 attempts | -0.010 [-0.013, -0.007] | not passed, and worse |
| 2 | (honest odds) of the grabs called 30 to 40%, 32 to 33% fail | | passed |
| 3 | the same rival, 100 attempts | -0.011 [-0.014, -0.008] | not passed |
| 4 | engineer with a tape measure, 50 attempts | 0.000 [-0.005, +0.005] | not passed |
| 4 | the site's own failure rate, 50 attempts | +0.026 [+0.022, +0.031] | passed |
| 5 | here the direct network with its own eye plus the forecast, against the same network without it | -0.007 [-0.009, -0.004] | not passed |
| 6 | the direct network with its own eye, new question | -0.016 [-0.020, -0.011] | not passed |
| Lead at 250 | the rival of mark 1, 250 attempts | -0.010 [-0.014, -0.007] | "no useful gain" |

The best rival on the practice sites is partly the world model. It trains an eye of its own on the labels it guessed, and also reads the world model's site memory, which was learned without labels. The best rival that uses no part of the world model has the same kind of eye without that memory. Against that one the gap is small: -0.003 [-0.007, +0.001] at 50 attempts.

The world model's best version is the same trick on the world model's own code, with its site memory and its forecast. There the forecast adds nothing: -0.001 [-0.003, +0.001] against the same version without it. For the version with an eye of its own, each at its own best moment, the one with the forecast is worse: -0.011 [-0.013, -0.008], in the way it was trained here. Early in training the forecast helped, but the version without it kept getting better for longer. The odds should still be honest and clearly better than the simple methods (+0.017 [+0.013, +0.021] against the small classifiers). The best rival itself passes mark 4 on the practice sites.

Three smaller things. **The site memory seems to be the useful part of the world model.** It helps rival 3 by 0.003 on the world model's code and by 0.007 to 0.008 with an eye of its own, though the second pair also differs in how that eye was trained. The forecast hardly adapts to the site: a small network that turns it into odds, taught with the other sites' labels, does only 0.001 worse with the attempts of a wrong site in memory. And the forecast does help a direct network on the world model's own code (+0.006 [+0.004, +0.008]), but that network is weaker than the one with its own eye. The winners were picked on these same sites, so the numbers flatter both sides a little.

Earlier expectations, for the record: before the loophole check I expected 1, 2 and 3 to pass, 4 to be a coin toss and 5 to fail. With "label the logs yourself" added, mark 1 became a coin toss too.

## Round 2

**2a. Sites outside the training range** (simulated, decides). The strongest objection to round 1 is that its new sites look like the training sites. Two new sets of 40 sites, 250 attempts and 100 scored grabs each. The world model's eyes and forecast networks and the direct networks are not retrained. Rival 3 and the world model's version of it are trained at the new sites as always, for the frozen number of steps. Every choice stays as frozen.

- *Physics outside:* friction, weights, grip, calibration and shakiness all lie beyond the training range, by up to half its width.
- *Looks outside:* camera, light and table colour do.

Marks 1 and 2 are worked out again on each set.

**2b. Real robots** (supports, can turn "holds" into "mixed" but nothing into "fails"). [RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026) (MIT licence, no login) has 10,783 real attempts by robot policies, with a success label for each; 89% fail. 7,086 of them are used, because only 560 of FrodoBots' sessions were drawn. Where the robot stands explains only about 2% of the outcome there, so it can't test adapting to a site. It can test whether **a forecast from the first picture helps on real robots at a held-out site**. The forecaster here is a small network on DINOv2 codes, not the world model of round 1. This part is frozen separately, with its own line, before any picture-based method is scored on a test site:

- FrodoBots (560 sessions) is the practice site. Test sites, held out one at a time: Berkeley, Austin, Montreal, Yonsei, UPenn, Stanford and NVIDIA. Washington is too small to use.
- Local attempts are two from each of the earliest sessions, until there are 50 or 100. All later sessions are scored.
- Allowed: the first picture, the instruction and which policy runs. Banned: length, moves, file size, wrist view, notes, and anything from the same session.
- **What decides:** "less than half done", 50 local attempts, averaged over 3 random starts. A straight line learned from the other sites' labels on the first picture, the instruction and the policy's average, with and without the forecast.
- **How much there is to win** is measured with the real later pictures in place of the forecast. On FrodoBots they hardly help to tell success, which is why success doesn't decide. The least gain that counts is a quarter of what they gain on FrodoBots.
- A t interval over the 7 sites, each weighted equally. "Agrees" if it is above zero and the average gain is large enough, "disagrees" if it is below zero, "no useful gain" if it stays below the least gain that counts, "too weak to say" otherwise. If it agrees but does not beat the table of policy averages, the results say so.

Frozen 2b: 2026-12-30 13:18 UTC

## Limits known before the start

- One grab lasts about a second. Forecasts might help more when attempts are longer.
- The world model's forecast stays fixed at a new site and adapts only through its memory. The versions that learn from the real later pictures also take off its average miss. In the version that won on the practice sites, the network that turns the forecast into odds is trained at the new sites, as in rival 3. Tuning the forecast itself on the local attempts might do better.
- The result holds for a small world model with one code of 128 numbers per picture. That code places the object less exactly than an eye trained on labels: read back with a straight line on practice sites, it is off by 17 to 18 mm on average, against 12 to 14 mm. Larger world models keep a grid of picture parts.
- The networks of rival 3 and of the world model's version of it share their layers across all scored sites, both questions and all numbers of attempts. On practice sites a checker measured that this helps rival 3 by 0.002 to 0.004. For the world model's versions and for the versions with an eye of their own, which share that eye as well, it was not measured. In mark 1 both sides have this help. In mark 4 and against the small classifiers only the world model has it. A site's own larger samples added nothing that could be measured.
- The forecast network is kept at the moment that is best for both later pictures together. For the last picture alone an earlier moment was slightly better.
- The version with an eye of its own and the forecast learned from forecasts that were stored in only four versions per training attempt, so it could learn them by heart sooner. The site memory was stored the same way, with only 24 different codes per training site, and both versions read it. So this may have held back the version without the forecast too, which is now the best rival. How much was not measured. Both versions shaped the eye they were trained with, so the rival's eye was shaped by the forecast too.
- The length and the stopping moment of rival 3 and of the world model's versions of it were picked with 40 practice sites trained together. In round 1 there are 80, in round 2a 40.
- The best rival meets each of the 3 world models with that model's own site memory, but its three eyes and its guessed labels are the same each time. So the 3 comparisons of mark 1 are not three independent tries.
- The interval covers new sites for these 3 trained models, not new training runs.
- Whether a company would want this needs people to ask, not a test.

## Changes after this was written

- 28 December 2026, 19:30, before any test: the MacBook made all recordings and began training the first world model. The work then moved to a cloud machine, where the recordings are made again from the same seeds.
- 29 December 2026, 03:40 UTC, before any test: the cloud machine has 4 processor cores and no graphics chip, so sizes will be measured first and cut if needed. Any cut is made for the world model and its direct rival alike and is written down here.
- 29 December 2026, 04:30 UTC, before any test: four critics looked for loopholes and four others tried to prove them wrong. What changed:
  - Added rival 3. The world model learned from 76,800 unlabelled recordings that no ordinary method was allowed to use.
  - Added the Bayes-rule networks, boosted trees and the aim correction. The "best a good engineer could do" was too weak.
  - Mark 5 now compares two networks that differ only in the forecast. Before, they differed in four other ways.
  - Mark 2 could be passed by saying the same number for every grab. It now also looks at each site.
  - "Passes" now needs a gain of at least 0.005, because with 80 sites a trivial difference would always pass.
  - The verdict rule contradicted itself about 250 attempts. It is now one rule in the code.
  - The world model and the direct network now train for the same number of steps, and the direct network's own eye also learns from the later pictures.
  - The clause "better on more than half of the test sites" was dropped, because the new margin does its job. The share is still reported.
  - Mark 6 and round 2a are new.
- A close-up cut with each site's true camera was tried on practice sites by a critic and was no better (0.2098 against 0.2086 at 50 attempts), so the simple one stays.
- Before round 2 was frozen, critics read the success labels of all RoboArena sites and scored three rivals without pictures (the other sites' rate, the site average and the policy average). The test sites and the "too weak" limit were set after seeing that. No picture, forecast or world model was scored.
- 29 December 2026, 05:00 UTC, before any test: the direct network's own eye learned the training pictures by heart (Brier 0.138 on them, 0.216 on practice sites). It now trains with changed colours, brightness and small shifts, so that the rival isn't crippled. The world model's eye showed no such gap and is unchanged.
- 29 December 2026, 06:25 UTC, before any test: the first world models had learned by heart how single training grabs ended. Their forecasts missed 0.003 on training sites and 0.027 on practice sites. Any network trained on such forecasts trusts them too much. The world model's eye now gets the same picture variation as the rival's eye, and all later stages see four versions of every training site. Both sides were restarted or continue on equal terms. The first models are not used.
- 29 December 2026, 06:55 UTC, before any test: the world model's eye was changed. Trained together with the forecast, it dropped whatever is hard to forecast, which here is how the grab ended. On practice sites, failed or held could be read from its code of the end picture only 60% right, no better than always saying "held". The direct network's eye allows 99.5%. Three label-free ways to train the eye were tried for 1,000 steps and judged on practice sites: independent colours per picture (64% right), matching two versions plus a little forecasting (81%), and matching two versions alone (87%). The last one is used.
- 29 December 2026, 08:05 UTC, before any test: three more reviewers read the code written since the first check, and others tried to prove them wrong. Training was stopped and most of it starts again. What changed:
  - **Rival 3 was too weak.** It could read endings only through the world model's own eye, which is right 66% of the time from 50 labels. DINOv2 is right 85% of the time. It may now use DINOv2, has a version with the plan alone and one with its own eye, and can stop training earlier.
  - **The world model gets DINOv2 as well,** as half of its code. Its own eye had the same weakness, and giving DINOv2 only to the rival would be unfair the other way round. It may also use the trick of rival 3 with the forecast on top.
  - **Training length.** The direct networks learned the training grabs by heart within 600 of 4,000 steps. Networks after the eyes now try three lengths each.
  - **Half and half.** The forecasts for training sites came from a world model that had seen those sites. Networks that learn from forecasts now get them from a model that hasn't. The same was suggested for the direct network's own eye, but the checker measured that it would make that rival weaker once the two-number correction is applied (0.1694 against 0.1688 at 50 attempts), so its own eye still learns from all sites.
  - The memory network and its twin with the forecast now see the same batches. Large memories are drawn more often.
  - The plan-only classifier was missing. It beats the ones with a picture on practice sites (0.2094 against 0.2108 at 50 attempts).
  - The lock on the test sites is tighter: the choices must be those of the commit that froze the plan, a deleted result can't be opened again, and dry runs can't use the real models. The verdict rule now runs from the saved files.
  - **Round 2b was nearly impossible to pass.** On FrodoBots even the real later pictures improve the odds of success by only about 0.001, against a margin of 0.007. It now decides on "less than half done", the networks there are replaced by a straight line that does better, and only a shown harm lowers the verdict. This makes "holds" easier to reach than the first draft did.
- 29 December 2026, 08:25 UTC, before any test, for round 2b on its practice site (FrodoBots, less than half done, 50 attempts): the new straight line scores 0.2311 against 0.2430 for the old network, the policy average 0.2314, the line with the forecast 0.2307 and with the real later pictures 0.2223. So there is about 0.009 to win and the forecast wins 0.0004 of it. A straight-line forecaster was tried too. It misses the later pictures by a little less (0.837 against 0.851 of "nothing changes") but does not improve the odds, so the network stays.
- 29 December 2026, 10:55 UTC, before any test: the first forecast network did best at the longest of its three lengths (4,000 steps). The rule for every network, on both sides, is now: if the longest does best, try one twice as long. The rivals finished so far did best at the middle length.
- 29 December 2026, 14:20 UTC, before any test: a first look at the practice sites with one of the three starts, 50 local attempts and only local labels. The best world model scores 0.196, the plan alone 0.209 and rival 3 also 0.196. Two things came out of it:
  - **Rival 3 gets three training lengths** like all other networks (300, 600 and 1,200 steps, and twice the longest if that does best). It had only one, 2,400, stopped early. In a trial the three lengths gave 0.200, 0.194 and 0.196, against 0.196 before, so this may change little. The version with the forecast on top gets the same.
  - **A forecast of many possible endings was tried and not kept.** The world model here forecasts one average ending, and odds may need a spread. So a network was trained to give odds to 64, 256 or 1,024 typical endings, and another to say how much more likely each of 6,000 real endings has become. They scored 0.210 to 0.221, worse than reading the average ending. Averaging over endings is also what rival 3's trick does, so the version with the forecast on top already covers this objection.
- 29 December 2026, 15:40 UTC, before any test: three agents checked the plan, the code and the fairness once more, and three others tried to prove them wrong. 13 of 15 findings held. What changed:
  - **Rival 3 is stronger.** Its networks are now averages of three, because the world model's forecast is one too (that average is worth about 0.002). Its training length is judged after the two-number correction, as it competes. In the trial above the old rule had kept the 0.196 network, not the 0.194 one.
  - **Mark 5 gets a fairer candidate:** the direct network with its own eye plus the forecast. Before, the forecast existed only on top of the world model's weaker eye.
  - **The strongest rival may be partly the world model** (rival 3 with its site memory). One reviewer wanted it out of mark 1. It stays, because taking out the best rival after a look at the practice sites would weaken the test. The results also give the gain against rivals that answer without any part of the world model.
  - Mark 2 did not say that the gap per site is judged by its upper limit, as the code does. Mark 7 is measured separately.
  - "Fails" did not say whether the world model lost, tied or was too close to call. The rule is the same, but the results must now say which.
  - The Bayes-rule networks had one length that nobody had checked. Of 600, 1,200, 2,500 and 5,000 steps, 2,500 is best on practice sites for the three on exact measurements and stays. For the one on the world model's code it is 1,200 (0.177 against 0.179).
- 29 December 2026, 19:30 UTC, before any test: in the practice rehearsal the version of rival 3 with its own eye scored 0.211 as a single network, close to the best version at 0.207 (both questions together). It was the only version that was not an average of three. It is now, so that it isn't held back.
- 29 December 2026, 22:10 UTC, before any test: a last fairness trial on the practice sites. Rival 3 may train an eye for its own job, while the world model's eye was never trained to forecast. So an eye was trained to forecast the frozen codes of the later pictures from the picture before the grab and the plan (no labels, average of three). With 50, 100 and 250 local attempts it scores 0.198, 0.194 and 0.192, against 0.196, 0.192 and 0.189 for the same start as it is. The average of the two scores 0.195, 0.191 and 0.188. Averaging the two best versions of each side gives 0.192, 0.187 and 0.183 for the world model and 0.192, 0.185 and 0.181 for rival 3 on that start. Over the three starts rival 3 stays ahead by 0.001 (not a clear difference), 0.002 and 0.003. So neither the new eye nor the averages are added.
- 29 December 2026, 23:05 UTC, before any test: three agents checked the numbers, the plan against the code, and the one-time test step. A fourth tried to prove them wrong. 14 of 20 findings held. What changed:
  - **Rival 3 was still held back.** The world model may read endings from the 64 strongest directions of DINOv2, but rival 3's labeller could not. From 50 labels its labels had a Brier score of 0.11 to 0.12; with this option it is 0.06 to 0.07. It gets the option now, also with 3 or 6 directions, and so does the world model's version of the same trick. All of rival 3 was trained again and the winners were picked again.
  - "Holds" now also needs honest odds (mark 2) on both sets of sites outside the training range. Before, dishonest odds there would only have been reported.
  - The opening sentences now follow fixed words, say when the best rival is partly the world model, and give the forecast's gain on both networks of mark 5, not only on the one that counts.
  - Doing nothing passes mark 2 as well. The plan now says so.
  - The lock now compares the checksums of all trained models with those saved when the plan was frozen (`code/models.sha256`). Any change to the code after freezing is logged here and named in the results.
  - The chance to pass at a true gain of 0.0075 is about 90%, not 80%.
- 30 December 2026, 02:25 UTC, before any test: the practice sites were scored again with the better labels.
  - The labels from 50 attempts are now right 91 to 92% of the time at other practice sites, and rival 3's best version goes from 0.196 to 0.191. The world model may use the same labels with its forecast on top, and goes from 0.197 to 0.192. That is now its best version.
  - Rival 3's version with its own eye was the only network that had tried a single training length. It gets three now, like the others.
  - The timing script of mark 7 timed only the version with a small classifier. It now times the winners too.
  - The opening sentences say when mark 1 measures the forecast alone.
  - Two agents checked these changes and a third tried to prove them wrong. 13 of 14 findings held. The code was right, but several sentences here no longer fitted the new winner. They now say that it gets the same correction and the same training at a new site as rival 3.
- 30 December 2026, 07:22 UTC, before any test. Written while the two new versions below are training and before any of their results were seen.
  - The three lengths for rival 3's version with its own eye did best at the longest, 7,000 steps. So 14,000 was tried. It does best at step 6,000 and gets worse after that, so nothing longer is tried. This version is now the best rival: 0.189 at 50 attempts against 0.192 for the world model's best version, a gain for the world model of -0.003 [-0.007, +0.001]. It uses no part of the world model.
  - **After seeing this, a version for the world model's side was added:** the same kind of eye, trained on the same guessed labels, plus the site memory and the forecast. The same without the forecast was added as a rival. Both share one eye. It is one more attempt to help the world model after a look at the practice sites. Two earlier ones, the many endings and the forecasting eye, did not help. Both versions stay in, whatever they score.
  - Rules set now for these two. They try 14,000 and 7,000 steps, the two best lengths of the rival. If one of them does best with 7,000, then 3,500 is tried too, and 1,750 if that does best. They may stop only at the moments the rival had. If the one with the forecast becomes the world model's best version and also beats its twin at 50 attempts, the twin is trained again with an eye of its own that no forecast has touched, and the better of the two counts. After this no more versions are added on either side.
  - Two agents checked the new code and its fairness, and a third tried to prove them wrong. 14 of 17 findings held. They led to the rules above, to a timing script that knows the new versions and to opening sentences that say "it lacks only the forecast" only when that is true.
- 30 December 2026, 11:05 UTC, before any test. The first two lengths of the pair are done (score on labelled practice attempts, both questions, lower is better). Without the forecast the pair does best with 14,000 steps, stopped at 4,000: 0.198. With the forecast it does best with 7,000 steps, stopped at the very first moment, 1,000: 0.206. After that it gets worse at every moment. As the rule of 07:22 says, 3,500 steps are now tried for both. The stopping moments there are the seven that the rival had, every 500 steps.
- 30 December 2026, 12:24 UTC, before any test. The pair is done.
  - 3,500 steps did not do best for either version, so nothing shorter was tried. Without the forecast it stays at 14,000 steps stopped at 4,000, with the forecast at 7,000 stopped at 1,000.
  - The practice sites were scored for the last time. The world model's best version is still the one on its own code: 0.192 at 50 attempts. The new version with the forecast scores the same, 0.192. **The new version without the forecast is now the best rival, 0.181**, ahead by 0.010. So the attempt to help the world model made its best rival stronger. As decided beforehand, both stay in.
  - The version with the forecast did not win, so its twin is not trained again.
  - The rival with an eye of its own and no part of the world model scores 0.189, as before.
  - The checksums of the frozen models now also cover the stored forecasts and site codes that the pair learned from. Any later change to them would show.
  - Added to the results, not as a mark: what the world model's site memory adds to rival 3.
- 30 December 2026, 13:16 UTC, before any test: two agents checked the plan against the code and tried out the one-time test step on practice sites. A third tried to prove them wrong. All 10 findings held. What changed:
  - **The sealed sites get new random seeds.** The MacBook had already made 80 test sites on 28 December, and the cloud machine had made a preview of 3 sites with looks outside the range (6 attempts each), whose pictures were looked at. No method was ever run or scored on any of them. But the plan promises test sites that are made after freezing, so test, physics and looks now use seeds that were never used before.
  - The limits said that the few stored versions could only hold back the version with the forecast. That was wrong: the best rival's site memory was stored the same way.
  - The two versions of the pair that were kept come from different training runs, so they don't end with the same eye. The plan now says so.
  - Two numbers were wrong. How far off the world model's code places the object was a miss per direction, not a distance. The gain from the site memory was rounded twice.
  - The charts say when the best rival is partly the world model. The test script now checks the lock before it makes any sealed site.
- 30 December 2026, 13:18 UTC: round 2b is frozen as it stood, with the settings picked on FrodoBots (`code/choices_real.json`). The test sites of round 1 were being made at that moment and nothing on them had been scored.
- 30 December 2026, 17:12 UTC, after round 1 was scored and before any site of round 2 was. No rule, choice, model or mark changed.
  - One label in a chart is fixed. It called every loss "worse", but this plan keeps that word for losses of at least 0.005. A smaller loss now reads "slightly worse", as in the opening sentences.
  - `code/afterwards.py` is new. It works out how many failures are caught when a person takes over the riskiest fifth of the grabs, and how far the stated odds are off on an average grab. Both were thought of after the scoring, only to put the result in plain words. They decide nothing, and the results say so.
- 31 December 2026, 00:32 UTC, after everything was scored. No rule, choice, model or mark changed.
  - Rounds 2a and 2b were scored once each, in the order of this plan. The verdict comes from the frozen rule: `results/verdict.json`.
- 31 December 2026, 02:36 UTC, after the independent check. No rule, choice, model or mark changed, and no test site was scored again. The verdict stays "fails".
  - Four agents checked the work and a fifth tried to prove their findings wrong. 35 of 37 held. RESULTS.md says what they found and what was corrected.
  - **RESULTS.md broke this plan in one point:** its opening left out some of the gains that it must always give. They are there now.
  - `code/recheck.py` is new. It works out the numbers that the check asked for: honesty of two more methods, the same correction on both sides, no correction at all, each of the best rival's eyes alone, and the loss by kind of object. For this, what the networks said before the correction is now saved in `results/*_before_correction.npz`. All of it is marked "afterwards" and decides nothing.
  - `code/cost.py more` is new. It times the rival without any part of the world model and the world model without the forecast.
  - The charts now show the rival without any part of the world model, the comparisons the world model won, and which groups are left out. In the chart on real robots, "the most a forecast could give" was wrong: at 4 of 7 sites the forecast did better than that. It now says "a yardstick".
  - One limit is now measured: the networks that label the old recordings are shared by all sealed sites. Trained for one site at a time with only its 50 labels, the world model's score got no worse: -0.0040 (standard error 0.0017, 14 sites) and -0.0023 (0.0016, 7 sites), where a minus sign means better. So sharing did not flatter it.
