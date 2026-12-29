# Honest odds before a robot moves

**Draft of 28 December 2026. Not frozen yet, and no test result has been looked at.** Before freezing: a separate agent looks for loopholes, they get fixed, then a line starting with "Frozen", a colon and the time goes here.

## The question

A robot arm is about to grab something at a site it has never worked in. Can a world model say how likely the grab is to fail, more honestly than ordinary methods that get the same few local attempts?

**Example.** The tool says "35% chance this fails", so the robot calls a person. The promise to prove: of all the grabs it calls 35%, about 35% really fail.

## Round 1: a simulated grab, where the true odds are known

**Why simulation first.** On a real robot each grab happens once, so nobody knows its true odds. In a simulator the same grab can be repeated 40 times with everything hidden drawn again. That gives the true odds to compare with.

**The world** (`code/sim.py`, MuJoCo). Two fingers close on one of five kinds of object, lift it, swing it sideways and hold it. Every *site* has its own pad friction, object weights, grip strength, calibration error, shakiness, camera position, light, table colour and mix of objects. Before the grab a method sees one 64 x 64 picture and the plan (where, which turn, how deep, how much force, how fast). Weight, slipperiness and the arm's small errors stay hidden.

**The recordings** (`code/gen.py`).

| | Sites | Attempts per site | Grabs scored per site |
|---|---|---|---|
| Other sites, for training | 320 | 240 | |
| Practice sites, for all choices | 40 | 250 | 60 |
| Test sites, opened once | 80 | 250 | 100 |

Every attempt has a picture before, after closing and at the end, and whether it failed. The outcomes, true odds and later pictures of scored grabs are in a separate truth file. Only `score.py` opens it.

**The world model** (`code/nets.py`, `code/train.py`): a small JEPA. It turns pictures into hidden codes and forecasts the codes after closing and at the end from the code before, the plan and a memory of past attempts at the site. It is trained on the other sites without any labels. 3 models with different random starts.

### What gets compared, each with the same 50, 100 or 250 local attempts

*Only local labels* (the draft idea):
1. **Doing nothing:** the site's own failure rate, pulled towards the other sites' rate.
2. **Simplest fix:** a small Bayesian classifier on frozen features of the picture plus the plan. The features are the world model's own code of the picture before the grab, DINOv2 on the whole picture, or DINOv2 on a close-up turned to the planned grab. The best on practice sites counts.
3. **Engineer with a tape measure:** the same classifier on 21 exact measurements (how far off centre, how wide where the fingers close, and so on). Generous, because a real engineer has to estimate them.
4. **World model:** the same classifier on the forecast codes, or a reader that learns what failure looks like in the after-pictures and is applied to the forecast.

*Labels from the other sites too* (what a company with logs would do):

5. **Direct network:** the same parts and size as the world model, but trained to say the failure odds. It has its own eye or uses the world model's eye, with and without memory of local attempts.
6. **World model with a reader** trained on the other sites' labels. The world model stays fixed.
7. **Direct network on the exact measurements.** The best a good engineer could do here.

All of 5 to 7 may get the same two-number correction from the local attempts, pulled towards "change nothing". Every setting is picked on the practice sites, from the same list for every method. For scale: the true odds themselves, and the world model with another site's memory.

### Pass marks (draft)

The score is the Brier score (the squared gap between the stated odds and what happened; lower is better) against the true odds. "Beats" means the 95% interval of the difference, resampling whole sites, stays above zero. Each mark must hold for each of the 3 world models.

1. **Useful.** With 50 local attempts and only local labels, the world model beats the best small classifier (2) and is better on more than half of the test sites.
2. **Honest.** With 50 local attempts, of the grabs given 30 to 40%, the true failure rate is inside 30 to 40% or its 95% interval overlaps it. The average gap over all ten bins is at most 5 points.
3. **Lasts.** Mark 1 also holds at 100 attempts.
4. **Beats the engineer.** With 50 local attempts it beats the classifier on exact measurements (3) and the site average (1).
5. **It is the forecast that helps.** When everyone may use the other sites' labels, the world model (6) beats the best direct network that sees the same pictures (5), at 50 local attempts.

**It's wrong if** mark 1 fails, or if the lead is gone by 250 attempts. If mark 5 fails, the world model isn't what helps: experience from other sites is, and an ordinary network gets it too. Then that goes first in the results.

**What I expect.** 1, 2 and 3 pass, because the world model has seen 76,800 other attempts. 4 is a coin toss. 5 probably fails.

**The verdict** follows from the marks: *holds* if all five pass and round 2 agrees; *fails* if mark 1 or its round 2 version fails; *mixed* otherwise.

## Round 2: real robots (outline, to be settled and frozen before its test data is opened)

The strongest objection to round 1 is that everything is simulated. [RoboArena](https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026) (MIT licence, no login) has 10,783 real attempts by robot policies at about a dozen sites, with a success label for each; 89% fail. `code/real_get.py` keeps 16 small frames per attempt.

- Hold out one site at a time. Ask before the attempt, from the first picture, the instruction and which policy will run.
- World model: forecasts the code of the last picture. Rivals: the site average, the policy's average, a small classifier on the first picture, and a direct network trained on the other sites' labels.
- **Traps:** the length of an attempt and the recorded moves give the outcome away, so they can't be used. Several policies run on one scene, so split by session. One site has 41% of the attempts and one judge. There are only about nine sites, so intervals will be wide.

## Not checked yet

- Whether a company would want this. That needs people to ask, not a test.
- Whether forecasts help more when attempts are much longer than one grab.

## Changes after this was written

- 28 December 2026, 19:30, before any test: the MacBook made all recordings and began training the first world model. The work then moved to a cloud machine, where the recordings are made again from the same seeds.
- 29 December 2026, 03:40 UTC, before any test: the cloud machine has 4 processor cores and no graphics chip, so sizes will be measured first and cut if needed. Any cut is made for the world model and its direct rival alike and is written down here.
