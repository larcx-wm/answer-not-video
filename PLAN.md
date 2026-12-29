# Honest odds before a robot moves

**Draft, written 28 December 2026. Nothing has been run.** The pass marks below are a first suggestion. Settle them, write "Frozen" with the time here, and only then look at any test result.

Status: Not started

## The question
A robot arm is about to grab something at a site it has never worked in. Can a world model say how likely the grab is to fail, more honestly than a small ordinary classifier trained on the same few attempts?

**Example.** An arm in a new warehouse is about to pick up a puffer jacket in a bag. The tool says "35% chance this fails", so it calls a person. The promise to prove: of all the grabs it calls 35%, about 35% really fail.

## Before any code
1. Ask five companies that install warehouse robots: how many calls for human help were unnecessary, and how many failures came with no call? If their current cut-off already handles it, stop here.
2. Find a public set of real grab attempts that has success labels and comes from several sites or robots. Nobody has checked which one fits.

## The test
1. Hold out one whole site (or robot) at a time. Give each method the same camera view, the same planned move, and 50 labelled attempts from the new site.
2. Repeat with 100 and 250 labelled attempts.

What gets compared:
- **Site average.** Always say the site's average failure rate.
- **Small classifier.** Frozen image features plus the planned move.
- **World model.** The same small classifier, but on the features a world model predicts will come next.

The last two get the same simple probability correction. In one JEPA safety paper, that correction did most of the work, not the world model.

## Pass marks (draft)
1. **Useful.** With 50 local attempts, the world model beats the small classifier on how far the stated odds are from what happened (Brier score), on most held-out sites.
2. **Honest.** Of the grabs given 30 to 40%, the real failure rate is inside 30 to 40%, or its 95% interval overlaps it.
3. **Lasts.** The lead is still there at 100 attempts.

"Beats" means the 95% interval of the difference stays above zero, resampling whole sites, not single attempts. Any miss is reported as a miss.

## It's wrong if
The world model doesn't beat the small classifier on most held-out sites, or its lead is gone by about 250 local attempts.

## Where it can run
Probably, once a dataset is picked. This is an estimate, not measured.

## Not checked yet
- Which public dataset fits.
- Whether Dexterity or Sereact would license the scores inside their own robots.

## Changes after this was written
None yet. Log each one with the time and the reason.
