# What was found: Honest odds before a robot moves

From the sweep on 28 December 2026. AI agents did the searching and judging, and nobody was interviewed. Only a few of these sources were reopened by hand, so check one before you quote it.

**Verdict:** Research question, not a business, 2 out of 5. How sure: medium.

## Searched again on 29 December 2026

About 65 more searches by an AI agent. **Still "nearly".** Nobody was found who checks whether a stated 35% really fails 35% of the time at sites the model never saw, against ordinary methods with the same local attempts. But each part now exists somewhere, so don't claim "first to predict a failed grab with a JEPA" or "first to adapt to a site".

How each source was seen: **read** = the text on Hugging Face, where tables often lost their numbers. **Abstract** = only that. **Search** = only a search tool's summary, so check it before quoting. arXiv itself could not be opened.

**Closest new ones**

- [DebrisBench](https://arxiv.org/abs/2612.16100), December 2026 (code page and search). An ordinary rival, not a world model. A small network trained on about 868,000 simulated grabs predicts success, and the robot works out its own pad friction and calibration error from its own grabs with Bayes' rule. Accepted grabs that worked rose from 65% to 92% with everything changed at once. No check of the odds' honesty was found. The Bayes-rule networks in the plan are this kind of method.
- [Calibrating World Action Models](https://arxiv.org/abs/2611.30188), November 2026 (search). An add-on reads a frozen world-action model and gives a success probability during a task. Low confidence calls a stronger system. No new-site test was seen.
- [MAIA](https://arxiv.org/abs/2610.21686), October 2026 (read). A world model of contact on a real robot, with a small reader for the chance of trouble. Real success rose from 52.6% to 61.5%. On new tasks 25 local recordings did most of the work. Tuning the forecast itself beat tuning only the reader, which our frozen world model can't do.
- [ContextWorld](https://arxiv.org/abs/2612.01530), December 2026 (read). Hidden-code world models often ignore their own past experience, mostly on friction. So the test has to show that the site memory is really used.
- [Collective-State JEPA](https://arxiv.org/abs/2607.28443), July 2026 (read). Simulated robot swarms. A JEPA with a reader trained on 6 to 24 labelled episodes beat a matched model that rebuilds the raw future. Better forecasts did not give better plans.

**Correction.** The entry on ContactGuard below says about 50 tests per task. The paper also has larger recorded sets (101 to 144 grabs). There the forecast beat the same reader on the current picture for all four tasks. Small neural networks on picture plus plan were tried too and scored lower. Its reader is trained with failures and successes weighted equally, so its raw odds probably aren't honest.

**Ordinary methods and older work that were missing**

- [Grasp Neural Processes](https://ieeexplore.ieee.org/document/10610789/), ICRA 2024 (search). Learns an object's hidden properties from a few grabs. Our direct network with a memory is the same kind of method.
- [CaliBench](https://arxiv.org/abs/2608.16829), August 2026 (abstract). Scores video models against chance events with known odds.
- [Streaming Failure Forecasting](https://arxiv.org/abs/2611.11688), November 2026 (search). A failure alarm that keeps learning after it is installed.
- [ActiveGrasp](https://openaccess.thecvf.com/content/CVPR2026/papers/Lei_ActiveGrasp_Information-Guided_Active_Grasping_with_Calibrated_Energy-based_Model_CVPR_2026_paper.pdf), CVPR 2026 (search). A grasp model whose honesty is measured directly.
- [Pose accuracy is not grasp reliability](https://arxiv.org/abs/2609.13235), September 2026 (search). Averages simulated success over likely errors, and says it doesn't test honesty.
- [RoboJev](https://arxiv.org/abs/2610.33718), October 2026 (abstract and search). Judges success afterwards. Its honesty error grew from 0.032 on its own robot type to 0.148 on others.
- [Knowing When to Yield](https://arxiv.org/abs/2612.02664), December 2026 (abstract). The length of an attempt alone predicted failure almost perfectly, which is why round 2 bans it.
- [Do World Models Make Better Robots?](https://arxiv.org/abs/2609.29669), August 2026 (abstract). Only 11 of 160 benchmarks compare world models with direct policies.

## The version worth testing
For a robot arm at a new site with only about 50 to 250 labelled attempts, predict from the current camera view and the planned move the chance that this pick or placement will fail, and use that number to decide whether to call a remote human helper. The open question is whether a world model that predicts hidden features, with no video, gives more honest probabilities there than a small classifier trained on the same few attempts.

## Closest company or paper
Closest to the whole idea is Semantic World Models (https://arxiv.org/abs/2510.19818): current image plus planned actions plus a typed yes/no question gives a Yes or No probability with no video. The difference is that it is tested only in simulation, and I found no check that its probabilities are honest. Closest on real robots is ContactGuard (https://arxiv.org/abs/2608.13438): it scores a planned grasp from predicted hidden features and stops the robot before contact, but it answers one fixed question on one robot setup, and I found no honesty check or new-site test. Closest companies are Dexterity (https://dexterity.ai/blog/foresight) and Sereact (https://sereact.ai/cortex). Both describe predicting the results of candidate moves inside their own robots, and neither page offers those scores to other robot teams.

## Who might pay
No confirmed buyer. The most believable type is a smaller warehouse robot-arm maker or integrator that already pays remote people to step in and has no world-model team. Plus One Robotics shows the need: its robots call a person when they fall below a confidence threshold, each call takes about six seconds, and its CEO says the remaining way to let one person cover more robots is fewer calls. Nomagic also uses remote operators. But both already have their own trigger or handover system and their own data, and I found neither asking to buy an outside score.

## Biggest risk
The companies with this problem already own the logs, so they can train a small success classifier themselves. Amazon did this with simple decision-tree models, used on over 200 million packages. The world model's edge may exist only for the short time before a new site has enough data of its own, which is too brief to build a product on.

## The judge's reasons
All three skeptics said 'wounds it', and I agree after opening the deciding pages.

NEW? The model idea is not new. Semantic World Models has the same inputs and outputs. ContactGuard does the fixed-question version on a real robot. Dexterity and Sereact describe the valuable version inside their own products. What I did not find is a published real-robot test of honest probabilities at sites the model never saw, compared with a simple classifier.

DOES THE SIMPLE FIX WIN? It wins for a fixed question asked thousands of times a day. Amazon's shallow model raised pick success in fleet tests against hand-written rules. For cases with few labels it is not settled. ContactGuard beat a direct classifier given the same view and planned move on all four tasks (0.960 vs 0.875, 0.966 vs 0.963, 0.930 vs 0.833, 0.904 vs 0.898, where 1.0 is perfect ranking and 0.5 is chance). Two of those are near ties. The reported rates fit about 50 test attempts per task, which is too few to be sure of the two larger gaps. I found no test there of whether the probabilities are honest.

A CORRECTION TO THE SKEPTICS. The 'simpler' skeptic said world-model readers fail at a new site without local labels, citing FARM's near-chance 51.6 to 55.9 on a Franka robot. That is only one of four settings in FARM's table. With a broader training set, the same method scored 84.7 and 90.9 on two PIPER X settings with no local labels. With a narrower training set, one of those fell to 41.4, below chance. So moving to a new setting sometimes works and is unpredictable. That makes the new-site question a real open one, not a settled failure.

HONEST PROBABILITIES MAY BE THE EASY PART. In the calibrated JEPA safety paper, the main gain in honesty came from a calibration step, not from the world model, and all its results are in simulation. VLAConf gets usable success probabilities from a robot policy's own features with no world model.

BUYER? The pain is real and public. Plus One's CEO wants fewer calls to people. An Addverb engineer says good test scores do not tell you what happens when lighting at a new facility differs slightly. Reflex Robotics' job advert says base models reach about 80% success while deployments need 99.99%, but Reflex was hiring someone to build this in-house. I found nobody asking to buy an outside score, so 'worth testing' as a business is not earned.

WHY NOT DROP? The simple fix has not been shown to match the world model when labels are few, and the deciding test looks small and runs on recorded data.

LIMITS. I used 3 searches and interviewed no buyers. I did not check private work at Physical Intelligence, Skild or Covariant, or whether Dexterity or Sereact would license their scores. The Plus One interview appears to date from April 2024. A second Plus One article (scmr.com) blocked me and is not used. The skeptics' points about Mujin, Themis AI, Google and NVIDIA were not re-checked and do not decide this verdict.

## The three attacks
### It isn't new: wounds it

Every part of this idea already exists, and two research systems nearly match the one-line pitch.

1) SAME IDEA, SAME INTERFACE. Semantic World Models (Oct 2025, revised Oct 2026) takes the current image plus planned actions and answers a typed yes/no question about the future instead of drawing it. Its public page has a demo: draw the actions, type a question, and see a 'Yes Probability' and a 'No Probability'. That is 'will this tip?' with a probability and no video. Limits: simulated tasks, and I found no test of whether its probabilities are honest.

2) THE 'HONEST PROBABILITY' HALF IS ALSO DONE. The round 2 notes say the two closest papers are simulation only. They missed 'How Safe Will I Be Given What I Saw?' (Aug 2025, revised Mar 2026). It uses a world model to forecast in hidden space, gives a calibrated probability that a camera-driven car stays on track, tests under shifted conditions, and includes physical Donkey Cars. The calibrated JEPA safety paper (Aug 2026) scores each candidate robot action before it runs and reports cutting calibration error 3.5 times, in simulation. 'What Must a Model Tell a Planner?' (Nov 2026) argues that a model should hand the planner a chance of success, with calibrated risk, also in simulation.

3) COMPANIES ALREADY RUN THE VALUABLE VERSION. Sereact was known. The notes missed two others:
- Dexterity named its Foresight world model in March 2026. It says Foresight rolls the world forward under hypothetical actions, predicts whether a grasp will hold and whether a placement will stay stable, and keeps explicit uncertainty bounds. It claims training on over 100 million production actions. This is very close to 'will this tip?' for box stacks, but it is company marketing and I found no stated tipping probability.
- Amazon's pick success predictor estimates the success probability of a proposed pick. It was used on over 200 million packages and tested at multiple sites worldwide. It is a shallow model, not a world model, so it shows the boring alternative working at very large scale.

4) LIKELY ENTRANTS. One Robot (YC Winter 2026) sells world models that show robot teams where a policy will fail, and its job advert asks for someone to 'build confidence layers' that turn model outputs into signals customers can act on. Its method generates video. AMI Labs says it builds action-conditioned world models that predict in representation space, for robotics and industry; Sacra, a third party, reports a planned hosted API. Neither has announced this exact product.

WHY THIS IS NOT 'KILLS IT': I found nobody selling a standalone tool where a robot team supplies its own view, planned action and question and gets a probability proven honest at a new site. Dexterity, Sereact and Amazon keep theirs inside their own robots. Google's Gemini Robotics ER 2 documentation lists progress tracking and success detection, not prediction before acting. A December 2026 paper finds large multimodal models weak and inconsistent at predicting the consequences of their own proposed actions, so a general model does not yet cover this. The idea is not new; only the packaging and the proof at new sites look open.

### A simpler fix works: wounds it

For a fixed question with outcome logs, a plain success classifier already does this job at a scale no world model has shown in anything I opened.

1. IT IS ALREADY IN PRODUCTION WITHOUT A WORLD MODEL.
- Amazon's Robin robots score each candidate pick with a success probability from a shallow model: the average of five boosted-tree models. The input is features of the scene plus the proposed pick. That is 'current view plus planned action in, probability out, no video'.
- It was trained on about 394,000 picks and deployed at multiple Amazon sites worldwide. The paper reports over 200 million packages handled.
- In a fleet A/B test with about 1.16 million picks per arm, success rose from 92.28% (best hand-written rule) to 93.73%.
- Limits: the comparison was against rules, not a world model. The paper scores ranking (AUC 0.755 to 0.848 for the best models). The word 'calibration' does not appear in it.

2. THE 'WILL IT COLLAPSE?' EXAMPLE HAS AN ORDINARY-SIMULATOR ANSWER.
- JD Logistics trained a packing policy in a standard physics engine with randomised friction and mass, then tuned it on more than a thousand real collapse cases.
- In live sorting centres, item collapse was 7.31% for the older static method, 5.97% before real-data tuning and 4.74% after. Over 100,000 parcels had been processed by July 2025.
- It avoids collapses rather than stating a probability. It also shows that simple static rules were not enough there.

3. THE 'HONEST PROBABILITY' PART DOES NOT NEED A WORLD MODEL EITHER.
- Nomagic's 2018 grasp network went from very poor calibration to well calibrated by changing data augmentation (offline data, image split).
- VLAConf puts a small calibrator on a robot policy's own features. Average calibration error was about 0.10 over 151 real rollouts, ranging from 0.05 to 0.16 by task.
- A temporal-difference calibrator on policy features reached a Brier score of 0.153 on unseen tasks on a real WidowX arm. Always guessing that arm's 45.8% success rate would score about 0.248 (my arithmetic).

4. AT A NEW SITE THE WORLD MODEL STILL NEEDS LOCAL LABELS, WHICH IS WHAT THE CLASSIFIER NEEDS.
- FARM's reader on a frozen world model scored only 51.6 to 55.9 AUROC on 778 real Franka rollouts without local labels, where 50 is chance. It rose to 75.8 after training on labelled local data.
- On FARM's unseen simulated tasks, a simple action-consistency score with no world model ranked first.

5. WORLD MODELS ARE WEAK ON SINGLE VERDICTS.
- On 419 paired real trials, closed-loop world-model verdicts matched the robot 48 to 52% of the time, against 71% between repeated real trials. These were video models, so this is only indirect evidence about a no-video model.
- A separate study found latent world models rank actions reliably only for targets 5 to 10 control steps ahead, while task goals were 16 to 53 steps away.

WHY THIS IS NOT A KILL. I found no matched test where the simple method equals the world model. All three matched tests I opened go the other way:
- ContactGuard, on real robots with about 250 labelled attempts per task, beat a direct classifier given the same view and planned action on all four tasks. AUC was 0.960 vs 0.875, 0.930 vs 0.833, 0.966 vs 0.963 and 0.904 vs 0.898. Two of those are near ties, and each task had only 50 test attempts.
- A 2023 grasp study found 82% accuracy with a predicted future against 72% without.
- RoboAct-WorldVLA in simulation reached 76.4% success, against 68.5% with a critic and no world model. The two used different trained policies.

Simple predictors also fail to move between sites. The temporal-difference calibrator dropped to 53.7 AUC when carried from simulation to a real arm.

### Nobody would pay: wounds it

I found no buyer for this as a standalone product. Every type of buyer the idea names already makes its own version, and the closest general seller does not list robot arms among its uses. This does not prove nobody would pay, because I found no company that tried exactly this and failed.

1. WHO WOULD BUY, AND HOW MANY. There are two groups.
(a) Teams building robot control models. CB Insights' public page for this category lists 15 companies. By my own reading only about six are dedicated robot-model builders (Physical Intelligence, Skild, Dyna, RLWRLD, Sereact, Dexforce). The rest are giants or not really robot-model builders (Amazon, Meta, NVIDIA, Microsoft, Baidu, DeepSeek, Hugging Face, World Labs, Archetype). Humanoid makers and warehouse integrators add more, but I found no reliable count. My guess is dozens to low hundreds worldwide.
(b) Warehouse integrators handling mixed loads.
Epoch AI's 2026 review says most tasks needing robots to handle, assemble or manipulate objects are still largely in the lab. It says the commercially deployed ones, such as warehouse picking, are simpler ones where purpose-built systems already work well. So the live sites that need an answer to a new physical question are few.

2. THEY BUILD IT THEMSELVES.
- Sereact scores each imagined future for progress, risk and efficiency inside its own product. It trains those scores on its own fleet's sensor data, which an outside seller would not have.
- 1X predicts task success inside its own world model.
- Physical Intelligence trains its own function that predicts steps left to success and, by its account, correctly spots mistakes in an episode.
- Reflex Robotics advertised for a principal world-model engineer to build action-conditioned simulators and the evaluation tools around them. It said base models reach about 80% success while customers need 99.99%. The pain is real, but the money went to a hire.
- Mujin is the integrator round 2 named as the likely buyer. Its sales director already says palletizing software works out 'crush factors and stability factors' on the fly. For 'will this tip?', the named customer sells its own answer.

3. THE NEAREST GENERAL SELLER POINTS ELSEWHERE. Themis AI came out of an MIT robotics professor's lab in 2021 and sells honest uncertainty for any model. In 2025 MIT News described its work as telecom, oil and gas, and many customers building LLMs. Its 2026 site leads with engineering simulation and agent or document workflows, and its use-cases page never mentions robots or warehouses. Driving appears only as a demonstration or research example. This is suggestive, not proof: I found no statement that it tried robots and gave up.

4. THE PRICE CEILING IS LOW.
- Google's Gemini Robotics-ER 2 offers video progress and success detection with a free tier, or $1 in and $5 out per million tokens, doubling on 1 January 2027. It judges progress and success from video, not a planned action in advance, and offers no honest probability, so it is only a partial substitute.
- NVIDIA's Cosmos-Reason2 answers free-form questions about physical scenes with open weights cleared for commercial use.
- FARM reads failure risk from a frozen world model with 33,985 trained parameters. SafeContract is a training-free monitor with statistically set thresholds.

5. NEIGHBOURING MONEY GOES TO A DIFFERENT JOB. Alloy ($8M, August 2026, several customers joined the round) finds root causes after failures. Robocurve ($10M, September 2026) independently tests models before use. One Robot (YC Winter 2026) sells simulated practice and testing. I found no funded company selling a probability before each action.

6. THE PROMISE IS HARD TO KEEP. On 419 paired real trials, a world model ranked policies perfectly but got 46% of single verdicts wrong. An OpenVLA warning monitor with strong scores after the fact still raised 3.32 warnings per clean run. In the closest calibrated JEPA safety paper, the guarantee comes from fixed rules, and the learned score only reorders actions already allowed. A buyer who needs safety would pay for the rules before the probability.

AGAINST MY SIDE. Reflex's 99.99% target, NTT's planned work with Mujin and Alloy's paying customers show that failures cost real money. Plus One Robotics sells round-the-clock remote staff who step in on exceptions, so knowing when to call a person has value.


## Sources
- https://weirdlabuw.github.io/swm/: Semantic World Models project page: draw planned actions, type a question about the future state, and see Yes and No probabilities. Same inputs and outputs as the idea.
- https://arxiv.org/abs/2510.19818: Full text opened: tested in two simulated settings only, needs exact simulator state to build its training questions, yes/no questions only, and too heavy for trying many actions on one graphics chip.
- https://arxiv.org/abs/2608.13438: ContactGuard, full text opened: real two-arm robot, about 250 labelled grasps per task, predicts hidden features after a planned grasp and stops before contact. Beats a direct classifier on all four tasks, two of them near ties. I found no test of whether its probabilities are honest and none at a new site.
- https://arxiv.org/abs/2609.11445: FARM, full text opened: with no local labels, results swing from 41.4 to 90.9 depending on robot and training set; Franka is 51.6 to 55.9, rising to 75.8 after training on local labels. A method with no world model ranks first on unseen simulated tasks.
- https://arxiv.org/abs/2305.10272: Amazon Robin: five averaged decision-tree models estimate pick success, trained on over 394,000 picks and used on over 200 million packages. Fleet tests beat hand-written ranking rules. No world model.
- https://arxiv.org/abs/2608.17496: Calibrated JEPA safety paper, simulation only: removing the calibration step raises calibration error from 0.04 to 0.14 with ranking almost unchanged. Its lead over a reranking-only baseline is not statistically significant, by its own account.
- https://arxiv.org/abs/2508.09346: Calibrated safety-chance prediction built on world models, tested on two simulated tasks and physical Donkey Cars, including shifted conditions. Shows the honest-probability part has been done for camera-driven cars.
- https://arxiv.org/abs/2610.16309: ReAP: predicts future failure risk from a proposed action, tested on three real robot tasks. It sets alarm thresholds rather than showing that stated probabilities match outcomes.
- https://arxiv.org/abs/2605.29605: VLAConf: task-success probability from a robot policy's own frozen features, fitted with a small set of labelled attempts and no world model. A strong simple alternative.
- https://arxiv.org/abs/2511.19932: CoPack: an ordinary physics simulator plus real deployment feedback cut packing collapse by 35% against baseline methods. For 'will this stack collapse?', a non-world-model route already works in practice.
- https://arxiv.org/abs/2612.26425: Video world models agree with real robot outcomes only 47.5 to 52.3% of the time in closed loop, against 71.4% between repeated real trials. Indirect evidence, because these models generate video.
- https://dexterity.ai/blog/foresight: Dexterity says its Foresight model rolls the world forward under candidate actions, judges whether a grasp will hold or a placement stay stable, and keeps uncertainty bounds, trained on over 100 million production actions. Company claims with no accuracy figures.
- https://sereact.ai/cortex: Sereact scores predicted plans for progress, risk and efficiency inside its own live robots. The page offers the robot product, not the scores separately.
- https://www.robotics247.com/article/how-supervised-autonomy-keeps-robot-arms-moving: Plus One Robotics' CEO: robots call a remote person when below a confidence threshold, calls take about six seconds and will not get much shorter, so the other route to efficiency is fewer calls. Shows real pain and an existing in-house answer. Page appears dated April 2024.
- https://encord.com/blog/warehouse-robotics-roundtable-recap/: April 2026 recap: an Addverb engineer says good test scores do not predict behaviour when a new facility's lighting differs slightly; Nomagic uses remote operators who step in within 15 seconds on average. Neither asks to buy an outside score.
- https://jobs.khoslaventures.com/companies/reflex-robotics/jobs/70320363-principal-ai-research-engineer-world-models: Closed Reflex Robotics job advert: base models reach about 80% success, deployments need 99.99%, and the company wanted to hire someone to build world models in-house.
- https://www.ycombinator.com/companies/one-robot/jobs/LDM2P6d-founding-machine-learning-eval-layer: One Robot (YC Winter 2026) sells world models and testing for robot policies and is hiring to 'build confidence layers'. A likely entrant, but its stated product is testing before launch, not a score before each action.
- https://arxiv.org/abs/2611.27939: Nov 2026 paper arguing a model should give the planner a predicted chance of success, with calibrated risk. Simulated walking robots only.
- https://dexterity.ai/challenge: The Foresight API Challenge was a student box-packing contest scored on density, now concluded. It was not a service for asking stability questions.
- https://www.onerobot.io/: One Robot sells world models trained on a customer's robot data to find policy failures. It works by generating the camera stream, so it is not video-free.
- https://amilabs.xyz/: AMI Labs says it develops action-conditioned world models that predict in representation space, with robotics and industrial control as targets. No product or probability output is described.
- https://sacra.com/research/ami-labs: Third-party analysis describing a planned hosted API and a self-hosted version from AMI Labs. Not confirmed by AMI's own site.
- https://ai.google.dev/gemini-api/docs/robotics-overview: The overview page for Gemini Robotics ER 2 lists progress understanding and success detection, but no feature that predicts success before acting. This counts against the 'big player already does it' argument.
- https://arxiv.org/abs/2612.10187: Dec 2026 paper: large multimodal models show weak and inconsistent prediction of the consequences of their own proposed actions, in virtual physics puzzles. This also counts against my side.
- https://www.1x.tech/discover/redwood-ai-world-model: 1X's in-house model predicts hidden codes of future frames plus a value for task success, and is used to compare its own robot policies.
- https://arxiv.org/abs/2309.13224: Follow-up abstract on the same Amazon system: up to 6 million packages a day and over 2 billion handled by the Robin fleet so far. The total covers earlier heuristic methods as well as the learned predictor.
- https://arxiv.org/abs/2506.10359: Amazon follow-up for item picking: a pretrained visual encoder predicts pick success with no world model and beats the shallow model. A one-week test of about 17K picks suggested potential reductions of 38% in mispicks and 2% in multipicks. Moving from items to packages scored 85.43 AUC with a frozen encoder and 87.40 when finetuned.
- https://arxiv.org/abs/1802.05992: Nomagic's grasp-success network: predictions were very poorly calibrated without data augmentation and well calibrated with it. Offline grasp data on the image split, no real-robot calibration test, no world model.
- https://arxiv.org/abs/2604.20472: Temporal-difference calibration of success predictors on policy features or action probabilities, no world model needed for the prediction. Real WidowX unseen tasks Brier 0.153 (base success rate 45.8%); real Franka unseen tasks 0.215. Direct transfer from LIBERO simulation to WidowX fails: 53.69 AUC, Brier 0.413.
- https://arxiv.org/abs/2109.14082: Conformal prediction wrapped around an existing grasp-success network gives a guaranteed miss rate from few samples (about 1 divided by the target rate). At a 5% target it achieved a 0.05 miss rate and 0.11 false alarms. Synthetic grasp dataset; it assumes new cases resemble the calibration cases, and it bounds missed failures rather than making a stated 70% honest.
- https://arxiv.org/abs/2609.39235: Latent world models on frozen backbones (including V-JEPA 2) rank actions reliably only for targets 5 to 10 control steps ahead, while task goals lie 16 to 53 steps away. The limit persists even with a perfect simulator.
- https://arxiv.org/abs/2403.07877: AGAINST MY SIDE. Side-by-side grasp study: 82% accuracy when a future observation is predicted first vs 72% for a direct model. The predicted future here is an image.
- https://arxiv.org/abs/2612.12818: AGAINST MY SIDE. RoboAct-WorldVLA simulation ablation: 76.4% average success with the world model vs 68.5% for a separately trained critic without one, both choosing among six candidates.
- https://arxiv.org/abs/2606.23085: Foresight, mixed evidence. Features predicted from the action beat current-image features on one long-task benchmark (0.89 vs 0.85) and barely on another (0.83 vs 0.81), using its best detector type. It names compute cost and delay as a key limitation.
- https://arxiv.org/abs/2610.09134: Released robot world models often score verified failures as success-like: 80% on 484 LIBERO failures after normal tuning, cut to 30 to 43% by training on verified failures. The authors say they do not treat the value output as a calibrated probability.
- https://arxiv.org/abs/1804.08018: ShapeStacks: a plain image classifier predicts whether a block stack is stable, with 74.7% accuracy on real photos vs 75% for a physics-engine approach, needing no physics engine at test time. Modest accuracy, toy blocks.
- https://berkeleyautomation.github.io/dex-net/: Dex-Net trains networks to predict the success probability of a candidate grasp from a point cloud. Version 4.0 clears bins of up to 25 novel objects with over 95% reliability on a physical robot, with no learned world model.
- https://www.cbinsights.com/esp/industrials/manufacturing-tech/robot-foundation-model-developers: Public list of robot foundation model developers. I counted 15 names; about six are dedicated robot-model builders by my own reading. The page may not show the full paid list.
- https://epoch.ai/publications/where-autonomy-works-evaluating-robot-capabilities-in-2026: Most handling and manipulation tasks remain largely in the lab. Commercially deployed tasks such as warehouse picking are simpler ones where purpose-built systems already work well.
- https://arxiv.org/html/2604.20246: Cortex 2.0 paper: a risk part predicts the probability of failure along an imagined path. The scoring part is supervised by Sereact's own force, vacuum and contact data from deployments.
- https://arxiv.org/html/2511.14759: Physical Intelligence trains its own multi-task value function predicting steps left to success, and says it correctly identifies mistakes in an episode.
- https://jobs.madrona.com/companies/runway-3/jobs/81324241-member-of-technical-staff-robotics-engineer: Runway robotics engineer advert (now closed) at $270k-370k a year, including diagnosing real-world policy failures and running physical evaluation in-house.
- https://www.mmh.com/article/depalletizing_and_palletizing_gain_in_flexibility/Dematic: Mujin's director of sales says palletizing algorithms work out crush factors and stability factors on the fly; Vanderlande's load-forming software also uses fragility rules. Load stability is already a built-in feature.
- https://www.thefastmode.com/services-and-innovations/51394-ntt-develops-physics-based-world-model-to-improve-autonomous-robot-decision-making: NTT built its own physics-based world model and plans field trials with Mujin on airport baggage. It shows real interest, but as a developer rather than a buyer.
- https://news.mit.edu/2025/themis-ai-teaches-ai-models-what-they-dont-know-0603: Themis AI, founded 2021 from Daniela Rus's MIT lab, sells uncertainty for any machine-learning model. Named work is telecom and oil and gas, and many customers build large language models.
- https://themisai.io: 2026 home page leads with engineering simulation and agent or document workflows, with a paid evaluation as the entry step. Driving perception appears as a chip demonstration.
- https://themisai.io/use-cases/: The use-cases page contains no mention of robots, warehouses or physical tasks. Autonomous driving is listed under research and demonstrations.
- https://aistudio.google.com/docs/robotics-overview: Read through a page-summarising tool: Gemini Robotics-ER 2 supports progress understanding and success detection from video. No confidence scores are offered and nothing is said about predicting success in advance.
- https://aistudio.google.com/docs/pricing: Read through a page-summarising tool: Gemini Robotics-ER 2 has a free tier, then $1 input and $5 output per million tokens until 31 December 2026, rising to $2 and $10.
- https://huggingface.co/nvidia/Cosmos-Reason2-8B: Open-weight NVIDIA model that answers text questions about video using physics understanding, aimed at robotics, and stated as ready for commercial use.
- https://arxiv.org/abs/2605.28726: SafeContract is a training-free failure monitor with statistically set thresholds and linked code. No single monitor works across robot model types, which also hurts a one-size-fits-all product.
- https://arxiv.org/abs/2606.29699: An OpenVLA failure monitor with strong after-the-fact scores still averaged 3.32 warnings per clean run, so good test scores do not mean usable warnings.
- https://www.webull.com/news/15395561253774336: Press release: Alloy Robotics raised $8M in August 2026 for finding root causes of robot failures after they happen, with several customers joining the round. Evidence of a paid neighbouring need.
- https://dealroom.co/news/151033-robocurve-raises-10m-seed-to-audit-how-ai-models-control-robots/: Robocurve raised $10M in September 2026 for independent testing of AI models controlling robots. It tests models rather than scoring each action.
- https://ycombinator.com/companies/one-robot: One Robot (YC Winter 2026) sells world-model simulations for robot training and testing, not a probability answer before each action.
- https://www.plusonerobotics.com/products/yonder: Plus One Robotics sells round-the-clock remote staff who handle robot exceptions within seconds, one person covering many systems. This is the existing answer when a robot is unsure; no price is shown.

## Checked again on 28 December 2026, evening

A second search (about 25 queries, one AI agent, mostly abstracts and passages) looked for anyone who had already answered the exact question. **Nobody was found.** These are close and were not listed above:

- [VLA confidence calibration](https://arxiv.org/abs/2507.17383) (v3, October 2026): how honest robot policies' own confidence is before and during a task, and simple corrections. Simulation, no world model, no new sites.
- [Calibrated safety gating](https://doi.org/10.3390/s26103140) (May 2026): correcting a policy's confidence cuts its calibration error from 0.303 to 0.100. Simulation, no world model.
- [ConfGrasp](https://github.com/yeganebagheri/confgrasp) (December 2026): a promise of at most 20% failures broke on 4 of 5 held-out scenes. So honesty does not carry over to new places by itself.
- [FARM](https://arxiv.org/html/2609.11445), listed above, also has this: with 35 labelled attempts per new task, reading a world model's state ranked failures better than a direct classifier (74.2 against 69.2). That is ranking and not honesty, and new tasks, not new sites.
- [Driving monitor audit](https://arxiv.org/abs/2609.30557) (September 2026) points the other way: a monitor on ordinary outputs did better than one on hidden codes (0.825 against 0.780).

**Rivals to include,** from the same search: a correction pulled towards "change nothing", because plain recalibration on 25 to 100 cases often makes odds worse ([medical preprint](https://www.researchsquare.com/article/rs-11717294/v1), [simulation study](https://arxiv.org/abs/2610.39065)).
