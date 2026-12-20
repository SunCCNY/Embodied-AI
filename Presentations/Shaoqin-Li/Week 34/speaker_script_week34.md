# Week 34 speaker script (Part 2 of 3)
Shaoqin Li · Simulation only. Reused slides keep the CX-audited Week 32 wording; new slides are written from the P10-P13 evidence.

## Slide 1 — Week 34 | Part 2: Imitating a human run-jump

Today is the second route. Instead of telling the controller when to jump, I give it a human run-jump as a reference and train it to track that motion. I tried five bounded attempts. None passed the full test, but their rollouts and training curves show where the problem is.

Evidence: P09 raw results; P13 rollout manifest

## Slide 2 — Where Part 1 stopped, and why I tried imitation

In Part 1 the jump was requested by a countdown. Here I ask a different question: can the R1 follow a recorded human running jump all the way through? That is a stricter test, because it asks for the whole sequence and for matching joint motion.

Evidence: Week 32 deck slides 17-20

## Slide 3 — Four terms make the rest of the talk easier to follow

A policy is the actual learned controller. A reference is a target motion. Training changes the controller to pursue its rewards or reference, while evaluation freezes the controller and applies a fixed test. This is why I separate the learning curves from the final success counts. The terms are related but not interchangeable.

Evidence: P04/P09 task and evaluation contracts

## Slide 4 — For imitation, I changed the source of the motion

The imitation route continues the idea of teaching motions from human data, but last week the source was different. Week 31 reconstructed movement from ordinary video. This running-jump branch used LAFAN1 recorded human motion, then retargeted and repaired it for the R1. I call the two chosen references c2 and c3 in the logs. These are just candidate names, not separate controller architectures. The alternative c3 keeps its own source-anchored test. The two clips are playbacks of the reference motions themselves, drawn kinematically. They are not a trained policy and no physics runs in them.

Evidence: Week 31 slides 18-21; P02 README; P13 videos W6a, W6b

## Slide 5 — Then I built the imitation test around a repaired reference

The imitation path needed a reference the robot could at least represent. The original pilot failed during the approach, before the intended jump. I checked the stored motion and native environment, then tested changes to learning rather than declaring the robot incapable.

Evidence: P09 D0; S6 admission

## Slide 6 — A complete imitation pass required four things together

The logs call this the L1 gate. I use full test in the slides. It is a conjunction: finishing without a fall or unintended body contact, enough physical flight, adequate recovery speed, and sufficiently accurate joint tracking. For the original c2 reference, physical flight must last at least 0.24 seconds. Mean joint RMS must stay at or below 0.15 radians, roughly nine degrees, with the higher-percentile bound also met. A row needs sixteen full passes out of twenty. The command route uses a different test, so its 0.12-second jump threshold must not be substituted here.

Evidence: P09 unchanged s6_eval.py; P03/P09 gate text

## Slide 7 — I tested three explanations for the early tracking failure

The original pilot ended before reaching the intended jump. I did not treat that as proof that the jump was physically impossible. I tested three learning explanations separately. A1 widened and then restored a tracking tolerance. A2 changed which reference phases training episodes began from. A3 increased an existing speed-tracking reward. Each was a fresh single-seed training attempt, with its one intended scientific change plus read-only diagnostics.

Evidence: P09 A1–A3 manifests; D0 diagnosis

## Slide 8 — I changed where training episodes started

I split the starts into four equal components. This was a training-only change. The evaluation still began at frame zero with the original termination threshold. A2 was the first attempt to complete the clip, but this is still a single-seed observation.

Evidence: P09 A2 manifest; p09_cfgs_v2_copy.py

## Slide 9 — Five attempts finished; none passed the full test gate

A1 relaxed the training termination threshold and then tightened it. A2 changed start-phase sampling. A3 increased velocity reward weight. A4 combined the A2 configuration with the velocity change and extra training. A5 changed the reference under the original sampler. Only A2 and A4 completed the clip; every full test count remained zero.

Evidence: P09 A1–A5 raw JSONs

## Slide 10 — What the attempts look like in simulation

These are the first episodes of three rows, chosen by a fixed rule before rendering. A1, with the temporary tolerance change, ends early at 0.82 seconds. A4, the best c2 row, completes the whole clip, but its flight is 0.205 seconds against the 0.24-second gate, so it still fails. A5 uses the c3 variant and ends at 0.54 seconds. Each caption is copied from the raw result file; none of the five rows passed the full test.

Evidence: P09 A1, A4, A5 raw JSON; P13 videos W7a, W7d, W7e

## Slide 11 — I monitored the learning curves, not only the final score

These are the actual training curves, not the final evaluation scores. A2 and resumed A4 developed longer episodes. A1 became shorter again as its tolerance tightened. A3 and the c3 variant remained short. The x-axis starts at the first saved diagnostic for each row; A4 already inherited A2 training, so these are not matched fresh starts. Training uses varied reference starts, pushes and randomization, so episode duration is not a full skill pass.

Evidence: P09 A1–A5/train_diag_every250.json

## Slide 12 — I saw progress in recovery and joint tracking

A4 recovered at the required speed in all twenty episodes. Eighteen met the joint-error gate, compared with zero for A2. The no-fall count stayed eighteen. Flight remained zero. Sixteen episodes met all non-flight gates together; I do not count them as full passes.

Evidence: P09 A2/A4 raw JSONs

## Slide 13 — Flight duration remained the binding common failure

A2 flew for 0.200 to 0.225 seconds. A4 flew for 0.195 to 0.215 seconds. The R1 reference geometry gives about 0.22 seconds of airborne time, while the physical gate is 0.24. That suggests a tension between close tracking and the flight requirement. Geometric reference flight and physical force-based flight are different measurements, so this does not prove impossibility.

Evidence: P09 A2/A4 raw; S6 reference admission

## Slide 14 — I kept the extra-training confound visible

The result is encouraging as engineering progress, but it is not an isolated test of the velocity reward. A4 had more total updates and a resumed training lineage. I need matched-budget, multi-seed tests before making a causal claim.

Evidence: P09 A2/A4 manifests and raw

## Slide 15 — I tried one other reference and kept one slot unused

The alternate c3 reference still failed early under the original configuration. I did not train c3 with the successful start mixture in this sweep. I also did not manufacture a slower reference just to fill the sixth slot.

Evidence: P09 A5 raw/admission; A6 README

## Slide 16 — The failed attempts also narrowed the next question

The negative results help locate what still needs testing. Simply relaxing termination and returning to strict settings was not enough. Simply increasing the speed reward was not enough. A different reference under the original configuration also failed early. The phase-mixture attempts made the largest observed progress on c2, but more seeds and matched budgets are needed before I turn that observation into a general causal claim.

Evidence: P09 A1/A3/A5 raw; final report

## Slide 17 — I stopped where the evidence stopped

The most important boundary is that all of this is simulation. I have not validated these policies on hardware. I also do not have a new rollout video from this sweep. The plotted evidence comes from the saved numeric evaluations.

Evidence: P08/P09 final reports; data handling rules

## Slide 18 (appendix) — I also tracked error during training

The left graph is episode-mean training joint RMS, and the right graph is anchor velocity error at the last step. I do not use these as L1 passes or compare them directly with the strict evaluation values. A4 is a resumed policy and A5 changes reference. A1 did not log the new joint RMS metric, so it is omitted rather than filled in. Each curve comes from its saved native-training diagnostics.

Evidence: P09 A2–A5/train_diag_every250.json

## Slide 19 (appendix) — A1 episodes shortened as I restored strict tolerance

A1 started with a wider end-effector termination tolerance, then tightened it to the original setting. The duration curve fell sharply around the return to strict tolerance. This describes one training run; it does not prove a unique cause. The final strict frame-zero evaluation still failed all twenty episodes. The data were already logged; I did not rerun training to make this graph.

Evidence: P09 A1/train_diag_every250.json

## Slide 20 (appendix) — The other two attempts: A2 and A3

A2, with the start-phase mixture, completes the clip but misses recovery, joint tracking and flight. A3, with only the doubled velocity reward, ends at 0.84 seconds.

Evidence: P09 A2, A3 raw JSON; P13 videos W7b, W7c

## Slide 21 (appendix) — Evidence and reproducibility

All counts come from raw result files. The clips were rendered from the saved policies on the CPU, with an identity test against the raw result. The two reference clips are kinematic playbacks of the stored motions, not a policy. The videos stay private; the manifests and hashes are in the shared repository.

Evidence: P09/P13 manifests, SHA-256 hashes
