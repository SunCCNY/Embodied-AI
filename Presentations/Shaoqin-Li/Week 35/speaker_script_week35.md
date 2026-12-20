# Week 35 speaker script (Part 3 of 3)
Shaoqin Li · Simulation only. Reused slides keep the CX-audited Week 32 wording; new slides are written from the P10-P13 evidence.

## Slide 1 — Week 35 | Part 3: Follow-up training, a control and robustness

This is the last part. After the five attempts in Part 2, I ran three follow-up tests on the open questions. The results are better on one reference and the same on the other, and no row passes the full test. I will show rollouts, the control, and the robustness tests, including the failures.

Evidence: P10 results (RESULTS_FOR_ROG.md), P12/P13 manifests

## Slide 2 — Part 2 left three questions open

Part 2 left three questions. On c2, the policies fly slightly less than the gate and the reference itself flies only 0.22 seconds. On c3, the one attempt ended before the jump. And A4 combined two changes, extra training and a doubled velocity weight, so I could not say which one helped.

Evidence: P09 final report; P10 order

## Slide 3 — I planned three follow-up tests before training

I wrote the plan before training. First, the start mixture on c3; the A4 recipe on top only if the first run reached the takeoff. Second, a control: resume A2 without the velocity weight, to separate the extra training from the weight. Third, robustness cells. All of it used 3.69 of the 6 GPU-hour cap.

Evidence: P10 order; STATE.md (B1 4206 s, B2 4385 s, C1 4685 s)

## Slide 4 — B1: the start mixture got c3 to the takeoff

On c3, the earlier attempt never reached the jump. With the start mixture, all twenty episodes reached the takeoff. They then ended in flight on the end-effector height check, with the left wrist more than a quarter meter from the reference height. That was enough progress under my rule to run the next step.

Evidence: P10 B1/summary_b1.json; P12 video V3

## Slide 5 — B2: the c3 variant now completes the clip and flies

B2 is B1 plus the A4 recipe, so it is a combined candidate: its gain cannot be split between the extra training and the weight. All twenty episodes complete the clip with no fall and with a flight of 0.345 to 0.365 seconds, and eighteen meet the recovery gate. It still fails the joint-error gate in twenty of twenty, so the full test stays at zero. Both clips are chosen by a rule fixed before rendering: the first episode, and the median joint-error episode.

Evidence: P10 B2/summary_b2.json; P12 videos V1a, V1b

## Slide 6 — B2’s remaining error sits in the right shoulder

The joint-error gate fails because of the arms. The right shoulder carries 38 percent of the squared error. The reference itself sits exactly on the right shoulder roll and yaw limits. That fits a limit-related explanation, but I did not test it. It is a hypothesis, and testing it needs a reference repair or an arm-weighted objective.

Evidence: P10 B2/diag/rms_by_joint_b2.json; ref_vs_joint_range_c3.json

## Slide 7 — C1 control: the extra training alone matched A4’s gate counts

This is the control for Part 2. A4 had extra training and a doubled velocity weight. C1 resumes the same parent for the same number of updates without the weight change, with a different seed than A2. C1 matches or slightly exceeds A4 on every gate count. So doubling the weight was not necessary for these gate counts in this lineage and seed. It does not separate the extra iterations from the rest of the resume procedure, and one seed is not a general effect. A4 is ahead in root speed after landing: 2.81 versus 2.60 meters per second, with the reference at 2.88.

Evidence: P10 C1/control_table.json (corrected wording from P11)

## Slide 8 — The c2 control rollouts: the clip completes, the flight gate fails

These are two rule-picked C1 episodes. Both complete the clip with recovery and joint tracking passing, but their flight is 0.185 and 0.210 seconds against the 0.24-second gate, and the c2 reference flies 0.22 seconds. The gate stays unchanged. This does not prove the flight is impossible, because a reference flight time does not cap what a learned policy can do.

Evidence: P10 C1 raw; P12 videos V2a, V2b

## Slide 9 — Robustness: friction and mass cells hold; every delay cell fails

I ran seven cells for each of three policies on fresh seeds. Friction and torso-mass changes leave the clip completing in nineteen or twenty of twenty. The recovery gate is more sensitive: the c3 policy B2 drops to five of twenty at high friction. Every 25 and 50 millisecond action-delay cell ends early on the end-effector height check for all three policies, because the training configuration has no actuator delay. I set no pass threshold in advance, so I show counts and declare no cell pass or fail.

Evidence: P10 step3/{C1_c2,A4_c2_supp,B2_c3}/table.json

## Slide 10 — Action delay ends both policies early

These are the first episodes of the 25 millisecond delay cell. The c3 policy B2 ends on the end-effector height check at 2.54 seconds; the c2 policy C1 ends at 0.7 seconds. The training configuration had no actuator delay, so this is a range the policies never saw, not the failure of a delay-trained policy.

Evidence: P10 step3 D25 cells; P12 videos V4a, V4b

## Slide 11 — Training curves for the three follow-up rows

These are the training curves for B1, B2 and C1, smoothed with a 50-update moving average. B2 and C1 were resumed, so their x axis starts at their first update, not at the beginning of the lineage. The mean training episode length of B2 jumped from 94 to 202 steps between updates 4500 and 4750. These are training diagnostics under randomization; they do not replace the strict evaluation and do not prove a causal effect.

Evidence: week33_evidence_2026-11-03/curves/P10_{B1,B2,C1}_*.csv

## Slide 12 — Part 3 result: closer on c3, still no full pass

Where I stand: the start mixture gets c3 to the takeoff, and the combined candidate B2 completes the clip and flies. For c2, the weight was not necessary for these gate counts in this one lineage. Still open are the c2 flight gate, the c3 right arm, and delay robustness. I do not claim a physical result, a multi-seed result, or that anything is impossible.

Evidence: P10 RESULTS_FOR_ROG.md (P11 corrected)

## Slide 13 — Three next tests I would discuss with Prof. Sun

These are proposals; none has run. The first checks whether the references themselves are limiting: the c2 flight time and the c3 right shoulder. The second adds action delay to training, because every policy in all three parts fails there. The third repeats the key rows on more seeds with matched budgets.

Evidence: P10 section 7 (what remains open)

## Slide 14 (appendix) — Evidence and reproducibility

Everything here traces to raw result files. The P10 report was reviewed independently and its wording was corrected. The rollout media were hash-checked after transfer. The videos stay private because the references are derived from LAFAN1 motion data.

Evidence: P10-P13 manifests, SHA-256 hashes
