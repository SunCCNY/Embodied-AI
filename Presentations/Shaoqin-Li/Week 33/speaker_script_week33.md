# Week 33 speaker script (Part 1 of 3)
Shaoqin Li · Simulation only. Reused slides keep the CX-audited Week 32 wording; new slides are written from the P10-P13 evidence.

## Slide 1 — Week 33 | Part 1: Run, then jump on command

Last week produced more results than one talk can hold, so I split them into three parts. Today is the command-policy route. Unlike my first Week 32 deck, every result here comes with a rollout video from the saved policy, so you can see what the numbers mean. Everything is simulation; nothing has run on a physical R1.

Evidence: P04, P08 raw results and P13 rollout manifest

## Slide 2 — The project goal is a reusable bag of R1 movement skills

My long-term idea is a bag of skills that I can use in one simulated scene. The R1 should follow movement commands and perform actions while staying balanced. That makes transitions important: I need to know not only whether it can jump, but whether it can run into the jump and keep moving afterward. Nothing in this presentation is a physical-robot demonstration.

Evidence: Week 31 slides 1–2 and 22–23

## Slide 3 — Week 31 left three specific gaps

The important distinction is between the names of the skills and the measured behavior. A policy going fast can still be walking. Jumping jacks can leave the ground without solving a running jump. And one successful rollout does not tell me how the skill handles different timing or delays. Those were the gaps I turned into explicit tests.

Evidence: Week 31 slides 12, 14–16, 20, 22

## Slide 4 — I split the week into a prerequisite and two routes

There are two routes in the results, not one policy that changed its purpose halfway through. I first needed a true-running controller. One route extended that controller with a jump command. In parallel, the other route prepared a running-jump motion reference for a separate imitation tracker. Success in the command route does not make the imitation route a success. Today I only cover the first two steps: the running gait and the commanded jump. The imitation route is the next talk.

Evidence: P04 README/JUMP_STAGE; P02; P08/P09 plans

## Slide 5 — Three terms and one fixed test

Three terms are enough for today. A policy is the trained controller. Both controllers in this talk learn by reinforcement learning, which means trial and error against a reward score, with no human reference motion; imitating a human motion is the next talk, and it also uses reinforcement learning with a tracking reward. Training changes it; evaluation freezes it and measures it. I fixed the evaluation before I picked any model: twenty seeded episodes per row, and at least sixteen of twenty must pass. For the command policy, the airborne gate is at least 0.12 seconds.

Evidence: Week 32 deck slides 8 and 10 (CX-audited); P08 evaluation plan

## Slide 6 — First, I trained and verified a true running gait

Before I asked for a jump I needed a real run, not a fast walk. This clip is the first of the twenty test episodes: the robot runs for the full twenty seconds at the commanded two meters per second. The caption on the last frame is read from the raw result file: all five run gates passed, the center of mass moved at 1.95 meters per second, and the robot was airborne about 16.5 percent of the time. All twenty episodes passed this test.

Evidence: P04 raw/runftv2_model_14498_vx2.json; JUMP_STAGE §1

## Slide 7 — I then gave that running controller a jump request

For the command route I appended one jump-countdown input to the running controller. During a short requested window, the rewards encouraged the larger flight and height; outside the window, the normal running task remained. This makes the requested jump distinct from the small flight phases in an ordinary run. I tested the full before-and-after sequence in one physics rollout.

Evidence: P04 JUMP_STAGE §2; jump task self-tests

## Slide 8 — My first commanded jump was too flat, so I fixed the target

Both clips use the same seed and the same jump command at five seconds. On the left is my first attempt. It leaves the ground, but its apex is only 2.6 centimeters, below the test requirement, so this episode fails the apex gate. The cause was a mismatch: my reward did not measure height the way the test does. I changed the reward to pay for whole-body rise above the takeoff point and trained further. On the right, the corrected policy rises 9.1 centimeters, flies 0.31 seconds, and passes all eleven jump gates. Across all twenty episodes the mean rise went from about 3 centimeters with zero passes to about 10 centimeters with twenty passes.

Evidence: P04 raw jump_model_17497 / jumpapex_model_20496; P13 videos W2a, W2b

## Slide 9 — I reproduced the nominal commanded jump

The original command policy passed all twenty nominal episodes. Two commands per episode gave forty successful events. Random command timing was weaker: sixteen of twenty passed, below the eighteen-of-twenty acceptance target. Friction edge cells passed.

Evidence: P08 S1/rework_v2 raw

## Slide 10 — I found a clear action-delay boundary

At twenty-five milliseconds, the composite run-jump test failed even though the policy did not fall. At fifty milliseconds, all twenty episodes fell. Survival and the complete skill test are different outcomes.

Evidence: P08 S1/rework_v2 B0/D25/D50

## Slide 11 — What a 25 ms and a 50 ms action delay do to the jump

These two clips use the corrected jump policy with a delay added between the policy and the joints. With 25 milliseconds the robot still jumps, with 0.295 seconds of flight and an 8.6 centimeter apex, but it fails the running checks before and after the jump, so this episode fails. With 50 milliseconds it falls at 1.78 seconds, before the jump command even arrives. Over twenty episodes the 25 millisecond cell had no passes and no falls, and the 50 millisecond cell had no passes and twenty falls.

Evidence: P08 S1/rework_v2 m20496v2_D25 and _D50; P13 videos W3a, W3b

## Slide 12 — I reduced landing peaks, but missed the target

The landing candidate reduced the mean peak from 8.77 to 6.27 body weights and the maximum from 10.00 to 8.01. But the target was a maximum no greater than seven. It missed that target and was not promoted. Torque saturation also increased.

Evidence: P08 S3/raw and S5/bankB B0

## Slide 13 — Landing: the candidate policy next to the original

These two clips are not the same seed: the landing candidate is seed 3000 in bank A, and the original policy is the first episode of bank B, seed 5000. So the single peak numbers in the captions must not be compared with each other. The comparison that counts is the twenty-episode statistic: the candidate lowered the mean peak but still missed the target of at most seven body weights at its maximum.

Evidence: P08 S3/raw; S5 bankB; P13 videos W4a, W4b

## Slide 14 — I gained delay-tolerant running and lost the jump

Delay training changed the behavior, but not in the way I needed. The policy could run under the tested delays without falling, while the jump disappeared. I stopped this branch rather than choosing an earlier checkpoint after seeing the failure. The clip shows the delay-tuned policy at nominal timing with a jump requested at five seconds: it keeps running and does not jump. Its raw result records a 0.075-second flight and zero apex.

Evidence: P08 S4/raw; S5 decision

## Slide 15 — What Part 1 can add to the L4DC delay paper

Why this belongs in my paper. The paper is about how much command delay a learned humanoid controller can take. It trains five video-derived motions and finds a cliff at twenty to thirty milliseconds without delay training, and fifty to seventy with it. Part 1 has results the paper does not have yet: a second kind of policy, one that follows a speed command and has no reference motion, and a jump, which is the most dynamic skill I have. Four things could go in. First, the same cliff: no passes at twenty-five milliseconds, and all twenty falls at fifty. Second, at twenty-five milliseconds nothing fell but nothing passed, so survival alone overstates what the robot can still do. Third, the delay fine-tune kept the run and lost the jump, which is the cost the paper already warns about for dynamic motions. Fourth, in the imitation run-jump policies from Part 3, friction and mass changes left nineteen to twenty of twenty clips complete, but every delay cell completed none. These are proposals. Each one needs its numbers taken from the raw files, and the paper edits go through Professor Sun. Landing and the commanded-jump result itself stay out; they are a skill result, not a delay result.

Evidence: P08 S1/rework_v2 D25, D50; S4/raw; P10 step3 tables; L4DC main.tex

## Slide 16 — Part 1 result: the commanded jump works; delay is the open problem

The commanded jump works in its nominal setting and passes repeated commands. It is weaker for random command timing. The landing candidate improved the average but missed my pre-set target, and every delay test failed. The delay fine-tune is the clearest trade: it ran, but it gave up the jump. So the delay envelope is the open problem. Next time I show the second route, imitating a human run-jump.

Evidence: P08 S1/S3/S4/S5 raw results

## Slide 17 (appendix) — Evidence and reproducibility

All numbers come from raw result files. The videos were rendered from the saved policies on the CPU, with an identity test that checks each rendered episode against the raw result. The videos and references stay private; the manifests and hashes are in the shared repository.

Evidence: P08/P13 manifests, SHA-256 hashes
