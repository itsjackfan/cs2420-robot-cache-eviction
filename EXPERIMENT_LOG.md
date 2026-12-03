# Experiment log

<!-- HUMANS ONLY; agents must not edit this file. The launcher refuses any run whose `name` isn't in this file.

## <Experiment title> (branch `exp/<name>`)
<Two sentences: the question, and the hypothesis being tested.>
- YYYY-MM-DD HH:MM EST `<run-name>`: what this ablation tests. Changes: ... Expected: ... Result: ...

Failed arms: branch, code changes, why it failed. -->

- 2026-10-26 19:45 `e2e-smoke`: hello world once again
    Changes: everything was built a la CS2243
    Expected: works
    Results: 
- 2026-11-08 15:58 `lc-baseline`: short baselines to reproduce, where possible, paper results on the LIBERO long context split. We should use the VLA-Cache, KeyframeChaining-VLA, and LAC as baselines and attempt to reproduce their numbers with smaller models with less than 100M parameters.
    Changes: add training loops and model load/configs for the 3 described baselines; add custom retrieval task environments built on top of the Isaac Gym environment similarly to LIBERO
    Expected: performance matches the papers dictated on long-context LIBERO benchmark split (or equivalent relevant benchmarks where necessary like WebShop or custom task retrieval benchmarks); likely pretty low
- 2026-11-08 17:04 `lc-smoke`: smoke to test the above infrastructure for Octo + 3 long-context adaptations
    Changes: N/A
    Expected: works

## attn-probe (branch: attn-probe)
- 2026-10-27 23:44 — `smolvla-attn-maps`: testing the attention scores and entropy of SmolVLA while solving specific tasks to see if there are specific patches that are more relevant or provide a potential inkling into a reasoning latent space for visual policies
    Changes: add attn mapping and score metrics across SmolVLA; download SmolVLA and write ViLT policy for rollouts
    Expected: specific segments are important across different layers and different timesteps, implying that there are more important attention scores 
    Results: inconclusive
- 2026-10-28 14:42 EST — `smolvla-attn-trace`: I would like to know if there are specific patches or regions that consistently carry more information across time based on their attention scores across all layers. Thus, we should, for each timestep, be sweeping for the relative attention scores at each of the patches + text + state at various layers.
    Changes: per-timestep attention metrics (also make one consistent plot for each layer in WandB)
    Expected: there are specific patches or past actions that are consistently more heavily attended to when producing actions 
    Results: INCONCLUSIVE -- incorrect implementation of attention-masking; fixed by purely 0-masking instead of removing the token entirely from the prefix
- 2026-10-28 14:42 EST — `smolvla-leave-one-out-attn-entropy`: I would like to know if there are specific patches or regions that, when removed or modified, present a significant change in attention distribution, entropy, or task success (this would signify that those images are very important at that particular timestep). 
    Changes: leave-one-out ablations for each of the "context chunks" (i.e. patches, past actions, state, etc.), then measure the same metrics and compare between the baseline (`smolvla-attn-trace`) and the new ablation to see if there are marked changes
    Expected: significant drops in some, but not all, situations when a frame/patch/etc. is left out; this would indicate that there are some pieces of context that are "keyframes" or key context, which matches existing literature
    RESULTS: INCONCLUSIVE -- incorrect implementation of attention-masking; fixed by purely 0-masking instead of removing the token entirely from the prefix
- 2026-10-28 15:37 EST - `smolvla-loo-attnmask`: as above, but with fixed 0-masking
    Changes: see results above
    Expected: more accurate / on-policy results to the above with no confounders

## lc-baseline
*NOTE: these were all done in a lwk rushed manner and probably should not be considered to be entirely robust; they should instead be considered as setting up training pipelines and baselines and as a second layer of verification on base Octo/LIBERO-10 logic. Further better ablations should focus on KeyframeChaining, potentially MemER (though the hierarchical model is a bit expensive for a project), and VLA-Cache and LightVLA on the visual token (NOT frame) side.*

- 2026-11-08 17:39 `lc-baseline-octo-l10` `lc-baseline-octo-l10-w2` `lc-baseline-vlacache-l10` `lc-baseline-lac-s1` `lc-baseline-lac-s2` `lc-baseline-ksm-s1` `lc-baseline-ksm-s2` `lc-baseline-kcvla-l10` `lc-baseline-octo-l10-w2-50k` `lc-baseline-kcvla-l10-50k`: ablation suite across Octo + the 3 long-context adaptations (full runs)
    Changes: N/A (as above)
    Expected: not great given the smaller model but not terrible either, should be better than just the baseline itself though (directional correctness lol)
    Results: slightly beter than the paper with fine-tuning on the LIBERO-Long set; KCVLA/KSM and LAC completely mess up
- 2026-11-09 09:23 `lc-baseline-lac-recover` `lc-baseline-lac-maxage` `lc-baseline-kcvla-cal` `lc-baseline-kcvla-nokf` `lc-baseline-kcvla-oracle`: fixes on the full ablation suite based on buggy results
- 2026-11-09 14:51 `lc-baseline-kcvla-simoracle` `lc-baseline-kcvla-posinit` `lc-baseline-kcvla-posinit-simoracle` `lc-baseline-lac-lam`: fixes to KFC and LAC to rerun them

**RESULTS:**
| Arm | Run | Test % (±SE) | GFLOPs | Hz | Reuse % | KF/step |
|---|---|---|---|---|---|---|
| **Baseline** | `octo-l10` (window 1, 50k) | **56.2 ± 2.2** | 17.3 | 521 | – | – |
| **History** | `octo-l10-w2` (window 2, FLOP-matched 22.7k) | 56.0 ± 2.2 | 38.1 | 513 | – | – |
| | `octo-l10-w2-50k` (window 2, step-matched) | **63.8 ± 2.1** | 38.1 | 518 | – | – |
| **VLA-Cache** | `vlacache` α=0.5 / 1 / 2 | 52.4 / 52.6 / 54.2 | 17.1–17.3 | 319–357 | 0.2 / 0.5 / 0.9 | – |
| **LAC** | `lac-s2` (p_recover 0.1) | 0.6 ± 0.3 | 7.5 | 161 | 62.4 | – |
| | `lac-recover` p=0.25 / 0.5 | 8.8 / 26.0 | 9.1 / 11.9 | 187 / 240 | 52.0 / 34.7 | – |
| | `lac-maxage` 1 / 2 | 26.0 / 18.6 | 10.1 / 8.9 | 163 / 164 | 45.5 / 53.3 | – |
| | `lac-lam` λ=0.01, max_age 1 | 27.6 ± 2.0 | 10.3 | 152 | 44.6 | – |
| **KC-VLA** | `kcvla-l10` (τ 0.5) / `kcvla-cal` (τ 0.8) | 0.0 / 0.2 | 92.2 | 379 / 411 | – | 1.08 / 0.79 |
| | `kcvla-nokf` / `kcvla-oracle` (gripper) | 0.8 / 1.0 | 92.2 | 415 / 467 | – | 0.00 / 3.25 |
| | `kcvla-simoracle` (sim-state) | 1.6 ± 0.6 | 92.2 | 476 | – | 0.23 |
| | `kcvla-posinit` τ 0.8 / sim-state oracle | 3.0 / 5.6 | 92.2 | 415 / 463 | – | 0.86 / 0.31 |

Baselines were more or less vibe coded and had bugs, so conclusions are unclear. However,
- VLA-Cache struggles to reuse visual tokens and computations despite having high alpha/k.
- LAC requires better / further training, and often struggles due to cache staleness.
- KeyframeChaining will require significant compute to train the initial contrastive encoder as well as the lightweight query-base network.

## train-gan (branch: train-gan)
We seek to train a frame discriminator in 2 stages that, at any point in time, can make a classification for a particular frame about whether or not to keep it. We begin with a simple adversarial methodology where we will train a diffusion model to generate (or augment) counterfactuals and have our frame discriminator attempt to classify the frame's scenario as relevant or not. We plan to attempt to introduce an automatic labelling and augmentation framework based on existing long-horizon samples and datasets, as well as making use of those in e.g. the OXE or other commonplace datasets.

PHASES:
1. initial labelling, augmentation, and classifier training at small scales, ablating on different objectives and auxiliary inputs
2. given the recipe from part 1, begin fine-tuning a diffusion model to generate similar, relevant samples (both positive and negative)
3. jointly train the classifier with the overall Octo base model as a learned keep/eliminate estimator, with gradients flowing through to it from an aux loss

- 2026-11-17 17:32 `robomme-baselines`: given the new benchmark, run meaningful baselines on memory methods for each using the Octo model
    - Baseline runs will include:
        - run standard Octo fine-tuned for 50k steps on the canonical RoboMME/`real-robot` datasets with window 1, 2, and 4 (`robomme-octo-w1`, `robomme-octo-w2`, `robomme-octo-w4`, `robomme-vlacache`)
        * run a baseline memory / compute method like VLA-Cache, similar 50k fine-tuning steps recipe
        - 2026-11-19 11:32 `robomme-p4-fix`: P=20 was too many action steps and was not adequately trained to predict the right noise at high step count k=19, so we reduce to fewer action steps with `robomme-octo-p20-w1-cont` `robomme-octo-p4-w1` `robomme-octo-p4-w2` `robomme-octo-p4-w4` `robomme-vlacache-p4`
- 2026-11-17 16:54 `train-gan-1-pipeline`: develop basic data pipeline and labelling based on `attn-probe` results and entropy probing to see if we can automatically label and augment for classifier training
    - [x]  Read in dataset from RoboMME
    - In a gold, transformer/history-based rollout on baseline models, collect metrics on which frames or patches are more important via attention scores (cross and self), drop in performance if removed across multiple Monte Carlo trials, grad norm at that particular input
        - 2026-11-21 21:54 `robomme-attr-w4`: determining gradient-based, score-based, and attention score-based attribution across different frames in a multi-frame contextual model as a proof-of-concept for learning contrastively / automatically labelling "important frames"
            Results: NO significant attribution signal apart from order in the context (frames closer to the context are always significantly higher), low-context window as well
        - REJECTED 2026-11-21 21:54 `robomme-ssl-w4`: taking the last-layer hidden states + gradients per frame and passing them through an encoder to see how the different frames cluster together / if we can learn based on simple InfoNCE/SimCLR-style loss
        - 2026-11-22 13:25 `robomme-large-attr`: swap in a large teacher model that has already been trained on RoboMME and use its successful rollouts to attribute attention ~~and grad scores~~ across frames 
            - 2026-11-22 22:28 `large-attr-margin`: ablate to check rollouts on continuity metrics: attn score deficit and cos similarity between two consecutive frames in the context at one point in the rollout
                GOAL: identify if margin size has a correlation with task success / importance probability
            - 2026-11-22 22:43 `frame-importance-learnedmask`: **actually identifying which frame is important**; taking a learned mask on inputs for a particular model's rollouts to identify which frames are important, trained on the standard small Octo model
            - 2026-11-22 22:43 `frame-importance-loo-simple`: standard loo-style masking per frame; track output difference on each frame to for causality
            - 2026-11-22 22:43 `frame-importance-loo-mean`: mean-based loo-style outputs per frame; track output difference on each frame to for causality
            - 2026-11-22 22:43 `frame-importance-loo-blur`: blur-based loo-style outputs per frame; track output difference on each frame to for causality
            - 2026-11-23 04:51 `frame-importance-teacher-banzhaf`: more robust Banzhaf/random subset of counterfactuals sampling
            - 2026-11-23 11:02 `teacher-evict-top4` `teacher-evict-rand4`: an ablation to test whether the top 4 memory attention action change will actually be correlated to task success; if this works, also ablate if we can change the k of the top-k group
                RESULTS: **SUCCESSFUL!** evicting top4 memory frames noticeably causes drop in performance
    - Visually inspect (LLM as a judge) the outputs as a second-layer verification on whether the learned "important" segments are accurate
    - Run labelling pipeline for all long-context demos
    - Augment positive pairs with traditional CV (blurring, colour/saturation shift; NOTE: do NOT modify rotation or perspective especially for wrist and hand cams, as this might change the robot policy's inbuilt biases and mess with the model) + generative techniques and label as fine-tuning input for small diffusion model (more preparation can be done later in phase 2)

- 2026-11-25 10:44 `robomme-attr-rt1x-w15`: eliminate memory module-based inductive biases and weird token-mixing and sampling behaviours that likely biased the model that was caused by the MME-VLA memory modules; run attribution tests on standard windows ONLY with no additional changes
- 2026-11-25 10:44 `robomme-attr-rt1x-w15-delta`: fix to delta-based prediction to match RT-1-X 
- 2026-11-25 10:44 `robomme-attr-rt1x-w15-delta-noidle`: fix eliminating idle frames to minimise hold prediction signal
- 2026-11-25 10:44 `robomme-attr-rt1x-w15-delta-noidle-50k`: 50k on the fix training run
- 2026-11-28 11:26 `robomme-attr-rt1x-w15-delta-noidle-10k-eval`: 10k eval to check learning rate differences
- 2026-11-28 11-26 `robomme-attr-rt1x-w15-delta-noidle-10k-eval`: 10k eval to check learning rate differences
- 2026-11-28 11-26 `robomme-attr-rt1x-w15-delta-noidle-1e-4`: 20k training steps on lower lr to prevent overfitting
- 2026-11-29 `robomme-causal-frame-attr`: a causal attribution-style workflow referencing the shape-rl project; specifically, each time we try, we should select a random subset of frames. For each of those frames, we should check task success at a context point before and after that frame (we basically substitute frames for tokens)

We should run this ablation across all RoboMME tasks for all 3 models; we should, for now, do 8 rollouts per different frame arrangement per model; we can then aggregate the change in task success and average change in action magnitude as before to prove causality.
- 2026-11-29  `robomme-causal-frame-attr-smoke-octo-w4`
 `robomme-causal-frame-attr-smoke-rt1x-w15` `robomme-causal-frame-attr-octo-w4`
 `robomme-causal-frame-attr-rt1x-w15` `robomme-causal-frame-attr-mme-vla`: frame-causal attribution for all 3 models
- 2026-11-29 `robomme-causal-frame-attr-mme-vla-attnnorm` `robomme-causal-frame-attr-mme-vla-multi`: more ablations

NOTE: this will be contingent on if image similarity signals anything;
- 2026-11-22 22:23 `spr`: in accordance with the SPR paper, train an image encoder to contrastively learn and encode the potential next states, only with an adjusted loss that shapes to frame importance / permanence

- 2026-11-30 1:00 `mme-last32-cf10`: last experiment. Test the counterfactual usefulness of frames. BinFill, PickHighlight, VideoUnmask, and ButtonUnmask, every 10 frames we test that frame by masking it in a counterfactual rollout. Uses MME-VLA with rolling last 32 frames (not what it was trained on)
Preliminary result: lowkey looks like everything fails. Maybe since MME-VLA wasn't trained with this caching 
STOPPED this experiment after 1hr, everything failed. Found a bug in usage of actions using only the first generated part instead of all 16.

- 2026-11-30 1:47 `mme-framesamp-cf10-smoke`: smoke test for below
- 2026-11-30 1:59 `mme-framesamp-cf10`: same as `mme-last32-cf10` but with MME-VLA using what it was trained on, FrameSamp strategy. 

- 2026-11-30 2:00 `mme-framesamp-cf10-block5`: same as `mme-framesamp-cf10`, but with 5 frame blocks (using absolute indices) masked. Since maybe masking 1 frame isnt enough since other frames contain the same info, maybe. 

-2026-11-30 3:16 `mme-last32-cf10-bugfix`: fixed bug
-2026-11-30 3:16 `mme-last32-cf10-block5-bugfix`: fixed bug, for comparison
-2026-11-30 3:16 `mme-framesamp-cf10-bugfix`: fixed bug
-2026-11-30 3:16 `mme-framesamp-cf10-block5-bugfix`: fixed bug
-2026-11-30 08:57 `teacher-evict-sweep`: sweep


# NOTES FROM HT
**09 Nov**:
- use small Stable Diffusion model to generate counterfactuals as a generator, then have the score advantage estimator as the discriminator
- once it's trained, have the advantage estimator become the 