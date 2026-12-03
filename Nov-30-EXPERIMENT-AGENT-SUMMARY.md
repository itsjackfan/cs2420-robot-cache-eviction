<!-- I had claude give a summary of the four experiments. -->

# MME-VLA counterfactual frame masking (cf10, bugfix reruns)

Branch: `train-gan`. Code: `src/mme_causal.py`, `src/mme_window.py`, `src/mme_framesamp.py`,
`scripts/tmp_train-gan/teacher/`. Model: MME-VLA `perceptual-framesamp-modul/79999`.
Tasks: BinFill, PickHighlight, VideoUnmask, ButtonUnmask (RoboMME test split, 1 episode each, max 1300 steps).

## Shared protocol
1. **Base rollout**: run the policy once; each prediction returns an action chunk and the first 16 actions are
   executed (the bugfix; previously only 1 of 16 was executed).
2. **Candidate frames**: absolute observation frames k = 0, 10, 20, ... (every 10).
3. **Paired branch** per candidate, starting at a prediction boundary where the frame(s) are historical and in memory:
   - replay the base actions up to the branch step (observations are checked against the base by hash);
   - **control**: continue to episode end with no masking;
   - **masked**: continue to episode end with the memory tokens of the selected frame(s) masked out
     (`static_mask` set to False) whenever they appear in memory.
   - Both arms share the same sampling seeds, so they differ only by the mask.
4. **Recorded per branch**: control/masked success, `success_delta`, actions, `masked_calls`, timing.

## The four runs

| Run | Memory | Masked span |
| --- | --- | --- |
| `mme-last32-cf10-bugfix` | rolling last 32 frames (not the model's training memory) | 1 frame: k |
| `mme-last32-cf10-block5-bugfix` | rolling last 32 frames | 5 frames: k..k+4 |
| `mme-framesamp-cf10-bugfix` | FrameSamp: 32 frames sampled uniformly over [0, current] (training memory) | 1 frame: k |
| `mme-framesamp-cf10-block5-bugfix` | FrameSamp | 5 frames: k..k+4 |

### Selection details
- **last32**: k is tested at the first prediction boundary where k is in the past and in the 32-frame window
  (for block5: where k+4 is already in the past). Nearly every multiple of 10 qualifies.
- **FrameSamp**: k is tested only if, at a prediction boundary, an exact sampled index falls in k..k+block-1.
  The uniform grid skips most multiples of 10, so far fewer frames are tested, and which ones depends on the
  sampling grid.
- **block5**: frames k..k+4 are masked by absolute index; under FrameSamp, often only 1–2 of them are in memory
  at once.

## Hypothesis
<!-- yours -->

## Results
<!-- yours: per-run control->masked tallies, success_delta, action divergence -->

## Caveats
- 1 episode per task; failed base episodes run to 1300 steps and dominate the last32 branch counts.
- last32 and FrameSamp test different sets of frames, so they aren't directly comparable without filtering.
- Pre-fix runs (`mme-last32-cf10`, `mme-framesamp-cf10`, `mme-framesamp-cf10-block5`) executed 1 of 16 actions
  per prediction; their results are invalid.