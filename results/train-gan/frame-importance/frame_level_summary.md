# Frame-level attribution (scores averaged over every call holding the frame)

## Banzhaf value (frame-importance-teacher-banzhaf)

317 episodes; 40786 frames with a causal score; checked calls per frame: median 1, p90 2

Spearman across frames within an episode (mean over episodes):

- frame-mean attention vs frame-mean causal score: 0.161
- same, frame 0 removed: 0.152
- frame-mean residual attention (slot-normalized) vs causal score: 0.026
- frame index (recency) vs causal score: 0.085
- frame-mean causal score: video frames -0.00007 vs execution frames 0.00070

## single-frame leave-one-out by replacement (robomme-large-attr)

317 episodes; 42350 frames with a causal score; checked calls per frame: median 1, p90 2

Spearman across frames within an episode (mean over episodes):

- frame-mean attention vs frame-mean causal score: 0.274
- same, frame 0 removed: 0.284
- frame-mean residual attention (slot-normalized) vs causal score: 0.153
- frame index (recency) vs causal score: 0.421
- frame-mean causal score: video frames 0.00051 vs execution frames 0.00180

