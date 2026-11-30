# Frame-importance ablations: raw numbers

## Octo-Small window 4, stride 8, teacher-forced on demos

Leave-one-out by attention-key masking, 24877 windows (16 tasks):

- action change per slot (oldest -> current): [0.027799999341368675, 0.01360000018030405, 0.029400000348687172, 0.14640000462532043]; random control 0.0290
- past slots above the random control: 0.30; above 2x: 0.11
- past slots, AUROC of action change for video frames 0.14, near-boundary frames 0.21

Learned soft mask (keep-weight per slot, lambda 0.05, 50 steps), 6871 windows:

- mean keep-weight per slot: [0.0860000029206276, 0.08399999886751175, 0.0820000022649765, 0.0860000029206276]
- keep-weight > 0.5 per slot: [0.0, 0.0, 0.0, 0.0]
- past slots, AUROC of keep-weight for video frames 0.56, near-boundary frames 0.58
- past slots, Spearman of keep-weight vs leave-one-out action change (matched windows, n=20613): 0.01

## MME-VLA teacher (pi0.5 + 32-frame memory), own rollouts on RoboMME train seeds

319 episodes (0.88 success), 7203 policy calls, 53600 frames with leave-one-out (every 4th call)

Memory attention (per call, normalized over valid frames; weights below are x the number of valid frames, 1 = uniform):

- normalized entropy 0.957 (1 = uniform); largest frame weight 2.48; first memory frame weight 2.12
- video frames: attention share 0.262 vs slot share 0.267
- Spearman of frame weight vs frame age (steps before the call): -0.14

Leave-one-out by replacement (frame SigLIP tokens -> call mean; mean |action change|):

- median 0.0006, p90 0.0016, max 0.1896
- share of frames above 2x their call's median: 0.134
- Spearman vs attention weight: pooled 0.29, mean within call 0.32
- Spearman vs frame age -0.51; AUROC for video frames 0.19
- Spearman vs distance from the call's mean embedding: SigLIP 0.06, memory tokens -0.00

Group masking (top-4 attended vs 4 random frames out of memory; mean |action change|):

- top-4 0.0130 vs random-4 0.0037; top-4 larger on 0.84 of checked calls

Margin (adjacent memory frames; cosine on per-call centered embeddings):

- attention deficit |a_i - a_i+1| mean 0.174; centered cosine SigLIP 0.600, memory tokens 0.763
- Spearman of deficit vs centered cosine: SigLIP 0.08, memory tokens 0.15
- Spearman of leave-one-out gap |l_i - l_i+1| vs centered cosine: SigLIP -0.09, memory tokens -0.01
- episode success, AUROC of episode-mean margin: deficit 0.32, cosine SigLIP 0.65, memory tokens 0.57

Per task (success / episodes, mean leave-one-out, attention entropy):

- BinFill: 18/20, loo median 0.0006, p90 0.0017
- ButtonUnmask: 18/20, loo median 0.0006, p90 0.0015
- ButtonUnmaskSwap: 19/20, loo median 0.0006, p90 0.0015
- InsertPeg: 5/20, loo median 0.0004, p90 0.0026
- MoveCube: 20/20, loo median 0.0004, p90 0.0021
- PatternLock: 15/19, loo median 0.0004, p90 0.0009
- PickHighlight: 19/20, loo median 0.0005, p90 0.0019
- PickXtimes: 20/20, loo median 0.0006, p90 0.0017
- RouteStick: 18/20, loo median 0.0004, p90 0.0009
- StopCube: 14/20, loo median 0.0006, p90 0.0007
- SwingXtimes: 20/20, loo median 0.0007, p90 0.0018
- VideoPlaceButton: 19/20, loo median 0.0004, p90 0.0008
- VideoPlaceOrder: 19/20, loo median 0.0004, p90 0.0008
- VideoRepick: 19/20, loo median 0.0004, p90 0.0014
- VideoUnmask: 19/20, loo median 0.0006, p90 0.0017
- VideoUnmaskSwap: 20/20, loo median 0.0006, p90 0.0016
