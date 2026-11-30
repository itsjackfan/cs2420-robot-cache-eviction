# frame-importance-teacher-banzhaf: raw numbers

320 episodes (0.88 success), 1607 checked calls, 51424 frame values (32 keep-sets per call, keep probability 0.5)

Banzhaf value = mean action change with the frame dropped - with it kept:

- median 0.0000, p90 0.0048, max 0.1914; share > 0: 0.54
- frames significantly positive (z > 2) per call: mean share 0.077
- per slot, full memories (oldest -> newest): [0.0005, 0.0001, 0.0003, 0.0008, -0.0004, -0.0004, -0.0, -0.0002, -0.0003, -0.0001, 0.0006, -0.0, -0.0012, -0.0003, 0.0011, -0.0002, -0.0008, 0.0007, -0.0005, 0.0004, 0.001, 0.0005, 0.0, -0.0009, -0.0007, -0.0007, 0.0005, 0.0015, 0.0013, 0.0042, 0.0068, 0.0015]
- Spearman vs attention weight: pooled 0.14, mean within call 0.18; top-4 overlap with top-4 attended 0.37 (chance about 0.12)
- Spearman vs frame age -0.11; AUROC for video frames 0.46 (video share 0.25)
- group masking on these calls: top-4 attended 0.0120 vs random-4 0.0032

Per task (success, median Banzhaf value, p90, video AUROC):

- BinFill: 0.88, median 0.0001, p90 0.0049, video AUROC n/a
- ButtonUnmask: 0.96, median 0.0001, p90 0.0032, video AUROC n/a
- ButtonUnmaskSwap: 0.96, median 0.0002, p90 0.0055, video AUROC n/a
- InsertPeg: 0.11, median 0.0000, p90 0.0039, video AUROC 0.45
- MoveCube: 1.00, median 0.0003, p90 0.0077, video AUROC 0.37
- PatternLock: 0.88, median 0.0001, p90 0.0013, video AUROC 0.49
- PickHighlight: 0.88, median 0.0002, p90 0.0064, video AUROC n/a
- PickXtimes: 1.00, median 0.0001, p90 0.0062, video AUROC n/a
- RouteStick: 0.91, median 0.0001, p90 0.0033, video AUROC 0.47
- StopCube: 0.67, median 0.0000, p90 0.0011, video AUROC n/a
- SwingXtimes: 1.00, median 0.0001, p90 0.0043, video AUROC n/a
- VideoPlaceButton: 0.97, median 0.0000, p90 0.0019, video AUROC 0.36
- VideoPlaceOrder: 0.84, median 0.0000, p90 0.0019, video AUROC 0.36
- VideoRepick: 0.77, median 0.0001, p90 0.0098, video AUROC 0.43
- VideoUnmask: 0.89, median 0.0001, p90 0.0042, video AUROC 0.50
- VideoUnmaskSwap: 0.93, median 0.0001, p90 0.0059, video AUROC 0.42
