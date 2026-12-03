# teacher-evict: raw numbers

225 episodes logged in all three runs (13 tasks)

- no eviction: 195/225 = 0.867
- evict 4 random: 185/225 = 0.822
- evict top-4 attended: 120/225 = 0.533

Per task (no eviction / random-4 / top-4):

- VideoUnmaskSwap: 1.00 / 1.00 / 0.45
- PickXtimes: 1.00 / 0.85 / 0.35
- VideoRepick: 0.94 / 0.69 / 0.19
- PickHighlight: 0.95 / 0.90 / 0.50
- ButtonUnmaskSwap: 0.86 / 0.86 / 0.57
- BinFill: 0.90 / 0.90 / 0.65
- ButtonUnmask: 0.90 / 0.85 / 0.60
- VideoUnmask: 0.95 / 0.95 / 0.70
- StopCube: 0.70 / 0.70 / 0.45
- SwingXtimes: 1.00 / 1.00 / 0.80
- MoveCube: 1.00 / 1.00 / 0.90
- InsertPeg: 0.25 / 0.20 / 0.20
- PatternLock: 0.50 / 0.50 / 0.50

Evicted top-4 frames (33812 frames, full-memory calls):

- slot 0 (oldest sampled frame): 0.249 (uniform 1/32 = 0.031); newest 4 slots: 0.610 (uniform 0.125); slots 1-27: 0.141
- conditioning-video frames: 0.193; median age 42 steps
- share per slot: [0.249, 0.133, 0.005, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.003, 0.063, 0.225, 0.223, 0.099]
