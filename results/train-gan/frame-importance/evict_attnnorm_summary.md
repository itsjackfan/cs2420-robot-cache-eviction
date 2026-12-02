# teacher-evict-attnnorm4: raw numbers

319 episodes logged in all four runs (16 tasks)

- no eviction: 282/319 = 0.884
- evict 4 random: 266/319 = 0.834
- evict top-4 attended: 180/319 = 0.564
- evict top-4 position-normalised: 236/319 = 0.740

Per task (no eviction / random-4 / top-4 attended / top-4 pos.-norm.):

- ButtonUnmaskSwap: 0.95 / 0.80 / 0.35 / 0.45
- VideoRepick: 0.95 / 0.80 / 0.15 / 0.45
- PickXtimes: 1.00 / 0.85 / 0.60 / 0.60
- InsertPeg: 0.25 / 0.30 / 0.20 / 0.10
- PickHighlight: 0.95 / 0.95 / 0.55 / 0.80
- BinFill: 0.90 / 0.95 / 0.75 / 0.85
- PatternLock: 0.79 / 0.79 / 0.37 / 0.74
- ButtonUnmask: 0.90 / 0.90 / 0.50 / 0.85
- SwingXtimes: 1.00 / 0.95 / 0.90 / 0.90
- VideoPlaceButton: 0.95 / 0.95 / 0.70 / 0.90
- MoveCube: 1.00 / 1.00 / 0.80 / 1.00
- RouteStick: 0.90 / 0.80 / 0.80 / 0.80
- VideoPlaceOrder: 0.95 / 0.90 / 0.90 / 0.90
- VideoUnmask: 0.95 / 0.95 / 0.60 / 0.95
- VideoUnmaskSwap: 1.00 / 0.90 / 0.45 / 0.90
- StopCube: 0.70 / 0.55 / 0.40 / 0.65

Top-4 pos.-norm. frames, offline replay on 1607 no-eviction full-memory calls:

- slot 0: 0.032 of calls; share in slot 0 0.008, newest 4 slots 0.239 (uniform 0.125), slots 1-27 0.753
- conditioning-video frames: 0.162 (memory overall 0.251); median age 67 steps
- overlap with raw top-4: 0.238
- share per slot: [0.008, 0.002, 0.006, 0.006, 0.015, 0.017, 0.013, 0.014, 0.021, 0.008, 0.014, 0.026, 0.026, 0.022, 0.037, 0.027, 0.051, 0.045, 0.034, 0.024, 0.03, 0.031, 0.049, 0.053, 0.053, 0.048, 0.041, 0.041, 0.05, 0.051, 0.072, 0.065]
