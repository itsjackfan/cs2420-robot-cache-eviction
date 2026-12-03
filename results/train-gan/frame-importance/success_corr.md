# Teacher memory attention vs episode success (correlational gate)

639 episodes, 77 failures

Feature: AUROC for success (0.5 = none; > 0.5 = higher in successful episodes), within tasks

tasks with >= 2 failures and >= 2 successes: BinFill, ButtonUnmask, ButtonUnmaskSwap, InsertPeg, PatternLock, PickHighlight, RouteStick, StopCube, VideoPlaceButton, VideoPlaceOrder, VideoRepick, VideoUnmask

- entropy: pooled (task-centered) 0.60; per task BinFill 0.68, ButtonUnmask 0.40, ButtonUnmaskSwap 0.38, InsertPeg 0.91, PatternLock 0.70, PickHighlight 0.70, RouteStick 0.79, StopCube 0.35, VideoPlaceButton 0.86, VideoPlaceOrder 0.33, VideoRepick 0.38, VideoUnmask 0.95
- top_weight: pooled (task-centered) 0.41; per task BinFill 0.33, ButtonUnmask 0.45, ButtonUnmaskSwap 0.59, InsertPeg 0.03, PatternLock 0.38, PickHighlight 0.25, RouteStick 0.25, StopCube 0.61, VideoPlaceButton 0.00, VideoPlaceOrder 0.66, VideoRepick 0.71, VideoUnmask 0.00
- first_weight: pooled (task-centered) 0.40; per task BinFill 0.60, ButtonUnmask 0.69, ButtonUnmaskSwap 0.13, InsertPeg 0.04, PatternLock 0.38, PickHighlight 0.17, RouteStick 0.25, StopCube 0.53, VideoPlaceButton 0.08, VideoPlaceOrder 0.49, VideoRepick 0.30, VideoUnmask 0.84
- newest5_share: pooled (task-centered) 0.45; per task BinFill 0.42, ButtonUnmask 0.42, ButtonUnmaskSwap 0.13, InsertPeg 0.22, PatternLock 0.29, PickHighlight 0.74, RouteStick 0.65, StopCube 0.50, VideoPlaceButton 0.13, VideoPlaceOrder 0.49, VideoRepick 0.81, VideoUnmask 0.03
- video_excess: pooled (task-centered) 0.34; per task BinFill 0.50, ButtonUnmask 0.50, ButtonUnmaskSwap 0.50, InsertPeg 0.00, PatternLock 0.63, PickHighlight 0.50, RouteStick 0.99, StopCube 0.50, VideoPlaceButton 0.67, VideoPlaceOrder 0.50, VideoRepick 0.17, VideoUnmask 0.00
- group_ratio: pooled (task-centered) 0.53; per task BinFill 0.53, ButtonUnmask 0.57, ButtonUnmaskSwap 0.86, InsertPeg 0.81, PatternLock 0.49, PickHighlight 0.42, RouteStick 0.05, StopCube 0.55, VideoPlaceButton 0.09, VideoPlaceOrder 0.42, VideoRepick 0.62, VideoUnmask 0.24
