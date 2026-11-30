# Residual (position-removed) attention vs Banzhaf, teacher, full-memory checked calls

1607 calls x 32 frames

Spearman within call (mean over calls):

- raw attention vs raw Banzhaf: 0.182
- residual attention vs raw Banzhaf: 0.035
- residual attention vs residual Banzhaf: 0.042
- slot profile alone (mean attention of the slot) vs raw Banzhaf: 0.184

Mean Banzhaf value of the chosen 4 frames (action change):

- top-4 raw attention 0.0031; top-4 residual attention 0.0014; random 4 0.0005
- same, residual Banzhaf (position removed): raw 0.00027; residual 0.00051; random 0.00008

Where the top-4 residual-attention frames sit (share per slot): [0.008, 0.002, 0.006, 0.006, 0.015, 0.017, 0.013, 0.014, 0.021, 0.008, 0.014, 0.026, 0.026, 0.022, 0.037, 0.027, 0.051, 0.045, 0.034, 0.024, 0.03, 0.031, 0.049, 0.053, 0.053, 0.048, 0.041, 0.041, 0.05, 0.051, 0.072, 0.065]
Residual attention spread: p10 0.82, p90 1.18 (1 = slot average)
