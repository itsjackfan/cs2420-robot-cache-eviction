# Memory-frame redundancy vs similarity (frame-importance-teacher-banzhaf)

797059 frame pairs (49817 adjacent); interaction > 0 = redundant (dropping both hurts more than each alone)

- interaction: mean 0.00001, median -0.00000; adjacent pairs mean 0.00034
- siglip: Spearman of cosine vs interaction 0.004, vs |b_i - b_j| -0.035
  - by cosine decile (median cosine: interaction, |b_i - b_j|): -0.75: 0.00003, 0.0033; -0.55: -0.00004, 0.0044; -0.42: -0.00007, 0.0045; -0.28: -0.00004, 0.0044; -0.14: 0.00001, 0.0043; 0.01: -0.00002, 0.0044; 0.18: -0.00000, 0.0046; 0.40: 0.00003, 0.0045; 0.68: 0.00020, 0.0039; 1.00: 0.00005, 0.0025
- memtok: Spearman of cosine vs interaction 0.002, vs |b_i - b_j| -0.019
  - by cosine decile (median cosine: interaction, |b_i - b_j|): -0.86: -0.00002, 0.0040; -0.72: 0.00009, 0.0041; -0.56: 0.00002, 0.0042; -0.37: -0.00000, 0.0042; -0.16: 0.00001, 0.0042; 0.07: -0.00004, 0.0042; 0.30: 0.00001, 0.0042; 0.52: -0.00004, 0.0041; 0.73: -0.00003, 0.0040; 0.92: 0.00014, 0.0036
