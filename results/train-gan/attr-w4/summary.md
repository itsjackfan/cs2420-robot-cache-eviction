# robomme-attr-w4: raw numbers

## stride 1 (99118 windows x 4 slots, after dropping clipped duplicates)

Mean per slot (oldest -> current); past share = past slots / all slots:

- attn_readout: [0.125900000333786, 0.14399999380111694, 0.188400000333786, 0.5074999928474426]  past share 0.47
- attn_text: [0.15600000321865082, 0.17440000176429749, 0.20479999482631683, 0.42100000381469727]  past share 0.56
- attn_image: [0.14159999787807465, 0.16009999811649323, 0.19769999384880066, 0.46070000529289246]  past share 0.52
- grad: [0.045099999755620956, 0.03700000047683716, 0.039900001138448715, 0.10599999874830246]  past share 0.53
- score: [0.7756999731063843, 0.6568999886512756, 0.7426999807357788, 2.098599910736084]  past share 0.51

Persistence: Spearman of a frame's z-score (within task and slot) at two slots it occupies:

- attn_readout: 0-1: 0.81 (n=98728), 1-2: 0.77 (n=98868), 2-3: -0.74 (n=99008), 0-3: -0.77 (n=98368)
- attn_text: 0-1: 0.86 (n=98728), 1-2: 0.76 (n=98868), 2-3: -0.70 (n=99008), 0-3: -0.80 (n=98368)
- attn_image: 0-1: 0.86 (n=98728), 1-2: 0.78 (n=98868), 2-3: -0.72 (n=99008), 0-3: -0.79 (n=98368)
- grad: 0-1: 0.41 (n=98728), 1-2: 0.37 (n=98868), 2-3: 0.32 (n=99008), 0-3: 0.28 (n=98368)
- score: 0-1: 0.33 (n=98728), 1-2: 0.26 (n=98868), 2-3: 0.14 (n=99008), 0-3: 0.14 (n=98368)

Agreement between signals (Spearman of z-scores, past slots):

- attn_readout: attn_text 0.83, attn_image 0.83, grad 0.31, score 0.33
- attn_text: attn_image 0.96, grad 0.22, score 0.22
- attn_image: grad 0.19, score 0.19
- grad: score 0.75
- score: 

Reference alignment, past slots (AUROC of z-score; 0.5 = chance). near = within 4 frames of a subgoal boundary; video = conditioning-video frame:

- attn_readout: near 0.42 (pos 0.125), video 0.07 (pos 0.004), frames with mean z > 2: 0.000
- attn_text: near 0.44 (pos 0.125), video 0.09 (pos 0.004), frames with mean z > 2: 0.001
- attn_image: near 0.44 (pos 0.125), video 0.14 (pos 0.004), frames with mean z > 2: 0.001
- grad: near 0.44 (pos 0.125), video 0.14 (pos 0.004), frames with mean z > 2: 0.013
- score: near 0.46 (pos 0.125), video 0.13 (pos 0.004), frames with mean z > 2: 0.004

## stride 2 (49489 windows x 4 slots, after dropping clipped duplicates)

Mean per slot (oldest -> current); past share = past slots / all slots:

- attn_readout: [0.12929999828338623, 0.14249999821186066, 0.18790000677108765, 0.5066999793052673]  past share 0.48
- attn_text: [0.15700000524520874, 0.17419999837875366, 0.20489999651908875, 0.4205000102519989]  past share 0.56
- attn_image: [0.1429000049829483, 0.1598999947309494, 0.19769999384880066, 0.45980000495910645]  past share 0.52
- grad: [0.041999999433755875, 0.03269999846816063, 0.03629999980330467, 0.09059999883174896]  past share 0.55
- score: [0.7962999939918518, 0.6516000032424927, 0.748199999332428, 2.0304999351501465]  past share 0.52

Persistence: Spearman of a frame's z-score (within task and slot) at two slots it occupies:

- attn_readout: 0-1: 0.79 (n=49099), 1-2: 0.73 (n=49239), 2-3: -0.61 (n=49379), 0-3: -0.67 (n=48739)
- attn_text: 0-1: 0.83 (n=49099), 1-2: 0.73 (n=49239), 2-3: -0.61 (n=49379), 0-3: -0.67 (n=48739)
- attn_image: 0-1: 0.84 (n=49099), 1-2: 0.73 (n=49239), 2-3: -0.61 (n=49379), 0-3: -0.69 (n=48739)
- grad: 0-1: 0.36 (n=49099), 1-2: 0.34 (n=49239), 2-3: 0.28 (n=49379), 0-3: 0.19 (n=48739)
- score: 0-1: 0.31 (n=49099), 1-2: 0.25 (n=49239), 2-3: 0.12 (n=49379), 0-3: 0.11 (n=48739)

Agreement between signals (Spearman of z-scores, past slots):

- attn_readout: attn_text 0.82, attn_image 0.83, grad 0.26, score 0.32
- attn_text: attn_image 0.96, grad 0.19, score 0.21
- attn_image: grad 0.17, score 0.19
- grad: score 0.74
- score: 

Reference alignment, past slots (AUROC of z-score; 0.5 = chance). near = within 4 frames of a subgoal boundary; video = conditioning-video frame:

- attn_readout: near 0.42 (pos 0.128), video 0.07 (pos 0.007), frames with mean z > 2: 0.000
- attn_text: near 0.43 (pos 0.128), video 0.10 (pos 0.007), frames with mean z > 2: 0.001
- attn_image: near 0.44 (pos 0.128), video 0.14 (pos 0.007), frames with mean z > 2: 0.002
- grad: near 0.43 (pos 0.128), video 0.14 (pos 0.007), frames with mean z > 2: 0.013
- score: near 0.45 (pos 0.128), video 0.15 (pos 0.007), frames with mean z > 2: 0.004

## stride 4 (24667 windows x 4 slots, after dropping clipped duplicates)

Mean per slot (oldest -> current); past share = past slots / all slots:

- attn_readout: [0.13500000536441803, 0.13989999890327454, 0.1873999983072281, 0.505299985408783]  past share 0.48
- attn_text: [0.15860000252723694, 0.1736000031232834, 0.20520000159740448, 0.42010000348091125]  past share 0.56
- attn_image: [0.14499999582767487, 0.15919999778270721, 0.19779999554157257, 0.45879998803138733]  past share 0.52
- grad: [0.03530000150203705, 0.026100000366568565, 0.030300000682473183, 0.06830000132322311]  past share 0.57
- score: [0.817799985408783, 0.6452000141143799, 0.7534999847412109, 1.9113999605178833]  past share 0.54

Persistence: Spearman of a frame's z-score (within task and slot) at two slots it occupies:

- attn_readout: 0-1: 0.77 (n=24277), 1-2: 0.71 (n=24417), 2-3: -0.36 (n=24557), 0-3: -0.46 (n=23917)
- attn_text: 0-1: 0.81 (n=24277), 1-2: 0.70 (n=24417), 2-3: -0.43 (n=24557), 0-3: -0.41 (n=23917)
- attn_image: 0-1: 0.82 (n=24277), 1-2: 0.73 (n=24417), 2-3: -0.40 (n=24557), 0-3: -0.47 (n=23917)
- grad: 0-1: 0.28 (n=24277), 1-2: 0.26 (n=24417), 2-3: 0.19 (n=24557), 0-3: 0.06 (n=23917)
- score: 0-1: 0.30 (n=24277), 1-2: 0.24 (n=24417), 2-3: 0.09 (n=24557), 0-3: 0.07 (n=23917)

Agreement between signals (Spearman of z-scores, past slots):

- attn_readout: attn_text 0.80, attn_image 0.83, grad 0.24, score 0.33
- attn_text: attn_image 0.96, grad 0.18, score 0.22
- attn_image: grad 0.17, score 0.20
- grad: score 0.74
- score: 

Reference alignment, past slots (AUROC of z-score; 0.5 = chance). near = within 4 frames of a subgoal boundary; video = conditioning-video frame:

- attn_readout: near 0.46 (pos 0.126), video 0.08 (pos 0.015), frames with mean z > 2: 0.001
- attn_text: near 0.46 (pos 0.126), video 0.11 (pos 0.015), frames with mean z > 2: 0.000
- attn_image: near 0.47 (pos 0.126), video 0.14 (pos 0.015), frames with mean z > 2: 0.001
- grad: near 0.43 (pos 0.126), video 0.13 (pos 0.015), frames with mean z > 2: 0.010
- score: near 0.47 (pos 0.126), video 0.14 (pos 0.015), frames with mean z > 2: 0.005

## stride 8 (24562 windows x 4 slots, after dropping clipped duplicates)

Mean per slot (oldest -> current); past share = past slots / all slots:

- attn_readout: [0.1379999965429306, 0.13940000534057617, 0.19050000607967377, 0.5011000037193298]  past share 0.48
- attn_text: [0.1590999960899353, 0.17299999296665192, 0.20669999718666077, 0.41999998688697815]  past share 0.56
- attn_image: [0.14589999616146088, 0.15880000591278076, 0.19939999282360077, 0.4575999975204468]  past share 0.52
- grad: [0.021199999377131462, 0.015699999406933784, 0.01769999973475933, 0.03530000150203705]  past share 0.61
- score: [0.8213000297546387, 0.6478000283241272, 0.7628999948501587, 1.7510000467300415]  past share 0.56

Persistence: Spearman of a frame's z-score (within task and slot) at two slots it occupies:

- attn_readout: 0-1: 0.74 (n=23677), 1-2: 0.79 (n=23957), 2-3: 0.02 (n=24237), 0-3: 0.07 (n=22957)
- attn_text: 0-1: 0.73 (n=23677), 1-2: 0.75 (n=23957), 2-3: -0.18 (n=24237), 0-3: 0.06 (n=22957)
- attn_image: 0-1: 0.75 (n=23677), 1-2: 0.79 (n=23957), 2-3: -0.13 (n=24237), 0-3: -0.00 (n=22957)
- grad: 0-1: 0.24 (n=23677), 1-2: 0.22 (n=23957), 2-3: 0.14 (n=24237), 0-3: 0.08 (n=22957)
- score: 0-1: 0.28 (n=23677), 1-2: 0.26 (n=23957), 2-3: 0.08 (n=24237), 0-3: 0.09 (n=22957)

Agreement between signals (Spearman of z-scores, past slots):

- attn_readout: attn_text 0.79, attn_image 0.85, grad 0.23, score 0.35
- attn_text: attn_image 0.96, grad 0.16, score 0.23
- attn_image: grad 0.15, score 0.24
- grad: score 0.79
- score: 

Reference alignment, past slots (AUROC of z-score; 0.5 = chance). near = within 4 frames of a subgoal boundary; video = conditioning-video frame:

- attn_readout: near 0.53 (pos 0.126), video 0.10 (pos 0.029), frames with mean z > 2: 0.005
- attn_text: near 0.53 (pos 0.126), video 0.12 (pos 0.029), frames with mean z > 2: 0.002
- attn_image: near 0.54 (pos 0.126), video 0.14 (pos 0.029), frames with mean z > 2: 0.002
- grad: near 0.48 (pos 0.126), video 0.19 (pos 0.029), frames with mean z > 2: 0.009
- score: near 0.49 (pos 0.126), video 0.15 (pos 0.029), frames with mean z > 2: 0.006

