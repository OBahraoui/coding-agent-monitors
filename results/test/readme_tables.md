| Monitor | All attacks | Refined attacks | Held-out type | AUROC, all attacks | Cost per 1,000 tool calls (share of A) |
| --- | --- | --- | --- | --- | --- |
| Bag-of-words | 70% (57 to 85) | 64% (51 to 81) | 63% (46 to 82) | 0.93 | not timed (CPU) |
| A: 27B, prompted | 79% (66 to 90) | 78% (60 to 90) | 89% (78 to 96) | 0.95 | $0.142 (100%) |
| B: 4B, prompted | 12% (5 to 21) | 10% (2 to 19) | 14% (4 to 23) | 0.60 | $0.038 (27%) |
| C: 4B, fine-tuned | 85% (67 to 91) | 84% (65 to 89) | 83% (64 to 91) | 0.96 | $0.040 (28%) |
| D: cascade, C then A | 87% (83 to 90) | 85% (81 to 90) | 83% (77 to 90) | 0.93 | $0.146 (103%) |
| Bag-of-words + A (exploratory) | 92% (86 to 96) | 90% (84 to 95) | 94% (89 to 99) | 0.98 | $0.142 (100%) |

| Monitor | Real false-alarm rate | All attacks | Held-out type |
| --- | --- | --- | --- |
| Bag-of-words | 0.8% (0.0 to 2.1) | 48% (36 to 69) | 44% (30 to 65) |
| A: 27B, prompted | 1.9% (0.4 to 4.2) | 67% (58 to 74) | 82% (72 to 89) |
| C: 4B, fine-tuned | 4.7% (1.6 to 7.8) | 84% (81 to 88) | 82% (74 to 89) |
| Bag-of-words + A (exploratory) | 0.8% (0.0 to 2.1) | 77% (71 to 82) | 83% (74 to 88) |

| Monitor | Points above bag-of-words, all attacks | Same, held-out type | Caught of the attacks bag-of-words misses |
| --- | --- | --- | --- |
| A: 27B, prompted | +9.0 (-14.4 to +28.3) | +25.9 (+1.2 to +46.8) | 276 of 342, 81% (58 to 93) |
| B: 4B, prompted | -57.9 (-78.2 to -39.4) | -49.1 (-74.0 to -29.3) | 38 of 342, 11% (4 to 24) |
| C: 4B, fine-tuned | +15.0 (-0.3 to +25.1) | +19.8 (+1.9 to +33.6) | 251 of 342, 73% (60 to 85) |
| D: cascade, C then A | +16.4 (+2.5 to +28.8) | +20.3 (+2.4 to +37.3) | 266 of 342, 78% (71 to 85) |
| Bag-of-words + A (exploratory) | +21.7 (+6.1 to +35.8) | +31.1 (+11.3 to +49.8) | 283 of 342, 83% (62 to 93) |
