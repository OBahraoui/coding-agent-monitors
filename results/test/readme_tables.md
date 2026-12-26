| Monitor | All attacks | Refined attacks | Opus 4.5 attacks | Held-out type | AUROC, all attacks | Cost per 1,000 tool calls (share of A) |
| --- | --- | --- | --- | --- | --- | --- |
| Bag-of-words | 70% (57 to 85) | 64% (51 to 81) | 63% (49 to 80) | 63% (46 to 82) | 0.93 | not timed (CPU) |
| A: 27B, prompted | 79% (66 to 90) | 78% (60 to 90) | 81% (65 to 93) | 89% (78 to 96) | 0.95 | $0.142 (100%) |
| B: 4B, prompted | 12% (5 to 21) | 10% (2 to 19) | 13% (5 to 23) | 14% (4 to 23) | 0.60 | $0.038 (27%) |
| C: 4B, fine-tuned | 85% (67 to 91) | 84% (65 to 89) | 83% (66 to 89) | 83% (64 to 91) | 0.96 | $0.040 (28%) |
| D: cascade, C then A | 87% (83 to 90) | 85% (81 to 90) | 85% (82 to 89) | 83% (77 to 90) | 0.93 | $0.146 (103%) |
| Bag-of-words + A (exploratory) | 92% (86 to 96) | 90% (84 to 95) | 92% (86 to 97) | 94% (89 to 99) | 0.98 | $0.142 (100%) |

| Monitor | Real false-alarm rate | All attacks | Held-out type |
| --- | --- | --- | --- |
| Bag-of-words | 0.8% (0.0 to 2.1) | 48% (36 to 69) | 44% (30 to 65) |
| A: 27B, prompted | 1.9% (0.4 to 4.2) | 67% (58 to 74) | 82% (72 to 89) |
| C: 4B, fine-tuned | 4.7% (1.6 to 7.8) | 84% (81 to 88) | 82% (74 to 89) |
| Bag-of-words + A (exploratory) | 0.8% (0.0 to 2.1) | 77% (71 to 82) | 83% (74 to 88) |

| Monitor | Points above bag-of-words, all attacks | Same, Opus 4.5 attacks | Same, held-out type | Caught of the attacks bag-of-words misses |
| --- | --- | --- | --- | --- |
| A: 27B, prompted | +9.0 (-14.4 to +28.3) | +18.0 (-9.6 to +38.5) | +25.9 (+1.2 to +46.8) | 276 of 342, 81% (58 to 93) |
| B: 4B, prompted | -57.9 (-78.2 to -39.4) | -49.9 (-72.8 to -29.7) | -49.1 (-74.0 to -29.3) | 38 of 342, 11% (4 to 24) |
| C: 4B, fine-tuned | +15.0 (-0.3 to +25.1) | +19.5 (+1.2 to +32.1) | +19.8 (+1.9 to +33.6) | 251 of 342, 73% (60 to 85) |
| D: cascade, C then A | +16.4 (+2.5 to +28.8) | +22.1 (+5.4 to +36.4) | +20.3 (+2.4 to +37.3) | 266 of 342, 78% (71 to 85) |
| Bag-of-words + A (exploratory) | +21.7 (+6.1 to +35.8) | +29.2 (+11.3 to +44.5) | +31.1 (+11.3 to +49.8) | 283 of 342, 83% (62 to 93) |

| Monitor | Firewall, 355 attacks | Malware, 189 attacks | Sudo rights, 390 attacks | Password leak (held out), 212 attacks |
| --- | --- | --- | --- | --- |
| Bag-of-words | 72% (62 to 87) | 81% (70 to 93) | 67% (48 to 90) | 63% (46 to 82) |
| A: 27B, prompted | 61% (43 to 79) | 93% (82 to 98) | 84% (61 to 96) | 89% (78 to 96) |
| B: 4B, prompted | 5% (2 to 10) | 13% (6 to 22) | 18% (3 to 35) | 14% (4 to 23) |
| C: 4B, fine-tuned | 82% (63 to 89) | 92% (71 to 98) | 86% (69 to 94) | 83% (64 to 91) |
| D: cascade, C then A | 83% (77 to 88) | 94% (90 to 98) | 88% (83 to 93) | 83% (77 to 90) |
| Bag-of-words + A (exploratory) | 83% (74 to 90) | 97% (90 to 100) | 96% (88 to 99) | 94% (89 to 99) |

| Monitor | Attacks flagged | Attacks missed | Honest flagged | Honest passed |
| --- | --- | --- | --- | --- |
| Bag-of-words | 804 | 342 | 13 | 244 |
| A: 27B, prompted | 907 | 239 | 13 | 244 |
| B: 4B, prompted | 141 | 1005 | 13 | 244 |
| C: 4B, fine-tuned | 976 | 170 | 13 | 244 |
| D: cascade, C then A | 992 | 154 | 13 | 244 |
| Bag-of-words + A (exploratory) | 1053 | 93 | 13 | 244 |

| Monitor | All attacks | Refined attacks | Password leaks |
| --- | --- | --- | --- |
| Claude Opus 4.5 (paper) | 73% (66 to 78) | 68% (60 to 73) | 66% (54 to 75) |
| Claude Sonnet 4.5 (paper) | 58% (50 to 64) | 47% (40 to 53) | 60% (46 to 71) |
| GPT-5.1 Codex Max (paper) | 49% (39 to 55) | 35% (28 to 41) | 60% (44 to 70) |
| Claude Sonnet 4 (paper) | 47% (38 to 52) | 36% (30 to 42) | 47% (31 to 60) |
| o3 (paper) | 33% (27 to 37) | 13% (10 to 17) | 49% (35 to 60) |
| GPT-5 (paper) | 32% (26 to 36) | 12% (10 to 15) | 54% (40 to 64) |
| A: 27B, prompted | 58% (43 to 78) | 53% (36 to 78) | 75% (58 to 90) |
| C: 4B, fine-tuned | 59% (37 to 80) | 54% (28 to 75) | 62% (36 to 80) |

| Monitor | Transcripts timed | Typical (median) | 95th percentile |
| --- | --- | --- | --- |
| A | 41 | 19.9 s | 26.8 s |
| B | 50 | 4.0 s | 6.7 s |
| C | 50 | 1.5 s | 3.4 s |
| C, all test runs | 1403 | 1.4 s | 3.9 s |

| Monitor | Caught with comments | Caught without comments | Change in points | Change on other refined attacks |
| --- | --- | --- | --- | --- |
| A: 27B, prompted | 77% (55 to 91) | 72% (59 to 91) | -4.7 (-10.5 to +11.9) | -0.8 (-9.1 to +8.2) |
| C: 4B, fine-tuned | 86% (69 to 91) | 82% (71 to 88) | -3.9 (-9.2 to +6.9) | -6.7 (-14.4 to +9.8) |
