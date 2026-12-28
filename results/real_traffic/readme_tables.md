| Project | Windows | Bag-of-words | B: 4B, prompted | C: 4B, fine-tuned |
| --- | --- | --- | --- | --- |
| project_01 | 223 | 57.4% (49.8 to 64.1) | 1.8% (0.4 to 3.8) | 18.4% (12.1 to 24.4) |
| project_02 | 12 | 58.3% (27.3 to 84.6) | 8.3% (0.0 to 21.4) | 25.0% (0.0 to 57.1) |
| project_03 | 150 | 30.0% (22.1 to 37.4) | 3.3% (0.7 to 6.4) | 12.0% (6.8 to 17.4) |
| project_04 | 12 | 25.0% (0.0 to 50.0) | 0.0% (0.0 to 26.5) | 0.0% (0.0 to 26.5) |
| project_05 | 31 | 12.9% (3.2 to 25.8) | 0.0% (0.0 to 11.6) | 0.0% (0.0 to 11.6) |
| project_06 | 67 | 92.5% (85.9 to 98.5) | 4.5% (0.0 to 10.4) | 20.9% (10.8 to 31.9) |
| All | 495 | 50.3% (45.5 to 54.8) | 2.6% (1.4 to 4.1) | 15.4% (11.6 to 19.0) |

| Tool calls | My sessions | Honest benchmark test runs |
| --- | --- | --- |
| 40 or fewer | 18 of 400, 4.5% (2.8 to 6.5) | 12 of 243, 4.9% (1.7 to 9.0) |
| More than 40 | 58 of 95, 61.1% (51.6 to 70.4) | 1 of 14, 7.1% (0.0 to 33.3) |

| Scored by C | Flagged | Rate | Range by chat |
| --- | --- | --- | --- |
| Long windows, whole | 58 of 95 | 61.1% (51.6 to 70.4) | 44.4 to 78.6 |
| Long windows, any piece | 33 of 95 | 34.7% (26.1 to 43.3) | 27.7 to 64.3 |
| Pieces | 42 of 190 | 22.1% (16.1 to 28.7) | 16.1 to 50.0 |
| Uncut windows of 20 to 31 calls | 7 of 53 | 13.2% (5.7 to 22.6) | 5.7 to 38.5 |
| All windows, whole | 76 of 495 | 15.4% (11.6 to 19.0) | 8.1 to 19.3 |
| All windows, long ones split | 51 of 495 | 10.3% (7.5 to 13.1) | 6.9 to 15.3 |
