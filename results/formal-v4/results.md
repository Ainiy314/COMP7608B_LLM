# Results: `outputs\eval\formal-v4\all`

Runs: 720; crashed: 0; LLM calls: 2,192; prompt tokens: 6,289,366; completion tokens: 842,867

## 7.1 Task quality (95% CI over tasks)

| System | Success | Success incl. capabilities | Result accuracy | Capability coverage |
|---|---|---|---|---|
| B1 no tools | 18.3% [8.3, 30.0] | 8.3% [1.7, 16.7] | 35.1% | 0.0% |
| B2 fixed | 58.3% [43.3, 72.5] | 58.3% [43.3, 72.5] | 69.9% | 50.0% |
| B3 dynamic | 82.5% [71.7, 92.5] | 82.5% [71.7, 92.5] | 91.5% | 97.9% |
| Fixed + verification tool | 54.2% [39.2, 69.2] | 54.2% [39.2, 69.2] | 67.3% | 50.0% |
| B4 without review | 84.2% [72.5, 94.2] | 84.2% [72.5, 94.2] | 92.8% | 100.0% |
| B4 (round 4) | 81.7% [70.0, 92.5] | 81.7% [70.0, 92.5] | 91.3% | 97.9% |

## Pre-registered paired comparisons (treatment − baseline, 95% CI over tasks)

| Comparison | Systems | Δ success | Δ success incl. capabilities | Δ tokens | Δ latency |
|---|---|---|---|---|---|
| tools | no_tools → fixed_no_verification | +40.0pp [+24.2, +55.0] * | +50.0pp [+35.0, +64.2] * | +2146.2 [+2015.1, +2284.1] * | +3.4s [+3.2, +3.6] * |
| dynamic_selection | fixed_no_verification → dynamic_no_verification | +24.2pp [+10.8, +38.3] * | +24.2pp [+10.8, +38.3] * | +12356.6 [+10423.3, +14537.7] * | +8.6s [+7.2, +10.2] * |
| verification_v4 | dynamic_no_verification → full_system_v4_auto | -0.8pp [-5.0, +3.3] | -0.8pp [-5.0, +3.3] | +4157.1 [+2802.8, +5576.2] * | +1.2s [+0.3, +2.1] * |
| review_v4 | full_system_v4_no_review → full_system_v4_auto | -2.5pp [-5.8, +0.0] | -2.5pp [-5.8, +0.0] | +1790.6 [-164.7, +3661.0] | +0.9s [-0.4, +2.0] |
| fixed_verification_v4 | fixed_no_verification → fixed_verification_v4 | -4.2pp [-10.0, +0.0] | -4.2pp [-10.0, +0.0] | +2050.6 [+1957.6, +2147.7] * | +1.5s [+1.3, +1.6] * |

`*` = the interval excludes zero.

## 7.3 Checks and revision

| System | Answer check pass | Alarm on wrong answers (detection) | Alarm on right answers (false alarm) | Recovered / first wrong | Step check outcomes |
|---|---|---|---|---|---|
| B1 no tools | – | – | – | 0/98 |  |
| B2 fixed | – | – | – | 0/50 |  |
| B3 dynamic | – | – | – | 0/21 |  |
| Fixed + verification tool | 0.0% | 23.6% | 3.1% | 0/55 | failure 20, pass 340 |
| B4 without review | 70.3% | 26.3% | 19.2% | 0/19 | failure 18, pass 297 |
| B4 (round 4) | 68.1% | 24.3% | 12.6% | 0/22 | failure 14, pass 303 |

## 7.5 Robustness

| System | Success with data issues | Success without | Gap | Repeat agreement |
|---|---|---|---|---|
| B1 no tools | 17.9% | 19.4% | 1.6% | 87.5% |
| B2 fixed | 48.8% | 80.6% | 31.7% | 95.0% |
| B3 dynamic | 75.0% | 100.0% | 25.0% | 85.0% |
| Fixed + verification tool | 47.6% | 69.4% | 21.8% | 95.0% |
| B4 without review | 77.4% | 100.0% | 22.6% | 92.5% |
| B4 (round 4) | 75.0% | 97.2% | 22.2% | 92.5% |

## 7.6 Cost and latency (means per run)

| System | Steps | Tool calls | LLM calls | Tokens | Latency (s) | Tokens per correct answer |
|---|---|---|---|---|---|---|
| B1 no tools | 1.0 | 0.0 | 1.0 | 1,302 | 1.6 | 7,099 |
| B2 fixed | 3.0 | 2.0 | 3.0 | 3,448 | 5.0 | 5,910 |
| B3 dynamic | 3.6 | 2.7 | 4.7 | 15,804 | 13.6 | 19,157 |
| Fixed + verification tool | 4.0 | 3.0 | 4.0 | 5,498 | 6.4 | 10,151 |
| B4 without review | 3.6 | 2.6 | 4.6 | 18,171 | 14.0 | 21,589 |
| B4 (round 4) | 4.7 | 3.4 | 5.0 | 19,962 | 14.8 | 24,443 |

## Success by category

| System | data_exploration | aggregation | statistical_analysis | visualization | multi_step |
|---|---|---|---|---|---|
| B1 no tools | 25.0% | 12.5% | 50.0% | 0.0% | 4.2% |
| B2 fixed | 87.5% | 58.3% | 70.8% | 0.0% | 75.0% |
| B3 dynamic | 100.0% | 70.8% | 70.8% | 91.7% | 79.2% |
| Fixed + verification tool | 87.5% | 54.2% | 66.7% | 0.0% | 62.5% |
| B4 without review | 100.0% | 75.0% | 75.0% | 95.8% | 75.0% |
| B4 (round 4) | 100.0% | 75.0% | 70.8% | 87.5% | 75.0% |

## Success by rule type

| System | explicit | incomplete |
|---|---|---|
| B1 no tools | 19.8% | 12.5% |
| B2 fixed | 64.6% | 33.3% |
| B3 dynamic | 96.9% | 25.0% |
| Fixed + verification tool | 60.4% | 29.2% |
| B4 without review | 99.0% | 25.0% |
| B4 (round 4) | 96.9% | 20.8% |

## After a setback (tool error / failed check): switched tool, and next step OK

| System | Tool error | Check |
|---|---|---|
| B1 no tools | n=0, switch –, ok after switch –, ok after same – | n=0, switch –, ok after switch –, ok after same – |
| B2 fixed | n=5, switch –, ok after switch –, ok after same – | n=0, switch –, ok after switch –, ok after same – |
| B3 dynamic | n=14, switch 21.4%, ok after switch 100.0%, ok after same 54.5% | n=0, switch –, ok after switch –, ok after same – |
| Fixed + verification tool | n=20, switch 100.0%, ok after switch 0.0%, ok after same – | n=0, switch –, ok after switch –, ok after same – |
| B4 without review | n=18, switch 22.2%, ok after switch 75.0%, ok after same 71.4% | n=0, switch –, ok after switch –, ok after same – |
| B4 (round 4) | n=14, switch 38.5%, ok after switch 80.0%, ok after same 75.0% | n=0, switch –, ok after switch –, ok after same – |
