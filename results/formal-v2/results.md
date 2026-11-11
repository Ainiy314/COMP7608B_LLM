# Results: `outputs\eval\formal-v2\all`

Runs: 720; crashed: 1; LLM calls: 2,835; prompt tokens: 7,490,354; completion tokens: 1,003,046

## 7.1 Task quality (95% CI over tasks)

| System | Success | Success incl. capabilities | Result accuracy | Capability coverage |
|---|---|---|---|---|
| B1 no tools | 18.3% [8.3, 30.0] | 8.3% [1.7, 16.7] | 35.1% | 0.0% |
| B2 fixed | 58.3% [43.3, 72.5] | 58.3% [43.3, 72.5] | 69.9% | 50.0% |
| Fixed + checks | 57.5% [42.5, 71.7] | 56.7% [41.7, 70.8] | 70.0% | 47.9% |
| B3 dynamic | 82.5% [70.8, 92.5] | 82.5% [70.8, 92.5] | 91.7% | 100.0% |
| Dynamic + checks, no revision | 82.5% [70.8, 93.3] | 82.5% [70.8, 93.3] | 91.9% | 100.0% |
| B4 full system | 80.8% [68.3, 91.7] | 80.8% [68.3, 91.7] | 90.9% | 97.9% |

## Pre-registered paired comparisons (treatment − baseline, 95% CI over tasks)

| Comparison | Systems | Δ success | Δ success incl. capabilities | Δ tokens | Δ latency |
|---|---|---|---|---|---|
| tools | no_tools → fixed_no_verification | +40.0pp [+24.2, +55.0] * | +50.0pp [+35.0, +64.2] * | +2146.2 [+2015.1, +2284.1] * | +3.4s [+3.2, +3.6] * |
| dynamic_selection | fixed_no_verification → dynamic_no_verification | +24.2pp [+10.0, +38.3] * | +24.2pp [+10.0, +38.3] * | +16842.2 [+14533.5, +19450.5] * | +11.4s [+9.5, +13.5] * |
| checks | dynamic_no_verification → dynamic_verification_no_revision | +0.0pp [-2.5, +2.5] | +0.0pp [-2.5, +2.5] | +454.5 [-880.5, +1867.5] | -0.2s [-1.3, +0.9] |
| revision | dynamic_verification_no_revision → full_system | -1.7pp [-5.0, +1.7] | -1.7pp [-5.0, +1.7] | +756.9 [-446.6, +1963.7] | +0.3s [-0.5, +1.0] |
| whole_system | dynamic_no_verification → full_system | -1.7pp [-5.8, +1.7] | -1.7pp [-5.8, +1.7] | +1211.5 [-175.1, +2627.6] | +0.1s [-1.0, +1.1] |

`*` = the interval excludes zero.

## 7.3 Checks and revision

| System | Answer check pass | Alarm on wrong answers (detection) | Alarm on right answers (false alarm) | Recovered / first wrong | Step check outcomes |
|---|---|---|---|---|---|
| B1 no tools | – | – | – | 0/98 |  |
| B2 fixed | – | – | – | 0/50 |  |
| Fixed + checks | 0.0% | 30.0% | 2.9% | 0/50 | failure 7, unstable 8, pass_disclosed 1, pass 222 |
| B3 dynamic | – | – | – | 0/21 |  |
| Dynamic + checks, no revision | 62.7% | 28.6% | 23.7% | 0/21 | failure 39, unstable 19, unable_to_check 14, pass_disclosed 12, pass 337 |
| B4 full system | 79.1% | 25.9% | 16.8% | 0/23 | failure 31, unstable 17, unable_to_check 12, pass_disclosed 9, pass 352 |

## 7.5 Robustness

| System | Success with data issues | Success without | Gap | Repeat agreement |
|---|---|---|---|---|
| B1 no tools | 17.9% | 19.4% | 1.6% | 87.5% |
| B2 fixed | 48.8% | 80.6% | 31.7% | 95.0% |
| Fixed + checks | 47.6% | 80.6% | 32.9% | 92.5% |
| B3 dynamic | 75.0% | 100.0% | 25.0% | 92.5% |
| Dynamic + checks, no revision | 75.0% | 100.0% | 25.0% | 95.0% |
| B4 full system | 72.6% | 100.0% | 27.4% | 92.5% |

## 7.6 Cost and latency (means per run)

| System | Steps | Tool calls | LLM calls | Tokens | Latency (s) | Tokens per correct answer |
|---|---|---|---|---|---|---|
| B1 no tools | 1.0 | 0.0 | 1.0 | 1,302 | 1.6 | 7,099 |
| B2 fixed | 3.0 | 2.0 | 3.0 | 3,448 | 5.0 | 5,910 |
| Fixed + checks | 3.0 | 2.0 | 3.0 | 3,503 | 4.9 | 6,041 |
| B3 dynamic | 4.4 | 3.5 | 5.5 | 20,290 | 16.3 | 24,594 |
| Dynamic + checks, no revision | 4.5 | 3.5 | 5.5 | 20,744 | 16.2 | 25,145 |
| B4 full system | 4.6 | 3.5 | 5.7 | 21,501 | 16.5 | 26,600 |

## Success by category

| System | data_exploration | aggregation | statistical_analysis | visualization | multi_step |
|---|---|---|---|---|---|
| B1 no tools | 25.0% | 12.5% | 50.0% | 0.0% | 4.2% |
| B2 fixed | 87.5% | 58.3% | 70.8% | 0.0% | 75.0% |
| Fixed + checks | 87.5% | 62.5% | 70.8% | 0.0% | 66.7% |
| B3 dynamic | 100.0% | 70.8% | 79.2% | 87.5% | 75.0% |
| Dynamic + checks, no revision | 100.0% | 75.0% | 75.0% | 87.5% | 75.0% |
| B4 full system | 100.0% | 70.8% | 66.7% | 87.5% | 79.2% |

## Success by rule type

| System | explicit | incomplete |
|---|---|---|
| B1 no tools | 19.8% | 12.5% |
| B2 fixed | 64.6% | 33.3% |
| Fixed + checks | 64.6% | 29.2% |
| B3 dynamic | 95.8% | 29.2% |
| Dynamic + checks, no revision | 96.9% | 25.0% |
| B4 full system | 95.8% | 20.8% |

## After a setback (tool error / failed check): switched tool, and next step OK

| System | Tool error | Check |
|---|---|---|
| B1 no tools | n=0, switch –, ok after switch –, ok after same – | n=0, switch –, ok after switch –, ok after same – |
| B2 fixed | n=5, switch –, ok after switch –, ok after same – | n=0, switch –, ok after switch –, ok after same – |
| Fixed + checks | n=6, switch –, ok after switch –, ok after same – | n=9, switch –, ok after switch –, ok after same – |
| B3 dynamic | n=12, switch 63.6%, ok after switch 85.7%, ok after same 50.0% | n=0, switch –, ok after switch –, ok after same – |
| Dynamic + checks, no revision | n=17, switch 35.3%, ok after switch 100.0%, ok after same 45.5% | n=41, switch 20.0%, ok after switch 75.0%, ok after same 78.1% |
| B4 full system | n=15, switch 42.9%, ok after switch 83.3%, ok after same 37.5% | n=33, switch 15.6%, ok after switch 80.0%, ok after same 74.1% |
