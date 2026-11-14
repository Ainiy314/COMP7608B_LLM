# DeepSeek + Qwen exploratory pilot

8 tasks x 2 systems x 1 repeat; no crashes. Not a formal efficacy result.

| Task | DeepSeek control | DeepSeek + Qwen |
|---|---|---|
| U03 | True | True |
| U10 | False | False |
| U11 | False | False |
| U13 | False | True |
| U14 | True | False |
| U16 | False | False |
| U28 | True | False |
| U29 | False | False |

Control: 3/8 (37.5%); Qwen review: 2/8 (25.0%).
Paired task-bootstrap difference: {'mean': -0.125, 'low': -0.5, 'high': 0.25, 'n_tasks': 8}

Important manual audit: U29 first-answer scoring is a whole-answer false positive (retired appears as a caveat while the selected top group is unknown). Do not count it as genuine right-to-wrong harm. U14 is a genuine right-to-wrong revision. U13 is corrected despite the reviewer choosing the wrong raw-data result.

Reviewer: 5 successful calls; 3292 prompt + 326 completion tokens. Total including analyst: 328283 prompt + 94995 completion tokens. Costs depend on the relay tariff.

See docs/evaluation/QWEN_PILOT_RESULTS_B.md for interpretation and limitations.
