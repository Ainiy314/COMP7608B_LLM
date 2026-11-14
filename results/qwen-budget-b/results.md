# Budget-limited DeepSeek + Qwen evaluation

Complete 40-task paired coverage: True; runs: 80.
One repeat per task/arm; the previous exploratory pilot is excluded.

| Task | Category | Control correct | Qwen correct |
|---|---|---|---|
| D01 | aggregation | True | True |
| D02 | aggregation | True | True |
| D03 | multi_step | True | True |
| D04 | multi_step | True | True |
| D05 | multi_step | True | True |
| D06 | data_exploration | True | True |
| D07 | aggregation | True | True |
| D08 | multi_step | True | False |
| D09 | aggregation | True | True |
| D10 | multi_step | True | True |
| U01 | data_exploration | True | True |
| U02 | data_exploration | True | True |
| U03 | data_exploration | True | True |
| U04 | data_exploration | True | True |
| U05 | data_exploration | True | True |
| U06 | data_exploration | True | True |
| U07 | data_exploration | True | True |
| U08 | aggregation | True | True |
| U09 | aggregation | True | True |
| U10 | aggregation | False | False |
| U11 | aggregation | False | False |
| U12 | statistical_analysis | True | True |
| U13 | statistical_analysis | False | True |
| U14 | statistical_analysis | True | False |
| U15 | statistical_analysis | True | True |
| U16 | statistical_analysis | False | False |
| U17 | statistical_analysis | True | True |
| U18 | statistical_analysis | True | True |
| U19 | statistical_analysis | True | True |
| U20 | visualization | True | True |
| U21 | visualization | True | True |
| U22 | visualization | True | True |
| U23 | visualization | True | True |
| U24 | visualization | True | True |
| U25 | visualization | True | True |
| U26 | visualization | True | True |
| U27 | visualization | True | True |
| U28 | multi_step | True | False |
| U29 | multi_step | False | False |
| U30 | multi_step | True | True |

Primary paired capability-aware difference:
```json
{
  "mean": -0.05,
  "low": -0.15,
  "high": 0.05,
  "n_tasks": 40,
  "excludes_zero": false
}
```

Conservative DeepSeek cost estimate: CNY6.4132; relay bill is separate.

Known partial chart scoring and whole-answer fallbacks require separate audit; see audit files and the evaluation notes.
