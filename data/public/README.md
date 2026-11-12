# Public benchmark datasets

The four source archives in `raw/` were downloaded from the UCI Machine
Learning Repository. UCI marks each dataset CC BY 4.0. The generated CSVs are
small, task-ready extracts; `scripts/build_benchmark_tasks.py` recreates them
and both task JSON files from the archives. Files in `quality/` are derived
evaluation variants with documented, deterministic duplicate, missing-value,
outlier, and wrong-type injections; they are not the original UCI data.

| Dataset | UCI source | Citation | Generated table |
|---|---|---|---|
| Bike Sharing | [UCI dataset 275](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | Fanaee-T, H. (2013), DOI [10.24432/C5W894](https://doi.org/10.24432/C5W894) | `bike_sharing_hour.csv` (hourly records) |
| Wine Quality | [UCI dataset 186](https://archive.ics.uci.edu/dataset/186/wine+quality) | Cortez et al. (2009), DOI [10.24432/C56S3T](https://doi.org/10.24432/C56S3T) | `wine_quality.csv` (red and white combined, with `wine_type`) |
| Student Performance | [UCI dataset 320](https://archive.ics.uci.edu/dataset/320/student+performance) | Cortez, P. (2008), DOI [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T) | `student_performance_math.csv` |
| Bank Marketing | [UCI dataset 222](https://archive.ics.uci.edu/dataset/222/bank) | Moro, Rita & Cortez (2014), DOI [10.24432/C5K306](https://doi.org/10.24432/C5K306) | `bank_marketing.csv` (`bank-full.csv`) |

Source archives are in `raw/`; URLs and SHA-256 checksums:

- Bike: <https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip> — `b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401`
- Wine: <https://archive.ics.uci.edu/static/public/186/wine+quality.zip> — `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`
- Student: <https://archive.ics.uci.edu/static/public/320/student+performance.zip> — `82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177`
- Bank: <https://archive.ics.uci.edu/static/public/222/bank+marketing.zip> — `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4`

The 30 UCI-derived task definitions are generated into `tasks.json`. They are
combined with the 10 adapted DSBench questions in `data/benchmark_tasks.json`.
There are 28 tasks with explicit data-quality conditions. Eight chart tasks
are scored automatically from the recorded visualization call (`evaluation/scoring.py`, `score_chart`).
