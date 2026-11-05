# DSBench data-analysis subset

The official upstream data-analysis archive was downloaded from the
[DSBench Hugging Face dataset](https://huggingface.co/datasets/liqiang888/DSBench/blob/main/data_analysis/data.zip),
as linked by the [upstream repository's data-analysis README](https://github.com/LiqiangJing/DSBench/blob/main/data_analysis/readme.md).
The archive SHA-256 is
`3a53d89bf0307978522d684fc2b49c8697a754444c0c2dd2e4771d0d8fdfb4e0`.

The archive and extracted competition source files are kept locally in
`raw/`, which is git-ignored because it is third-party source data. The
benchmark adapts ten answer-checked questions from three ModelOff data
analysis challenges (IDs `00000034`, `00000032`, and `00000010`). Their
CSV tables and generated task definitions remain in this directory. Rebuild
the ten tasks with:

```powershell
.\.venv\Scripts\python.exe scripts\build_dsbench_tasks.py
```

DSBench states that its preprocessed data is for educational and research use
and is non-commercial; see the [upstream notice](https://github.com/LiqiangJing/DSBench#disclaimer).
Please cite Jing et al., *DSBench: How Far are Data Science Agents from
Becoming Data Science Experts?*, ICLR 2025, arXiv:2409.07703.
