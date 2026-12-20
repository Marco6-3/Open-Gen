# Exp007 数据与复算

本分支是本地研究版本 44f620e 的精简发布快照，基线为 e8a09c44b6887f13add777fdc4c6dc9d537d9a3f。本地开发提交号仅供溯源。公开版不含账户日志、模型权重、私有路径和原始大表。公开结果见 [35 个条件的配对统计](paired_10seeds.csv)。

私有 Drive 路径为 OpenGen-Research/OpenGen_exp007_44f620e.zip。压缩包保留原实验版本源码、报告、21 组 summary.json 和 trials_raw.csv、汇总及逐文件 SHA256SUMS。运行日志和会话交互记录留在原机器。归档中的报告为实验时快照，修订结论以本分支为准。

压缩包 SHA-256 为 `13a139e51d14dde8c147ded238c11516dee81fbd380206ae157289445c46d048`。

在本分支根目录执行，传入已解压的归档根目录。复算脚本只依赖 Python 标准库。

```bash
python scripts/audit_exp007_csv.py /path/to/extracted-007 > paired.csv
diff -u experiments/exp_007_timing/paired_10seeds.csv paired.csv
```

21 个运行目录包含诊断、训练和复用检查点的评测，共 161,700 行。不可视为独立训练重复。复算仅使用 matched_dur060s 与 regime_matrix_dur060s 的两批 501–505 和 506–510 种子，合计 42,000 行。每个条件、策略和种子有 24 个试次。先平均各试次的力 RMSE，再求 10 个种子的均值。置信区间列是 C−D 配对差的双侧 95% t 区间半宽，未做多重比较校正。保留原始 CSV 的四位小数精度，和历史摘要略有舍入差异。无数据权限时可按 [实验说明](README.md) 重新生成新试次。
