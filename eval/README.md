# 评测预留目录

M7 实现时添加 cases.jsonl 与独立 judge.yaml（评分模型和 Prompt 配置）。
评分配置规范化后的哈希写入 eval_run.judge_config，不进入业务 config_id。
M0 只建 eval_case/eval_run 表，不生成样本、不执行评分。
