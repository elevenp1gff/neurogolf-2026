# NeuroGolf 2026 — 6110 Points Solution

Kaggle NeuroGolf 2026 竞赛方案，最终分数 **6110.98**，排名 ~450/1708。

## 项目结构

```
├── submission.zip              # 最终提交（6110分，400 ONNX）
├── per_task_scores.csv         # 逐任务成本分析
├── README.md                   # 本文件
│
├── reports/                    # 三阶段技术报告
│   ├── 第一阶段_竞赛入门.md
│   ├── 第二阶段_深度优化.md
│   └── 第三阶段_最终汇报.md
│
├── solvers/                    # 求解器代码
│   ├── enhanced_solver.py      # HuggingFace 增强求解器
│   ├── dsl_compiler.py         # 零MACs编译器
│   └── brute_gather.py         # 暴力搜索
│
├── analysis/                   # 分析工具
│   ├── macs_calc.py            # 手写MACs计算器
│   ├── experiments.py          # op分布实验
│   └── blend_robust.py         # 安全混合工具
│
└── mcts/                       # MCTS引擎（实验性，未达预期）
    └── arc_mcts/               # 神经符号搜索核心
```

## 方案概述

最终方案采用 Champions 公开方案（400个ONNX模型），经过：
- 6种求解器（模式检测、卷积拟合、强制Gather搜索）
- 3种外部方案混合（Ensemble、MCTS、优化剪枝）
- 40+ 次 Kaggle 提交验证

**结论**：在 Kaggle 的 cost = params + memory + MACs 公式下，Champions 方案已达 Pareto 最优。

## 关键发现

1. Kaggle 评分中 MACs 主导 cost，文件大小次要
2. arc-gen（合成数据）验证不等于 Kaggle 真实测试
3. 高分模型全用零MACs操作（Gather/Transpose/Slice）
4. 不同方案的结构性 cost 差异来自 op 选择偏好

## 运行

```bash
# 安装依赖
pip install onnx onnxruntime numpy lightgbm

# 成本分析
python analysis/macs_calc.py

# 运行求解器
python solvers/enhanced_solver.py --data_file all_tasks.json --output_dir output
```

## 致谢

- Champions: rauffauzanrambe/neurogolf-champions-arc-best-public-score
- Enhanced Solver: ashhhhhh26/neurogolf-2026
- MCTS Engine: Hrushi/arc-neurosymbolic-mcts
