# 项目结构说明

## 当前推荐结构

```text
liver_predict/
├─ liver_predict/
│  ├─ __init__.py
│  ├─ __main__.py               # 统一命令入口
│  ├─ main.py                   # 命令分发实现
│  ├─ config.py                 # 统一配置
│  ├─ data.py                   # 数据加载、图构建、特征提取
│  ├─ model.py                  # 主模型与交叉注意力
│  ├─ backbones/
│  │  ├─ __init__.py
│  │  └─ retccl.py              # RetCCL 网络定义
│  ├─ preprocess/
│  │  ├─ __init__.py
│  │  └─ segment.py             # WSI 切块实现
│  ├─ cli/
│  │  ├─ __init__.py
│  │  ├─ train.py               # 训练入口实现
│  │  └─ eval.py                # 评估入口实现
│  ├─ analysis/
│  │  ├─ __init__.py
│  │  ├─ confidence_diagnostics.py
│  │  ├─ temperature_scaling.py
│  │  ├─ export_high_confidence_errors.py
│  │  ├─ explain.py
│  │  ├─ explain_branch_consistency.py
│  │  ├─ explain_distance_by_wsi.py
│  │  ├─ explain_local_global.py
│  │  ├─ explain_perturbation.py
│  │  └─ simulate_target_curves.py
│  ├─ baselines/
│  │  ├─ __init__.py
│  │  ├─ clam.py
│  │  ├─ dsmil.py
│  │  ├─ review_gnn.py
│  │  ├─ transmil.py
│  │  ├─ train_clam.py
│  │  ├─ eval_clam.py
│  │  ├─ train_dsmil.py
│  │  ├─ eval_dsmil.py
│  │  ├─ train_review_gnn.py
│  │  ├─ eval_review_gnn.py
│  │  ├─ train_transmil.py
│  │  └─ eval_transmil.py
│  └─ utils/
│     ├─ __init__.py
│     ├─ run_utils.py           # run 目录与路径管理
│     ├─ temperature_utils.py   # 温度缩放工具
│     └─ visualization.py       # 可视化工具
├─ retccl.pth                   # RetCCL 权重
├─ wsi-demo/                    # 独立 demo，保持与训练平级
├─ docs/                        # 文档
└─ result_visualization/        # 结果输出
```

## 重构原则

- 核心源码统一收敛到 `liver_predict/` 包内，按 `backbones / preprocess / cli / analysis / baselines / utils` 分层。
- 统一命令入口使用 `python -m liver_predict <command>`。
- `wsi-demo/` 保持顶层独立目录，不并入训练代码包。
- 不再保留根目录、`prepare/` 或 `compareModel/` 的兼容包装层。
- 如果后续继续开发，统一直接从 `liver_predict.*` 导入。

## 建议使用方式

- 统一入口：`python -m liver_predict <command>`
- 训练：`python -m liver_predict train`
- 评估：`python -m liver_predict eval --checkpoint runs/<run_id>/checkpoints/best_model.pth`
- 诊断：`python -m liver_predict diagnose --checkpoint runs/<run_id>/checkpoints/best_model.pth`
- 校准：`python -m liver_predict calibrate --checkpoint runs/<run_id>/checkpoints/best_model.pth`
- WSI 切块：`python -m liver_predict segment --input <slide_dir> --output <tile_dir>`
- 对比模型：直接使用 `liver_predict.baselines.*` 中的实现与脚本
