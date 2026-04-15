# liver_predict 项目文档

## 代码结构更新

核心源码现已统一收敛到 `liver_predict/` 包目录，训练、评估、诊断、校准和切块统一通过 `python -m liver_predict <command>` 调用。
根目录的兼容包装脚本、`prepare/` 包装层和 `compareModel/` 包装层已经删除；如需二次开发，统一从 `liver_predict.*` 导入。
更详细的目录说明见 `docs/project_structure.md`。`wsi-demo/` 按你的要求保持顶层独立。
统一命令入口现已可用：`python -m liver_predict <command>`，例如 `python -m liver_predict train`、`python -m liver_predict eval --checkpoint <path>`、`python -m liver_predict diagnose --checkpoint <path>`、`python -m liver_predict segment --input <dir> --output <dir>`。

## 项目概览

`liver_predict` 是一个面向病理全切片图像（WSI）的肝病分类项目。
从仓库代码可以看出，项目核心目标是：

- 将 WSI 切成 patch；
- 从 patch 提取特征并构建图；
- 用 GAT + Transformer 的双分支模型做 WSI 级分类；
- 支持单倍率和双倍率输入；
- 提供评估、校准、误差分析、可解释性分析和 demo 展示。

当前 `config.py` 默认类别为 5 类：

- `NAFLD`
- `AIH`
- `OS`
- `PBC`
- `DILI`

这个仓库已经不只是训练代码，还包含：

- 主模型训练与评估流程；
- 多个对比模型；
- 一套基于注意力的解释分析脚本；
- 一个基于 `FastAPI + OpenSlide` 的 WSI 可视化 demo。

## 整体流程

项目主流程可以概括为：

1. 原始 WSI 预处理与切块；
2. patch 特征提取与图构建；
3. 模型训练；
4. 验证集评估；
5. 温度缩放与置信度分析；
6. 注意力与空间解释分析；
7. demo 推理与结果展示。

对应的核心实现分别位于：

- `liver_predict/preprocess/segment.py`
- `liver_predict/data.py`
- `liver_predict/cli/train.py`
- `liver_predict/cli/eval.py`
- `liver_predict/analysis/temperature_scaling.py`
- `liver_predict/analysis/confidence_diagnostics.py`
- `liver_predict/analysis/*.py`
- `wsi-demo/main.py`
