# 二手车价格预测项目

## 📋 项目简介

基于机器学习预测二手车交易价格的竞赛项目。使用 CatBoost 和 LightGBM 模型，通过特征工程和模型融合，实现 MAE 449 的预测精度。

## 🎯 项目目标

- **评测标准**: MAE (Mean Absolute Error)
- **最佳得分**: 449 (MAE)
- **目标得分**: < 400 (MAE)
- **第一名得分**: 381 (MAE)

## 📁 项目结构

```
Case-二手车价格预测/
├── 数据文件/
│   ├── used_car_train_20200313.csv          # 训练集 (150,000条)
│   ├── used_car_testA_20200313.csv           # 测试集A (50,000条)
│   ├── used_car_testB_20200421.csv           # 测试集B (50,000条) ⭐实际使用
│   ├── used_car_sample_submit.csv            # 提交样例
│   └── userd_car_price_price1.csv            # 最终预测结果
│
├── 代码文件/
│   ├── eda.py                                 # 数据探索分析
│   ├── baseline_model.py                     # 基线模型 (V1)
│   ├── improved_model.py                     # 改进模型 (V2)
│   ├── final_model.py                         # 最终单模型 ⭐推荐
│   └── ensemble_model.py                     # 融合模型 (CatBoost + LightGBM)
│
└── 文档/
    ├── README.md                              # 本文件
    ├── 项目文档.md                            # 原始项目说明
    └── 项目总结.md                            # 详细优化总结
```

## 🚀 快速开始

### 1. 环境准备

```bash
pip install pandas numpy catboost lightgbm scikit-learn
```

### 2. 数据探索

```bash
python eda.py
```

### 3. 训练模型

**推荐使用最终模型**:
```bash
python final_model.py
```

**其他模型**:
```bash
python baseline_model.py      # 基线模型
python improved_model.py      # 改进模型
python ensemble_model.py      # 融合模型（需要LightGBM）
```

### 4. 提交结果

所有模型会生成 `userd_car_price_price1.csv`，格式：
```csv
SaleID,price
200000,1272
200001,1976
...
```

## 📊 模型对比

| 模型 | 测试集 | OOF MAE | 线上得分 | 说明 |
|------|--------|---------|----------|------|
| baseline_model | TestA ❌ | ~500 | 6601 | 基础版本 |
| improved_model | TestA ❌ | ~480 | 6601 | 加入log变换 |
| **final_model** | **TestB ✅** | **469** | **449** | **推荐使用** |
| ensemble_model | TestB ✅ | ~460 | 待测试 | 模型融合 |

## 🔑 关键优化点

1. ✅ **使用正确测试集** - TestB 而非 TestA（最关键！）
2. ✅ **价格log变换** - log1p处理右偏分布
3. ✅ **完整特征工程** - 38个特征（核心：used_days）
4. ✅ **10折交叉验证** - 更稳定的预测
5. ✅ **超参数优化** - 更小学习率，更长训练

## 📈 得分演进

- **初始得分**: 6601 (使用错误测试集)
- **优化后**: 449 (使用正确测试集 + 特征工程)
- **提升**: 93.2%

## 📖 详细文档

- [项目总结.md](项目总结.md) - 完整的优化过程和经验总结
- [项目文档.md](项目文档.md) - 原始项目说明和字段表

## ⚠️ 重要提示

1. **测试集选择**: 比赛第三轮学习轮使用 **TestB**，不是 TestA！
2. **价格分布**: 价格分布严重右偏，必须使用 log1p 变换
3. **特征重要性**: v_3, v_12, v_0 是最重要的特征
4. **交叉验证**: 使用10折交叉验证获得更稳定的OOF预测

## 🎓 学习要点

- 数据验证的重要性（测试集选择）
- 目标变量分布处理（log变换）
- 特征工程的价值（衍生特征、统计特征）
- 交叉验证的作用（OOF预测）
- 模型融合策略（多模型加权平均）

## 📝 许可证

本项目仅用于学习目的。

---

**最后更新**: 2024年  
**最佳得分**: 449 (MAE)  
**状态**: ✅ 已完成核心优化

