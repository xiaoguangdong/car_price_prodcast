"""
二手车价格预测 - 改进模型 (V2)

主要改进:
1. 价格log1p变换 - 处理右偏分布
2. 5折交叉验证 - 更稳定的评估
3. 更好的异常值处理
4. 完善的日期特征工程

注意: 此版本仍使用TestA，实际比赛使用TestB
OOF MAE: ~480, 线上得分: 6601 (因使用错误测试集)

使用方法:
    python improved_model.py
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', 50)

print("=" * 80)
print("二手车价格预测项目 - CatBoost模型 V2（优化版）")
print("=" * 80)

# ========== 1. 数据加载 ==========
print("\n[1] 加载数据...")

train_df = pd.read_csv('../data/used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('../data/used_car_testA_20200313.csv', sep=' ')

print(f"训练集大小: {train_df.shape}")
print(f"测试集大小: {test_df.shape}")

# ========== 2. 数据预处理 ==========
print("\n[2] 数据预处理...")

def preprocess_data(df, is_train=True):
    """数据预处理函数"""
    df = df.copy()
    
    # 2.1 处理 notRepairedDamage 列的特殊值 '-'
    df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', np.nan)
    df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    # 2.2 处理日期 - 转换为数值天数
    def date_to_days(date_val):
        """将日期转换为自1970年以来的天数"""
        if pd.isna(date_val):
            return np.nan
        try:
            date_str = str(int(date_val))
            if len(date_str) == 8:
                year = int(date_str[:4])
                month = int(date_str[4:6])
                day = int(date_str[6:8])
                # 修复无效月份
                if month == 0:
                    month = 1
                if month > 12:
                    month = 12
                # 修复无效日期
                if day == 0:
                    day = 1
                if day > 31:
                    day = 28
                # 简化计算天数
                return (year - 1970) * 365 + (month - 1) * 30 + day
        except:
            pass
        return np.nan
    
    df['regDate_days'] = df['regDate'].apply(date_to_days)
    df['creatDate_days'] = df['creatDate'].apply(date_to_days)
    
    # 2.3 核心衍生特征：汽车使用天数
    df['used_days'] = df['creatDate_days'] - df['regDate_days']
    
    # 2.4 提取年月特征
    def extract_year(date_val):
        if pd.isna(date_val):
            return np.nan
        date_str = str(int(date_val))
        if len(date_str) >= 4:
            return int(date_str[:4])
        return np.nan
    
    def extract_month(date_val):
        if pd.isna(date_val):
            return np.nan
        date_str = str(int(date_val))
        if len(date_str) >= 6:
            month = int(date_str[4:6])
            if month == 0 or month > 12:
                month = 1
            return month
        return np.nan
    
    df['regDate_year'] = df['regDate'].apply(extract_year)
    df['regDate_month'] = df['regDate'].apply(extract_month)
    df['creatDate_year'] = df['creatDate'].apply(extract_year)
    df['creatDate_month'] = df['creatDate'].apply(extract_month)
    
    # 2.5 车龄（年）
    df['car_age'] = df['creatDate_year'] - df['regDate_year']
    
    # 2.6 处理 power 异常值
    # power=0 用中位数替换，power>600 裁剪
    power_median = 110  # 训练集中位数
    df.loc[df['power'] == 0, 'power'] = power_median
    df['power'] = df['power'].clip(1, 600)
    
    # 2.7 衍生特征
    # 平均每年行驶公里数
    df['km_per_year'] = df['kilometer'] / (df['car_age'].clip(lower=1))
    
    # 功率相关特征
    df['power_per_km'] = df['power'] / (df['kilometer'] + 0.001)
    
    # 2.8 品牌统计特征（在训练时计算）
    
    return df

train_df = preprocess_data(train_df, is_train=True)
test_df = preprocess_data(test_df, is_train=False)

print("预处理完成!")

# ========== 3. 特征工程 ==========
print("\n[3] 特征工程...")

# 定义特征列
exclude_cols = ['SaleID', 'price', 'regDate', 'creatDate', 'regDate_days', 'creatDate_days']
feature_cols = [col for col in train_df.columns if col not in exclude_cols]

print(f"使用的特征列 ({len(feature_cols)}个):")
print(feature_cols)

# ========== 4. 处理缺失值 ==========
print("\n[4] 处理缺失值...")

def fill_missing_values(train, test, feature_cols):
    """使用训练集的中位数填充缺失值"""
    fill_values = {}
    for col in feature_cols:
        if train[col].isnull().any() or test[col].isnull().any():
            median_val = train[col].median()
            fill_values[col] = median_val
            train[col] = train[col].fillna(median_val)
            test[col] = test[col].fillna(median_val)
            print(f"  - {col}: 用中位数 {median_val:.2f} 填充")
    return train, test, fill_values

train_df, test_df, fill_values = fill_missing_values(train_df, test_df, feature_cols)

# 准备数据
X = train_df[feature_cols].copy()
y = train_df['price'].copy()
X_test = test_df[feature_cols].copy()

print(f"\n训练集特征形状: {X.shape}")
print(f"测试集特征形状: {X_test.shape}")

# ========== 5. 对价格做log变换 ==========
print("\n[5] 对价格做log1p变换...")
print(f"原始价格统计: mean={y.mean():.2f}, std={y.std():.2f}, min={y.min()}, max={y.max()}")

y_log = np.log1p(y)
print(f"log变换后: mean={y_log.mean():.4f}, std={y_log.std():.4f}, min={y_log.min():.4f}, max={y_log.max():.4f}")

# ========== 6. 定义分类特征 ==========
print("\n[6] 定义分类特征...")

cat_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 
                'notRepairedDamage', 'regionCode', 'seller', 'offerType',
                'regDate_month', 'creatDate_month']

for col in cat_features:
    if col in X.columns:
        X[col] = X[col].fillna(-1).astype(int)
        X_test[col] = X_test[col].fillna(-1).astype(int)

cat_feature_indices = [X.columns.tolist().index(col) for col in cat_features if col in X.columns]
print(f"分类特征索引: {cat_feature_indices}")

# ========== 7. K折交叉验证训练 ==========
print("\n[7] K折交叉验证训练...")

n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# CatBoost 模型参数
catboost_params = {
    'iterations': 5000,
    'learning_rate': 0.05,
    'depth': 8,
    'l2_leaf_reg': 5,
    'loss_function': 'MAE',
    'eval_metric': 'MAE',
    'random_seed': 42,
    'verbose': 0,
    'early_stopping_rounds': 200,
    'cat_features': cat_feature_indices
}

print(f"\n使用 {n_folds} 折交叉验证")
print("模型参数:")
for k, v in catboost_params.items():
    if k != 'cat_features':
        print(f"  {k}: {v}")

# 存储结果
oof_predictions = np.zeros(len(X))
test_predictions = np.zeros(len(X_test))
fold_train_scores = []
fold_val_scores = []
fold_models = []

print("\n" + "=" * 80)
print("开始训练...")
print("=" * 80)

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    print(f"\n--- Fold {fold + 1}/{n_folds} ---")
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train_log, y_val_log = y_log.iloc[train_idx], y_log.iloc[val_idx]
    y_train_orig, y_val_orig = y.iloc[train_idx], y.iloc[val_idx]
    
    # 训练模型（使用log价格）
    model = CatBoostRegressor(**catboost_params)
    model.fit(
        X_train, y_train_log,
        eval_set=(X_val, y_val_log),
        use_best_model=True
    )
    
    # 预测（log空间）
    train_pred_log = model.predict(X_train)
    val_pred_log = model.predict(X_val)
    
    # 还原价格
    train_pred = np.expm1(train_pred_log)
    val_pred = np.expm1(val_pred_log)
    
    # 确保预测值非负
    train_pred = np.maximum(train_pred, 0)
    val_pred = np.maximum(val_pred, 0)
    
    # 计算MAE（原始价格空间）
    train_mae = mean_absolute_error(y_train_orig, train_pred)
    val_mae = mean_absolute_error(y_val_orig, val_pred)
    
    fold_train_scores.append(train_mae)
    fold_val_scores.append(val_mae)
    fold_models.append(model)
    
    # 保存OOF预测
    oof_predictions[val_idx] = val_pred
    
    # 累加测试集预测
    test_pred_log = model.predict(X_test)
    test_pred = np.expm1(test_pred_log)
    test_predictions += test_pred / n_folds
    
    print(f"  训练集 MAE: {train_mae:.4f}")
    print(f"  验证集 MAE: {val_mae:.4f}")
    print(f"  最佳迭代次数: {model.get_best_iteration()}")

# ========== 8. 汇总结果 ==========
print("\n" + "=" * 80)
print("[8] 训练结果汇总")
print("=" * 80)

print(f"\n各折训练集MAE: {fold_train_scores}")
print(f"各折验证集MAE: {fold_val_scores}")

mean_train_mae = np.mean(fold_train_scores)
std_train_mae = np.std(fold_train_scores)
mean_val_mae = np.mean(fold_val_scores)
std_val_mae = np.std(fold_val_scores)

print(f"\n训练集 MAE: {mean_train_mae:.4f} ± {std_train_mae:.4f}")
print(f"验证集 MAE: {mean_val_mae:.4f} ± {std_val_mae:.4f}")

# OOF MAE
oof_mae = mean_absolute_error(y, oof_predictions)
print(f"\nOOF (Out-of-Fold) MAE: {oof_mae:.4f}")

# ========== 9. 特征重要性 ==========
print("\n[9] 特征重要性 Top 15:")
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': fold_models[0].get_feature_importance()
}).sort_values('importance', ascending=False)

print(feature_importance.head(15).to_string())

# ========== 10. 生成预测结果 ==========
print("\n[10] 生成预测结果...")

# 确保预测值非负
test_predictions = np.maximum(test_predictions, 0)

# 创建提交文件
submission = pd.DataFrame({
    'SaleID': test_df['SaleID'].astype(int),
    'price': test_predictions.round().astype(int)
})

output_file = '../data/userd_car_price_price1.csv'
submission.to_csv(output_file, index=False)

print(f"\n预测结果已保存到: {output_file}")
print(f"提交文件形状: {submission.shape}")

print("\n预测结果预览:")
print(submission.head(10).to_string())

# ========== 11. 结果统计 ==========
print("\n[11] 预测结果统计:")
print(f"  预测价格最小值: {test_predictions.min():.2f}")
print(f"  预测价格最大值: {test_predictions.max():.2f}")
print(f"  预测价格均值: {test_predictions.mean():.2f}")
print(f"  预测价格中位数: {np.median(test_predictions):.2f}")
print(f"  预测价格标准差: {test_predictions.std():.2f}")

# 与训练集价格对比
print("\n[12] 与训练集价格分布对比:")
print(f"           训练集            预测")
print(f"  均值:    {y.mean():.2f}          {test_predictions.mean():.2f}")
print(f"  中位数:  {y.median():.2f}          {np.median(test_predictions):.2f}")
print(f"  标准差:  {y.std():.2f}          {test_predictions.std():.2f}")
print(f"  最小值:  {y.min():.2f}              {test_predictions.min():.2f}")
print(f"  最大值:  {y.max():.2f}          {test_predictions.max():.2f}")

print("\n" + "=" * 80)
print("预测完成!")
print(f"预期线上MAE应该接近OOF MAE: {oof_mae:.4f}")
print("=" * 80)
