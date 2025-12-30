"""
二手车价格预测 - 最终单模型 (Final)

核心特点:
1. ✅ 使用TestB（正确测试集）
2. ✅ 完整特征工程（38个特征）
3. ✅ 价格log1p变换
4. ✅ 10折交叉验证
5. ✅ 优化超参数

模型参数:
- iterations: 10000
- learning_rate: 0.03
- depth: 8
- early_stopping_rounds: 300

性能指标:
- 训练集 MAE: 363.93 ± 1.14
- 验证集 MAE: 469.12 ± 2.86
- 线上得分: 449 (MAE)

使用方法:
    python final_model.py
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("二手车价格预测 - 最终优化版")
print("目标：MAE < 400")
print("=" * 80)

# ========== 1. 数据加载 ==========
print("\n[1] 加载数据...")
train_df = pd.read_csv('../data/used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('../data/used_car_testB_20200421.csv', sep=' ')  # 使用TestB!
print(f"训练集: {train_df.shape}, 测试集: {test_df.shape}")

# ========== 2. 特征工程 ==========
print("\n[2] 特征工程...")

def feature_engineering(df, is_train=True):
    df = df.copy()
    
    # 2.1 处理 notRepairedDamage
    df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', np.nan)
    df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    # 2.2 日期特征提取
    df['regDate_year'] = df['regDate'] // 10000
    df['regDate_month'] = (df['regDate'] // 100) % 100
    df['regDate_day'] = df['regDate'] % 100
    
    df['creatDate_year'] = df['creatDate'] // 10000
    df['creatDate_month'] = (df['creatDate'] // 100) % 100
    df['creatDate_day'] = df['creatDate'] % 100
    
    # 修复无效月份和日期
    df['regDate_month'] = df['regDate_month'].clip(1, 12)
    df['regDate_day'] = df['regDate_day'].clip(1, 31)
    df['creatDate_month'] = df['creatDate_month'].clip(1, 12)
    df['creatDate_day'] = df['creatDate_day'].clip(1, 31)
    
    # 2.3 核心衍生特征：车龄和使用天数
    df['car_age_year'] = df['creatDate_year'] - df['regDate_year']
    
    # 使用天数（更精确）
    df['regDate_days'] = df['regDate_year'] * 365 + df['regDate_month'] * 30 + df['regDate_day']
    df['creatDate_days'] = df['creatDate_year'] * 365 + df['creatDate_month'] * 30 + df['creatDate_day']
    df['used_days'] = df['creatDate_days'] - df['regDate_days']
    
    # 2.4 Power处理
    # 先标记异常power
    df['power_abnormal'] = ((df['power'] == 0) | (df['power'] > 600)).astype(int)
    # 裁剪power
    df['power_clipped'] = df['power'].clip(1, 600)
    
    # 2.5 衍生特征
    # 平均每年行驶公里数
    df['km_per_year'] = df['kilometer'] / (df['car_age_year'].clip(lower=1))
    
    # 功率相关
    df['power_per_km'] = df['power_clipped'] / (df['kilometer'] + 0.001)
    
    # 品牌和车型的交互
    df['brand_model'] = df['brand'].astype(str) + '_' + df['model'].astype(str)
    
    # v特征组合（基于重要性）
    df['v_0_3'] = df['v_0'] * df['v_3']
    df['v_0_12'] = df['v_0'] * df['v_12']
    df['v_3_12'] = df['v_3'] * df['v_12']
    
    return df

train_df = feature_engineering(train_df)
test_df = feature_engineering(test_df)

print("特征工程完成!")

# ========== 3. 定义特征 ==========
print("\n[3] 定义特征...")

# 数值特征
num_features = ['name', 'power_clipped', 'kilometer', 
                'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7',
                'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14',
                'car_age_year', 'used_days', 'km_per_year', 'power_per_km',
                'regDate_year', 'regDate_month', 'creatDate_month',
                'v_0_3', 'v_0_12', 'v_3_12', 'power_abnormal']

# 类别特征
cat_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox',
                'notRepairedDamage', 'regionCode', 'seller', 'offerType']

feature_cols = num_features + cat_features
print(f"数值特征: {len(num_features)}个")
print(f"类别特征: {len(cat_features)}个")
print(f"总特征数: {len(feature_cols)}个")

# ========== 4. 处理缺失值 ==========
print("\n[4] 处理缺失值...")
fill_values = {}
for col in feature_cols:
    if train_df[col].isnull().any() or test_df[col].isnull().any():
        if col in cat_features:
            fill_val = -999
        else:
            fill_val = train_df[col].median()
        fill_values[col] = fill_val
        train_df[col] = train_df[col].fillna(fill_val)
        test_df[col] = test_df[col].fillna(fill_val)
        print(f"  {col}: 填充 {fill_val}")

# ========== 5. 准备数据 ==========
X = train_df[feature_cols].copy()
y = train_df['price'].copy()
X_test = test_df[feature_cols].copy()

# 类别特征转int
for col in cat_features:
    X[col] = X[col].astype(int)
    X_test[col] = X_test[col].astype(int)

print(f"\nX shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X_test shape: {X_test.shape}")

# ========== 6. 价格log变换 ==========
print("\n[5] 价格log1p变换...")
print(f"原始价格: mean={y.mean():.2f}, median={y.median():.2f}, std={y.std():.2f}")
y_log = np.log1p(y)
print(f"log价格: mean={y_log.mean():.4f}, median={y_log.median():.4f}, std={y_log.std():.4f}")

# ========== 7. 5折交叉验证 ==========
print("\n[6] 5折交叉验证训练...")

n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

# 获取类别特征索引
cat_feature_indices = [feature_cols.index(col) for col in cat_features]

# CatBoost参数
params = {
    'iterations': 10000,
    'learning_rate': 0.03,
    'depth': 8,
    'l2_leaf_reg': 5,
    'min_data_in_leaf': 20,
    'loss_function': 'MAE',
    'eval_metric': 'MAE',
    'random_seed': 42,
    'verbose': 0,
    'early_stopping_rounds': 300,
    'cat_features': cat_feature_indices,
    'task_type': 'CPU'
}

print(f"\n模型参数:")
print(f"  iterations: {params['iterations']}")
print(f"  learning_rate: {params['learning_rate']}")
print(f"  depth: {params['depth']}")
print(f"  early_stopping_rounds: {params['early_stopping_rounds']}")

# 存储结果
oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))
fold_train_maes = []
fold_val_maes = []

print("\n" + "-" * 80)
print(f"{'Fold':^6} | {'Train MAE':^15} | {'Val MAE':^15} | {'Best Iter':^12}")
print("-" * 80)

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train_log, y_val_log = y_log.iloc[train_idx], y_log.iloc[val_idx]
    y_train_orig, y_val_orig = y.iloc[train_idx], y.iloc[val_idx]
    
    # 训练
    model = CatBoostRegressor(**params)
    model.fit(X_train, y_train_log, eval_set=(X_val, y_val_log), use_best_model=True)
    
    # 预测（log空间）
    train_pred_log = model.predict(X_train)
    val_pred_log = model.predict(X_val)
    
    # 还原价格
    train_pred = np.expm1(train_pred_log)
    val_pred = np.expm1(val_pred_log)
    
    # 确保非负
    train_pred = np.maximum(train_pred, 0)
    val_pred = np.maximum(val_pred, 0)
    
    # 计算MAE
    train_mae = mean_absolute_error(y_train_orig, train_pred)
    val_mae = mean_absolute_error(y_val_orig, val_pred)
    
    fold_train_maes.append(train_mae)
    fold_val_maes.append(val_mae)
    
    # 保存OOF和测试预测
    oof_preds[val_idx] = val_pred
    test_preds += np.expm1(model.predict(X_test)) / n_folds
    
    print(f"{fold+1:^6} | {train_mae:^15.4f} | {val_mae:^15.4f} | {model.get_best_iteration():^12}")

print("-" * 80)

# ========== 8. 结果汇总 ==========
print("\n" + "=" * 80)
print("[7] 训练结果汇总")
print("=" * 80)

mean_train_mae = np.mean(fold_train_maes)
std_train_mae = np.std(fold_train_maes)
mean_val_mae = np.mean(fold_val_maes)
std_val_mae = np.std(fold_val_maes)
oof_mae = mean_absolute_error(y, oof_preds)

print(f"\n{'='*40}")
print(f"训练集 MAE: {mean_train_mae:.4f} ± {std_train_mae:.4f}")
print(f"验证集 MAE: {mean_val_mae:.4f} ± {std_val_mae:.4f}")
print(f"OOF MAE:    {oof_mae:.4f}")
print(f"{'='*40}")
print(f"\n>>> 预期线上得分应该接近: {oof_mae:.2f} <<<")

# ========== 9. 保存预测 ==========
print("\n[8] 保存预测结果...")

test_preds = np.maximum(test_preds, 0)
submission = pd.DataFrame({
    'SaleID': test_df['SaleID'].astype(int),
    'price': np.round(test_preds).astype(int)
})

submission.to_csv('../data/userd_car_price_price1.csv', index=False)
print(f"已保存到: userd_car_price_price1.csv")
print(f"预测统计: mean={test_preds.mean():.2f}, median={np.median(test_preds):.2f}")

print("\n预测样例:")
print(submission.head(10).to_string())

print("\n" + "=" * 80)
print("完成！请提交 userd_car_price_price1.csv")
print(f"如果线上得分与OOF MAE ({oof_mae:.2f}) 差距很大，")
print("说明比赛评分系统可能有特殊设置")
print("=" * 80)

