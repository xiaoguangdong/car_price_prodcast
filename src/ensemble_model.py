"""
二手车价格预测 - 融合模型 (Ensemble)

核心特点:
1. ✅ 多模型融合 (CatBoost + LightGBM)
2. ✅ 增强特征工程（45个特征）
3. ✅ 10折交叉验证
4. ✅ 自动权重优化
5. ✅ 使用TestB

模型配置:
- CatBoost: 15000 iterations, lr=0.02
- LightGBM: 15000 iterations, lr=0.02
- 融合方式: 加权平均（自动寻找最佳权重）

预期性能:
- OOF MAE: ~460 (理论上比单模型低5-10分)
- 通过模型多样性提升泛化能力

使用方法:
    python ensemble_model.py
    
依赖:
    pip install catboost lightgbm
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 尝试导入LightGBM
try:
    import lightgbm as lgb
    HAS_LGB = True
    print("LightGBM 已加载")
except:
    HAS_LGB = False
    print("LightGBM 未安装，仅使用CatBoost")

print("=" * 80)
print("二手车价格预测 - 增强版V2")
print("目标：MAE < 400")
print("=" * 80)

# ========== 1. 数据加载 ==========
print("\n[1] 加载数据...")
train_df = pd.read_csv('../data/used_car_train_20200313.csv', sep=' ')
test_df = pd.read_csv('../data/used_car_testB_20200421.csv', sep=' ')  # 使用TestB
print(f"训练集: {train_df.shape}, 测试集: {test_df.shape}")

# ========== 2. 增强特征工程 ==========
print("\n[2] 增强特征工程...")

def enhanced_feature_engineering(df):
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
    
    # 2.3 核心衍生特征
    df['car_age_year'] = df['creatDate_year'] - df['regDate_year']
    df['car_age_month'] = df['car_age_year'] * 12 + (df['creatDate_month'] - df['regDate_month'])
    
    # 使用天数
    df['regDate_days'] = df['regDate_year'] * 365 + df['regDate_month'] * 30 + df['regDate_day']
    df['creatDate_days'] = df['creatDate_year'] * 365 + df['creatDate_month'] * 30 + df['creatDate_day']
    df['used_days'] = df['creatDate_days'] - df['regDate_days']
    
    # 2.4 Power处理
    df['power_abnormal'] = ((df['power'] == 0) | (df['power'] > 600)).astype(int)
    df['power_clipped'] = df['power'].clip(1, 600)
    df['power_bin'] = pd.cut(df['power_clipped'], bins=[0, 75, 110, 150, 200, 600], labels=[1, 2, 3, 4, 5]).astype(float)
    
    # 2.5 Kilometer处理
    df['kilometer_bin'] = pd.cut(df['kilometer'], bins=[0, 3, 6, 10, 12.5, 15], labels=[1, 2, 3, 4, 5]).astype(float)
    
    # 2.6 衍生特征
    df['km_per_year'] = df['kilometer'] / (df['car_age_year'].clip(lower=1))
    df['km_per_month'] = df['kilometer'] / (df['car_age_month'].clip(lower=1))
    df['power_per_km'] = df['power_clipped'] / (df['kilometer'] + 0.001)
    
    # 2.7 v特征组合
    df['v_0_3'] = df['v_0'] * df['v_3']
    df['v_0_12'] = df['v_0'] * df['v_12']
    df['v_3_12'] = df['v_3'] * df['v_12']
    df['v_sum'] = df[[f'v_{i}' for i in range(15)]].sum(axis=1)
    df['v_mean'] = df[[f'v_{i}' for i in range(15)]].mean(axis=1)
    df['v_std'] = df[[f'v_{i}' for i in range(15)]].std(axis=1)
    
    # 2.8 品牌统计特征（需要在训练时计算）
    
    return df

train_df = enhanced_feature_engineering(train_df)
test_df = enhanced_feature_engineering(test_df)

# 2.9 添加品牌统计特征
print("添加统计特征...")
for col in ['brand', 'model', 'regionCode']:
    # 品牌平均价格
    brand_price_mean = train_df.groupby(col)['price'].mean()
    train_df[f'{col}_price_mean'] = train_df[col].map(brand_price_mean)
    test_df[f'{col}_price_mean'] = test_df[col].map(brand_price_mean)
    
    # 品牌价格中位数
    brand_price_median = train_df.groupby(col)['price'].median()
    train_df[f'{col}_price_median'] = train_df[col].map(brand_price_median)
    test_df[f'{col}_price_median'] = test_df[col].map(brand_price_median)
    
    # 品牌数量
    brand_count = train_df.groupby(col)['price'].count()
    train_df[f'{col}_count'] = train_df[col].map(brand_count)
    test_df[f'{col}_count'] = test_df[col].map(brand_count)

print("特征工程完成!")

# ========== 3. 定义特征 ==========
print("\n[3] 定义特征...")

num_features = [
    'name', 'power_clipped', 'kilometer', 
    'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 'v_6', 'v_7',
    'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14',
    'car_age_year', 'car_age_month', 'used_days', 
    'km_per_year', 'km_per_month', 'power_per_km',
    'regDate_year', 'regDate_month', 'creatDate_month',
    'v_0_3', 'v_0_12', 'v_3_12', 'v_sum', 'v_mean', 'v_std',
    'power_abnormal', 'power_bin', 'kilometer_bin',
    'brand_price_mean', 'brand_price_median', 'brand_count',
    'model_price_mean', 'model_price_median', 'model_count',
    'regionCode_price_mean', 'regionCode_price_median', 'regionCode_count'
]

cat_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox',
                'notRepairedDamage', 'regionCode', 'seller', 'offerType']

feature_cols = num_features + cat_features
print(f"数值特征: {len(num_features)}个")
print(f"类别特征: {len(cat_features)}个")
print(f"总特征数: {len(feature_cols)}个")

# ========== 4. 处理缺失值 ==========
print("\n[4] 处理缺失值...")
for col in feature_cols:
    if train_df[col].isnull().any() or test_df[col].isnull().any():
        if col in cat_features:
            fill_val = -999
        else:
            fill_val = train_df[col].median()
        train_df[col] = train_df[col].fillna(fill_val)
        test_df[col] = test_df[col].fillna(fill_val)

# ========== 5. 准备数据 ==========
X = train_df[feature_cols].copy()
y = train_df['price'].copy()
X_test = test_df[feature_cols].copy()

for col in cat_features:
    X[col] = X[col].astype(int)
    X_test[col] = X_test[col].astype(int)

print(f"\nX shape: {X.shape}")
print(f"X_test shape: {X_test.shape}")

# ========== 6. 价格log变换 ==========
print("\n[5] 价格log1p变换...")
y_log = np.log1p(y)

# ========== 7. 多模型训练 ==========
print("\n[6] 多模型训练...")

n_folds = 10
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

cat_feature_indices = [feature_cols.index(col) for col in cat_features]

# CatBoost参数
cat_params = {
    'iterations': 15000,
    'learning_rate': 0.02,
    'depth': 8,
    'l2_leaf_reg': 5,
    'min_data_in_leaf': 20,
    'loss_function': 'MAE',
    'eval_metric': 'MAE',
    'random_seed': 42,
    'verbose': 0,
    'early_stopping_rounds': 500,
    'cat_features': cat_feature_indices
}

# 存储结果
oof_cat = np.zeros(len(X))
test_cat = np.zeros(len(X_test))
oof_lgb = np.zeros(len(X))
test_lgb = np.zeros(len(X_test))

cat_train_maes = []
cat_val_maes = []
lgb_train_maes = []
lgb_val_maes = []

print(f"\n使用 {n_folds} 折交叉验证")
print("-" * 90)
print(f"{'Fold':^6} | {'CatBoost Train':^15} | {'CatBoost Val':^15} | {'LGB Train':^12} | {'LGB Val':^12}")
print("-" * 90)

for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train_log, y_val_log = y_log.iloc[train_idx], y_log.iloc[val_idx]
    y_train_orig, y_val_orig = y.iloc[train_idx], y.iloc[val_idx]
    
    # CatBoost训练
    cat_model = CatBoostRegressor(**cat_params)
    cat_model.fit(X_train, y_train_log, eval_set=(X_val, y_val_log), use_best_model=True)
    
    cat_train_pred = np.expm1(cat_model.predict(X_train))
    cat_val_pred = np.expm1(cat_model.predict(X_val))
    cat_train_pred = np.maximum(cat_train_pred, 0)
    cat_val_pred = np.maximum(cat_val_pred, 0)
    
    cat_train_mae = mean_absolute_error(y_train_orig, cat_train_pred)
    cat_val_mae = mean_absolute_error(y_val_orig, cat_val_pred)
    cat_train_maes.append(cat_train_mae)
    cat_val_maes.append(cat_val_mae)
    
    oof_cat[val_idx] = cat_val_pred
    test_cat += np.maximum(np.expm1(cat_model.predict(X_test)), 0) / n_folds
    
    # LightGBM训练
    lgb_train_mae_str = "-"
    lgb_val_mae_str = "-"
    
    if HAS_LGB:
        lgb_params = {
            'objective': 'regression_l1',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'learning_rate': 0.02,
            'num_leaves': 128,
            'max_depth': 8,
            'min_data_in_leaf': 20,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        lgb_train_data = lgb.Dataset(X_train, y_train_log)
        lgb_val_data = lgb.Dataset(X_val, y_val_log)
        
        lgb_model = lgb.train(
            lgb_params,
            lgb_train_data,
            num_boost_round=15000,
            valid_sets=[lgb_val_data],
            callbacks=[lgb.early_stopping(500), lgb.log_evaluation(0)]
        )
        
        lgb_train_pred = np.expm1(lgb_model.predict(X_train))
        lgb_val_pred = np.expm1(lgb_model.predict(X_val))
        lgb_train_pred = np.maximum(lgb_train_pred, 0)
        lgb_val_pred = np.maximum(lgb_val_pred, 0)
        
        lgb_train_mae = mean_absolute_error(y_train_orig, lgb_train_pred)
        lgb_val_mae = mean_absolute_error(y_val_orig, lgb_val_pred)
        lgb_train_maes.append(lgb_train_mae)
        lgb_val_maes.append(lgb_val_mae)
        
        oof_lgb[val_idx] = lgb_val_pred
        test_lgb += np.maximum(np.expm1(lgb_model.predict(X_test)), 0) / n_folds
        
        lgb_train_mae_str = f"{lgb_train_mae:.4f}"
        lgb_val_mae_str = f"{lgb_val_mae:.4f}"
    
    print(f"{fold+1:^6} | {cat_train_mae:^15.4f} | {cat_val_mae:^15.4f} | {lgb_train_mae_str:^12} | {lgb_val_mae_str:^12}")

print("-" * 90)

# ========== 8. 结果汇总 ==========
print("\n" + "=" * 80)
print("[7] 训练结果汇总")
print("=" * 80)

cat_oof_mae = mean_absolute_error(y, oof_cat)
print(f"\nCatBoost:")
print(f"  训练集 MAE: {np.mean(cat_train_maes):.4f} ± {np.std(cat_train_maes):.4f}")
print(f"  验证集 MAE: {np.mean(cat_val_maes):.4f} ± {np.std(cat_val_maes):.4f}")
print(f"  OOF MAE:    {cat_oof_mae:.4f}")

if HAS_LGB:
    lgb_oof_mae = mean_absolute_error(y, oof_lgb)
    print(f"\nLightGBM:")
    print(f"  训练集 MAE: {np.mean(lgb_train_maes):.4f} ± {np.std(lgb_train_maes):.4f}")
    print(f"  验证集 MAE: {np.mean(lgb_val_maes):.4f} ± {np.std(lgb_val_maes):.4f}")
    print(f"  OOF MAE:    {lgb_oof_mae:.4f}")
    
    # 模型融合
    print("\n模型融合 (加权平均)...")
    best_blend = None
    best_mae = float('inf')
    
    for w in np.arange(0.3, 0.8, 0.05):
        blend_oof = w * oof_cat + (1-w) * oof_lgb
        blend_mae = mean_absolute_error(y, blend_oof)
        if blend_mae < best_mae:
            best_mae = blend_mae
            best_blend = w
    
    print(f"  最佳权重: CatBoost={best_blend:.2f}, LightGBM={1-best_blend:.2f}")
    print(f"  融合 OOF MAE: {best_mae:.4f}")
    
    # 使用最佳权重融合测试集预测
    final_preds = best_blend * test_cat + (1-best_blend) * test_lgb
else:
    final_preds = test_cat
    best_mae = cat_oof_mae

# ========== 9. 保存预测 ==========
print("\n[8] 保存预测结果...")

final_preds = np.maximum(final_preds, 0)
submission = pd.DataFrame({
    'SaleID': test_df['SaleID'].astype(int),
    'price': np.round(final_preds).astype(int)
})

submission.to_csv('../data/userd_car_price_price1.csv', index=False)
print(f"已保存到: userd_car_price_price1.csv")
print(f"预测统计: mean={final_preds.mean():.2f}, median={np.median(final_preds):.2f}")

print("\n预测样例:")
print(submission.head(10).to_string())

print("\n" + "=" * 80)
print(f"完成！预期线上得分: {best_mae:.2f}")
print("=" * 80)

