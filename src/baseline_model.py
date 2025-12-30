"""
二手车价格预测 - 基线模型 (V1)

功能说明:
- 基础特征工程和预处理
- CatBoost单模型训练
- 简单train/val划分
- 无价格log变换

注意: 此版本使用TestA，实际比赛使用TestB
线上得分: 6601 (MAE) - 因使用错误测试集

使用方法:
    python baseline_model.py
"""

import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 设置显示选项
pd.set_option('display.max_columns', 50)

print("=" * 60)
print("二手车价格预测项目 - CatBoost模型")
print("=" * 60)

# ========== 1. 数据加载 ==========
print("\n[1] 加载数据...")

# 训练数据（空格分隔）
train_df = pd.read_csv('../data/used_car_train_20200313.csv', sep=' ')
# 测试数据A（空格分隔）
test_df = pd.read_csv('../data/used_car_testA_20200313.csv', sep=' ')

print(f"训练集大小: {train_df.shape}")
print(f"测试集大小: {test_df.shape}")

# ========== 2. 数据探索 ==========
print("\n[2] 数据探索...")
print("\n训练集列名:")
print(train_df.columns.tolist())

print("\n训练集缺失值统计:")
print(train_df.isnull().sum()[train_df.isnull().sum() > 0])

print("\n训练集数据类型:")
print(train_df.dtypes)

# ========== 3. 数据预处理 ==========
print("\n[3] 数据预处理...")

def preprocess_data(df, is_train=True):
    """数据预处理函数"""
    df = df.copy()
    
    # 3.1 处理 notRepairedDamage 列的特殊值 '-'
    # 将 '-' 替换为 NaN，然后转换为数值类型
    df['notRepairedDamage'] = df['notRepairedDamage'].replace('-', np.nan)
    df['notRepairedDamage'] = pd.to_numeric(df['notRepairedDamage'], errors='coerce')
    
    # 3.2 处理日期格式异常（如 19970004 等不合法日期）
    def fix_date(date_val):
        """修复异常日期格式"""
        if pd.isna(date_val):
            return np.nan
        date_str = str(int(date_val))
        if len(date_str) == 8:
            year = date_str[:4]
            month = date_str[4:6]
            day = date_str[6:8]
            # 修复月份
            if month == '00':
                month = '01'
            # 修复日期
            if day == '00':
                day = '01'
            return int(year + month + day)
        return date_val
    
    df['regDate'] = df['regDate'].apply(fix_date)
    df['creatDate'] = df['creatDate'].apply(fix_date)
    
    # 3.3 创建衍生特征：使用天数差
    def date_to_days(date_val):
        """将日期转换为天数（从1900年开始）"""
        if pd.isna(date_val):
            return np.nan
        date_str = str(int(date_val))
        if len(date_str) == 8:
            try:
                year = int(date_str[:4])
                month = int(date_str[4:6])
                day = int(date_str[6:8])
                # 简化计算：假设每月30天，每年365天
                return year * 365 + month * 30 + day
            except:
                return np.nan
        return np.nan
    
    df['regDate_days'] = df['regDate'].apply(date_to_days)
    df['creatDate_days'] = df['creatDate'].apply(date_to_days)
    
    # 核心衍生特征：汽车使用天数 (creatDate - regDate)
    df['used_days'] = df['creatDate_days'] - df['regDate_days']
    
    # 3.4 从日期中提取年、月特征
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
            if month == 0:
                month = 1
            return month
        return np.nan
    
    df['regDate_year'] = df['regDate'].apply(extract_year)
    df['regDate_month'] = df['regDate'].apply(extract_month)
    df['creatDate_year'] = df['creatDate'].apply(extract_year)
    df['creatDate_month'] = df['creatDate'].apply(extract_month)
    
    # 3.5 车龄（年）
    df['car_age'] = df['creatDate_year'] - df['regDate_year']
    
    # 3.6 处理 power 异常值
    df['power'] = df['power'].clip(0, 600)
    
    # 3.7 创建额外特征
    # 平均每年行驶公里数
    df['km_per_year'] = df['kilometer'] / (df['car_age'] + 1)
    
    # 功率/公里数 比率
    df['power_km_ratio'] = df['power'] / (df['kilometer'] + 1)
    
    return df

# 预处理训练集和测试集
train_df = preprocess_data(train_df, is_train=True)
test_df = preprocess_data(test_df, is_train=False)

print("预处理完成!")
print(f"\n新增特征: used_days, car_age, regDate_year, regDate_month, creatDate_year, creatDate_month, km_per_year, power_km_ratio")

# ========== 4. 特征工程 ==========
print("\n[4] 特征工程...")

# 定义特征列
# 排除的列：SaleID（ID列）, price（目标列）, regDate和creatDate（已衍生）, name（高基数脱敏）
exclude_cols = ['SaleID', 'price', 'regDate', 'creatDate', 'regDate_days', 'creatDate_days']
feature_cols = [col for col in train_df.columns if col not in exclude_cols]

print(f"使用的特征列 ({len(feature_cols)}个):")
print(feature_cols)

# 目标变量
target_col = 'price'

# ========== 5. 处理缺失值 ==========
print("\n[5] 处理缺失值...")

def fill_missing_values(train, test, feature_cols):
    """使用训练集的中位数填充缺失值"""
    for col in feature_cols:
        if train[col].isnull().any() or test[col].isnull().any():
            # 使用训练集的中位数
            median_val = train[col].median()
            train[col] = train[col].fillna(median_val)
            test[col] = test[col].fillna(median_val)
            print(f"  - {col}: 用中位数 {median_val:.2f} 填充")
    return train, test

train_df, test_df = fill_missing_values(train_df, test_df, feature_cols)

print("\n缺失值处理完成!")

# 准备训练数据
X = train_df[feature_cols]
y = train_df[target_col]
X_test = test_df[feature_cols]

print(f"\n训练集特征形状: {X.shape}")
print(f"测试集特征形状: {X_test.shape}")

# ========== 6. 定义分类特征 ==========
print("\n[6] 定义分类特征...")

# CatBoost可以自动处理分类特征
cat_features = ['model', 'brand', 'bodyType', 'fuelType', 'gearbox', 
                'notRepairedDamage', 'regionCode', 'seller', 'offerType',
                'regDate_month', 'creatDate_month']

# 确保分类特征为整数类型
for col in cat_features:
    if col in X.columns:
        X[col] = X[col].fillna(-1).astype(int)
        X_test[col] = X_test[col].fillna(-1).astype(int)

# 获取分类特征的索引
cat_feature_indices = [X.columns.tolist().index(col) for col in cat_features if col in X.columns]
print(f"分类特征: {cat_features}")
print(f"分类特征索引: {cat_feature_indices}")

# ========== 7. 模型训练 ==========
print("\n[7] CatBoost模型训练...")

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"训练集大小: {X_train.shape}")
print(f"验证集大小: {X_val.shape}")

# CatBoost 模型参数
catboost_params = {
    'iterations': 5000,
    'learning_rate': 0.05,
    'depth': 8,
    'l2_leaf_reg': 3,
    'loss_function': 'MAE',  # 使用MAE作为损失函数
    'eval_metric': 'MAE',
    'random_seed': 42,
    'verbose': 500,
    'early_stopping_rounds': 200,
    'cat_features': cat_feature_indices
}

print("\n模型参数:")
for k, v in catboost_params.items():
    if k != 'cat_features':
        print(f"  {k}: {v}")

# 训练模型
print("\n开始训练...")
model = CatBoostRegressor(**catboost_params)
model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)

# 验证集评估
y_val_pred = model.predict(X_val)
val_mae = mean_absolute_error(y_val, y_val_pred)
print(f"\n验证集 MAE: {val_mae:.4f}")

# ========== 8. 特征重要性 ==========
print("\n[8] 特征重要性 Top 15:")
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.get_feature_importance()
}).sort_values('importance', ascending=False)

print(feature_importance.head(15).to_string())

# ========== 9. 生成预测结果 ==========
print("\n[9] 生成预测结果...")

# 使用完整训练集重新训练模型
print("使用完整训练集重新训练模型...")
final_model = CatBoostRegressor(**{k: v for k, v in catboost_params.items() if k != 'early_stopping_rounds'})
final_model.set_params(iterations=model.get_best_iteration())
final_model.fit(X, y, verbose=500)

# 预测测试集
y_test_pred = final_model.predict(X_test)

# 确保预测值为正数
y_test_pred = np.maximum(y_test_pred, 0)

# 创建提交文件
submission = pd.DataFrame({
    'SaleID': test_df['SaleID'].astype(int),
    'price': y_test_pred.round().astype(int)
})

# 保存结果
output_file = '../data/userd_car_price_price1.csv'
submission.to_csv(output_file, index=False)

print(f"\n预测结果已保存到: {output_file}")
print(f"提交文件形状: {submission.shape}")
print("\n预测结果预览:")
print(submission.head(10).to_string())

# ========== 10. 结果统计 ==========
print("\n[10] 预测结果统计:")
print(f"  预测价格最小值: {y_test_pred.min():.2f}")
print(f"  预测价格最大值: {y_test_pred.max():.2f}")
print(f"  预测价格均值: {y_test_pred.mean():.2f}")
print(f"  预测价格中位数: {np.median(y_test_pred):.2f}")

print("\n" + "=" * 60)
print("预测完成!")
print("=" * 60)
