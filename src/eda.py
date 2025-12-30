"""
二手车价格预测 - 数据探索分析 (EDA)

功能说明:
- 数据分布分析
- 缺失值统计
- 训练集vs测试集对比
- 异常值检测
- 特征重要性分析

使用方法:
    python eda.py
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

pd.set_option('display.max_columns', 50)
pd.set_option('display.width', 200)

print("=" * 80)
print("EDA 数据探索分析")
print("=" * 80)

# ========== 1. 检查数据读取 ==========
print("\n" + "=" * 80)
print("[1] 检查数据读取格式")
print("=" * 80)

# 读取原始文件的前几行来检查格式
with open('../data/used_car_train_20200313.csv', 'r') as f:
    print("\n训练集前3行（原始）:")
    for i, line in enumerate(f):
        if i < 3:
            print(f"  行{i}: {line[:200]}...")
        else:
            break

with open('../data/used_car_testA_20200313.csv', 'r') as f:
    print("\n测试集A前3行（原始）:")
    for i, line in enumerate(f):
        if i < 3:
            print(f"  行{i}: {line[:200]}...")
        else:
            break

with open('../data/used_car_testB_20200421.csv', 'r') as f:
    print("\n测试集B前3行（原始）:")
    for i, line in enumerate(f):
        if i < 3:
            print(f"  行{i}: {line[:200]}...")
        else:
            break

# ========== 2. 加载数据 ==========
print("\n" + "=" * 80)
print("[2] 加载数据")
print("=" * 80)

train_df = pd.read_csv('../data/used_car_train_20200313.csv', sep=' ')
test_a_df = pd.read_csv('../data/used_car_testA_20200313.csv', sep=' ')
test_b_df = pd.read_csv('../data/used_car_testB_20200421.csv', sep=' ')
sample_submit = pd.read_csv('../data/used_car_sample_submit.csv')

print(f"\n训练集形状: {train_df.shape}")
print(f"测试集A形状: {test_a_df.shape}")
print(f"测试集B形状: {test_b_df.shape}")
print(f"提交样例形状: {sample_submit.shape}")

print(f"\n训练集SaleID范围: {train_df['SaleID'].min()} - {train_df['SaleID'].max()}")
print(f"测试集A SaleID范围: {test_a_df['SaleID'].min()} - {test_a_df['SaleID'].max()}")
print(f"测试集B SaleID范围: {test_b_df['SaleID'].min()} - {test_b_df['SaleID'].max()}")
print(f"提交样例SaleID范围: {sample_submit['SaleID'].min()} - {sample_submit['SaleID'].max()}")

# ========== 3. 检查提交的预测结果 ==========
print("\n" + "=" * 80)
print("[3] 检查我们提交的预测结果")
print("=" * 80)

our_submit = pd.read_csv('../data/userd_car_price_price1.csv')
print(f"\n我们的提交形状: {our_submit.shape}")
print(f"我们的SaleID范围: {our_submit['SaleID'].min()} - {our_submit['SaleID'].max()}")
print(f"\n预测价格统计:")
print(our_submit['price'].describe())

# ========== 4. 目标变量分析 ==========
print("\n" + "=" * 80)
print("[4] 目标变量 (price) 分析")
print("=" * 80)

print("\n训练集价格统计:")
print(train_df['price'].describe())

print(f"\n价格分布:")
print(f"  最小值: {train_df['price'].min()}")
print(f"  最大值: {train_df['price'].max()}")
print(f"  均值: {train_df['price'].mean():.2f}")
print(f"  中位数: {train_df['price'].median():.2f}")
print(f"  标准差: {train_df['price'].std():.2f}")

# 价格分位数
print(f"\n价格分位数:")
for q in [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
    print(f"  {q*100:.0f}%: {train_df['price'].quantile(q):.0f}")

# 异常值检测
Q1 = train_df['price'].quantile(0.25)
Q3 = train_df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = train_df[(train_df['price'] < lower_bound) | (train_df['price'] > upper_bound)]
print(f"\n价格异常值 (IQR方法):")
print(f"  异常值数量: {len(outliers)} ({len(outliers)/len(train_df)*100:.2f}%)")
print(f"  正常范围: [{lower_bound:.0f}, {upper_bound:.0f}]")

# ========== 5. 特征分布对比 ==========
print("\n" + "=" * 80)
print("[5] 训练集 vs 测试集 特征分布对比")
print("=" * 80)

numeric_cols = ['power', 'kilometer', 'v_0', 'v_1', 'v_2', 'v_3', 'v_4', 'v_5', 
                'v_6', 'v_7', 'v_8', 'v_9', 'v_10', 'v_11', 'v_12', 'v_13', 'v_14']

print("\n数值特征分布对比 (均值):")
print(f"{'特征':>15} {'训练集':>15} {'测试集A':>15} {'测试集B':>15} {'差异A':>15} {'差异B':>15}")
print("-" * 90)
for col in numeric_cols:
    train_mean = train_df[col].mean()
    test_a_mean = test_a_df[col].mean()
    test_b_mean = test_b_df[col].mean()
    diff_a = abs(train_mean - test_a_mean) / (train_mean + 1e-6) * 100
    diff_b = abs(train_mean - test_b_mean) / (train_mean + 1e-6) * 100
    print(f"{col:>15} {train_mean:>15.2f} {test_a_mean:>15.2f} {test_b_mean:>15.2f} {diff_a:>14.2f}% {diff_b:>14.2f}%")

# ========== 6. 分类特征分布 ==========
print("\n" + "=" * 80)
print("[6] 分类特征分布")
print("=" * 80)

cat_cols = ['brand', 'bodyType', 'fuelType', 'gearbox', 'notRepairedDamage']

for col in cat_cols:
    print(f"\n{col} 分布:")
    train_dist = train_df[col].value_counts(normalize=True, dropna=False).head(5)
    print(f"  训练集Top5: {dict(train_dist.round(3))}")

# ========== 7. 缺失值分析 ==========
print("\n" + "=" * 80)
print("[7] 缺失值分析")
print("=" * 80)

print("\n训练集缺失值:")
train_missing = train_df.isnull().sum()
train_missing = train_missing[train_missing > 0]
for col, count in train_missing.items():
    print(f"  {col}: {count} ({count/len(train_df)*100:.2f}%)")

# 特殊值 '-' 在 notRepairedDamage
print(f"\n训练集 notRepairedDamage 特殊值 '-' 数量: {(train_df['notRepairedDamage'] == '-').sum()}")
print(f"测试集A notRepairedDamage 特殊值 '-' 数量: {(test_a_df['notRepairedDamage'] == '-').sum()}")
print(f"测试集B notRepairedDamage 特殊值 '-' 数量: {(test_b_df['notRepairedDamage'] == '-').sum()}")

# ========== 8. 日期特征分析 ==========
print("\n" + "=" * 80)
print("[8] 日期特征分析")
print("=" * 80)

print("\n训练集 regDate 范围:")
print(f"  最小: {train_df['regDate'].min()}")
print(f"  最大: {train_df['regDate'].max()}")

print("\n训练集 creatDate 范围:")
print(f"  最小: {train_df['creatDate'].min()}")
print(f"  最大: {train_df['creatDate'].max()}")

# 检查异常日期
def check_date_format(date_val):
    date_str = str(int(date_val))
    if len(date_str) != 8:
        return 'invalid_length'
    month = int(date_str[4:6])
    day = int(date_str[6:8])
    if month == 0 or month > 12:
        return 'invalid_month'
    if day == 0 or day > 31:
        return 'invalid_day'
    return 'valid'

train_df['regDate_check'] = train_df['regDate'].apply(check_date_format)
print(f"\n训练集 regDate 格式检查:")
print(train_df['regDate_check'].value_counts())

# ========== 9. Power 特征分析 ==========
print("\n" + "=" * 80)
print("[9] Power 特征分析")
print("=" * 80)

print(f"\n训练集 power 统计:")
print(train_df['power'].describe())

print(f"\n异常值:")
print(f"  power=0 数量: {(train_df['power'] == 0).sum()}")
print(f"  power>600 数量: {(train_df['power'] > 600).sum()}")
print(f"  power>1000 数量: {(train_df['power'] > 1000).sum()}")

# ========== 10. 关键发现 ==========
print("\n" + "=" * 80)
print("[10] 关键发现和建议")
print("=" * 80)

print("""
关键发现:
1. 检查是否使用了正确的测试集（TestA vs TestB）
2. 价格分布有较多异常值，可能需要对价格做对数变换
3. 特征中存在缺失值和异常值需要处理
4. 日期特征中存在不合法格式（月份或日期为00）

优化建议:
1. 对价格做 log1p 变换，预测后再 expm1 还原
2. 删除或裁剪极端异常值
3. 增加更多特征工程
4. 使用交叉验证获得更稳定的模型
5. 尝试模型融合
""")

# ========== 11. 验证提交格式 ==========
print("\n" + "=" * 80)
print("[11] 验证提交格式")
print("=" * 80)

print("\n样例提交格式:")
print(sample_submit.head())
print(f"\n样例提交列: {sample_submit.columns.tolist()}")
print(f"样例提交数据类型:\n{sample_submit.dtypes}")

print("\n我们的提交格式:")
print(our_submit.head())
print(f"\n我们的提交列: {our_submit.columns.tolist()}")
print(f"我们的提交数据类型:\n{our_submit.dtypes}")

# 检查SaleID是否匹配
print(f"\n样例SaleID与我们的SaleID是否完全匹配: {(sample_submit['SaleID'] == our_submit['SaleID']).all()}")

print("\n" + "=" * 80)
print("EDA 分析完成!")
print("=" * 80)

