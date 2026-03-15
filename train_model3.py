import os
import time
import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# 设置文件路径（请修改为你的数据目录）
os.chdir(r'B:\Mine\毕设\数据集\MachineLearningCSV\MachineLearningCVE')

# 读取所有 CSV 文件并合并
file_list = glob.glob("*.csv")
df_list = [pd.read_csv(f) for f in file_list]
combined_df = pd.concat(df_list, ignore_index=True)

# 去除非数值列，并处理列名中的空格（重要！）
combined_df.columns = combined_df.columns.str.strip()  # 去掉列名首尾空格
x = combined_df.select_dtypes(include=[np.number])
y = combined_df['Label']  # 注意这里已经去掉了空格

# 将标签转换为二分类：BENIGN -> 0，其他 -> 1
y = y.apply(lambda x: 0 if x == 'BENIGN' else 1)

# 处理缺失值和无穷值
x = x.fillna(0)
x = x.replace([np.inf, -np.inf], 0)

# 划分数据集（先拆分，再标准化，避免数据泄露！）
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 标准化（只在训练集上 fit，然后 transform 测试集）
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# ======================
# 1. RandomForest 模型
# ======================
print("\n=== RandomForest ===")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
start = time.time()
rf.fit(x_train_scaled, y_train)
rf_time = time.time() - start

rf_pred = rf.predict(x_test_scaled)
rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)

print(f"RF Accuracy: {rf_acc:.4f}, F1: {rf_f1:.4f}")
print(f"RF 训练时间: {rf_time:.2f} 秒")
print(classification_report(y_test, rf_pred))

# ======================
# 2. XGBoost 模型
# ======================
print("\n=== XGBoost ===")
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', use_label_encoder=False, n_jobs=-1)
start = time.time()
xgb.fit(x_train_scaled, y_train)
xgb_time = time.time() - start

xgb_pred = xgb.predict(x_test_scaled)
xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_f1 = f1_score(y_test, xgb_pred)

print(f"XGB Accuracy: {xgb_acc:.4f}, F1: {xgb_f1:.4f}")
print(f"XGB 训练时间: {xgb_time:.2f} 秒")
print(classification_report(y_test, xgb_pred))