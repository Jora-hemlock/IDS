import os
import time
import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping

# ==========================
# 1. 数据加载与预处理
# ==========================

# 设置数据文件夹路径 —— 请根据你的实际路径修改！！！
data_dir = r'B:\Mine\毕设\数据集\MachineLearningCSV\MachineLearningCVE'
os.chdir(data_dir)

# 获取所有 CSV 文件
file_list = glob.glob("*.csv")
print(f"共加载 {len(file_list)} 个CSV文件")

# 读取并合并所有 CSV
df_list = [pd.read_csv(f) for f in file_list]
combined_df = pd.concat(df_list, ignore_index=True)

# 去除列名中的空格，并打印列名，检查 'Label' 是否存在
combined_df.columns = combined_df.columns.str.strip()
print("\n所有列名：", combined_df.columns.tolist())  # 👈 请确认 'Label' 列名是否正确

# 检查是否存在 'Label' 列，通常恶意流量不是 'BENIGN'，其他都是攻击
if 'Label' not in combined_df.columns:
    raise KeyError("未找到 'Label' 列，请检查数据中是否包含标签列，列名可能是 'label', 'Class' 等。")

# 提取特征和标签
# 只选择数值型特征（排除非数值，如字符串、IP等）
x = combined_df.select_dtypes(include=[np.number])

# 提取标签列，并将 'BENIGN' 映射为 0（正常），其他为 1（攻击）
y = combined_df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

# 处理缺失值和无穷值
x = x.fillna(0)
x = x.replace([np.inf, -np.inf], 0)

# 划分训练集和测试集（推荐方式：按样本划分，避免数据泄漏）
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 特征标准化（必须分开做，先 fit 训练集，再 transform 测试集）
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# ==========================
# 2. 模型训练与评估
# ==========================

results = {}

# --- 1. RandomForest ---
print("\n=== RandomForest ===")
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
start = time.time()
rf.fit(x_train_scaled, y_train)
rf_time = time.time() - start
rf_pred = rf.predict(x_test_scaled)
results["RF"] = {
    "acc": accuracy_score(y_test, rf_pred),
    "f1": f1_score(y_test, rf_pred),
    "time": rf_time,
    "pred": rf_pred
}
print("RandomForest 分类报告：")
print(classification_report(y_test, rf_pred))

# --- 2. XGBoost ---
print("\n=== XGBoost ===")
xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
start = time.time()
xgb.fit(x_train_scaled, y_train)
xgb_time = time.time() - start
xgb_pred = xgb.predict(x_test_scaled)
results["XGB"] = {
    "acc": accuracy_score(y_test, xgb_pred),
    "f1": f1_score(y_test, xgb_pred),
    "time": xgb_time,
    "pred": xgb_pred
}
print("XGBoost 分类报告：")
print(classification_report(y_test, xgb_pred))

# --- 3. Deep Neural Network (DNN) ---
print("\n=== Deep Learning (DNN) ===")
model = Sequential([
    Dense(512, activation='relu', input_shape=(x_train_scaled.shape[1],)),
    BatchNormalization(),
    Dropout(0.4),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.4),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

start = time.time()
history = model.fit(x_train_scaled, y_train,
                    epochs=15,
                    batch_size=1024,
                    validation_split=0.1,
                    verbose=1,
                    callbacks=[early_stop])
dnn_time = time.time() - start

# 评估 DNN
loss, acc, auc = model.evaluate(x_test_scaled, y_test, verbose=0)
dnn_pred = (model.predict(x_test_scaled) > 0.5).astype(int).flatten()

results["DNN"] = {
    "acc": acc,
    "f1": f1_score(y_test, dnn_pred),
    "time": dnn_time,
    "pred": dnn_pred
}
print(f"DNN 测试集 Accuracy: {acc:.4f}, F1: {f1_score(y_test, dnn_pred):.4f}, AUC: {auc:.4f}")

# ==========================
# 3. 结果可视化
# ==========================

# 混淆矩阵（DNN）
plt.figure(figsize=(6,5))
sns.heatmap(confusion_matrix(y_test, dnn_pred),
            annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title("DNN 混淆矩阵 (Confusion Matrix)")
plt.xlabel("预测值 Predicted")
plt.ylabel("真实值 Actual")
plt.tight_layout()
plt.show()

# 模型性能对比
metrics_df = pd.DataFrame({
    "Model": ["RandomForest", "XGBoost", "DNN"],
    "Accuracy": [results["RF"]["acc"], results["XGB"]["acc"], results["DNN"]["acc"]],
    "F1 Score": [results["RF"]["f1"], results["XGB"]["f1"], results["DNN"]["f1"]],
    "训练时间 (秒)": [results["RF"]["time"], results["XGB"]["time"], results["DNN"]["time"]]
})

# 绘制柱状图
fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# 准确率对比
sns.barplot(x="Model", y="Accuracy", data=metrics_df, ax=ax[0])
ax[0].set_title("模型准确率对比 (Accuracy)")
ax[0].set_ylim(0, 1)

# 训练时间对比
sns.barplot(x="Model", y="训练时间 (秒)", data=metrics_df, ax=ax[1])
ax[1].set_title("模型训练时间对比 (Training Time)")
ax[1].set_yscale('log')  # 时间可能差异大，使用对数刻度更清晰

plt.tight_layout()
plt.show()