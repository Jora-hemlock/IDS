import os
import time
import pandas as pd
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# 设置路径并加载数据
os.chdir(r'B:\Mine\毕设\数据集\MachineLearningCSV\MachineLearningCVE')
file_list = glob.glob("*.csv")
df_list = [pd.read_csv(f) for f in file_list]
combined_df = pd.concat(df_list, ignore_index=True)

# 数据预处理
combined_df.columns = combined_df.columns.str.strip()
x = combined_df.select_dtypes(include=[np.number])
y = combined_df['Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)

x = x.fillna(0)
x = x.replace([np.inf, -np.inf], 0)

# 划分数据集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# 标准化
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 构建 DNN 模型
model = Sequential([
    Dense(256, activation='relu', input_shape=(x_train_scaled.shape[1],)),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])

# 训练
print("\n=== Deep Learning (DNN) ===")
start = time.time()
history = model.fit(x_train_scaled, y_train, epochs=10, batch_size=512, validation_split=0.1, verbose=1)
dnn_time = time.time() - start

# 评估
loss, accuracy, auc = model.evaluate(x_test_scaled, y_test, verbose=0)
dnn_pred_prob = model.predict(x_test_scaled).flatten()
dnn_pred = (dnn_pred_prob > 0.5).astype(int)

dnn_acc = accuracy_score(y_test, dnn_pred)
dnn_f1 = f1_score(y_test, dnn_pred)

print(f"DNN Test Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
print(f"DNN F1 Score: {dnn_f1:.4f}")
print(f"DNN 训练时间: {dnn_time:.2f} 秒")
print(classification_report(y_test, dnn_pred))