import os
import pandas as pd
import numpy as np
import glob
import seaborn as sns
import timeit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier

#用os.chdir()函数切换当前工作目录，然后再读取CSV文件
os.chdir(r'B:\Mine\毕设\数据集\MachineLearningCSV\MachineLearningCVE')  # 这里替换为文件实际所在目录
df = pd.read_csv('Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv')

print(df.head())

#合并数据集
file_list = glob.glob("*.csv")
df_list = [pd.read_csv(f) for f in file_list]
combined_df = pd.concat(df_list, ignore_index=True)

#去除非数值列（如Flow ID,Source IP等）
x = combined_df.select_dtypes(include=[np.number])
print(combined_df.columns)  # 打印所有列名，查看真实列名
y = combined_df[' Label']

#标签分两类:将'BENIGN'转化成0，其他类型转换为1
y = y.apply(lambda x: 0 if x == 'BENIGN' else 1)

#处理缺失值:填充为0
x = x.fillna(0)
x = x.replace([np.inf, -np.inf], 0)

#标准化:使得特征均值为0，方差为1
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

#划分数据集:70%训练，30%测试
x_train, x_test, y_train, y_test = train_test_split(x_scaled, y, test_size=0.2, random_state=42, stratify=y)

print(f"训练集样本数：{len(x_train)}")
print(f"测试集样本数：{len(x_test)}")

#训练时间计时
timer = timeit.default_timer #获取高精度计时器
start_time = timer() #记录开始时间

#训练RandomForest 模型
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(x_train, y_train) #训练模型
end_time = timer() #记录结束时间
train_time = end_time - start_time #计算耗时（单位：秒）

#预测并评估RandomForest
rf_pred = rf.predict(x_test)
print("RandomForest结果:")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("F1-score:", f1_score(y_test, rf_pred))

print("标签分布情况：")
print(y.value_counts())
print(y.value_counts(normalize=True))  # 每个类别的占比

print(f"\n模型训练共花费{train_time:.2f} 秒")#保留两位小数




