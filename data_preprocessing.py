# 数据预处理模块
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import os

def load_and_preprocess_data(filepath, output_dir='output'):
    """
    加载并预处理数据
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据集
    print("正在加载数据...")
    df = pd.read_csv(filepath)
    
    # 数据清洗
    print("正在进行数据清洗...")
    df = df[~(df == -1).any(axis=1)]  # 移除无效样本
    df[' Label'] = df[' Label'].apply(lambda x: 0 if x == 'BENIGN' else 1)  # 标签编码
    
    # 特征工程
    selected_features = [
        ' Flow Duration', ' Destination Port', ' Total Fwd Packets', ' Total Backward Packets',
        'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean',
        ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min'
    ]
    X = df[selected_features].values
    y = df[' Label'].values
    
    # 处理无穷大和过大值
    X = np.nan_to_num(X, nan=0.0, posinf=np.finfo(np.float64).max, neginf=np.finfo(np.float64).min)
    
    # 归一化处理
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 数据分割
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    # 保存预处理后的数据
    print("正在保存预处理后的数据...")
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    # 保存数据统计信息
    data_stats = {
        '训练集大小': X_train.shape[0],
        '验证集大小': X_val.shape[0],
        '测试集大小': X_test.shape[0],
        '特征维度': X_train.shape[1],
        '良性样本比例': np.mean(y_train == 0),
        '恶意样本比例': np.mean(y_train == 1)
    }
    
    with open(os.path.join(output_dir, 'data_statistics.txt'), 'w') as f:
        for key, value in data_stats.items():
            f.write(f"{key}: {value}\n")
    
    print("数据预处理完成！")
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"验证集大小: {X_val.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print(f"特征维度: {X_train.shape[1]}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    # 单独运行数据预处理
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(
        'data/Tuesday-WorkingHours.pcap_ISCX.csv'
    )