import pandas as pd

# 检查数据文件中实际可用的特征列
try:
    df = pd.read_csv('data/Tuesday-WorkingHours.pcap_ISCX.csv', nrows=1)
    
    # 列出所有可用的特征列（排除标签列）
    available_features = [col for col in df.columns if col != ' Label']
    
    print("可用的特征列:")
    for i, col in enumerate(available_features):
        print(f"{i}: {col}")
    
    # 选择一些常见的网络流量特征
    print("\n建议使用的特征列:")
    suggested_features = [
        ' Flow Duration', ' Flow Bytes/s', ' Flow Packets/s', 
        ' Flow IAT Mean', ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min',
        ' Destination Port', ' Total Fwd Packets', ' Total Backward Packets'
    ]
    
    for feature in suggested_features:
        if feature in available_features:
            print(f"✓ {feature}")
        else:
            print(f"✗ {feature} (不可用)")
            
except Exception as e:
    print(f"错误: {e}")