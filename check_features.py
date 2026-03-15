import pandas as pd

# 检查选择的特征列是否存在
try:
    df = pd.read_csv('data/Monday-WorkingHours.pcap_ISCX.csv')
    
    # data_preprocessing.py中选择的特征
    selected_features = [
        ' Flow Duration', ' Destination Port', ' Total Fwd Packets', ' Total Backward Packets',
        'Flow Bytes/s', ' Flow Packets/s', ' Flow IAT Mean',
        ' Flow IAT Std', ' Flow IAT Max', ' Flow IAT Min'
    ]
    
    print("检查选择的特征列:")
    for feature in selected_features:
        exists = feature in df.columns
        print(f"'{feature}': {'存在' if exists else '不存在'}")
    
    # 检查是否有相似的列名
    print("\n所有包含'IAT'的列:")
    iat_columns = [col for col in df.columns if 'IAT' in col]
    for col in iat_columns:
        print(f"'{col}'")
    
    # 检查所有包含'Packet'的列
    print("\n所有包含'Packet'的列:")
    packet_columns = [col for col in df.columns if 'Packet' in col]
    for col in packet_columns[:10]:  # 只显示前10个
        print(f"'{col}'")
    
except Exception as e:
    print(f"错误: {e}")