import pandas as pd

# 检查数据文件结构
try:
    df = pd.read_csv('data/Tuesday-WorkingHours.pcap_ISCX.csv', nrows=1)
    print("列名:")
    print(df.columns.tolist())
    print("\n前几行数据:")
    print(df.head())
except Exception as e:
    print(f"错误: {e}")