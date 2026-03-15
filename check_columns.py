import pandas as pd

# 检查数据文件的列名
try:
    df = pd.read_csv('data/Monday-WorkingHours.pcap_ISCX.csv')
    print("列名:")
    for i, col in enumerate(df.columns[:15]):  # 只显示前15列
        print(f"{i}: '{col}'")
    
    print(f"\n总列数: {len(df.columns)}")
    print(f"是否有'Label'列: {'Label' in df.columns}")
    print(f"是否有' Label'列: {' Label' in df.columns}")
    
    # 检查数据的前几行
    print(f"\n数据形状: {df.shape}")
    print(f"前5行的Label列:")
    if ' Label' in df.columns:
        print(df[' Label'].head())
    elif 'Label' in df.columns:
        print(df['Label'].head())
    
except Exception as e:
    print(f"错误: {e}")