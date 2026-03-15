import os
import sys

# 测试数据预处理函数
try:
    from data_preprocessing import load_and_preprocess_data
    print("成功导入data_preprocessing模块")
    
    # 测试数据预处理
    filepath = 'data/Monday-WorkingHours.pcap_ISCX.csv'
    output_dir = 'test_output'
    
    print(f"开始测试数据预处理...")
    print(f"数据文件: {filepath}")
    print(f"输出目录: {output_dir}")
    
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(filepath, output_dir)
    
    print("数据预处理成功完成！")
    print(f"X_train形状: {X_train.shape}")
    print(f"X_val形状: {X_val.shape}")
    print(f"X_test形状: {X_test.shape}")
    print(f"y_train形状: {y_train.shape}")
    print(f"y_val形状: {y_val.shape}")
    print(f"y_test形状: {y_test.shape}")
    
    # 清理测试输出目录
    import shutil
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
        print(f"已清理测试输出目录: {output_dir}")
    
except Exception as e:
    print(f"数据预处理出错: {e}")
    import traceback
    traceback.print_exc()