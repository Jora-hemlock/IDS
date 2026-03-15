# 鲁棒性评估测试脚本
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# 导入自定义模块
from data_preprocessing import load_and_preprocess_data
from model_definitions import NormalDefenseModel, AdversarialDefenseModel, DualDefenseModel
from robustness_evaluation import evaluate_robustness_multiple_models

def quick_robustness_test():
    """快速鲁棒性测试"""
    print("=== 快速鲁棒性测试 ===")
    
    # 使用较小的数据集进行测试
    dataset_file = os.path.join('data', 'Monday-WorkingHours.pcap_ISCX.csv')
    
    if not os.path.exists(dataset_file):
        print(f"错误: 数据文件不存在: {dataset_file}")
        return
    
    # 1. 数据预处理
    print("加载数据...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(dataset_file)
    
    # 使用较小的测试集进行快速测试
    test_size = min(1000, len(X_test))
    X_test_small = X_test[:test_size]
    y_test_small = y_test[:test_size]
    
    test_dataset = TensorDataset(X_test_small, y_test_small)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    print(f"测试样本数量: {test_size}")
    
    # 2. 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 3. 创建简单的模型进行测试
    input_dim = X_train.shape[1]
    
    # 创建未训练的模型（仅用于测试功能）
    models = {
        'Test_Normal': NormalDefenseModel(input_dim).to(device),
        'Test_Adversarial': AdversarialDefenseModel(input_dim).to(device),
        'Test_Dual': DualDefenseModel(input_dim).to(device)
    }
    
    # 设置为评估模式
    for model in models.values():
        model.eval()
    
    # 4. 快速鲁棒性评估
    print("\n开始鲁棒性评估...")
    robustness_results = evaluate_robustness_multiple_models(
        models, device, test_loader, 
        attack_types=['fgsm'],  # 仅测试FGSM以节省时间
        epsilon=0.05  # 使用较小的扰动
    )
    
    print("\n=== 测试完成 ===")
    print("鲁棒性评估功能正常工作！")
    
    return robustness_results

if __name__ == "__main__":
    import os
    quick_robustness_test()