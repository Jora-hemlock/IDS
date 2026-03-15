#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化完整流程测试
"""
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
import shutil

def test_complete_training_flow():
    """测试完整的训练流程"""
    try:
        print("=== 开始完整流程测试 ===")
        
        # 导入所有模块
        from data_preprocessing import load_and_preprocess_data
        from model_definitions import NormalDefenseModel, AdversarialDefenseModel, DualDefenseModel
        from model_training import train_model, adversarial_training, dual_defense_training, evaluate_model
        
        print("OK 所有模块导入成功")
        
        # 参数配置（使用小参数进行快速测试）
        BATCH_SIZE = 32  # 小批次
        EPOCHS = 2       # 少轮次
        EPSILON = 0.01
        output_dir = 'test_complete_output'
        
        # 清理并创建输出目录
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        os.makedirs(output_dir)
        
        # 设备配置
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"OK 使用设备: {device}")
        
        # 1. 数据预处理
        print("\n=== 阶段1: 数据预处理 ===")
        filepath = 'data/Monday-WorkingHours.pcap_ISCX.csv'
        X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(filepath, output_dir)
        print("OK 数据预处理完成")
        
        # 2. 创建数据加载器（使用更小的数据集进行测试）
        print("\n=== 阶段2: 创建数据加载器 ===")
        # 只使用前1000个样本进行快速测试
        train_size = min(1000, len(X_train))
        val_size = min(200, len(X_val))
        test_size = min(200, len(X_test))
        
        train_dataset = TensorDataset(
            torch.tensor(X_train[:train_size], dtype=torch.float32),
            torch.tensor(y_train[:train_size], dtype=torch.float32).unsqueeze(1)
        )
        val_dataset = TensorDataset(
            torch.tensor(X_val[:val_size], dtype=torch.float32),
            torch.tensor(y_val[:val_size], dtype=torch.float32).unsqueeze(1)
        )
        test_dataset = TensorDataset(
            torch.tensor(X_test[:test_size], dtype=torch.float32),
            torch.tensor(y_test[:test_size], dtype=torch.float32).unsqueeze(1)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        print(f"OK 数据加载器创建完成 (训练:{train_size}, 验证:{val_size}, 测试:{test_size})")
        
        # 3. 模型实例化
        print("\n=== 阶段3: 模型初始化 ===")
        input_dim = X_train.shape[1]
        
        model_normal = NormalDefenseModel(input_dim).to(device)
        model_adv = AdversarialDefenseModel(input_dim).to(device)
        model_dual = DualDefenseModel(input_dim).to(device)
        
        optimizer_normal = optim.Adam(model_normal.parameters(), lr=0.001)
        optimizer_adv = optim.Adam(model_adv.parameters(), lr=0.001)
        optimizer_dual = optim.Adam(model_dual.parameters(), lr=0.001)
        
        criterion = nn.BCELoss()
        print("OK 模型初始化完成")
        
        # 4. 训练普通防御模型
        print("\n=== 阶段4: 训练普通防御模型 ===")
        normal_losses, normal_val_acc, normal_time = train_model(
            model_normal, device, train_loader, val_loader, 
            optimizer_normal, criterion, EPOCHS, 'normal_defense', output_dir
        )
        print(f"OK 普通防御模型训练完成 (耗时: {normal_time:.2f}秒)")
        
        # 5. 训练对抗防御模型
        print("\n=== 阶段5: 训练对抗防御模型 ===")
        adv_losses, adv_val_acc, adv_time = adversarial_training(
            model_adv, device, train_loader, val_loader,
            optimizer_adv, criterion, EPSILON, EPOCHS, 'adversarial_defense', output_dir
        )
        print(f"OK 对抗防御模型训练完成 (耗时: {adv_time:.2f}秒)")
        
        # 6. 训练双重防御模型
        print("\n=== 阶段6: 训练双重防御模型 ===")
        dual_losses, dual_val_acc, dual_time = dual_defense_training(
            model_dual, device, train_loader, val_loader,
            optimizer_dual, criterion, EPSILON, EPOCHS, 'dual_defense', output_dir
        )
        print(f"OK 双重防御模型训练完成 (耗时: {dual_time:.2f}秒)")
        
        # 7. 模型评估
        print("\n=== 阶段7: 模型评估 ===")
        normal_acc, normal_f1, normal_rec = evaluate_model(model_normal, device, test_loader)
        adv_acc, adv_f1, adv_rec = evaluate_model(model_adv, device, test_loader)
        dual_acc, dual_f1, dual_rec = evaluate_model(model_dual, device, test_loader)
        
        print(f"OK 模型评估完成")
        print(f"  普通模型 - 准确率: {normal_acc:.4f}, F1: {normal_f1:.4f}, 召回率: {normal_rec:.4f}")
        print(f"  对抗模型 - 准确率: {adv_acc:.4f}, F1: {adv_f1:.4f}, 召回率: {adv_rec:.4f}")
        print(f"  双重模型 - 准确率: {dual_acc:.4f}, F1: {dual_f1:.4f}, 召回率: {dual_rec:.4f}")
        
        print("\n=== 完整流程测试成功！ ===")
        
        # 清理测试输出目录
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
            print(f"OK 已清理测试输出目录")
        
        return True
        
    except Exception as e:
        print(f"\nERROR 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_complete_training_flow()
    if success:
        print("\nSUCCESS 所有测试通过！batch_training_main.py应该可以正常运行。")
    else:
        print("\nFAILED 测试失败，需要修复问题。")