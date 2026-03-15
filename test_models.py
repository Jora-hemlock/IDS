import torch
import numpy as np

# 测试模型定义
try:
    from model_definitions import NormalDefenseModel, AdversarialDefenseModel, DualDefenseModel
    print("成功导入模型定义模块")
    
    # 创建测试数据
    batch_size = 32
    input_dim = 10  # 与数据预处理的特征维度一致
    
    X_test = np.random.randn(batch_size, input_dim).astype(np.float32)
    y_test = np.random.randint(0, 2, (batch_size, 1)).astype(np.float32)
    
    # 转换为PyTorch张量
    X_tensor = torch.tensor(X_test)
    y_tensor = torch.tensor(y_test)
    
    print(f"测试数据形状: X={X_tensor.shape}, y={y_tensor.shape}")
    
    # 测试普通防御模型
    print("\n测试普通防御模型...")
    model_normal = NormalDefenseModel(input_dim)
    output_normal = model_normal(X_tensor)
    print(f"普通模型输出形状: {output_normal.shape}")
    
    # 测试对抗防御模型
    print("\n测试对抗防御模型...")
    model_adv = AdversarialDefenseModel(input_dim)
    output_adv = model_adv(X_tensor)
    print(f"对抗模型输出形状: {output_adv.shape}")
    
    # 测试双重防御模型
    print("\n测试双重防御模型...")
    model_dual = DualDefenseModel(input_dim)
    output_dual = model_dual(X_tensor)
    print(f"双重模型输出形状: {output_dual.shape}")
    
    # 测试损失函数
    criterion = torch.nn.BCELoss()
    loss_normal = criterion(output_normal, y_tensor)
    loss_adv = criterion(output_adv, y_tensor)
    loss_dual = criterion(output_dual, y_tensor)
    
    print(f"\n损失函数测试:")
    print(f"普通模型损失: {loss_normal.item():.4f}")
    print(f"对抗模型损失: {loss_adv.item():.4f}")
    print(f"双重模型损失: {loss_dual.item():.4f}")
    
    print("\n所有模型测试通过！")
    
except Exception as e:
    print(f"模型测试出错: {e}")
    import traceback
    traceback.print_exc()