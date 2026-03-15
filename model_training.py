# 模型训练模块
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, recall_score
import os
import time
import numpy as np

def train_model(model, device, train_loader, val_loader, optimizer, criterion, epochs, model_name, output_dir='output'):
    """训练普通模型"""
    os.makedirs(output_dir, exist_ok=True)
    
    train_losses = []
    val_accuracies = []
    
    print(f"开始训练 {model_name}...")
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target.view(-1, 1))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_loss = running_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # 验证集评估
        val_acc, val_f1, val_rec = evaluate_model(model, device, val_loader)
        val_accuracies.append(val_acc)
        
        print(f'Epoch {epoch}/{epochs} - Loss: {avg_loss:.6f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}')
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # 保存模型
    model_path = os.path.join(output_dir, f'{model_name}_model.pth')
    torch.save(model.state_dict(), model_path)
    
    # 保存训练历史
    import numpy as np
    np.save(os.path.join(output_dir, f'{model_name}_train_losses.npy'), train_losses)
    np.save(os.path.join(output_dir, f'{model_name}_val_accuracies.npy'), val_accuracies)
    
    print(f"{model_name} 训练完成！训练耗时: {training_time:.2f}秒")
    print(f"模型已保存到: {model_path}")
    return train_losses, val_accuracies, training_time

def adversarial_training(model, device, train_loader, val_loader, optimizer, criterion, epsilon, epochs, model_name, output_dir='output'):
    """对抗训练 - 基于FGSM的对抗性防御模型"""
    os.makedirs(output_dir, exist_ok=True)
    
    from model_definitions import generate_adversarial_samples
    
    train_losses = []
    val_accuracies = []
    
    print(f"开始对抗训练 {model_name}...")
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # 原始样本训练
            optimizer.zero_grad()
            output = model(data)
            loss_orig = criterion(output, target.view(-1, 1))
            loss_orig.backward()
            optimizer.step()
            total_loss += loss_orig.item()

            # 对抗样本训练
            adv_data = generate_adversarial_samples(model, device, data, target, epsilon)
            optimizer.zero_grad()
            output_adv = model(adv_data)
            loss_adv = criterion(output_adv, target.view(-1, 1))
            loss_adv.backward()
            optimizer.step()
            total_loss += loss_adv.item()

        avg_loss = total_loss / (2 * len(train_loader))
        train_losses.append(avg_loss)
        
        # 验证集评估
        val_acc, val_f1, val_rec = evaluate_model(model, device, val_loader)
        val_accuracies.append(val_acc)
        
        print(f'Epoch {epoch}/{epochs} - Avg Loss: {avg_loss:.6f}, Val Acc: {val_acc:.4f}')
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # 保存模型
    model_path = os.path.join(output_dir, f'{model_name}_model.pth')
    torch.save(model.state_dict(), model_path)
    
    # 保存训练历史
    import numpy as np
    np.save(os.path.join(output_dir, f'{model_name}_train_losses.npy'), train_losses)
    np.save(os.path.join(output_dir, f'{model_name}_val_accuracies.npy'), val_accuracies)
    
    print(f"对抗训练完成！训练耗时: {training_time:.2f}秒")
    print(f"模型已保存到: {model_path}")
    return train_losses, val_accuracies, training_time

def dual_defense_training(model, device, train_loader, val_loader, optimizer, criterion, epsilon, epochs, model_name, output_dir='output'):
    """双重防御训练 - Transformer + FGSM的双重防御模型"""
    os.makedirs(output_dir, exist_ok=True)
    
    from model_definitions import generate_adversarial_samples
    
    train_losses = []
    val_accuracies = []
    
    print(f"开始双重防御训练 {model_name}...")
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # 重构损失函数：结合原始样本和对抗样本的联合训练
            optimizer.zero_grad()
            
            # 原始样本前向传播
            output_orig = model(data)
            loss_orig = criterion(output_orig, target.view(-1, 1))
            
            # 生成对抗样本
            adv_data = generate_adversarial_samples(model, device, data, target, epsilon)
            
            # 对抗样本前向传播
            output_adv = model(adv_data)
            loss_adv = criterion(output_adv, target.view(-1, 1))
            
            # 双重防御损失：原始损失 + 对抗损失 + 一致性损失
            consistency_loss = nn.MSELoss()(output_orig, output_adv)
            
            # 联合损失函数
            total_batch_loss = loss_orig + loss_adv + 0.1 * consistency_loss
            total_batch_loss.backward()
            
            optimizer.step()
            total_loss += total_batch_loss.item()

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # 验证集评估
        val_acc, val_f1, val_rec = evaluate_model(model, device, val_loader)
        val_accuracies.append(val_acc)
        
        print(f'Epoch {epoch}/{epochs} - Dual Loss: {avg_loss:.6f}, Val Acc: {val_acc:.4f}')
    
    end_time = time.time()
    training_time = end_time - start_time
    
    # 保存模型
    model_path = os.path.join(output_dir, f'{model_name}_model.pth')
    torch.save(model.state_dict(), model_path)
    
    # 保存训练历史
    import numpy as np
    np.save(os.path.join(output_dir, f'{model_name}_train_losses.npy'), train_losses)
    np.save(os.path.join(output_dir, f'{model_name}_val_accuracies.npy'), val_accuracies)
    
    print(f"双重防御训练完成！训练耗时: {training_time:.2f}秒")
    print(f"模型已保存到: {model_path}")
    return train_losses, val_accuracies, training_time

def evaluate_model(model, device, test_loader):
    """评估模型"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = (output > 0.5).float().cpu().numpy()
            all_preds.extend(pred.flatten())
            all_targets.extend(target.cpu().numpy().flatten())
    
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds)
    
    return acc, f1, rec