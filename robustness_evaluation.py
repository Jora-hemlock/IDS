# 鲁棒性评估模块
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import accuracy_score
import os

def generate_fgsm_attack(model, device, data, target, epsilon=0.1):
    """生成FGSM对抗样本"""
    data.requires_grad = True
    output = model(data)
    loss = nn.BCELoss()(output, target.view(-1, 1))
    
    model.zero_grad()
    loss.backward()
    
    # 生成对抗样本
    data_grad = data.grad.data
    sign_data_grad = data_grad.sign()
    perturbed_data = data + epsilon * sign_data_grad
    
    # 确保对抗样本在有效范围内
    perturbed_data = torch.clamp(perturbed_data, 0, 1)
    
    return perturbed_data

def generate_pgd_attack(model, device, data, target, epsilon=0.1, alpha=0.01, iters=10):
    """生成PGD对抗样本"""
    perturbed_data = data.clone().detach()
    perturbed_data.requires_grad = True
    
    for _ in range(iters):
        output = model(perturbed_data)
        loss = nn.BCELoss()(output, target.view(-1, 1))
        
        model.zero_grad()
        loss.backward()
        
        data_grad = perturbed_data.grad.data
        perturbed_data = perturbed_data + alpha * data_grad.sign()
        
        # 投影到epsilon球内
        perturbed_data = torch.clamp(perturbed_data, data - epsilon, data + epsilon)
        perturbed_data = torch.clamp(perturbed_data, 0, 1)
        perturbed_data = perturbed_data.detach().clone()
        perturbed_data.requires_grad = True
    
    return perturbed_data

def generate_cw_attack(model, device, data, target, c=1, kappa=0, max_iter=100, learning_rate=0.01, epsilon=0.1):
    """生成C&W对抗样本"""
    data.requires_grad = True
    delta = torch.zeros_like(data, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    
    for _ in range(max_iter):
        perturbed_data = data + delta
        perturbed_data = torch.clamp(perturbed_data, 0, 1)
        
        output = model(perturbed_data)
        
        # C&W损失函数
        target = target.view(-1, 1)
        correct_logit = output[target == 1]
        wrong_logit = output[target == 0]
        
        if len(correct_logit) > 0 and len(wrong_logit) > 0:
            loss = -torch.min(correct_logit - wrong_logit + kappa, torch.tensor(0.0)).mean()
            loss += c * torch.norm(delta, p=2)
        else:
            loss = c * torch.norm(delta, p=2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        delta.data = torch.clamp(delta, -epsilon, epsilon)
    
    return perturbed_data

def evaluate_robustness(model, device, test_loader, attack_types=['fgsm', 'pgd', 'cw'], epsilon=0.1):
    """
    评估模型鲁棒性
    
    Args:
        model: 要评估的模型
        device: 计算设备
        test_loader: 测试数据加载器
        attack_types: 攻击类型列表 ['fgsm', 'pgd', 'cw']
        epsilon: 对抗扰动强度
    
    Returns:
        robustness_results: 鲁棒性评估结果
    """
    model.eval()
    
    # 首先评估干净样本准确率
    clean_correct = 0
    clean_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = (output > 0.5).float()
            clean_correct += (pred.flatten() == target).sum().item()
            clean_total += target.size(0)
    
    clean_accuracy = clean_correct / clean_total
    
    robustness_results = {
        'clean_accuracy': clean_accuracy,
        'attack_results': {}
    }
    
    # 对每种攻击类型进行评估
    for attack_type in attack_types:
        print(f"正在评估 {attack_type.upper()} 攻击下的鲁棒性...")
        
        adversarial_correct = 0
        adversarial_total = 0
        successful_attacks = 0
        
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            # 生成对抗样本
            if attack_type == 'fgsm':
                perturbed_data = generate_fgsm_attack(model, device, data, target, epsilon)
            elif attack_type == 'pgd':
                perturbed_data = generate_pgd_attack(model, device, data, target, epsilon)
            elif attack_type == 'cw':
                perturbed_data = generate_cw_attack(model, device, data, target, c=epsilon)
            else:
                continue
            
            # 评估对抗样本
            with torch.no_grad():
                output = model(perturbed_data)
                pred = (output > 0.5).float()
                
                # 计算对抗样本准确率
                adversarial_correct += (pred.flatten() == target).sum().item()
                adversarial_total += target.size(0)
                
                # 计算攻击成功率（预测错误即为攻击成功）
                successful_attacks += (pred.flatten() != target).sum().item()
        
        # 计算鲁棒性指标
        adversarial_accuracy = adversarial_correct / adversarial_total
        attack_success_rate = successful_attacks / adversarial_total
        robustness = adversarial_accuracy / clean_accuracy if clean_accuracy > 0 else 0
        
        robustness_results['attack_results'][attack_type] = {
            'adversarial_accuracy': adversarial_accuracy,
            'attack_success_rate': attack_success_rate,
            'robustness': robustness
        }
        
        print(f"  {attack_type.upper()} 攻击结果:")
        print(f"    对抗样本准确率: {adversarial_accuracy:.4f}")
        print(f"    攻击成功率: {attack_success_rate:.4f}")
        print(f"    鲁棒性: {robustness:.4f}")
    
    return robustness_results

def evaluate_robustness_multiple_models(models_dict, device, test_loader, attack_types=['fgsm', 'pgd', 'cw'], epsilon=0.1):
    """
    评估多个模型的鲁棒性
    
    Args:
        models_dict: 模型字典 {model_name: model}
        device: 计算设备
        test_loader: 测试数据加载器
        attack_types: 攻击类型列表
        epsilon: 对抗扰动强度
    
    Returns:
        all_results: 所有模型的鲁棒性评估结果
    """
    all_results = {}
    
    for model_name, model in models_dict.items():
        print(f"\n{'='*50}")
        print(f"评估模型: {model_name}")
        print(f"{'='*50}")
        
        results = evaluate_robustness(model, device, test_loader, attack_types, epsilon)
        all_results[model_name] = results
    
    # 保存结果
    save_robustness_results(all_results)
    
    return all_results

def save_robustness_results(results, output_dir='output'):
    """保存鲁棒性评估结果"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    results_file = os.path.join(output_dir, 'robustness_evaluation_results.txt')
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("模型鲁棒性评估结果\n")
        f.write("="*60 + "\n\n")
        
        for model_name, model_results in results.items():
            f.write(f"模型: {model_name}\n")
            f.write("-" * 40 + "\n")
            f.write(f"干净样本准确率: {model_results['clean_accuracy']:.4f}\n\n")
            
            f.write("对抗攻击评估结果:\n")
            for attack_type, attack_results in model_results['attack_results'].items():
                f.write(f"  {attack_type.upper()} 攻击:\n")
                f.write(f"    对抗样本准确率: {attack_results['adversarial_accuracy']:.4f}\n")
                f.write(f"    攻击成功率: {attack_results['attack_success_rate']:.4f}\n")
                f.write(f"    鲁棒性: {attack_results['robustness']:.4f}\n\n")
            f.write("\n")
        
        # 添加模型对比分析
        f.write("模型鲁棒性对比分析\n")
        f.write("="*60 + "\n")
        
        # 创建对比表格
        f.write("模型\t\t干净准确率\tFGSM鲁棒性\tPGD鲁棒性\tCW鲁棒性\n")
        f.write("-" * 60 + "\n")
        
        for model_name, model_results in results.items():
            clean_acc = model_results['clean_accuracy']
            fgsm_rob = model_results['attack_results'].get('fgsm', {}).get('robustness', 0)
            pgd_rob = model_results['attack_results'].get('pgd', {}).get('robustness', 0)
            cw_rob = model_results['attack_results'].get('cw', {}).get('robustness', 0)
            
            f.write(f"{model_name[:15]:15s}\t{clean_acc:.4f}\t\t{fgsm_rob:.4f}\t\t{pgd_rob:.4f}\t\t{cw_rob:.4f}\n")
    
    print(f"\n鲁棒性评估结果已保存到: {results_file}")
    
    # 保存为numpy格式便于后续分析
    np.save(os.path.join(output_dir, 'robustness_results.npy'), results)

def auto_attack_evaluation(model, device, test_loader, epsilon=0.1):
    """
    使用AutoAttack进行综合评估
    AutoAttack是一个自适应的攻击方法，结合了多种攻击策略
    """
    print("正在进行AutoAttack综合评估...")
    
    # 这里简化实现，实际可以使用torchattacks库中的AutoAttack
    # 由于可能没有安装torchattacks，我们使用多种攻击的组合来模拟
    
    attack_results = {}
    
    # 组合多种攻击
    attacks = ['fgsm', 'pgd', 'cw']
    combined_results = evaluate_robustness(model, device, test_loader, attacks, epsilon)
    
    # 计算综合鲁棒性指标
    robustness_scores = []
    attack_success_rates = []
    
    for attack_type, results in combined_results['attack_results'].items():
        robustness_scores.append(results['robustness'])
        attack_success_rates.append(results['attack_success_rate'])
    
    avg_robustness = np.mean(robustness_scores)
    max_attack_success_rate = np.max(attack_success_rates)
    
    attack_results['auto_attack'] = {
        'average_robustness': avg_robustness,
        'max_attack_success_rate': max_attack_success_rate,
        'individual_attacks': combined_results['attack_results']
    }
    
    print(f"AutoAttack评估结果:")
    print(f"  平均鲁棒性: {avg_robustness:.4f}")
    print(f"  最大攻击成功率: {max_attack_success_rate:.4f}")
    
    return attack_results