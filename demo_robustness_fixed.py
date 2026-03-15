# 鲁棒性评估演示脚本
import torch
import torch.nn as nn
import numpy as np
import os

def demo_robustness_metrics():
    """演示鲁棒性评估指标的计算"""
    print("=== 鲁棒性评估指标演示 ===\n")
    
    # 模拟评估结果
    clean_accuracy = 0.95  # 干净样本准确率
    adversarial_accuracy = 0.80  # 对抗样本准确率
    total_samples = 1000
    successful_attacks = 200  # 成功攻击样本数
    
    # 1. 计算对抗鲁棒性
    robustness = adversarial_accuracy / clean_accuracy
    print(f"1. 对抗鲁棒性 (Adversarial Robustness)")
    print(f"   公式: Robustness = 对抗样本准确率 / 干净样本准确率")
    print(f"   计算: {adversarial_accuracy:.4f} / {clean_accuracy:.4f} = {robustness:.4f}")
    print(f"   含义: 模型在对抗攻击下保持 {robustness*100:.2f}% 的性能\n")
    
    # 2. 计算攻击成功率
    attack_success_rate = successful_attacks / total_samples
    print(f"2. 攻击成功率 (Attack Success Rate, ASR)")
    print(f"   公式: ASR = 成功攻击样本数 / 总攻击样本数")
    print(f"   计算: {successful_attacks} / {total_samples} = {attack_success_rate:.4f}")
    print(f"   含义: 攻击方法的成功率为 {attack_success_rate*100:.2f}%\n")
    
    # 3. 模拟不同攻击类型的结果
    print("3. 多种攻击类型的鲁棒性评估示例")
    print("-" * 50)
    
    attack_types = ['FGSM', 'PGD', 'C&W', 'AutoAttack']
    clean_acc = 0.95
    
    # 模拟不同攻击下的准确率
    attack_accuracies = {
        'Normal_Defense': [0.75, 0.65, 0.55, 0.45],
        'Adversarial_Defense': [0.85, 0.78, 0.72, 0.65],
        'Dual_Defense': [0.92, 0.88, 0.85, 0.82]
    }
    
    # 打印表头
    header = f"{'模型':<20} {'干净准确率':<10}"
    for attack in attack_types:
        header += f" {attack}鲁棒性":<10}
    header += " 平均鲁棒性"
    print(header)
    print("-" * 70)
    
    for model_name, accuracies in attack_accuracies.items():
        row = f"{model_name:<20} {clean_acc:<10.4f}"
        robustness_scores = []
        for acc in accuracies:
            robustness = acc / clean_acc
            robustness_scores.append(robustness)
            row += f"{robustness:<10.4f}"
        avg_robustness = np.mean(robustness_scores)
        row += f"{avg_robustness:<10.4f}"
        print(row)
    
    print("\n4. 防御效果提升分析")
    print("-" * 30)
    
    normal_avg = np.mean(attack_accuracies['Normal_Defense']) / clean_acc
    dual_avg = np.mean(attack_accuracies['Dual_Defense']) / clean_acc
    improvement = ((dual_avg - normal_avg) / normal_avg) * 100
    
    print(f"普通防御模型平均鲁棒性: {normal_avg:.4f}")
    print(f"双重防御模型平均鲁棒性: {dual_avg:.4f}")
    print(f"鲁棒性提升幅度: {improvement:.2f}%")
    
    print("\n5. 实际使用说明")
    print("-" * 20)
    print("要在您的项目中使用鲁棒性评估:")
    print("1. 运行训练脚本: python batch_training_main.py")
    print("2. 或使用独立评估: python evaluate_robustness_standalone.py")
    print("3. 查看结果文件: output/three_models_XXXX/robustness_evaluation_results.txt")
    
    return True

def demo_attack_generation():
    """演示对抗样本生成过程"""
    print("\n=== 对抗样本生成演示 ===\n")
    
    # 创建简单的示例数据
    x = torch.tensor([[0.5, 0.3, 0.8]], requires_grad=True)
    y = torch.tensor([1.0])
    
    # 简单模型
    model = nn.Sequential(
        nn.Linear(3, 5),
        nn.ReLU(),
        nn.Linear(5, 1),
        nn.Sigmoid()
    )
    
    print("1. 原始样本:")
    print(f"   输入: {x.detach().numpy().flatten()}")
    print(f"   标签: {y.item()}")
    
    # 前向传播
    output = model(x)
    loss = nn.BCELoss()(output, y.view(-1, 1))
    
    print(f"   模型输出: {output.item():.4f}")
    print(f"   损失: {loss.item():.4f}")
    
    # 计算梯度
    model.zero_grad()
    loss.backward()
    
    print(f"   梯度: {x.grad.detach().numpy().flatten()}")
    
    # FGSM攻击
    epsilon = 0.1
    sign_grad = x.grad.sign()
    perturbed_x = x + epsilon * sign_grad
    perturbed_x = torch.clamp(perturbed_x, 0, 1)
    
    print(f"\n2. FGSM对抗样本 (ε={epsilon}):")
    print(f"   扰动符号: {sign_grad.detach().numpy().flatten()}")
    print(f"   对抗输入: {perturbed_x.detach().numpy().flatten()}")
    
    # 评估对抗样本
    with torch.no_grad():
        adv_output = model(perturbed_x)
        print(f"   对抗样本输出: {adv_output.item():.4f}")
        
        # 判断攻击是否成功
        original_pred = (output > 0.5).float().item()
        adv_pred = (adv_output > 0.5).float().item()
        
        if original_pred != adv_pred:
            print(f"   攻击结果: 成功 (预测从 {original_pred} 变为 {adv_pred})")
        else:
            print(f"   攻击结果: 失败 (预测保持为 {original_pred})")

if __name__ == "__main__":
    demo_robustness_metrics()
    demo_attack_generation()
    
    print("\n" + "="*60)
    print("鲁棒性评估演示完成！")
    print("现在您可以运行完整的鲁棒性评估:")
    print("1. python batch_training_main.py")
    print("2. python evaluate_robustness_standalone.py")
    print("="*60)