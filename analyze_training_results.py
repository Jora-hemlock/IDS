pu'timport numpy as np
import matplotlib.pyplot as plt
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 加载训练历史数据
output_dir = 'output/周三_训练_20251128_181026'

# 加载损失数据
normal_losses = np.load(os.path.join(output_dir, 'normal_defense_train_losses.npy'))
adv_losses = np.load(os.path.join(output_dir, 'adversarial_defense_train_losses.npy'))
dual_losses = np.load(os.path.join(output_dir, 'dual_defense_train_losses.npy'))

# 加载准确率数据
normal_acc = np.load(os.path.join(output_dir, 'normal_defense_val_accuracies.npy'))
adv_acc = np.load(os.path.join(output_dir, 'adversarial_defense_val_accuracies.npy'))
dual_acc = np.load(os.path.join(output_dir, 'dual_defense_val_accuracies.npy'))

print("=== 训练损失数据分析 ===")
print(f"普通防御模型最终损失: {normal_losses[-1]:.6f}")
print(f"对抗防御模型最终损失: {adv_losses[-1]:.6f}")
print(f"双重防御模型最终损失: {dual_losses[-1]:.6f}")
print(f"普通防御模型损失下降幅度: {normal_losses[0] - normal_losses[-1]:.6f}")
print(f"对抗防御模型损失下降幅度: {adv_losses[0] - adv_losses[-1]:.6f}")
print(f"双重防御模型损失下降幅度: {dual_losses[0] - dual_losses[-1]:.6f}")

print("\n=== 验证集准确率数据分析 ===")
print(f"普通防御模型最终准确率: {normal_acc[-1]:.6f}")
print(f"对抗防御模型最终准确率: {adv_acc[-1]:.6f}")
print(f"双重防御模型最终准确率: {dual_acc[-1]:.6f}")
print(f"普通防御模型准确率提升幅度: {normal_acc[-1] - normal_acc[0]:.6f}")
print(f"对抗防御模型准确率提升幅度: {adv_acc[-1] - adv_acc[0]:.6f}")
print(f"双重防御模型准确率提升幅度: {dual_acc[-1] - dual_acc[0]:.6f}")

print("\n=== 训练稳定性分析 ===")
print(f"普通防御模型损失标准差: {np.std(normal_losses):.6f}")
print(f"对抗防御模型损失标准差: {np.std(adv_losses):.6f}")
print(f"双重防御模型损失标准差: {np.std(dual_losses):.6f}")

print(f"普通防御模型准确率标准差: {np.std(normal_acc):.6f}")
print(f"对抗防御模型准确率标准差: {np.std(adv_acc):.6f}")
print(f"双重防御模型准确率标准差: {np.std(dual_acc):.6f}")

print("\n=== 收敛速度分析 ===")
# 找到达到90%最终准确率的epoch
def find_convergence_epoch(acc_curve, final_acc, threshold=0.9):
    target_acc = final_acc * threshold
    for i, acc in enumerate(acc_curve):
        if acc >= target_acc:
            return i
    return len(acc_curve) - 1

normal_conv = find_convergence_epoch(normal_acc, normal_acc[-1])
adv_conv = find_convergence_epoch(adv_acc, adv_acc[-1])
dual_conv = find_convergence_epoch(dual_acc, dual_acc[-1])

print(f"普通防御模型收敛epoch: {normal_conv}")
print(f"对抗防御模型收敛epoch: {adv_conv}")
print(f"双重防御模型收敛epoch: {dual_conv}")

# 分析性能指标对比
print("\n=== 性能指标综合分析 ===")
print("从three_models_results.txt的结果:")
normal_metrics = {'acc': 0.9771, 'f1': 0.9773, 'rec': 0.9903}
adv_metrics = {'acc': 0.9635, 'f1': 0.9647, 'rec': 0.9973}
dual_metrics = {'acc': 0.9228, 'f1': 0.9168, 'rec': 0.8513}

print(f"普通防御模型 - 准确率: {normal_metrics['acc']:.4f}, F1: {normal_metrics['f1']:.4f}, 召回率: {normal_metrics['rec']:.4f}")
print(f"对抗防御模型 - 准确率: {adv_metrics['acc']:.4f}, F1: {adv_metrics['f1']:.4f}, 召回率: {adv_metrics['rec']:.4f}")
print(f"双重防御模型 - 准确率: {dual_metrics['acc']:.4f}, F1: {dual_metrics['f1']:.4f}, 召回率: {dual_metrics['rec']:.4f}")

print("\n=== 关键发现 ===")
print("1. 损失收敛情况:")
if normal_losses[-1] < adv_losses[-1] and normal_losses[-1] < dual_losses[-1]:
    print("   - 普通防御模型损失收敛最好")
elif adv_losses[-1] < normal_losses[-1] and adv_losses[-1] < dual_losses[-1]:
    print("   - 对抗防御模型损失收敛最好")
else:
    print("   - 双重防御模型损失收敛最好")

print("2. 准确率表现:")
best_acc_model = max([(normal_acc[-1], '普通'), (adv_acc[-1], '对抗'), (dual_acc[-1], '双重')])
print(f"   - {best_acc_model[1]}防御模型验证集准确率最高: {best_acc_model[0]:.4f}")

print("3. 训练稳定性:")
loss_stability = min([(np.std(normal_losses), '普通'), (np.std(adv_losses), '对抗'), (np.std(dual_losses), '双重')])
print(f"   - {loss_stability[1]}防御模型训练最稳定 (损失标准差: {loss_stability[0]:.6f})")

print("4. 综合性能:")
final_performance = max([(normal_metrics['acc'], '普通'), (adv_metrics['acc'], '对抗'), (dual_metrics['acc'], '双重')])
print(f"   - {final_performance[1]}防御模型综合性能最佳 (准确率: {final_performance[0]:.4f})")