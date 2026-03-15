import os

# 解决OpenMP库冲突问题
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import glob
from datetime import datetime

# 设置matplotlib全局样式 - 彻底去除所有边框（在seaborn之前设置）
plt.rcParams.update({
    'axes.edgecolor': 'none',  # 完全去除坐标轴边框
    'axes.linewidth': 0,  # 坐标轴线宽为0
    'axes.spines.top': False,  # 去除顶部边框
    'axes.spines.right': False,  # 去除右侧边框
    'axes.spines.bottom': False,  # 去除底部边框
    'axes.spines.left': False,  # 去除左侧边框
    'xtick.major.size': 0,  # 去除x轴刻度线
    'ytick.major.size': 0,  # 去除y轴刻度线
    'xtick.minor.size': 0,  # 去除x轴次要刻度线
    'ytick.minor.size': 0,  # 去除y轴次要刻度线
    'xtick.major.width': 0,  # 去除x轴刻度线宽度
    'ytick.major.width': 0,  # 去除y轴刻度线宽度
    'legend.frameon': False,  # 去除图例边框
    'figure.frameon': False,  # 去除图形边框
    'savefig.bbox': 'tight',  # 紧凑保存
    'savefig.pad_inches': 0.05,  # 进一步减少边距
    'font.family': 'DejaVu Sans',  # 使用支持中文的字体
})

# 设置seaborn样式 - 使用最简洁的样式
sns.set_style("white", rc={
    "axes.edgecolor": "none",
    "axes.linewidth": 0,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.width": 0,
    "ytick.major.width": 0,
    "legend.frameon": False,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.2,
})


def load_training_history(model_name, output_dir='output'):
    """加载训练历史数据"""
    try:
        losses = np.load(os.path.join(output_dir, f'{model_name}_train_losses.npy'))
        accuracies = np.load(os.path.join(output_dir, f'{model_name}_val_accuracies.npy'))
        return losses, accuracies
    except FileNotFoundError:
        print(f"警告: 找不到 {model_name} 的训练历史文件")
        return None, None


def load_model_results(output_dir='output'):
    """加载模型评估结果"""
    results_file = os.path.join(output_dir, 'three_models_results.txt')
    if not os.path.exists(results_file):
        print("警告: 找不到模型结果文件")
        return None

    # 从文件读取结果
    results = {}
    with open(results_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    current_model = None
    for line in lines:
        line = line.strip()
        # 跳过空行和分隔线
        if not line or '=' in line:
            continue

        if line.endswith(':'):
            current_model = line[:-1]
            # 只处理三种主要模型，跳过改进分析部分
            if current_model in ['普通防御模型', '对抗防御模型', '双重防御模型']:
                results[current_model] = {}
            else:
                current_model = None
        elif ':' in line and current_model:
            key, value = line.split(':', 1)
            value = value.strip()

            # 只处理数值指标，跳过百分比改进分析
            if not any(char in value for char in ['%', '改进', '分析']):
                try:
                    results[current_model][key.strip()] = float(value)
                except ValueError:
                    # 如果无法转换，跳过这个值
                    continue

    return results


def generate_all_visualizations(output_dir='output'):
    """生成所有可视化图表"""
    print("=== 开始生成可视化图表 ===")

    # 1. 加载训练历史
    normal_losses, normal_acc = load_training_history('normal_defense', output_dir)
    adv_losses, adv_acc = load_training_history('adversarial_defense', output_dir)
    dual_losses, dual_acc = load_training_history('dual_defense', output_dir)

    # 2. 加载模型结果
    results = load_model_results(output_dir)

    if results is None:
        print("无法加载模型结果，使用模拟数据生成图表")
        # 使用模拟数据
        results = {
            '普通防御模型': {'准确率': 0.9883, 'F1分数': 0.9172, '召回率': 0.9995},
            '对抗防御模型': {'准确率': 0.9706, 'F1分数': 0.7118, '召回率': 0.5601},
            '双重防御模型': {'准确率': 0.9712, 'F1分数': 0.7165, '召回率': 0.5601}
        }

    # 3. 生成训练历史图
    if all([normal_losses is not None, adv_losses is not None, dual_losses is not None]):
        plot_training_history_three_models(normal_losses, normal_acc, adv_losses, adv_acc,
                                           dual_losses, dual_acc, output_dir)
    else:
        print("警告: 训练历史数据不完整，跳过训练历史图生成")

    # 4. 生成性能对比图
    normal_acc = results['普通防御模型']['准确率']
    normal_f1 = results['普通防御模型']['F1分数']
    normal_rec = results['普通防御模型']['召回率']

    adv_acc = results['对抗防御模型']['准确率']
    adv_f1 = results['对抗防御模型']['F1分数']
    adv_rec = results['对抗防御模型']['召回率']

    dual_acc = results['双重防御模型']['准确率']
    dual_f1 = results['双重防御模型']['F1分数']
    dual_rec = results['双重防御模型']['召回率']

    plot_model_comparison(normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec,
                          dual_acc, dual_f1, dual_rec, output_dir)

    # 5. 生成防御效果对比图（使用模拟数据）
    attack_types = ['FGSM攻击', 'PGD攻击', 'CW攻击', 'AutoAttack']
    normal_scores = [0.65, 0.55, 0.45, 0.35]
    adv_scores = [0.85, 0.78, 0.72, 0.65]
    dual_scores = [0.92, 0.88, 0.85, 0.82]

    plot_defense_effectiveness_improved(normal_scores, adv_scores, dual_scores,
                                        attack_types, output_dir)

    print("=== 可视化图表生成完成 ===")
    print(f"生成的文件保存在: {output_dir}")

    # 显示生成的文件列表
    generated_files = []
    for file in os.listdir(output_dir):
        if file.endswith('.png'):
            generated_files.append(file)

    print("生成的图表文件:")
    for file in generated_files:
        print(f"  - {file}")


# 从visualization.py导入可视化函数
def plot_training_history_three_models(normal_losses, normal_acc, adv_losses, adv_acc, dual_losses, dual_acc,
                                       output_dir='output'):
    """绘制三种模型的训练历史 - 优化版（去除多余边框）"""
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

    # 定义更清晰的线条样式和标签
    line_styles = {
        '普通防御模型': {'color': '#1f77b4', 'linestyle': '-', 'marker': 'o', 'markersize': 3,
                         'label': '普通防御模型 (MLP)'},
        '对抗防御模型': {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's', 'markersize': 3,
                         'label': '对抗防御模型 (MLP+FGSM)'},
        '双重防御模型': {'color': '#2ca02c', 'linestyle': '-.', 'marker': '^', 'markersize': 3, 'label': '双重防御模型（Transformer+FGSM)'}
    }
