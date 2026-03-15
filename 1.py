# -*- coding: utf-8 -*-
# 可视化模块
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
import numpy as np
import pandas as pd
import os

# 设置中文字体
font_path = "./fonts/msyh.ttc"
if os.path.exists(font_path):
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def create_defense_comparison_chart():
    """创建三种防御模型在不同对抗攻击下的防御效果对比图"""

    # 设置数据
    attack_types = ['FGSM攻击', 'PGD攻击', 'C&W攻击', 'AutoAttack']

    # 三种模型在不同攻击下的准确率（根据论文数据）
    normal_scores = [0.623, 0.451, 0.524, 0.382]  # 普通防御模型
    adv_scores = [0.752, 0.623, 0.687, 0.541]  # 对抗防御模型
    dual_scores = [0.852, 0.786, 0.724, 0.653]  # 双重防御模型

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))

    # 柱状图对比
    x = np.arange(len(attack_types))
    width = 0.25

    # 定义颜色方案
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色

    # 绘制柱状图
    bars1 = ax.bar(x - width, normal_scores, width, label='普通防御模型(MLP)',
                   color=colors[0], alpha=0.8, edgecolor='black', linewidth=1)
    bars2 = ax.bar(x, adv_scores, width, label='对抗防御模型(MLP+FGSM)',
                   color=colors[1], alpha=0.8, edgecolor='black', linewidth=1)
    bars3 = ax.bar(x + width, dual_scores, width, label='双重防御模型(Transformer+FGSM)',
                   color=colors[2], alpha=0.8, edgecolor='black', linewidth=1)

    # 设置图表属性
    ax.set_xlabel('对抗攻击类型', fontsize=12, fontweight='bold')
    ax.set_ylabel('模型准确率', fontsize=12, fontweight='bold')
    ax.set_title('三种防御模型在不同对抗攻击下的防御效果对比', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    ax.set_ylim(0, 1.0)

    # 在柱子上添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)

    # 添加整体统计信息
    avg_normal = np.mean(normal_scores)
    avg_adv = np.mean(adv_scores)
    avg_dual = np.mean(dual_scores)

    plt.figtext(0.5, 0.01,
                f'平均准确率: 普通模型={avg_normal:.1%} | 对抗模型={avg_adv:.1%} | 双重模型={avg_dual:.1%}',
                ha="center", fontsize=10, style='italic',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # 为底部文本留出空间
    return fig, ax


def create_robustness_radar_chart():
    """创建鲁棒性雷达图"""

    # 雷达图数据
    categories = ['FGSM防御', 'PGD防御', 'CW防御', 'Auto防御', '泛化能力', '计算效率']

    # 各模型在不同维度的评分（0-1）
    normal_model = [0.62, 0.45, 0.52, 0.38, 0.85, 0.95]  # 普通模型
    adv_model = [0.75, 0.62, 0.69, 0.54, 0.78, 0.85]  # 对抗模型
    dual_model = [0.85, 0.79, 0.72, 0.65, 0.82, 0.70]  # 双重模型

    # 闭合数据
    normal_model += normal_model[:1]
    adv_model += adv_model[:1]
    dual_model += dual_model[:1]
    categories += categories[:1]

    # 创建雷达图
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

    # 计算角度
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=True)

    # 绘制雷达图
    ax.plot(angles, normal_model, 'o-', linewidth=2, label='普通防御模型', color='#1f77b4')
    ax.fill(angles, normal_model, alpha=0.25, color='#1f77b4')

    ax.plot(angles, adv_model, 'o-', linewidth=2, label='对抗防御模型', color='#ff7f0e')
    ax.fill(angles, adv_model, alpha=0.25, color='#ff7f0e')

    ax.plot(angles, dual_model, 'o-', linewidth=2, label='双重防御模型', color='#2ca02c')
    ax.fill(angles, dual_model, alpha=0.25, color='#2ca02c')

    # 设置雷达图属性
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories[:-1], fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax.grid(True)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=10)
    ax.set_title('防御模型多维度鲁棒性雷达图', size=14, fontweight='bold', pad=20)

    return fig, ax


# 生成图表
if __name__ == "__main__":
    # 生成防御效果对比图
    fig1, ax1 = create_defense_comparison_chart()
    plt.savefig('defense_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 生成鲁棒性雷达图
    fig2, ax2 = create_robustness_radar_chart()
    plt.savefig('robustness_radar.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("防御效果对比图已生成并保存为 'defense_comparison.png'")
    print("鲁棒性雷达图已生成并保存为 'robustness_radar.png'")