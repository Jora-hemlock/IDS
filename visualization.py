# 可视化模块
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
import numpy as np
import pandas as pd
import os

font_path = "./fonts/msyh.ttc"
if os.path.exists(font_path):
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False



def plot_training_history(normal_losses, normal_acc, adv_losses, adv_acc, output_dir='output'):
    """绘制训练历史"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # 绘制损失曲线
    ax1.plot(normal_losses, label='普通模型', color='blue')
    ax1.plot(adv_losses, label='对抗模型', color='red')
    ax1.set_title('训练损失曲线')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # 绘制准确率曲线
    ax2.plot(normal_acc, label='普通模型', color='blue')
    ax2.plot(adv_acc, label='对抗模型', color='red')
    ax2.set_title('验证集准确率曲线')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("训练历史图已保存")

def plot_model_comparison(normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec, dual_acc, dual_f1, dual_rec, output_dir='output'):
    """绘制三种模型性能对比 - 分离指标版本（三个独立图表）"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义配色方案和样式
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色
    markers = ['o', 's', '^']  # 圆形、方形、三角形
    hatches = ['///', '\\\\\\\\', '|||']  # 不同填充图案
    
    # 模型名称
    model_names = ['普通防御模型 (MLP)', '对抗防御模型 (MLP+FGSM)', '双重防御模型 (Transformer+FGSM)']
    
    # 数据准备
    metrics_data = {
        '准确率': [normal_acc, adv_acc, dual_acc],
        'F1分数': [normal_f1, adv_f1, dual_f1],
        '召回率': [normal_rec, adv_rec, dual_rec]
    }
    
    # 创建三个子图
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    axes = [ax1, ax2, ax3]
    
    for idx, (metric_name, scores) in enumerate(metrics_data.items()):
        ax = axes[idx]
        
        # 创建柱状图
        bars = ax.bar(model_names, scores, color=colors, alpha=0.8, width=0.6,
                     edgecolor='black', linewidth=1.2, hatch=hatches)
        
        # 设置标题和标签
        ax.set_title(f'{metric_name}对比', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylabel('分数', fontsize=12, fontweight='bold')
        ax.set_ylim(0.85, 1.0)  # 统一y轴范围便于比较
        
        # 在柱状图上添加数值标签
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                   f'{score:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 添加改进百分比标注（相对于普通模型）
        if idx == 0:  # 只在准确率图上显示改进百分比
            improvement_adv = (scores[1] - scores[0]) / scores[0] * 100
            improvement_dual = (scores[2] - scores[0]) / scores[0] * 100
            
            ax.text(1, scores[1] + 0.008, f'+{improvement_adv:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[1], fontweight='bold')
            ax.text(2, scores[2] + 0.008, f'+{improvement_dual:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[2], fontweight='bold')
        
        # 设置x轴标签（旋转45度避免重叠）
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        
        # 添加网格线
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # 设置y轴刻度格式
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.3f}'.format(y)))
    
    # 添加总标题
    fig.suptitle('三种防御模型性能指标对比分析', fontsize=18, fontweight='bold', y=0.98)
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(top=0.92, bottom=0.15)
    
    # 保存图像
    plt.savefig(os.path.join(output_dir, 'three_models_comparison_separated.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("三种模型性能对比分离图表已保存")
    
    # 同时创建单独的指标图表
    for metric_name, scores in metrics_data.items():
        plt.figure(figsize=(10, 6))
        
        bars = plt.bar(model_names, scores, color=colors, alpha=0.8, width=0.5,
                      edgecolor='black', linewidth=1.5, hatch=hatches)
        
        # 添加数值标签
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                    f'{score:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # 设置图表属性
        plt.title(f'{metric_name}性能对比', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('分数', fontsize=14, fontweight='bold')
        plt.ylim(0.85, 1.0)
        plt.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        # 旋转x轴标签
        plt.xticks(rotation=45, ha='right', fontsize=11)
        
        # 添加改进百分比
        if metric_name == '准确率':
            improvement_adv = (scores[1] - scores[0]) / scores[0] * 100
            improvement_dual = (scores[2] - scores[0]) / scores[0] * 100
            
            plt.text(1, scores[1] + 0.008, f'+{improvement_adv:.1f}%', 
                    ha='center', va='bottom', fontsize=11, color=colors[1], fontweight='bold')
            plt.text(2, scores[2] + 0.008, f'+{improvement_dual:.1f}%', 
                    ha='center', va='bottom', fontsize=11, color=colors[2], fontweight='bold')
        
        plt.tight_layout()
        
        # 保存单独的图表
        filename = f'{metric_name}_comparison.png'
        plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{metric_name}对比图已保存为 {filename}")

def plot_training_history_three_models(normal_losses, normal_acc, adv_losses, adv_acc, dual_losses, dual_acc, output_dir='output'):
    """绘制三种模型的训练历史"""
    os.makedirs(output_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # 定义更清晰的线条样式和标签
    line_styles = {
        '普通防御模型': {'color': '#1f77b4', 'linestyle': '-', 'marker': 'o', 'markersize': 3, 'label': '普通防御模型 (MLP)'},
        '对抗防御模型': {'color': '#ff7f0e', 'linestyle': '--', 'marker': 's', 'markersize': 3, 'label': '对抗防御模型 (MLP+FGSM)'},
        '双重防御模型': {'color': '#2ca02c', 'linestyle': '-.', 'marker': '^', 'markersize': 3, 'label': '双重防御模型 (Transformer+FGSM)'}
    }
    
    # 绘制损失曲线
    ax1.plot(normal_losses, label=line_styles['普通防御模型']['label'], 
             color=line_styles['普通防御模型']['color'], 
             linestyle=line_styles['普通防御模型']['linestyle'],
             marker=line_styles['普通防御模型']['marker'],
             markersize=line_styles['普通防御模型']['markersize'],
             linewidth=2.5)
    ax1.plot(adv_losses, label=line_styles['对抗防御模型']['label'], 
             color=line_styles['对抗防御模型']['color'],
             linestyle=line_styles['对抗防御模型']['linestyle'],
             marker=line_styles['对抗防御模型']['marker'],
             markersize=line_styles['对抗防御模型']['markersize'],
             linewidth=2.5)
    ax1.plot(dual_losses, label=line_styles['双重防御模型']['label'], 
             color=line_styles['双重防御模型']['color'],
             linestyle=line_styles['双重防御模型']['linestyle'],
             marker=line_styles['双重防御模型']['marker'],
             markersize=line_styles['双重防御模型']['markersize'],
             linewidth=2.5)
    ax1.set_title('三种防御模型训练损失曲线对比', fontsize=16, fontweight='bold', pad=20)
    ax1.set_xlabel('训练轮数 (Epoch)', fontsize=13)
    ax1.set_ylabel('损失值 (Loss)', fontsize=13)
    ax1.legend(fontsize=12, loc='upper right', framealpha=0.9)
    ax1.grid(True, alpha=0.4, linestyle='--')
    ax1.tick_params(axis='both', which='major', labelsize=11)
    
    # 在损失曲线上添加最终值标签
    ax1.annotate(f'{normal_losses[-1]:.4f}', xy=(len(normal_losses)-1, normal_losses[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#1f77b4',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax1.annotate(f'{adv_losses[-1]:.4f}', xy=(len(adv_losses)-1, adv_losses[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#ff7f0e',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax1.annotate(f'{dual_losses[-1]:.4f}', xy=(len(dual_losses)-1, dual_losses[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#2ca02c',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # 绘制准确率曲线
    ax2.plot(normal_acc, label=line_styles['普通防御模型']['label'], 
             color=line_styles['普通防御模型']['color'],
             linestyle=line_styles['普通防御模型']['linestyle'],
             marker=line_styles['普通防御模型']['marker'],
             markersize=line_styles['普通防御模型']['markersize'],
             linewidth=2.5)
    ax2.plot(adv_acc, label=line_styles['对抗防御模型']['label'], 
             color=line_styles['对抗防御模型']['color'],
             linestyle=line_styles['对抗防御模型']['linestyle'],
             marker=line_styles['对抗防御模型']['marker'],
             markersize=line_styles['对抗防御模型']['markersize'],
             linewidth=2.5)
    ax2.plot(dual_acc, label=line_styles['双重防御模型']['label'], 
             color=line_styles['双重防御模型']['color'],
             linestyle=line_styles['双重防御模型']['linestyle'],
             marker=line_styles['双重防御模型']['marker'],
             markersize=line_styles['双重防御模型']['markersize'],
             linewidth=2.5)
    ax2.set_title('三种防御模型验证集准确率曲线对比', fontsize=16, fontweight='bold', pad=20)
    ax2.set_xlabel('训练轮数 (Epoch)', fontsize=13)
    ax2.set_ylabel('准确率 (Accuracy)', fontsize=13)
    ax2.legend(fontsize=12, loc='lower right', framealpha=0.9)
    ax2.grid(True, alpha=0.4, linestyle='--')
    ax2.tick_params(axis='both', which='major', labelsize=11)
    ax2.set_ylim(0.5, 1.0)  # 设置合理的y轴范围
    
    # 在准确率曲线上添加最终值标签
    ax2.annotate(f'{normal_acc[-1]:.4f}', xy=(len(normal_acc)-1, normal_acc[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#1f77b4',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax2.annotate(f'{adv_acc[-1]:.4f}', xy=(len(adv_acc)-1, adv_acc[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#ff7f0e',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    ax2.annotate(f'{dual_acc[-1]:.4f}', xy=(len(dual_acc)-1, dual_acc[-1]), 
                xytext=(10, 0), textcoords='offset points', fontsize=10, color='#2ca02c',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'three_models_training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("三种模型训练历史图已保存（改进版）")

def plot_defense_effectiveness_improved(normal_scores, adv_scores, dual_scores, attack_types, output_dir='output'):
    """改进版防御效果对比图 - 解决边框、标签重合、数据错误问题"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 定义清晰的配色方案
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色
    
    x = np.arange(len(attack_types))
    width = 0.25
    
    # 创建更大的图形
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 绘制三种模型的柱状图
    rects1 = ax.bar(x - width, normal_scores, width, 
                    label='普通防御模型 (MLP)', 
                    color=colors[0], alpha=0.8, edgecolor='black', linewidth=1)
    rects2 = ax.bar(x, adv_scores, width, 
                    label='对抗防御模型 (MLP+FGSM)', 
                    color=colors[1], alpha=0.8, edgecolor='black', linewidth=1)
    rects3 = ax.bar(x + width, dual_scores, width, 
                    label='双重防御模型 (Transformer+FGSM)', 
                    color=colors[2], alpha=0.8, edgecolor='black', linewidth=1)
    
    # 设置图表属性
    ax.set_xlabel('对抗攻击类型', fontsize=14, fontweight='bold')
    ax.set_ylabel('模型准确率', fontsize=14, fontweight='bold')
    ax.set_title('三种防御模型在不同对抗攻击下的防御效果对比', 
                 fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types, fontsize=12, rotation=15)
    ax.legend(fontsize=12, loc='upper center', bbox_to_anchor=(0.5, -0.15), 
              ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_ylim(0, 1.1)
    
    # 改进的数值标签函数 - 解决标签重合问题
    def autolabel_improved(rects, color):
        for i, rect in enumerate(rects):
            height = rect.get_height()
            # 根据柱状图高度动态调整标签位置
            va_pos = 'bottom' if height < 0.9 else 'top'
            offset = 0.02 if va_pos == 'bottom' else -0.02
            
            ax.text(rect.get_x() + rect.get_width()/2, height + offset, 
                   f'{height:.3f}',
                   ha='center', va=va_pos, fontsize=11, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9),
                   color=color)
    
    # 添加数值标签
    autolabel_improved(rects1, colors[0])
    autolabel_improved(rects2, colors[1])
    autolabel_improved(rects3, colors[2])
    
    # 添加防御效果改进标注（解决数据错误问题）
    for i, attack in enumerate(attack_types):
        # 计算相对于普通模型的改进
        improvement_adv = (adv_scores[i] - normal_scores[i]) / normal_scores[i] * 100
        improvement_dual = (dual_scores[i] - normal_scores[i]) / normal_scores[i] * 100
        
        # 在柱状图上方添加改进百分比（避免重叠）
        if improvement_adv > 0:
            ax.text(i - width/2, max(normal_scores[i], adv_scores[i], dual_scores[i]) + 0.05, 
                   f'+{improvement_adv:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[1], fontweight='bold')
        if improvement_dual > 0:
            ax.text(i + width/2, max(normal_scores[i], adv_scores[i], dual_scores[i]) + 0.08, 
                   f'+{improvement_dual:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[2], fontweight='bold')
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)  # 为图例留出足够空间
    
    # 保存图片
    plt.savefig(os.path.join(output_dir, 'improved_defense_effectiveness.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print("改进版防御效果对比图已保存")

def save_results_to_file(normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec, dual_acc, dual_f1, dual_rec, output_dir='output'):
    """保存三种模型结果到文本文件"""
    os.makedirs(output_dir, exist_ok=True)
    
    results = {
        '普通防御模型': {
            '准确率': normal_acc,
            'F1分数': normal_f1,
            '召回率': normal_rec
        },
        '对抗防御模型': {
            '准确率': adv_acc,
            'F1分数': adv_f1,
            '召回率': adv_rec
        },
        '双重防御模型': {
            '准确率': dual_acc,
            'F1分数': dual_f1,
            '召回率': dual_rec
        }
    }
    
    with open(os.path.join(output_dir, 'three_models_results.txt'), 'w', encoding='utf-8') as f:
        f.write("三种防御模型性能评估结果\n")
        f.write("=" * 60 + "\n\n")
        
        for model_name, metrics in results.items():
            f.write(f"{model_name}:\n")
            for metric_name, value in metrics.items():
                f.write(f"  {metric_name}: {value:.4f}\n")
            f.write("\n")
        
        # 计算改进百分比
        improvement_adv_acc = (adv_acc - normal_acc) / normal_acc * 100
        improvement_adv_f1 = (adv_f1 - normal_f1) / normal_f1 * 100
        improvement_adv_rec = (adv_rec - normal_rec) / normal_rec * 100
        
        improvement_dual_acc = (dual_acc - normal_acc) / normal_acc * 100
        improvement_dual_f1 = (dual_f1 - normal_f1) / normal_f1 * 100
        improvement_dual_rec = (dual_rec - normal_rec) / normal_rec * 100
        
        f.write("性能改进分析（相对于普通防御模型）:\n")
        f.write("对抗防御模型改进:\n")
        f.write(f"  准确率改进: {improvement_adv_acc:+.2f}%\n")
        f.write(f"  F1分数改进: {improvement_adv_f1:+.2f}%\n")
        f.write(f"  召回率改进: {improvement_adv_rec:+.2f}%\n\n")
        
        f.write("双重防御模型改进:\n")
        f.write(f"  准确率改进: {improvement_dual_acc:+.2f}%\n")
        f.write(f"  F1分数改进: {improvement_dual_f1:+.2f}%\n")
        f.write(f"  召回率改进: {improvement_dual_rec:+.2f}%\n")
    
    print("三种模型结果已保存到文本文件")

def plot_defense_effectiveness_three_models(normal_scores, adv_scores, dual_scores, attack_types, output_dir='output'):
    """绘制三种模型的防御效果对比"""
    os.makedirs(output_dir, exist_ok=True)
    
    x = np.arange(len(attack_types))
    width = 0.25
    
    # 定义更清晰的配色方案
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # 蓝色、橙色、绿色
    
    fig, ax = plt.subplots(figsize=(16, 10))
    
    # 使用更清晰的柱状图样式
    rects1 = ax.bar(x - width, normal_scores, width, label='普通防御模型', 
                    color=colors[0], alpha=0.8, edgecolor='black', linewidth=0.5)
    rects2 = ax.bar(x, adv_scores, width, label='对抗防御模型', 
                    color=colors[1], alpha=0.8, edgecolor='black', linewidth=0.5)
    rects3 = ax.bar(x + width, dual_scores, width, label='双重防御模型', 
                    color=colors[2], alpha=0.8, edgecolor='black', linewidth=0.5)
    
    ax.set_xlabel('对抗攻击类型', fontsize=14, fontweight='bold')
    ax.set_ylabel('模型准确率', fontsize=14, fontweight='bold')
    ax.set_title('三种防御模型在不同对抗攻击下的防御效果对比', fontsize=18, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types, fontsize=12, rotation=15)
    ax.legend(fontsize=12, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, framealpha=0.9)
    ax.grid(True, alpha=0.4, linestyle='--')
    ax.set_ylim(0, 1.1)
    
    # 添加更清晰的数值标签
    def autolabel(rects, color):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(rect.get_x() + rect.get_width() / 2, height),
                       xytext=(0, 5),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=11, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9),
                       color=color)
    
    autolabel(rects1, colors[0])
    autolabel(rects2, colors[1])
    autolabel(rects3, colors[2])
    
    # 添加防御效果改进标注
    for i, attack in enumerate(attack_types):
        # 计算相对于普通模型的改进
        improvement_adv = (adv_scores[i] - normal_scores[i]) / normal_scores[i] * 100
        improvement_dual = (dual_scores[i] - normal_scores[i]) / normal_scores[i] * 100
        
        # 在柱状图上方添加改进百分比
        ax.text(i, 1.05, f'+{improvement_adv:.1f}%', 
                ha='center', va='bottom', fontsize=10, color=colors[1], fontweight='bold')
        ax.text(i, 1.02, f'+{improvement_dual:.1f}%', 
                ha='center', va='bottom', fontsize=10, color=colors[2], fontweight='bold')
    
    fig.tight_layout()
    plt.subplots_adjust(bottom=0.15)  # 为图例留出空间
    plt.savefig(os.path.join(output_dir, 'three_models_defense_effectiveness.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("三种模型防御效果对比图已保存（改进版）")

def create_comprehensive_report(output_dir='output'):
    """创建综合报告"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 这里可以添加更多的报告内容
    report_content = """
网络流量检测与对抗防御实验报告
================================

实验概述:
- 使用Transformer-based模型进行网络流量检测
- 应用FGSM对抗训练增强模型鲁棒性
- 对比普通模型和对抗训练模型的性能

实验设置:
- 数据集: CIC-IDS2017网络流量数据
- 模型结构: 多层感知机(MLP)
- 对抗攻击: FGSM (Fast Gradient Sign Method)
- 训练轮数: 20 epochs
- 批大小: 64

实验结果:
详细结果请查看 model_results.txt 文件

生成图表:
1. training_history.png - 训练历史曲线
2. model_comparison.png - 模型性能对比
3. defense_effectiveness.png - 防御效果对比

结论:
对抗训练能够有效提升模型对对抗攻击的鲁棒性。
"""
    
    with open(os.path.join(output_dir, 'experiment_report.md'), 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print("实验报告已生成")