#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分离指标图表演示脚本
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# 设置中文字体
font_path = "./fonts/msyh.ttc"
if os.path.exists(font_path):
    from matplotlib import font_manager
    font_manager.fontManager.addfont(font_path)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

def create_separated_charts():
    """创建分离指标图表"""
    
    # 模拟数据
    model_names = ['普通防御模型\n(MLP)', '对抗防御模型\n(MLP+FGSM)', '双重防御模型\n(Transformer+FGSM)']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    hatches = ['///', '\\\\\\\\', '|||']
    
    # 性能数据
    accuracy_scores = [0.9234, 0.9456, 0.9678]
    f1_scores = [0.9156, 0.9389, 0.9623]
    recall_scores = [0.9089, 0.9323, 0.9589]
    
    # 创建三个子图
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
    axes = [ax1, ax2, ax3]
    
    metrics_data = [
        ('准确率', accuracy_scores),
        ('F1分数', f1_scores),
        ('召回率', recall_scores)
    ]
    
    for idx, (metric_name, scores) in enumerate(metrics_data):
        ax = axes[idx]
        
        # 创建柱状图
        bars = ax.bar(model_names, scores, color=colors, alpha=0.8, width=0.6,
                     edgecolor='black', linewidth=1.2, hatch=hatches)
        
        # 设置标题和标签
        ax.set_title(f'{metric_name}对比', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylabel('分数', fontsize=12, fontweight='bold')
        ax.set_ylim(0.85, 1.0)
        
        # 添加数值标签
        for bar, score in zip(bars, scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                   f'{score:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 添加改进百分比（只在准确率图上）
        if idx == 0:
            improvement_adv = (scores[1] - scores[0]) / scores[0] * 100
            improvement_dual = (scores[2] - scores[0]) / scores[0] * 100
            
            ax.text(1, scores[1] + 0.008, f'+{improvement_adv:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[1], fontweight='bold')
            ax.text(2, scores[2] + 0.008, f'+{improvement_dual:.1f}%', 
                   ha='center', va='bottom', fontsize=10, color=colors[2], fontweight='bold')
        
        # 设置网格和格式
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.3f}'.format(y)))
    
    # 添加总标题
    fig.suptitle('三种防御模型性能指标对比分析', fontsize=18, fontweight='bold', y=0.98)
    
    # 调整布局
    plt.tight_layout()
    plt.subplots_adjust(top=0.92, bottom=0.15)
    
    # 保存图像
    os.makedirs('output', exist_ok=True)
    plt.savefig('output/three_models_comparison_separated.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("分离指标图表已生成: output/three_models_comparison_separated.png")
    
    # 创建单独的图表
    for metric_name, scores in metrics_data:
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
        plt.xticks(fontsize=11)
        
        # 添加改进百分比
        if metric_name == '准确率':
            improvement_adv = (scores[1] - scores[0]) / scores[0] * 100
            improvement_dual = (scores[2] - scores[0]) / scores[0] * 100
            
            plt.text(1, scores[1] + 0.008, f'+{improvement_adv:.1f}%', 
                    ha='center', va='bottom', fontsize=11, color=colors[1], fontweight='bold')
            plt.text(2, scores[2] + 0.008, f'+{improvement_dual:.1f}%', 
                    ha='center', va='bottom', fontsize=11, color=colors[2], fontweight='bold')
        
        plt.tight_layout()
        
        # 保存单独图表
        filename = f'output/{metric_name}_comparison.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"{metric_name}对比图已保存: {filename}")

if __name__ == "__main__":
    create_separated_charts()