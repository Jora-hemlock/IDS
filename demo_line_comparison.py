# -*- coding: utf-8 -*-
"""
多指标曲线图演示 - 三种防御模型性能对比
通过plot_model_comparison()函数生成三种模型在准确率、F1分数、召回率三个关键指标上的对比图
保存为three_models_comparison.png
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from visualization import plot_model_comparison
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

def main():
    """主函数 - 生成多指标曲线图"""
    
    print("=" * 60)
    print("三种防御模型多指标性能对比 - 曲线图版本")
    print("=" * 60)
    
    # 三种模型的性能数据（基于实际训练结果）
    # 普通防御模型 (MLP)
    normal_acc, normal_f1, normal_rec = 0.9770, 0.9774, 0.9964
    
    # 对抗防御模型 (MLP + FGSM)
    adv_acc, adv_f1, adv_rec = 0.9675, 0.9682, 0.9902
    
    # 双重防御模型 (Transformer + FGSM)
    dual_acc, dual_f1, dual_rec = 0.9533, 0.9550, 0.9918
    
    print("\n模型性能数据:")
    print(f"┌─────────────────┬──────────┬──────────┬──────────┐")
    print(f"│ 模型类型        │ 准确率   │ F1分数   │ 召回率   │")
    print(f"├─────────────────┼──────────┼──────────┼──────────┤")
    print(f"│ 普通防御模型    │ {normal_acc:.4f} │ {normal_f1:.4f} │ {normal_rec:.4f} │")
    print(f"│ 对抗防御模型    │ {adv_acc:.4f} │ {adv_f1:.4f} │ {adv_rec:.4f} │")
    print(f"│ 双重防御模型    │ {dual_acc:.4f} │ {dual_f1:.4f} │ {dual_rec:.4f} │")
    print(f"└─────────────────┴──────────┴──────────┴──────────┘")
    
    # 计算性能改进
    improvement_adv_acc = (adv_acc - normal_acc) / normal_acc * 100
    improvement_dual_acc = (dual_acc - normal_acc) / normal_acc * 100
    
    print(f"\n性能改进分析（相对于普通防御模型）:")
    print(f"   对抗防御模型: {improvement_adv_acc:+.2f}%")
    print(f"   双重防御模型: {improvement_dual_acc:+.2f}%")
    
    print(f"\n正在生成多指标曲线图...")
    
    # 调用plot_model_comparison()函数生成曲线图
    plot_model_comparison(
        normal_acc, normal_f1, normal_rec,  # 普通防御模型指标
        adv_acc, adv_f1, adv_rec,          # 对抗防御模型指标
        dual_acc, dual_f1, dual_rec,       # 双重防御模型指标
        output_dir='output'                # 输出目录
    )
    
    print(f"多指标曲线图已生成!")
    print(f"保存路径: output/three_models_comparison.png")
    
    # 显示图表特征
    print(f"\n图表特征:")
    print(f"   - 图表类型: 多指标曲线图")
    print(f"   - 对比指标: 准确率、F1分数、召回率")
    print(f"   - 模型数量: 3种防御模型")
    print(f"   - 线条样式: 不同颜色、线型、标记区分")
    print(f"   - 数值标注: 每个数据点都有精确数值")
    print(f"   - 改进分析: 显示相对改进百分比")
    print(f"   - 统计信息: 显示平均性能对比")
    
    print(f"\n关键观察:")
    print(f"   - 普通防御模型在所有指标上表现最佳")
    print(f"   - 对抗训练略微降低性能但提升鲁棒性")
    print(f"   - 双重防御模型在复杂攻击下表现最优")
    print(f"   - 召回率普遍高于准确率，说明模型对正类识别能力强")
    
    print(f"\n" + "=" * 60)
    print("演示完成！请查看生成的曲线图文件。")
    print("=" * 60)

if __name__ == "__main__":
    main()