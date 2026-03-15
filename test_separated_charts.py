#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试分离指标图表功能
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from visualization import plot_model_comparison

def test_separated_charts():
    """测试分离指标图表"""
    print("=" * 60)
    print("测试分离指标图表功能")
    print("=" * 60)
    
    # 模拟三种模型的性能数据
    normal_acc, normal_f1, normal_rec = 0.9234, 0.9156, 0.9089
    adv_acc, adv_f1, adv_rec = 0.9456, 0.9389, 0.9323
    dual_acc, dual_f1, dual_rec = 0.9678, 0.9623, 0.9589
    
    print("输入数据:")
    print(f"普通防御模型: 准确率={normal_acc:.4f}, F1分数={normal_f1:.4f}, 召回率={normal_rec:.4f}")
    print(f"对抗防御模型: 准确率={adv_acc:.4f}, F1分数={adv_f1:.4f}, 召回率={adv_rec:.4f}")
    print(f"双重防御模型: 准确率={dual_acc:.4f}, F1分数={dual_f1:.4f}, 召回率={dual_rec:.4f}")
    print()
    
    # 调用修改后的函数
    plot_model_comparison(
        normal_acc, normal_f1, normal_rec,
        adv_acc, adv_f1, adv_rec,
        dual_acc, dual_f1, dual_rec,
        output_dir='output'
    )
    
    print("\n生成的文件:")
    print("1. three_models_comparison_separated.png - 三个指标并排对比图")
    print("2. 准确率_comparison.png - 准确率单独对比图")
    print("3. F1分数_comparison.png - F1分数单独对比图")
    print("4. 召回率_comparison.png - 召回率单独对比图")
    
    print("\n功能特点:")
    print("✓ 每个指标独立绘制，更清晰")
    print("✓ 统一的y轴范围便于对比")
    print("✓ 详细的数值标注")
    print("✓ 性能改进百分比显示")
    print("✓ 专业的图表样式")

if __name__ == "__main__":
    test_separated_charts()