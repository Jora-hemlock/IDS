# -*- coding: utf-8 -*-
# 测试多指标曲线图功能
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from visualization import plot_model_comparison
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

def test_line_comparison():
    """测试多指标曲线图"""
    
    # 模拟三种模型的性能数据
    normal_acc, normal_f1, normal_rec = 0.9770, 0.9774, 0.9964
    adv_acc, adv_f1, adv_rec = 0.9675, 0.9682, 0.9902
    dual_acc, dual_f1, dual_rec = 0.9533, 0.9550, 0.9918
    
    print("=== 测试多指标曲线图 ===")
    print(f"普通防御模型: 准确率={normal_acc:.4f}, F1分数={normal_f1:.4f}, 召回率={normal_rec:.4f}")
    print(f"对抗防御模型: 准确率={adv_acc:.4f}, F1分数={adv_f1:.4f}, 召回率={adv_rec:.4f}")
    print(f"双重防御模型: 准确率={dual_acc:.4f}, F1分数={dual_f1:.4f}, 召回率={dual_rec:.4f}")
    
    # 调用修改后的函数生成曲线图
    plot_model_comparison(
        normal_acc, normal_f1, normal_rec,
        adv_acc, adv_f1, adv_rec,
        dual_acc, dual_f1, dual_rec,
        output_dir='output'
    )
    
    print("多指标曲线图已生成并保存为: output/three_models_comparison.png")

if __name__ == "__main__":
    test_line_comparison()