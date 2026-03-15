# -*- coding: utf-8 -*-
import matplotlib.pyplot as plt
import numpy as np

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号

def test_bar_chart():
    """测试柱状图"""
    # 数据
    attack_types = ['FGSM攻击', 'PGD攻击', 'C&W攻击']
    normal_scores = [0.623, 0.451, 0.524]
    adv_scores = [0.752, 0.623, 0.687]
    dual_scores = [0.852, 0.786, 0.724]
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 柱状图设置
    x = np.arange(len(attack_types))
    width = 0.25
    
    # 绘制柱状图
    bars1 = ax.bar(x - width, normal_scores, width, label='普通防御模型', 
                   color='#1f77b4', alpha=0.8)
    bars2 = ax.bar(x, adv_scores, width, label='对抗防御模型', 
                   color='#ff7f0e', alpha=0.8)
    bars3 = ax.bar(x + width, dual_scores, width, label='双重防御模型', 
                   color='#2ca02c', alpha=0.8)
    
    # 设置属性
    ax.set_xlabel('对抗攻击类型')
    ax.set_ylabel('模型准确率')
    ax.set_title('三种防御模型对比 - 柱状图')
    ax.set_xticks(x)
    ax.set_xticklabels(attack_types)
    ax.legend()
    ax.set_ylim(0, 1.0)
    
    # 添加数值标签
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{height:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('test_bar_chart.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("柱状图已生成：test_bar_chart.png")

def test_line_chart():
    """测试曲线图"""
    # 数据
    epochs = range(1, 21)
    normal_acc = [0.6 + i*0.02 for i in epochs]
    adv_acc = [0.55 + i*0.025 for i in epochs]
    dual_acc = [0.5 + i*0.03 for i in epochs]
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 绘制曲线图
    ax.plot(epochs, normal_acc, 'o-', label='普通防御模型', color='#1f77b4')
    ax.plot(epochs, adv_acc, 's--', label='对抗防御模型', color='#ff7f0e')
    ax.plot(epochs, dual_acc, '^-.', label='双重防御模型', color='#2ca02c')
    
    # 设置属性
    ax.set_xlabel('训练轮数')
    ax.set_ylabel('准确率')
    ax.set_title('三种防御模型训练历史 - 曲线图')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0.4, 1.0)
    
    plt.tight_layout()
    plt.savefig('test_line_chart.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("曲线图已生成：test_line_chart.png")

if __name__ == "__main__":
    print("=== 测试柱状图 ===")
    test_bar_chart()
    
    print("\n=== 测试曲线图 ===")
    test_line_chart()