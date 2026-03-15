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

# 数据
model_names = ['普通防御', '对抗防御', '双重防御']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

accuracy = [0.9234, 0.9456, 0.9678]
f1 = [0.9156, 0.9389, 0.9623]
recall = [0.9089, 0.9323, 0.9589]

# 创建三个子图
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))

# 准确率
ax1.bar(model_names, accuracy, color=colors, alpha=0.8)
ax1.set_title('准确率对比')
ax1.set_ylabel('分数')
ax1.set_ylim(0.85, 1.0)
for i, v in enumerate(accuracy):
    ax1.text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

# F1分数
ax2.bar(model_names, f1, color=colors, alpha=0.8)
ax2.set_title('F1分数对比')
ax2.set_ylim(0.85, 1.0)
for i, v in enumerate(f1):
    ax2.text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

# 召回率
ax3.bar(model_names, recall, color=colors, alpha=0.8)
ax3.set_title('召回率对比')
ax3.set_ylim(0.85, 1.0)
for i, v in enumerate(recall):
    ax3.text(i, v + 0.002, f'{v:.4f}', ha='center', fontweight='bold')

plt.suptitle('三种防御模型性能指标分离对比')
plt.tight_layout()

# 保存
os.makedirs('output', exist_ok=True)
plt.savefig('output/separated_metrics_demo.png', dpi=300, bbox_inches='tight')
plt.close()

print("分离指标演示图已生成: output/separated_metrics_demo.png")