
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
