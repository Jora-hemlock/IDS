# 模型鲁棒性评估系统

## 概述

本系统提供了完整的模型鲁棒性评估功能，包括对抗鲁棒性指标和攻击成功率评估。

## 鲁棒性评估指标

### 1. 对抗鲁棒性 (Adversarial Robustness)
定义模型在对抗攻击下的性能保持度：
```
Robustness = 对抗样本准确率 / 干净样本准确率
```

### 2. 攻击成功率 (Attack Success Rate, ASR)
衡量攻击方法的有效性：
```
ASR = 成功攻击样本数 / 总攻击样本数
```

## 支持的攻击类型

1. **FGSM (Fast Gradient Sign Method)**
   - 基于梯度符号的单步攻击
   - 快速但相对较弱

2. **PGD (Projected Gradient Descent)**
   - 基于投影梯度下降的迭代攻击
   - 比FGSM更强

3. **C&W (Carlini & Wagner)**
   - 基于优化的攻击方法
   - 较强的攻击能力

4. **AutoAttack**
   - 自适应攻击组合
   - 综合评估模型鲁棒性

## 使用方法

### 方法1: 集成到训练流程

运行主训练脚本，鲁棒性评估会自动集成：
```bash
python batch_training_main.py
```

训练完成后，鲁棒性评估结果会保存在：
- `output/three_models_XXXX/robustness_evaluation_results.txt`
- `output/three_models_XXXX/robustness_results.npy`

### 方法2: 独立评估已训练模型

使用独立评估脚本：
```bash
python evaluate_robustness_standalone.py
```

选择评估模式：
1. 评估所有数据集
2. 评估单个数据集  
3. 评估最新的训练结果

### 方法3: 快速测试

使用测试脚本验证功能：
```bash
python test_robustness.py
```

## 输出结果

### 1. 控制台输出
```
评估模型: Normal_Defense
==================================================
正在评估 FGSM 攻击下的鲁棒性...
  FGSM 攻击结果:
    对抗样本准确率: 0.8542
    攻击成功率: 0.1458
    鲁棒性: 0.9123
```

### 2. 文件输出

#### robustness_evaluation_results.txt
```
模型鲁棒性评估结果
============================================================

模型: Normal_Defense
----------------------------------------
干净样本准确率: 0.9365

对抗攻击评估结果:
  fgsm 攻击:
    对抗样本准确率: 0.8542
    攻击成功率: 0.1458
    鲁棒性: 0.9123

  pgd 攻击:
    对抗样本准确率: 0.8234
    攻击成功率: 0.1766
    鲁棒性: 0.8791

模型鲁棒性对比分析
============================================================
模型              干净准确率    FGSM鲁棒性    PGD鲁棒性    CW鲁棒性
------------------------------------------------------------
Normal_Defense    0.9365        0.9123        0.8791        0.8456
Adversarial_Defense 0.9452      0.9234        0.8967        0.8723
Dual_Defense      0.9521        0.9456        0.9234        0.9012
```

## 参数配置

### 对抗扰动强度 (epsilon)
- 默认值: 0.1
- 范围: 0.01 - 0.5
- 说明: 值越大，攻击越强，模型鲁棒性挑战越大

### 攻击类型配置
```python
attack_types = ['fgsm', 'pgd', 'cw']  # 可根据需要选择
```

### 批次大小
```python
batch_size = 64  # 根据GPU内存调整
```

## 文件结构

```
├── robustness_evaluation.py          # 鲁棒性评估核心模块
├── evaluate_robustness_standalone.py # 独立评估脚本
├── test_robustness.py                # 快速测试脚本
├── batch_training_main.py            # 主训练脚本（已集成鲁棒性评估）
└── output/
    └── three_models_XXXX/
        ├── robustness_evaluation_results.txt
        ├── robustness_results.npy
        └── robustness_evaluation/
            └── comprehensive_robustness_XXXX.txt
```

## 性能优化建议

1. **GPU加速**: 确保CUDA可用以加速评估
2. **批次大小**: 根据GPU内存调整batch_size
3. **攻击强度**: 从小epsilon开始测试，逐步增加
4. **数据采样**: 对于大数据集，可采样部分数据进行评估

## 扩展功能

### 添加新的攻击类型
在`robustness_evaluation.py`中添加新的攻击生成函数：
```python
def generate_new_attack(model, device, data, target, **kwargs):
    # 实现新的攻击方法
    return perturbed_data
```

### 自定义鲁棒性指标
修改`evaluate_robustness`函数，添加新的评估指标：
```python
# 添加自定义指标
custom_metric = calculate_custom_metric(...)
results['custom_metric'] = custom_metric
```

## 故障排除

### 常见问题

1. **内存不足**
   - 减小batch_size
   - 使用数据采样
   - 使用CPU评估

2. **模型加载失败**
   - 检查模型文件路径
   - 确认模型架构匹配
   - 检查PyTorch版本兼容性

3. **数据加载错误**
   - 检查数据文件路径
   - 确认数据格式正确
   - 检查预处理步骤

### 调试模式
在脚本中添加调试信息：
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 学术引用

如果您在研究中使用了本鲁棒性评估系统，请引用相关论文：

1. FGSM: Goodfellow et al. "Explaining and Harnessing Adversarial Examples"
2. PGD: Madry et al. "Towards Deep Learning Models Resistant to Adversarial Attacks"
3. C&W: Carlini & Wagner "Towards Evaluating the Robustness of Neural Networks"

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交Issue
- 发送邮件
- 技术讨论群