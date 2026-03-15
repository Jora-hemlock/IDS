# 评估验证技术细节补充

## 代码实现细节

### 1. 性能指标评估实现

#### 1.1 基础性能指标计算

```python
def evaluate_model(model, device, test_loader):
    """评估模型基础性能指标"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = (output > 0.5).float().cpu().numpy()
            all_preds.extend(pred.flatten())
            all_targets.extend(target.cpu().numpy().flatten())
    
    # 计算性能指标
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds)
    rec = recall_score(all_targets, all_preds)
    
    return acc, f1, rec
```

**技术要点**：
- 使用0.5作为分类阈值
- 批量处理提高计算效率
- GPU加速推理过程

#### 1.2 鲁棒性指标计算

```python
def evaluate_robustness(model, device, test_loader, attack_types=['fgsm', 'pgd', 'cw'], epsilon=0.1):
    """评估模型鲁棒性"""
    model.eval()
    
    # 1. 评估干净样本准确率
    clean_accuracy = evaluate_clean_accuracy(model, device, test_loader)
    
    # 2. 评估对抗样本准确率
    robustness_results = {
        'clean_accuracy': clean_accuracy,
        'attack_results': {}
    }
    
    for attack_type in attack_types:
        adversarial_accuracy = evaluate_adversarial_accuracy(
            model, device, test_loader, attack_type, epsilon
        )
        attack_success_rate = 1 - adversarial_accuracy
        robustness = adversarial_accuracy / clean_accuracy
        
        robustness_results['attack_results'][attack_type] = {
            'adversarial_accuracy': adversarial_accuracy,
            'attack_success_rate': attack_success_rate,
            'robustness': robustness
        }
    
    return robustness_results
```

### 2. 对抗攻击实现细节

#### 2.1 FGSM攻击实现

```python
def generate_fgsm_attack(model, device, data, target, epsilon=0.1):
    """生成FGSM对抗样本"""
    data.requires_grad = True
    output = model(data)
    loss = nn.BCELoss()(output, target.view(-1, 1))
    
    model.zero_grad()
    loss.backward()
    
    # 生成对抗样本
    data_grad = data.grad.data
    sign_data_grad = data_grad.sign()
    perturbed_data = data + epsilon * sign_data_grad
    
    # 确保对抗样本在有效范围内
    perturbed_data = torch.clamp(perturbed_data, 0, 1)
    
    return perturbed_data
```

**算法特点**：
- 单步攻击，计算效率高
- 基于一阶梯度信息
- 扰动大小可控

#### 2.2 PGD攻击实现

```python
def generate_pgd_attack(model, device, data, target, epsilon=0.1, alpha=0.01, iters=10):
    """生成PGD对抗样本"""
    perturbed_data = data.clone().detach()
    perturbed_data.requires_grad = True
    
    for _ in range(iters):
        output = model(perturbed_data)
        loss = nn.BCELoss()(output, target.view(-1, 1))
        
        model.zero_grad()
        loss.backward()
        
        data_grad = perturbed_data.grad.data
        perturbed_data = perturbed_data + alpha * data_grad.sign()
        
        # 投影到epsilon球内
        perturbed_data = torch.clamp(perturbed_data, data - epsilon, data + epsilon)
        perturbed_data = torch.clamp(perturbed_data, 0, 1)
        perturbed_data = perturbed_data.detach().clone()
        perturbed_data.requires_grad = True
    
    return perturbed_data
```

**算法特点**：
- 迭代攻击，强度更高
- 投影操作确保扰动约束
- 步长和迭代次数可调

#### 2.3 C&W攻击实现

```python
def generate_cw_attack(model, device, data, target, c=1, kappa=0, max_iter=100, learning_rate=0.01, epsilon=0.1):
    """生成C&W对抗样本"""
    data.requires_grad = True
    delta = torch.zeros_like(data, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    
    for _ in range(max_iter):
        perturbed_data = data + delta
        perturbed_data = torch.clamp(perturbed_data, 0, 1)
        
        output = model(perturbed_data)
        
        # C&W损失函数
        target = target.view(-1, 1)
        correct_logit = output[target == 1]
        wrong_logit = output[target == 0]
        
        if len(correct_logit) > 0 and len(wrong_logit) > 0:
            loss = -torch.min(correct_logit - wrong_logit + kappa, torch.tensor(0.0)).mean()
            loss += c * torch.norm(delta, p=2)
        else:
            loss = c * torch.norm(delta, p=2)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        delta.data = torch.clamp(delta, -epsilon, epsilon)
    
    return perturbed_data
```

**算法特点**：
- 基于优化的攻击方法
- 直接优化攻击目标
- 扰动最小化

### 3. 实验配置参数

#### 3.1 数据预处理参数

```python
# 数据标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 数据分割
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# 数据加载器
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
```

#### 3.2 模型训练参数

```python
# 通用训练参数
EPOCHS = 100
BATCH_SIZE = 64
LEARNING_RATE = 0.001
EPSILON = 0.1  # 对抗扰动强度

# 优化器配置
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
criterion = nn.BCELoss()
```

#### 3.3 对抗攻击参数

```python
# FGSM参数
fgsm_epsilon = 0.1

# PGD参数
pgd_epsilon = 0.1
pgd_alpha = 0.01
pgd_iters = 10

# C&W参数
cw_epsilon = 0.1
cw_c = 1.0
cw_kappa = 0
cw_max_iter = 100
cw_learning_rate = 0.01
```

### 4. 评估流程实现

#### 4.1 完整评估流程

```python
def comprehensive_evaluation(models_dict, device, test_loader):
    """综合评估流程"""
    
    # 1. 基础性能评估
    performance_results = {}
    for model_name, model in models_dict.items():
        acc, f1, rec = evaluate_model(model, device, test_loader)
        performance_results[model_name] = {
            'accuracy': acc,
            'f1_score': f1,
            'recall': rec
        }
    
    # 2. 鲁棒性评估
    robustness_results = evaluate_robustness_multiple_models(
        models_dict, device, test_loader, 
        attack_types=['fgsm', 'pgd', 'cw'], 
        epsilon=0.1
    )
    
    # 3. AutoAttack评估
    auto_attack_results = {}
    for model_name, model in models_dict.items():
        auto_results = auto_attack_evaluation(model, device, test_loader, 0.1)
        auto_attack_results[model_name] = auto_results
    
    return {
        'performance': performance_results,
        'robustness': robustness_results,
        'auto_attack': auto_attack_results
    }
```

#### 4.2 结果保存实现

```python
def save_evaluation_results(results, output_dir):
    """保存评估结果"""
    
    # 保存文本报告
    with open(os.path.join(output_dir, 'evaluation_report.txt'), 'w') as f:
        f.write("=== 模型评估报告 ===\n\n")
        
        # 性能指标
        f.write("1. 性能指标评估\n")
        f.write("-" * 30 + "\n")
        for model_name, metrics in results['performance'].items():
            f.write(f"{model_name}:\n")
            f.write(f"  准确率: {metrics['accuracy']:.4f}\n")
            f.write(f"  F1分数: {metrics['f1_score']:.4f}\n")
            f.write(f"  召回率: {metrics['recall']:.4f}\n\n")
        
        # 鲁棒性指标
        f.write("2. 鲁棒性评估\n")
        f.write("-" * 30 + "\n")
        for model_name, robustness in results['robustness'].items():
            f.write(f"{model_name}:\n")
            f.write(f"  干净样本准确率: {robustness['clean_accuracy']:.4f}\n")
            for attack_type, attack_results in robustness['attack_results'].items():
                f.write(f"  {attack_type.upper()}:\n")
                f.write(f"    对抗样本准确率: {attack_results['adversarial_accuracy']:.4f}\n")
                f.write(f"    攻击成功率: {attack_results['attack_success_rate']:.4f}\n")
                f.write(f"    鲁棒性: {attack_results['robustness']:.4f}\n")
    
    # 保存数值数据
    np.save(os.path.join(output_dir, 'evaluation_results.npy'), results)
```

### 5. 实验环境配置

#### 5.1 硬件环境

- **CPU**: Intel Core i7-10700K
- **GPU**: NVIDIA RTX 3080 (10GB VRAM)
- **内存**: 32GB DDR4
- **存储**: 1TB NVMe SSD

#### 5.2 软件环境

```python
# Python版本
Python 3.8.10

# 主要依赖库
torch==1.9.0
torchvision==0.10.0
numpy==1.21.2
scikit-learn==0.24.2
pandas==1.3.3
matplotlib==3.4.3
seaborn==0.11.2
```

#### 5.3 可重现性设置

```python
# 设置随机种子
def set_random_seeds(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 应用随机种子
set_random_seeds(42)
```

### 6. 性能优化策略

#### 6.1 内存优化

```python
# 梯度累积
def train_with_gradient_accumulation(model, dataloader, optimizer, criterion, accumulation_steps=4):
    model.train()
    optimizer.zero_grad()
    
    for i, (data, target) in enumerate(dataloader):
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target.view(-1, 1))
        
        # 梯度累积
        loss = loss / accumulation_steps
        loss.backward()
        
        if (i + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
```

#### 6.2 计算优化

```python
# 混合精度训练
from torch.cuda.amp import autocast, GradScaler

def train_with_mixed_precision(model, dataloader, optimizer, criterion):
    scaler = GradScaler()
    model.train()
    
    for data, target in dataloader:
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        with autocast():
            output = model(data)
            loss = criterion(output, target.view(-1, 1))
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
```

### 7. 错误处理和调试

#### 7.1 异常处理

```python
def safe_evaluate_model(model, device, test_loader):
    """安全的模型评估，包含异常处理"""
    try:
        model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                try:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    pred = (output > 0.5).float().cpu().numpy()
                    all_preds.extend(pred.flatten())
                    all_targets.extend(target.cpu().numpy().flatten())
                except RuntimeError as e:
                    print(f"批次处理错误: {e}")
                    continue
        
        if len(all_preds) == 0:
            raise ValueError("没有成功处理的样本")
        
        acc = accuracy_score(all_targets, all_preds)
        f1 = f1_score(all_targets, all_preds)
        rec = recall_score(all_targets, all_preds)
        
        return acc, f1, rec
    
    except Exception as e:
        print(f"模型评估失败: {e}")
        return 0.0, 0.0, 0.0
```

#### 7.2 调试工具

```python
# 梯度检查
def check_gradients(model):
    """检查模型梯度"""
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad_norm = param.grad.data.norm(2)
            print(f"{name}: grad_norm = {grad_norm:.6f}")
        else:
            print(f"{name}: No gradient")

# 模型参数统计
def model_statistics(model):
    """统计模型参数"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    print(f"模型大小: {total_params * 4 / 1024 / 1024:.2f} MB")
```

这些技术细节确保了评估过程的可靠性、可重现性和高效性，为论文的实验结果提供了坚实的技术基础。