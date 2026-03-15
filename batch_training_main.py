# 分批次训练主程序 - 支持周一至周五数据集训练
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
import glob
from datetime import datetime

# 导入自定义模块
from data_preprocessing import load_and_preprocess_data
from model_definitions import NormalDefenseModel, AdversarialDefenseModel, DualDefenseModel
from model_training import train_model, adversarial_training, dual_defense_training, evaluate_model
from robustness_evaluation import evaluate_robustness_multiple_models
from visualization import (
    plot_training_history_three_models, 
    plot_model_comparison, 
    save_results_to_file,
    plot_defense_effectiveness_improved
)

# 定义数据集映射
DATASET_MAPPING = {
    'Monday': 'Monday-WorkingHours.pcap_ISCX.csv',
    'Tuesday': 'Tuesday-WorkingHours.pcap_ISCX.csv', 
    'Wednesday': 'Wednesday-workingHours.pcap_ISCX.csv',
    'Thursday_Morning': 'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
    'Thursday_Afternoon': 'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
    'Friday_Morning': 'Friday-WorkingHours-Morning.pcap_ISCX.csv',
    'Friday_Afternoon_DDos': 'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
    'Friday_Afternoon_PortScan': 'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv'
}

def get_weekday_from_filename(filename):
    """从文件名提取星期信息"""
    weekday_map = {
        'Monday': '周一',
        'Tuesday': '周二', 
        'Wednesday': '周三',
        'Thursday': '周四',
        'Friday': '周五'
    }
    
    for key, chinese in weekday_map.items():
        if key in filename:
            return chinese
    return '未知'

def create_versioned_output_dir(base_dir='output', dataset_name=''):
    """创建带时间戳和数据集标识的输出目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 从数据集名称提取星期信息
    weekday = get_weekday_from_filename(dataset_name)
    
    if weekday != '未知':
        output_dir = os.path.join(base_dir, f"{weekday}_训练_{timestamp}")
    else:
        output_dir = os.path.join(base_dir, f"训练_{timestamp}")
    
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def train_on_single_dataset(dataset_key, dataset_filename, output_dir):
    """在单个数据集上训练三种模型"""
    print(f"\n=== 开始训练数据集: {dataset_key} ===")
    print(f"数据文件: {dataset_filename}")
    
    # 参数配置
    BATCH_SIZE = 64
    EPOCHS = 20
    EPSILON = 0.01  # 对抗扰动强度
    
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    
    # 1. 数据预处理
    print("\n=== 阶段1: 数据预处理 ===")
    filepath = os.path.join('data', dataset_filename)
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(filepath, output_dir)
    
    # 2. 创建数据加载器
    print("\n=== 阶段2: 创建数据加载器 ===")
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. 模型实例化
    print("\n=== 阶段3: 模型初始化 ===")
    input_dim = X_train.shape[1]
    
    # 三种防御模型
    model_normal = NormalDefenseModel(input_dim).to(device)  # 普通防御模型
    model_adv = AdversarialDefenseModel(input_dim).to(device)     # 对抗防御模型
    model_dual = DualDefenseModel(input_dim).to(device) # 双重防御模型
    
    # 优化器配置
    optimizer_normal = optim.Adam(model_normal.parameters(), lr=0.001)
    optimizer_adv = optim.Adam(model_adv.parameters(), lr=0.001)
    optimizer_dual = optim.Adam(model_dual.parameters(), lr=0.001)
    
    # 损失函数
    criterion = nn.BCELoss()
    
    # 4. 训练普通防御模型
    print("\n=== 阶段4: 训练普通防御模型 ===")
    normal_losses, normal_val_acc, normal_time = train_model(
        model_normal, device, train_loader, val_loader, 
        optimizer_normal, criterion, EPOCHS, 'normal_defense', output_dir
    )
    
    # 5. 训练对抗防御模型
    print("\n=== 阶段5: 训练对抗防御模型 ===")
    adv_losses, adv_val_acc, adv_time = adversarial_training(
        model_adv, device, train_loader, val_loader,
        optimizer_adv, criterion, EPSILON, EPOCHS, 'adversarial_defense', output_dir
    )
    
    # 6. 训练双重防御模型
    print("\n=== 阶段6: 训练双重防御模型 ===")
    dual_losses, dual_val_acc, dual_time = dual_defense_training(
        model_dual, device, train_loader, val_loader,
        optimizer_dual, criterion, EPSILON, EPOCHS, 'dual_defense', output_dir
    )
    
    # 7. 模型评估
    print("\n=== 阶段7: 模型评估 ===")
    normal_acc, normal_f1, normal_rec = evaluate_model(model_normal, device, test_loader)
    adv_acc, adv_f1, adv_rec = evaluate_model(model_adv, device, test_loader)
    dual_acc, dual_f1, dual_rec = evaluate_model(model_dual, device, test_loader)
    
    # 打印训练耗时统计
    print("\n=== 训练耗时统计 ===")
    print(f"普通防御模型训练耗时: {normal_time:.2f}秒")
    print(f"对抗防御模型训练耗时: {adv_time:.2f}秒")
    print(f"双重防御模型训练耗时: {dual_time:.2f}秒")
    print(f"\n总训练耗时: {normal_time + adv_time + dual_time:.2f}秒")
    
    # 8. 可视化
    print("\n=== 阶段8: 生成可视化结果 ===")
    plot_training_history_three_models(normal_losses, normal_val_acc, adv_losses, adv_val_acc, dual_losses, dual_val_acc, output_dir)
    plot_model_comparison(normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec, dual_acc, dual_f1, dual_rec, output_dir)
    save_results_to_file(normal_acc, normal_f1, normal_rec, adv_acc, adv_f1, adv_rec, dual_acc, dual_f1, dual_rec, output_dir)
    
    # 9. 鲁棒性评估
    print("\n=== 阶段9: 模型鲁棒性评估 ===")
    models_dict = {
        'Normal_Defense': model_normal,
        'Adversarial_Defense': model_adv,
        'Dual_Defense': model_dual
    }
    
    robustness_results = evaluate_robustness_multiple_models(
        models_dict, device, test_loader, 
        attack_types=['fgsm', 'pgd', 'cw'], 
        epsilon=EPSILON
    )
    
    # 10. 生成对抗防御效果对比（基于实际鲁棒性评估结果）
    print("\n=== 阶段10: 生成对抗防御效果对比 ===")
    attack_types = ['FGSM攻击', 'PGD攻击', 'CW攻击', 'AutoAttack']
    
    # 从鲁棒性评估结果中提取数据
    normal_scores = []
    adv_scores = []
    dual_scores = []
    
    for attack_type in ['fgsm', 'pgd', 'cw']:
        normal_scores.append(robustness_results['Normal_Defense']['attack_results'][attack_type]['adversarial_accuracy'])
        adv_scores.append(robustness_results['Adversarial_Defense']['attack_results'][attack_type]['adversarial_accuracy'])
        dual_scores.append(robustness_results['Dual_Defense']['attack_results'][attack_type]['adversarial_accuracy'])
    
    # AutoAttack使用平均鲁棒性
    normal_scores.append(np.mean(normal_scores))
    adv_scores.append(np.mean(adv_scores))
    dual_scores.append(np.mean(dual_scores))
    
    plot_defense_effectiveness_improved(normal_scores, adv_scores, dual_scores, attack_types, output_dir)
    
    # 11. 保存数据集信息
    with open(os.path.join(output_dir, 'dataset_info.txt'), 'w', encoding='utf-8') as f:
        f.write(f"训练数据集: {dataset_key}\n")
        f.write(f"数据文件: {dataset_filename}\n")
        f.write(f"训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"样本数量: {len(X_train) + len(X_val) + len(X_test)}\n")
        f.write(f"训练集: {len(X_train)} 样本\n")
        f.write(f"验证集: {len(X_val)} 样本\n")
        f.write(f"测试集: {len(X_test)} 样本\n")
        
        # 添加鲁棒性评估摘要
        f.write(f"\n=== 鲁棒性评估摘要 ===\n")
        for model_name, model_results in robustness_results.items():
            f.write(f"\n{model_name} 模型:\n")
            f.write(f"  干净样本准确率: {model_results['clean_accuracy']:.4f}\n")
            for attack_type, attack_results in model_results['attack_results'].items():
                f.write(f"  {attack_type.upper()} 鲁棒性: {attack_results['robustness']:.4f}\n")
                f.write(f"  {attack_type.upper()} 攻击成功率: {attack_results['attack_success_rate']:.4f}\n")
    
    print(f"\n=== {dataset_key} 数据集训练完成 ===")
    print(f"所有结果已保存到: {output_dir}")
    
    return {
        'dataset': dataset_key,
        'output_dir': output_dir,
        'performance': {
            'normal': {'acc': normal_acc, 'f1': normal_f1, 'rec': normal_rec},
            'adversarial': {'acc': adv_acc, 'f1': adv_f1, 'rec': adv_rec},
            'dual': {'acc': dual_acc, 'f1': dual_f1, 'rec': dual_rec}
        },
        'training_time': {
            'normal': normal_time,
            'adversarial': adv_time,
            'dual': dual_time
        },
        'robustness': robustness_results
    }

def main():
    """主函数 - 支持分批次训练"""
    print("=== 网络流量检测分批次训练系统 ===")
    print("可用的数据集:")
    for i, (key, filename) in enumerate(DATASET_MAPPING.items(), 1):
        weekday = get_weekday_from_filename(filename)
        print(f"{i}. {key} ({weekday}) - {filename}")
    
    print("\n训练选项:")
    print("1. 训练单个数据集")
    print("2. 训练所有数据集")
    print("3. 训练特定星期数据集（如所有周一数据）")
    
    choice = input("\n请选择训练模式 (1/2/3): ").strip()
    
    results = []
    
    if choice == '1':
        # 训练单个数据集
        dataset_key = input("请输入要训练的数据集键名 (如 Monday, Tuesday等): ").strip()
        if dataset_key in DATASET_MAPPING:
            output_dir = create_versioned_output_dir('output', DATASET_MAPPING[dataset_key])
            result = train_on_single_dataset(dataset_key, DATASET_MAPPING[dataset_key], output_dir)
            results.append(result)
        else:
            print("错误: 无效的数据集键名")
            return
    
    elif choice == '2':
        # 训练所有数据集
        print("\n开始训练所有数据集...")
        for dataset_key, filename in DATASET_MAPPING.items():
            output_dir = create_versioned_output_dir('output', filename)
            result = train_on_single_dataset(dataset_key, filename, output_dir)
            results.append(result)
    
    elif choice == '3':
        # 训练特定星期数据集
        weekday = input("请输入星期 (如 周一, 周二等): ").strip()
        
        # 反向映射
        weekday_map = {
            '周一': 'Monday',
            '周二': 'Tuesday', 
            '周三': 'Wednesday',
            '周四': 'Thursday',
            '周五': 'Friday'
        }
        
        if weekday in weekday_map:
            target_weekday = weekday_map[weekday]
            print(f"\n开始训练所有{weekday}数据集...")
            
            for dataset_key, filename in DATASET_MAPPING.items():
                if target_weekday in filename:
                    output_dir = create_versioned_output_dir('output', filename)
                    result = train_on_single_dataset(dataset_key, filename, output_dir)
                    results.append(result)
        else:
            print("错误: 无效的星期输入")
            return
    
    else:
        print("错误: 无效的选择")
        return
    
    # 生成综合报告
    if results:
        generate_summary_report(results)
        print("\n=== 所有训练任务完成 ===")
        print("训练结果汇总:")
        for result in results:
            print(f"\n数据集: {result['dataset']}")
            print(f"输出目录: {result['output_dir']}")
            print(f"普通模型准确率: {result['performance']['normal']['acc']:.4f}")
            print(f"对抗模型准确率: {result['performance']['adversarial']['acc']:.4f}")
            print(f"双重模型准确率: {result['performance']['dual']['acc']:.4f}")

def generate_summary_report(results):
    """生成训练结果汇总报告"""
    summary_dir = os.path.join('output', '训练汇总')
    os.makedirs(summary_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = os.path.join(summary_dir, f"训练汇总报告_{timestamp}.txt")
    
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("网络流量检测分批次训练汇总报告\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"训练数据集数量: {len(results)}\n\n")
        
        for i, result in enumerate(results, 1):
            f.write(f"第{i}个训练任务:\n")
            f.write(f"  数据集: {result['dataset']}\n")
            f.write(f"  输出目录: {result['output_dir']}\n")
            f.write(f"  训练耗时:\n")
            f.write(f"    普通模型: {result['training_time']['normal']:.2f}秒\n")
            f.write(f"    对抗模型: {result['training_time']['adversarial']:.2f}秒\n")
            f.write(f"    双重模型: {result['training_time']['dual']:.2f}秒\n")
            f.write(f"  模型性能:\n")
            f.write(f"    普通模型 - 准确率: {result['performance']['normal']['acc']:.4f}, ")
            f.write(f"F1: {result['performance']['normal']['f1']:.4f}, ")
            f.write(f"召回率: {result['performance']['normal']['rec']:.4f}\n")
            f.write(f"    对抗模型 - 准确率: {result['performance']['adversarial']['acc']:.4f}, ")
            f.write(f"F1: {result['performance']['adversarial']['f1']:.4f}, ")
            f.write(f"召回率: {result['performance']['adversarial']['rec']:.4f}\n")
            f.write(f"    双重模型 - 准确率: {result['performance']['dual']['acc']:.4f}, ")
            f.write(f"F1: {result['performance']['dual']['f1']:.4f}, ")
            f.write(f"召回率: {result['performance']['dual']['rec']:.4f}\n\n")
    
    print(f"训练汇总报告已保存到: {report_file}")

if __name__ == "__main__":
    main()