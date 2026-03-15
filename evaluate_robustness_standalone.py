# 独立鲁棒性评估脚本
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import os
import glob
from datetime import datetime

# 导入自定义模块
from data_preprocessing import load_and_preprocess_data
from model_definitions import NormalDefenseModel, AdversarialDefenseModel, DualDefenseModel
from robustness_evaluation import evaluate_robustness_multiple_models, auto_attack_evaluation

def load_trained_models(model_dir, input_dim, device):
    """加载已训练的模型"""
    models = {}
    
    # 加载普通防御模型
    normal_model = NormalDefenseModel(input_dim).to(device)
    normal_path = os.path.join(model_dir, 'normal_defense_model.pth')
    if os.path.exists(normal_path):
        normal_model.load_state_dict(torch.load(normal_path, map_location=device))
        models['Normal_Defense'] = normal_model
        print(f"已加载普通防御模型: {normal_path}")
    
    # 加载对抗防御模型
    adv_model = AdversarialDefenseModel(input_dim).to(device)
    adv_path = os.path.join(model_dir, 'adversarial_defense_model.pth')
    if os.path.exists(adv_path):
        adv_model.load_state_dict(torch.load(adv_path, map_location=device))
        models['Adversarial_Defense'] = adv_model
        print(f"已加载对抗防御模型: {adv_path}")
    
    # 加载双重防御模型
    dual_model = DualDefenseModel(input_dim).to(device)
    dual_path = os.path.join(model_dir, 'dual_defense_model.pth')
    if os.path.exists(dual_path):
        dual_model.load_state_dict(torch.load(dual_path, map_location=device))
        models['Dual_Defense'] = dual_model
        print(f"已加载双重防御模型: {dual_path}")
    
    return models

def find_latest_model_output():
    """找到最新的模型输出目录"""
    output_dirs = []
    for dir_name in os.listdir('output'):
        if dir_name.startswith('three_models_'):
            output_dirs.append(dir_name)
    
    if not output_dirs:
        return None
    
    # 按时间排序，返回最新的
    output_dirs.sort(reverse=True)
    return os.path.join('output', output_dirs[0])

def evaluate_single_dataset_robustness(dataset_key, dataset_filename, epsilon=0.1):
    """评估单个数据集的模型鲁棒性"""
    print(f"\n{'='*60}")
    print(f"开始评估数据集: {dataset_key}")
    print(f"数据文件: {dataset_filename}")
    print(f"{'='*60}")
    
    # 1. 数据预处理
    print("=== 阶段1: 数据预处理 ===")
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_preprocess_data(
        os.path.join('data', dataset_filename)
    )
    
    # 创建数据加载器
    test_dataset = TensorDataset(X_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # 2. 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 3. 查找并加载已训练的模型
    model_dir = find_latest_model_output()
    if not model_dir:
        print("错误: 未找到已训练的模型！请先运行训练脚本。")
        return None
    
    print(f"从目录加载模型: {model_dir}")
    input_dim = X_train.shape[1]
    models = load_trained_models(model_dir, input_dim, device)
    
    if not models:
        print("错误: 未找到任何可用的模型文件！")
        return None
    
    # 4. 鲁棒性评估
    print("\n=== 阶段2: 鲁棒性评估 ===")
    robustness_results = evaluate_robustness_multiple_models(
        models, device, test_loader, 
        attack_types=['fgsm', 'pgd', 'cw'], 
        epsilon=epsilon
    )
    
    # 5. AutoAttack综合评估
    print("\n=== 阶段3: AutoAttack综合评估 ===")
    auto_attack_results = {}
    for model_name, model in models.items():
        print(f"\n评估 {model_name} 的AutoAttack鲁棒性...")
        auto_results = auto_attack_evaluation(model, device, test_loader, epsilon)
        auto_attack_results[model_name] = auto_results
    
    # 6. 保存综合评估结果
    output_dir = os.path.join(model_dir, 'robustness_evaluation')
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    results_file = os.path.join(output_dir, f'comprehensive_robustness_{dataset_key}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("综合鲁棒性评估报告\n")
        f.write("="*80 + "\n\n")
        f.write(f"评估时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据集: {dataset_key}\n")
        f.write(f"数据文件: {dataset_filename}\n")
        f.write(f"对抗扰动强度 (epsilon): {epsilon}\n")
        f.write(f"测试样本数量: {len(X_test)}\n\n")
        
        # 基础鲁棒性评估结果
        f.write("1. 基础鲁棒性评估结果\n")
        f.write("-" * 50 + "\n")
        
        for model_name, model_results in robustness_results.items():
            f.write(f"\n{model_name} 模型:\n")
            f.write(f"  干净样本准确率: {model_results['clean_accuracy']:.4f}\n")
            
            for attack_type, attack_results in model_results['attack_results'].items():
                f.write(f"  {attack_type.upper()} 攻击:\n")
                f.write(f"    对抗样本准确率: {attack_results['adversarial_accuracy']:.4f}\n")
                f.write(f"    攻击成功率: {attack_results['attack_success_rate']:.4f}\n")
                f.write(f"    鲁棒性指标: {attack_results['robustness']:.4f}\n")
        
        # AutoAttack评估结果
        f.write(f"\n2. AutoAttack综合评估结果\n")
        f.write("-" * 50 + "\n")
        
        for model_name, auto_results in auto_attack_results.items():
            f.write(f"\n{model_name} 模型:\n")
            f.write(f"  平均鲁棒性: {auto_results['average_robustness']:.4f}\n")
            f.write(f"  最大攻击成功率: {auto_results['max_attack_success_rate']:.4f}\n")
        
        # 模型对比分析
        f.write(f"\n3. 模型鲁棒性对比分析\n")
        f.write("-" * 50 + "\n")
        
        f.write("模型\t\t\t干净准确率\tFGSM鲁棒性\tPGD鲁棒性\tCW鲁棒性\t平均鲁棒性\n")
        f.write("-" * 80 + "\n")
        
        for model_name, model_results in robustness_results.items():
            clean_acc = model_results['clean_accuracy']
            fgsm_rob = model_results['attack_results'].get('fgsm', {}).get('robustness', 0)
            pgd_rob = model_results['attack_results'].get('pgd', {}).get('robustness', 0)
            cw_rob = model_results['attack_results'].get('cw', {}).get('robustness', 0)
            avg_rob = auto_attack_results[model_name]['average_robustness']
            
            f.write(f"{model_name[:20]:20s}\t{clean_acc:.4f}\t\t{fgsm_rob:.4f}\t\t{pgd_rob:.4f}\t\t{cw_rob:.4f}\t\t{avg_rob:.4f}\n")
        
        # 防御效果提升分析
        f.write(f"\n4. 防御效果提升分析\n")
        f.write("-" * 50 + "\n")
        
        if 'Normal_Defense' in robustness_results and 'Dual_Defense' in robustness_results:
            normal_avg = np.mean([
                robustness_results['Normal_Defense']['attack_results']['fgsm']['robustness'],
                robustness_results['Normal_Defense']['attack_results']['pgd']['robustness'],
                robustness_results['Normal_Defense']['attack_results']['cw']['robustness']
            ])
            
            dual_avg = np.mean([
                robustness_results['Dual_Defense']['attack_results']['fgsm']['robustness'],
                robustness_results['Dual_Defense']['attack_results']['pgd']['robustness'],
                robustness_results['Dual_Defense']['attack_results']['cw']['robustness']
            ])
            
            improvement = ((dual_avg - normal_avg) / normal_avg) * 100 if normal_avg > 0 else 0
            
            f.write(f"普通防御模型平均鲁棒性: {normal_avg:.4f}\n")
            f.write(f"双重防御模型平均鲁棒性: {dual_avg:.4f}\n")
            f.write(f"鲁棒性提升幅度: {improvement:.2f}%\n")
    
    print(f"\n综合鲁棒性评估结果已保存到: {results_file}")
    
    return {
        'dataset': dataset_key,
        'robustness_results': robustness_results,
        'auto_attack_results': auto_attack_results,
        'results_file': results_file
    }

def main():
    """主函数"""
    print("=== 网络流量检测模型鲁棒性评估系统 ===")
    
    # 数据集映射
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
    
    print("\n可用的数据集:")
    for i, (key, filename) in enumerate(DATASET_MAPPING.items(), 1):
        print(f"{i}. {key} - {filename}")
    
    print("\n选择评估模式:")
    print("1. 评估所有数据集")
    print("2. 评估单个数据集")
    print("3. 评估最新的训练结果")
    
    choice = input("请输入选择 (1/2/3): ").strip()
    
    epsilon = 0.1  # 默认对抗扰动强度
    epsilon_input = input(f"请输入对抗扰动强度 epsilon (默认: {epsilon}): ").strip()
    if epsilon_input:
        try:
            epsilon = float(epsilon_input)
        except ValueError:
            print("输入无效，使用默认值")
    
    all_results = []
    
    if choice == '1':
        # 评估所有数据集
        for dataset_key, dataset_filename in DATASET_MAPPING.items():
            if os.path.exists(os.path.join('data', dataset_filename)):
                result = evaluate_single_dataset_robustness(dataset_key, dataset_filename, epsilon)
                if result:
                    all_results.append(result)
            else:
                print(f"警告: 数据文件不存在: {dataset_filename}")
    
    elif choice == '2':
        # 评估单个数据集
        dataset_choice = input("请输入数据集编号: ").strip()
        try:
            dataset_idx = int(dataset_choice) - 1
            dataset_keys = list(DATASET_MAPPING.keys())
            if 0 <= dataset_idx < len(dataset_keys):
                dataset_key = dataset_keys[dataset_idx]
                dataset_filename = DATASET_MAPPING[dataset_key]
                
                if os.path.exists(os.path.join('data', dataset_filename)):
                    result = evaluate_single_dataset_robustness(dataset_key, dataset_filename, epsilon)
                    if result:
                        all_results.append(result)
                else:
                    print(f"错误: 数据文件不存在: {dataset_filename}")
            else:
                print("错误: 无效的数据集编号")
        except ValueError:
            print("错误: 请输入有效的数字")
    
    elif choice == '3':
        # 评估最新的训练结果
        model_dir = find_latest_model_output()
        if model_dir:
            print(f"找到最新的模型目录: {model_dir}")
            
            # 尝试从dataset_info.txt读取数据集信息
            dataset_info_file = os.path.join(model_dir, 'dataset_info.txt')
            if os.path.exists(dataset_info_file):
                with open(dataset_info_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    for line in lines:
                        if line.startswith('训练数据集:'):
                            dataset_key = line.split(':')[1].strip()
                            break
                
                if dataset_key in DATASET_MAPPING:
                    dataset_filename = DATASET_MAPPING[dataset_key]
                    result = evaluate_single_dataset_robustness(dataset_key, dataset_filename, epsilon)
                    if result:
                        all_results.append(result)
                else:
                    print("无法确定数据集，请手动选择")
            else:
                print("无法找到数据集信息，请手动选择")
        else:
            print("错误: 未找到已训练的模型")
    
    else:
        print("错误: 无效的选择")
        return
    
    # 生成综合报告
    if all_results:
        print(f"\n{'='*80}")
        print("鲁棒性评估完成！")
        print(f"{'='*80}")
        print(f"共评估了 {len(all_results)} 个数据集")
        
        for result in all_results:
            print(f"- {result['dataset']}: {result['results_file']}")
        
        print(f"\n所有评估结果已保存到 output 目录中")

if __name__ == "__main__":
    main()