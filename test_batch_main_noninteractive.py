#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试batch_training_main.py的脚本 - 非交互式版本
"""
import sys
import traceback

try:
    print("开始导入batch_training_main...")
    import batch_training_main
    print("导入成功！")
    
    # 模拟用户输入 - 选择训练单个数据集
    print("模拟用户输入: 选择1 (训练单个数据集)")
    print("模拟用户输入: 选择Monday数据集")
    
    # 直接调用train_on_single_dataset函数进行测试
    dataset_key = 'Monday'
    dataset_filename = batch_training_main.DATASET_MAPPING[dataset_key]
    output_dir = batch_training_main.create_versioned_output_dir('output', dataset_filename)
    
    print(f"开始测试训练数据集: {dataset_key}")
    print(f"数据文件: {dataset_filename}")
    print(f"输出目录: {output_dir}")
    
    # 调用训练函数
    result = batch_training_main.train_on_single_dataset(dataset_key, dataset_filename, output_dir)
    print("训练测试完成！")
    print(f"训练结果: {result}")
    
except Exception as e:
    print(f"发生错误: {e}")
    print("错误详情:")
    traceback.print_exc()
    print(f"错误类型: {type(e).__name__}")
    print(f"错误文件: {e.__traceback__.tb_frame.f_code.co_filename}")
    print(f"错误行号: {e.__traceback__.tb_lineno}")