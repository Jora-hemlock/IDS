#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试batch_training_main.py的脚本
"""
import sys
import traceback

try:
    print("开始导入batch_training_main...")
    import batch_training_main
    print("导入成功！")
    
    print("开始运行main函数...")
    batch_training_main.main()
    print("运行完成！")
    
except Exception as e:
    print(f"发生错误: {e}")
    print("错误详情:")
    traceback.print_exc()
    print(f"错误类型: {type(e).__name__}")
    print(f"错误文件: {e.__traceback__.tb_frame.f_code.co_filename}")
    print(f"错误行号: {e.__traceback__.tb_lineno}")