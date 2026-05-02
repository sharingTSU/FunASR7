#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试WFST热词网络可视化诊断工具
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wfst_hotword_diagnostic import HotwordFSTBuilder, ArcActivationLogger, WFSTHotwordDiagnosticTool

def test_fst_builder():
    """测试FST构建器"""
    print("=" * 60)
    print("测试1: 热词FST图构建")
    print("=" * 60)
    
    hotwords = [
        {"text": "阿里云", "weight": 4},
        {"text": "通义", "weight": 2}
    ]
    
    print(f"\n热词列表: {hotwords}")
    
    builder = HotwordFSTBuilder(hotwords)
    
    print(f"\n状态数: {len(builder.states)}")
    print(f"普通弧数: {len(builder.arcs)}")
    print(f"Backoff弧数: {len(builder.backoff_arcs)}")
    print(f"终止状态: {builder.final_states}")
    
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    dot_file = os.path.join(output_dir, 'wfst_graph.dot')
    builder.export_to_dot(dot_file)
    
    print(f"\nDOT文件已保存到: {dot_file}")
    
    print("\nDOT文件内容预览 (前50行):")
    with open(dot_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for i, line in enumerate(lines[:50]):
            print(f"  {i+1:2d}: {line.rstrip()}")
    
    return True

def test_arc_logger():
    """测试弧激活日志记录器"""
    print("\n" + "=" * 60)
    print("测试2: 弧激活日志记录器")
    print("=" * 60)
    
    logger = ArcActivationLogger()
    
    print("\n记录一些模拟的弧激活事件...")
    
    for i in range(10):
        logger.log_activation(
            frame_idx=i,
            from_state=0 if i % 3 == 0 else i % 5,
            to_state=(i % 5) + 1,
            label=f"char_{i}",
            label_id=i,
            weight_gain=20.0 if i % 3 == 0 else -5.0,
            is_backoff=i % 4 == 0
        )
    
    print(f"\n共记录 {len(logger.logs)} 条日志")
    
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    os.makedirs(output_dir, exist_ok=True)
    
    report_file = os.path.join(output_dir, 'wfst_report.txt')
    logger.write_report(report_file)
    
    print(f"\n报告文件已保存到: {report_file}")
    
    print("\n报告文件内容预览:")
    with open(report_file, 'r', encoding='utf-8') as f:
        print(f.read())
    
    return True

def test_full_tool():
    """测试完整诊断工具"""
    print("\n" + "=" * 60)
    print("测试3: 完整诊断工具")
    print("=" * 60)
    
    funasr_path = os.path.join(os.path.dirname(__file__), 'FunASR7')
    hotwords_json = json.dumps([
        {"text": "阿里云", "weight": 4},
        {"text": "通义", "weight": 2}
    ])
    audio_path = os.path.join(os.path.dirname(__file__), 'test.wav')
    output_dir = os.path.join(os.path.dirname(__file__), 'output')
    
    print(f"\nFunASR路径: {funasr_path}")
    print(f"热词JSON: {hotwords_json}")
    print(f"音频路径: {audio_path}")
    print(f"输出目录: {output_dir}")
    
    tool = WFSTHotwordDiagnosticTool(
        funasr_path=funasr_path,
        hotwords_json=hotwords_json,
        audio_path=audio_path,
        output_dir=output_dir
    )
    
    tool.run()
    
    return True

def main():
    """主测试函数"""
    print("\n" + "#" * 60)
    print("# WFST热词网络可视化诊断工具 - 测试")
    print("#" * 60)
    
    try:
        test_fst_builder()
        test_arc_logger()
        test_full_tool()
        
        print("\n" + "=" * 60)
        print("所有测试完成!")
        print("=" * 60)
        
        output_dir = os.path.join(os.path.dirname(__file__), 'output')
        print(f"\n输出文件位于: {output_dir}")
        
        print("\n生成的文件:")
        for f in os.listdir(output_dir):
            fpath = os.path.join(output_dir, f)
            size = os.path.getsize(fpath)
            print(f"  - {f} ({size} 字节)")
        
    except Exception as e:
        print(f"\n测试过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == '__main__':
    main()
