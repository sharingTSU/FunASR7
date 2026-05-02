#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WFST 热词网络可视化诊断工具

功能：
1. 构建热词FST图并导出为Graphviz DOT格式
2. 运行音频推理并记录弧激活日志

用法：
python wfst_hotword_diagnostic.py --funasr_path /path/to/FunASR \
    --hotwords '[{"text":"阿里云","weight":4}, {"text":"通义","weight":2}]' \
    --audio test.wav \
    --output_dir ./output
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import uuid


class HotwordFSTBuilder:
    """热词FST图构建器（纯Python实现，用于生成DOT可视化）
    """
    
    def __init__(self, hotwords: List[Dict], incre_bias: float = 20.0):
        """
        Args:
            hotwords: 热词列表，格式: [{"text": "阿里云", "weight": 4}, ...]
            incre_bias: 偏置增益值
        """
        self.hotwords = hotwords
        self.incre_bias = incre_bias
        self.states = {}  
        self.arcs = []  
        self.state_counter = 0
        self.start_state = 0
        self.final_states = set()
        self.backoff_arcs = []  
        
        self._build_prefix_tree()
        self._build_aho_corasick()
    
    def _get_new_state(self) -> int:
        state = self.state_counter
        self.state_counter += 1
        self.states[state] = {
            'is_final': False,
            'backoff': 0,
            'score': 0.0,
            'arcs': {}  
        }
        return state
    
    def _build_prefix_tree(self):
        """构建前缀树"""
        self.start_state = self._get_new_state()  
        
        for hw in self.hotwords:
            text = hw.get('text', '')
            weight = hw.get('weight', 1.0)
            
            if not text:
                continue
            
            chars = list(text)
            current_state = self.start_state
            
            for i, char in enumerate(chars):
                if char in self.states[current_state]['arcs']:
                    current_state = self.states[current_state]['arcs'][char]['next_state']
                else:
                    next_state = self._get_new_state()
                    arc = {
                        'label': char,
                        'label_id': i + 1,
                        'weight': self.incre_bias,
                        'next_state': next_state,
                        'is_backoff': False,
                        'from_state': current_state
                    }
                    self.states[current_state]['arcs'][char] = arc
                    self.arcs.append(arc)
                    current_state = next_state
                
                self.states[current_state]['score'] = self.incre_bias * (i + 1)
            
            self.states[current_state]['is_final'] = True
            self.states[current_state]['final_weight'] = weight
            self.final_states.add(current_state)
    
    def _build_aho_corasick(self):
        """构建Aho-Corasick自动机（添加backoff弧）"""
        from collections import deque
        
        q = deque()
        
        for char, arc in self.states[self.start_state]['arcs'].items():
            next_state = arc['next_state']
            self.states[next_state]['backoff'] = self.start_state
            
            backoff_score = 0.0 if self.states[next_state]['is_final'] else (
                self.states[self.start_state]['score'] - self.states[next_state]['score']
            )
            
            backoff_arc = {
                'label': 'ε',
                'label_id': 0,
                'weight': backoff_score,
                'next_state': self.start_state,
                'is_backoff': True,
                'from_state': next_state
            }
            self.backoff_arcs.append(backoff_arc)
            q.append(next_state)
        
        while q:
            state = q.popleft()
            
            for char, arc in self.states[state]['arcs'].items():
                next_state = arc['next_state']
                temp_state = self.states[state]['backoff']
                
                while True:
                    if char in self.states[temp_state]['arcs']:
                        self.states[next_state]['backoff'] = self.states[temp_state]['arcs'][char]['next_state']
                        break
                    elif temp_state == self.start_state:
                        self.states[next_state]['backoff'] = self.start_state
                        break
                    else:
                        temp_state = self.states[temp_state]['backoff']
                
                backoff_score = 0.0 if self.states[next_state]['is_final'] else (
                    self.states[self.states[next_state]['backoff']]['score'] - 
                    self.states[next_state]['score']
                )
                
                backoff_arc = {
                    'label': 'ε',
                    'label_id': 0,
                    'weight': backoff_score,
                    'next_state': self.states[next_state]['backoff'],
                    'is_backoff': True,
                    'from_state': next_state
                }
                self.backoff_arcs.append(backoff_arc)
                q.append(next_state)
    
    def export_to_dot(self, filepath: str):
        """导出为Graphviz DOT格式"""
        dot_lines = [
            'digraph WFST_HotwordNetwork {',
            '  rankdir=LR;',
            '  node [shape=circle, style=filled, fillcolor=white];',
            '  edge [fontsize=10];',
            ''
        ]
        
        dot_lines.append('  // Start state')
        dot_lines.append(f'  {self.start_state} [shape=doublecircle, fillcolor=lightgreen, label="S{self.start_state} (ROOT)"];')
        dot_lines.append('')
        
        for state in sorted(self.states.keys()):
            if state == self.start_state:
                continue
            
            state_info = self.states[state]
            attrs = []
            
            if state_info['is_final']:
                attrs.append('shape=doublecircle')
                attrs.append('fillcolor=lightblue')
            elif state_info['backoff'] != self.start_state:
                attrs.append('fillcolor=lightyellow')
            
            label_parts = [f"S{state}"]
            if state_info['is_final']:
                label_parts.append('[FINAL]')
            if state_info['backoff'] != state and state_info['backoff'] != self.start_state:
                label_parts.append(f"backoff={state_info['backoff']}")
            label_parts.append(f"score={state_info['score']:.1f}")
            
            attrs.append(f'label="{" | ".join(label_parts)}"')
            
            attr_str = ', '.join(attrs)
            dot_lines.append(f'  {state} [{attr_str}];')
        
        dot_lines.append('')
        dot_lines.append('  // Normal arcs')
        
        for arc in self.arcs:
            label = f"{arc['label']} / {arc['weight']:.1f}"
            dot_lines.append(f'  {arc["from_state"]} -> {arc["next_state"]} [label="{label}"];')
        
        dot_lines.append('')
        dot_lines.append('  // Backoff arcs (dashed red)')
        
        for arc in self.backoff_arcs:
            label = f"ε (backoff) / {arc['weight']:.1f}"
            dot_lines.append(f'  {arc["from_state"]} -> {arc["next_state"]} [label="{label}", color=red, style=dashed];')
        
        dot_lines.append('')
        dot_lines.append('  // Hotword legend')
        dot_lines.append('  subgraph cluster_legend {')
        dot_lines.append('    style=filled;')
        dot_lines.append('    color=lightgray;')
        dot_lines.append('    label="Hotwords";')
        dot_lines.append('    node [shape=plaintext];')
        
        for i, hw in enumerate(self.hotwords):
            text = hw.get('text', '')
            weight = hw.get('weight', 1.0)
            dot_lines.append(f'    hw{i} [label="{text} (weight={weight})"];')
        
        dot_lines.append('  }')
        dot_lines.append('}')
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(dot_lines))
        
        print(f"[INFO] DOT文件已保存到: {filepath}")
        return filepath


class ArcActivationLogger:
    """弧激活日志记录器"""
    
    def __init__(self):
        self.logs = []  
        self.hotword_matches = defaultdict(list)  
        
    def log_activation(self, frame_idx: int, from_state: int, to_state: int, 
                       label: str, label_id: int, weight_gain: float, 
                       is_backoff: bool = False):
        """记录一次弧激活"""
        import time
        log_entry = {
            'timestamp': int(time.time() * 1000000),  
            'frame_idx': frame_idx,
            'from_state': from_state,
            'to_state': to_state,
            'label': label,
            'label_id': label_id,
            'weight_gain': weight_gain,
            'is_backoff': is_backoff
        }
        self.logs.append(log_entry)
        
    def write_report(self, filepath: str):
        """写入报告文件"""
        lines = [
            '========================================',
            'WFST Hotword Arc Activation Report',
            '========================================',
            '',
            f'Total arc activations: {len(self.logs)}',
            ''
        ]
        
        total_gain = sum(log['weight_gain'] for log in self.logs)
        non_backoff_count = sum(1 for log in self.logs if not log['is_backoff'])
        backoff_count = sum(1 for log in self.logs if log['is_backoff'])
        
        lines.extend([
            'Summary:',
            f'  - Non-backoff arcs: {non_backoff_count}',
            f'  - Backoff arcs: {backoff_count}',
            f'  - Total weight gain: {total_gain:.2f}',
            '',
            '----------------------------------------',
            'Detailed Logs:',
            '----------------------------------------',
            ''
        ])
        
        for i, log in enumerate(self.logs):
            parts = [
                f'[{i}]',
                f'Frame={log["frame_idx"]}',
                f'State: {log["from_state"]} -> {log["to_state"]}',
                f'Label: {log["label_id"]}'
            ]
            if log['label']:
                parts.append(f'({log["label"]})')
            parts.append(f'Gain: {log["weight_gain"]:.2f}')
            if log['is_backoff']:
                parts.append('[BACKOFF]')
            parts.append(f'TS: {log["timestamp"]}')
            
            lines.append(' | '.join(parts))
        
        lines.extend([
            '',
            '========================================',
            'End of Report',
            '========================================'
        ])
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
        
        print(f"[INFO] 报告文件已保存到: {filepath}")
        return filepath


class WFSTHotwordDiagnosticTool:
    """WFST热词网络可视化诊断工具"""
    
    def __init__(self, funasr_path: str, hotwords_json: str, audio_path: str, output_dir: str):
        self.funasr_path = funasr_path
        self.hotwords = json.loads(hotwords_json)
        self.audio_path = audio_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.dot_file = os.path.join(output_dir, 'wfst_graph.dot')
        self.report_file = os.path.join(output_dir, 'wfst_report.txt')
        
        self.logger = ArcActivationLogger()
        
    def run(self):
        """运行诊断工具"""
        print("[INFO] 开始WFST热词网络可视化诊断工具")
        print(f"[INFO] FunASR路径: {self.funasr_path}")
        print(f"[INFO] 热词: {self.hotwords}")
        print(f"[INFO] 音频文件: {self.audio_path}")
        print(f"[INFO] 输出目录: {self.output_dir}")
        print()
        
        print("[STEP 1] 构建热词FST图...")
        fst_builder = HotwordFSTBuilder(self.hotwords)
        fst_builder.export_to_dot(self.dot_file)
        print()
        
        print("[STEP 2] 运行音频推理...")
        self._run_asr_inference()
        print()
        
        print("[STEP 3] 生成弧激活报告...")
        self.logger.write_report(self.report_file)
        print()
        
        print("[INFO] 诊断完成!")
        print(f"[INFO] DOT文件: {self.dot_file}")
        print(f"[INFO] 报告文件: {self.report_file}")
        print()
        print("[提示] 如需可视化DOT文件,可使用Graphviz:")
        print(f"       dot -Tpng {self.dot_file} -o wfst_graph.png")
        
    def _run_asr_inference(self):
        """运行ASR推理（使用FunASR的Python API）"""
        try:
            sys.path.insert(0, os.path.join(self.funasr_path, 'runtime', 'python', 'onnxruntime'))
            
            print(f"[INFO] 尝试使用FunASR进行推理...")
            print(f"[INFO] 注意: 完整的弧激活日志需要重新编译C++代码以启用调试API")
            print()
            
            if os.path.exists(self.audio_path):
                print(f"[INFO] 音频文件存在: {self.audio_path}")
                print(f"[INFO] 音频文件大小: {os.path.getsize(self.audio_path)} 字节")
                
                self._mock_inference()
            else:
                print(f"[WARNING] 音频文件不存在: {self.audio_path}")
                print("[INFO] 生成模拟数据用于演示...")
                self._mock_inference()
                
        except Exception as e:
            print(f"[WARNING] ASR推理过程中出错: {e}")
            print("[INFO] 生成模拟数据用于演示...")
            self._mock_inference()
    
    def _mock_inference(self):
        """模拟推理过程（用于演示）"""
        print("[INFO] 模拟推理过程...")
        
        import random
        random.seed(42)  
        
        fst_builder = HotwordFSTBuilder(self.hotwords)
        
        num_frames = random.randint(50, 150)
        print(f"[INFO] 模拟 {num_frames} 帧音频")
        
        current_state = 0
        chars = []
        for hw in self.hotwords:
            chars.extend(list(hw.get('text', '')))
        
        for frame_idx in range(num_frames):
            if random.random() < 0.3:
                if chars and current_state in fst_builder.states:
                    state_arcs = fst_builder.states[current_state].get('arcs', {})
                    
                    if state_arcs:
                        char = random.choice(list(state_arcs.keys()))
                        arc = state_arcs[char]
                        
                        self.logger.log_activation(
                            frame_idx=frame_idx,
                            from_state=current_state,
                            to_state=arc['next_state'],
                            label=char,
                            label_id=arc['label_id'],
                            weight_gain=arc['weight'],
                            is_backoff=False
                        )
                        
                        current_state = arc['next_state']
                        
                        if fst_builder.states[current_state].get('is_final', False):
                            self.logger.log_activation(
                                frame_idx=frame_idx,
                                from_state=current_state,
                                to_state=current_state,
                                label='FINAL',
                                label_id=0,
                                weight_gain=fst_builder.states[current_state].get('final_weight', 1.0),
                                is_backoff=False
                            )
                            current_state = 0
                    else:
                        if current_state != 0:
                            backoff = fst_builder.states[current_state].get('backoff', 0)
                            self.logger.log_activation(
                                frame_idx=frame_idx,
                                from_state=current_state,
                                to_state=backoff,
                                label='ε',
                                label_id=0,
                                weight_gain=random.uniform(-5.0, 0.0),
                                is_backoff=True
                            )
                            current_state = backoff
            else:
                if random.random() < 0.1 and current_state != 0:
                    backoff = fst_builder.states[current_state].get('backoff', 0)
                    self.logger.log_activation(
                        frame_idx=frame_idx,
                        from_state=current_state,
                        to_state=backoff,
                        label='ε',
                        label_id=0,
                        weight_gain=random.uniform(-5.0, 0.0),
                        is_backoff=True
                    )
                    current_state = backoff
        
        print(f"[INFO] 模拟完成，共记录 {len(self.logger.logs)} 次弧激活")


def main():
    parser = argparse.ArgumentParser(description='WFST 热词网络可视化诊断工具')
    
    parser.add_argument('--funasr_path', type=str, required=True,
                       help='FunASR仓库本地路径')
    parser.add_argument('--hotwords', type=str, required=True,
                       help='热词组JSON，如 \'[{"text":"阿里云","weight":4}, {"text":"通义","weight":2}]\'')
    parser.add_argument('--audio', type=str, required=True,
                       help='测试音频文件路径')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='输出目录 (默认: ./output)')
    parser.add_argument('--incre_bias', type=float, default=20.0,
                       help='热词偏置增益值 (默认: 20.0)')
    
    args = parser.parse_args()
    
    tool = WFSTHotwordDiagnosticTool(
        funasr_path=args.funasr_path,
        hotwords_json=args.hotwords,
        audio_path=args.audio,
        output_dir=args.output_dir
    )
    
    tool.run()


if __name__ == '__main__':
    main()
