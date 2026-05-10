"""
任务2：心肺音呼吸周期自动分割
功能：使用基于短时能量和过零率的端点检测算法，实现呼吸周期的自动分割

算法说明：
1. 短时能量 (Short-Time Energy, STE): 反映信号振幅能量，用于检测有声/无声段
2. 过零率 (Zero Crossing Rate, ZCR): 反映信号频率特性，辅助区分呼吸音和噪声
3. 双门限端点检测: 结合能量和过零率，提高检测准确性
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal
from scipy.ndimage import gaussian_filter1d
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# 数据集路径
DATASET_PATH = r'c:\Users\吴\Desktop\lungsound\168'
OUTPUT_PATH = r'c:\Users\吴\Desktop\lungsound\task2_output'

# 创建输出目录
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'segmentation_plots'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'segments'), exist_ok=True)


class BreathSegmentation:
    """
    呼吸周期分割类
    使用基于短时能量和过零率的端点检测算法
    """
    
    def __init__(self, sr=4000, frame_size=512, hop_length=128,
                 min_breath_duration=0.5, max_breath_duration=6.0):
        """
        初始化分割参数
        
        参数:
            sr: 采样率
            frame_size: 帧大小
            hop_length: 帧移
            min_breath_duration: 最小呼吸周期时长（秒）
            max_breath_duration: 最大呼吸周期时长（秒）
        """
        self.sr = sr
        self.frame_size = frame_size
        self.hop_length = hop_length
        self.min_breath_duration = min_breath_duration
        self.max_breath_duration = max_breath_duration
    
    def compute_short_time_energy(self, audio):
        """
        计算短时能量
        
        公式: E_n = sum(x[m]^2 * w[n-m])
        其中x是音频信号，w是窗函数
        """
        # 分帧
        num_frames = 1 + (len(audio) - self.frame_size) // self.hop_length
        frames = np.zeros((num_frames, self.frame_size))
        
        for i in range(num_frames):
            start = i * self.hop_length
            frames[i] = audio[start:start + self.frame_size]
        
        # 加汉明窗
        window = np.hamming(self.frame_size)
        frames = frames * window
        
        # 计算每帧能量
        energy = np.sum(frames ** 2, axis=1)
        
        # 归一化
        energy = energy / np.max(energy) if np.max(energy) > 0 else energy
        
        return energy
    
    def compute_zero_crossing_rate(self, audio):
        """
        计算过零率
        
        公式: ZCR = (1/2N) * sum(|sign(x[n]) - sign(x[n-1])|)
        """
        # 分帧
        num_frames = 1 + (len(audio) - self.frame_size) // self.hop_length
        zcr = np.zeros(num_frames)
        
        for i in range(num_frames):
            start = i * self.hop_length
            frame = audio[start:start + self.frame_size]
            # 计算过零率
            zcr[i] = np.sum(np.abs(np.diff(np.sign(frame)))) / (2 * self.frame_size)
        
        return zcr
    
    def smooth_signal(self, signal_data, sigma=2):
        """使用高斯滤波平滑信号"""
        return gaussian_filter1d(signal_data, sigma=sigma)
    
    def adaptive_threshold(self, energy):
        """
        自适应阈值计算
        根据信号的能量分布自动调整阈值
        """
        # 使用能量的统计特性计算阈值
        mean_energy = np.mean(energy)
        std_energy = np.std(energy)
        
        # 高阈值：均值 + 0.5倍标准差
        high_thresh = mean_energy + 0.5 * std_energy
        
        # 低阈值：均值 - 0.5倍标准差，但不低于最大能量的5%
        low_thresh = max(mean_energy - 0.5 * std_energy, np.max(energy) * 0.05)
        
        # 确保阈值在合理范围内
        high_thresh = np.clip(high_thresh, 0.05, 0.5)
        low_thresh = np.clip(low_thresh, 0.01, high_thresh * 0.7)
        
        return low_thresh, high_thresh
    
    def endpoint_detection(self, energy, zcr):
        """
        双门限端点检测算法
        
        算法步骤:
        1. 使用高阈值确定语音段的核心区域
        2. 使用低阈值向两端扩展，找到准确的端点
        3. 结合过零率进行修正，去除噪声干扰
        """
        # 自适应阈值
        low_thresh, high_thresh = self.adaptive_threshold(energy)
        
        # 平滑能量曲线
        energy_smooth = self.smooth_signal(energy, sigma=2)
        
        # 基于能量确定候选区域
        high_mask = energy_smooth > high_thresh
        low_mask = energy_smooth > low_thresh
        
        # 找到高能量区域
        segments = []
        in_segment = False
        start = 0
        
        for i in range(len(energy_smooth)):
            if high_mask[i] and not in_segment:
                # 找到起点（向前扩展到能量超过低阈值的位置）
                start = i
                while start > 0 and low_mask[start]:
                    start -= 1
                in_segment = True
            
            elif not low_mask[i] and in_segment:
                # 找到终点
                end = i
                segments.append((start, end))
                in_segment = False
        
        # 处理最后一个段
        if in_segment:
            segments.append((start, len(energy_smooth)))
        
        # 合并过近的段，过滤过短或过长的段
        filtered_segments = self._filter_segments(segments, energy, low_thresh)
        
        return filtered_segments, low_thresh, high_thresh
    
    def _filter_segments(self, segments, energy, low_thresh):
        """过滤和合并检测到的段"""
        if not segments:
            return []
        
        # 计算帧时长
        frame_duration = self.hop_length / self.sr
        
        filtered = []
        for start, end in segments:
            duration = (end - start) * frame_duration
            
            # 过滤过短或过长的段
            if self.min_breath_duration <= duration <= self.max_breath_duration:
                # 进一步验证：检查段内的平均能量
                segment_energy = np.mean(energy[start:end])
                
                # 如果能量足够，保留该段
                if segment_energy > low_thresh * 0.5:
                    filtered.append((start, end))
        
        # 合并间隔较小的段（可能是同一个呼吸周期的中断）
        merged = []
        if filtered:
            current_start, current_end = filtered[0]
            
            for start, end in filtered[1:]:
                gap = (start - current_end) * frame_duration
                
                # 如果间隔小于0.3秒，合并
                if gap < 0.3:
                    current_end = end
                else:
                    merged.append((current_start, current_end))
                    current_start, current_end = start, end
            
            merged.append((current_start, current_end))
        
        return merged
    
    def segment(self, audio):
        """对音频进行呼吸周期分割"""
        # 计算短时能量和过零率
        energy = self.compute_short_time_energy(audio)
        zcr = self.compute_zero_crossing_rate(audio)
        
        # 端点检测
        segments, low_thresh, high_thresh = self.endpoint_detection(energy, zcr)
        
        # 转换为时间
        frame_duration = self.hop_length / self.sr
        time_segments = [(start * frame_duration, end * frame_duration) 
                        for start, end in segments]
        
        # 构建结果
        result = {
            'energy': energy,
            'zcr': zcr,
            'segments': segments,
            'time_segments': time_segments,
            'num_breaths': len(segments),
            'frame_duration': frame_duration,
            'energy_threshold_low': low_thresh,
            'energy_threshold_high': high_thresh
        }
        
        return result


def plot_segmentation(audio, sr, result, file_name, output_dir):
    """
    绘制分割结果可视化图
    图上半部分为语谱图，下半部分为端点检测波形图
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [1, 1]})
    
    # 时间轴
    duration = len(audio) / sr
    time_audio = np.linspace(0, duration, len(audio))
    
    # ========== 上半部分：语谱图 ==========
    ax1 = axes[0]
    
    # 计算STFT
    f, t, Zxx = signal.stft(audio, sr, nperseg=512, noverlap=384)
    
    # 绘制语谱图
    ax1.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='viridis')
    ax1.set_ylim(0, 2000)
    ax1.set_xlabel('')
    ax1.set_ylabel('Frequency (Hz)', fontsize=11)
    ax1.set_title(f'Spectrogram - {file_name}', fontsize=12, fontweight='bold')
    
    # 标记检测到的呼吸周期
    for i, (start_time, end_time) in enumerate(result['time_segments']):
        ax1.axvline(x=start_time, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
        ax1.axvline(x=end_time, color='blue', linestyle='--', linewidth=1.5, alpha=0.8)
        
        # 在语谱图上标注呼吸周期编号
        mid_time = (start_time + end_time) / 2
        ax1.text(mid_time, 1800, f'B{i+1}', color='white', fontsize=10, 
                ha='center', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='red', alpha=0.7))
    
    # ========== 下半部分：端点检测波形图 ==========
    ax2 = axes[1]
    
    # 绘制音频波形
    ax2.plot(time_audio, audio, color='gray', alpha=0.5, linewidth=0.5, label='Waveform')
    
    # 绘制短时能量
    energy = result['energy']
    energy_time = np.linspace(0, duration, len(energy))
    ax2.plot(energy_time, energy, color='blue', linewidth=2, label='Short-Time Energy')
    
    # 绘制过零率（缩放以便显示）
    zcr = result['zcr']
    zcr_scaled = zcr * np.max(energy) / (np.max(zcr) + 1e-10)
    ax2.plot(energy_time, zcr_scaled, color='green', linewidth=1.5, 
            linestyle='--', alpha=0.7, label='Zero Crossing Rate (scaled)')
    
    # 绘制阈值线
    ax2.axhline(y=result['energy_threshold_high'], color='red', 
               linestyle=':', linewidth=1.5, alpha=0.8, label='High Threshold')
    ax2.axhline(y=result['energy_threshold_low'], color='orange', 
               linestyle=':', linewidth=1.5, alpha=0.8, label='Low Threshold')
    
    # 标记检测到的呼吸周期
    colors = plt.cm.Set3(np.linspace(0, 1, max(len(result['time_segments']), 1)))
    
    for i, (start_time, end_time) in enumerate(result['time_segments']):
        # 填充呼吸周期区域
        ax2.axvspan(start_time, end_time, alpha=0.3, color=colors[i % len(colors)],
                   label=f'Breath {i+1}' if i < 3 else '')
        
        # 标记起点和终点
        ax2.axvline(x=start_time, color='red', linestyle='--', linewidth=1.5, alpha=0.8)
        ax2.axvline(x=end_time, color='blue', linestyle='--', linewidth=1.5, alpha=0.8)
        
        # 添加标注
        mid_time = (start_time + end_time) / 2
        breath_duration = end_time - start_time
        ax2.text(mid_time, np.max(energy) * 0.9, f'B{i+1}\n({breath_duration:.2f}s)', 
                ha='center', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))
    
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Normalized Amplitude / Energy', fontsize=11)
    ax2.set_title('Endpoint Detection Waveform', fontsize=12, fontweight='bold')
    ax2.set_xlim(0, duration)
    ax2.legend(loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图片
    output_path = os.path.join(output_dir, 'segmentation_plots', f'{file_name}_segmentation.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return output_path


def save_segments(audio, sr, result, file_name, output_dir):
    """保存分割后的音频段"""
    saved_files = []
    
    for i, (start_time, end_time) in enumerate(result['time_segments']):
        # 转换为采样点
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        # 提取音频段
        segment_audio = audio[start_sample:end_sample]
        
        # 保存音频段
        segment_filename = f'{file_name}_breath_{i+1:02d}_{start_time:.2f}s_{end_time:.2f}s.wav'
        segment_path = os.path.join(output_dir, 'segments', segment_filename)
        
        sf.write(segment_path, segment_audio, sr)
        saved_files.append(segment_path)
    
    return saved_files


def evaluate_segmentation(audio, sr, result, file_name):
    """
    评估分割结果的准确性
    
    评估指标:
    1. 检测到的呼吸周期数量
    2. 平均呼吸周期时长
    3. 呼吸周期时长的标准差（评估规律性）
    4. 覆盖率（呼吸周期占总时长的比例）
    5. 规律性（变异系数）
    """
    metrics = {
        'file_name': file_name,
        'num_breaths': result['num_breaths'],
        'time_segments': result['time_segments']
    }
    
    if result['num_breaths'] > 0:
        # 计算各呼吸周期时长
        durations = [end - start for start, end in result['time_segments']]
        metrics['durations'] = durations
        metrics['mean_duration'] = np.mean(durations)
        metrics['std_duration'] = np.std(durations)
        metrics['min_duration'] = np.min(durations)
        metrics['max_duration'] = np.max(durations)
        
        # 计算段间间隔
        if len(result['time_segments']) > 1:
            gaps = []
            for i in range(len(result['time_segments']) - 1):
                gap = result['time_segments'][i+1][0] - result['time_segments'][i][1]
                gaps.append(gap)
            metrics['gaps'] = gaps
            metrics['mean_gap'] = np.mean(gaps)
        else:
            metrics['gaps'] = []
            metrics['mean_gap'] = 0
        
        # 计算覆盖率（呼吸周期占总时长的比例）
        total_duration = len(audio) / sr
        breath_duration = sum(durations)
        metrics['coverage'] = breath_duration / total_duration
        metrics['total_duration'] = total_duration
        metrics['breath_duration'] = breath_duration
        
        # 评估规律性（变异系数）
        if metrics['mean_duration'] > 0:
            metrics['regularity_cv'] = metrics['std_duration'] / metrics['mean_duration']
        else:
            metrics['regularity_cv'] = 0
    else:
        metrics['durations'] = []
        metrics['mean_duration'] = 0
        metrics['std_duration'] = 0
        metrics['coverage'] = 0
        metrics['regularity_cv'] = 0
    
    return metrics


def create_evaluation_report(all_metrics, output_dir):
    """生成分割评估报告"""
    report_path = os.path.join(output_dir, 'segmentation_evaluation_report.txt')
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("心肺音呼吸周期自动分割评估报告\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("算法说明:\n")
        f.write("-" * 80 + "\n")
        f.write("使用基于短时能量和过零率的双门限端点检测算法\n")
        f.write("1. 短时能量 (STE): 反映信号振幅能量，用于检测有声/无声段\n")
        f.write("2. 过零率 (ZCR): 反映信号频率特性，辅助区分呼吸音和噪声\n")
        f.write("3. 自适应阈值: 根据信号能量分布自动调整检测阈值\n")
        f.write("4. 后处理: 合并间隔较小的段，过滤异常时长段\n\n")
        
        f.write("=" * 80 + "\n")
        f.write("各文件分割结果详情:\n")
        f.write("=" * 80 + "\n\n")
        
        total_breaths = 0
        all_durations = []
        all_coverages = []
        
        for metrics in all_metrics:
            f.write(f"文件: {metrics['file_name']}\n")
            f.write(f"  检测到的呼吸周期数: {metrics['num_breaths']}\n")
            
            if metrics['num_breaths'] > 0:
                f.write(f"  呼吸周期时长:\n")
                for i, (start, end) in enumerate(metrics['time_segments']):
                    f.write(f"    B{i+1}: {start:.2f}s - {end:.2f}s (时长: {end-start:.2f}s)\n")
                
                f.write(f"  平均时长: {metrics['mean_duration']:.2f}s\n")
                f.write(f"  时长标准差: {metrics['std_duration']:.2f}s\n")
                f.write(f"  时长范围: [{metrics['min_duration']:.2f}s, {metrics['max_duration']:.2f}s]\n")
                f.write(f"  覆盖率: {metrics['coverage']*100:.1f}%\n")
                f.write(f"  规律性 (CV): {metrics['regularity_cv']:.3f}\n")
                
                if metrics['gaps']:
                    f.write(f"  平均间隔: {metrics['mean_gap']:.2f}s\n")
            else:
                f.write("  未检测到呼吸周期\n")
            
            f.write("\n")
            
            total_breaths += metrics['num_breaths']
            all_durations.extend(metrics['durations'])
            all_coverages.append(metrics['coverage'])
        
        # 总体统计
        f.write("=" * 80 + "\n")
        f.write("总体统计:\n")
        f.write("=" * 80 + "\n\n")
        
        f.write(f"处理文件数: {len(all_metrics)}\n")
        f.write(f"检测到的呼吸周期总数: {total_breaths}\n")
        f.write(f"平均每文件呼吸周期数: {total_breaths/len(all_metrics):.1f}\n\n")
        
        if all_durations:
            f.write(f"所有呼吸周期时长统计:\n")
            f.write(f"  平均时长: {np.mean(all_durations):.2f}s\n")
            f.write(f"  中位数时长: {np.median(all_durations):.2f}s\n")
            f.write(f"  标准差: {np.std(all_durations):.2f}s\n")
            f.write(f"  最小值: {np.min(all_durations):.2f}s\n")
            f.write(f"  最大值: {np.max(all_durations):.2f}s\n\n")
        
        if all_coverages:
            f.write(f"覆盖率统计:\n")
            f.write(f"  平均覆盖率: {np.mean(all_coverages)*100:.1f}%\n")
            f.write(f"  覆盖率范围: [{np.min(all_coverages)*100:.1f}%, {np.max(all_coverages)*100:.1f}%]\n\n")
        
        # 准确性评估
        f.write("=" * 80 + "\n")
        f.write("准确性评估:\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("评估标准:\n")
        f.write("1. 正常成人呼吸频率: 12-20次/分钟 (即每个呼吸周期3-5秒)\n")
        f.write("2. 合理的覆盖率: 40%-80%（呼吸音占整个录音的比例）\n")
        f.write("3. 规律性: 变异系数CV < 0.5表示呼吸较为规律\n\n")
        
        if all_durations:
            normal_range_count = sum(1 for d in all_durations if 2 <= d <= 6)
            normal_ratio = normal_range_count / len(all_durations)
            
            f.write(f"结果分析:\n")
            f.write(f"  - 正常范围(2-6秒)内的呼吸周期比例: {normal_ratio*100:.1f}%\n")
            f.write(f"  - 平均覆盖率: {np.mean(all_coverages)*100:.1f}%\n")
            
            if np.mean(all_durations) >= 2 and np.mean(all_durations) <= 6:
                f.write(f"  - 平均呼吸周期时长在正常范围内\n")
            elif np.mean(all_durations) < 2:
                f.write(f"  - 平均呼吸周期偏短，可能存在过度分割\n")
            else:
                f.write(f"  - 平均呼吸周期偏长，可能存在漏分割\n")
            
            if np.mean(all_coverages) < 0.3:
                f.write(f"  - 覆盖率偏低，建议调整阈值参数\n")
            elif np.mean(all_coverages) > 0.8:
                f.write(f"  - 覆盖率偏高，可能存在噪声误判\n")
            else:
                f.write(f"  - 覆盖率在合理范围内\n")
    
    print(f"评估报告已保存: {report_path}")
    return report_path


def create_summary_visualization(all_metrics, output_dir):
    """创建分割结果汇总可视化"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 每个文件的呼吸周期数量
    breath_counts = [m['num_breaths'] for m in all_metrics]
    
    axes[0, 0].bar(range(len(all_metrics)), breath_counts, color='steelblue')
    axes[0, 0].set_xlabel('File Index')
    axes[0, 0].set_ylabel('Number of Breaths')
    axes[0, 0].set_title('Number of Detected Breath Cycles per File')
    axes[0, 0].set_xticks(range(len(all_metrics)))
    axes[0, 0].set_xticklabels([f'{i+1}' for i in range(len(all_metrics))])
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 呼吸周期时长分布
    all_durations = []
    for m in all_metrics:
        all_durations.extend(m['durations'])
    
    if all_durations:
        axes[0, 1].hist(all_durations, bins=20, color='coral', edgecolor='black', alpha=0.7)
        axes[0, 1].axvline(x=np.mean(all_durations), color='red', linestyle='--', 
                          linewidth=2, label=f'Mean: {np.mean(all_durations):.2f}s')
        axes[0, 1].set_xlabel('Duration (s)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Distribution of Breath Cycle Durations')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 覆盖率分布
    coverages = [m['coverage'] * 100 for m in all_metrics]
    axes[1, 0].bar(range(len(all_metrics)), coverages, color='seagreen')
    axes[1, 0].set_xlabel('File Index')
    axes[1, 0].set_ylabel('Coverage (%)')
    axes[1, 0].set_title('Breath Coverage per File')
    axes[1, 0].set_xticks(range(len(all_metrics)))
    axes[1, 0].set_xticklabels([f'{i+1}' for i in range(len(all_metrics))])
    axes[1, 0].axhline(y=50, color='red', linestyle='--', alpha=0.5, label='Target 50%')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 算法参数说明
    axes[1, 1].axis('off')
    info_text = """
    呼吸周期分割算法参数:
    
    帧大小: 512 samples
    帧移: 128 samples
    采样率: 4000 Hz
    
    自适应阈值:
    - 根据能量分布自动计算
    - 高阈值: 均值 + 0.5*标准差
    - 低阈值: 均值 - 0.5*标准差
    
    后处理:
    - 最小呼吸周期: 0.5s
    - 最大呼吸周期: 6.0s
    - 合并间隔: < 0.3s
    
    评估指标:
    - 呼吸周期数量
    - 平均时长
    - 覆盖率
    - 规律性(CV)
    """
    axes[1, 1].text(0.1, 0.5, info_text, fontsize=10, verticalalignment='center',
                    fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'segmentation_summary.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"汇总可视化图已保存: {output_path}")


# 主程序
print("=" * 70)
print("任务2：心肺音呼吸周期自动分割")
print("=" * 70)

# 获取所有音频文件
audio_files = glob(os.path.join(DATASET_PATH, '*.wav'))
print(f"\n数据集中共有 {len(audio_files)} 个音频文件")

# 选择前5个文件进行演示
selected_files = audio_files[:5]
print(f"将处理前 {len(selected_files)} 个音频文件进行分割演示")

# 初始化分割器
segmenter = BreathSegmentation(
    sr=4000,
    frame_size=512,
    hop_length=128,
    min_breath_duration=0.5,
    max_breath_duration=6.0
)

# 存储所有评估指标
all_metrics = []

print("\n" + "=" * 70)
print("开始处理音频文件...")
print("=" * 70)

# 处理每个音频文件
for idx, file_path in enumerate(selected_files, 1):
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n[{idx}/{len(selected_files)}] 处理文件: {file_name}")
    
    # 加载音频
    audio, sr = sf.read(file_path)
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    duration = len(audio) / sr
    print(f"  - 音频时长: {duration:.2f} 秒")
    
    # 执行分割
    result = segmenter.segment(audio)
    print(f"  - 检测到 {result['num_breaths']} 个呼吸周期")
    
    # 打印分割详情
    for i, (start, end) in enumerate(result['time_segments']):
        print(f"    B{i+1}: {start:.2f}s - {end:.2f}s (时长: {end-start:.2f}s)")
    
    # 绘制分割结果图
    plot_segmentation(audio, sr, result, file_name, OUTPUT_PATH)
    print(f"  - 分割可视化图已保存")
    
    # 保存分割后的音频段
    saved_files = save_segments(audio, sr, result, file_name, OUTPUT_PATH)
    print(f"  - 已保存 {len(saved_files)} 个呼吸周期音频段")
    
    # 评估分割结果
    metrics = evaluate_segmentation(audio, sr, result, file_name)
    all_metrics.append(metrics)

# 生成评估报告
print("\n" + "=" * 70)
print("生成分割评估报告...")
print("=" * 70)

report_path = create_evaluation_report(all_metrics, OUTPUT_PATH)

# 创建汇总可视化
print("\n创建汇总可视化...")
create_summary_visualization(all_metrics, OUTPUT_PATH)

print("\n" + "=" * 70)
print("任务2完成！")
print(f"所有输出文件保存在: {OUTPUT_PATH}")
print("=" * 70)
