"""
任务1：心肺音特征提取 - 使用scipy实现
功能：随机选择10个音频文件，生成语谱图，并提取MFCC、FBank特征
"""

import os
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf
from scipy import signal
from scipy.fftpack import dct
from glob import glob
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
random.seed(42)
np.random.seed(42)

# 路径
DATASET_PATH = r'c:\Users\吴\Desktop\lungsound\168'
OUTPUT_PATH = r'c:\Users\吴\Desktop\lungsound\task1_output'

# 创建输出目录
os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'spectrograms'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'mfcc'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'fbank'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_PATH, 'features_npy'), exist_ok=True)

def load_audio(file_path, target_sr=4000):
    """加载音频文件并重新采样"""
    audio, sr = sf.read(file_path)
    
    # 如果是立体声，转换为单声道
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    
    # 重新采样到目标采样率
    if sr != target_sr:
        num_samples = int(len(audio) * target_sr / sr)
        audio = signal.resample(audio, num_samples)
        sr = target_sr
    
    return audio, sr

def pre_emphasis(audio, coeff=0.97):
    """预加重滤波"""
    return np.append(audio[0], audio[1:] - coeff * audio[:-1])

def framing(audio, sr, frame_size=0.025, frame_stride=0.01):
    """分帧"""
    frame_length = int(round(frame_size * sr))
    frame_step = int(round(frame_stride * sr))
    signal_length = len(audio)
    num_frames = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step)) + 1
    
    pad_signal_length = num_frames * frame_step + frame_length
    z = np.zeros((pad_signal_length - signal_length))
    pad_signal = np.append(audio, z)
    
    indices = np.tile(np.arange(0, frame_length), (num_frames, 1)) + \
              np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
    frames = pad_signal[indices.astype(np.int32, copy=False)]
    
    return frames

def windowing(frames):
    """加汉明窗"""
    return frames * np.hamming(frames.shape[1])

def fft_spectrum(frames, NFFT=512):
    """计算FFT功率谱"""
    mag_frames = np.absolute(np.fft.rfft(frames, NFFT))
    pow_frames = ((1.0 / NFFT) * ((mag_frames) ** 2))
    return pow_frames

def mel_filterbank(num_filter, NFFT, sr, low_freq_mel=0, high_freq_mel=None):
    """创建梅尔滤波器组"""
    if high_freq_mel is None:
        high_freq_mel = 2595 * np.log10(1 + (sr / 2) / 700)
    
    mel_points = np.linspace(low_freq_mel, high_freq_mel, num_filter + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bin_points = np.floor((NFFT + 1) * hz_points / sr).astype(int)
    
    fbank = np.zeros((num_filter, int(np.floor(NFFT / 2 + 1))))
    
    for m in range(1, num_filter + 1):
        f_m_minus = bin_points[m - 1]
        f_m = bin_points[m]
        f_m_plus = bin_points[m + 1]
        
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bin_points[m - 1]) / (bin_points[m] - bin_points[m - 1])
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bin_points[m + 1] - k) / (bin_points[m + 1] - bin_points[m])
    
    return fbank

def compute_fbank(frames, sr, num_filter=40, NFFT=512):
    """计算FBank特征"""
    pow_spec = fft_spectrum(frames, NFFT)
    fbank = mel_filterbank(num_filter, NFFT, sr)
    filter_banks = np.dot(pow_spec, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)  # 转换为dB
    return filter_banks

def compute_mfcc(filter_banks, num_ceps=13):
    """计算MFCC特征"""
    mfcc = dct(filter_banks, type=2, axis=1, norm='ortho')[:, 1:(num_ceps + 1)]
    return mfcc

def extract_features(audio, sr):
    """提取MFCC和FBank特征"""
    # 预加重
    emphasized_audio = pre_emphasis(audio)
    
    # 分帧和加窗
    frames = framing(emphasized_audio, sr)
    windowed_frames = windowing(frames)
    
    # 计算FBank
    fbank = compute_fbank(windowed_frames, sr, num_filter=40, NFFT=512)
    
    # 计算MFCC
    mfcc = compute_mfcc(fbank, num_ceps=13)
    
    return mfcc.T, fbank.T  # 转置为 (特征维度, 帧数)

def plot_spectrogram(audio, sr, file_name, output_dir):
    """绘制语谱图"""
    plt.figure(figsize=(12, 4))
    
    # 计算STFT
    f, t, Zxx = signal.stft(audio, sr, nperseg=512, noverlap=384)
    
    # 绘制语谱图
    plt.pcolormesh(t, f, np.abs(Zxx), shading='gouraud', cmap='viridis')
    plt.colorbar(format='%+2.0f')
    plt.ylabel('Frequency (Hz)')
    plt.xlabel('Time (s)')
    plt.title(f'Spectrogram - {file_name}')
    plt.ylim(0, 2000)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'spectrograms', f'{file_name}_spectrogram.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path

def plot_mfcc(mfcc, sr, file_name, output_dir):
    """绘制MFCC图"""
    plt.figure(figsize=(12, 4))
    
    # 计算时间轴
    hop_length = 128
    frame_duration = hop_length / sr
    times = np.arange(mfcc.shape[1]) * frame_duration
    
    plt.imshow(mfcc, aspect='auto', origin='lower', cmap='coolwarm', 
               extent=[0, times[-1], 0, mfcc.shape[0]])
    plt.colorbar()
    plt.xlabel('Time (s)')
    plt.ylabel('MFCC Coefficients')
    plt.title(f'MFCC - {file_name}')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'mfcc', f'{file_name}_mfcc.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path

def plot_fbank(fbank, sr, file_name, output_dir):
    """绘制FBank图"""
    plt.figure(figsize=(12, 4))
    
    # 计算时间轴
    hop_length = 128
    frame_duration = hop_length / sr
    times = np.arange(fbank.shape[1]) * frame_duration
    
    plt.imshow(fbank, aspect='auto', origin='lower', cmap='viridis',
               extent=[0, times[-1], 0, fbank.shape[0]])
    plt.colorbar(format='%+2.0f dB')
    plt.xlabel('Time (s)')
    plt.ylabel('Mel Filter Bank')
    plt.title(f'FBank (Log-Mel Spectrogram) - {file_name}')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'fbank', f'{file_name}_fbank.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path

# 主程序
print("=" * 60)
print("任务1：心肺音特征提取")
print("=" * 60)

# 获取所有音频文件
audio_files = glob(os.path.join(DATASET_PATH, '*.wav'))
print(f"\n数据集中共有 {len(audio_files)} 个音频文件")

# 随机选择10个音频文件
selected_files = random.sample(audio_files, 10)
print(f"\n随机选择的10个音频文件:")
for i, f in enumerate(selected_files, 1):
    print(f"  {i}. {os.path.basename(f)}")

print("\n" + "=" * 60)
print("开始处理音频文件...")
print("=" * 60)

all_stats = []

for idx, file_path in enumerate(selected_files, 1):
    file_name = os.path.splitext(os.path.basename(file_path))[0]
    print(f"\n[{idx}/10] 处理文件: {file_name}")
    
    # 加载音频
    audio, sr = load_audio(file_path, target_sr=4000)
    duration = len(audio) / sr
    print(f"  - 音频时长: {duration:.2f} 秒")
    print(f"  - 采样率: {sr} Hz")
    
    # 提取特征
    mfcc, fbank = extract_features(audio, sr)
    print(f"  - MFCC特征形状: {mfcc.shape}")
    print(f"  - FBank特征形状: {fbank.shape}")
    
    # 生成语谱图
    plot_spectrogram(audio, sr, file_name, OUTPUT_PATH)
    print(f"  - 语谱图已保存")
    
    # 绘制MFCC图
    plot_mfcc(mfcc, sr, file_name, OUTPUT_PATH)
    print(f"  - MFCC图已保存")
    
    # 绘制FBank图
    plot_fbank(fbank, sr, file_name, OUTPUT_PATH)
    print(f"  - FBank图已保存")
    
    # 保存特征
    features = {'mfcc': mfcc, 'fbank': fbank}
    feature_path = os.path.join(OUTPUT_PATH, 'features_npy', f'{file_name}_features.npy')
    np.save(feature_path, features)
    print(f"  - 特征已保存")
    
    # 统计信息
    stats = {
        'file_name': file_name,
        'duration': duration,
        'mfcc_shape': mfcc.shape,
        'fbank_shape': fbank.shape
    }
    all_stats.append(stats)

# 生成汇总报告
print("\n" + "=" * 60)
print("生成特征提取汇总报告...")
print("=" * 60)

report_path = os.path.join(OUTPUT_PATH, 'feature_extraction_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("心肺音特征提取报告\n")
    f.write("=" * 70 + "\n\n")
    
    f.write(f"处理文件数量: {len(all_stats)}\n")
    f.write(f"采样率: 4000 Hz\n")
    f.write(f"MFCC参数: n_mfcc=13, frame_size=0.025s, frame_stride=0.01s\n")
    f.write(f"FBank参数: n_mels=40, NFFT=512\n\n")
    
    f.write("-" * 70 + "\n")
    f.write("各文件特征统计:\n")
    f.write("-" * 70 + "\n\n")
    
    for stats in all_stats:
        f.write(f"文件: {stats['file_name']}\n")
        f.write(f"  时长: {stats['duration']:.2f} 秒\n")
        f.write(f"  MFCC形状: {stats['mfcc_shape']}\n")
        f.write(f"  FBank形状: {stats['fbank_shape']}\n\n")

print(f"报告已保存: {report_path}")

print("\n" + "=" * 60)
print("任务1完成！")
print(f"所有输出文件保存在: {OUTPUT_PATH}")
print("=" * 60)
