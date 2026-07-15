# -*- coding: utf-8 -*-
import pyaudio
import wave
import numpy as np
import os
from multiprocessing import Process

# 全局变量，用于跟踪当前正在播放的子进程
_current_process = None

def get_alarm_files(audio_dir, alarm_type):
    # 针对你本地图片中拼写为 "no-halmet.wav" 的情况进行自动兼容
    if alarm_type == "no-helmet" or alarm_type == "alarm1":
        zh_file = "no-halmet.wav"
        base_name = "no-helmet"
    elif alarm_type == "no-vest":
        zh_file = "no-vest.wav"
        base_name = "no-vest"
    elif alarm_type == "fall" or alarm_type == "alarm2":
        zh_file = "fall.wav"
        base_name = "fall"
    else:
        return []

    # 组合出该类型的中、英、日完整绝对路径
    return [
        os.path.join(audio_dir, "audio", zh_file),
        os.path.join(audio_dir, "audio", f"{base_name}-EN.wav"),
        os.path.join(audio_dir, "audio", f"{base_name}-JP.wav")
    ]

# 内部工作函数：在独立的子进程中顺序播放这三个音频
def _worker(audio_dir, alarm_type):
    audio_files = get_alarm_files(audio_dir, alarm_type)
    if not audio_files:
        return

    p = pyaudio.PyAudio()

    # 定义音量缩放系数：0.25 即原音量的四分之一
    VOLUME_SCALE = 0.25  

    for audio_file in audio_files:
        if not os.path.exists(audio_file):
            print(f"[Warning] Audio file missing, skip: {audio_file}")
            continue

        try:
            print(f"Executing playback (25% Vol): {os.path.basename(audio_file)}")
            with wave.open(audio_file, 'rb') as wf:
                # 检查是否为标准的 16位 PCM 格式 WAV
                is_16bit = (wf.getsampwidth() == 2)

                stream = p.open(
                    format=p.get_format_from_width(wf.getsampwidth()),
                    channels=wf.getnchannels(),
                    rate=wf.getframerate(),
                    output=True
                )

                data = wf.readframes(1024)
                while data:
                    if is_16bit:
                        # 1. 将原始字节流转换为 Int16 数组
                        audio_data_int16 = np.frombuffer(data, dtype=np.int16)
                        # 2. 乘以 0.25 缩减音量，并限制范围防止溢出爆音
                        scaled_data = np.clip(audio_data_int16 * VOLUME_SCALE, -32768, 32767).astype(np.int16)
                        # 3. 写入声卡
                        stream.write(scaled_data.tobytes())
                    else:
                        # 非16位音频原样输出
                        stream.write(data)
                        
                    data = wf.readframes(1024)

                stream.stop_stream()
                stream.close()
        except Exception as e:
            print(f"[Error] Failed to play {audio_file}: {e}")

    p.terminate()

# 公开查询接口：判断当前子进程是否还在运行
def is_running():
    global _current_process
    if _current_process is not None and _current_process.is_alive():
        return True
    return False

# 公开触发接口：启动多语种顺序播放
def trigger_alarm(audio_path, alarm_type):
    global _current_process
    
    # 再次双重检查：如果子进程还在运行，拒绝再次创建，彻底杜绝重复调用
    if is_running():
        return

    # 使用 Process 而不是 Thread 启动，保证音频播放和 Python 的 GIL 锁及 Flask 互不干扰
    _current_process = Process(target=_worker, args=(audio_path, alarm_type))
    _current_process.start()

if __name__ == '__main__':
    # 供本地测试使用
    trigger_alarm(".", "no-helmet")