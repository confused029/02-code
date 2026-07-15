# -*- coding: utf-8 -*-
import cv2
import threading
import os
from flask import Flask, Response, jsonify, request
# 导入同目录下的播放器模块
import alarm_player

app = Flask(__name__)

# 全局变量：用于在网络接口层判断当前是否正在播放警报
current_playing_status = False

# ================= 摄像头视频流 =================
def generate_frames():
    # 0 代表本地USB摄像头或CSI摄像头
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    camera.release()

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ================= 警报触发接收路由（含严格防重机制） =================
@app.route('/trigger_alarm', methods=['POST', 'GET'])
def trigger_alarm():
    global current_playing_status
    
    # 接收电脑端发来的类型：'no-helmet'、'no-vest' 或 'fall'
    alarm_type = request.values.get('type', 'no-helmet') 
    
    # 1. 核心网络拦截：检查播放器模块或本接口是否处于繁忙状态
    if current_playing_status or alarm_player.is_running():
        print(f"Rejected duplicate request for: {alarm_type} (Previous audio is still playing).")
        return jsonify({"status": "ignored", "reason": "Another alarm sequence is currently playing"})
        
    # 2. 状态锁定
    current_playing_status = True
    
    # 3. 异步调用本地 alarm_player.py 的触发函数，传入当前脚本目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    alarm_player.trigger_alarm(current_dir, alarm_type)
    
    return jsonify({"status": "success", "triggered_type": alarm_type, "volume": "25%"})

# 定时检查器：在后台定期刷新网络层的锁状态（防止播放层释放了但网络层未同步）
def sync_lock_status():
    global current_playing_status
    if not alarm_player.is_running():
        current_playing_status = False
    threading.Timer(0.5, sync_lock_status).start()

if __name__ == '__main__':
    # 启动锁同步定时器
    sync_lock_status()
    
    print("==========================================================")
    print("Orange Pi main routing service started successfully!")
    print("Anti-duplicate system: Activated")
    print("Video Stream: http://0.0.0.0:8081/video_feed")
    print("Trigger URL format: http://0.0.0.0:8081/trigger_alarm?type=no-helmet")
    print("==========================================================")
    app.run(host='0.0.0.0', port=8081, debug=False, threaded=True)