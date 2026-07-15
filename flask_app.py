# -*- coding: utf-8 -*-
import os
import time
from flask import Flask, Response, jsonify

app = Flask(__name__)
_q_view = None  # 全局队列句柄

@app.route('/')
def index():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(current_dir, 'index.html')
    
    # 尝试用 UTF-8 读取
    try:
        with open(html_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception:
        # 如果失败（比如文件实际是 GBK 编码），自动无缝切换到 GBK 读取
        try:
            with open(html_path, 'r', encoding='gbk', errors='ignore') as f:
                return f.read()
        except Exception as e:
            return f"Failed to load index.html: {str(e)}"

def generate_frames():
    while True:
        if _q_view and not _q_view.empty():
            data = _q_view.get()
            img_bytes = data["img"]
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + bytes(img_bytes) + b'\r\n')
        else:
            time.sleep(0.03)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    if _q_view and not _q_view.empty():
        try:
            data = _q_view.get_nowait()
            return jsonify({
                "person": data["person"],
                "no_helmet": data["no_helmet"],
                "no_vest": data["no_vest"],
                "fall": data["fall"]
            })
        except Exception:
            pass
    return jsonify({"person": 0, "no_helmet": 0, "no_vest": 0, "fall": False})

class FlaskTask:
    def worker(self, host, port, q_view):
        global _q_view
        _q_view = q_view
        
        # 禁用烦人的调试请求日志，让控制台保持干净
        import logging
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
        
        app.run(host=host, port=int(port), debug=False, threaded=True)