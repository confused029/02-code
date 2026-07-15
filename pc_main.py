# -*- coding: utf-8 -*-
import cv2
import os
import time
import socket
import requests
import numpy as np
from ultralytics import YOLO
from flask import Flask, Response, jsonify, render_template
from multiprocessing import Process, Queue, Manager

# ================= 配置区域 =================
# 1. 香橙派 IP 地址与报警请求接口
OPI_IP = "172.20.10.2"
STREAM_URL = f"http://{OPI_IP}:8081/video_feed"
ALARM_URL = f"http://{OPI_IP}:8081/trigger_alarm"

# 2. 电脑端本地监控系统的网页端端口
PC_WEB_PORT = 8085

# 3. 核心人员判定置信度阈值
PERSON_CONF_THRESHOLD = 0.60
# ============================================

app = Flask(__name__)
_q_web = None
_shared_data = None


def get_pc_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


def trigger_opi_alarm(alarm_type):
    try:
        payload = {'type': alarm_type}
        requests.post(ALARM_URL, params=payload, timeout=1.0)
        print(f"📢 [Alarms] Sent trigger signal: {alarm_type} to Orange Pi!")
    except Exception as e:
        print(f"❌ [Error] Failed to connect to Orange Pi alarm API: {e}")


def generate_web_frames():
    while True:
        if _q_web and not _q_web.empty():
            img_bytes = _q_web.get()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + bytes(img_bytes) + b' \r\n')
        else:
            time.sleep(0.01)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_web_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/status')
def status():
    if _shared_data:
        return jsonify(dict(_shared_data))
    return jsonify({"person": 0, "no_helmet": 0, "no_vest": 0, "fall": False})


def run_flask_server(port, q_web, shared_data):
    global _q_web, _shared_data
    _q_web = q_web
    _shared_data = shared_data
    import logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)


def run_ai_inference(q_web, shared_data):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, "best.pt")
    # 按照要求回退到轻量化的 yolo26n-pose.pt 模型，保持低配置电脑也能实时流畅运行
    pose_model_path = os.path.join(current_dir, "yolo26n-pose.pt")

    if not os.path.exists(model_path):
        print(f"Error: Model file best.pt not found under {model_path}!")
        return
    if not os.path.exists(pose_model_path):
        print(f"Error: Pose model file yolo26n-pose.pt not found under {pose_model_path}!")
        return

    print("Loading PyTorch YOLO models (Object Detection + N-Pose) on local PC...")
    model = YOLO(model_path)
    pose_model = YOLO(pose_model_path)

    class_names = ['helmet', 'no-helmet', 'vest', 'no-vest', 'person', 'others']

    print(f"Connecting to Orange Pi stream URL: {STREAM_URL}")
    cap = cv2.VideoCapture(STREAM_URL)

    if not cap.isOpened():
        print("Error: Could not capture frame. Please ensure main.py is running on Orange Pi!")
        return

    print("YOLO Inference + Light Weight Anti-bending Fall Detection started!")
    last_alarm_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture video frames, retrying connection...")
            time.sleep(1)
            cap = cv2.VideoCapture(STREAM_URL)
            continue

        # 1. 运行目标检测（安全帽、反光衣）
        results = model.predict(frame, conf=0.35, iou=0.45, verbose=False)

        person_count = 0
        no_helmet_count = 0
        no_vest_count = 0
        fall_detected = False

        if len(results) > 0:
            boxes = results[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = class_names[cls_id] if cls_id < len(class_names) else 'others'

                if label == 'person':
                    # 拦截点 1: 只有当检测到人体的置信度大于等于 PERSON_CONF_THRESHOLD 时，才进行人员统计和绘图
                    if conf >= PERSON_CONF_THRESHOLD:
                        person_count += 1
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                        cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                elif label == 'no-helmet':
                    no_helmet_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"NO HELMET {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                elif label == 'no-vest':
                    no_vest_count += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"NO VEST {conf:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                elif label == 'helmet' or label == 'vest':
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 2. 运行轻量化 N-Pose 姿态检测并维持防误报算法
        pose_results = pose_model.predict(frame, conf=0.40, verbose=False)
        if len(pose_results) > 0 and pose_results[0].keypoints is not None:
            for person_pose in pose_results[0]:
                if person_pose.boxes is None or person_pose.keypoints is None:
                    continue

                # 拦截点 2: 提取姿态模型的框检测置信度
                pose_conf = float(person_pose.boxes.conf[0].cpu().item())
                # 如果人体的识别置信度低于设定的阈值，则直接忽略，不予检测姿势与摔倒
                if pose_conf < PERSON_CONF_THRESHOLD:
                    continue

                p_box = person_pose.boxes.xyxy[0].cpu().numpy()
                px1, py1, px2, py2 = map(int, p_box)
                box_w = px2 - px1
                box_h = py2 - py1

                # 获取关键点数据
                kpts = person_pose.keypoints.data[0].cpu().numpy()

                # 绘制姿势关键点骨骼
                for kp in kpts:
                    kx, ky, kconf = kp
                    if kconf > 0.5:
                        cv2.circle(frame, (int(kx), int(ky)), 4, (0, 255, 255), -1)

                try:
                    # 提取关键点坐标用于高级防误报过滤
                    nose_y = kpts[0][1] if kpts[0][2] > 0.5 else None

                    # 脖子中心（左右肩膀中心点）
                    if kpts[5][2] > 0.5 and kpts[6][2] > 0.5:
                        neck_x = (kpts[5][0] + kpts[6][0]) / 2
                        neck_y = (kpts[5][1] + kpts[6][1]) / 2
                    else:
                        neck_x, neck_y = None, None

                    # 跨步中枢中心（左右臀部中心点）
                    if kpts[11][2] > 0.5 and kpts[12][2] > 0.5:
                        hip_x = (kpts[11][0] + kpts[12][0]) / 2
                        hip_y = (kpts[11][1] + kpts[12][1]) / 2
                    else:
                        hip_x, hip_y = None, None

                    # 脚踝最低水平位置
                    ankles_y = []
                    if kpts[15][2] > 0.5: ankles_y.append(kpts[15][1])
                    if kpts[16][2] > 0.5: ankles_y.append(kpts[16][1])
                    low_ankle_y = max(ankles_y) if len(ankles_y) > 0 else None

                    # ================= 保持原有的防弯腰误报高级阈值算法 =================
                    # 基础框条件：宽高比大于 1.15
                    if box_h > 0 and (box_w / box_h) > 1.15:

                        # 核心一：利用躯干角度过滤弯腰。直立和普通弯腰时躯干夹角较小；侧翻横卧时极高。
                        is_horizontal_trunk = False
                        if neck_x is not None and hip_x is not None and neck_y is not None and hip_y is not None:
                            dx = abs(neck_x - hip_x)
                            dy = abs(neck_y - hip_y)
                            if dy > 0:
                                angle = np.degrees(np.arctan(dx / dy))  # 计算躯干轴线与垂直方向夹角
                                if angle > 55:  # 大于 55 度说明高度线已经趋向水平状态
                                    is_horizontal_trunk = True
                        else:
                            is_horizontal_trunk = True

                        # 核心二：利用头脚垂直崩塌比例过滤弯腰。
                        # 弯腰时人虽低下，但头和双脚在纵向上依旧保持可控落差。躺下摔倒时这个比例会急剧萎缩。
                        is_height_collapsed = False
                        if nose_y is not None and low_ankle_y is not None:
                            head_to_foot_h = abs(low_ankle_y - nose_y)
                            if (head_to_foot_h / box_h) < 0.45:  # 垂直身高投影仅占总体框 45% 以下
                                is_height_collapsed = True
                        else:
                            is_height_collapsed = True

                        # 最终联动：必须大框失衡 +（躯干角度偏大 或 头脚连线坍塌）确认为真实摔倒
                        if is_horizontal_trunk or is_height_collapsed:
                            fall_detected = True
                            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 3)
                            cv2.putText(frame, f"FALLEN DETECTED! ({pose_conf:.2f})", (px1, py1 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                        (0, 0, 255), 2)
                        else:
                            # 判定为普通的低头弯腰或下蹲作业，不作为摔倒触发，显示浅色黄框提示
                            cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 255, 255), 2)
                            cv2.putText(frame, f"Bending ({pose_conf:.2f})", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                        (0, 255, 255), 2)
                except Exception:
                    pass

        # 更新多进程全局共享变量
        shared_data['person'] = person_count
        shared_data['no_helmet'] = no_helmet_count
        shared_data['no_vest'] = no_vest_count
        shared_data['fall'] = fall_detected

        # ================= 联动警报触发与向香橙派下发（2.0秒防重控制） =================
        current_time = time.time()
        if current_time - last_alarm_time > 2.0:
            if fall_detected:
                trigger_opi_alarm('fall')
                last_alarm_time = current_time
            # 只有当检测到存在高置信度的人员（person_count > 0），且发现了穿戴违规才触发联动警报
            elif person_count > 0 and no_helmet_count > 0:
                trigger_opi_alarm('no-helmet')
                last_alarm_time = current_time
            elif person_count > 0 and no_vest_count > 0:
                trigger_opi_alarm('no-vest')
                last_alarm_time = current_time

        # 绘制实时数据仪表看板
        cv2.putText(frame, f"People: {no_helmet_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"No Helmet: {no_helmet_count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"No Vest: {no_vest_count}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        if fall_detected:
            cv2.putText(frame, "WARNING: PEOPLE FALL!", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        _, img_encoded = cv2.imencode('.jpg', frame)
        if not q_web.full():
            q_web.put(bytearray(img_encoded))

        cv2.imshow("PC Local Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



if __name__ == '__main__':
    q_web = Queue(maxsize=1)

    manager = Manager()
    shared_data = manager.dict()
    shared_data['person'] = 0
    shared_data['no_helmet'] = 0
    shared_data['no_vest'] = 0
    shared_data['fall'] = False

    PC_IP = get_pc_ip()

    p_flask = Process(target=run_flask_server, args=(PC_WEB_PORT, q_web, shared_data))
    p_flask.start()

    print("==========================================================")
    print("🎉 Multiple languages alarm linkage system initialized!")
    print(f"Open browser on phone/tablet inside identical local network:")
    print(f"👉 http://{PC_IP}:{PC_WEB_PORT} 👈")
    print("==========================================================")

    try:
        run_ai_inference(q_web, shared_data)
    finally:
        p_flask.terminate()