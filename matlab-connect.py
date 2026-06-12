import cv2
import numpy as np
import pygetwindow as gw
from mss import MSS
from ultralytics import YOLO
import time
import gc

# -------------------------- 配置区 --------------------------
MODEL_PATH = r"D:\deeplearning\ultralytics-8.3.163\results\weld-plate-steel-yolo11n2\weights\best.pt"
MATLAB_WINDOW_TITLE = "PA SYSTEM v5.1.921 no GPU"
CONF_THRESHOLD = 0.5
DETECTION_INTERVAL = 10          # 帧刷新间隔(ms)，越小越流畅
# ------------------------------------------------------------

def select_roi_region(frame):
    """
    使用 OpenCV 内置的选择工具框选 ROI。
    弹出窗口中按住鼠标左键拖动，按 空格/回车 确认，按 C 取消。
    返回 (x, y, w, h) 或 None（取消）
    """
    print("\n📦 正在打开框选窗口...")
    print("   操作提示：")
    print("   1. 在窗口中拖动鼠标框选检测区域")
    print("   2. 按 空格键 或 回车 确认选择")
    print("   3. 按 C 键可重新框选，按 ESC 放弃（检测全窗口）")
    # 缩小显示尺寸方便框选（避免窗口太大溢出屏幕）
    h, w = frame.shape[:2]
    scale = min(800 / w, 600 / h, 1.0)   # 显示宽度不超过800
    show_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
    roi = cv2.selectROI("请框选检测区域（SPACE/ENTER确认）", show_frame,
                        showCrosshair=True, fromCenter=False)
    cv2.destroyWindow("请框选检测区域（SPACE/ENTER确认）")
    if roi == (0, 0, 0, 0):
        print("⚠️ 未选择区域，将检测整个MATLAB窗口")
        return None
    # 坐标缩放回原始尺寸
    x, y, w, h = roi
    x, y, w, h = int(x / scale), int(y / scale), int(w / scale), int(h / scale)
    print(f"✅ 已选择区域：左上({x},{y}) 宽{w} 高{h}")
    return x, y, x + w, y + h  # 返回 (x1, y1, x2, y2)

def main():
    print("🔍 加载 YOLO 模型...")
    model = YOLO(MODEL_PATH)
    print("✅ 模型加载成功")

    print("🪟 查找 MATLAB 窗口...")
    windows = gw.getWindowsWithTitle(MATLAB_WINDOW_TITLE)
    if not windows:
        print("❌ 找不到 MATLAB 窗口，程序退出")
        return
    matlab_win = windows[0]
    print(f"   找到窗口：{matlab_win.title}，尺寸：{matlab_win.width}x{matlab_win.height}")
    sct = MSS()

    # 抓取第一帧用于框选
    monitor = {"top": matlab_win.top, "left": matlab_win.left,
               "width": matlab_win.width, "height": matlab_win.height}
    sct_img = sct.grab(monitor)
    first_frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)
    del sct_img

    # 让用户选择 ROI（使用内置函数）
    roi = select_roi_region(first_frame)
    if roi:
        x1, y1, x2, y2 = roi
        roi_selected = True
    else:
        x1, y1, x2, y2 = 0, 0, matlab_win.width, matlab_win.height
        roi_selected = False   # 全窗口检测（或可改为 True）

    cv2.namedWindow("YOLO11n 实时检测", cv2.WINDOW_NORMAL)
    print("\n🎉 实时检测启动！")
    print("   按 R 键：重新框选检测区域")
    print("   按 Q 键：退出程序")
    print("=" * 50)

    prev_time = 0
    frame_count = 0

    while True:
        frame_count += 1
        # 捕获 MATLAB 窗口
        sct_img = sct.grab(monitor)
        frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)
        del sct_img
        display = frame.copy()

        # 检测逻辑
        if roi_selected:
            # 防止坐标超出图像范围
            y1c = max(0, y1)
            y2c = min(frame.shape[0], y2)
            x1c = max(0, x1)
            x2c = min(frame.shape[1], x2)
            roi_crop = frame[y1c:y2c, x1c:x2c]
            if roi_crop.size > 0:
                for result in model(roi_crop, conf=CONF_THRESHOLD, stream=True, verbose=False):
                    annotated = result.plot()
                    display[y1c:y2c, x1c:x2c] = annotated
                    del result
            cv2.rectangle(display, (x1c, y1c), (x2c, y2c), (0, 255, 0), 2)
            cv2.putText(display, "Detection Active", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            # 未选择区域：提示用户（初始情况或R键重置后）
            cv2.putText(display, "No ROI selected - Press 'R' to select", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # FPS
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        cv2.putText(display, f"FPS: {int(fps)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("YOLO11n 实时检测", display)

        del frame, display
        if frame_count % 50 == 0:
            gc.collect()

        key = cv2.waitKey(DETECTION_INTERVAL) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            # 重新框选
            print("\n🔄 重新框选...")
            # 抓取当前帧用于框选
            sct_img_tmp = sct.grab(monitor)
            tmp_frame = cv2.cvtColor(np.array(sct_img_tmp), cv2.COLOR_BGRA2BGR)
            del sct_img_tmp
            new_roi = select_roi_region(tmp_frame)
            if new_roi:
                x1, y1, x2, y2 = new_roi
                roi_selected = True
            else:
                roi_selected = False

    cv2.destroyAllWindows()
    sct.close()
    gc.collect()
    print("✅ 程序已退出")

if __name__ == "__main__":
    main()