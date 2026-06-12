from ultralytics import YOLO

model = YOLO(r"D:\deeplearning\ultralytics-8.3.163\results\ultrasound-yolo11n-V32\weights\best.pt")
model.predict(
    source=r"D:\deeplearning\ultralytics-8.3.163\测试训练效果\1",
    save=True,
    show=False,
    save_txt=True,
    project="测试训练效果",
    name="test-1",
)