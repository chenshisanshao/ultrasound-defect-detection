from ultralytics import YOLO

model = YOLO(r"D:\deeplearning\ultralytics-8.3.163\results\yolo11x\weights\best.pt")
model.predict(
    source=r"D:\deeplearning\make_dataset\images",
    save=True,
    show=False,
    save_txt=True,
    project="results\yolo11x",
    name="test-1",
)