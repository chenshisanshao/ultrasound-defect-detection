from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"yolo11n.pt")
    model.train(
        data=r"weld-plate-steel.yaml",
        epochs=100,
        imgsz=640,
        batch=-1,
        cache="ram",
        workers=1,
        project="results",
        name="weld-plate-steel-yolo11n-V2",
    )