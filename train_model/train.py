from ultralytics import YOLO

if __name__ == '__main__':
    # Load a pretrained model
    model = YOLO('yolov8m.pt')  # load a pretrained YOLOv8n model

    # Train the model
    results = model.train(
        data='dataset.yaml', 
        epochs=200,
        batch = 32,
        imgsz = 640,
        freeze = 10,
        dropout = 0.2
    )