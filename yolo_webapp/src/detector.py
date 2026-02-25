from ultralytics import YOLO
import cv2

class Detector:
    def __init__(self, model_path, class_names, confident):
        
        self.model = YOLO(model_path)
        self.class_names = class_names
        self.conf = confident
        self.iot_threshold = 0.1
        self.detections = []
        
    def detect(self, img):
        self.image = None
        self.detections = []
        
        if(img is str):
            self.image = cv2.imread(img)
        else:
            self.image = img
        
        self.image = cv2.resize(self.image, (640, 480))
        self.img_result = self.image.copy()
        results = self.model.predict(self.image, verbose=False)
        
        for box in results[0].boxes:  # Assume first image
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0]
            cls = int(box.cls[0])
            if conf >= self.conf:  # Confidence threshold
                # if cls != 2:
                #     if conf < self.conf:
                #         cls = 3
                self.detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'conf': float(conf),
                    'cls': cls
                })
                
        return self.detections