import cv2
import json
import shapely.geometry
import numpy as np

class ParkingMonitor:
    
    def __init__(self, parking_cfg_path=None, iou_threshold = 0.1):
        self.parking_cfg_path = parking_cfg_path
        self.slot_polygons = []
        self.iou_threshold = iou_threshold
        
    def load_parking_slots(self, path=None):
        if(path is not None):
            if isinstance(path, str):
                self.parking_cfg_path = path
                # Load parking slots from JSON
                with open(self.parking_cfg_path, 'r') as f:
                    self.parking_slots = json.load(f)
            else:
                self.parking_slots = path
        else:
            if self.parking_cfg_path is not None:
                with open(self.parking_cfg_path, 'r') as f:
                    self.parking_slots = json.load(f)
            
        self.slot_polygons = []
        for slot in self.parking_slots['slots']:
            points = slot['points']
            polygon = shapely.geometry.Polygon(points)
            self.slot_polygons.append({
                'id': slot['id'],
                'points': points,
                'polygon': polygon,
                'status': 'empty'
            })
            
    def match_object_to_slots(self, detections):
        self.detections = detections
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            box_polygon = shapely.geometry.box(x1, y1, x2, y2)

            for slot in self.slot_polygons:
                slot_polygon = slot['polygon']

                if box_polygon.is_valid and slot_polygon.is_valid:
                    intersection_area = box_polygon.intersection(slot_polygon).area
                    union_area = box_polygon.union(slot_polygon).area
                    iou = intersection_area / union_area if union_area != 0 else 0

                    if iou > self.iou_threshold:
                        slot['status'] = 'not_empty'

        return self.slot_polygons

    def draw_results(self, class_names):
        self.class_names = class_names
        # Draw parking slots
        for slot in self.slot_polygons:
            points = np.array(slot['points'], np.int32).reshape((-1, 1, 2))

            if slot['status'] == 'not_empty':
                color = (0, 0, 255)
            else:
                color = (0, 255, 0)

            # Draw polygon
            cv2.polylines(self.img, [points], isClosed=True, color=color, thickness=1)

            # Put label
            text = f"Slot {slot['id']}: {slot['status']}"
            centroid_x = int(np.mean([p[0] for p in slot['points']]))
            centroid_y = int(np.mean([p[1] for p in slot['points']]))
            cv2.putText(self.img, text, (centroid_x - 40, centroid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw YOLO detection boxes
        for detection in self.detections:
            x1, y1, x2, y2 = detection['bbox']
            cls = detection['cls']
            label = self.class_names[cls]
            # color = (0, 0, 255)  # Red for detected cart
            if(label == 'cart_empty'):
                color = (180, 235, 176)
            elif(label == 'cart_loaded'):
                color = (255, 246, 212)
            elif(label == 'sign_cart'):
                color = (129, 238, 236)
            else:
                color = (241, 135, 143)
            cv2.rectangle(self.img, (x1, y1), (x2, y2), color, 1)
            label_cfn = label + ' ' + str(round(detection['conf']*100, 2)) + ' %'
            cv2.putText(self.img, label_cfn, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
        return self.img
    
    def process(self, img, prediction_result, class_names):
        self.img = img
        self.match_object_to_slots(prediction_result)
        draw_img = self.draw_results(class_names)
        image_rgb = cv2.cvtColor(draw_img, cv2.COLOR_BGR2RGB)
        return image_rgb, self.slot_polygons