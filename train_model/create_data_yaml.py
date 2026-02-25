# Create dataset.yaml
dataset_yaml = """
path: D:\\TOTL\\Project\\cart_detection  # dataset root dir
train: train\\images  # train images (relative to 'path')
val: val\\images  # val images (relative to 'path')
mko0-
# Classes
nc: {num_classes}  # number of classes
names: {class_names}  # class names
"""
# Replace with your actual values
num_classes = 3 # Example: 80 for COCO dataset
class_names = ['cart_empty', 'cart_loaded', 'sign_cart']  # Example: COCO class names
dataset_yaml = dataset_yaml.format(num_classes=num_classes, class_names=class_names)

with open('dataset.yaml', 'w') as f:
    f.write(dataset_yaml)