from ultralytics import YOLO
import torch
model = YOLO("yolov8s.pt")
dataset_path = "src/datasets/infant/"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_results = model.train(
    data=dataset_path+"data.yaml",  # Path to dataset configuration file
    epochs=50,  # Number of training epochs
    imgsz=640, # Image size for training
    patience=5, # Early stopping patience
    device=device,  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
)

# Evaluate the model's performance on the validation set
metrics = model.val()

# Perform object detection on an image
results = model(dataset_path+"train/images")  
results[0].show()  # Display results

# Export the model to ONNX format for deployment
path = model.export(format="onnx")  # Returns the path to the exported model