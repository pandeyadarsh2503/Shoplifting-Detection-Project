from ultralytics import YOLO
import os

# Test 1: Check if file exists
model_path = r"C:\Users\pande\OneDrive\Desktop\Shoplifting 2\shoplifting_detector_fixed.pt"
print(f"File exists: {os.path.exists(model_path)}")
print(f"File size: {os.path.getsize(model_path)} bytes")

# Test 2: Try loading
try:
    model = YOLO(model_path)
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error: {e}")
    print(f"Error type: {type(e).__name__}")