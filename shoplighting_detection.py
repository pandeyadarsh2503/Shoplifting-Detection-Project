from ultralytics import YOLO
import numpy as np
import imutils
import cv2
import os

# Import parameters
from config.parameters import WIDTH, start_status, shoplifting_status, not_shoplifting_status
from config.parameters import cls0_rect_color, cls1_rect_color, conf_color, status_color
from config.parameters import quit_key, frame_name

input_path = "input files\try1.mp4"
output_path = ""

# Load model
mymodel = YOLO(r"C:\Users\pande\OneDrive\Desktop\Shoplifting detection\shoplifting_detector_fixed.pt")

# Open video capture
cap = cv2.VideoCapture(input_path)

if not cap.isOpened():
    print("[ERROR] Cannot open video file")
    exit()

writer = None
frame_count = 0

print(f"[INFO] Processing video: {input_path}")

while True:
    ret, frame = cap.read()

    if not ret:
        print("[INFO] End of video")
        break
    
    frame_count += 1
    frame = imutils.resize(frame, width=WIDTH)
    
    # Run prediction
    result = mymodel.predict(frame, verbose=False)
    
    # FIX: Convert CUDA tensors to CPU before numpy conversion
    cc_data = result[0].boxes.data.cpu().numpy()  # Added .cpu()

    if len(cc_data) != 0:
        # FIX: Convert tensors to CPU before numpy
        xywh = result[0].boxes.xywh.cpu().numpy().astype("int32")
        xyxy = result[0].boxes.xyxy.cpu().numpy().astype("int32")
        
        for (x1, y1, x2, y2), (cx, cy, w, h), box_data in zip(xyxy, xywh, cc_data):
            conf = box_data[4]  # Confidence
            clas = int(box_data[5])  # Class
            
            status = start_status
            
            if clas == 1:  # Shoplifting detected
                cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), cls1_rect_color, 2)
                
                # Draw center circle
                center_x = int(w/2 + x1)
                cv2.circle(frame, (center_x, y1), 6, (0, 0, 255), 8)
                
                # Display confidence
                text = "{}%".format(np.round(conf*100, 2))
                cv2.putText(frame, text, (x1+10, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, conf_color, 2)
                status = shoplifting_status
                
            elif clas == 0 and conf > 0.8:  # Normal behavior
                cv2.rectangle(frame, (x1, y1), (x1+w, y1+h), cls0_rect_color, 1)
                
                # Display confidence
                text = "{}%".format(np.round(conf*100, 2))
                cv2.putText(frame, text, (x1+10, y1-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, conf_color, 2)
                status = not_shoplifting_status
        
        # Display status
        cv2.putText(frame, status, (10, 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

    # Show frame
    cv2.imshow(frame_name, frame)
    
    # Check for quit key
    if cv2.waitKey(1) & 0xFF == ord(quit_key):
        print("[INFO] User quit")
        break

    # Initialize video writer if output path is specified
    if output_path != "" and writer is None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Changed from MJPG to mp4v
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        writer = cv2.VideoWriter(output_path, fourcc, fps, 
                                (frame.shape[1], frame.shape[0]), True)
        print(f"[INFO] Writing output to: {output_path}")
    
    # Write frame to output
    if writer is not None:
        writer.write(frame)
    
    # Progress indicator
    if frame_count % 30 == 0:
        print(f"[INFO] Processed {frame_count} frames")

# Cleanup
cap.release()
if writer is not None:
    writer.release()
    print(f"[INFO] Output video saved to: {output_path}")
cv2.destroyAllWindows()

print(f"[INFO] Processing complete! Total frames: {frame_count}")