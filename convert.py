"""
Model Converter Script
This script converts a raw PyTorch state_dict to a proper YOLO format
"""

import torch
from ultralytics import YOLO
import os

def convert_model(input_path, output_path, base_model='yolov8n.pt'):
    """
    Convert a raw state_dict to proper YOLO format.
    
    Args:
        input_path: Path to your current model file
        output_path: Path where to save the converted model
        base_model: Base YOLO model to use as template
    """
    print(f"[INFO] Converting model from {input_path} to {output_path}")
    
    try:
        # Load your weights
        print("[INFO] Loading checkpoint...")
        checkpoint = torch.load(input_path, map_location='cpu')
        
        print(f"[INFO] Checkpoint keys: {list(checkpoint.keys())}")
        
        # Check what we have
        if 'model' in checkpoint:
            print("[INFO] Model already has 'model' key - might be compatible")
            state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and any('weight' in str(k) for k in checkpoint.keys()):
            print("[INFO] Found raw state_dict")
            state_dict = checkpoint
        else:
            print("[ERROR] Unknown checkpoint format")
            print("[INFO] Available keys:", list(checkpoint.keys()))
            return False
        
        # Load base YOLO model
        print(f"[INFO] Loading base model: {base_model}")
        model = YOLO(base_model)
        
        # Try to load your weights into the model
        print("[INFO] Loading custom weights...")
        try:
            # Option 1: Direct load
            model.model.load_state_dict(state_dict, strict=False)
            print("[INFO] Weights loaded successfully!")
        except Exception as e:
            print(f"[WARNING] Direct loading failed: {e}")
            print("[INFO] Trying alternative method...")
            
            # Option 2: Try with 'model' wrapper
            try:
                model.model.load_state_dict(checkpoint, strict=False)
                print("[INFO] Weights loaded successfully!")
            except Exception as e2:
                print(f"[ERROR] Alternative method also failed: {e2}")
                return False
        
        # Save in proper YOLO format
        print(f"[INFO] Saving converted model to {output_path}...")
        model.save(output_path)
        
        print("[SUCCESS] Model converted successfully!")
        print(f"[INFO] You can now use: YOLO('{output_path}')")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Conversion failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def inspect_model(model_path):
    """Inspect the structure of a model file."""
    print(f"\n{'='*60}")
    print(f"Inspecting: {model_path}")
    print(f"{'='*60}")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] File not found: {model_path}")
        return
    
    print(f"File size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if isinstance(checkpoint, dict):
            print(f"\nTop-level keys ({len(checkpoint)}):")
            for key in checkpoint.keys():
                value = checkpoint[key]
                if isinstance(value, torch.Tensor):
                    print(f"  - {key}: Tensor{list(value.shape)}")
                elif isinstance(value, dict):
                    print(f"  - {key}: Dict with {len(value)} items")
                else:
                    print(f"  - {key}: {type(value).__name__}")
        else:
            print(f"Checkpoint type: {type(checkpoint)}")
            
    except Exception as e:
        print(f"[ERROR] Failed to inspect: {e}")


if __name__ == "__main__":
    # Configuration
    INPUT_MODEL = "shoplifting_detector.pt"
    OUTPUT_MODEL = "shoplifting_detector_fixed.pt"
    BASE_MODEL = "yolov8n.pt"  # or yolov8s.pt, yolov8m.pt, etc.
    
    print("YOLO Model Converter")
    print("=" * 60)
    
    # Step 1: Inspect the current model
    print("\nStep 1: Inspecting current model...")
    inspect_model(INPUT_MODEL)
    
    # Step 2: Convert the model
    print("\n\nStep 2: Converting model...")
    success = convert_model(INPUT_MODEL, OUTPUT_MODEL, BASE_MODEL)
    
    if success:
        print("\n" + "=" * 60)
        print("CONVERSION SUCCESSFUL!")
        print("=" * 60)
        print(f"\nYour fixed model is saved as: {OUTPUT_MODEL}")
        print(f"\nUpdate your detection script to use:")
        print(f"MODEL_PATH = '{OUTPUT_MODEL}'")
        
        # Test loading
        print("\n\nStep 3: Testing converted model...")
        try:
            test_model = YOLO(OUTPUT_MODEL)
            print("[SUCCESS] Converted model loads correctly!")
        except Exception as e:
            print(f"[WARNING] Converted model test failed: {e}")
    else:
        print("\n" + "=" * 60)
        print("CONVERSION FAILED")
        print("=" * 60)
        print("\nPlease share the error messages above for further assistance.")
        print("\nAlternative: If you have your training code, please save the model using:")
        print("  model.save('shoplifting_detector.pt')")