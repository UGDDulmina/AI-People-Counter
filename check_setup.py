import sys
import cv2
import torch
import streamlit
import numpy
import ultralytics

print("Python:", sys.version)
print("OpenCV:", cv2.__version__)
print("PyTorch:", torch.__version__)
print("Streamlit:", streamlit.__version__)
print("NumPy:", numpy.__version__)
print("Ultralytics:", ultralytics.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Environment setup successful")