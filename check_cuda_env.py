import torch
import sys

print(f"Python Version: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version (Torch): {torch.version.cuda}")

if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Device Capability: {torch.cuda.get_device_capability(0)}")
    try:
        print("Attempting small tensor operation on CUDA...")
        x = torch.tensor([1.0]).cuda()
        y = x * 2
        print("Success:", y)
    except Exception as e:
        print(f"CUDA Test Failed: {e}")
else:
    print("CUDA not available.")
