"""Shows whether your GPU is used. Run: python check_gpu.py"""
try:
    import torch
    print("PyTorch:", torch.__version__)
    if torch.cuda.is_available():
        print("GPU for skin-type model: YES ->", torch.cuda.get_device_name(0))
    else:
        print("GPU for skin-type model: NO (running on CPU - still works, just slower)")
except Exception as e:
    print("PyTorch problem:", e)
try:
    import onnxruntime as ort
    print("ONNX Runtime providers:", ort.get_available_providers())
except Exception as e:
    print("ONNX Runtime problem:", e)
