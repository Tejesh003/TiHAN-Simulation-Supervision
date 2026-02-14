import os
import sys
import glob
print(f"Python: {sys.executable}")
print(f"Version: {sys.version}")
try:
    import intel_openmp
    print(f"intel-openmp found at: {intel_openmp.__file__}")
    lib_path = os.path.join(os.path.dirname(intel_openmp.__file__), '.libs')
    if os.path.exists(lib_path):
        print(f"Adding {lib_path} to DLL search path")
        os.add_dll_directory(lib_path)
except ImportError:
    print("intel-openmp not installed via pip")
print("Attempting to import torch...")
try:
    import torch
    print(f"Success! Torch version: {torch.__version__}")
    print(f"Torch file: {torch.__file__}")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
