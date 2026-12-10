import os
import sys
import ctypes

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.SetErrorMode(0x8007)

torch_lib = r"C:\Users\swapn\anaconda3\Lib\site-packages\torch\lib"
print(f"Testing DLLs in {torch_lib}")

# First, test libiomp5md.dll
iomp = os.path.join(torch_lib, "libiomp5md.dll")
if os.path.exists(iomp):
    h = kernel32.LoadLibraryW(iomp)
    print("libiomp5md.dll:", "LOADED" if h else f"FAILED ({ctypes.get_last_error()})")

# Test c10.dll
c10 = os.path.join(torch_lib, "c10.dll")
if os.path.exists(c10):
    h = kernel32.LoadLibraryW(c10)
    print("c10.dll:", "LOADED" if h else f"FAILED ({ctypes.get_last_error()})")

# Test in .venv
venv_lib = os.path.abspath(r".venv\Lib\site-packages\torch\lib")
print(f"\nTesting DLLs in {venv_lib}")
c10_venv = os.path.join(venv_lib, "c10.dll")
if os.path.exists(c10_venv):
    h = kernel32.LoadLibraryW(c10_venv)
    print(".venv c10.dll:", "LOADED" if h else f"FAILED ({ctypes.get_last_error()})")
