import os
import sys
import ctypes

torch_lib = r"C:\Users\swapn\anaconda3\Lib\site-packages\torch\lib"
print("Testing DLL loading from:", torch_lib)

# List dlls in torch_lib
dlls = [f for f in os.listdir(torch_lib) if f.endswith(".dll")]
print(f"Found {len(dlls)} DLLs:")
for d in sorted(dlls):
    dll_path = os.path.join(torch_lib, d)
    try:
        ctypes.CDLL(dll_path)
        print(f"  [OK] {d}")
    except Exception as e:
        print(f"  [FAIL] {d}: {e}")
