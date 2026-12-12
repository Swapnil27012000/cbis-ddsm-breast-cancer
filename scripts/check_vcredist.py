import os

files_to_check = [
    r"C:\Windows\System32\msvcp140.dll",
    r"C:\Windows\System32\vcruntime140.dll",
    r"C:\Windows\System32\vcruntime140_1.dll",
    r"C:\Windows\System32\vcomp140.dll",
]

for f in files_to_check:
    print(f, "EXISTS" if os.path.exists(f) else "MISSING")
