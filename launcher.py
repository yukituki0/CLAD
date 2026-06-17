import os
import sys
import subprocess
import atexit

FILE_1 = "main.py"
FILE_2 = "filter_receiver.py"
processes = []

if getattr(sys, 'frozen', False):
    current_dir = os.path.dirname(sys.executable)
else:
    current_dir = os.path.dirname(os.path.abspath(__file__))

if not os.path.exists(os.path.join(current_dir, FILE_1)) and os.path.exists(os.path.join(os.path.dirname(current_dir), FILE_1)):
    BASE_DIR = os.path.dirname(current_dir)
else:
    BASE_DIR = current_dir


local_venv_python = os.path.join(BASE_DIR, ".venv", "Scripts", "python.exe")

if os.path.exists(local_venv_python):
    PYTHON_EXE = local_venv_python
    print(f"[System] finding venv is done: {PYTHON_EXE}")
else:
    PYTHON_EXE = "python" if getattr(sys, 'frozen', False) else sys.executable
    print(f"[System] not have virtual enviroment: {PYTHON_EXE}")

def get_clean_env():
    env = os.environ.copy()
    if getattr(sys, 'frozen', False):
        env.pop('PYTHONHOME', None)
        env.pop('PYTHONPATH', None)
    return env

def install_libraries():
    print("[System] searching library")
    packages = ["pillow", "tensorflow", "jax", "jaxlib", "opencv-python", "numpy"]
    clean_env = get_clean_env()
    
    for pkg in packages:
        try:
            subprocess.check_call([PYTHON_EXE, "-m", "pip", "install", pkg, "--quiet"], cwd=BASE_DIR, env=clean_env)
        except Exception as e:
            print(f"[Warning] error with installing {pkg}: {e}")
    print("[System] ready for start\n")

def cleanup():
    print("\n[System] program exit...")
    for p in processes:
        try:
            p.terminate() 
            p.wait(timeout=1)
        except Exception:
            pass
    print("[System] program reseted")

atexit.register(cleanup)

if __name__ == "__main__":
    if not os.path.exists(os.path.join(BASE_DIR, FILE_1)) or not os.path.exists(os.path.join(BASE_DIR, FILE_2)):
        print(f"\n[Error] file({FILE_1} or {FILE_2})is missing")
        input("\npress to enter to quit")
        sys.exit(1)

    install_libraries()
    clean_env = get_clean_env()
    
    try:
        p1 = subprocess.Popen([PYTHON_EXE, FILE_1], cwd=BASE_DIR, env=clean_env)
        p2 = subprocess.Popen([PYTHON_EXE, FILE_2], cwd=BASE_DIR, env=clean_env)
        processes.extend([p1, p2])
        p1.wait()
        
    except Exception as e:
        print(f"\n[Runtime Error]: {e}")
        input("\npressto enter to quit")