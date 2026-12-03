import subprocess
import sys
from pathlib import Path
from datetime import datetime


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = [
    #"scripts/evaluate_mtcnn_facenet_rfw.py",
    #"scripts/evaluate_mtcnn_arcface_rfw.py",
    #"scripts/evaluate_mtcnn_mobileface_rfw.py",
    #"scripts/evaluate_retina_facenet_rfw.py",
    #"scripts/evaluate_retina_arcface_rfw.py",
    #"scripts/evaluate_retina_mobileface_rfw.py",
    #"scripts/evaluate_yolo_facenet_rfw.py",
    #"scripts/evaluate_yolo_arcface_rfw.py",
    "scripts/evaluate_yolo_mobileface_rfw.py"
]


def run_script(script_path: str):
    full_path = PROJECT_ROOT / script_path

    print("\n========================================")
    print(f"Running: {script_path}")
    print("========================================")

    result = subprocess.run(
        [sys.executable, str(full_path)],
        cwd=PROJECT_ROOT,
    )

    if result.returncode != 0:
        raise RuntimeError(f"Script failed: {script_path}")


def main():

    print("\n########################################")
    print("RUNNING ALL FACE RECOGNITION PIPELINES")
    print("########################################\n")

    start_time = datetime.now()

    for script in SCRIPTS:
        run_script(script)

    total_time = datetime.now() - start_time

    print("\n########################################")
    print("ALL PIPELINES COMPLETED")
    print(f"Total time: {total_time}")
    print("########################################")


if __name__ == "__main__":
    main()