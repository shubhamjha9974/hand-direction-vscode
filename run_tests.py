"""
One-command check for the whole project.

    python run_tests.py

Runs the test suite, then the offline demo, and ends with a clear summary.
Exit code is 0 only if everything passes.
"""
import subprocess
import sys


def run(title, args):
    print(f"\n=== {title} ===")
    result = subprocess.run([sys.executable, *args])
    return result.returncode == 0


def main():
    tests_ok = run("Unit + integration + real-landmark tests", ["-m", "pytest", "-v", "tests"])
    demo_ok = run("Offline demo (real recorded hand poses)", ["demo_offline.py"])

    print("\n=== SUMMARY ===")
    print(f"Tests : {'PASS' if tests_ok else 'FAIL'}")
    print(f"Demo  : {'PASS' if demo_ok else 'FAIL'}")
    print("Webcam app (manual): python hand_direction.py")
    sys.exit(0 if (tests_ok and demo_ok) else 1)


if __name__ == "__main__":
    main()
