import subprocess
import sys
import os
from datetime import datetime

# Make sure we are running from the project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

def run_script(script_path):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting {script_path}...")
    try:
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Success: {script_path}")
            print(result.stdout)
        else:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Error in {script_path}:\n{result.stderr}")
            sys.exit(1)
    except Exception as e:
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Failed to execute {script_path}: {str(e)}")
        sys.exit(1)

def main():
    print("\n--- Running Full Data Pipeline ---")
    run_script("src/fetch_sensex_data.py")
    run_script("src/fetch_news.py")
    run_script("src/score_sentiment.py")
    run_script("src/feature_engineering.py")
    print("--- Full Data Pipeline Complete ---\n")

if __name__ == "__main__":
    main()
