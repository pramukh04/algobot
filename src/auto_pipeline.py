import schedule
import time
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
        # Run script within the project root directory
        result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Success: {script_path}")
        else:
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Error in {script_path}:\n{result.stderr}")
    except Exception as e:
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Failed to execute {script_path}: {str(e)}")

def job_fetch_data():
    print("\n--- Running Scheduled Data Fetch Pipeline ---")
    run_script("src/fetch_sensex_data.py")
    run_script("src/fetch_news.py")
    run_script("src/score_sentiment.py")
    print("--- Data Fetch Complete ---\n")

def job_train_model():
    print("\n--- Running Scheduled Model Training Pipeline ---")
    run_script("src/split_data.py")
    run_script("src/train_ppo.py")
    run_script("src/evaluate_agent.py")
    print("--- Model Training Complete ---\n")

print("ALGOBOT Automated Pipeline Started.")
print("Scheduling data fetching for 16:00 (4:00 PM) every day.")
print("Scheduling model training for 16:30 (4:30 PM) every day.")
print("Waiting for jobs... (Press Ctrl+C to stop)")

# Schedule Data Fetch after market closes
schedule.every().day.at("16:00").do(job_fetch_data)

# Schedule Model Training after data is fetched
schedule.every().day.at("16:30").do(job_train_model)

if __name__ == "__main__":
    # Keep the script running
    while True:
        schedule.run_pending()
        time.sleep(60) # Check every 60 seconds
