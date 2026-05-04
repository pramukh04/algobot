import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
import logging

from trading_env import SensexTradingEnv

logging.basicConfig(level=logging.INFO, format='%(message)s')

def moving_average(values, window):
    weights = np.repeat(1.0, window) / window
    return np.convolve(values, weights, 'valid')

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'data', 'processed', 'master_dataset.csv')
    models_dir = os.path.join(base_dir, '..', 'models')
    logs_dir = os.path.join(base_dir, '..', 'logs')
    plots_dir = os.path.join(base_dir, '..', 'data', 'plots')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Split Data Correctly (Strict Timewall)
    logging.info("Loading and Splitting Master Dataset...")
    df = pd.read_csv(data_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Training Set (Years 1-4) -> end '2023-01-01'
    # Testing Set (Year 5) -> start '2023-01-01'
    train_df = df[df['Date'] < '2023-01-01'].copy()
    test_df = df[df['Date'] >= '2023-01-01'].copy()
    
    logging.info(f"Train Set Shape (Jan 2019 - Jan 2023): {train_df.shape}")
    logging.info(f"Test Set Shape  (Jan 2023 - Jan 2024): {test_df.shape}")

    # Set up Vectorized Train Environment for faster training
    # DummyVecEnv is often faster than SubprocVecEnv for small state spaces on Windows
    NUM_ENVS = 4
    train_env = make_vec_env(
        lambda: Monitor(SensexTradingEnv(df=train_df), logs_dir),
        n_envs=NUM_ENVS,
        vec_env_cls=DummyVecEnv
    )

    # 2. Configure PPO Agent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"\nConfiguring PPO Agent on device: {device}")
    
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=0.0001,
        n_steps=2048,        # Increased from 1024 for more stable updates with multiple envs
        batch_size=256,      # Increased for better hardware utilization and stability
        n_epochs=10,
        gamma=0.99,          # Increased back to 0.99 for longer-term planning
        ent_coef=0.02,       # Slightly increased entropy for more robust exploration
        verbose=0,
        device=device
    )

    # 3. Train the Agent (Initial Phase)
    INITIAL_TIMESTEPS = 100000
    logging.info(f"Phase 1: Training PPO Agent for {INITIAL_TIMESTEPS} timesteps...")
    
    model.learn(total_timesteps=INITIAL_TIMESTEPS)
    logging.info("Phase 1: Training Complete.")

    # 4. Analyze Learning Curve (Verification Step)
    monitor_path = os.path.join(logs_dir, 'monitor.csv')
    y = []
    x = []
    
    if os.path.exists(monitor_path):
        import csv
        with open(monitor_path, 'r') as f:
            lines = f.readlines()
        for idx, line in enumerate(lines[2:]):
            parts = line.split(',')
            if len(parts) >= 1:
                try:
                    y.append(float(parts[0]))
                    x.append(idx)
                except ValueError:
                    pass
    
    y = np.array(y)
    x = np.array(x)
    
    if len(y) > 10:
        # Check if the last 20% of episodes performed better than the first 20% of episodes
        fifth_idx = max(int(len(y)*0.2), 1)
        first_mean_rewards = np.mean(y[:fifth_idx])
        recent_mean_rewards = np.mean(y[-fifth_idx:])
        
        logging.info(f"Initial Phase Mean Reward: {first_mean_rewards:.2f}")
        logging.info(f"Recent Phase Mean Reward:  {recent_mean_rewards:.2f}")
        
        improving = recent_mean_rewards > first_mean_rewards
    else:
        improving = True # Insufficient episodes to definitively reject, assume learning
        
    # Plot phase 1 curve to disk
    plt.figure(figsize=(10,5))
    if len(y) > 0:
        plt.plot(x, y, alpha=0.3)
        if len(y) > 10:
            plt.plot(x[len(x)-len(moving_average(y, 10)):], moving_average(y, 10), color='blue', linewidth=2)
    plt.title(f'PPO Portfolio Performance Learning Curve ({INITIAL_TIMESTEPS} Steps)')
    plt.xlabel('Episodes')
    plt.ylabel('Episodic Reward (Profit)')
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, f'ppo_learning_curve_{INITIAL_TIMESTEPS//1000}k.png'))
    plt.close()

    # 5. Extend Training or Adjust Strategy
    model_save_path = os.path.join(models_dir, 'ppo_sensex_bot')
    
    if improving:
        logging.info("\n-> Agent displays upward profit trend. Extending training to 200,000 total timesteps...")
        model.learn(total_timesteps=100000, reset_num_timesteps=False)
        logging.info("Phase 2: Training Complete (200k timesteps total).")
    else:
        logging.warning("\n-> Agent did not display strong upward trend. You may need to tune hyperparameters.")
        logging.info(f"Saving initial {INITIAL_TIMESTEPS} model regardless.")

    # Save trained model to models/ folder
    model.save(model_save_path)
    logging.info(f"\nFinal RL Model successfully saved to {os.path.normpath(model_save_path)}.zip")

if __name__ == "__main__":
    main()
