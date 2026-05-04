import os
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
import logging
import sys

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))
from trading_env import SensexTradingEnv

logging.basicConfig(level=logging.INFO, format='%(message)s')

def verify():
    base_dir = os.getcwd()
    data_path = os.path.join(base_dir, 'data', 'processed', 'master_dataset.csv')
    logs_dir = os.path.join(base_dir, 'logs', 'test_logs')
    os.makedirs(logs_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    train_df = df[df['Date'] < '2023-01-01'].copy()
    
    NUM_ENVS = 2 # Small number for verification
    train_env = make_vec_env(
        lambda: Monitor(SensexTradingEnv(df=train_df), os.path.join(logs_dir, 'test')),
        n_envs=NUM_ENVS,
        vec_env_cls=DummyVecEnv
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Verifying training on device: {device}")
    
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        n_steps=128,
        batch_size=64,
        verbose=1,
        device=device
    )

    logging.info("Starting short training (256 steps)...")
    model.learn(total_timesteps=256)
    logging.info("Verification training successful!")

if __name__ == "__main__":
    verify()
