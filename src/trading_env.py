import os
import pandas as pd
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

class SensexTradingEnv(gym.Env):
    """
    Advanced Long/Short Trading Environment.
    Action Space: 3 (0: FLAT, 1: LONG, 2: SHORT)
    Observation Space: 16 features (14 Tech + 1 Sentiment + 1 Agent Position)
    """
    metadata = {'render_modes': ['human']}

    def __init__(self, data_path=None, df=None):
        super(SensexTradingEnv, self).__init__()
        
        if df is not None:
            self.df = df.reset_index(drop=True)
        elif data_path is not None:
            self.df = pd.read_csv(data_path)
        else:
            raise ValueError("Must provide either data_path or df.")
        
        # Pre-convert to numpy for performance
        self.prices = self.df['Close'].values.astype(np.float32)
        
        # Expanded Features (Including Micro Indicators)
        self.feature_cols = [
            'RSI_14_zscore', 'MACD_12_26_9_zscore', 'MACDh_12_26_9_zscore', 'MACDs_12_26_9_zscore',
            'BBL_20_2.0_zscore', 'BBM_20_2.0_zscore', 'BBU_20_2.0_zscore', 'ATRr_14_zscore',
            'SMA_50_zscore', 'SMA_200_zscore', 'VWAP_Daily_zscore', 'Sentiment',
            'RSI_3_zscore', 'EMA_5_zscore', 'EMA_9_zscore'
        ]
        
        self.features = self.df[self.feature_cols].values.astype(np.float32)
        self.features = np.nan_to_num(self.features, nan=0.0)
        self.num_steps = len(self.df)
        
        # Action space: 0 = Target FLAT, 1 = Target LONG, 2 = Target SHORT
        self.action_space = spaces.Discrete(3)
        
        # Observation space: 15 features + 1 Position state + 1 Days Held = 17
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(17,), 
            dtype=np.float32
        )
        
        # Trading parameters
        self.INITIAL_CAPITAL = 1000000.0 # Increased capital for better share granularity
        self.TRADE_FEE = 0.0 # Fees removed per user request
        
        # State variables
        self.current_step = 0
        self.cash = self.INITIAL_CAPITAL
        self.shares_held = 0
        self.position_state = 0 # 0=Flat, 1=Long, -1=Short
        self.days_held = 0
        self.prev_portfolio_value = self.INITIAL_CAPITAL

    def _get_mtm_portfolio(self, current_price):
        """Calculate Mark-To-Market Value of Portfolio accounting for Short Liability"""
        if self.position_state == 1:
            return self.cash + (self.shares_held * current_price)
        elif self.position_state == -1:
            return self.cash - (self.shares_held * current_price)
        else:
            return self.cash

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.cash = self.INITIAL_CAPITAL
        self.shares_held = 0
        self.position_state = 0
        self.days_held = 0
        self.prev_portfolio_value = self.INITIAL_CAPITAL
        
        return self._get_observation(), {}

    def _get_observation(self):
        market_obs = self.features[self.current_step]
        agent_position = np.array([float(self.position_state)], dtype=np.float32)
        days_tracker = np.array([float(self.days_held)], dtype=np.float32)
        
        obs = np.concatenate((market_obs, agent_position, days_tracker))
        return obs

    def step(self, action):
        current_price = self.prices[self.current_step]
        trade_executed = False
        
        # Map action to target position
        target_position = 0
        if action == 1: target_position = 1
        elif action == 2: target_position = -1

        # [NEW] Enforce 5-Day Max Limit Rule
        limit_breached = False
        if self.position_state != 0 and self.days_held >= 5:
            target_position = 0  # FORCED LIQUIDATION to Flat
            limit_breached = True

        # Mark previous exactly before action
        self.prev_portfolio_value = self._get_mtm_portfolio(current_price)

        # STATE TRANSITION LOGIC
        if self.position_state != target_position:
            # 1. Close Existing Position
            if self.position_state == 1: # Close Long
                self.cash += (self.shares_held * current_price) - self.TRADE_FEE
                self.shares_held = 0
                trade_executed = True
            elif self.position_state == -1: # Cover Short
                self.cash -= (self.shares_held * current_price) + self.TRADE_FEE
                self.shares_held = 0
                trade_executed = True
                
            self.position_state = 0
            self.days_held = 0 # Reset holding clock on transition
            
            # 2. Open New Target Position
            if target_position == 1: # Open Long
                max_shares = int(self.cash // current_price)
                if max_shares > 0:
                    self.cash -= (max_shares * current_price)
                    self.shares_held = max_shares
                    self.position_state = 1
                    trade_executed = True
                    
            elif target_position == -1: # Open Short
                max_shares = int(self.cash // current_price)
                if max_shares > 0:
                    # Receive cash from short selling borrowed shares
                    self.cash += (max_shares * current_price)
                    self.shares_held = max_shares
                    self.position_state = -1
                    trade_executed = True
        else:
            if self.position_state != 0:
                self.days_held += 1 # Advance holding clock if maintaining position

        # Advance Time
        self.current_step += 1
        done = self.current_step >= self.num_steps - 1
        truncated = False
        
        # Calculate new MTM Value
        if not done:
            new_price = self.prices[self.current_step]
        else:
            new_price = current_price
            
        curr_portfolio_value = self._get_mtm_portfolio(new_price)

        # Calculate Alpha Returns
        if self.prev_portfolio_value > 0:
            agent_return = (curr_portfolio_value - self.prev_portfolio_value) / self.prev_portfolio_value
        else:
            agent_return = 0.0
            
        if not done:
            market_return = (new_price - current_price) / current_price
        else:
            market_return = 0.0
            
        # RL Reward Math (Focusing on Profitability & Efficiency)
        # Use absolute return instead of alpha to avoid confusing the agent when FLAT
        reward = agent_return * 2000.0  # Increased scale for clearer signal
        
        # Small exploration bonus for taking a position (prevents "stay flat" local minimum)
        if trade_executed and target_position != 0:
            reward += 0.05
            
        # [REFINED] Holding Cost and Eviction Penalty
        if self.position_state != 0:
            # Time-based decay: gets more expensive to hold over time
            reward -= (self.days_held * 0.01)
            
        if limit_breached:
            reward -= 5.0 # Increased penalty for hitting max hold time
            
        obs = self._get_observation() if not done else np.zeros(17, dtype=np.float32)
        
        info = {
            'portfolio_value': curr_portfolio_value,
            'cash': self.cash,
            'shares_held': self.shares_held,
            'trade_executed': trade_executed
        }

        return obs, reward, done, truncated, info

def test_environment():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, '..', 'data', 'processed', 'master_dataset.csv')
    
    env = SensexTradingEnv(data_path)
    check_env(env, warn=True)
    logging.info("SUCCESS: Advanced Short-Selling Environment passed standard check_env() validation!")

if __name__ == "__main__":
    test_environment()
