import pandas as pd
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def main():
    # Paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_data_path = os.path.join(base_dir, '..', 'data', 'raw', 'sensex_ohlcv.csv')
    splits_dir = os.path.join(base_dir, '..', 'data', 'splits')
    os.makedirs(splits_dir, exist_ok=True)

    logging.info(f"Loading raw data from {raw_data_path}")
    
    # Load dataset, ensuring Date is the index and parsed as datetime
    try:
        df = pd.read_csv(raw_data_path, index_col='Date', parse_dates=True)
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        return

    # 1. Sort dataframe by date ascending (confirm no gaps)
    df.sort_index(ascending=True, inplace=True)
    logging.info("Sorted dataframe by date ascending.")

    # 2. Compute 70/15/15 cutoff indices on total row count
    n = len(df)
    train_end = int(0.70 * n)
    val_end = int(0.85 * n)

    # 3. Slice into train_df, val_df, test_df (Never shuffle time-series data)
    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    logging.info(f"Total Rows: {n}")
    logging.info(f"Train Rows [0  - 70%]: {len(train_df)}")
    logging.info(f"Val Rows   [70% - 85%]: {len(val_df)}")
    logging.info(f"Test Rows  [85% - 100%]: {len(test_df)}")

    # 4. Assert no date overlap between splits
    assert train_df.index[-1] < val_df.index[0], "Error: Overlap between Train and Validation sets!"
    assert val_df.index[-1] < test_df.index[0], "Error: Overlap between Validation and Test sets!"
    logging.info("Assertion passed: No date overlap between Train, Val, and Test splits.")
    
    logging.info(f"Train date range: {train_df.index.min().date()} to {train_df.index.max().date()}")
    logging.info(f"Val date range:   {val_df.index.min().date()} to {val_df.index.max().date()}")
    logging.info(f"Test date range:  {test_df.index.min().date()} to {test_df.index.max().date()}")

    # 5. Save each split to separate CSVs
    train_path = os.path.join(splits_dir, 'train.csv')
    val_path = os.path.join(splits_dir, 'val.csv')
    test_path = os.path.join(splits_dir, 'test.csv')

    train_df.to_csv(train_path)
    val_df.to_csv(val_path)
    test_df.to_csv(test_path)

    logging.info(f"Saved splits to {os.path.normpath(splits_dir)}")

if __name__ == "__main__":
    main()
