from .utils import check_file
import pandas as pd
import os

def load_signals(file_path):
    """
    Load signal data from a parquet file located in the specified directory.

    Args:
        file_path (str): The directory path where the parquet file is located.
    Returns:
        DataFrame: The loaded signal data.
    """

    if check_file(file_path) is False:
        return
    else:
        os.chdir(f'{file_path}')

    df = pd.read_parquet('rats_data.parquet')
    return df

