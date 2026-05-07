from .utils import check_file
import pickle
import os

def load_behavior(file_path):
    """
    Load behavioral data from a pickle file located in the specified directory.

    Args:
        file_path (str): The directory path where the pickle file is located.
    Returns:
        dict: The loaded behavioral data.
    """

    if check_file(file_path) is False:
        return
    else:
        os.chdir(f'{file_path}')

    with open('behavior.pickle', 'rb') as f:
        behavior = pickle.load(f)

    return behavior