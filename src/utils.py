import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error

def load_movielens_data(dataset_name='ML-100k'):
    """
    Load MovieLens dataset
    
    Parameters:
    -----------
    dataset_name: str
        Name of the dataset ('ML-100k' or 'ML-1M')
        
    Returns:
    --------
    train_data: pandas.DataFrame
        Training data
    test_data: pandas.DataFrame
        Test data
    """
    base_path = os.path.join(os.getcwd(), 'dataset')
    
    if dataset_name == 'ML-100k':
        train_path = os.path.join(base_path, 'ML-100k', 'movielens_100k_u1_train.csv')
        test_path = os.path.join(base_path, 'ML-100k', 'movielens_100k_u1_test.csv')
    elif dataset_name == 'ML-1M':
        train_path = os.path.join(base_path, 'ML-1M', 'train.csv')
        test_path = os.path.join(base_path, 'ML-1M', 'test.csv')
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    train_data = pd.read_csv(train_path)
    test_data = pd.read_csv(test_path)
    
    return train_data, test_data

def preprocess_data(train_data, test_data):
    """
    Preprocess data for matrix factorization
    
    Parameters:
    -----------
    train_data: pandas.DataFrame
        Training data
    test_data: pandas.DataFrame
        Test data
        
    Returns:
    --------
    train_matrix: numpy.ndarray
        User-item rating matrix for training
    test_matrix: numpy.ndarray
        User-item rating matrix for testing
    n_users: int
        Number of users
    n_items: int
        Number of items
    """
    # Get unique users and items
    users = set(train_data['user_id'].unique()).union(set(test_data['user_id'].unique()))
    items = set(train_data['item_id'].unique()).union(set(test_data['item_id'].unique()))
    
    n_users = len(users)
    n_items = len(items)
    
    # Create user and item mappings
    user_mapping = {user: i for i, user in enumerate(sorted(users))}
    item_mapping = {item: i for i, item in enumerate(sorted(items))}
    
    # Create rating matrices
    train_matrix = np.zeros((n_users, n_items))
    test_matrix = np.zeros((n_users, n_items))
    
    # Fill training matrix
    for _, row in train_data.iterrows():
        user_idx = user_mapping[row['user_id']]
        item_idx = item_mapping[row['item_id']]
        train_matrix[user_idx, item_idx] = row['rating']
    
    # Fill test matrix
    for _, row in test_data.iterrows():
        user_idx = user_mapping[row['user_id']]
        item_idx = item_mapping[row['item_id']]
        test_matrix[user_idx, item_idx] = row['rating']
    
    return train_matrix, test_matrix, n_users, n_items, user_mapping, item_mapping

def evaluate_model(predictions, test_data, user_mapping, item_mapping):
    """
    Evaluate model performance
    
    Parameters:
    -----------
    predictions: numpy.ndarray
        Predicted ratings
    test_data: pandas.DataFrame
        Test data
    user_mapping: dict
        Mapping from user IDs to indices
    item_mapping: dict
        Mapping from item IDs to indices
        
    Returns:
    --------
    rmse: float
        Root Mean Squared Error
    mae: float
        Mean Absolute Error
    """
    y_true = []
    y_pred = []
    
    for _, row in test_data.iterrows():
        if row['user_id'] in user_mapping and row['item_id'] in item_mapping:
            user_idx = user_mapping[row['user_id']]
            item_idx = item_mapping[row['item_id']]
            y_true.append(row['rating'])
            y_pred.append(predictions[user_idx, item_idx])
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    return rmse, mae

def plot_learning_curve(train_errors, test_errors, title, xlabel, ylabel, save_path=None):
    """
    Plot learning curve
    
    Parameters:
    -----------
    train_errors: list
        Training errors
    test_errors: list
        Test errors
    title: str
        Plot title
    xlabel: str
        X-axis label
    ylabel: str
        Y-axis label
    save_path: str, optional
        Path to save the figure
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_errors, label='Training')
    plt.plot(test_errors, label='Test')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def plot_regularization_effect(reg_values, train_errors, test_errors, title, save_path=None):
    """
    Plot effect of regularization
    
    Parameters:
    -----------
    reg_values: list
        Regularization values
    train_errors: list
        Training errors
    test_errors: list
        Test errors
    title: str
        Plot title
    save_path: str, optional
        Path to save the figure
    """
    plt.figure(figsize=(10, 6))
    plt.semilogx(reg_values, train_errors, 'o-', label='Training RMSE')
    plt.semilogx(reg_values, test_errors, 's-', label='Test RMSE')
    plt.title(title)
    plt.xlabel('Regularization Parameter (λ)')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()

def save_results(results, filename):
    """
    Save results to CSV file
    
    Parameters:
    -----------
    results: dict
        Results dictionary
    filename: str
        Output filename
    """
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"Results saved to {filename}")