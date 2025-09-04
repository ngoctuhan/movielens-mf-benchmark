import os
import sys
import time
import json
import numpy as np

from src.utils import (
    load_movielens_data, 
    preprocess_data, 
    evaluate_model, 
    plot_learning_curve, 
    plot_regularization_effect,
    save_results
)
from src.gradient_descent import GradientDescent
from src.sgd import SGD
from src.als import ALS
from src.glocal_k import GLOCAL_K

# Set random seed for reproducibility
np.random.seed(42)

# Create directories if they don't exist
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('logs', exist_ok=True)

def run_single_experiment(dataset_name, model_name):
    """
    Run experiment for a specific model and dataset
    
    Parameters:
    -----------
    dataset_name: str
        Name of the dataset ('ML-100k' or 'ML-1M')
    model_name: str
        Name of the model ('GD', 'SGD', 'ALS', 'GLOCAL-K')
    """
    # Define model parameters
    params = {
        'GD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'SGD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'ALS': {
            'n_factors': 100,
            'regularization': 0.1,
            'n_iterations': 20,
            'random_state': 42
        },
        'GLOCAL-K': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'k': 5,
            'alpha': 0.5,
            'random_state': 42
        }
    }
    
    # Get parameters for the specified model
    model_params = params[model_name]
    
    # Create log file
    log_file = f"logs/{dataset_name}_{model_name}_log.txt"
    with open(log_file, 'w') as f:
        f.write(f"Running {model_name} on {dataset_name} with params: {model_params}\n")
        f.write(f"{'='*50}\n\n")
    
    print(f"\n{'='*50}")
    print(f"Running {model_name} on {dataset_name} with params: {model_params}")
    print(f"{'='*50}\n")
    
    # Load data
    train_data, test_data = load_movielens_data(dataset_name)
    
    # Preprocess data
    train_matrix, test_matrix, n_users, n_items, user_mapping, item_mapping = preprocess_data(train_data, test_data)
    
    dataset_info = f"Dataset: {dataset_name}\n"
    dataset_info += f"Number of users: {n_users}\n"
    dataset_info += f"Number of items: {n_items}\n"
    dataset_info += f"Training entries: {np.count_nonzero(train_matrix)}\n"
    dataset_info += f"Test entries: {np.count_nonzero(test_matrix)}\n"
    
    print(dataset_info)
    with open(log_file, 'a') as f:
        f.write(dataset_info)
    
    # Initialize model
    if model_name == 'GD':
        model = GradientDescent(**model_params)
    elif model_name == 'SGD':
        model = SGD(**model_params)
    elif model_name == 'ALS':
        model = ALS(**model_params)
    elif model_name == 'GLOCAL-K':
        model = GLOCAL_K(**model_params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    # Train model
    start_time = time.time()
    model.fit(train_matrix, test_data, user_mapping, item_mapping, verbose=True)
    training_time = time.time() - start_time
    
    # Make predictions
    predictions = model.predict()
    
    # Evaluate model
    train_rmse, train_mae = evaluate_model(predictions, train_data, user_mapping, item_mapping)
    test_rmse, test_mae = evaluate_model(predictions, test_data, user_mapping, item_mapping)
    
    results = f"\nResults for {model_name} on {dataset_name}:\n"
    results += f"Training RMSE: {train_rmse:.4f}\n"
    results += f"Training MAE: {train_mae:.4f}\n"
    results += f"Test RMSE: {test_rmse:.4f}\n"
    results += f"Test MAE: {test_mae:.4f}\n"
    results += f"Training time: {training_time:.2f} seconds\n"
    
    print(results)
    with open(log_file, 'a') as f:
        f.write(results)
    
    # Get training history
    history = model.get_training_history()
    
    # Plot learning curve
    plot_learning_curve(
        train_errors=history['train_rmse'],
        test_errors=history['test_rmse'],
        title=f"{model_name} Learning Curve on {dataset_name}",
        xlabel="Epoch",
        ylabel="RMSE",
        save_path=f"figures/{dataset_name}_{model_name}_learning_curve.png"
    )
    
    # Save results
    result = {
        'dataset': dataset_name,
        'model': model_name,
        'params': model_params,
        'train_rmse': float(train_rmse),
        'train_mae': float(train_mae),
        'test_rmse': float(test_rmse),
        'test_mae': float(test_mae),
        'training_time': float(training_time),
        'history': history
    }
    
    # Save result to JSON file
    result_filename = f"results/{dataset_name}_{model_name}_result.json"
    with open(result_filename, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_result = {}
        for key, value in result.items():
            if key == 'history':
                serializable_history = {}
                for hist_key, hist_value in value.items():
                    if isinstance(hist_value, np.ndarray):
                        serializable_history[hist_key] = hist_value.tolist()
                    else:
                        serializable_history[hist_key] = hist_value
                serializable_result[key] = serializable_history
            elif isinstance(value, np.ndarray):
                serializable_result[key] = value.tolist()
            elif isinstance(value, np.float64) or isinstance(value, np.float32):
                serializable_result[key] = float(value)
            else:
                serializable_result[key] = value
        json.dump(serializable_result, f, indent=4)
    
    print(f"Results saved to {result_filename}")
    with open(log_file, 'a') as f:
        f.write(f"Results saved to {result_filename}\n")

def run_regularization_experiment(dataset_name, model_name):
    """
    Run regularization experiment for a specific model and dataset
    
    Parameters:
    -----------
    dataset_name: str
        Name of the dataset ('ML-100k' or 'ML-1M')
    model_name: str
        Name of the model ('GD', 'SGD', 'ALS', 'GLOCAL-K')
    """
    # Define base parameters
    base_params = {
        'GD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'SGD': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'random_state': 42
        },
        'ALS': {
            'n_factors': 100,
            'regularization': 0.1,
            'n_iterations': 20,
            'random_state': 42
        },
        'GLOCAL-K': {
            'n_factors': 100,
            'learning_rate': 0.005,
            'regularization': 0.02,
            'n_epochs': 50,
            'k': 5,
            'alpha': 0.5,
            'random_state': 42
        }
    }
    
    # Define regularization values to try
    reg_values = [0.001, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    # Get base parameters for the specified model
    params = base_params[model_name]
    
    # Create log file
    log_file = f"logs/{dataset_name}_{model_name}_reg_log.txt"
    with open(log_file, 'w') as f:
        f.write(f"Running regularization experiment for {model_name} on {dataset_name}\n")
        f.write(f"{'='*50}\n\n")
    
    print(f"\n{'='*50}")
    print(f"Running regularization experiment for {model_name} on {dataset_name}")
    print(f"{'='*50}\n")
    
    # Load data
    train_data, test_data = load_movielens_data(dataset_name)
    
    # Preprocess data
    train_matrix, test_matrix, n_users, n_items, user_mapping, item_mapping = preprocess_data(train_data, test_data)
    
    dataset_info = f"Dataset: {dataset_name}\n"
    dataset_info += f"Number of users: {n_users}\n"
    dataset_info += f"Number of items: {n_items}\n"
    dataset_info += f"Training entries: {np.count_nonzero(train_matrix)}\n"
    dataset_info += f"Test entries: {np.count_nonzero(test_matrix)}\n"
    
    print(dataset_info)
    with open(log_file, 'a') as f:
        f.write(dataset_info)
    
    # Initialize results
    reg_results = {
        'dataset': dataset_name,
        'model': model_name,
        'base_params': params,
        'reg_values': reg_values,
        'train_rmse': [],
        'test_rmse': [],
        'training_time': []
    }
    
    # Run experiment for each regularization value
    for reg in reg_values:
        # Update regularization parameter
        params_copy = params.copy()
        params_copy['regularization'] = reg
        
        reg_info = f"\nRegularization: {reg}\n"
        print(reg_info)
        with open(log_file, 'a') as f:
            f.write(reg_info)
        
        # Initialize model
        if model_name == 'GD':
            model = GradientDescent(**params_copy)
        elif model_name == 'SGD':
            model = SGD(**params_copy)
        elif model_name == 'ALS':
            model = ALS(**params_copy)
        elif model_name == 'GLOCAL-K':
            model = GLOCAL_K(**params_copy)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        # Train model
        start_time = time.time()
        model.fit(train_matrix, test_data, user_mapping, item_mapping, verbose=False)
        training_time = time.time() - start_time
        
        # Make predictions
        predictions = model.predict()
        
        # Evaluate model
        train_rmse, _ = evaluate_model(predictions, train_data, user_mapping, item_mapping)
        test_rmse, _ = evaluate_model(predictions, test_data, user_mapping, item_mapping)
        
        # Store results
        reg_results['train_rmse'].append(float(train_rmse))
        reg_results['test_rmse'].append(float(test_rmse))
        reg_results['training_time'].append(float(training_time))
        
        results = f"Train RMSE: {train_rmse:.4f}\n"
        results += f"Test RMSE: {test_rmse:.4f}\n"
        results += f"Training time: {training_time:.2f} seconds\n"
        
        print(results)
        with open(log_file, 'a') as f:
            f.write(results)
    
    # Find best regularization value
    best_idx = np.argmin(reg_results['test_rmse'])
    best_reg = reg_values[best_idx]
    best_test_rmse = reg_results['test_rmse'][best_idx]
    
    best_results = f"\nBest regularization value: {best_reg}\n"
    best_results += f"Best test RMSE: {best_test_rmse:.4f}\n"
    
    print(best_results)
    with open(log_file, 'a') as f:
        f.write(best_results)
    
    # Add best results to reg_results
    reg_results['best_reg'] = float(best_reg)
    reg_results['best_test_rmse'] = float(best_test_rmse)
    
    # Plot regularization effect
    plot_regularization_effect(
        reg_values=reg_values,
        train_errors=reg_results['train_rmse'],
        test_errors=reg_results['test_rmse'],
        title=f"Effect of Regularization on {model_name} ({dataset_name})",
        save_path=f"figures/{dataset_name}_{model_name}_reg_effect.png"
    )
    
    # Save results to JSON file
    reg_result_filename = f"results/{dataset_name}_{model_name}_reg_result.json"
    with open(reg_result_filename, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_result = {}
        for key, value in reg_results.items():
            if isinstance(value, np.ndarray):
                serializable_result[key] = value.tolist()
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], np.float64):
                serializable_result[key] = [float(v) for v in value]
            elif isinstance(value, np.float64) or isinstance(value, np.float32):
                serializable_result[key] = float(value)
            else:
                serializable_result[key] = value
        json.dump(serializable_result, f, indent=4)
    
    print(f"Regularization results saved to {reg_result_filename}")
    with open(log_file, 'a') as f:
        f.write(f"Regularization results saved to {reg_result_filename}\n")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python run_single_experiment.py <experiment_type> <dataset_name> <model_name>")
        print("  experiment_type: 'normal' or 'reg'")
        print("  dataset_name: 'ML-100k' or 'ML-1M'")
        print("  model_name: 'GD', 'SGD', 'ALS', or 'GLOCAL-K'")
        sys.exit(1)
    
    experiment_type = sys.argv[1]
    dataset_name = sys.argv[2]
    model_name = sys.argv[3]
    
    if experiment_type == 'normal':
        run_single_experiment(dataset_name, model_name)
    elif experiment_type == 'reg':
        run_regularization_experiment(dataset_name, model_name)
    else:
        print(f"Unknown experiment type: {experiment_type}")
        print("Experiment type must be 'normal' or 'reg'")
        sys.exit(1)