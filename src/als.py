import numpy as np
from tqdm import tqdm
import time
from scipy.sparse import csr_matrix
from src.utils import evaluate_model

class ALS:
    """
    Matrix Factorization using Alternating Least Squares
    """
    def __init__(self, n_factors=100, regularization=0.1, n_iterations=20, random_state=42):
        """
        Initialize ALS
        
        Parameters:
        -----------
        n_factors: int
            Number of latent factors
        regularization: float
            Regularization parameter
        n_iterations: int
            Number of iterations
        random_state: int
            Random seed
        """
        self.n_factors = n_factors
        self.regularization = regularization
        self.n_iterations = n_iterations
        self.random_state = random_state
        np.random.seed(random_state)
        
    def fit(self, train_matrix, test_data=None, user_mapping=None, item_mapping=None, verbose=True):
        """
        Fit the model to data
        
        Parameters:
        -----------
        train_matrix: numpy.ndarray
            User-item rating matrix for training
        test_data: pandas.DataFrame, optional
            Test data for evaluation during training
        user_mapping: dict, optional
            Mapping from user IDs to indices
        item_mapping: dict, optional
            Mapping from item IDs to indices
        verbose: bool
            Whether to print progress
            
        Returns:
        --------
        self: ALS
            The fitted model
        """
        self.n_users, self.n_items = train_matrix.shape
        
        # Initialize user and item factors
        self.user_factors = np.random.normal(0, 0.1, (self.n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (self.n_items, self.n_factors))
        
        # Convert to sparse matrix for efficiency
        self.train_sparse = csr_matrix(train_matrix)
        
        # Training history
        self.train_rmse_history = []
        self.test_rmse_history = []
        self.time_per_iteration = []
        
        # Training loop
        iterator = range(self.n_iterations)
        if verbose:
            iterator = tqdm(iterator, desc="Training ALS")
            
        for iteration in iterator:
            start_time = time.time()
            
            # Update user factors
            for u in range(self.n_users):
                # Get items rated by user u
                item_indices = self.train_sparse[u].indices
                if len(item_indices) == 0:
                    continue
                    
                # Get ratings for those items
                ratings = self.train_sparse[u].data
                
                # Get item factors for those items
                item_factors_u = self.item_factors[item_indices]
                
                # Compute A and b for the least squares problem
                A = item_factors_u.T @ item_factors_u + self.regularization * np.eye(self.n_factors)
                b = item_factors_u.T @ ratings
                
                # Solve the least squares problem
                self.user_factors[u] = np.linalg.solve(A, b)
            
            # Update item factors
            for i in range(self.n_items):
                # Get users who rated item i
                user_indices = self.train_sparse[:, i].indices
                if len(user_indices) == 0:
                    continue
                    
                # Get ratings from those users
                ratings = self.train_sparse[:, i].data
                
                # Get user factors for those users
                user_factors_i = self.user_factors[user_indices]
                
                # Compute A and b for the least squares problem
                A = user_factors_i.T @ user_factors_i + self.regularization * np.eye(self.n_factors)
                b = user_factors_i.T @ ratings
                
                # Solve the least squares problem
                self.item_factors[i] = np.linalg.solve(A, b)
            
            # Record time per iteration
            iteration_time = time.time() - start_time
            self.time_per_iteration.append(iteration_time)
            
            # Compute training RMSE
            train_predictions = self.predict()
            train_rmse, _ = evaluate_model(train_predictions, test_data, user_mapping, item_mapping)
            self.train_rmse_history.append(train_rmse)
            
            # Compute test RMSE if test data is provided
            if test_data is not None and user_mapping is not None and item_mapping is not None:
                test_rmse, _ = evaluate_model(train_predictions, test_data, user_mapping, item_mapping)
                self.test_rmse_history.append(test_rmse)
                
                if verbose:
                    print(f"Iteration {iteration+1}/{self.n_iterations} - Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}, Time: {iteration_time:.2f}s")
            elif verbose:
                print(f"Iteration {iteration+1}/{self.n_iterations} - Train RMSE: {train_rmse:.4f}, Time: {iteration_time:.2f}s")
        
        return self
    
    def predict(self):
        """
        Predict ratings for all user-item pairs
        
        Returns:
        --------
        predictions: numpy.ndarray
            Predicted ratings
        """
        return np.dot(self.user_factors, self.item_factors.T)
    
    def get_training_history(self):
        """
        Get training history
        
        Returns:
        --------
        history: dict
            Training history
        """
        return {
            'train_rmse': self.train_rmse_history,
            'test_rmse': self.test_rmse_history,
            'time_per_iteration': self.time_per_iteration
        }