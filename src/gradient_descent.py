import numpy as np
from tqdm import tqdm
import time
from src.utils import evaluate_model

class GradientDescent:
    """
    Matrix Factorization using Gradient Descent
    """
    def __init__(self, n_factors=100, learning_rate=0.005, regularization=0.02, n_epochs=100, random_state=42):
        """
        Initialize GradientDescent
        
        Parameters:
        -----------
        n_factors: int
            Number of latent factors
        learning_rate: float
            Learning rate for gradient descent
        regularization: float
            Regularization parameter
        n_epochs: int
            Number of epochs
        random_state: int
            Random seed
        """
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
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
        self: GradientDescent
            The fitted model
        """
        self.n_users, self.n_items = train_matrix.shape
        
        # Initialize user and item factors
        self.user_factors = np.random.normal(0, 0.1, (self.n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (self.n_items, self.n_factors))
        
        # Get non-zero entries in the training matrix
        self.train_user_indices, self.train_item_indices = train_matrix.nonzero()
        self.train_ratings = train_matrix[self.train_user_indices, self.train_item_indices]
        
        # Training history
        self.train_rmse_history = []
        self.test_rmse_history = []
        self.time_per_epoch = []
        
        # Training loop
        iterator = range(self.n_epochs)
        if verbose:
            iterator = tqdm(iterator, desc="Training Gradient Descent")
            
        for epoch in iterator:
            start_time = time.time()
            
            # Compute all predictions and errors at once
            predictions = np.sum(self.user_factors[self.train_user_indices] * self.item_factors[self.train_item_indices], axis=1)
            errors = self.train_ratings - predictions
            
            # Update user factors
            for i in range(len(self.train_user_indices)):
                user_idx = self.train_user_indices[i]
                item_idx = self.train_item_indices[i]
                error = errors[i]
                
                # Gradient for user factors
                user_gradient = -2 * error * self.item_factors[item_idx] + 2 * self.regularization * self.user_factors[user_idx]
                
                # Update user factors
                self.user_factors[user_idx] -= self.learning_rate * user_gradient
            
            # Update item factors
            for i in range(len(self.train_item_indices)):
                user_idx = self.train_user_indices[i]
                item_idx = self.train_item_indices[i]
                error = errors[i]
                
                # Gradient for item factors
                item_gradient = -2 * error * self.user_factors[user_idx] + 2 * self.regularization * self.item_factors[item_idx]
                
                # Update item factors
                self.item_factors[item_idx] -= self.learning_rate * item_gradient
            
            # Record time per epoch
            epoch_time = time.time() - start_time
            self.time_per_epoch.append(epoch_time)
            
            # Compute training RMSE
            train_predictions = self.predict()
            train_rmse, _ = evaluate_model(train_predictions, test_data, user_mapping, item_mapping)
            self.train_rmse_history.append(train_rmse)
            
            # Compute test RMSE if test data is provided
            if test_data is not None and user_mapping is not None and item_mapping is not None:
                test_rmse, _ = evaluate_model(train_predictions, test_data, user_mapping, item_mapping)
                self.test_rmse_history.append(test_rmse)
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{self.n_epochs} - Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f}, Time: {epoch_time:.2f}s")
            elif verbose and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{self.n_epochs} - Train RMSE: {train_rmse:.4f}, Time: {epoch_time:.2f}s")
        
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
            'time_per_epoch': self.time_per_epoch
        }