import numpy as np
from tqdm import tqdm
import time
from src.utils import evaluate_model

class GLOCAL_K:
    """
    GLOCAL-K algorithm for matrix factorization
    This algorithm combines global and local models for better recommendations
    """
    def __init__(self, n_factors=100, learning_rate=0.005, regularization=0.02, 
                 n_epochs=100, k=5, alpha=0.5, random_state=42):
        """
        Initialize GLOCAL-K
        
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
        k: int
            Number of neighbors for local model
        alpha: float
            Weight for combining global and local models (0 <= alpha <= 1)
            alpha=0: only local model, alpha=1: only global model
        random_state: int
            Random seed
        """
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        self.k = k
        self.alpha = alpha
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
        self: GLOCAL_K
            The fitted model
        """
        self.n_users, self.n_items = train_matrix.shape
        self.train_matrix = train_matrix
        
        # Initialize user and item factors for global model
        self.user_factors = np.random.normal(0, 0.1, (self.n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.1, (self.n_items, self.n_factors))
        
        # Compute user similarity matrix for local model
        self.user_similarity = self._compute_user_similarity(train_matrix)
        
        # Get non-zero entries in the training matrix
        self.train_user_indices, self.train_item_indices = train_matrix.nonzero()
        self.train_ratings = train_matrix[self.train_user_indices, self.train_item_indices]
        
        # Training history
        self.train_rmse_history = []
        self.test_rmse_history = []
        self.time_per_epoch = []
        
        # Training loop for global model
        iterator = range(self.n_epochs)
        if verbose:
            iterator = tqdm(iterator, desc="Training GLOCAL-K")
            
        for epoch in iterator:
            start_time = time.time()
            
            # Shuffle training data
            indices = np.arange(len(self.train_user_indices))
            np.random.shuffle(indices)
            
            # Stochastic updates for global model
            for idx in indices:
                user_idx = self.train_user_indices[idx]
                item_idx = self.train_item_indices[idx]
                rating = self.train_ratings[idx]
                
                # Compute prediction and error
                global_prediction = np.dot(self.user_factors[user_idx], self.item_factors[item_idx])
                local_prediction = self._predict_local(user_idx, item_idx)
                
                # Combined prediction
                prediction = self.alpha * global_prediction + (1 - self.alpha) * local_prediction
                error = rating - prediction
                
                # Update global model parameters
                user_factors_update = self.learning_rate * (2 * self.alpha * error * self.item_factors[item_idx] - 
                                                          2 * self.regularization * self.user_factors[user_idx])
                self.user_factors[user_idx] += user_factors_update
                
                item_factors_update = self.learning_rate * (2 * self.alpha * error * self.user_factors[user_idx] - 
                                                          2 * self.regularization * self.item_factors[item_idx])
                self.item_factors[item_idx] += item_factors_update
            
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
    
    def _compute_user_similarity(self, train_matrix):
        """
        Compute user similarity matrix using cosine similarity
        
        Parameters:
        -----------
        train_matrix: numpy.ndarray
            User-item rating matrix
            
        Returns:
        --------
        user_similarity: numpy.ndarray
            User similarity matrix
        """
        # Normalize ratings by subtracting mean rating for each user
        user_means = np.zeros(self.n_users)
        for u in range(self.n_users):
            user_ratings = train_matrix[u]
            if user_ratings.sum() > 0:
                user_means[u] = user_ratings.sum() / np.count_nonzero(user_ratings)
        
        # Create normalized matrix
        normalized_matrix = train_matrix.copy()
        for u in range(self.n_users):
            nonzero_indices = normalized_matrix[u].nonzero()[0]
            normalized_matrix[u, nonzero_indices] -= user_means[u]
        
        # Compute cosine similarity
        norms = np.sqrt(np.sum(normalized_matrix**2, axis=1))
        norms[norms == 0] = 1  # Avoid division by zero
        
        normalized_matrix = normalized_matrix / norms[:, np.newaxis]
        user_similarity = normalized_matrix @ normalized_matrix.T
        
        return user_similarity
    
    def _predict_local(self, user_idx, item_idx):
        """
        Make local prediction based on similar users
        
        Parameters:
        -----------
        user_idx: int
            User index
        item_idx: int
            Item index
            
        Returns:
        --------
        prediction: float
            Predicted rating
        """
        # Get similarity scores for this user
        similarities = self.user_similarity[user_idx]
        
        # Find k most similar users who rated this item
        rated_by = np.where(self.train_matrix[:, item_idx] > 0)[0]
        if len(rated_by) == 0:
            return 0.0
        
        # Get similarity scores for users who rated this item
        sim_scores = similarities[rated_by]
        
        # Sort by similarity and take top k
        if len(sim_scores) > self.k:
            top_k_idx = np.argsort(sim_scores)[-self.k:]
            top_users = rated_by[top_k_idx]
            top_similarities = sim_scores[top_k_idx]
        else:
            top_users = rated_by
            top_similarities = sim_scores
        
        # If no similar users, return 0
        if len(top_users) == 0 or np.sum(top_similarities) == 0:
            return 0.0
        
        # Weighted average of ratings from similar users
        ratings = self.train_matrix[top_users, item_idx]
        prediction = np.sum(ratings * top_similarities) / np.sum(top_similarities)
        
        return prediction
    
    def predict(self):
        """
        Predict ratings for all user-item pairs
        
        Returns:
        --------
        predictions: numpy.ndarray
            Predicted ratings
        """
        # Global predictions
        global_predictions = np.dot(self.user_factors, self.item_factors.T)
        
        # Local predictions (computed on-demand for non-zero entries)
        predictions = global_predictions.copy()
        
        # For efficiency, only compute local predictions for test items
        # In a real system, this would be done on-demand for specific user-item pairs
        if self.alpha < 1.0:  # Only if local model has some weight
            for u in range(self.n_users):
                for i in range(self.n_items):
                    if self.train_matrix[u, i] == 0:  # Only predict for unrated items
                        local_pred = self._predict_local(u, i)
                        predictions[u, i] = self.alpha * global_predictions[u, i] + (1 - self.alpha) * local_pred
        
        return predictions
    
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