import numpy as np
import pandas as pd

# Optional Numba acceleration – if not installed, the decorator becomes a no-op
try:
    from numba import jit
except ImportError:
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

@jit(nopython=True, fastmath=True)
def svd_epoch(u_matrix, v_matrix, bias_u, bias_v, global_bias,
              user_indices, service_indices, ratings,
              learning_rate, reg_coeff, loss_type, reg_type):
    """
    Perform one epoch of SGD updates for FunkSVD.

    Parameters
    ----------
    u_matrix, v_matrix : 2D arrays (users x factors, services x factors)
    bias_u, bias_v : 1D arrays (user biases, service biases)
    global_bias : float
    user_indices, service_indices : 1D int arrays of length n_interactions
    ratings : 1D float array of length n_interactions
    learning_rate, reg_coeff : float
    loss_type : int, 0 for L1, 1 for L2
    reg_type : int, 0 for L2, 1 for L1

    Returns
    -------
    sum_abs_error : float, sum of absolute errors over the epoch
    """
    n = len(ratings)
    k = u_matrix.shape[1]
    sum_abs_error = 0.0
    for i in range(n):
        user = user_indices[i]
        service = service_indices[i]
        rating = ratings[i]

        # Prediction
        dot_p = 0.0
        for f in range(k):
            dot_p += u_matrix[user, f] * v_matrix[service, f]
        pred = dot_p + bias_u[user] + bias_v[service] + global_bias
        error = rating - pred
        sum_abs_error += abs(error)

        # Loss gradient
        if loss_type == 0:          # L1
            loss_grad = 1.0 if error > 0 else (-1.0 if error < 0 else 0.0)
        else:                        # L2
            loss_grad = error

        bu = bias_u[user]
        bv = bias_v[service]

        # Regularization gradients for biases
        if reg_type == 0:            # L2
            reg_bu = bu
            reg_bv = bv
        else:                        # L1
            reg_bu = 1.0 if bu > 0 else (-1.0 if bu < 0 else 0.0)
            reg_bv = 1.0 if bv > 0 else (-1.0 if bv < 0 else 0.0)

        bias_u[user] += learning_rate * (loss_grad - reg_coeff * reg_bu)
        bias_v[service] += learning_rate * (loss_grad - reg_coeff * reg_bv)

        # Factors update with zero allocation
        for f in range(k):
            u_f = u_matrix[user, f]
            v_f = v_matrix[service, f]
            if reg_type == 0:        # L2
                reg_u = u_f
                reg_v = v_f
            else:                    # L1
                reg_u = 1.0 if u_f > 0 else (-1.0 if u_f < 0 else 0.0)
                reg_v = 1.0 if v_f > 0 else (-1.0 if v_f < 0 else 0.0)
            u_matrix[user, f] += learning_rate * (loss_grad * v_f - reg_coeff * reg_u)
            v_matrix[service, f] += learning_rate * (loss_grad * u_f - reg_coeff * reg_v)

    return sum_abs_error


@jit(nopython=True, fastmath=True)
def fast_predict_val(u_matrix, v_matrix, bias_u, bias_v, global_bias, valid_u, valid_v, valid_y, min_r, max_r):
    """Fast validation MAE computation for pre-mapped indices."""
    n = len(valid_y)
    k = u_matrix.shape[1]
    n_users = u_matrix.shape[0]
    n_services = v_matrix.shape[0]
    total_abs_err = 0.0
    for i in range(n):
        u = valid_u[i]
        s = valid_v[i]
        if u >= 0 and u < n_users and s >= 0 and s < n_services:
            dot_p = 0.0
            for f in range(k):
                dot_p += u_matrix[u, f] * v_matrix[s, f]
            pred = dot_p + bias_u[u] + bias_v[s] + global_bias
        else:
            pred = global_bias
        if pred < min_r:
            pred = min_r
        elif pred > max_r:
            pred = max_r
        total_abs_err += abs(valid_y[i] - pred)
    return total_abs_err / n


class FunkSVD:

    def __init__(self, learning_rate=0.1, n_factors=10, reg_coeff=0.1,
                 max_learning_rate: float = 1, min_learning_rate: float = 1e-6,
                 loss_function: str = 'l1', regularization: str = 'l2'):
        """
        Parameters
        ----------
        loss_function : str, default='l1'
            Loss type for the prediction error. Options: 'l1' (absolute error),
            'l2' (squared error). The gradient used in updates is the derivative
            of the loss w.r.t. the prediction.
        regularization : str, default='l2'
            Regularization type applied to user/item factors and biases.
            Options: 'l1' (L1 penalty), 'l2' (L2 penalty).
        """
        if loss_function not in ('l1', 'l2'):
            raise ValueError("loss_function must be 'l1' or 'l2'")
        if regularization not in ('l1', 'l2'):
            raise ValueError("regularization must be 'l1' or 'l2'")

        self.n_factors = n_factors
        self.reg_coeff = reg_coeff
        self.learning_rate = learning_rate
        self.best_params_dict = None
        self.max_learning_rate = max_learning_rate
        self.min_learning_rate = min_learning_rate
        self.loss_function = loss_function
        self.regularization = regularization

    def _loss_gradient(self, error):
        """Return the gradient of the loss function w.r.t. the prediction."""
        if self.loss_function == 'l1':
            return np.sign(error)
        elif self.loss_function == 'l2':
            return error
        else:
            raise ValueError("loss_function must be 'l1' or 'l2'")

    def _regularization_gradient(self, param):
        """Return the gradient of the regularization term w.r.t. the parameter."""
        if self.regularization == 'l2':
            return param
        elif self.regularization == 'l1':
            return np.sign(param)
        else:
            raise ValueError("regularization must be 'l1' or 'l2'")

    def fit(self, X: pd.DataFrame, y: pd.Series, n_epochs: int,
            X_valid: pd.DataFrame = None, y_valid: pd.Series = None,
            stopping_rounds=10, bias_strategy='mean', verbose: int = 5,
            random_seed=1997):
        self.MIN_RATING = float(y.min())
        self.MAX_RATING = float(y.max())
        self.n_epochs = n_epochs

        # Create mappings from original IDs to indices
        self.user_mapper = {user_id: i for i, user_id in enumerate(X['user_id'].unique())}
        self.service_mapper = {service_id: i for i, service_id in enumerate(X['service_id'].unique())}
        
        # Convert IDs to indices
        user_indices = X['user_id'].map(self.user_mapper).values.astype(np.int64)
        service_indices = X['service_id'].map(self.service_mapper).values.astype(np.int64)
        ratings_arr = y.values.astype(np.float64)

        rng = np.random.default_rng(seed=random_seed)
        n_users = len(self.user_mapper)
        n_services = len(self.service_mapper)
        self.u_matrix = rng.random((n_users, self.n_factors), dtype=np.float64)
        self.v_matrix = rng.random((n_services, self.n_factors), dtype=np.float64)
        self.bias_u = rng.random(n_users, dtype=np.float64)
        self.bias_v = rng.random(n_services, dtype=np.float64)

        if bias_strategy == 'mean':
            self.global_bias = float(y.mean())
        elif bias_strategy == 'median':
            self.global_bias = float(y.median())
        else:
            raise ValueError("bias_strategy must be 'mean' or 'median'")

        # Pre-map validation set for ultra-fast validation error check
        has_valid = X_valid is not None and y_valid is not None
        if has_valid:
            valid_u = X_valid['user_id'].map(self.user_mapper).fillna(-1).values.astype(np.int64)
            valid_v = X_valid['service_id'].map(self.service_mapper).fillna(-1).values.astype(np.int64)
            valid_y = y_valid.values.astype(np.float64)

        best_mae = float('inf')
        previous_mae = float('inf')
        patience_counter = 0
        best_epoch = 0
        n_interactions = len(y)

        # Pre‑compute loss/regularisation type codes for the jitted function
        loss_code = 0 if self.loss_function == 'l1' else 1
        reg_code = 0 if self.regularization == 'l2' else 1

        for i in range(n_epochs):
            # Save state BEFORE updates (for bold driver revert)
            u_backup = self.u_matrix.copy()
            v_backup = self.v_matrix.copy()
            bu_backup = self.bias_u.copy()
            bv_backup = self.bias_v.copy()

            # Shuffle training data (uses the seeded rng for reproducibility)
            indices = rng.permutation(n_interactions)
            shuffled_users = user_indices[indices]
            shuffled_services = service_indices[indices]
            shuffled_y = ratings_arr[indices]

            # --- Numba‑accelerated epoch ---
            sum_errors = svd_epoch(
                self.u_matrix, self.v_matrix, self.bias_u, self.bias_v, self.global_bias,
                shuffled_users, shuffled_services, shuffled_y,
                self.learning_rate, self.reg_coeff,
                loss_code, reg_code
            )
            # --------------------------------

            current_mae = np.round((sum_errors / n_interactions), 4)

            # Bold driver logic
            if current_mae <= previous_mae:
                # Success! Increase learning rate by 5%
                self.learning_rate = min(self.max_learning_rate, self.learning_rate * 1.05)
            else:
                # Throw away the garbage weights we just calculated
                self.u_matrix = u_backup
                self.v_matrix = v_backup
                self.bias_u = bu_backup
                self.bias_v = bv_backup

                # We overshot! Cut learning rate by 50%
                self.learning_rate = max(self.min_learning_rate, self.learning_rate * 0.5)

                if verbose != 0 and i % verbose == 0:
                    print(f"Epoch {i}: Reverting! Error on the training increased from {previous_mae} to {current_mae}")
                continue

            previous_mae = current_mae

            if has_valid:
                val_mae = float(np.round(fast_predict_val(
                    self.u_matrix, self.v_matrix, self.bias_u, self.bias_v, self.global_bias,
                    valid_u, valid_v, valid_y, self.MIN_RATING, self.MAX_RATING
                ), 4))
                if val_mae < best_mae:
                    best_mae = val_mae
                    patience_counter = 0
                    best_epoch = i
                    self.save_best_weights()
                else:
                    patience_counter += 1
                    if patience_counter >= stopping_rounds:
                        if verbose != -1 and verbose != 0:
                            print(f"Early stopping at epoch {i}")
                        self.n_epochs = best_epoch
                        self.u_matrix = self.best_params_dict['u_matrix']
                        self.v_matrix = self.best_params_dict['v_matrix']
                        self.bias_u = self.best_params_dict['bias_u']
                        self.bias_v = self.best_params_dict['bias_v']
                        self.global_bias = self.best_params_dict['global_bias']
                        break

            if verbose != 0 and i % verbose == 0:
                if has_valid:
                    print(f"Epoch {i}:\t Train MAE = {current_mae} \t Validation MAE = {val_mae}")
                else:
                    print(f"Epoch {i}:\t Train MAE = {current_mae}")

        # Ensure best params are loaded if early stopping happened
        if self.best_params_dict is not None:
            self.u_matrix = self.best_params_dict['u_matrix']
            self.v_matrix = self.best_params_dict['v_matrix']
            self.bias_u = self.best_params_dict['bias_u']
            self.bias_v = self.best_params_dict['bias_v']
            self.global_bias = self.best_params_dict['global_bias']

    def save_best_weights(self):
        self.best_params_dict = {
            'u_matrix': self.u_matrix.copy(),
            'v_matrix': self.v_matrix.copy(),
            'bias_u': self.bias_u.copy(),
            'bias_v': self.bias_v.copy(),
            'global_bias': self.global_bias
        }

    def calculate_val_mae(self, X_valid, y_valid):
        preds = self.predict(X_valid)
        return float(np.mean(np.abs(y_valid.values - preds)))

    def predict(self, X_test: pd.DataFrame):
        # Map IDs to indices (fill unknowns with -1)
        user_ids = X_test['user_id'].map(self.user_mapper).fillna(-1).astype(int).values
        service_ids = X_test['service_id'].map(self.service_mapper).fillna(-1).astype(int).values

        # Identify known vs unknown rows
        known_mask = (user_ids >= 0) & (service_ids >= 0)

        # Default prediction is global median
        preds = np.full(len(X_test), self.global_bias, dtype=np.float32)

        # Calculate math ONLY for known pairs (Fast!)
        if np.any(known_mask):
            known_users = user_ids[known_mask]
            known_services = service_ids[known_mask]

            dot_prod = np.sum(self.u_matrix[known_users] * self.v_matrix[known_services], axis=1)
            term_u = self.bias_u[known_users]
            term_v = self.bias_v[known_services]

            calculated_preds = dot_prod + term_u + term_v + self.global_bias
            preds[known_mask] = calculated_preds.astype(np.float32)

        return np.clip(preds, self.MIN_RATING, self.MAX_RATING)
