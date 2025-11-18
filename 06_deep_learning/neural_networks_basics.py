"""
Deep Learning - Neural Networks Basics
=======================================
Introduction to neural networks using TensorFlow/Keras.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. SIMPLE NEURAL NETWORK - BINARY CLASSIFICATION
# ============================================================================

def simple_binary_classification():
    """Build a simple neural network for binary classification"""
    print("\n1. BINARY CLASSIFICATION NEURAL NETWORK")
    print("-" * 60)
    
    # Generate data
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                               n_redundant=5, random_state=42)
    
    # Split and scale
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Build model
    model = models.Sequential([
        layers.Dense(64, activation='relu', input_shape=(20,)),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    
    return history


# ============================================================================
# 2. MULTI-CLASS CLASSIFICATION
# ============================================================================

def multiclass_classification():
    """Neural network for multi-class classification"""
    print("\n2. MULTI-CLASS CLASSIFICATION")
    print("-" * 60)
    
    # Generate data with 5 classes
    X, y = make_classification(n_samples=1000, n_features=20, n_informative=15,
                               n_classes=5, n_clusters_per_class=1, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Build model
    model = models.Sequential([
        layers.Dense(128, activation='relu', input_shape=(20,)),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(5, activation='softmax')  # 5 classes
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',  # For integer labels
        metrics=['accuracy']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Train with callbacks
    early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=0
    )
    
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"Stopped at epoch: {len(history.history['loss'])}")


# ============================================================================
# 3. REGRESSION NEURAL NETWORK
# ============================================================================

def regression_neural_network():
    """Neural network for regression tasks"""
    print("\n3. REGRESSION NEURAL NETWORK")
    print("-" * 60)
    
    # Generate regression data
    X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_train = scaler_X.fit_transform(X_train)
    X_test = scaler_X.transform(X_test)
    y_train = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_test = scaler_y.transform(y_test.reshape(-1, 1)).ravel()
    
    # Build model
    model = models.Sequential([
        layers.Dense(64, activation='relu', input_shape=(10,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(16, activation='relu'),
        layers.Dense(1)  # No activation for regression
    ])
    
    model.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    history = model.fit(
        X_train, y_train,
        epochs=100,
        batch_size=32,
        validation_split=0.2,
        verbose=0
    )
    
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest MAE: {test_mae:.4f}")


# ============================================================================
# 4. CUSTOM ARCHITECTURE WITH FUNCTIONAL API
# ============================================================================

def functional_api_example():
    """Build complex architectures using Functional API"""
    print("\n4. FUNCTIONAL API - COMPLEX ARCHITECTURE")
    print("-" * 60)
    
    # Input layer
    inputs = keras.Input(shape=(20,))
    
    # Branch 1
    x1 = layers.Dense(64, activation='relu')(inputs)
    x1 = layers.Dropout(0.3)(x1)
    x1 = layers.Dense(32, activation='relu')(x1)
    
    # Branch 2
    x2 = layers.Dense(32, activation='relu')(inputs)
    x2 = layers.Dropout(0.3)(x2)
    
    # Concatenate branches
    concat = layers.Concatenate()([x1, x2])
    
    # Final layers
    x = layers.Dense(64, activation='relu')(concat)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs)
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nComplex Model Architecture:")
    model.summary()


# ============================================================================
# 5. LEARNING RATE SCHEDULING
# ============================================================================

def learning_rate_scheduling():
    """Demonstrate learning rate scheduling"""
    print("\n5. LEARNING RATE SCHEDULING")
    print("-" * 60)
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    model = models.Sequential([
        layers.Dense(64, activation='relu', input_shape=(20,)),
        layers.Dense(32, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Custom learning rate schedule
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=0.01,
        decay_steps=100,
        decay_rate=0.96
    )
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    history = model.fit(X_train, y_train, epochs=50, batch_size=32, verbose=0)
    print("✅ Model trained with exponential learning rate decay")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("NEURAL NETWORKS BASICS")
    print("=" * 80)
    
    simple_binary_classification()
    multiclass_classification()
    regression_neural_network()
    functional_api_example()
    learning_rate_scheduling()
    
    print("\n" + "=" * 80)
    print("KEY CONCEPTS:")
    print("=" * 80)
    print("""
    ACTIVATION FUNCTIONS:
    - ReLU: Hidden layers (most common)
    - Sigmoid: Binary classification output
    - Softmax: Multi-class classification output
    - None: Regression output
    
    LOSS FUNCTIONS:
    - binary_crossentropy: Binary classification
    - categorical_crossentropy: Multi-class (one-hot encoded)
    - sparse_categorical_crossentropy: Multi-class (integer labels)
    - mse/mae: Regression
    
    REGULARIZATION:
    - Dropout: Randomly drop neurons during training
    - BatchNormalization: Normalize layer inputs
    - L1/L2: Weight penalties
    
    OPTIMIZERS:
    - Adam: Good default choice
    - SGD: With momentum for fine-tuning
    - RMSprop: For RNNs
    
    TIPS:
    - Always scale your data
    - Use early stopping to prevent overfitting
    - Start simple, add complexity if needed
    - Monitor validation loss
    """)
