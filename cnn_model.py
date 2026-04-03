"""
CNN Architecture for Fraudulent Network Packet Detection.

Contains two model variants:
  1. PacketCNN       — Standard 1D-CNN with BatchNorm & Dropout
  2. AttentionCNN    — CNN + Self-Attention for focusing on critical traffic features

Both models take network traffic features reshaped as (samples, features, 1)
and output binary (benign/attack) or multi-class predictions.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


# =============================================================================
# Self-Attention Layer
# =============================================================================

class SelfAttentionLayer(layers.Layer):
    """
    Scaled dot-product self-attention.
    Allows the model to weigh different parts of the feature sequence
    based on their relevance to detecting attack patterns.
    """

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        d = input_shape[-1]
        self.W_q = self.add_weight("W_q", shape=(d, self.units), initializer="glorot_uniform")
        self.W_k = self.add_weight("W_k", shape=(d, self.units), initializer="glorot_uniform")
        self.W_v = self.add_weight("W_v", shape=(d, self.units), initializer="glorot_uniform")

    def call(self, x):
        Q = tf.matmul(x, self.W_q)
        K = tf.matmul(x, self.W_k)
        V = tf.matmul(x, self.W_v)
        scores = tf.matmul(Q, K, transpose_b=True) / tf.sqrt(tf.cast(self.units, tf.float32))
        weights = tf.nn.softmax(scores, axis=-1)
        return tf.matmul(weights, V)

    def get_config(self):
        return {**super().get_config(), "units": self.units}


# =============================================================================
# Standard 1D-CNN
# =============================================================================

class PacketCNN:
    """
    1D Convolutional Neural Network for packet classification.

    Architecture:
        Input → [Conv1D → BatchNorm → MaxPool] × 3 → GlobalAvgPool →
        Dense(128) → Dropout → Dense(64) → Dropout → Output

    Args:
        filters:     Tuple of filter counts per conv block (default: 64, 128, 256)
        dense_units: Tuple of dense layer sizes (default: 128, 64)
        dropouts:    Tuple of dropout rates (default: 0.5, 0.3)
        lr:          Learning rate (default: 0.001)
    """

    def __init__(self, filters=(64, 128, 256), dense_units=(128, 64),
                 dropouts=(0.5, 0.3), lr=0.001):
        self.filters = filters
        self.dense_units = dense_units
        self.dropouts = dropouts
        self.lr = lr
        self.model = None

    def build(self, input_shape, num_classes):
        """Build and compile the model."""
        inputs = layers.Input(shape=input_shape, name="packet_input")
        x = inputs

        # Convolutional blocks
        for i, f in enumerate(self.filters):
            x = layers.Conv1D(f, kernel_size=3, activation="relu", padding="same",
                              kernel_regularizer=regularizers.l2(1e-4),
                              name=f"conv{i+1}")(x)
            x = layers.BatchNormalization(name=f"bn{i+1}")(x)
            if i < len(self.filters) - 1:
                x = layers.MaxPooling1D(pool_size=2, name=f"pool{i+1}")(x)

        x = layers.GlobalAveragePooling1D(name="global_pool")(x)

        # Dense layers
        for i, (units, drop) in enumerate(zip(self.dense_units, self.dropouts)):
            x = layers.Dense(units, activation="relu", name=f"dense{i+1}")(x)
            x = layers.Dropout(drop, name=f"dropout{i+1}")(x)

        # Output
        if num_classes == 2:
            outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
            loss = "binary_crossentropy"
            metrics = ["accuracy", tf.keras.metrics.AUC(name="auc"),
                       tf.keras.metrics.Precision(name="precision"),
                       tf.keras.metrics.Recall(name="recall")]
        else:
            outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]

        self.model = models.Model(inputs, outputs, name="PacketCNN")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss=loss, metrics=metrics,
        )
        return self.model

    def summary(self):
        if self.model:
            self.model.summary()


# =============================================================================
# CNN + Self-Attention
# =============================================================================

class AttentionCNN:
    """
    CNN with Self-Attention mechanism.

    Inserts an attention layer between conv blocks to let the model focus
    on the most discriminative traffic features — especially useful for
    detecting subtle, low-volume attacks like C2 communication or slow scans.

    Architecture:
        Input → Conv1D(64) → BN → Pool → Conv1D(128) → BN → Pool →
        SelfAttention(128) → BN → Conv1D(256) → BN →
        GlobalAvgPool → Dense(128) → Dense(64) → Output
    """

    def __init__(self, lr=0.001):
        self.lr = lr
        self.model = None

    def build(self, input_shape, num_classes):
        inputs = layers.Input(shape=input_shape, name="packet_input")

        # Conv block 1
        x = layers.Conv1D(64, 3, activation="relu", padding="same",
                          kernel_regularizer=regularizers.l2(1e-4))(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)

        # Conv block 2
        x = layers.Conv1D(128, 3, activation="relu", padding="same",
                          kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)

        # Self-Attention
        x = SelfAttentionLayer(units=128, name="attention")(x)
        x = layers.BatchNormalization()(x)

        # Conv block 3
        x = layers.Conv1D(256, 3, activation="relu", padding="same",
                          kernel_regularizer=regularizers.l2(1e-4))(x)
        x = layers.BatchNormalization()(x)

        # Dense head
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.3)(x)

        if num_classes == 2:
            outputs = layers.Dense(1, activation="sigmoid")(x)
            loss = "binary_crossentropy"
            metrics = ["accuracy", tf.keras.metrics.AUC(name="auc")]
        else:
            outputs = layers.Dense(num_classes, activation="softmax")(x)
            loss = "sparse_categorical_crossentropy"
            metrics = ["accuracy"]

        self.model = models.Model(inputs, outputs, name="AttentionCNN")
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
            loss=loss, metrics=metrics,
        )
        return self.model

    def summary(self):
        if self.model:
            self.model.summary()
