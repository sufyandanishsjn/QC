'''
# models.py
import pennylane as qml
from pennylane import numpy as np
from pennylane.templates import RandomLayers
import tensorflow as tf
from tensorflow import keras
import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
import math
from configs import Q1_SIZE_FILTER, Q1_LAYERS_FILTER, Q1_STRIDE_FILTER, Q1_PADDING

# q1: Quanvolutional Layer
class Quanvolutional_Layer:
    def __init__(self):
        self.size_filter = Q1_SIZE_FILTER
        self.layers_filter = Q1_LAYERS_FILTER
        self.stride_filter = Q1_STRIDE_FILTER
        self.padding = Q1_PADDING
        self.dev = qml.device("default.qubit", wires=self.size_filter * self.size_filter)
        self.rand_params = np.random.uniform(high=2 * np.pi, size=(self.layers_filter, self.size_filter * self.size_filter))
        print("q1 (Quanvolutional Layer) initialized.")

    def creator(self, phi):
        @qml.qnode(self.dev)
        def circuit(phi):
            op_list = []
            for j in range(self.size_filter * self.size_filter):
                qml.RY(np.pi * phi[j], wires=j)
            for k in self.rand_params:
                tmp = np.expand_dims(k, axis=0)
                RandomLayers(tmp, wires=list(range(self.size_filter * self.size_filter)))
            for j in range(self.size_filter * self.size_filter):
                op_list.append(qml.expval(qml.PauliZ(j)))
            return op_list
        op_list = circuit(phi)
        op_list = np.array(op_list)
        return list(np.reshape(op_list, (self.layers_filter, self.size_filter * self.size_filter)))

    def call(self, images):
        calc = math.floor((images.shape[1] + 2 * self.padding - self.size_filter) / self.stride_filter) + 1
        if calc < 1:
            return -1
        out_shape = (calc, calc, self.layers_filter * (self.size_filter * self.size_filter))
        collection = []
        for idx, image in enumerate(images):
            out = np.zeros(out_shape)
            print(f"q1 processing image {idx + 1}/{len(images)}", end=' ')  # Inline progress
            for j in range(0, image.shape[0], self.stride_filter):
                for k in range(0, image.shape[1], self.stride_filter):
                    if j + self.size_filter > image.shape[0] or k + self.size_filter > image.shape[1]:
                        continue
                    phi = []
                    for l in range(j, j + self.size_filter):
                        for m in range(k, k + self.size_filter):
                            phi.append(image[l, m, 0])
                    q_results = self.creator(phi)
                    ctr = 0
                    for x in q_results:
                        for y in x:
                            out[j // self.stride_filter, k // self.stride_filter, ctr] = y
                            ctr += 1
            collection.append(out)
        print()  # New line after progress
        return np.array(collection, dtype=np.float32)
'''

'''
# q2: Quantum Layer
class QuantumLayerQ2(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_map = ZZFeatureMap(2)
        self.ansatz = RealAmplitudes(2, reps=1)
        qc = QuantumCircuit(2)
        qc.compose(self.feature_map, inplace=True)
        qc.compose(self.ansatz, inplace=True)
        self.qnn = EstimatorQNN(
            circuit=qc,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            input_gradients=True,
        )
        self.torch_qnn = TorchConnector(self.qnn)

    def forward(self, x):
        return self.torch_qnn(x)
'''

# Full Hybrid Model: q1 -> MobileViT -> q2 -> Output
'''
class HybridModel(nn.Module):
    def __init__(self, mobilevit_model):
        super().__init__()
        self.mobilevit = mobilevit_model  # MobileViT model
        self.q2 = QuantumLayerQ2()
        self.fc = nn.Linear(1, 2)  # Adjust based on q2 output shape

    def forward(self, x):
        # Convert PyTorch tensor to NumPy (detach and move to CPU for Keras compatibility)
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        # Force MobileViT to run on CPU to avoid GPU/CuDNN issues
        with tf.device('/CPU:0'):
            x = self.mobilevit(x_np)
        # Convert TensorFlow tensor to PyTorch tensor properly (avoid scalar issues)
        x = torch.from_numpy(x.numpy()).float().to(self.fc.weight.device)
        # Reshape for q2: Select first 2 features to match q2 input [batch, 2]
        x = x[:, :2]  # [batch, 64] -> [batch, 2]
        # Continue with q2 (no unsqueeze needed, as x is already [batch, 2])
        x = self.q2(x)
        x = self.fc(x)
        return x
'''
#models.py
import pennylane as qml
from pennylane import numpy as np
from pennylane.templates import RandomLayers
import tensorflow as tf
from tensorflow import keras
import torch
import torch.nn as nn
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector
import math
from configs import Q1_SIZE_FILTER, Q1_LAYERS_FILTER, Q1_STRIDE_FILTER, Q1_PADDING

# q1: Quanvolutional Layer
class Quanvolutional_Layer:
    def __init__(self):
        self.size_filter = Q1_SIZE_FILTER
        self.layers_filter = Q1_LAYERS_FILTER
        self.stride_filter = Q1_STRIDE_FILTER
        self.padding = Q1_PADDING
        self.channels = 3  # For RGB
        self.n_wires = self.size_filter * self.size_filter * self.channels  # 12 for 2x2 filter
        self.dev = qml.device("default.qubit", wires=self.n_wires)
        self.rand_params = np.random.uniform(high=2 * np.pi, size=(self.layers_filter, self.n_wires))
        print("q1 (Quanvolutional Layer) initialized for RGB.")

    def creator(self, phi):
        @qml.qnode(self.dev)
        def circuit(phi):
            op_list = []
            for j in range(self.n_wires):
                qml.RY(np.pi * phi[j], wires=j)
            for k in self.rand_params:
                tmp = np.expand_dims(k, axis=0)
                RandomLayers(tmp, wires=list(range(self.n_wires)))
            for j in range(self.n_wires):
                op_list.append(qml.expval(qml.PauliZ(j)))
            return op_list
        op_list = circuit(phi)
        op_list = np.array(op_list)
        return list(np.reshape(op_list, (self.layers_filter, self.n_wires)))

    def call(self, images):
        calc = math.floor((images.shape[1] + 2 * self.padding - self.size_filter) / self.stride_filter) + 1
        if calc < 1:
            return -1
        out_shape = (calc, calc, self.layers_filter * self.n_wires)
        collection = []
        for idx, image in enumerate(images):
            out = np.zeros(out_shape)
            print(f"q1 processing image {idx + 1}/{len(images)}", end=' ')
            for j in range(0, image.shape[0], self.stride_filter):
                for k in range(0, image.shape[1], self.stride_filter):
                    if j + self.size_filter > image.shape[0] or k + self.size_filter > image.shape[1]:
                        continue
                    phi = []
                    for l in range(j, j + self.size_filter):
                        for m in range(k, k + self.size_filter):
                            for c in range(self.channels):
                                phi.append(image[l, m, c])
                    q_results = self.creator(phi)
                    ctr = 0
                    for x in q_results:
                        for y in x:
                            out[j // self.stride_filter, k // self.stride_filter, ctr] = y
                            ctr += 1
            collection.append(out)
        print()
        return np.array(collection, dtype=np.float32)

# MobileViT (Middle Module)
def create_mobilevit(input_shape):
    """
    Simplified MobileViT-like model. For production, use keras_cv.models.MobileViT.
    """
    inputs = keras.Input(shape=input_shape)
    x = keras.layers.Conv2D(32, (3, 3), activation='relu')(inputs)
    x = keras.layers.Reshape((-1, 32))(x)  # Flatten spatially for transformer
    x = keras.layers.MultiHeadAttention(num_heads=4, key_dim=32)(x, x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(64, activation='relu')(x)
    model = keras.Model(inputs, x)
    return model

# q2: Quantum Layer
class QuantumLayerQ2(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_map = ZZFeatureMap(12)  # For 12 qubits
        self.ansatz = RealAmplitudes(12, reps=1)  # For 12 qubits
        qc = QuantumCircuit(12)  # FIXED: Changed from 2 to 12 qubits
        qc.compose(self.feature_map, inplace=True)
        qc.compose(self.ansatz, inplace=True)
        self.qnn = EstimatorQNN(
            circuit=qc,
            input_params=self.feature_map.parameters,
            weight_params=self.ansatz.parameters,
            input_gradients=True,
        )
        self.torch_qnn = TorchConnector(self.qnn)

    def forward(self, x):
        return self.torch_qnn(x)

# Full Hybrid Model: q1 -> MobileViT -> q2 -> Output
class HybridModel(nn.Module):
    def __init__(self, mobilevit_model):
        super().__init__()
        self.mobilevit = mobilevit_model  # MobileViT model
        self.q2 = QuantumLayerQ2()
        self.fc = nn.Linear(1, 2)  # Adjust based on q2 output shape

    def forward(self, x):
        # Convert PyTorch tensor to NumPy (detach and move to CPU for Keras compatibility)
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        # Force MobileViT to run on CPU to avoid GPU/CuDNN issues
        with tf.device('/CPU:0'):
            x = self.mobilevit(x_np)
        # Convert TensorFlow tensor to PyTorch tensor properly (avoid scalar issues)
        x = torch.from_numpy(x.numpy()).float().to(self.fc.weight.device)
        # Reshape for q2: Select first 12 features to match q2 input [batch, 12]
        x = x[:, :12]  # [batch, 64] -> [batch, 12]
        # Continue with q2 (no unsqueeze needed, as x is already [batch, 12])
        x = self.q2(x)
        x = self.fc(x)
        return x
