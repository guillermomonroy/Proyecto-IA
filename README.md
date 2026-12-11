import numpy as np

# -------------------
# Datos XOR
# -------------------
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])

y = np.array([[0],
              [1],
              [1],
              [0]])

# -------------------
# Inicialización
# -------------------
np.random.seed(42)

w1 = np.random.randn(2, 4)
w2 = np.random.randn(4, 1)

lr = 0.1
epochs = 10000

# -------------------
# Activación
# -------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_der(x):
    return x * (1 - x)

# -------------------
# Entrenamiento
# -------------------
for i in range(epochs):

    # Forward
    l1 = sigmoid(np.dot(X, w1))
    l2 = sigmoid(np.dot(l1, w2))

    # Error
    l2_error = y - l2

    # Backprop
    l2_delta = l2_error * sigmoid_der(l2)
    l1_error = l2_delta.dot(w2.T)
    l1_delta = l1_error * sigmoid_der(l1)

    # Ajuste de pesos
    w2 += l1.T.dot(l2_delta) * lr
    w1 += X.T.dot(l1_delta) * lr

    if i % 1000 == 0:
        loss = np.mean(np.abs(l2_error))
        print(f"Epoch {i}, Loss: {loss}")

# -------------------
# Predicción
# -------------------
test = np.array([1, 0])

l1 = sigmoid(np.dot(test, w1))
l2 = sigmoid(np.dot(l1, w2))

print("\nPredicción para [1,0]:", l2[0])
