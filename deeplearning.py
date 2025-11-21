# mnist_all_three.py

# ======================
# Import Libraries
# ======================
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms

import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.utils import to_categorical

# ======================
# PyTorch Implementation
# ======================
def pytorch_mnist():
    print("\n--- PyTorch MNIST ---")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Dataset
    train_dataset = datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor(), download=True)
    test_dataset = datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Model
    class Net(nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            self.fc1 = nn.Linear(28*28, 128)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(128, 10)

        def forward(self, x):
            x = x.view(-1, 28*28)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.fc2(x)
            return x

    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train
    for epoch in range(3):
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Epoch {epoch+1}, Loss: {loss.item():.4f}')

    # Test
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f'PyTorch Test Accuracy: {100 * correct / total:.2f}%')

# ======================
# Keras Implementation
# ======================
def keras_mnist():
    print("\n--- Keras MNIST ---")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Normalize and convert to float32
    x_train, x_test = x_train / 255.0, x_test / 255.0
    x_train = x_train.astype('float32')
    x_test = x_test.astype('float32')
    
    # One-hot labels
    y_train, y_test = to_categorical(y_train, 10), to_categorical(y_test, 10)

    model = Sequential([
        Flatten(input_shape=(28,28)),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=3, batch_size=64, verbose=1)
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'Keras Test Accuracy: {acc*100:.2f}%')

# ======================
# TensorFlow Low-Level Implementation
# ======================
def tensorflow_mnist():
    print("\n--- TensorFlow MNIST (Low-Level) ---")
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    
    # Normalize
    x_train, x_test = x_train / 255.0, x_test / 255.0
    
    # Convert to float32 for TensorFlow low-level
    x_train = tf.convert_to_tensor(x_train, dtype=tf.float32)
    x_test = tf.convert_to_tensor(x_test, dtype=tf.float32)
    
    # Convert labels to one-hot
    y_train = tf.one_hot(y_train, 10)
    y_test = tf.one_hot(y_test, 10)

    W1 = tf.Variable(tf.random.normal([784,128]))
    b1 = tf.Variable(tf.zeros([128]))
    W2 = tf.Variable(tf.random.normal([128,10]))
    b2 = tf.Variable(tf.zeros([10]))

    def model(x):
        x = tf.reshape(x, [-1,784])
        h = tf.nn.relu(tf.matmul(x, W1) + b1)
        out = tf.matmul(h, W2) + b2
        return out

    optimizer = tf.keras.optimizers.Adam(0.001)
    loss_fn = tf.keras.losses.CategoricalCrossentropy(from_logits=True)

    # Training loop
    for epoch in range(3):
        with tf.GradientTape() as tape:
            logits = model(x_train)
            loss = loss_fn(y_train, logits)
        grads = tape.gradient(loss, [W1, b1, W2, b2])
        optimizer.apply_gradients(zip(grads, [W1, b1, W2, b2]))
        print(f'Epoch {epoch+1}, Loss: {loss.numpy():.4f}')

    logits = model(x_test)
    preds = tf.argmax(logits, axis=1)
    labels = tf.argmax(y_test, axis=1)
    accuracy = tf.reduce_mean(tf.cast(tf.equal(preds, labels), tf.float32))
    print(f'TensorFlow Test Accuracy: {accuracy.numpy()*100:.2f}%')

# ======================
# Run All Three
# ======================
if __name__ == "__main__":
    pytorch_mnist()
    keras_mnist()
    tensorflow_mnist()
