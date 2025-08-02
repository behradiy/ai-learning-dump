import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# Set up the device (CPU or GPU)
device = torch.device("cpu")


# Path to the folder containing the processed images
photo_folder = "/home/behrad/Desktop/ai_prepration/02_RNN_CNN/MNISTp"  
# Path to the folder with your 28x28 images 

# Load and prepare the data
images = []
labels = []

# Load images (1.jpg to 9.jpg)
for i in range(1, 10):
    filename = f"{i}.jpg"
    image_path = os.path.join(photo_folder, filename)
    
    # Load the image
    img = Image.open(image_path).convert('L')  # Convert to grayscale
    img_array = np.array(img) / 255.0  # Normalize to [0, 1]
    img_array = (img_array - 0.5) / 0.5  # Normalize like MNIST
    
    images.append(img_array)
    labels.append(i - 1)  # Labels from 0 to 8 (for digits 1 to 9)

# Convert to tensors
images = torch.tensor(images, dtype=torch.float32)  # [9, 28, 28]
labels = torch.tensor(labels, dtype=torch.long)     # [9]

# Convert images to sequences (28 rows, each row 28 pixels)
images = images.view(-1, 28, 28)  # [9, 28, 28] → 28 sequences of 28 for each image
print(f"Data shape: {images.shape}")
print(f"Labels: {labels}")

# Create a custom dataset and loader (for the 9 samples)
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]

dataset = CustomDataset(images, labels)
data_loader = torch.utils.data.DataLoader(dataset, batch_size=3, shuffle=True)

# Define the RNN model
class RNNModel(nn.Module):
    def __init__(self, input_size=28, hidden_size=64, num_classes=9):
        super(RNNModel, self).__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x: [batch_size, seq_len=28, input_size=28]
        h0 = torch.zeros(1, x.size(0), self.hidden_size).to(device)  # Initial hidden state
        out, _ = self.rnn(x, h0)  # RNN output
        out = out[:, -1, :]  # Last time step
        out = self.fc(out)  # Prediction
        return out

# Create the model
model = RNNModel().to(device)
print(model)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Train the model
num_epochs = 100  # More epochs since we have little data
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for batch_images, batch_labels in data_loader:
        batch_images, batch_labels = batch_images.to(device), batch_labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(batch_images)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    if (epoch + 1) % 10 == 0:  # Print every 10 epochs
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(data_loader):.4f}")

# Test the model on all data
model.eval()
with torch.no_grad():
    images = images.to(device)
    outputs = model(images)
    _, predicted = torch.max(outputs.data, 1)
    for i in range(len(predicted)):
        actual = labels[i].item() + 1  # Convert to 1-9
        pred = predicted[i].item() + 1  # Convert to 1-9
        print(f"Image {i+1}.jpg - Actual: {actual} - Predicted: {pred}")
        
        # Display the image
        img = images[i].cpu().numpy()
        img = (img * 0.5 + 0.5)  # Reverse normalization
        plt.imshow(img, cmap='gray')
        plt.title(f"Actual: {actual} | Predicted: {pred}")
        plt.axis('off')
        plt.show()