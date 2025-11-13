# HW5 NN
# script for data preparation, model training, and saving.
# 4 different CNN models to choose from, each model has architecture explained and pros and cons.
# To change the model used simply change the variable "model_choice" manually, the options are specified.

import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import time


DATA_DIR = './geometry_dataset/output'
MODEL_SAVE_PATH = '0502-675508537-SCALCO.ZZZ'
ID_LASTNAME = '0501-675508537-SCALCO'


CLASSES = ['Circle', 'Square', 'Octagon', 'Heptagon', 'Nonagon', 'Star',  'Hexagon', 'Pentagon', 'Triangle']

CLASS_TO_IDX = {cls_name: i for i, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}

IMG_SIZE = 200
TRAIN_SPLIT = 8000
TEST_SPLIT = 2000

LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUM_EPOCHS = 20


# (A)

def create_datasets(data_dir, train_file='training.file', test_file='testing.file'):
    """
    Reads image files, splits them, and saves them as serialized torch files.

    """
    print("Creating new dataset")

    training_data = []
    testing_data = []

    # Grayscale is ok for shapes and saves memory/computation
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor(),
        #transforms.Normalize((0.5,), (0.5,))
    ])

    print("Scanning all files in data directory...")

    all_files = sorted(glob.glob(os.path.join(data_dir, '*.png')))

    if not all_files:
        print(f"Error: No .png files found in {data_dir}. Please check your DATA_DIR path.")
        return [], []

    print(f"Found {len(all_files)} total images. Sorting by class...")


    class_files_map = {class_name: [] for class_name in CLASSES}


    for f_path in all_files:
        filename = os.path.basename(f_path)
        for class_name in CLASSES:
            if filename.startswith(class_name + '_'):
                class_files_map[class_name].append(f_path)
                break

    for class_name in CLASSES:
        print(f"Processing class: {class_name}")
        class_idx = CLASS_TO_IDX[class_name]


        image_files = class_files_map[class_name]

        if len(image_files) != 10000:
            print(f"Warning: Expected 10,000 images for {class_name}, found {len(image_files)}")

        train_files = image_files[:TRAIN_SPLIT]
        test_files = image_files[TRAIN_SPLIT:]


        for img_path in train_files:
            try:
                img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE))
                img_tensor = transform(img)
                training_data.append((img_tensor, class_idx))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

        # Process and append test images
        for img_path in test_files:
            try:
                img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE))
                img_tensor = transform(img)
                testing_data.append((img_tensor, class_idx))
            except Exception as e:
                print(f"Error loading {img_path}: {e}")

    print(f"Total training images: {len(training_data)}")
    print(f"Total testing images: {len(testing_data)}")

    print(f"Saving to {train_file} and {test_file}...")
    torch.save(training_data, train_file)
    torch.save(testing_data, test_file)

    print("Dataset creation complete.")
    return training_data, testing_data


class GeometryDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# (B)


# MODEL 1: Balanced CNN ("Baseline" Model)
class SimpleCNN(nn.Module):
    """
    This is a balanced, standard CNN architecture.
    It has 3 Conv/Pool blocks to progressively reduce spatial dimensions and increase feature depth (channels).

    Architecture:
    - Conv (16 filters) -> Pool -> (16, 100, 100)
    - Conv (32 filters) -> Pool -> (32, 50, 50)
    - Conv (64 filters) -> Pool -> (64, 25, 25)

    - Pool (5x5) -> (64, 5, 5)
    - Flatten -> 64 * 5 * 5 = 1600 parameters

    - FC (1600 -> 128)
    - FC (128 -> 9)

    """
    def __init__(self, num_classes=9):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (16, 100, 100)

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (32, 50, 50)

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 25, 25)

            nn.MaxPool2d(kernel_size=5, stride=5)   # -> (64, 5, 5)
        )


        self.flattened_size = 64 * 5 * 5 # = 1600

        self.fc_layers = nn.Sequential(
            nn.Linear(self.flattened_size, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, self.flattened_size)
        x = self.fc_layers(x)
        return x

# MODEL 2: Deeper CNN

class DeeperCNN(nn.Module):
    """
    This model philosophy is "deep and narrow".
    It uses more layers (4 Conv/Pool blocks) but keeps the filters and FC layers relatively small.

    Architecture:
    - Conv (16 filters) -> Pool -> (16, 100, 100)
    - Conv (32 filters) -> Pool -> (32, 50, 50)
    - Conv (64 filters) -> Pool -> (64, 25, 25)
    - Conv (128 filters) -> Pool -> (128, 12, 12)

    - Flatten -> 128 * 12 * 12 = 18432

    - FC (18432 -> 256)
    - FC (256 -> 9)
    """
    def __init__(self, num_classes=9):
        super(DeeperCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (16, 100, 100)

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (32, 50, 50)

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (64, 25, 25)

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # -> (128, 12, 12)
        )

        self.flattened_size = 128 * 12 * 12 # = 18432

        self.fc_layers = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )


    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, self.flattened_size) # Flatten
        x = self.fc_layers(x)
        return x

# MODEL 3: Wider CNN

class WiderCNN(nn.Module):
    """
    This model philosophy is "wide and shallow".
    It uses only 2 Conv/Pool blocks but with many more filters and larger kernel sizes to "see" more at each step.

    Architecture:
    - Conv (64 filters, 7x7 kernel) -> Pool -> (64, 50, 50)
    - Conv (128 filters, 5x5 kernel) -> Pool -> (128, 25, 25)
    - Flatten -> 128 * 25 * 25 = 80,000
    - FC (80000 -> 512)
    - FC (512 -> 9)

    """
    def __init__(self, num_classes=9):
        super(WiderCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3), # -> (64, 100, 100)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), # -> (64, 50, 50)

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, padding=2), # -> (128, 50, 50)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2) # -> (128, 25, 25)
        )

        self.flattened_size = 128 * 25 * 25 # = 80000

        self.fc_layers = nn.Sequential(
            nn.Linear(self.flattened_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, self.flattened_size)
        x = self.fc_layers(x)
        return x


# MODEL 4: Lightweight CNN (Global Average Pooling)

class LightCNN_GlobalAvgPool(nn.Module):
    """
    This is a lightweight architecture that avoids large FC layers by using Global Average Pooling (GAP).

    Architecture:
    - It uses several Conv/Pool blocks like the other models.
    - Conv (16) -> Pool -> (16, 100, 100)
    - Conv (32) -> Pool -> (32, 50, 50)
    - Conv (64) -> Pool -> (64, 25, 25)
    - Conv (128) -> Pool -> (128, 12, 12)

    - GlobalAveragePooling: This layer takes the 128 feature maps (each 12x12) and calculates the average of each map, resulting in a single vector of size 128.

    - NO FLATTEN NEEDED.

    - FC (128 -> 9)

    """
    def __init__(self, num_classes=9):
        super(LightCNN_GlobalAvgPool, self).__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2) # -> (16, 200, 200)
        self.pool1 = nn.MaxPool2d(2, 2) # -> (16, 100, 100)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2) # -> (32, 100, 100)
        self.pool2 = nn.MaxPool2d(2, 2) # -> (32, 50, 50)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # -> (64, 50, 50)
        self.pool3 = nn.MaxPool2d(2, 2) # -> (64, 25, 25)

        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1) # -> (128, 25, 25)
        self.pool4 = nn.MaxPool2d(2, 2) # -> (128, 12, 12)

        # Global Average Pooling layer
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Final classifier
        self.fc = nn.Linear(128, num_classes) # Input is just 128

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))

        x = self.global_avg_pool(x)

        # Flatten from (Batch, 128, 1, 1) to (Batch, 128)
        x = x.view(-1, 128)

        x = self.fc(x)
        return x


# MODEL 5: LightCNN with Batch Norm
class LightCNN_BN(nn.Module):
    """
    This is the better version of Model 4.
    It adds nn.BatchNorm2d after each convolution to stabilize the activations and prevent the "dying ReLU" problem.
    """

    def __init__(self, num_classes=9):
        super(LightCNN_BN, self).__init__()


        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(2, 2)  # -> (16, 100, 100)


        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(2, 2)  # -> (32, 50, 50)


        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(2, 2)  # -> (64, 25, 25)


        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        self.pool4 = nn.MaxPool2d(2, 2)  # -> (128, 12, 12)


        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))


        self.fc = nn.Linear(128, num_classes)  # Input is just 128

    def forward(self, x):

        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))

        x = self.global_avg_pool(x)


        x = x.view(-1, 128)

        x = self.fc(x)
        return x




def plot_history(train_loss, test_loss, train_acc, test_acc, prefix):

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(train_loss, label='Training Loss')
    plt.plot(test_loss, label='Test/Validation Loss')

    plt.title('Epoch vs. Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.legend()
    plt.grid(True)
    plt.savefig(f'{prefix}-loss_plot.png')
    print(f"Saved loss plot to {prefix}-loss_plot.png")

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(train_acc, label='Training Accuracy')
    plt.plot(test_acc, label='Test/Validation Accuracy')

    plt.title('Epoch vs. Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'{prefix}-accuracy_plot.png')

    print(f"Saved accuracy plot to {prefix}-accuracy_plot.png")







# MAIN

def main():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # (A)
    train_file = 'training.file'
    test_file = 'testing.file'

    if os.path.exists(train_file) and os.path.exists(test_file):
        print("Loading existing processed datasets...")
        training_data = torch.load(train_file)
        testing_data = torch.load(test_file)
        print("Datasets loaded.")

    else:

        print("Processed datasets not found.")
        if not os.path.exists(DATA_DIR):
            print(f"Error: Data directory not found at {DATA_DIR}")
            print("Please download the dataset and set the DATA_DIR variable.")
            return
        training_data, testing_data = create_datasets(DATA_DIR, train_file, test_file)

    train_dataset = GeometryDataset(training_data)
    test_dataset = GeometryDataset(testing_data)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print(f"Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    # (B) CHOOSE MODEL

    model_choice = "SimpleCNN"  # Options: "SimpleCNN", "DeeperCNN", "WiderCNN", "LightCNN_GlobalAvgPool", "LightCNN_BN"



    if model_choice == "SimpleCNN":
        model = SimpleCNN(num_classes=len(CLASSES)).to(device)
    elif model_choice == "DeeperCNN":
        model = DeeperCNN(num_classes=len(CLASSES)).to(device)
    elif model_choice == "WiderCNN":
        print("WARNING: You have chosen 'WiderCNN'. This model WILL exceed the 50MB limit.")
        model = WiderCNN(num_classes=len(CLASSES)).to(device)
    elif model_choice == "LightCNN_GlobalAvgPool":
        model = LightCNN_GlobalAvgPool(num_classes=len(CLASSES)).to(device)
    elif model_choice == "LightCNN_BN":
        print("Using Model 5: LightCNN with Batch Norm.")
        model = LightCNN_BN(num_classes=len(CLASSES)).to(device)
    else:
        print(f"Error: Unknown model_choice '{model_choice}'. Defaulting to SimpleCNN.")
        model = SimpleCNN(num_classes=len(CLASSES)).to(device)



    print(f"Training with model: {model_choice}")
    print(model)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")

    # Estimate size: 4 bytes per param. (total_params * 4) / (1024 * 1024) = size in MB
    print(f"Estimated model size: {total_params * 4 / (1024**2):.2f} MB")



    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = {
        'train_loss': [], 'test_loss': [],
        'train_acc': [], 'test_acc': []
    }

    print("Starting training...")
    start_time = time.time()



    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for i, (inputs, labels) in enumerate(train_loader):

            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        model.eval()
        running_loss = 0.0
        correct_test = 0
        total_test = 0

        with torch.no_grad():

            for inputs, labels in test_loader:

                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)

                total_test += labels.size(0)
                correct_test += (predicted == labels).sum().item()

        test_loss = running_loss / len(test_loader)
        test_acc = 100 * correct_test / total_test
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)


        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%")

    end_time = time.time()
    print(f"Training finished in {end_time - start_time:.2f} seconds.")



    # (C)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    plot_history(history['train_loss'], history['test_loss'],
                 history['train_acc'], history['test_acc'],
                 prefix=ID_LASTNAME)

if __name__ == '__main__':
    main()