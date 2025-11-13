# To change the model used simply change the variable "model_choice" manually, the options are specified.
# script for inference
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image


MODEL_PATH = '0502-675508537-SCALCO.ZZZ'
CLASSES = ['Circle', 'Square', 'Octagon', 'Heptagon', 'Nonagon', 'Star', 'Hexagon', 'Pentagon', 'Triangle']
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}
IMG_SIZE = 200



class SimpleCNN(nn.Module):
    def __init__(self, num_classes=9):

        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, stride=1, padding=2),  # 0
            nn.ReLU(),  # 1
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (16, 100, 100)                   # 2
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, stride=1, padding=2),  # 3
            nn.ReLU(),  # 4
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (32, 50, 50)                    # 5
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),  # 6
            nn.ReLU(),  # 7
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 25, 25)                   # 8
            nn.MaxPool2d(kernel_size=5, stride=5)  # -> (64, 5, 5)                     # 9 (TARGET LAYER)
        )
        self.flattened_size = 64 * 5 * 5  # = 1600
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


class DeeperCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(DeeperCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),  # 0
            nn.ReLU(),  # 1
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (16, 100, 100)            # 2
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),  # 3
            nn.ReLU(),  # 4
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (32, 50, 50)             # 5
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),  # 6
            nn.ReLU(),  # 7
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 25, 25)             # 8
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),  # 9
            nn.ReLU(),  # 10
            nn.MaxPool2d(kernel_size=2, stride=2)  # -> (128, 12, 12)            # 11 (TARGET LAYER)
        )

        self.flattened_size = 128 * 12 * 12  # = 18432
        self.fc_layers = nn.Sequential(
            nn.Linear(self.flattened_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(-1, self.flattened_size)
        x = self.fc_layers(x)
        return x



class WiderCNN(nn.Module):
    def __init__(self, num_classes=9):
        super(WiderCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=7, stride=2, padding=3),  # 0
            nn.ReLU(),  # 1
            nn.MaxPool2d(kernel_size=2, stride=2),  # -> (64, 50, 50)                      # 2
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=5, padding=2),  # 3
            nn.ReLU(),  # 4
            nn.MaxPool2d(kernel_size=2, stride=2)  # -> (128, 25, 25)                      # 5 (TARGET LAYER)
        )

        self.flattened_size = 128 * 25 * 25  # = 80000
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



class LightCNN_GlobalAvgPool(nn.Module):
    def __init__(self, num_classes=9):
        super(LightCNN_GlobalAvgPool, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(2, 2)  # (TARGET LAYER)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = self.pool3(F.relu(self.conv3(x)))
        x = self.pool4(F.relu(self.conv4(x)))  # Final conv block output
        x = self.global_avg_pool(x)
        x = x.view(-1, 128)
        x = self.fc(x)
        return x




class LightCNN_BN(nn.Module):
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
        self.pool4 = nn.MaxPool2d(2, 2)  # -> (128, 12, 12) (TARGET LAYER)
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x):
        # Note the (Conv -> BatchNorm -> ReLU -> Pool) pattern
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))  # Final conv block output
        x = self.global_avg_pool(x)
        x = x.view(-1, 128)
        x = self.fc(x)
        return x





def run_inference():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- CHOOSE YOUR MODEL ---
    # THIS MUST MATCH THE CHOICE MADE IN THE 0501 SCRIPT
    model_choice = "SimpleCNN"  # Options: "SimpleCNN", "DeeperCNN", "WiderCNN", "LightCNN_GlobalAvgPool", "LightCNN_BN"


    try:
        if model_choice == "SimpleCNN":
            model = SimpleCNN(num_classes=len(CLASSES)).to(device)
        elif model_choice == "DeeperCNN":
            model = DeeperCNN(num_classes=len(CLASSES)).to(device)
        elif model_choice == "WiderCNN":
            model = WiderCNN(num_classes=len(CLASSES)).to(device)
        elif model_choice == "LightCNN_GlobalAvgPool":
            model = LightCNN_GlobalAvgPool(num_classes=len(CLASSES)).to(device)
        elif model_choice == "LightCNN_BN":
            model = LightCNN_BN(num_classes=len(CLASSES)).to(device)
        else:
            print(f"Error: Unknown model_choice '{model_choice}'. Aborting.")
            return
    except Exception as e:
        print(f"Error instantiating model: {e}")
        return



    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()

    except Exception as e:
        print(f"Error loading model weights. Did you train with a different model? Error: {e}")
        return



    try:
        model_size_bytes = os.path.getsize(MODEL_PATH)
        model_size_mb = model_size_bytes / (1024 * 1024)
        print(f"Model size: {model_size_mb:.2f} MB")
    except Exception as e:
        print(f"Error calculating model size: {e}")


    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])


    image_files = []

    for ext in ('*.png', '*.jpg', '*.jpeg'):
        image_files.extend(glob.glob(ext))

    if not image_files:
        print("Error: No image files (.png, .jpg, .jpeg) found in the current directory.")
        return

    with torch.no_grad():  # Disable gradients for speed
        for img_path in image_files:
            try:
                basename = os.path.basename(img_path)

                img_pil = Image.open(img_path)
                img_tensor = transform(img_pil).unsqueeze(0).to(device)


                output = model(img_tensor)
                _, predicted_idx = torch.max(output, 1)
                predicted_class = IDX_TO_CLASS[predicted_idx.item()]


                print(f"{basename}: {predicted_class}")

            except Exception as e:
                print(f"Error processing {img_path}: {e}")


if __name__ == '__main__':
    run_inference()