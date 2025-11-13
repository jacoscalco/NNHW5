
import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import math


import numpy as np
import cv2
import matplotlib.pyplot as plt


try:
    from torchviz import make_dot

    TORCHVIZ_AVAILABLE = True
except ImportError:
    print("Warning: 'torchviz' library not found. Skipping model architecture graph generation.")
    print("To install, run: pip install torchviz")
    TORCHVIZ_AVAILABLE = False



MODEL_PATH = '0502-675508537-SCALCO.ZZZ'
CLASSES = ['Circle', 'Square', 'Octagon', 'Heptagon', 'Nonagon', 'Star', 'Hexagon', 'Pentagon', 'Triangle']
IDX_TO_CLASS = {i: cls_name for i, cls_name in enumerate(CLASSES)}
IMG_SIZE = 200



# MASTER CONTROL SWITCH
# Set to "yes" to generate all visualization images (heatmaps, graphs, etc.)
# Set to "no" (or anything else) to only print fast predictions to the console.


GENERATE_VISUALIZATIONS = "yes"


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



# Visualization Logic (Only used if GENERATE_VISUALIZATIONS == "yes")

# --- Function 1: Grad-CAM (the "blobby" one) ---

def get_target_layer_grad_cam(model, model_choice):
    """Helper function to get the last conv/pool layer for Grad-CAM."""
    try:
        if model_choice == "SimpleCNN":
            return model.conv_layers[9]  # Last MaxPool
        elif model_choice == "DeeperCNN":
            return model.conv_layers[11]  # Last MaxPool
        elif model_choice == "WiderCNN":
            return model.conv_layers[5]  # Last MaxPool
        elif model_choice == "LightCNN_GlobalAvgPool":
            return model.pool4
        elif model_choice == "LightCNN_BN":
            return model.pool4
    except Exception as e:
        print(f"Error getting target layer for {model_choice}: {e}")
        return None


def generate_grad_cam(model, model_choice, input_tensor, original_image, output_path, target_category=None):
    """
    Generates and saves a Grad-CAM heatmap.
    """
    target_layer = get_target_layer_grad_cam(model, model_choice)
    if target_layer is None:
        print("Could not find target layer. Skipping heatmap.")
        return

    h_x = None;
    h_g = None

    def hook_forward(module, input, output):
        nonlocal h_x;
        h_x = output

    def hook_backward(module, grad_in, grad_out):
        nonlocal h_g;
        h_g = grad_out[0]

    forward_handle = target_layer.register_forward_hook(hook_forward)
    backward_handle = target_layer.register_backward_hook(hook_backward)

    output = model(input_tensor)
    if target_category is None: target_category = torch.argmax(output, 1).item()
    predicted_class = IDX_TO_CLASS[target_category]

    print(f"  [Grad-CAM] {os.path.basename(output_path).replace('heatmap_', '')}: {predicted_class}")

    score = output[0, target_category]
    model.zero_grad();
    score.backward()

    if h_g is None:
        print("Error: Gradients not captured.");
        forward_handle.remove();
        backward_handle.remove();
        return

    pooled_gradients = torch.mean(h_g, dim=[0, 2, 3])
    for i in range(h_x.shape[1]): h_x[:, i, :, :] *= pooled_gradients[i]
    heatmap = torch.sum(h_x, dim=1).squeeze();
    heatmap = F.relu(heatmap)
    if torch.max(heatmap) > 0: heatmap /= torch.max(heatmap)
    heatmap = heatmap.detach().cpu().numpy()

    forward_handle.remove();
    backward_handle.remove()

    try:
        img_np = np.array(original_image)
        heatmap_resized = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
        heatmap_8bit = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET)
        if img_np.ndim == 2:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        else:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        superimposed_img = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)
        superimposed_img_rgb = cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB)
        plt.imsave(output_path, superimposed_img_rgb)
    except Exception as e:
        print(f"Error saving heatmap: {e}")


# --- Function 2: Saliency Map (Pixel-Level) ---

def generate_saliency_map(model, input_tensor, original_image, output_path, target_category=None):
    """
    Generates a Saliency Map, showing pixel-level importance.
    """
    # We need gradients on the *input*
    input_tensor.requires_grad = True

    output = model(input_tensor)
    if target_category is None: target_category = torch.argmax(output, 1).item()
    predicted_class = IDX_TO_CLASS[target_category]

    print(f"  [Saliency] {os.path.basename(output_path).replace('saliency_', '')}: {predicted_class}")

    score = output[0, target_category]
    model.zero_grad();
    score.backward()

    saliency, _ = torch.max(input_tensor.grad.data.abs(), dim=1)
    saliency = saliency.squeeze().cpu().numpy()

    if np.max(saliency) > 0:
        saliency = (saliency - np.min(saliency)) / (np.max(saliency) - np.min(saliency))

    plt.imsave(output_path, saliency, cmap='hot')


# --- Function 3: Feature Maps (What the model learns) ---

def get_first_conv_layer(model, model_choice):
    """Helper to get the *first* conv layer for feature map visualization."""
    try:
        if model_choice in ("SimpleCNN", "DeeperCNN", "WiderCNN"):
            return model.conv_layers[0]  # First layer of Sequential
        elif model_choice in ("LightCNN_GlobalAvgPool", "LightCNN_BN"):
            return model.conv1
    except Exception as e:
        print(f"Error getting first conv layer for {model_choice}: {e}")
        return None


def visualize_feature_maps(model, model_choice, input_tensor, original_image, output_path):
    """
    Visualizes the feature maps (activations) from the first conv layer.
    """
    target_layer = get_first_conv_layer(model, model_choice)
    if target_layer is None:
        print("Could not find target layer. Skipping feature maps.");
        return

    activations = None

    def hook_forward(module, input, output):
        nonlocal activations
        activations = output

    handle = target_layer.register_forward_hook(hook_forward)

    output = model(input_tensor)
    handle.remove()

    target_category = torch.argmax(output, 1).item()
    predicted_class = IDX_TO_CLASS[target_category]
    print(f"  [Features] {os.path.basename(output_path).replace('features_', '')}: {predicted_class}")

    if activations is None:
        print("Error: Activations not captured.");
        return

    maps = activations.squeeze().detach().cpu().numpy()
    num_maps = maps.shape[0]

    cols = math.ceil(math.sqrt(num_maps))
    rows = math.ceil(num_maps / cols)

    fig = plt.figure(figsize=(cols * 2, rows * 2))
    for i in range(num_maps):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(maps[i], cmap='viridis')
        ax.set_title(f"Filter {i + 1}")
        ax.axis('off')

    fig.suptitle(f"First Layer Feature Maps (Prediction: {predicted_class})", fontsize=16)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)  #


# MAIN
def run_inference():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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
        print(f"Model '{model_choice}' loaded from {MODEL_PATH}")


        file_size_bytes = os.path.getsize(MODEL_PATH)
        file_size_mb = file_size_bytes / (1024 * 1024)
        print(f"Model file size: {file_size_mb:.2f} MB")
        if file_size_mb > 50:
            print("WARNING: Model size exceeds 50MB assignment limit!")


    except Exception as e:
        print(f"Error loading model weights. Did you train with a different model? Error: {e}")
        return


    if GENERATE_VISUALIZATIONS == "yes":
        print("\n-----------------------")
        print("Generating model architecture graph...")
        if TORCHVIZ_AVAILABLE:
            try:
                # Create a dummy input tensor with the correct size
                dummy_input = torch.randn(1, 1, IMG_SIZE, IMG_SIZE).to(device)

                # Pass the dummy input through the model to trace it
                model_output = model(dummy_input)

                # Generate the graph
                graph = make_dot(model_output, params=dict(list(model.named_parameters())))

                # Save the graph as a PNG file
                graph_filename = f"{model_choice}-architecture_graph"
                graph.render(graph_filename, format="png")
                print(f"Model architecture graph saved to '{graph_filename}.png'")

            except Exception as e:
                print(f"Could not generate model architecture graph: {e}")
                print("Please ensure 'graphviz' is installed and in your system PATH.")
        else:
            print("Skipping graph generation ('torchviz' not found).")
        print("-----------------------\n")


    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    # Find images in the current directory
    image_files = []
    for ext in ('*.png', '*.jpg', '*.jpeg'):
        image_files.extend(glob.glob(ext))

    if not image_files:
        print("No image files (.png, .jpg, .jpeg) found in the current directory.")
        return

    print(f"Found {len(image_files)} images to classify...")

    # --- Main Loop ---
    if GENERATE_VISUALIZATIONS == "yes":
        # --- FULL VISUALIZATION MODE ---
        print("Running in FULL VISUALIZATION mode.")

        # Create output directories
        folder_heatmap = f"{model_choice}_heatmap_overlay"
        folder_saliency = f"{model_choice}_saliency_map"
        folder_features = f"{model_choice}_feature_maps_conv1"

        os.makedirs(folder_heatmap, exist_ok=True)
        os.makedirs(folder_saliency, exist_ok=True)
        os.makedirs(folder_features, exist_ok=True)

        print(f"Saving visualizations to:")
        print(f"- ./{folder_heatmap}/")
        print(f"- ./{folder_saliency}/")
        print(f"- ./{folder_features}/")

        # Process each image for all 3 visualizations
        for img_path in image_files:
            try:
                basename = os.path.basename(img_path)
                # Skip the generated graph image
                if "architecture_graph" in basename:
                    continue

                print(f"\n--- Processing {basename} ---")
                img_pil = Image.open(img_path)

                # --- 1. Generate Grad-CAM ---
                img_tensor_cam = transform(img_pil).unsqueeze(0).to(device)
                path_heatmap = os.path.join(folder_heatmap, f"heatmap_{basename}")
                generate_grad_cam(model, model_choice, img_tensor_cam, img_pil, path_heatmap)

                # --- 2. Generate Saliency Map ---
                img_tensor_saliency = transform(img_pil).unsqueeze(0).to(device)
                path_saliency = os.path.join(folder_saliency, f"saliency_{basename}")
                generate_saliency_map(model, img_tensor_saliency, img_pil, path_saliency)

                # --- 3. Generate Feature Maps ---
                img_tensor_features = transform(img_pil).unsqueeze(0).to(device)
                path_features = os.path.join(folder_features, f"features_{basename}")
                visualize_feature_maps(model, model_choice, img_tensor_features, img_pil, path_features)

            except Exception as e:
                print(f"Error processing {img_path}: {e}")

    else:

        print("Running in FAST PREDICTION mode. No images will be saved.")
        with torch.no_grad():
            for img_path in image_files:
                try:
                    basename = os.path.basename(img_path)

                    if "architecture_graph" in basename:
                        continue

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