import torch
import torchvision.transforms as T
from PIL import Image
import requests
import matplotlib.pyplot as plt
import numpy as np

# --- Configuration ---
# Choose the model size. 'vitb14' is a good balance of speed and quality.
# Other options: 'vits14', 'vitl14', 'vitg14'
MODEL_NAME = 'dinov3_vitb14' 
# URL of an image to test, or a local file path
IMAGE_PATH = 'D:\Computer Vision\Dino v3\sw.jpg' # Example image
# IMAGE_PATH = 'path/to/your/own/image.jpg' # <-- USE THIS FOR YOUR OWN IMAGE

print("--- Step 1: Setting up the model ---")
# Set device to CPU
device = torch.device("cpu")
print(f"Using device: {device}")

# Load the DINOv3 model from PyTorch Hub
# This will download the model weights the first time you run it
try:
    model = torch.hub.load('facebookresearch/dinov3', MODEL_NAME)
    model.to(device)
    model.eval() # Set the model to evaluation mode
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

print("\n--- Step 2: Preparing the image ---")
# Define the image transformations
transform = T.Compose([
    T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

# Load the image
try:
    if IMAGE_PATH.startswith('http'):
        # Load image from URL
        response = requests.get(IMAGE_PATH, stream=True)
        img = Image.open(response.raw).convert('RGB')
        print(f"Loaded image from URL: {IMAGE_PATH}")
    else:
        # Load image from local file
        img = Image.open(IMAGE_PATH).convert('RGB')
        print(f"Loaded image from local file: {IMAGE_PATH}")
except FileNotFoundError:
    print(f"Error: Image file not found at '{IMAGE_PATH}'")
    print("Please update the IMAGE_PATH variable in the script to a valid URL or local file path.")
    exit()
except Exception as e:
    print(f"Error loading image: {e}")
    exit()


# Apply transformations and add a batch dimension
img_tensor = transform(img).unsqueeze(0).to(device)
print("Image transformed successfully.")


print("\n--- Step 3: Running inference ---")
# Get the features from the model
with torch.no_grad(): # Use no_grad for faster inference
    features = model(img_tensor)
print("Inference complete. Feature tensor shape:", features.shape)


print("\n--- Step 4: Visualizing the output ---")
# The output 'features' is a 1D vector. To see the spatial features
# like in the paper, we need to get the output from an earlier layer.
# This gets the class token and the patch tokens.
with torch.no_grad():
    features_dict = model.forward_features(img_tensor)
    patch_tokens = features_dict['x_norm_patchtokens']

# The patch_tokens tensor has the shape [1, num_patches, dimension].
# We can visualize the similarity between patches.
# For a simple visualization, we can use PCA on the patch tokens.
try:
    from sklearn.decomposition import PCA

    # Reshape for PCA
    h, w = 16, 16 # Each patch is 14x14, so a 224x224 image has 16x16 patches
    patch_tokens_reshaped = patch_tokens.squeeze(0).cpu().numpy()

    # Apply PCA to reduce dimensions to 3 (for R, G, B)
    pca = PCA(n_components=3)
    pca_result = pca.fit_transform(patch_tokens_reshaped)

    # Normalize the result to be in the 0-1 range for viewing
    pca_result = (pca_result - pca_result.min()) / (pca_result.max() - pca_result.min())

    # Reshape to an image format (H, W, C)
    pca_image = pca_result.reshape((h, w, 3))

    # Show the original and the feature map side-by-side
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(img)
    ax[0].set_title('Original Image')
    ax[0].axis('off')

    ax[1].imshow(pca_image)
    ax[1].set_title('DINOv3 Feature Map (PCA)')
    ax[1].axis('off')
    
    plt.tight_layout()
    print("Displaying visualization. Close the plot window to exit.")
    plt.show()

except ImportError:
    print("\nTo visualize the output, you need scikit-learn.")
    print("Please install it by running: pip install scikit-learn matplotlib")
except Exception as e:
    print(f"An error occurred during visualization: {e}")