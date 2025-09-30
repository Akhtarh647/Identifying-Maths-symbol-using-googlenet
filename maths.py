
import os
import zipfile
from glob import glob
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ------------------------------
# Step 0: Upload ZIP if missing (Colab)
# ------------------------------
zip_file = "/content/Maths symbol.zip"
data_dir = "math_symbols_dataset"


if not os.path.exists(zip_file):
    print("ZIP file not found. Please upload the ZIP file now.")
    from google.colab import files
    uploaded = files.upload()
    for fn in uploaded.keys():
        zip_file = f"/content/{fn}"

# ------------------------------
# Step 1: Unzip Dataset
# ------------------------------
if not os.path.exists(data_dir):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    print("Extraction done.")
else:
    print("Dataset already exists.")

# Check for and extract nested zip files
nested_zip_files = glob(os.path.join(data_dir, "**", "*.zip"), recursive=True)
for nested_zip in nested_zip_files:
    print(f"Found nested zip file: {nested_zip}. Extracting...")
    with zipfile.ZipFile(nested_zip, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    print("Extraction done.")


# ------------------------------
# Step 2: Detect classes and image paths
# ------------------------------
# Search for image files recursively within the data_dir
all_imgs = glob(os.path.join(data_dir, "**", "*.jpg"), recursive=True)

# Auto-detect labels based on parent directory name
all_labels = [os.path.basename(os.path.dirname(p)) for p in all_imgs]

classes = sorted(list(set(all_labels)))
class_to_idx = {cls: i for i, cls in enumerate(classes)}
labels_idx = [class_to_idx[l] for l in all_labels]

print(f"Detected {len(classes)} classes")
print(f"Total images: {len(all_imgs)}")

# Remove unreadable images
valid_imgs, valid_labels = [], []
for img_path, label in zip(all_imgs, labels_idx):
    try:
        Image.open(img_path).convert("RGB")
        valid_imgs.append(img_path)
        valid_labels.append(label)
    except:
        pass

all_imgs = valid_imgs
labels_idx = valid_labels
print(f"Images after removing unreadable files: {len(all_imgs)}")

if len(all_imgs) == 0:
    raise RuntimeError("No images found! Check your dataset path and structure.")

# ------------------------------
# Step 3: Dataset class
# ------------------------------
class MathSymbolDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.labels[idx]
        return img, label

# ------------------------------
# Step 4: Transforms
# ------------------------------
train_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomRotation(20),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(0, translate=(0.05,0.05), scale=(0.9,1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# ------------------------------
# Step 5: Split dataset
# ------------------------------
full_dataset = MathSymbolDataset(all_imgs, labels_idx, transform=train_transform)
num_total = len(full_dataset)
num_train = int(0.7*num_total)
num_val = int(0.15*num_total)
num_test = num_total - num_train - num_val

train_dataset, val_dataset, test_dataset = random_split(full_dataset, [num_train, num_val, num_test])
val_dataset.dataset.transform = val_transform
test_dataset.dataset.transform = val_transform

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ------------------------------
# Step 6: Load GoogLeNet
# ------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
googlenet = models.googlenet(weights=models.GoogLeNet_Weights.DEFAULT)
num_classes = len(classes)
googlenet.fc = nn.Linear(googlenet.fc.in_features, num_classes)
googlenet = googlenet.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(googlenet.parameters(), lr=1e-4)

# ------------------------------
# Step 7: Training Loop
# ------------------------------
num_epochs = 20
best_val_acc = 0.0

for epoch in range(num_epochs):
    googlenet.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = googlenet(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    googlenet.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = googlenet(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {running_loss/len(train_loader):.4f} | Val Acc: {val_acc:.2f}%")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(googlenet.state_dict(), "googlenet_mathsymbols_best.pth")

# ------------------------------
# Step 8: Evaluate on Test Set
# ------------------------------
googlenet.load_state_dict(torch.load("googlenet_mathsymbols_best.pth"))
googlenet.eval()

y_true, y_pred = [], []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = googlenet(images)
        _, predicted = outputs.max(1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

accuracy = accuracy_score(y_true, y_pred) * 100
print(f"Test Accuracy: {accuracy:.2f}%")

# ------------------------------
# Step 9: Confusion Matrix
# ------------------------------
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
plt.title("Confusion Matrix - Math Symbols")
plt.show()

# ------------------------------
# Step 10: Sample Predictions
# ------------------------------
num_to_show = 6
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for i, ax in enumerate(axes.flatten()):
    img_path, label = test_dataset.dataset.image_paths[i], test_dataset.dataset.labels[i]
    img = Image.open(img_path).convert("RGB")
    img_tensor = val_transform(img).unsqueeze(0).to(device)
    googlenet.eval()
    with torch.no_grad():
        output = googlenet(img_tensor)
        pred = output.argmax(1).item()
    ax.imshow(img)
    ax.set_title(f"Predicted: {classes[pred]}")
    ax.axis('off')
plt.suptitle("Sample Predictions from Test Set")
plt.show()

# Save the trained PyTorch model weights
torch.save(googlenet.state_dict(), "maths_model.pth")
print("Model weights saved to maths_model.pth")

import pickle
import os

# Save the class names using pickle
class_names_save_path = "maths_names.pkl"
with open(class_names_save_path, 'wb') as f:
    pickle.dump(classes, f) # Corrected variable name to 'classes'
print(f"Class names saved to {class_names_save_path}")