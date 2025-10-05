import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
import joblib
import os

# --- Configuration ---
DATA_PATH = '../data/e_tongue_dataset.csv'
MODEL_DIR = '../models/'
MODEL_PATH = os.path.join(MODEL_DIR, 'nn_model.pth')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
ENCODER_PATH = os.path.join(MODEL_DIR, 'label_encoder.joblib')
INPUT_FEATURES = 6
NUM_CLASSES = 5
EPOCHS = 50
LEARNING_RATE = 0.001

# --- Neural Network Definition ---
class TasteClassifier(nn.Module):
    def __init__(self):
        super(TasteClassifier, self).__init__()
        self.layer1 = nn.Linear(INPUT_FEATURES, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, NUM_CLASSES)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x

def train_model():
    """Loads data, trains the model, and saves artifacts."""
    print("Starting model training process...")
    
    # Ensure model directory exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load and Prepare Data
    df = pd.read_csv(DATA_PATH)
    X = df.drop('label', axis=1).values
    y = df['label'].values

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 2. Convert to PyTorch Tensors
    X_train_tensor = torch.FloatTensor(X_train_scaled)
    y_train_tensor = torch.LongTensor(y_train)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    y_test_tensor = torch.LongTensor(y_test)

    # 3. Initialize Model, Loss, and Optimizer
    model = TasteClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("Training the neural network...")
    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.4f}')

    # 5. Evaluate the Model
    model.eval()
    with torch.no_grad():
        y_pred_outputs = model(X_test_tensor)
        _, y_pred = torch.max(y_pred_outputs, 1)
        accuracy = accuracy_score(y_test_tensor.numpy(), y_pred.numpy())
        print(f'\nModel Accuracy on Test Set: {accuracy * 100:.2f}%')

    # 6. Save the Model and Artifacts
    torch.save(model.state_dict(), MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    
    print("\nTraining complete.")
    print(f"Model saved to: {os.path.abspath(MODEL_PATH)}")
    print(f"Scaler saved to: {os.path.abspath(SCALER_PATH)}")
    print(f"Encoder saved to: {os.path.abspath(ENCODER_PATH)}")


if __name__ == '__main__':
    train_model()
