import os
import csv
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.models as models
import cv2
from tqdm import tqdm
import logging
from sklearn.metrics import confusion_matrix, classification_report

# --------- CONFIG ---------
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
FRAME_SAMPLE_RATE = 16
FEATURE_DIM = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32
MODEL_PATH = 'mil_model.pth'
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------- MIL MODEL ---------
class AttentionMIL(torch.nn.Module):
    def __init__(self, feature_dim, hidden_dim=256):
        super().__init__()
        self.feature_dim = feature_dim
        self.fc1 = torch.nn.Linear(feature_dim, hidden_dim)
        self.tanh = torch.nn.Tanh()
        self.attention = torch.nn.Linear(hidden_dim, 1)
        self.classifier = torch.nn.Linear(feature_dim, 1)

    def forward(self, x):
        H = self.tanh(self.fc1(x))
        A = self.attention(H)
        A = torch.softmax(A, dim=0)
        M = torch.sum(A * x, dim=0)
        out = self.classifier(M)
        return out, A

# --------- FEATURE EXTRACTOR ---------
class FeatureExtractor:
    def __init__(self):
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.model = torch.nn.Sequential(*list(model.children())[:-1])
        self.model.eval()
        self.model.to(DEVICE)
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract(self, frames):
        tensors = [self.transform(f) for f in frames]
        batch = torch.stack(tensors).to(DEVICE)
        with torch.no_grad():
            feats = self.model(batch).squeeze(-1).squeeze(-1)
        return feats.cpu().numpy()

# --------- VIDEO TO FRAMES ---------
def sample_frames(video_path, sample_rate=FRAME_SAMPLE_RATE):
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total, desc=f'Reading frames', leave=False)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % sample_rate == 0:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        idx += 1
        pbar.update(1)
    pbar.close()
    cap.release()
    return frames

# --------- INFERENCE ---------
def infer_video(video_path, model, extractor):
    frames = sample_frames(video_path)
    if len(frames) == 0:
        logging.warning(f'No frames found in {video_path}')
        return None
    feats = []
    for i in range(0, len(frames), BATCH_SIZE):
        batch_frames = frames[i:i+BATCH_SIZE]
        batch_feats = extractor.extract(batch_frames)
        feats.append(batch_feats)
    feats = np.concatenate(feats, axis=0)
    feats_tensor = torch.tensor(feats, dtype=torch.float32).to(DEVICE)
    with torch.no_grad():
        output, _ = model(feats_tensor)
        anomaly_score = torch.sigmoid(output).item()
    return anomaly_score

# --------- MAIN ---------
def main():
    test_csv = 'Test_Anomaly.csv'
    y_true = []
    y_pred = []
    extractor = FeatureExtractor()
    model = AttentionMIL(FEATURE_DIM)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    with open(test_csv, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in tqdm(reader, desc='Testing videos'):
            if len(row) < 3:
                continue
            video_id, video_path, anomaly_type = row
            # Label: 0 if normal, 1 if anomaly
            if anomaly_type.lower().startswith('training_normal') or anomaly_type.lower().startswith('testing_normal') or anomaly_type.lower() == 'normal':
                label = 0
            else:
                label = 1
            y_true.append(label)
            if not os.path.exists(video_path):
                logging.warning(f'Video not found: {video_path}')
                y_pred.append(0)  # Assume normal if missing
                continue
            score = infer_video(video_path, model, extractor)
            if score is None:
                y_pred.append(0)
            else:
                y_pred.append(1 if score > 0.5 else 0)
    cm = confusion_matrix(y_true, y_pred)
    print('\nConfusion Matrix:')
    print(cm)
    print('\nClassification Report:')
    print(classification_report(y_true, y_pred, target_names=['Normal', 'Anomaly']))

if __name__ == '__main__':
    main()
