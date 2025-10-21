from fastapi import FastAPI, HTTPException, UploadFile, File
import uvicorn
import torch
import torch.nn as nn
from torchaudio import transforms
import torch.nn.functional as F
import io
import soundfile as sf
import os
import json


class CheckUrban(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8, 8))
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.first(x)
        x = self.second(x)
        return x


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mel_transform = transforms.MelSpectrogram(sample_rate=22050, n_mels=64)
max_len = 500

try:
    genres = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark', 'drilling', 'engine_idling', 'gun_shot',
              'jackhammer', 'siren', 'street_music']
except FileNotFoundError:
    raise FileNotFoundError("Файл 'urban_sound.pth' не найден.")

try:
    model = CheckUrban()
    model.load_state_dict(torch.load('model_urban.pth', map_location=device))
    model.to(device)
    model.eval()
except FileNotFoundError:
    raise FileNotFoundError("Файл 'model_sound.pth' не найден.")


def change_audio(waveform, sr):
    if sr != 22050:
        resample = transforms.Resample(orig_freq=sr, new_freq=22050)
        waveform = resample(waveform)
    spec = mel_transform(waveform).squeeze(0)
    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    if spec.shape[1] < max_len:
        count_len = max_len - spec.shape[1]
        spec = F.pad(spec, (0, count_len), 'constant', 0)
    return spec


urban_app = FastAPI(title="Urban Sound Classification API", description="API для классификации городских звуков.")


@urban_app.post('/predict/', tags=["Prediction"])
async def predict_urban(file: UploadFile = File(..., description="Аудиофайл .wav, .mp3 или .flac")):
    MAX_FILE_SIZE = 20 * 1024 * 1024
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='Пустой файл.')
        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail='Файл слишком большой.')
        wf_np, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf_np)
        if wf.ndim == 1:
            wf = wf.unsqueeze(0)
        else:
            if wf.shape[1] > 1:
                wf = torch.mean(wf, dim=1, keepdim=True).permute(1, 0)
            else:
                wf = wf.permute(1, 0)
        spec = change_audio(wf, sr).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(spec)
            probabilities = F.softmax(y_pred, dim=1)
            pred_prob, pred_ind = torch.max(probabilities, dim=1)
            pred_ind = pred_ind.item()
            pred_prob_item = pred_prob.item()
            pred_class = genres[pred_ind]
        return {"prediction": pred_class, "confidence": f"{pred_prob_item:.4f}", "index": pred_ind}
    except HTTPException:
        raise
    except Exception as e:
        print(f"Prediction Error: {e}")
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка сервера: {str(e)}")


if __name__ == '__main__':
    uvicorn.run(urban_app, host='127.0.0.1', port=8000)
