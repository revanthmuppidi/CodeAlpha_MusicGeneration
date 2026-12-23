# Revanth - CodeAlpha Task 3: Music Generation with AI

## 🎵 AI-generated beats

An **LSTM** network built with **PyTorch** learns note sequences from Bach music. Its predicted notes are turned into drum hits over a steady beat.

## Features
- **Data preprocessing:** `music21` turns music into note sequences.
- **Deep learning model:** a two-layer LSTM predicts the next note.
- **Controls:** length, tempo and creativity.
- **Output:** play the track, view the beat grid and download a MIDI file.

## 📁 Project Structure
```
CodeAlpha_MusicGeneration/
├── app.py
├── model.py
├── train.py
├── music_model.pt
├── requirements.txt
└── README.md
```

## ▶️ How to Run
```
pip install -r requirements.txt
python train.py   # only needed if music_model.pt is missing
python -m streamlit run app.py
```
