import io
import random
import struct
import wave
import numpy as np
import streamlit as st
import torch
from model import MusicLSTM

st.set_page_config(page_title="Music Generation", layout="wide")
st.markdown("""<style>
.stApp {color:#eef2ff;background:radial-gradient(circle at 15% 0%,#4c1d95 0%,transparent 45%),
        radial-gradient(circle at 90% 90%,#0e7490 0%,transparent 45%),#0a0a18}
header[data-testid="stHeader"] {background:transparent}
.stApp label {color:#eef2ff}
.desk {border-radius:18px;padding:22px 28px;margin-bottom:18px;border:1px solid #22d3ee;
       background:linear-gradient(120deg,#312e81,#155e75);box-shadow:0 0 30px #22d3ee44}
.desk h1 {color:#fff;margin:0;padding:0}
.grid {overflow-x:auto;background:#05050f;border-radius:14px;padding:14px;border:1px solid #334155}
.lane {display:flex;gap:4px;margin:4px 0}
.cell {width:14px;height:24px;border-radius:4px;background:#1e1b35;flex:none}
.stButton button {background:linear-gradient(90deg,#22d3ee,#a855f7);color:#05050f;border:0;
       border-radius:40px;width:100%;padding:.8rem;font-weight:800}
.stButton button:hover {color:#000;filter:brightness(1.15)}
</style><div class="desk"><h1>Music Generation</h1></div>""", unsafe_allow_html=True)

RATE = 22050
MIDI_NOTES = [36, 38, 42, 45, 50, 49]  # the six sounds in standard MIDI
COLOURS = ["#f43f5e", "#f59e0b", "#22d3ee", "#22c55e", "#3b82f6", "#a855f7"]

@st.cache_resource
def load():
    data = torch.load("music_model.pt")
    model = MusicLSTM(len(data["vocab"]))
    model.load_state_dict(data["model"])
    return model.eval(), data["vocab"], data["seeds"]

def generate(steps, creativity):
    model, vocab, seeds = load()
    window = list(random.choice(seeds))
    pattern = []
    for step in range(steps):
        with torch.no_grad():
            logits = model(torch.tensor([window]))[0]
        nxt = torch.multinomial(torch.softmax(logits / creativity, dim=0), 1).item()
        window = window[1:] + [nxt]
        pitch = int(vocab[nxt].split("|")[0].split(".")[0])
        hits = {2}                 # steady tick on every step
        if step % 8 in (0, 4):
            hits.add(0 if step % 8 == 0 else 1)  # main beat
        if step % 2 or pitch % 3 == 0:
            hits.add([0, 1, 3, 4, 3, 0][pitch % 6])  # chosen by the model
        if step % 32 == 0:
            hits.add(5)
        pattern.append(sorted(hits))
    return pattern

def sound(kind):
    length = [0.35, 0.22, 0.06, 0.3, 0.25, 0.9][kind]
    t = np.arange(int(RATE * length)) / RATE
    noise = np.random.uniform(-1, 1, len(t))
    bright = np.diff(noise, prepend=0)
    if kind == 0:
        return np.sin(2 * np.pi * (45 * t + 4 * (1 - np.exp(-30 * t)))) * np.exp(-9 * t)
    if kind == 1:
        return (0.6 * noise + 0.5 * np.sin(2 * np.pi * 185 * t)) * np.exp(-18 * t)
    if kind == 2:
        return 0.2 * bright * np.exp(-60 * t)
    if kind == 5:
        return 0.25 * bright * np.exp(-5 * t)
    freq = 110 if kind == 3 else 170
    return 0.8 * np.sin(2 * np.pi * freq * t) * np.exp(-12 * t)

def to_wav(pattern, bpm):
    step = 30 / bpm  # half a beat
    audio = np.zeros(int(RATE * (len(pattern) * step + 1)))
    kit = [sound(k) for k in range(6)]
    for i, hits in enumerate(pattern):
        at = int(RATE * i * step)
        for k in hits:
            audio[at:at + len(kit[k])] += kit[k]
    audio = (audio / np.abs(audio).max() * 28000).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(audio.tobytes())
    return buffer.getvalue()

def to_midi(pattern, bpm):
    tempo = int(60_000_000 / bpm).to_bytes(3, "big")
    track = b"\x00\xff\x51\x03" + tempo
    for hits in pattern:  # channel 10, 48 ticks per step
        for k in hits:
            track += bytes([0, 0x99, MIDI_NOTES[k], 100])
        for n, k in enumerate(hits):
            track += bytes([48 if n == 0 else 0, 0x89, MIDI_NOTES[k], 0])
    track += b"\x00\xff\x2f\x00"
    return (b"MThd" + struct.pack(">IHHH", 6, 0, 1, 96)
            + b"MTrk" + struct.pack(">I", len(track)) + track)

def grid(pattern):
    lanes = ""
    for k in reversed(range(6)):
        cells = "".join(
            f'<div class="cell" style="background:{COLOURS[k]}"></div>' if k in hits
            else '<div class="cell"></div>' for hits in pattern)
        lanes += f'<div class="lane">{cells}</div>'
    return f'<div class="grid">{lanes}</div>'

controls, studio = st.columns([1, 2], gap="large")
with controls:
    st.subheader("Controls")
    steps = st.slider("Length", 32, 192, 64, step=16)
    bpm = st.slider("Tempo (BPM)", 70, 160, 100)
    creativity = st.slider("Creativity", 0.5, 1.5, 0.9)
    compose = st.button("Generate music")

with studio:
    if compose:
        try:
            with st.spinner("Generating..."):
                pattern = generate(steps, creativity)
                st.session_state.song = (pattern, to_wav(pattern, bpm), to_midi(pattern, bpm))
        except FileNotFoundError:
            st.error("No trained model found. Run python train.py first.")
    if "song" in st.session_state:
        pattern, audio, midi = st.session_state.song
        st.subheader("Your track")
        st.audio(audio, format="audio/wav", autoplay=True)
        st.markdown(grid(pattern), unsafe_allow_html=True)
        st.download_button("Download MIDI", midi, "generated_music.mid", "audio/midi")
    else:
        st.markdown(grid([[]] * 48), unsafe_allow_html=True)
