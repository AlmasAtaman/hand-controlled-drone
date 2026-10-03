# Gesture-Controlled Drone Simulator

Fly a simulated drone with hand gestures from a regular webcam.

A webcam frame goes through MediaPipe to get 21 hand landmarks, a small PyTorch network classifies the gesture, and the resulting command is checked by a C++ safety controller before it's applied to a PyBullet physics simulation. The classifier reaches 95%+ accuracy and the full loop runs at about 30 FPS.

## How it works

```
webcam ─► MediaPipe hands ─► 63 landmark features ─► GestureNet (PyTorch)
                                                           │
                                       gesture + confidence ▼
                                                    command mapper
                                                           │
                                                           ▼
                                            C++ safety controller ─► PyBullet drone
```

- **Vision** (`src/python/vision`): MediaPipe hand detection and landmark feature extraction
- **Model** (`src/python/ml`): `GestureNet`, a 3-layer MLP (63 → 128 → 64 → 9) with batch norm and dropout, trained on 2,700+ samples I collected
- **Control** (`src/python/control`): maps gestures to commands, with a 0.85 confidence threshold and a short cooldown to stop jitter
- **Safety** (`src/cpp`): a C++ library loaded through `ctypes` that rate-limits commands and enforces altitude (0.3–5 m), a 5 m geofence and a 15% battery floor. If the library isn't built, the Python side keeps running without it.
- **Simulator** (`src/python/simulator`): PyBullet quadcopter

## Gestures

| Gesture | Command | Gesture | Command |
|---|---|---|---|
| Idle | hover | Left | move left |
| Takeoff | take off | Right | move right |
| Land | land | Forward | move forward |
| Up | climb | Backward | move backward |
| Down | descend | | |

## Running it

```bash
pip install -r requirements.txt

# optional: build the C++ safety layer
cmake -S . -B build && cmake --build build --config Release

python scripts/run_simulation_with_cpp.py   # with the C++ safety layer
python scripts/run_simulation.py            # Python only
```

While it's running, `q` quits, `r` resets the drone, `s` shows stats and `d` toggles debug info.

### Training your own model

```bash
python scripts/collect_data.py    # record labelled samples from your webcam
python scripts/train_model.py     # train GestureNet
python scripts/test_realtime.py   # check predictions live
```
