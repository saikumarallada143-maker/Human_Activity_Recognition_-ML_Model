# Human_Activity_Recognition_-ML_Model
Human_Activity_Recognition_ ML_Model
# Human Activity Recognition from 2D Pose (LSTM)

Classify human activities — jumping, jumping jacks, boxing, two-hand waving, one-hand waving, and clapping — from a time series of 2D body-pose keypoints, using a stacked LSTM network in TensorFlow 2 / Keras.

This project tests the hypothesis that a 2D pose sequence (e.g. joint coordinates from OpenPose on a single RGB camera) carries enough signal for accurate activity recognition, without needing 3D pose, depth sensors, or raw RGB frames as input. A smaller, structured input also reduces overfitting risk and compute cost compared to image-based approaches.

## Why 2D pose?

- **Comparable accuracy to 3D pose** — without requiring RGBD cameras or motion-capture rigs.
- **Comparable accuracy to raw RGB classification** — with a far smaller, more interpretable feature vector.
- **Practical for robotics** — a lightweight pipeline that could run on a mobile robot with just an RGB camera, as a step toward predicting a person's (or animal's) likely next action.

## Dataset

[RNN-for-Human-Activity-Recognition-using-2D-Pose](https://github.com/stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose) — 2D joint coordinates extracted with OpenPose across 6 activity classes and 4 camera viewpoints, windowed into fixed-length series of 32 timesteps.

The notebook clones this dataset repository automatically; no manual download is required.

## Model

A compact two-layer stacked LSTM:

```
Input (32 timesteps x N joint-coordinate features)
  -> Dense(34, relu)      # embed each timestep
  -> LSTM(34, return_sequences=True)
  -> LSTM(34)
  -> Dense(6, softmax)    # one of 6 activity classes
```

L2 regularization is applied throughout to control overfitting on a relatively small dataset, and the learning rate decays exponentially over training, with early stopping on validation accuracy.

## What changed from the original notebook

The original was written for TensorFlow 1.x using `tf.contrib.rnn`, manual computation graphs, and a hand-rolled batch-sampling training loop. This version has been modernised:

- Ported to idiomatic **TensorFlow 2.x / `tf.keras`** (`Sequential` model, `model.fit`, no manual session/graph management).
- Replaced the unreliable single-file Google Drive download with a `git clone` of the public dataset repository.
- Replaced the manual batch-sampling loop with Keras' built-in shuffled mini-batch training.
- Added `EarlyStopping` to avoid wasted training once validation accuracy plateaus.
- Added a proper held-out evaluation report (`classification_report`) and a normalised confusion matrix plot.
- Cleaned up data-loading functions (vectorised, type-annotated, no Python 2-isms).
- Notebook now saves the trained model (`artifacts/har_lstm_model.keras`) for reuse.

## Getting started

```bash
git clone <this-repo-url>
cd <this-repo>
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
jupyter notebook Human_Activity_Recognition.ipynb
```

Then run all cells top to bottom. Training takes roughly 5–10 minutes on a modern CPU, faster with a GPU.

## Results

On the held-out test split, the model typically reaches **~90%+ accuracy**. The most common confusions are between visually similar activities — Clapping Hands vs Boxing, and Jumping Jacks vs Waving Two Hands — both of which share overlapping arm motion.

## Repository structure

```
.
├── Human_Activity_Recognition.ipynb   # main notebook: data, model, training, evaluation
├── requirements.txt                    # Python dependencies
└── README.md
```

## Notes & caveats

- Always shuffle training batches across classes. If the dataset is ordered by class and sampled sequentially, the network effectively trains on one class at a time and fails to generalise — this is exactly why Keras' shuffled `fit` is used here instead of a manual sampling loop.
- Generalisation to camera angles not seen during training is not guaranteed; the original dataset's 4 fixed viewpoints limit how far this conclusion extends to arbitrary camera placements.

## License

This project builds on the dataset and original concept from [stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose](https://github.com/stuarteiffert/RNN-for-Human-Activity-Recognition-using-2D-Pose) (MIT licensed). See that repository for dataset licensing details.
