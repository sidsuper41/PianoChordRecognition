# Piano Chord Recognition

A computer vision project that recognizes six right-hand piano chord shapes from video and compares the prediction with a target chord for practice feedback. I built the data collection, preprocessing, training, evaluation, and demo pipeline in Python using PyTorch and OpenCV.

[Watch the recorded demo](https://youtu.be/euUdsQBIYhg)

**Best result:** 70.3% held-out frame accuracy with a fine-tuned ResNet-18, up from 51.1% with a small CNN baseline.

## How it works

1. **Capture and preprocess.** I recorded 180 clips across 15 sessions and extracted 10 frames per clip, for 1,800 images. The pipeline crops the keyboard region, resizes and pads the image to 224 × 224 pixels, and normalizes it for the model.
2. **Train and compare.** I trained a small CNN from scratch and fine-tuned two ImageNet-initialized ResNet-18 models. One ResNet-18 run used rotation and brightness augmentation. The other kept the training settings fixed and disabled augmentation.
3. **Evaluate on held-out sessions.** I assigned entire recording sessions to training, validation, or test to keep neighboring frames from crossing splits. The split was 1,080 training, 360 validation, and 360 test images. I selected the checkpoints and confidence threshold on validation data before evaluating on the test set.
4. **Show practice feedback.** The demo displays the target chord, the predicted chord shape, and a confidence-based feedback state.

The six classes are C major, F major, G major, A minor, D minor, and E minor.

## Results

| Model | Held-out frame accuracy | Macro F1 |
| --- | ---: | ---: |
| Small CNN baseline | 51.1% | 0.513 |
| ResNet-18 without augmentation | 44.2% | 0.450 |
| ResNet-18 with augmentation | **70.3%** | **0.711** |

The best model also reached **72.2% clip accuracy** after averaging frame-level predictions within each clip. Its median processing time was **8.3 ms per prepared crop** on an Apple Silicon CPU. That timing covers batch-one preprocessing and inference. Camera capture and video decoding were outside the benchmark.

The evaluation covered one player and one piano, and frames from the same clip are correlated. The model classifies visual hand shapes for the six supported chords. Audio verification, physical key-press detection, and performance on unseen players were outside the evaluation.

## Repository contents

| Path | What it contains |
| --- | --- |
| [`pianochords/`](pianochords/) | Data collection, preprocessing, model definitions, training, evaluation, and feedback code |
| [`configs/`](configs/) | Settings for the baseline, ResNet-18, and augmentation comparison |
| [`results/test/results.json`](results/test/results.json) | Held-out metrics, confusion matrices, and timing results |
| [`results/learning_rate_selection.json`](results/learning_rate_selection.json) | Validation results used to select the fine-tuning learning rate |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
| [`SOURCES.md`](SOURCES.md) | References and attribution |

## Explore the code locally

From the repository root, using Python 3.12 on macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pianochords --help
```

The original recordings, prepared images, and trained checkpoints are kept locally. Rerunning the reported evaluation requires those files. The recorded demo shows the trained model in use.

## Project context

Built by Sidharth Kaushik for Georgia Tech’s ECE 4580 Computational Computer Vision course.
