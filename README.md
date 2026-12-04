# SLTC — Real-Time ASL Sign Language-to-Text Translator

A real-time computer vision and natural language processing (NLP) application that translates American Sign Language (ASL) fingerspelling gestures from a live webcam feed into grammatically coherent English sentences.

SLTC combines Convolutional Neural Network (CNN) gesture classification with temporal smoothing and a two-stage NLP post-processing pipeline—**SymSpell** for character-level word correction and a local **LLaMA 3.2** model (via Ollama) for sentence-level grammar refinement.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Webcam Frame"] --> B["ROI Crop & Binary Preprocessing\n(128x128 Grayscale + Thresholding)"]
    B --> C["Keras CNN\n(27 Classes: blank, A-Z)"]
    C --> D["Temporal Smoother\n(15-Frame Majority Vote)"]
    D -->|"SPACE"| E["Letter Buffer"]
    E -->|"ENTER"| F["CharLevelNLP\n(SymSpell Unigram/Bigram Correction)"]
    F --> G["Word Sequence"]
    G -->|"L Key"| H["WordLevelNLP\n(Ollama LLaMA 3.2 Grammar Correction)"]
    H --> I["Final English Sentence"]
```

### How It Works

1. **Frame Capture & Preprocessing (`preprocess_frame`)**
   - Captures live webcam video (`cv2.VideoCapture(0)`), mirrors the frame horizontally, and crops a fixed `250×250` Region of Interest (`ROI_X1=300, ROI_Y1=100, ROI_X2=550, ROI_Y2=350`).
   - Converts the ROI to grayscale, applies a `5×5` Gaussian blur, and performs adaptive Gaussian thresholding (`ADAPTIVE_THRESH_GAUSSIAN_C`) followed by Otsu inverse binary thresholding.
   - Resizes the resulting binary silhouette to `128×128` and normalizes pixel values to `[0.0, 1.0]` as a `(1, 128, 128, 1)` tensor.

2. **CNN Gesture Classification (`run`)**
   - Loads the pre-trained TensorFlow/Keras CNN model (`asl_cnn_myversion.h5`) and predicts across 27 classes: `blank` (displayed as `_`) and `A–Z`.
   - Includes `build_cnn` and `train_and_save` as a training routine if no model file exists at `model_path`.

3. **Temporal Stabilization (`TemporalSmoother`)**
   - Buffers the last 15 frame predictions (`deque(maxlen=15)`) and applies majority voting (`Counter.most_common(1)`) to eliminate frame-level classification jitter before capturing characters.

4. **Character-Level NLP (`CharLevelNLP`)**
   - Uses `SymSpell` (`max_dictionary_edit_distance=4`, `prefix_length=7`) loaded with `symspellpy`'s English unigram (`frequency_dictionary_en_82_765.txt`) and bigram (`frequency_bigramdictionary_en_243_342.txt`) frequency dictionaries.
   - Converts buffered fingerspelled letters into valid English words using `lookup_compound` (with a single-term `lookup` fallback).

5. **Word-Level NLP (`WordLevelNLP`)**
   - Sends the accumulated word sequence to a local `llama3.2` model via `ollama.chat` to fix grammar and complete telegraphic phrases (e.g., `"I go college"` → `"I am going to college"`) while preserving the original meaning.
   - Automatically falls back to the raw word sequence if Ollama is unavailable.

---

## Project Structure

```text
ASL/
├── main.py                  # Full CV, CNN inference, temporal smoothing, NLP pipeline, and OpenCV UI
├── asl_cnn_myversion.h5     # Pre-trained Keras CNN model (27 classes: blank, A–Z)
├── requirements.txt         # Core Python dependencies
└── README.md                # Project documentation
```

---

## Prerequisites

- **Python 3** with a working **webcam**
- **[Ollama](https://ollama.com/)** installed and running locally with the `llama3.2` model pulled:
  ```bash
  ollama pull llama3.2
  ```

---

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Lakshmi-Maheeswar/ASL-to-Text-Translator-.git
   cd ASL-to-Text-Translator-
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   # venv\Scripts\activate         # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install symspellpy ollama
   ```
   > **Note:** `main.py` imports `symspellpy` and `ollama`, which are installed separately above as they are not currently pinned in `requirements.txt`.

---

## Usage

Make sure the Ollama service is running (`ollama serve` if not already active), then launch the application:

```bash
python main.py
```

Two OpenCV windows will open:
- **`SLTC - Sign Language to Text`** — Live webcam feed with the green ROI guide box, stabilized letter, current word buffer, raw sentence, LLaMA status, FPS counter, and corrected sentence banner.
- **`ROI (what the AI sees)`** — Preprocessed `300×300` upscaled view of the binary hand input passed to the CNN.

### Keyboard Controls

| Key | Action |
| :--- | :--- |
| `SPACE` | Confirm the stabilized letter (ignores `_` blanks) and append it to the word buffer |
| `ENTER` | Finalize the current word using `SymSpell` spell correction and reset the letter buffer |
| `L` | Run `LLaMA 3.2` grammar correction and sentence completion on the accumulated words |
| `C` | Clear the letter buffer, word list, and displayed sentences |
| `Q` | Quit the application and print the final sentence to the terminal |
