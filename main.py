import cv2
import numpy as np
import json
import os
from collections import deque, Counter
from symspellpy import SymSpell, Verbosity
import ollama
# import language_tool_python

# ROI box used for both drawing and cropping
ROI_X1, ROI_Y1, ROI_X2, ROI_Y2 = 300, 100, 550, 350

# Model classes: 0 = blank, 1-26 = A-Z (as trained by friend's model)
CLASSES = ['blank'] + [chr(ord('A') + i) for i in range(26)]

def preprocess_frame(frame):
    # Crop to fixed ROI
    hand = frame[ROI_Y1:ROI_Y2, ROI_X1:ROI_X2]
    roi = hand  # for display

    # Grayscale + Gaussian blur
    gray = cv2.cvtColor(hand, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 2)

    # Adaptive threshold (how the friend's model was trained)
    th3 = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    _, binary = cv2.threshold(
        th3, 70, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Resize to 128x128 and normalize
    binary = cv2.resize(binary, (128, 128))
    binary = binary.astype('float32') / 255.0

    return binary.reshape(1, 128, 128, 1), roi


# ─────────────────────────────────────────
# STEP 2 — CNN MODEL
# Classifies preprocessed image → A–Z / blank
# ─────────────────────────────────────────
def build_cnn(num_classes=26):
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,1)),
        layers.MaxPooling2D(),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model


def train_and_save(data_dir='data/asl_alphabet_train',
                   model_path='cnn_asl.h5',
                   label_map_path='label_map.json'):
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    print("[TRAIN] Loading dataset...")

    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1
    )

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical',
        subset='training'
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=(64, 64),
        color_mode='grayscale',
        batch_size=64,
        class_mode='categorical',
        subset='validation'
    )

    # Save label map
    label_map = {v: k for k, v in train_gen.class_indices.items()}
    with open(label_map_path, 'w') as f:
        json.dump(label_map, f)

    model = build_cnn(num_classes=len(label_map))

    print("[TRAIN] Training CNN...")
    history = model.fit(train_gen, validation_data=val_gen, epochs=15)

    val_acc = max(history.history['val_accuracy'])
    if val_acc < 0.85:
        print(f"[TRAIN] Val acc {val_acc:.2f} < 0.85, training 10 more epochs...")
        model.fit(train_gen, validation_data=val_gen, epochs=10)

    model.save(model_path)
    print(f"[TRAIN] Model saved → {model_path}")
    return model, label_map


# ─────────────────────────────────────────
# STEP 3 — TEMPORAL SMOOTHING
# Majority vote over last 15 frames
# Stabilizes noisy frame-wise predictions
# ─────────────────────────────────────────
class TemporalSmoother:
    def __init__(self, window=15):
        self.buffer = deque(maxlen=window)

    def update(self, prediction):
        self.buffer.append(prediction)
        return Counter(self.buffer).most_common(1)[0][0]

    def reset(self):
        self.buffer.clear()


# ─────────────────────────────────────────
# STEP 4 — CHARACTER-LEVEL NLP
# Spell correction: letters → valid word
# Uses SymSpell for robust multi-error correction
# ─────────────────────────────────────────
class CharLevelNLP:
    def __init__(self):
        import symspellpy
        dict_path = os.path.join(
            os.path.dirname(symspellpy.__file__),
            "frequency_dictionary_en_82_765.txt"
        )
        bigram_path = os.path.join(
            os.path.dirname(symspellpy.__file__),
            "frequency_bigramdictionary_en_243_342.txt"
        )

        self.sym_spell = SymSpell(max_dictionary_edit_distance=4, prefix_length=7)
        self.sym_spell.load_dictionary(dict_path, term_index=0, count_index=1)
        self.sym_spell.load_bigram_dictionary(bigram_path, term_index=0, count_index=2)
        print("[NLP] SymSpell loaded ✅")

    def letters_to_word(self, letters):
        raw = ''.join(letters).lower()

        # Try compound correction first (handles extra/missing letters well)
        suggestions = self.sym_spell.lookup_compound(raw, max_edit_distance=4)

        if suggestions:
            corrected = suggestions[0].term
        else:
            # Fallback to single word lookup
            suggestions = self.sym_spell.lookup(raw, Verbosity.CLOSEST, max_edit_distance=4)
            corrected = suggestions[0].term if suggestions else raw

        print(f"[NLP] Raw: '{raw}' → Corrected: '{corrected}'")
        return corrected


# ─────────────────────────────────────────
# STEP 5 — WORD-LEVEL NLP (LLaMA via Ollama)
# Grammar correction + sentence completion
# "I go college" → "I am going to college"
# ─────────────────────────────────────────
class WordLevelNLP:
    def __init__(self):
        self.model = "llama3.2"
        print("[NLP] Ollama LLaMA 3.2 loaded ✅")

    def words_to_sentence(self, words):
        raw = ' '.join(words)

        if not raw.strip():
            return raw

        try:
            print(f"[LLaMA] Correcting: '{raw}'")
            response = ollama.chat(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a grammar correction assistant. "
                            "Your job is to fix grammar and complete incomplete sentences. "
                            "Rules:\n"
                            "1. Return ONLY the corrected sentence, nothing else.\n"
                            "2. No explanations, no punctuation changes unless needed.\n"
                            "3. Keep the original meaning intact.\n"
                            "4. If the sentence is already correct, return it as is.\n"
                            "Examples:\n"
                            "Input: I go college → Output: I am going to college\n"
                            "Input: she happy → Output: She is happy\n"
                            "Input: I want eat food → Output: I want to eat food\n"
                            "Input: he no like → Output: He does not like it\n"
                        )
                    },
                    {
                        "role": "user",
                        "content": raw
                    }
                ]
            )
            corrected = response['message']['content'].strip()
            print(f"[LLaMA] Raw: '{raw}' → Corrected: '{corrected}'")
            return corrected

        except Exception as e:
            print(f"[LLaMA] Error: {e} — returning raw sentence")
            return raw  # fallback to raw if ollama fails


# ─────────────────────────────────────────
# STEP 6 — REAL-TIME INFERENCE LOOP
# Puts the full pipeline together
# ─────────────────────────────────────────
def run(model_path='asl_cnn_myversion.h5', label_map_path='class_map.json'):
    from tensorflow.keras.models import load_model

    # Load model
    if not os.path.exists(model_path):
        print("[INFO] No trained model found. Training now...")
        model, label_map = train_and_save()
    else:
        print("[INFO] Loading saved model...")
        model = load_model(model_path)
        num_classes = model.output_shape[-1]
        print(f"[INFO] Model has {num_classes} output classes")

        if os.path.exists(label_map_path):
            with open(label_map_path) as f:
                class_indices = json.load(f)
                label_map = {int(v): k for k, v in class_indices.items()}
        else:
            classes = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
            if num_classes == 27:
                classes.append('space')
            elif num_classes == 29:
                classes.extend(['del', 'nothing', 'space'])
            label_map = {i: c for i, c in enumerate(classes)}
            print(f"[INFO] Auto-built label map for {num_classes} classes: {list(label_map.values())}")

    # Init pipeline components
    smoother   = TemporalSmoother(window=15)
    char_nlp   = CharLevelNLP()
    word_nlp   = WordLevelNLP()

    # State
    letter_buffer = []    # accumulates letters → word
    word_list     = []    # accumulates words → sentence
    sentence      = ""
    raw_sentence  = ""    # before LLaMA correction
    stable_letter = ""
    llama_status  = ""    # shows correction status on UI

    # FPS
    import time
    prev_time = time.time()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam not found.")
        return

    print("[INFO] Running — press SPACE to confirm letter, ENTER to confirm word, L to correct sentence, Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Preprocess
        processed, roi = preprocess_frame(frame)

        # CNN predict
        pred = model.predict(processed, verbose=0)
        idx = int(np.argmax(pred))
        letter = CLASSES[idx] if idx < len(CLASSES) else '?'
        if letter == 'blank':
            letter = '_'  # display blank as underscore

        # Temporal smoothing
        stable_letter = smoother.update(letter)

        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time

        # ── Draw UI ──────────────────────────────

        # ROI box on main frame (fixed position)
        cv2.rectangle(frame, (ROI_X1, ROI_Y1), (ROI_X2, ROI_Y2), (0, 255, 0), 2)

        # Current predicted letter
        cv2.putText(frame, f"Letter: {stable_letter}",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)

        # Current word being built
        cv2.putText(frame, f"Word: {''.join(letter_buffer)}",
                    (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)

        # Raw sentence (before LLaMA)
        cv2.putText(frame, f"Raw: {raw_sentence}",
                    (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2)

        # LLaMA status
        if llama_status:
            cv2.putText(frame, llama_status,
                        (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # Full corrected sentence (bottom bar)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, h-50), (w, h), (0,0,0), -1)
        cv2.putText(frame, sentence,
                    (10, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        # FPS (top right)
        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (w-120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        # Controls hint
        cv2.putText(frame, "SPACE=letter  ENTER=word  L=correct sentence  C=clear  Q=quit",
                    (10, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

        cv2.imshow("SLTC - Sign Language to Text", frame)
        cv2.imshow("ROI (what the AI sees)", cv2.resize(processed[0], (300, 300)))

        key = cv2.waitKey(1) & 0xFF

        # SPACE — add stable letter to buffer (skip blanks)
        if key == ord(' '):
            if stable_letter != '_':
                letter_buffer.append(stable_letter)
                smoother.reset()

        # ENTER — finalize word via SymSpell
        elif key == 13:
            if letter_buffer:
                word = char_nlp.letters_to_word(letter_buffer)
                word_list.append(word)
                letter_buffer = []
                smoother.reset()
                raw_sentence = ' '.join(word_list)
                sentence = raw_sentence  # show raw until L is pressed
                llama_status = ""

        # L — trigger LLaMA sentence correction
        elif key == ord('l'):
            if word_list:
                llama_status = "Correcting with LLaMA..."
                cv2.putText(frame, llama_status,
                            (10, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
                cv2.imshow("SLTC - Sign Language to Text", frame)
                cv2.waitKey(1)
                sentence = word_nlp.words_to_sentence(word_list)
                llama_status = f"LLaMA corrected ✅"

        # C — clear everything
        elif key == ord('c'):
            letter_buffer = []
            word_list = []
            sentence = ""
            raw_sentence = ""
            llama_status = ""
            smoother.reset()

        # Q — quit
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[OUTPUT] Final sentence: {sentence}")


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    run()
    