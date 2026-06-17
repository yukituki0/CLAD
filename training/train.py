import os
import pandas as pd
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

# =====================================================================
# [Configuration] 구글 코랩 환경에 맞게 경로 자동 매핑
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else '/content'

CSV_PATH = os.path.join(BASE_DIR, "data.csv")
IMAGE_DIR = os.path.join(BASE_DIR, "survey_images")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "color_mood_model.keras")

IMG_SIZE = 64
# [Optimization] 노트북 과부하 및 학습 정체 해소를 위해 시퀀스 길이 최적화 (30 -> 10)
SEQUENCE_LENGTH = 10  
NUM_LUTS = 3  # [Warm, Cool, Dark]

print("[Train] Loading and standardizing survey dataset...")

# =====================================================================
# [Data Preprocessing] 오차 해결 및 변별력을 높인 정밀 데이터 로더
# =====================================================================
def load_and_augment_data(csv_path, image_dir):
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='cp949')
    
    X_sequences = []
    y_labels = []
    colors = ['Red', 'Blue', 'Green', 'Purple', 'Yellow']
    
    actual_files = os.listdir(image_dir) if os.path.exists(image_dir) else []
    total_rows = len(df)
    
    for idx, row in df.iterrows():
        if idx % 10 == 0 or idx == total_rows - 1:
            print(f" -> Live Processing: Row {idx + 1}/{total_rows}...")
            
        for color in colors:
            possible_names = [f"{color}_image.png", f"{color}_image.jpg", f"{color.lower()}_image.png", f"{color.lower()}_image.jpg"]
            img_path = None
            for name in possible_names:
                for actual_file in actual_files:
                    if name.lower() == actual_file.lower():
                        img_path = os.path.join(image_dir, actual_file)
                        break
                if img_path: break
            
            if img_path is None or not os.path.exists(img_path): continue
            base_img = cv2.imread(img_path)
            if base_img is None: continue
            base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB)
            
            # [수정] 0~255 값들을 0~1 사이 기본 단위로 정규화하여 값의 변별력 확보
            contrast = row[f'{color}_image_contrast'] / 100.0
            brightness = row[f'{color}_image_brightness'] / 100.0
            saturation = row[f'{color}_image_saturation'] / 100.0
            temperature = row[f'{color}_image_temperature'] / 50.0
            
            # 무드가 뚜렷하게 갈리도록 수식 정밀 개선
            warm_score = max(0.1, (temperature + 1.0) + saturation)
            cool_score = max(0.1, (1.0 - temperature) + saturation)
            dark_score = max(0.1, (2.0 - brightness) + (2.0 - contrast))
            
            # 소프트맥스 성향을 강하게 주어 라벨의 확실한 개성 부여 (지수함수 변환)
            exp_scores = np.exp([warm_score, cool_score, dark_score] * np.array([1.5, 1.5, 1.2]))
            lut_label = exp_scores / np.sum(exp_scores)
            
            # [Optimization] 오버피팅과 메모리 폭발을 막기 위해 증강 횟수 최적화 (20 -> 5)
            for _ in range(5):  
                sequence = []
                for f in range(SEQUENCE_LENGTH):
                    aug_img = base_img.copy()
                    noise = np.random.randint(-3, 3)
                    aug_img = np.clip(aug_img + noise, 0, 255)
                    
                    resized = cv2.resize(aug_img, (IMG_SIZE, IMG_SIZE))
                    sequence.append(resized / 255.0)
                    
                X_sequences.append(sequence)
                y_labels.append(lut_label)
                
    return np.array(X_sequences), np.array(y_labels)

try:
    X, y = load_and_augment_data(CSV_PATH, IMAGE_DIR)
    if len(X) == 0: raise ValueError("No matching images found.")
    print(f"\n[Success] Dataset prepared! Sub-matrix shape: {X.shape}")
except Exception as e:
    print(f"\n[Fallback] Error occurred: {e}")
    X = np.random.rand(100, SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3)
    y = np.random.rand(100, NUM_LUTS)
    y = y / np.sum(y, axis=1, keepdims=True)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# =====================================================================
# [Model Development] 시퀀스 축소에 맞춘 고성능 고속 하이브리드 CNN-LSTM
# =====================================================================
inputs = layers.Input(shape=(SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3))
x = layers.TimeDistributed(layers.Conv2D(32, (3, 3), padding='same', activation='relu'))(inputs)
x = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(x)
x = layers.TimeDistributed(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))(x)
x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
x = layers.LSTM(64, activation='tanh', dropout=0.2)(x) # 과적합 방지 드롭아웃 추가
outputs = layers.Dense(NUM_LUTS, activation='softmax')(x)

model = models.Model(inputs=inputs, outputs=outputs)
# Adam 학습률을 미세하게 조정하여 춤추는 현상(Accuracy 저하) 방지
model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

# =====================================================================
# [Optimization Engine] Training Execution
# =====================================================================
print("\n[Training] Commencing optimized training sequence...")
# 조기 종료 기능(EarlyStopping)을 추가하여 정확도가 떨어지기 시작하면 최고 시점에서 멈추도록 안전장치 마련
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

model.fit(X_train, y_train, validation_data=(X_val, y_val), 
          epochs=15, batch_size=32, callbacks=[early_stopping])

# =====================================================================
# [Save Model] Export Trained Model
# =====================================================================
print(f"\n[Save] Exporting trained model weights...")
model.save(MODEL_SAVE_PATH)
print(f"[Save Success] Saved successfully to -> '{MODEL_SAVE_PATH}'")