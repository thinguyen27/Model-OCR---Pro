import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
import cv2
import os

# Chiều cao ảnh sau khi resize và padding
IMG_HEIGHT = 118
# Chiều rộng ảnh sau khi resize và padding
IMG_WIDTH = 2167
# Chiều dài tối đa của label (được dùng để padding label và tính Input Length cho CTC)
MAX_LABEL_LEN = 240
# Kích thước batch (chỉ cần thiết cho DataGenerator, có thể bỏ qua nếu không dùng)
BATCH_SIZE = 16

# HÀM XỬ LÝ ẢNH (Image Preprocessing) 
def preprocess_image(img_path):
    """
    Tiền xử lý ảnh: Đọc, chuyển xám, resize, padding, lọc nhiễu và chuẩn hóa.
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Trả về ảnh đen nếu không đọc được
        return np.zeros((IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)

    h, w = img.shape
    # Resize giữ tỷ lệ để chiều cao bằng IMG_HEIGHT
    new_width = int(IMG_HEIGHT / h * w)
    img = cv2.resize(img, (new_width, IMG_HEIGHT))

    # Padding hoặc Cắt ảnh để chiều rộng bằng IMG_WIDTH
    if new_width < IMG_WIDTH:
        img = np.pad(img, ((0,0), (0, IMG_WIDTH - new_width)), 'median')
    else:
        img = img[:, :IMG_WIDTH]

    # Lọc nhiễu và nhị phân hóa (adaptive thresholding)
    img = cv2.GaussianBlur(img, (5,5), 0)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)

    # Chuẩn hóa (Normalization)
    img = img.astype(np.float32) / 255.0
    # Thêm chiều kênh (grayscale)
    img = np.expand_dims(img, axis=-1)
    return img

#  HÀM MÃ HÓA KÝ TỰ (Text Encoding) 
def encode_text(text, char_list):
    """
    Chuyển chuỗi ký tự thành một list các chỉ mục số dựa trên char_list.
    """
    return [char_list.index(char) for char in text if char in char_list]

# LỚP TẠO DỮ LIỆU TÙY CHỈNH CHO KERAS (Data Generator) 
class DataGenerator(tf.keras.utils.Sequence):
    """
    Lớp tạo dữ liệu tùy chỉnh cho Keras, cần thiết cho CTC loss.
    """
    def __init__(self, image_paths, texts, char_list, batch_size=BATCH_SIZE):
        self.image_paths = image_paths
        self.texts = texts
        self.char_list = char_list
        self.batch_size = batch_size
        self.indexes = np.arange(len(self.image_paths))

    def __len__(self):
        return int(np.floor(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index*self.batch_size:(index+1)*self.batch_size]
        batch_images = []
        batch_labels = []
        input_lengths = []
        label_lengths = []

        for k in indexes:
            img = preprocess_image(self.image_paths[k])
            encoded = encode_text(self.texts[k], self.char_list)
            
            # Đảm bảo encoded không rỗng (tránh lỗi khi tính label_length = 0)
            if not encoded:
                continue

            batch_images.append(img)
            batch_labels.append(encoded)
            # Input length là số bước thời gian mà RNN nhận được (dựa trên MAX_LABEL_LEN)
            input_lengths.append(MAX_LABEL_LEN) 
            label_lengths.append(len(encoded))

        # Padding label để có cùng độ dài (MAX_LABEL_LEN)
        batch_labels_padded = tf.keras.preprocessing.sequence.pad_sequences(
            batch_labels, maxlen=MAX_LABEL_LEN, padding='post', value=len(self.char_list)) # value là chỉ mục cho ký tự 'blank'

        # X là dictionary chứa tất cả input cần thiết cho CTC loss
        X = {
            'image_input': np.array(batch_images),
            'label_input': np.array(batch_labels_padded),
            'input_length': np.array(input_lengths).reshape(-1,1),
            'label_length': np.array(label_lengths).reshape(-1,1)
        }
        # y là một mảng zeros vì loss được tính trong lớp Lambda, không cần target 'y' thật sự
        y = np.zeros(len(batch_images))
        return X, y

# --- HÀM TÍNH CTC LOSS (Connectionist Temporal Classification) ---
def ctc_lambda_func(args):
    """
    Hàm đóng gói K.ctc_batch_cost để dùng làm lớp Lambda trong mô hình Keras.
    """
    y_pred, labels, input_length, label_length = args
    # loss = K.ctc_batch_cost(gt, pred, pred_len, gt_len)
    return K.ctc_batch_cost(labels, y_pred, input_length, label_length)

# --- XÂY DỰNG MODEL (The OCR Model Architecture) ---
def build_model(num_classes):
    """
    Xây dựng kiến trúc mô hình CNN-BiLSTM-CTC.

    Args:
        num_classes: Số lượng ký tự duy nhất (số classes) trong tập dữ liệu.

    Returns:
        train_model: Mô hình dùng cho huấn luyện (bao gồm CTC layer để tính loss).
        inference_model: Mô hình dùng cho suy luận (chỉ trả về output của Dense layer).
    """
    # 1. Input layers
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name='image_input')
    labels = layers.Input(name='label_input', shape=[MAX_LABEL_LEN], dtype='float32')
    input_length = layers.Input(name='input_length', shape=[1], dtype='int64')
    label_length = layers.Input(name='label_length', shape=[1], dtype='int64')

    # 2. CNN (Feature Extraction)
    # Block 1
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3))(x)

    # Block 2
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3))(x)

    # Block 3
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)

    # Block 4
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)

    # Block 5: Nén chiều dọc (height) về 1, giữ chiều ngang (width)
    x = layers.MaxPooling2D((3, 1), strides=(3, 1))(x) 
    x = layers.Conv2D(512, (2, 2), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((4, 1))(x) 
    # Output shape của CNN là (None, 240, 512). 
    # Chiều 240 là "thời gian" (tương ứng với chiều rộng ảnh sau khi qua CNN)
    
    # 3. Reshape cho RNN
    # (batch_size, time_steps, features) -> (None, 240, 512)
    x = layers.Reshape((MAX_LABEL_LEN, 512))(x)

    # 4. RNN (Sequence Modeling - BiLSTM)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)

    # 5. Output (Dense layer)
    # num_classes + 1 (cộng thêm 1 cho ký tự 'blank' của CTC)
    y_pred = layers.Dense(num_classes + 1, activation='softmax', name='dense_output')(x)

    # 6. CTC Layer (Chỉ dùng trong Training Model)
    loss_out = layers.Lambda(ctc_lambda_func, output_shape=(1,), name='ctc')([y_pred, labels, input_length, label_length])

    # 7. Định nghĩa các Models
    # Training Model (Input: ảnh, label, input_len, label_len | Output: CTC Loss)
    train_model = models.Model(inputs=[input_img, labels, input_length, label_length], outputs=loss_out)
    
    # Inference Model (Input: ảnh | Output: Softmax logits)
    inference_model = models.Model(inputs=input_img, outputs=y_pred)

    return train_model, inference_model

