import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
import os

# --- 1. CẤU HÌNH (KHỚP VỚI LÚC TRAIN) ---
IMG_HEIGHT = 118
IMG_WIDTH = 2167
MAX_LABEL_LEN = 240
MODEL_PATH = 'best_model.weights.h5'
CHAR_LIST_PATH = 'char_list.txt'

# --- 2. XÂY DỰNG MODEL (GIỐNG APP CŨ) ---
def ctc_lambda_func(args):
    y_pred, labels, input_length, label_length = args
    return K.ctc_batch_cost(labels, y_pred, input_length, label_length)

def build_model(num_classes):
    input_img = layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 1), name='image_input')
    labels = layers.Input(name='label_input', shape=[MAX_LABEL_LEN], dtype='float32')
    input_length = layers.Input(name='input_length', shape=[1], dtype='int64')
    label_length = layers.Input(name='label_length', shape=[1], dtype='int64')

    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3))(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((3, 3), strides=(3, 3))(x)
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((3, 1), strides=(3, 1))(x)
    x = layers.Conv2D(512, (2, 2), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((4, 1))(x)
    x = layers.Reshape((240, 512))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    x = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(x)
    y_pred = layers.Dense(num_classes + 1, activation='softmax', name='dense_output')(x)

    loss_out = layers.Lambda(ctc_lambda_func, output_shape=(1,), name='ctc')([y_pred, labels, input_length, label_length])
    inference_model = models.Model(inputs=input_img, outputs=y_pred)
    return inference_model

# --- 3. XỬ LÝ ẢNH ---
def preprocess_image(img_path):
    # Đọc ảnh trực tiếp ở dạng thang độ xám (Grayscale)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None

    h, w = img.shape
    new_width = int(IMG_HEIGHT / h * w)
    img = cv2.resize(img, (new_width, IMG_HEIGHT))

    if new_width < IMG_WIDTH:
        img = np.pad(img, ((0,0), (0, IMG_WIDTH - new_width)), 'median')
    else:
        img = img[:, :IMG_WIDTH]

    img = cv2.GaussianBlur(img, (5,5), 0)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    img = img.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=-1)
    img = np.expand_dims(img, axis=0) # Thêm chiều batch size (batch size = 1)
    return img

# --- 4. GIAO DIỆN TKINTER ---
class OCRApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phần Mềm Nhận Diện Chữ Viết Tay")
        self.root.geometry("1000x650") # Tăng chiều cao để chứa thêm thông tin

        # Load Model
        self.load_resources()

        # Layout chính
        self.frame_top = tk.Frame(root, pady=10)
        self.frame_top.pack()

        # Nút Chọn Ảnh và Nhận Diện
        self.btn_select = tk.Button(self.frame_top, text="Chọn Ảnh", command=self.select_image, font=("Arial", 12), bg="#4CAF50", fg="white", width=15)
        self.btn_select.pack(side=tk.LEFT, padx=10)

        self.btn_predict = tk.Button(self.frame_top, text="Nhận Diện", command=self.predict_text, font=("Arial", 12), bg="#2196F3", fg="white", width=15, state=tk.DISABLED)
        self.btn_predict.pack(side=tk.LEFT, padx=10)

        # Khung hiển thị ảnh
        self.lbl_image = tk.Label(root, text="Chưa có ảnh nào được chọn", bg="#eeeeee", height=15)
        self.lbl_image.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Kết quả
        self.lbl_result_title = tk.Label(root, text="Kết quả nhận diện:", font=("Arial", 12, "bold"))
        self.lbl_result_title.pack(anchor="w", padx=20)

        self.txt_result = tk.Text(root, height=5, font=("Arial", 14), padx=10, pady=10)
        self.txt_result.pack(fill=tk.X, padx=20, pady=(0, 10))
        
        # --- THÊM THÔNG TIN ĐỒ ÁN ---
        self.frame_info = tk.Frame(root, pady=5)
        self.frame_info.pack(fill=tk.X, padx=20, pady=(0, 5), anchor='s')

        tk.Label(self.frame_info, text="Tên đồ án: ỨNG DỤNG XỬ LÝ ẢNH TRONG NHẬN DẠNG CHỮ VIẾT TAY", font=("Arial", 10, "bold")).pack(anchor="w")
        tk.Label(self.frame_info, text="GVHD: PGS.TS Hoàng Văn Dũng", font=("Arial", 10)).pack(anchor="w")
        tk.Label(self.frame_info, text="SVTH: ", font=("Arial", 10)).pack(anchor="w")
        tk.Label(self.frame_info, text="Bùi Quốc Hậu - 23110211", font=("Arial", 10)).pack(anchor="w")
        tk.Label(self.frame_info, text="Triệu Phúc Hiếu - 23110217", font=("Arial", 10)).pack(anchor="w")
        tk.Label(self.frame_info, text="Đặng Xuân Huyền - 23110232", font=("Arial", 10)).pack(anchor="w")
        tk.Label(self.frame_info, text="Nguyễn Trần Quốc Thi - 23110331", font=("Arial", 10)).pack(anchor="w")




        self.current_image_path = None

    def load_resources(self):
        try:
            with open(CHAR_LIST_PATH, 'r', encoding='utf-8') as f:
                self.char_list = [line.strip('\n') for line in f]
            
            print("Đang nạp model...")
            # Cần đảm bảo hàm build_model được gọi với num_classes chính xác
            self.model = build_model(len(self.char_list))
            self.model.load_weights(MODEL_PATH)
            print("Model đã sẵn sàng!")
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không tải được model hoặc file char_list!\nChi tiết: {e}")
            self.root.destroy()

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png;*.jpeg")])
        if file_path:
            self.current_image_path = file_path
            self.show_image(file_path)
            self.btn_predict.config(state=tk.NORMAL)
            self.txt_result.delete("1.0", tk.END)

    def show_image(self, path):
        img = Image.open(path)
        # Resize để hiển thị vừa khung (thumbnail)
        img.thumbnail((900, 300))
        img_tk = ImageTk.PhotoImage(img)
        self.lbl_image.config(image=img_tk, text="")
        self.lbl_image.image = img_tk  # Giữ tham chiếu để không bị Garbage Collection xóa

    def predict_text(self):
        if not self.current_image_path: return

        try:
            self.root.config(cursor="wait")
            self.root.update()

            processed_img = preprocess_image(self.current_image_path)
            if processed_img is None:
                raise ValueError("Không đọc được ảnh")

            # Dự đoán
            preds = self.model.predict(processed_img, verbose=0)
            input_len = np.ones(preds.shape[0]) * preds.shape[1]
            # Giải mã bằng CTC (greedy=True cho tốc độ, nếu muốn chính xác hơn dùng beam_width)
            results = tf.keras.backend.ctc_decode(preds, input_length=input_len, greedy=True)[0][0][:, :MAX_LABEL_LEN]

            output_text = ""
            for val in results[0]:
                # -1 là ký tự padding sau khi giải mã CTC, cần bỏ qua
                if val != -1 and val < len(self.char_list):
                    output_text += self.char_list[val]

            self.txt_result.delete("1.0", tk.END)
            self.txt_result.insert(tk.END, output_text)

        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi nhận diện: {e}")
        finally:
            self.root.config(cursor="")

if __name__ == "__main__":
    root = tk.Tk()
    app = OCRApp(root)
    root.mainloop()