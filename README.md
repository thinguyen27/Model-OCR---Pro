# Model-OCR---Pro

## Giới thiệu

Đây là đồ án nhận diện chữ viết tay bằng mô hình CNN + BiLSTM + CTC. Dự án cung cấp giao diện Python (`app.py`) để chọn ảnh và nhận diện chữ viết tay từ ảnh đầu vào.

## Nội dung chính

- `app.py`: Ứng dụng GUI sử dụng Tkinter để chọn ảnh, tiền xử lý và dự đoán văn bản.
- `trainmodel.py`: Định nghĩa mô hình, hàm tiền xử lý ảnh, encoder và bộ tạo dữ liệu hỗ trợ huấn luyện.
- `trainmodel.ipynb`: Notebook huấn luyện mô hình và thử nghiệm các bước xây dựng dữ liệu.
- `best_model.weights.h5`: Trọng số mô hình đã được huấn luyện sẵn.
- `char_list.txt`: Danh sách ký tự dùng để giải mã đầu ra từ mô hình.

## Yêu cầu

- Python 3.8+ (đã thử nghiệm trên Windows)
- TensorFlow
- OpenCV
- Pillow
- NumPy

Cài đặt các gói cần thiết:

```bash
pip install tensorflow opencv-python pillow numpy
```

> Lưu ý: `tkinter` thường có sẵn trên Python Windows. Nếu không, hãy cài đặt thêm gói tương ứng cho hệ điều hành.

## Cách chạy ứng dụng

1. Mở terminal trong thư mục dự án.
2. Chạy:

```bash
python app.py
```

3. Trong giao diện, nhấn `Chọn Ảnh` và chọn ảnh chứa chữ viết tay.
4. Nhấn `Nhận Diện` để hiển thị kết quả.

## Thông tin mô hình

- Kiến trúc: CNN để trích xuất đặc trưng, tiếp theo bằng BiLSTM để mô hình hóa chuỗi và CTC để giải mã.
- Ảnh đầu vào được xử lý về ảnh xám, resize, padding đến kích thước cố định và nhị phân hóa.
- `char_list.txt` chứa các ký tự dùng để chuyển giá trị số thành chuỗi.

## Huấn luyện lại mô hình

- Sử dụng `trainmodel.ipynb` để khám phá quy trình huấn luyện và dữ liệu.
- `trainmodel.py` cung cấp hàm `build_model`, `preprocess_image`, và `DataGenerator` để xây dựng pipeline huấn luyện.

## Cấu trúc thư mục

- `app.py`
- `trainmodel.py`
- `trainmodel.ipynb`
- `best_model.weights.h5`
- `char_list.txt`
- `README.md`

## Ghi chú

- Nếu muốn thay đổi danh sách ký tự, cập nhật `char_list.txt` và huấn luyện lại mô hình.
- Nếu ảnh đầu vào có kích thước khác nhiều so với cấu hình, có thể cần điều chỉnh `IMG_HEIGHT`, `IMG_WIDTH` trong `app.py` và `trainmodel.py`.

---

### Tác giả

Đồ án mô hình nhận diện chữ viết tay.
