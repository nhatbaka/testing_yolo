# Hệ thống Nhận diện & Kiểm định Vi mạch Đa kiểu vỏ (YOLO26-OBB + OpenCV + ESP32)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nhatbaka/testing_yolo/blob/main/notebooks/train_yolo26_obb.ipynb)

Kho mã nguồn phần **thị giác máy tính (YOLO26-OBB + OpenCV)** cho đề tài NCKH Sinh viên 2027: *"Nghiên cứu hệ thống kiểm định vi mạch đa kiểu vỏ, tự động nhận diện mã số cho vi mạch"* (Khoa Điện - Điện tử, Trường ĐH Công nghệ Kỹ thuật TP.HCM).

## Kiến trúc luồng xử lý

1. **Huấn luyện (Google Colab GPU T4):** Huấn luyện mô hình `YOLO26-OBB` (5 lớp: `DIP`, `SOIC`, `TSSOP`, `marking_region`, `pin1_dot`), đánh giá theo chuẩn **polygon IoU**, lưu checkpoint định kỳ ra Google Drive, và xuất `ONNX` / `OpenVINO`.
2. **Tiền xử lý OpenCV (`scripts/crop_and_deskew.py`):** Dựa trên góc hộp xoay OBB và vị trí `pin1_dot` để xoay thẳng vùng `marking_region` đúng chiều 0°/360° (tránh lộn ngược 180°), cắt trực tiếp từ ảnh gốc độ phân giải cao và tăng tương phản chữ khắc laser bằng **CLAHE**.
3. **Suy luận & Điều khiển (PC Local + ESP32):** Chạy model ONNX trên PC, giải mã ký tự (đối chứng OCR vs `YOLO26-Char`), tra hồ sơ chân trong `configs/ic_database.sample.json`, và gửi lệnh JSON sang **ESP32** (Wokwi MQTT ở giai đoạn MVP → USB Serial ở mạch đo thật).

## Cấu trúc thư mục

```text
testing_yolo/
├── configs/
│   ├── ic_obb.yaml              # Cấu hình 5 class YOLO26-OBB
│   └── ic_database.sample.json  # Mẫu CSDL mã in (Package Marking) & hồ sơ thử
├── notebooks/
│   └── train_yolo26_obb.ipynb   # Notebook Google Colab chuẩn (Train + Val + Export)
├── scripts/
│   ├── check_obb_labels.py      # Kiểm tra định dạng nhãn OBB & vẽ ảnh kiểm chứng
│   └── crop_and_deskew.py       # Xoay thẳng góc OBB + pin1_dot & CLAHE cho vùng mã in
├── requirements.txt             # Thư viện cài trên máy local
└── README.md
```

## Hướng dẫn nhanh trên Google Colab

1. Bấm nút **Open In Colab** ở đầu trang này (hoặc mở file `train_yolo26_obb.ipynb` đã được tạo trong Google Drive của bạn).
2. Vào **Runtime → Change runtime type → T4 GPU**.
3. Nén bộ dữ liệu YOLO-OBB (gồm `images/{train,val,test}`, `labels/{train,val,test}` và `data.yaml`) thành `ic_obb_dataset.zip` rồi tải lên thư mục Google Drive: `MyDrive/IC_Inspection/datasets/`.
4. Chạy tuần tự từng cell trong notebook để:
   - Mount Google Drive và kéo code mới nhất từ repo này.
   - Clone trực tiếp mã nguồn YOLO26 từ `https://github.com/ultralytics/ultralytics` ở tag cố định **`v8.4.230`** và cài editable (`pip install -e /content/ultralytics`).
   - Kiểm tra nhanh môi trường với `yolo26n-obb.pt`.
   - Giải nén dataset vào `/content/dataset` (SSD local của Colab để train nhanh).
   - Huấn luyện YOLO26-OBB (`degrees=180.0`, tắt `fliplr`/`flipud`, lưu checkpoint mỗi 10 epoch ra Drive).
   - Xuất file `best.onnx` vào `MyDrive/IC_Inspection/exports/` để tải về laptop chạy cùng OpenCV + ESP32.

## Kiểm tra nhãn OBB trên máy local

```bash
pip install -r requirements.txt
python scripts/check_obb_labels.py --dataset ./data/ic_obb --vis-out ./data/qa_preview --samples 20
```
