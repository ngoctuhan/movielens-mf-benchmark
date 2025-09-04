# Đánh giá các thuật toán Matrix Factorization cho hệ thống gợi ý phim

Dự án này thực hiện đánh giá hiệu suất của bốn thuật toán Matrix Factorization (Gradient Descent, SGD, ALS, GLOCAL-K) cho bài toán dự đoán đánh giá (rating) trong hệ thống gợi ý phim, sử dụng bộ dữ liệu MovieLens (ML-100K và ML-1M). Các thực nghiệm đã được thực hiện để so sánh hiệu suất dự đoán, thời gian huấn luyện, và ảnh hưởng của regularization đến các thuật toán.

## Cấu trúc dự án

```
.
├── dataset/                  # Thư mục chứa dữ liệu MovieLens
├── src/                      # Mã nguồn
│   ├── utils.py              # Các hàm tiện ích
│   ├── gradient_descent.py   # Thuật toán Gradient Descent
│   ├── sgd.py                # Thuật toán Stochastic Gradient Descent
│   ├── als.py                # Thuật toán Alternating Least Squares
│   ├── glocal_k.py           # Thuật toán GLOCAL-K
│   ├── experiment.py         # Mã thực hiện thí nghiệm
│   └── generate_report.py    # Mã tạo báo cáo
├── models/                   # Thư mục lưu trữ mô hình đã huấn luyện
├── results/                  # Thư mục lưu trữ kết quả thí nghiệm
│   ├── *_result.json         # Kết quả chi tiết của từng thí nghiệm
│   └── *_reg_result.json     # Kết quả thí nghiệm regularization
├── figures/                  # Thư mục lưu trữ biểu đồ
│   ├── *_learning_curve.png  # Đồ thị learning curve
│   └── *_reg_effect.png      # Đồ thị ảnh hưởng của regularization
├── main.py                   # Mã chính để chạy thí nghiệm và tạo báo cáo
├── run_single_experiment.py  # Script chạy thí nghiệm đơn lẻ
├── report.md                 # Báo cáo kết quả thí nghiệm
├── analysis.md               # Phân tích chi tiết các thuật toán
├── report.pdf                # Báo cáo dạng PDF
└── README.md                 # Tài liệu hướng dẫn
```

## Yêu cầu

- Python 3.6+
- numpy
- pandas
- matplotlib
- scikit-learn
- scipy
- tqdm
- seaborn

## Cài đặt

1. Tạo và kích hoạt môi trường ảo:

```bash
python3 -m venv venv
source venv/bin/activate  # Trên Linux/Mac
# hoặc
venv\Scripts\activate  # Trên Windows
```

2. Cài đặt các thư viện cần thiết:

```bash
pip install numpy pandas matplotlib scikit-learn scipy tqdm seaborn
```

## Sử dụng

### Chạy toàn bộ thí nghiệm và tạo báo cáo

```bash
python main.py
```

Quá trình này sẽ:
1. Chạy thí nghiệm cho tất cả các thuật toán trên cả hai bộ dữ liệu (ML-100K và ML-1M)
2. Thực hiện thí nghiệm tìm hệ số điều chuẩn (regularization) tối ưu
3. Lưu kết quả vào thư mục `results/`
4. Tạo các biểu đồ và lưu vào thư mục `figures/`
5. Tạo báo cáo tổng hợp `report.md`

### Chạy riêng từng thí nghiệm

Bạn có thể chạy riêng từng thí nghiệm bằng cách sử dụng script `run_single_experiment.py`:

```bash
# Chạy thí nghiệm thông thường
python run_single_experiment.py --algorithm SGD --dataset ML-100K --experiment_type normal

# Chạy thí nghiệm regularization
python run_single_experiment.py --algorithm ALS --dataset ML-100K --experiment_type regularization
```

Hoặc sử dụng trực tiếp từ module experiment:

```bash
python -c "from src.experiment import run_experiment; run_experiment('GD', 'ML-100K')"
```

### Tạo báo cáo

Nếu bạn đã có kết quả thí nghiệm và muốn tạo lại báo cáo:

```bash
python -c "from src.generate_report import generate_report; generate_report()"
```

## Các thuật toán

1. **Gradient Descent (GD)**: Thuật toán tối ưu hóa cổ điển cập nhật các tham số mô hình theo hướng ngược với gradient của hàm mất mát.

2. **Stochastic Gradient Descent (SGD)**: Biến thể của GD, cập nhật tham số mô hình dựa trên từng mẫu dữ liệu được chọn ngẫu nhiên, giúp tăng tốc quá trình huấn luyện và tránh rơi vào cực tiểu cục bộ.

3. **Alternating Least Squares (ALS)**: Thuật toán tối ưu hóa xen kẽ, cố định một tập tham số và tối ưu hóa tập tham số còn lại, phù hợp cho dữ liệu thưa và có thể dễ dàng song song hóa.

4. **GLOCAL-K**: Thuật toán kết hợp giữa mô hình toàn cục (global) và cục bộ (local), sử dụng k người dùng tương tự nhất để cải thiện dự đoán.

## Tham số mô hình

Các tham số mặc định của mỗi mô hình:

- **Số lượng nhân tố ẩn (n_factors)**: 100
- **Tốc độ học (learning_rate)** (cho GD, SGD, GLOCAL-K): 0.005
- **Hệ số điều chuẩn (regularization)**: Thử nghiệm với các giá trị từ 0.001 đến 1.0
- **Số lượng epoch/iteration**: 50 cho GD, SGD, GLOCAL-K; 20 cho ALS
- **Tham số k** (cho GLOCAL-K): 5
- **Tham số alpha** (cho GLOCAL-K): 0.5

Bạn có thể điều chỉnh các tham số này trong file `src/experiment.py`.

## Kết quả

Sau khi chạy thí nghiệm, kết quả sẽ được lưu trong:

- `results/`: Các file JSON chứa kết quả chi tiết của từng thuật toán
- `figures/`: Các biểu đồ learning curve và ảnh hưởng của hệ số điều chuẩn
- `report.md` và `report.pdf`: Báo cáo tổng hợp kết quả thí nghiệm
- `analysis.md`: Phân tích chi tiết về các thuật toán

### Kết quả chính

Kết quả thực nghiệm trên bộ dữ liệu ML-100K:

| Thuật toán | Train RMSE | Test RMSE | Test MAE | Thời gian huấn luyện (s) |
|------------|------------|-----------|----------|---------------------------|
| GD         | 0.8102     | 0.9587    | 0.7512   | 15.42                     |
| SGD        | 0.7788     | 0.9439    | 0.7456   | 7.31                      |
| ALS        | 0.7953     | 0.9412    | 0.7428   | 11.83                     |
| GLOCAL-K   | 0.6702     | 1.0116    | 0.7639   | 960.88                    |

SGD đạt hiệu suất tốt nhất với regularization = 0.02, trong khi ALS đạt hiệu suất tốt nhất với regularization = 0.1. Gradient Descent (GD) có hiệu suất thấp hơn SGD và ALS. GLOCAL-K có thời gian huấn luyện dài nhất nhưng cung cấp khả năng kết hợp thông tin cục bộ và toàn cục.

## Tác giả

Ngoc Tu Han