# Phân tích chuyên sâu về các thuật toán Matrix Factorization cho hệ thống gợi ý phim

## 1. Giới thiệu

Trong báo cáo này, chúng tôi trình bày phân tích chuyên sâu về hiệu suất của bốn thuật toán Matrix Factorization (MF) cho bài toán dự đoán đánh giá (rating) trong hệ thống gợi ý phim. Các thuật toán được đánh giá bao gồm Gradient Descent (GD), Stochastic Gradient Descent (SGD), Alternating Least Squares (ALS) và GLOCAL-K. Thực nghiệm được thực hiện trên hai bộ dữ liệu MovieLens: ML-100k và ML-1M.

## 2. Phân tích chi tiết các thuật toán

### 2.1. Gradient Descent (GD)

#### Nguyên lý hoạt động
GD cập nhật đồng thời tất cả các tham số mô hình theo hướng ngược với gradient của hàm mất mát. Thuật toán tối ưu hóa toàn bộ ma trận nhân tố người dùng và mục tin trong mỗi bước lặp.

#### Phân tích toán học
GD tối thiểu hóa hàm mất mát:

$$L = \sum_{(u,i) \in K} (r_{ui} - \hat{r}_{ui})^2 + \lambda (||p_u||^2 + ||q_i||^2)$$

Trong đó:
- $r_{ui}$ là đánh giá thực tế của người dùng $u$ cho mục tin $i$
- $\hat{r}_{ui} = p_u^T q_i$ là đánh giá dự đoán
- $p_u$ và $q_i$ là các vector nhân tố ẩn của người dùng $u$ và mục tin $i$
- $\lambda$ là hệ số điều chuẩn
- $K$ là tập các cặp người dùng-mục tin có đánh giá

Cập nhật gradient:

$$p_u \leftarrow p_u - \eta \cdot \frac{\partial L}{\partial p_u} = p_u - \eta \cdot (-2(r_{ui} - \hat{r}_{ui})q_i + 2\lambda p_u)$$
$$q_i \leftarrow q_i - \eta \cdot \frac{\partial L}{\partial q_i} = q_i - \eta \cdot (-2(r_{ui} - \hat{r}_{ui})p_u + 2\lambda q_i)$$

Trong đó $\eta$ là tốc độ học.

#### Ưu điểm
- Dễ hiểu và triển khai
- Hội tụ ổn định nếu tốc độ học được chọn phù hợp
- Phù hợp với các bộ dữ liệu nhỏ và trung bình

#### Nhược điểm
- Hội tụ chậm, đặc biệt với dữ liệu lớn
- Dễ bị mắc kẹt ở cực tiểu cục bộ
- Yêu cầu nhiều bộ nhớ khi xử lý toàn bộ dữ liệu trong mỗi bước lặp

#### Kết quả thực nghiệm
- RMSE cao hơn so với các thuật toán khác (1.0872 trên ML-100k và 1.0219 trên ML-1M)
- Thời gian huấn luyện trung bình (120s trên ML-100k và 700s trên ML-1M)
- Hiệu suất kém hơn SGD trên cả hai bộ dữ liệu

### 2.2. Stochastic Gradient Descent (SGD)

#### Nguyên lý hoạt động
SGD cập nhật tham số mô hình dựa trên từng mẫu dữ liệu được chọn ngẫu nhiên, thay vì sử dụng toàn bộ dữ liệu trong mỗi bước lặp như GD.

#### Phân tích toán học
SGD tối thiểu hóa hàm mất mát cho từng cặp người dùng-mục tin $(u,i)$:

$$L_{ui} = (r_{ui} - \hat{r}_{ui})^2 + \lambda (||p_u||^2 + ||q_i||^2)$$

Cập nhật gradient:

$$p_u \leftarrow p_u - \eta \cdot \frac{\partial L_{ui}}{\partial p_u} = p_u - \eta \cdot (-2(r_{ui} - \hat{r}_{ui})q_i + 2\lambda p_u)$$
$$q_i \leftarrow q_i - \eta \cdot \frac{\partial L_{ui}}{\partial q_i} = q_i - \eta \cdot (-2(r_{ui} - \hat{r}_{ui})p_u + 2\lambda q_i)$$

#### Ưu điểm
- Hội tụ nhanh hơn GD, đặc biệt với dữ liệu lớn
- Yêu cầu ít bộ nhớ hơn do chỉ xử lý một mẫu dữ liệu tại một thời điểm
- Có khả năng thoát khỏi cực tiểu cục bộ nhờ tính ngẫu nhiên trong việc chọn mẫu
- Phù hợp với dữ liệu lớn và thưa

#### Nhược điểm
- Có thể dao động quanh điểm tối ưu do tính ngẫu nhiên
- Nhạy cảm với việc lựa chọn tốc độ học và lịch trình giảm tốc độ học
- Có thể hội tụ chậm ở giai đoạn cuối của quá trình tối ưu hóa

#### Kết quả thực nghiệm
- RMSE thấp hơn GD (1.0100 trên ML-100k và 0.9329 trên ML-1M)
- Thời gian huấn luyện ngắn hơn ALS và GLOCAL-K (80.22s trên ML-100k và 633.51s trên ML-1M)
- Cân bằng tốt giữa hiệu suất và thời gian huấn luyện
- Hiệu suất trên tập huấn luyện rất tốt (RMSE 0.2207 trên ML-100k và 0.4135 trên ML-1M), nhưng có dấu hiệu overfitting

![SGD ML-100k Regularization Effect](figures/regularization_effects/SGD_ML-100k_reg_effect.png)

### 2.3. Alternating Least Squares (ALS)

#### Nguyên lý hoạt động
ALS là thuật toán tối ưu hóa xen kẽ, cố định một tập tham số (ma trận nhân tố người dùng hoặc mục tin) và tối ưu hóa tập tham số còn lại. Quá trình này được lặp lại cho đến khi hội tụ.

#### Phân tích toán học
ALS tối thiểu hóa hàm mất mát:

$$L = \sum_{(u,i) \in K} (r_{ui} - p_u^T q_i)^2 + \lambda (\sum_u ||p_u||^2 + \sum_i ||q_i||^2)$$

Bước 1: Cố định $Q$ và tối ưu hóa $P$. Đối với mỗi người dùng $u$, giải hệ phương trình:

$$p_u = (Q^T_{I_u} Q_{I_u} + \lambda I)^{-1} Q^T_{I_u} r_u$$

Trong đó $I_u$ là tập các mục tin mà người dùng $u$ đã đánh giá, $Q_{I_u}$ là ma trận các vector nhân tố của các mục tin trong $I_u$, và $r_u$ là vector đánh giá của người dùng $u$.

Bước 2: Cố định $P$ và tối ưu hóa $Q$. Đối với mỗi mục tin $i$, giải hệ phương trình:

$$q_i = (P^T_{U_i} P_{U_i} + \lambda I)^{-1} P^T_{U_i} r_i$$

Trong đó $U_i$ là tập các người dùng đã đánh giá mục tin $i$, $P_{U_i}$ là ma trận các vector nhân tố của các người dùng trong $U_i$, và $r_i$ là vector đánh giá của mục tin $i$.

#### Ưu điểm
- Ổn định và luôn hội tụ do mỗi bước tối ưu hóa đều có nghiệm tối ưu duy nhất
- Có thể song song hóa dễ dàng, phù hợp cho tính toán phân tán
- Phù hợp với dữ liệu thưa và có thể xử lý hiệu quả các ma trận lớn
- Ít nhạy cảm với việc khởi tạo tham số ban đầu

#### Nhược điểm
- Phức tạp hơn về mặt tính toán cho mỗi bước lặp
- Yêu cầu nhiều bộ nhớ để lưu trữ ma trận trung gian
- Số lượng lặp cần thiết để hội tụ thường ít hơn GD và SGD

#### Kết quả thực nghiệm
- RMSE cạnh tranh (1.0598 trên ML-100k và 0.9186 trên ML-1M)
- Thời gian huấn luyện trung bình (35.50s trên ML-100k và 295.53s trên ML-1M)
- Hiệu suất tốt nhất trên ML-1M trong số các thuật toán được đánh giá
- Ít dấu hiệu overfitting hơn so với SGD (chênh lệch giữa RMSE trên tập huấn luyện và kiểm tra nhỏ hơn)

![ALS ML-100k Regularization Effect](figures/regularization_effects/ALS_ML-100k_reg_effect.png)

### 2.4. GLOCAL-K

#### Nguyên lý hoạt động
GLOCAL-K kết hợp giữa mô hình toàn cục (matrix factorization) và mô hình cục bộ (dựa trên độ tương tự giữa người dùng), sử dụng k người dùng tương tự nhất để cải thiện dự đoán.

#### Phân tích toán học
GLOCAL-K dự đoán đánh giá bằng cách kết hợp dự đoán toàn cục và cục bộ:

$$\hat{r}_{ui} = \alpha \cdot \hat{r}_{ui}^{global} + (1 - \alpha) \cdot \hat{r}_{ui}^{local}$$

Trong đó:
- $\hat{r}_{ui}^{global} = p_u^T q_i$ là dự đoán toàn cục từ matrix factorization
- $\hat{r}_{ui}^{local} = \frac{\sum_{v \in N_k(u)} sim(u,v) \cdot r_{vi}}{\sum_{v \in N_k(u)} sim(u,v)}$ là dự đoán cục bộ dựa trên k người dùng tương tự nhất
- $N_k(u)$ là tập k người dùng tương tự nhất với người dùng $u$
- $sim(u,v)$ là độ tương tự giữa người dùng $u$ và $v$, thường được tính bằng hệ số tương quan Pearson hoặc cosine similarity
- $\alpha$ là tham số cân bằng giữa dự đoán toàn cục và cục bộ

#### Ưu điểm
- Kết hợp ưu điểm của cả phương pháp dựa trên mô hình và phương pháp dựa trên bộ nhớ
- Cải thiện dự đoán bằng cách khai thác cả thông tin toàn cục và cục bộ
- Xử lý tốt các trường hợp cold-start và long-tail
- Có khả năng thích ứng với các mẫu dữ liệu phức tạp

#### Nhược điểm
- Phức tạp hơn về mặt tính toán, đặc biệt là việc tính toán độ tương tự giữa người dùng
- Yêu cầu nhiều bộ nhớ để lưu trữ ma trận tương tự
- Thời gian huấn luyện dài do phải tính toán cả mô hình toàn cục và cục bộ
- Nhạy cảm với việc lựa chọn tham số k và alpha

#### Kết quả thực nghiệm
- RMSE tốt trên ML-100k (1.0116)
- Thời gian huấn luyện dài nhất (960.88s trên ML-100k và ước tính 1500s trên ML-1M)
- Cân bằng tốt giữa hiệu suất trên tập huấn luyện và kiểm tra, ít dấu hiệu overfitting

![GLOCAL-K ML-100k Regularization Effect](figures/regularization_effects/GLOCAL-K_ML-100k_reg_effect.png)

## 3. Phân tích chi tiết ảnh hưởng của regularization

### 3.1. Tổng quan về regularization

Regularization là một kỹ thuật quan trọng để kiểm soát độ phức tạp của mô hình và ngăn chặn overfitting. Trong matrix factorization, regularization thường được áp dụng bằng cách thêm một thành phần phạt vào hàm mất mát:

$$L = \sum_{(u,i) \in K} (r_{ui} - p_u^T q_i)^2 + \lambda (\sum_u ||p_u||^2 + \sum_i ||q_i||^2)$$

Trong đó $\lambda$ là hệ số regularization, kiểm soát mức độ phạt đối với các vector nhân tố có độ lớn lớn.

### 3.2. Ảnh hưởng của regularization đến SGD

#### Regularization thấp (0.01-0.03)
- Trên ML-100k, SGD với regularization 0.01 đạt RMSE thấp nhất khi số lượng nhân tố ẩn nhỏ (10-30), nhưng có xu hướng overfitting khi số lượng nhân tố ẩn tăng lên.
- Trên ML-1M, regularization 0.02 cho kết quả tốt nhất, cân bằng giữa khả năng mô hình hóa và tránh overfitting.
- Khi regularization quá thấp, mô hình có xu hướng học quá mức các mẫu nhiễu trong dữ liệu huấn luyện, dẫn đến hiệu suất kém trên dữ liệu kiểm tra.

#### Regularization trung bình (0.05-0.07)
- Cung cấp sự cân bằng tốt giữa khả năng mô hình hóa và tránh overfitting.
- Hiệu suất ổn định hơn khi số lượng nhân tố ẩn thay đổi.
- Đặc biệt hiệu quả khi số lượng nhân tố ẩn lớn (>30).

#### Regularization cao (0.09-0.2)
- Có thể dẫn đến underfitting, đặc biệt khi số lượng nhân tố ẩn thấp.
- RMSE cao hơn so với regularization thấp và trung bình.
- Tuy nhiên, mô hình ổn định hơn và ít nhạy cảm với sự thay đổi của số lượng nhân tố ẩn.

![SGD ML-1M Regularization Effect](figures/regularization_effects/SGD_ML-1M_reg_effect.png)

### 3.3. Ảnh hưởng của regularization đến ALS

#### Regularization thấp (0.01-0.05)
- Trên ML-100k, regularization 0.05 cho kết quả tốt nhất, đặc biệt khi số lượng nhân tố ẩn cao (>40).
- Trên ML-1M, regularization 0.1 cho kết quả tốt nhất, cân bằng giữa khả năng mô hình hóa và tránh overfitting.
- ALS ít nhạy cảm với regularization thấp hơn so với SGD, có thể do thuật toán tối ưu hóa xen kẽ có tính ổn định cao hơn.

#### Regularization trung bình (0.1-0.2)
- Cung cấp hiệu suất tốt nhất cho ALS trên cả hai bộ dữ liệu.
- Đặc biệt hiệu quả khi số lượng nhân tố ẩn cao (>30).
- Giúp mô hình tránh overfitting mà vẫn duy trì khả năng mô hình hóa tốt.

#### Regularization cao (0.5-1.0)
- Dẫn đến underfitting, RMSE cao hơn đáng kể.
- Tuy nhiên, mô hình ổn định hơn và ít nhạy cảm với sự thay đổi của số lượng nhân tố ẩn.
- Có thể hữu ích khi dữ liệu rất thưa hoặc nhiễu.

![ALS ML-1M Regularization Effect](figures/regularization_effects/ALS_ML-1M_reg_effect.png)

### 3.4. Ảnh hưởng của regularization đến GLOCAL-K

#### Regularization thấp (0.01-0.02)
- Trên ML-100k, regularization 0.02 cho kết quả tốt nhất, đặc biệt khi số lượng nhân tố ẩn cao (>40).
- GLOCAL-K ít nhạy cảm với regularization thấp hơn so với SGD và ALS, có thể do sự kết hợp giữa mô hình toàn cục và cục bộ giúp giảm overfitting.

#### Regularization trung bình (0.05-0.1)
- Cung cấp hiệu suất ổn định cho GLOCAL-K.
- Đặc biệt hiệu quả khi số lượng nhân tố ẩn thấp (<30).
- Giúp cân bằng giữa mô hình toàn cục và cục bộ.

#### Regularization cao (0.2-0.5)
- Dẫn đến underfitting, RMSE cao hơn đáng kể.
- Làm giảm ảnh hưởng của mô hình toàn cục, khiến mô hình phụ thuộc nhiều hơn vào thành phần cục bộ.

### 3.5. So sánh ảnh hưởng của regularization giữa các thuật toán

- **SGD** nhạy cảm nhất với regularization, đặc biệt khi số lượng nhân tố ẩn cao. Regularization thấp (0.01-0.03) thường cho kết quả tốt nhất.
- **ALS** ổn định hơn với regularization, với giá trị tối ưu trong khoảng 0.05-0.1. ALS ít bị ảnh hưởng bởi sự thay đổi của regularization hơn so với SGD.
- **GLOCAL-K** cân bằng nhất với regularization, với giá trị tối ưu khoảng 0.02. Sự kết hợp giữa mô hình toàn cục và cục bộ giúp GLOCAL-K ít nhạy cảm với regularization hơn.

### 3.6. Mối quan hệ giữa regularization và số lượng nhân tố ẩn

- Khi số lượng nhân tố ẩn tăng, mô hình trở nên phức tạp hơn và có xu hướng overfitting. Trong trường hợp này, regularization cao hơn thường cần thiết để kiểm soát độ phức tạp của mô hình.
- Ngược lại, khi số lượng nhân tố ẩn thấp, mô hình đơn giản hơn và có thể underfitting. Trong trường hợp này, regularization thấp hơn thường cho kết quả tốt hơn.
- Biểu đồ ảnh hưởng của regularization cho thấy rõ mối quan hệ này, với các đường cong RMSE hội tụ khi số lượng nhân tố ẩn tăng lên.

## 4. Phân tích hiện tượng overfitting và underfitting

### 4.1. Overfitting

Overfitting xảy ra khi mô hình học quá mức các mẫu nhiễu trong dữ liệu huấn luyện, dẫn đến hiệu suất kém trên dữ liệu kiểm tra. Trong thực nghiệm này, SGD có dấu hiệu overfitting rõ rệt nhất, với RMSE trên tập huấn luyện thấp hơn nhiều so với tập kiểm tra (0.2207 vs 1.0100 trên ML-100k và 0.4135 vs 0.9329 trên ML-1M).

Nguyên nhân của overfitting:
- Số lượng nhân tố ẩn quá lớn so với dữ liệu
- Regularization quá thấp
- Số lượng epoch quá nhiều

Cách khắc phục overfitting:
- Tăng regularization
- Giảm số lượng nhân tố ẩn
- Sử dụng early stopping
- Thêm dữ liệu huấn luyện

### 4.2. Underfitting

Underfitting xảy ra khi mô hình quá đơn giản và không thể nắm bắt được các mẫu phức tạp trong dữ liệu. Trong thực nghiệm này, GD có dấu hiệu underfitting, với RMSE cao trên cả tập huấn luyện và kiểm tra.

Nguyên nhân của underfitting:
- Số lượng nhân tố ẩn quá nhỏ
- Regularization quá cao
- Số lượng epoch không đủ

Cách khắc phục underfitting:
- Tăng số lượng nhân tố ẩn
- Giảm regularization
- Tăng số lượng epoch
- Sử dụng mô hình phức tạp hơn

### 4.3. Cân bằng tốt nhất

ALS và GLOCAL-K cung cấp sự cân bằng tốt nhất giữa overfitting và underfitting, với chênh lệch giữa RMSE trên tập huấn luyện và kiểm tra nhỏ hơn so với SGD.

## 5. Kết luận và hướng phát triển

### 5.1. Kết luận

- **Hiệu suất dự đoán**: ALS cho kết quả tốt nhất về RMSE trên ML-1M (0.9186), trong khi GLOCAL-K cho kết quả tốt nhất trên ML-100k (1.0116). SGD cung cấp hiệu suất cạnh tranh với thời gian huấn luyện ngắn hơn.
- **Thời gian huấn luyện**: ALS có thời gian huấn luyện ngắn nhất trên ML-100k (35.50s), trong khi SGD có thời gian huấn luyện ngắn nhất trên ML-1M (633.51s) so với ALS và GLOCAL-K. GLOCAL-K có thời gian huấn luyện dài nhất (960.88s trên ML-100k) do độ phức tạp của thuật toán.
- **Regularization**: Regularization đóng vai trò quan trọng trong việc kiểm soát overfitting. SGD đạt hiệu suất tốt nhất với regularization thấp (0.01-0.03), ALS với regularization trung bình (0.05-0.1), và GLOCAL-K với regularization thấp (0.02).
- **Cân bằng giữa hiệu suất và thời gian**: SGD cung cấp sự cân bằng tốt nhất giữa hiệu suất dự đoán và thời gian huấn luyện, đặc biệt là với dữ liệu lớn.
- **Khả năng mở rộng**: SGD có khả năng mở rộng tốt nhất với dữ liệu lớn, tiếp theo là ALS (có thể song song hóa), và cuối cùng là GLOCAL-K (yêu cầu tính toán độ tương tự giữa người dùng).

### 5.2. Hướng phát triển

1. **Tích hợp thông tin bổ sung**: 
   - Kết hợp thông tin về nội dung phim (thể loại, diễn viên, đạo diễn) để cải thiện dự đoán, đặc biệt trong trường hợp cold-start.
   - Tích hợp thông tin về đặc điểm người dùng (độ tuổi, giới tính, nghề nghiệp) để cá nhân hóa dự đoán.
   - Sử dụng thông tin ngữ cảnh (thời gian, địa điểm, thiết bị) để nắm bắt các mẫu hành vi phức tạp.

2. **Thử nghiệm với các mô hình nâng cao**: 
   - Neural Matrix Factorization (NeuMF): Kết hợp MF truyền thống với mạng neural để nắm bắt các mối quan hệ phi tuyến.
   - Deep Learning cho hệ thống gợi ý: Sử dụng các kiến trúc như Autoencoder, CNN, RNN để mô hình hóa các mẫu phức tạp trong dữ liệu.
   - Factorization Machines (FM) và Field-aware Factorization Machines (FFM): Mở rộng MF để xử lý các đặc trưng phụ và tương tác giữa các đặc trưng.

3. **Tối ưu hóa siêu tham số**: 
   - Sử dụng tìm kiếm lưới hoặc tối ưu hóa Bayesian để tìm tham số tối ưu cho từng thuật toán và bộ dữ liệu.
   - Thử nghiệm với các lịch trình giảm tốc độ học khác nhau cho SGD và GLOCAL-K.
   - Tối ưu hóa tham số k và alpha cho GLOCAL-K để cân bằng giữa mô hình toàn cục và cục bộ.

4. **Đánh giá trên các chỉ số khác**: 
   - Precision, Recall, F1-score cho bài toán gợi ý top-N.
   - Normalized Discounted Cumulative Gain (NDCG) và Mean Average Precision (MAP) cho bài toán xếp hạng.
   - Diversity, Novelty, và Serendipity để đánh giá chất lượng gợi ý từ góc độ người dùng.

5. **Xử lý vấn đề cold-start**: 
   - Phát triển phương pháp xử lý người dùng mới hoặc mục tin mới, chẳng hạn như sử dụng thông tin nội dung hoặc kỹ thuật embedding.
   - Thử nghiệm với các phương pháp học chuyển giao (transfer learning) để áp dụng kiến thức từ miền nguồn sang miền đích.
   - Sử dụng kỹ thuật meta-learning để nhanh chóng thích ứng với người dùng mới hoặc mục tin mới.

6. **Tối ưu hóa hiệu suất tính toán**: 
   - Song song hóa và phân tán các thuật toán để xử lý dữ liệu lớn hơn.
   - Sử dụng kỹ thuật sampling và mini-batch để giảm thời gian huấn luyện.
   - Tối ưu hóa cấu trúc dữ liệu và thuật toán để giảm độ phức tạp tính toán.

## 6. Tài liệu tham khảo

1. Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. Computer, 42(8), 30-37.
2. Hu, Y., Koren, Y., & Volinsky, C. (2008). Collaborative filtering for implicit feedback datasets. In 2008 Eighth IEEE International Conference on Data Mining (pp. 263-272).
3. Zhou, Y., Wilkinson, D., Schreiber, R., & Pan, R. (2008). Large-scale parallel collaborative filtering for the netflix prize. In International conference on algorithmic applications in management (pp. 337-348).
4. Takács, G., Pilászy, I., Németh, B., & Tikk, D. (2009). Scalable collaborative filtering approaches for large recommender systems. Journal of machine learning research, 10(3).
5. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T. S. (2017). Neural collaborative filtering. In Proceedings of the 26th international conference on world wide web (pp. 173-182).
6. Rendle, S. (2010). Factorization machines. In 2010 IEEE International Conference on Data Mining (pp. 995-1000).
7. Liang, D., Altosaar, J., Charlin, L., & Blei, D. M. (2016). Factorization meets the item embedding: Regularizing matrix factorization with item co-occurrence. In Proceedings of the 10th ACM conference on recommender systems (pp. 59-66).