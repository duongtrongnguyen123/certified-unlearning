# Phụ lục: từ khoảng cách và nhiễu đến ε (và vì sao code báo ε ≈ 1 thay vì ≈ 7)

Ký hiệu: µ = phân phối của mô hình sau khi quên, ν = phân phối của mô hình huấn luyện lại. Mức lộ của một kết quả X: **L(X) = log[µ(X) / ν(X)]**.

**Bước 0 – Mục tiêu.** Chọn trước δ (bài gốc: 10⁻⁵) và tìm ε nhỏ nhất sao cho P(L > ε) ≤ δ. Điều này đủ để có (ε, δ)-unlearning.

**Vì sao Bước 0 đủ.** Định nghĩa (ε, δ): với mọi tập kết quả S, P_µ(S) ≤ e^ε·P_ν(S) + δ. Chia S theo L ≤ ε ("lành") và L > ε ("xấu"):
P_µ(S lành) ≤ e^ε·P_ν(S lành) ≤ e^ε·P_ν(S), vì từng kết quả lành có µ(x) ≤ e^ε·ν(x); và P_µ(S xấu) ≤ P_µ(L > ε) ≤ δ. Cộng lại được định nghĩa.
Làm tương tự với hai vai µ, ν đổi chỗ (Định lý A.9 đúng cho cả hai chiều). Đây là điều kiện đủ, hơi thận trọng.

**Bước 1 – Công cụ.** Phân kỳ Rényi bậc q > 1 (Koloskova et al., Definition A.5):
D_q = 1/(q−1) · log E_ν[(µ/ν)^q], viết lại theo mức lộ: E_µ[e^((q−1)L)] = e^((q−1)·D_q).

**Bước 2 – Đổi dạng.** Hàm mũ luôn tăng, nên P(L > ε) = P(e^((q−1)L) > e^((q−1)ε)).

**Bước 3 – Markov.** P(e^((q−1)L) > e^((q−1)ε)) ≤ E[e^((q−1)L)] / e^((q−1)ε) = e^((q−1)(D_q − ε)).

**Bước 4 – Giải theo ε.** e^((q−1)(D_q − ε)) ≤ δ khi và chỉ khi ε ≥ D_q + log(1/δ)/(q − 1).

**Bước 5 – Định lý A.9.** D_q ≤ q·ρ với mọi q ≥ 1, trong đó ρ = khoảng cách² / (2 × nhiễu tổng²). Vậy ε(q) = q·ρ + log(1/δ)/(q − 1).

**Bước 6 – Chọn q.** Bước 4 đúng với mọi q, nên ε = min theo q của [q·ρ + log(1/δ)/(q − 1)]. Số hạng đầu tăng theo q, số hạng sau giảm theo q, nên luôn có một điểm cân bằng.

**Bước 7 – Số của bài gốc.** ρ = 1, δ = 10⁻⁵: điểm cân bằng ở q ≈ 4,4, ε ≈ 7,8 (dùng cách đổi chặt hơn của Canonne et al. 2020, như trong code của tác giả: ε ≈ 7,1).

**Lỗi trong code** (`src/training/trainer.py`, dòng 856–863): code dùng ρ thay cho q·ρ ở Bước 5, nên ε(q) chỉ giảm theo q, Bước 6 chọn q lớn nhất (≈ 1000), và báo ε ≈ 1,004.
Muốn có ε = 1 thật thì cần ρ ≤ 0,031, tức nhiễu lớn hơn khoảng 5,7 lần.

**Đi ngược (thiết kế), δ = 10⁻⁵:**

| muốn ε | ρ tối đa | khoảng cách ÷ nhiễu tổng tối đa |
|---|---|---|
| 0,5 | 0,0085 | 0,13 |
| 1 | 0,031 | 0,25 |
| 2 | 0,11 | 0,47 |
| 7 | 1,0 | 1,41 |
