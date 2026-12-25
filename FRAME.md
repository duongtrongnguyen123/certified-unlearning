# Khung trình bày (bản nháp, cập nhật khi có kết quả)

**Câu hỏi lớn:** khi nói một mô hình "đã quên", ta phải so nó với cái gì, và khi nào các phương pháp đạt được điều đó?

**Thước đo chung cho mọi thí nghiệm:** so với mô hình *huấn luyện lại không có dữ liệu đó* (R), và so với chênh lệch giữa hai lần huấn luyện lại (R2 − R).

| # | Câu hỏi | Bài toán | Yếu tố thay đổi | Yếu tố giữ nguyên | Liên hệ tài liệu | Trạng thái |
|---|---|---|---|---|---|---|
| 1 | Bảo đảm của bài gốc có đúng không? | CIFAR-10, MNIST | lượng nhiễu | giao thức của tác giả | Koloskova 2025 (A.9); Dolgova & Stich 2026 | xong |
| 2 | Bài gốc có tận dụng mô hình cũ không? | CIFAR-10 | điểm xuất phát (cũ / chưa học) | số epoch | như trên | xong; kiểm tra lại với mạng lớn ở #4 |
| 3 | Quên vài mẫu: đúng/sai có đủ để kiểm tra không? | phép tính, ảnh | học vẹt / đã hiểu | tập xoá | Hayes 2024; Grokked unlearners 2025 | xong |
| 4 | Quên một lớp: "không đoán ra lớp đó" có phải đích đúng không? | CIFAR-10 | tỉ lệ xoá, số ảnh của lớp, cỡ mạng | tập xoá, epoch | 2604.08271, 2611.39710 (đã biết: bên trong vẫn còn); 2601.18650 | xong, 0,18 đến 45 triệu trọng số (Finding 43) |
| 5 | Dấu vết do cỡ mô hình hay do lượng dữ liệu? | phép tính + ảnh | hai yếu tố theo lưới | tập xoá, số bước học | 2503.08633, 2505.22601 | phép tính xong: dữ liệu quan trọng, cỡ mô hình thì không (khi học cùng số bước); ảnh xong: dữ liệu mạnh hơn cỡ mạng khoảng 9 lần |
| 5b | Cùng một người: điều suy ra được và điều không suy ra được thì "quên" khác nhau thế nào? | mô hình ngôn ngữ 0,5–3 tỉ trọng số | loại thông tin, số người xoá, cỡ mô hình | câu hỏi, số bước | TOFU (2401.06121) | xong (Finding 44): đích khác nhau theo loại thông tin; "tôi không biết" sai cả hai hướng |
| 6 | Có cách nào vừa chứng minh được vừa giữ mô hình? | mô hình một lớp | số mẫu xoá | độ chính xác đích | Guo 2020; Neel 2021 | xong |

**Đóng góp riêng có thể nêu (cần người hướng dẫn kiểm tra):** lỗi quy đổi ε trong code; đối chứng "mạng chưa học"; lưới cỡ mô hình × dữ liệu × tỉ lệ xoá, luôn so với huấn luyện lại.
**Không được nêu là mới:** "quên ở đầu ra nhưng bên trong còn nhớ"; "mô hình đã grok dễ quên hơn"; "bảo đảm không phụ thuộc điểm xuất phát".
