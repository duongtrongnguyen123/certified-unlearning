# Phần mô hình ngôn ngữ: tổng hợp (23/12/2026)
Nguồn: FINDINGS.md mục 44, 48–74; PROOFS.md mệnh đề 9, 10. Mô hình Qwen2.5 0.5B / 1.5B / 3B, adapter LoRA, người bịa và bình luận IMDB thật.

## Mạch chính
1. **Mục tiêu đúng là gì.** Mô hình huấn luyện lại quên sự kiện riêng (đoán mò 13–15%) nhưng vẫn giữ quy luật chung, chỉ cần còn 1 người thân (F48). Dạy tiếp thì giữ quá nhiều, dạy "tôi không biết" thì quên cả người không bị xoá và khi dạy lại 5 người thì bật lại 45–62%.
2. **Bảo đảm bằng cắt + nhiễu không giữ được mô hình cũ.** Adapter cũ chỉ có ích khi ε từ khoảng 4 triệu (F50). Tính nhiễu theo khoảng cách thật cũng không cứu: bỏ 1 trong 200 người đã làm adapter lệch 1,11 lần quãng đường đã học (F50, F56, F60); mạng ảnh cũng vậy (F49, F51, F55). Mệnh đề 9 cho giá phải trả.
3. **Vì sao: Mệnh đề 10.** Bước làm sạch không nhìn danh sách xoá thì phải quên cả người được giữ; ở ε = 1 giữ được tối đa 23% sự kiện riêng của bất kỳ ai (đã sửa ngày 25/12; chỉ đúng cho bước thêm nhiễu không dùng dữ liệu, xem PROOFS.md).
4. **Không có bảo đảm thì sao.** Co adapter là vặn nhỏ: ai có mô hình công khai vặn lại được 94–100% (F68); văn bản thật không chép lại được nữa mà vẫn bị nhận ra 100% (F66). Dạy lại phần giữ còn đánh thức phần đã xoá (F52, F57, F62). Lợi ích và dấu vết đi cùng nhau (F62, F63, F67).
5. **Phần lợi thế sạch là kỹ năng chung, không cần dữ liệu riêng.** Cho mô hình công khai luyện trên người khác rồi học phần giữ: 88% / 99% sau 80 / 160 bước, dấu vết 50%, ε = 0; ngang mô hình cũ đã làm sạch (84% / 98%, dấu vết 56–59%) (F69, F71). Ở 1.5B còn rõ hơn: 93% / 100%, dấu vết 50–51%, so với 77% / 99%, dấu vết 53–58% của mô hình cũ (F73).
   **Giới hạn của ý này:** chỉ đúng với sự kiện có mẫu câu cố định. Với văn bản thật, luyện trước gần như không giúp (23% so với 21% sau 4 lượt), mô hình cũ có lợi thế thật (33–72%) nhưng luôn bị nhận ra (87–100%). Bắt đầu lại từ mô hình công khai 8 lượt đã đạt 98%, dấu vết 49% (F74).
6. **Chỗ mà ε = 1 dùng được thật.** Giữ nguyên Qwen, chỉ huấn luyện lớp cuối (bài toán lồi): xoá 10% dữ liệu trong 100 đợt với tổng ε = 1, độ chính xác không giảm (90,0 / 91,9 / 92,4%) (F54, F59, F65).

## Một câu
Trong mọi thí nghiệm ở đây, phần có ích riêng của mô hình cũ luôn đi kèm dấu vết nhận ra được; bắt đầu lại từ mô hình công khai, huấn luyện ngắn hơn, cho kết quả gần bằng với ε = 0; bảo đảm chỉ rẻ khi phần học từ dữ liệu riêng là một bài toán ổn định.

## Đã đoán sai hoặc rút lại
- Mạng rộng thì gần nhau hơn (chỉ đúng với CNN, F55). Adam gây ra mất ổn định (F60). Adapter hẹp quên sạch hơn (do tốc độ học, F64). Nhiễu đổi hình dạng tốt hơn (F59). Gộp adapter theo quy luật co (F61). Người mới cũng đánh thức trí nhớ cũ (F57).
- Lợi thế 19 điểm ở F62 giảm còn 13 / 6 điểm khi mỗi bên được chọn tốc độ học tốt nhất (F63).

## Giới hạn
- Người bịa, câu ngắn, adapter LoRA; 2–4 lần chạy mỗi ô. Dấu vết đo bằng AUC là cận dưới: người dò giỏi hơn có thể thấy nhiều hơn.
- Mệnh đề 9 có một hằng số lấy từ thí nghiệm. Mệnh đề 10 chỉ nói về bước làm sạch không nhìn danh sách xoá; chưa tra kỹ tài liệu xem đã có ai phát biểu chưa.
- Lý thuyết ở mục 6 đã có (certified removal); phần thêm là con số trên đặc trưng của mô hình ngôn ngữ và việc xoá nhiều đợt.
