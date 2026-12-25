# Quên đúng nghĩa là gì, và các phương pháp có đạt được không?
Kiểm tra và mở rộng bài "Certified Unlearning for Neural Networks" (Koloskova et al., ICML 2025). Số liệu chi tiết: `FINDINGS.md`; chứng minh: `PROOFS.md`; hình: `figures/`.

## Luận điểm chính
**Quên đúng nghĩa là không phân biệt được với mô hình huấn luyện lại từ đầu mà không có dữ liệu đó.** Đo theo chuẩn này:
1. Cách *có chứng minh* của bài gốc đạt được chuẩn bằng cách **xoá sạch mô hình**, và code của họ báo bảo đảm mạnh hơn thực tế (ε ≈ 7 chứ không phải 1).
2. Các cách *nhanh* hoặc **còn để lại dấu vết**, hoặc **quên quá tay**; nhìn đúng/sai ở đầu ra không phát hiện được điều này.
3. Đích đúng **không cố định**: nó tuỳ vào loại thông tin (suy ra được hay không) và lượng dữ liệu còn lại.
4. Dấu vết chủ yếu do **lượng dữ liệu** quyết định, cỡ mô hình chỉ là phụ.
5. Chỉ với mô hình **một lớp** mới vừa có chứng minh vừa giữ được mô hình, và cũng gần như không rẻ hơn huấn luyện lại.

Quy tắc chung của mọi thí nghiệm: luôn so với mô hình huấn luyện lại (R), và so cả với chênh lệch giữa hai lần huấn luyện lại (R2 − R), để biết thế nào là "khác biệt thật".

---

## Phần 0. Khung tổng quát
*Đây là cách nhìn để xâu chuỗi các kết quả, chưa phải định lý. Riêng Nguyên lý 3 có chứng minh.*

Những gì mô hình biết về một mẫu dữ liệu x gồm hai phần:
- **Phần chung:** suy ra được từ dữ liệu còn lại (quy luật cộng, hình dạng con mèo, "họ Varrick thuộc hội Summit").
- **Phần riêng:** chỉ có nhờ đã thấy chính x (độ tự tin thừa, chi tiết ngẫu nhiên, nơi ở của một người bịa).

**Quên đúng nghĩa = xoá Phần riêng, giữ Phần chung.** Mô hình huấn luyện lại (R) là mô hình chỉ có Phần chung, nên mọi phép đo đều so với R.

| | giữ Phần chung | mất Phần chung |
|---|---|---|
| **xoá Phần riêng** | quên đúng (R; cách có chứng minh cho mô hình một lớp, Phần V) | xoá sạch (bài gốc: thu nhỏ + nhiễu, Phần I) |
| **còn Phần riêng** | chưa quên (học tiếp ít, làm lại lớp cuối; Phần II) | tệ nhất: vừa quên quá tay vừa còn nhớ (cấm nói tên lớp, dạy nhãn sai, "Tôi không biết"; Phần III) |

Bốn nguyên lý, mỗi phần sau kiểm chứng một nguyên lý bằng thí nghiệm:
1. **Đích là những gì suy ra được từ phần còn lại**, nên đích thay đổi theo tình huống (Phần III).
2. **Phần riêng nhỏ đi khi có nhiều dữ liệu và học lâu hơn**; cỡ mô hình chỉ là phụ (Phần IV).
3. **Mọi bảo đảm do một tỉ lệ quyết định: khoảng cách tới R ÷ nhiễu.** Biết chắc khoảng cách nhỏ thì giữ được mô hình (Phần V); không biết thì phải xoá sạch (Phần I).
4. **Kiểm tra chỉ thấy được những gì người quan sát thấy được** (Phần II, VI).

---

## Phần I. Bài gốc có làm được điều nó hứa không? (Nguyên lý 3)
Bài gốc hứa: quên có chứng minh với ε = 1, và rẻ hơn huấn luyện lại.

**1. Bảo đảm yếu hơn tuyên bố.** Định lý A.9 cho D_q ≤ q·ρ. Code (`trainer.py`, dòng 856–863) đổi sang ε nhưng quên nhân q, nên báo ε ≈ 1,004 trong khi đúng là **ε ≈ 7,1** (δ = 10⁻⁵). Nói cách khác: giữ ε = 1 thì δ thật khoảng 0,3–0,5 chứ không phải 10⁻⁵. Định lý đúng, code sai (Phụ lục A).
- Sửa cho đúng ε = 1 thì cần nhiễu gấp 5,7 lần. Khi đó trên CIFAR-10, phương pháp **chậm hơn** huấn luyện lại: sau 49 epoch đạt 47,5% so với 52,4%.
- Kiểm toán thực nghiệm (Finding 3): với nhiễu của bài, tấn công tốt nhất của mình không đo được gì (cận dưới ε = 0,00); giảm nhiễu 30 lần thì đo được ε ≥ 2,1, nên phép đo đủ nhạy. Khoảng cách thật giữa hai lần chạy nhỏ hơn mức xấu nhất trong chứng minh khoảng 30 lần (0,014 so với 0,42). Đo cho biết lộ *ít nhất* bao nhiêu, chứng minh cho biết *nhiều nhất*.

→ *Vì sao lại cần nhiều nhiễu đến vậy?*

**2. Muốn có chứng minh thì phải xoá sạch mô hình.** Bảo đảm chỉ phụ thuộc vào tỉ lệ *khoảng cách giữa hai mô hình ÷ nhiễu*. Muốn ε = 1, tỉ lệ này phải ≤ 0,25, nghĩa là nhiễu lớn hơn mô hình nhiều lần.
- Mình chứng minh được rằng bảo đảm nào không giả định gì về cách huấn luyện cũng phải như vậy: với ε = 1, mô hình sau khi quên giữ được tối đa khoảng 0,03 nats thông tin về mô hình cũ (Dolgova & Stich 2026 đã nêu ý tương tự).
- Đo được: độ chính xác về mức đoán mò (10%), hướng trọng số không còn liên quan đến mô hình cũ (độ giống nhau ≈ 0,00).

→ *Vậy lợi thế tốc độ mà bài báo báo cáo đến từ đâu?*

**3. Lợi thế đến từ điểm khởi đầu, không phải từ mô hình cũ.** Theo giao thức của tác giả, CIFAR-10, trung bình 6 lần chạy, số epoch để đạt 40 / 45 / 50 / 55% độ chính xác:

| khởi đầu | 40% | 45% | 50% | 55% |
|---|---|---|---|---|
| huấn luyện lại thông thường | 11,2 | 16,2 | 22,8 | 37,0 |
| phương pháp của bài (ε ≈ 7) | 9,7 | 13,8 | 20,7 | 33,7 |
| cùng phương pháp, trên mạng **chưa học gì** | 9,2 | 12,7 | 21,3 | 32,3 |
| huấn luyện lại, trọng số khởi đầu lớn gấp 3 | 6,0 | 10,8 | 17,7 | 29,7 |

- Nhanh hơn 9–15%, nhưng mạng chưa học gì cũng nhanh y như vậy, còn khởi đầu lớn hơn thì nhanh hơn nữa.
- Kiểm tra lại trên ResNet-18 từ 0,18 tới 45 triệu trọng số (Phần III): "thu nhỏ + nhiễu" không hơn mạng chưa học gì ở bất kỳ chỉ số nào.
- Trên mạng 224 nghìn trọng số (6 lần chạy, Finding 11) cũng vậy: phương pháp của bài ngang với đối chứng chưa học.
- Phần lớn khoảng cách giữa phương pháp và huấn luyện lại trong bài đến từ tốc độ học của baseline, phần còn lại từ điểm khởi đầu (Finding 5, 12). So sánh công bằng cần baseline được chỉnh tốt.

**Kết luận phần I:** cách có chứng minh *đạt* được việc quên bằng cách *bỏ* mô hình cũ. → *Vậy nếu không xoá sạch, các cách nhanh hơn có quên được không, và đo thế nào?*

---

## Phần II. Đo việc quên thế nào cho đúng? (Nguyên lý 4)

**4. Trông như hỏng không có nghĩa là đã quên.** Chỉ thu nhỏ (không thêm nhiễu): độ chính xác về 10%, nhưng nhân trọng số với một hằng số là lấy lại được 90%, kể cả lớp cần quên. Mô hình chưa từng học lớp đó thì lấy lại được 0%.
- Một tỉ lệ đoán trước được điều này (Finding 37): tỉ lệ tín hiệu ÷ nhiễu trên trọng số, tính từ các tham số công khai, dự đoán độ giống nhau với mô hình cũ với sai lệch dưới 0,008 trên cả 48 cấu hình. Cùng tỉ lệ đó quyết định bảo đảm ở Phần I.

**5. Các cách làm nhanh trên ảnh vẫn để lại dấu vết.** Tấn công membership (LiRA, 32 mô hình bóng, 5 lần chạy; 50% = không còn dấu vết):

| | CIFAR-10 | CIFAR-100 |
|---|---|---|
| trước khi quên | 56,2% | 62,2% |
| học tiếp 49 epoch trên phần còn lại | 53,9% | 54,7% |
| làm lại lớp cuối, giữ phần còn lại | 57,4% | 60,8% |
| chưa từng thấy dữ liệu (đích) | 50,2% | 49,8% |

Ở cả 5 lần chạy, mọi cách tắt đều nằm trên mức đích.
- Có chứng minh đi kèm (Mệnh đề 7): làm lại lớp cuối không thể quên tốt hơn phần đặc trưng được giữ lại bên dưới.
- Phép thử phải dùng mô hình *có* Phần riêng (Finding 6): trên hai mạng nhỏ của bài (4 nghìn và 20 nghìn trọng số), ngay cả mô hình **chưa quên gì** cũng cho membership 49,8% và 50,9% theo ngưỡng loss (LiRA trên MNIST: 51–53%). Ở đó "đã quên" và "chưa quên" gần như không phân biệt được, nên phép thử không nói lên nhiều.

**6. Đúng/sai không phải thước đo; phải nhìn độ tự tin.** Mạng học `a + b mod 59`, xoá 10% số cặp đã học (`figures/arith_grid_add.png`):
- Trước khi quên, trả lời đúng 100% cả cặp đã xoá lẫn cặp chưa thấy, nhưng vẫn nhận ra cặp đã xoá **93%** nhờ độ tự tin.
- Học tiếp 1.000 bước (khoảng 40% chi phí huấn luyện lại) thì còn 54%, mức đích là 51%. Trừ, nhân, XOR cho kết quả giống nhau.
- Ép trả lời sai thì làm hỏng luôn quy luật: cặp chưa thấy rơi từ 100% xuống 86%.

**Kết luận phần II:** phải so *hành vi và độ tự tin* với mô hình huấn luyện lại, không so với "trả lời sai". → *Nhưng mô hình huấn luyện lại làm gì thì tuỳ tình huống. Đích đúng là gì?*

---

## Phần III. Đích đúng phụ thuộc vào loại thông tin và dữ liệu còn lại (Nguyên lý 1)

**7. Thông tin suy ra được thì quên đúng nghĩa vẫn là trả lời đúng** (Phần II.6): mô hình huấn luyện lại vẫn tính đúng các cặp đã xoá. Mô hình đã hiểu quy luật thì giữ quy luật và ngoại lệ cùng lúc: dạy nó 1 + 3 = 5 thì nó nhận ngay, nhưng 3 + 1 vẫn bằng 4.

**8. Quên một lớp ảnh: đích tuỳ vào số ảnh còn lại** (CIFAR-10, ResNet-18 0,18–45 triệu trọng số, 5 lớp, 3 cỡ lớp, 3 tỉ lệ xoá; `figures/class_target.png`, `figures/class_methods.png`).

| số ảnh của lớp còn lại | 0 | 50 | 150 | 450 | 2.250 |
|---|---|---|---|---|---|
| mô hình huấn luyện lại vẫn nhận ra lớp đó (11,2 triệu) | 0% | 23% | 49% | 70% | 87% |

- Chỉ khi xoá hết, "không nhận ra lớp đó" mới là đích đúng. Xoá 90% một lớp 4.500 ảnh thì cấm nói tên lớp (0%) hay dạy nhãn sai (6%) là **quên quá tay**, vì đích là 70%.
- Kể cả xoá hết: các cách đó đều cho 0%, nhưng khi dạy lại lớp cuối với 50 ảnh mỗi lớp, chúng nhận ra lớp đó **hơn đích 18–23 điểm**. "Bên trong còn nhớ" đã có nhiều bài chỉ ra; phần mới ở đây là lưới cỡ lớp × tỉ lệ xoá × cỡ mạng, luôn so với huấn luyện lại.

**9. Cùng một người, hai loại thông tin có đích ngược nhau** (mô hình ngôn ngữ Qwen2.5 0,5 / 1,5 / 3 tỉ trọng số, 200 người bịa, xoá 40 người, 5 lần chạy):

| cách làm | thông tin ngẫu nhiên: trả lời đúng | thông tin ngẫu nhiên: đáp án thật xếp cao nhất | thông tin theo quy luật: trả lời đúng |
|---|---|---|---|
| huấn luyện lại (đích) | 14–15% | 10–11% | 100% |
| học tiếp trên người khác | 96–100% | 98–100% | 100% |
| dạy nói "Tôi không biết" | 0% (từ chối) | 44–52% | 0% (từ chối) |

"Tôi không biết" sai cả hai hướng: từ chối điều ai cũng suy ra được, mà vẫn nhớ điều cần quên. Nó còn từ chối nhầm câu hỏi về người chưa từng được nhắc tới (nhiều hơn đích 30–71 điểm phần trăm).

**Kết luận phần III:** không có một đích chung. Phải biết thông tin có suy ra được không, và còn lại bao nhiêu dữ liệu. → *Vậy điều gì quyết định dấu vết mạnh hay yếu?*

---

## Phần IV. Dấu vết do lượng dữ liệu quyết định, cỡ mô hình chỉ là phụ (Nguyên lý 2)

**10.** Hai lưới thiết kế trước (cỡ mô hình × lượng dữ liệu, mọi ô học cùng số bước):

| | gấp đôi số trọng số | gấp đôi dữ liệu |
|---|---|---|
| phép cộng (125 nghìn–2 triệu, 80 lần chạy) | không đổi (khoảng tin cậy chứa 0) | dấu vết giảm rõ rệt |
| ảnh (0,18–11,2 triệu, 80 lần chạy) | +0,65 điểm | **−5,7 điểm** |

- Ở những ô có cùng tỉ lệ *trọng số trên mỗi mẫu*, dấu vết vẫn giảm 2,5–3 lần khi cả hai cùng tăng, nên không phải chỉ tỉ lệ quyết định.
- Kết quả "mô hình to nhớ dai hơn" lúc đầu là do mô hình to học xong sớm nên bị dừng sớm. Khi cho học cùng số bước, tác động của cỡ mô hình biến mất (phép cộng) hoặc nhỏ đi rất nhiều (ảnh).
- Ngược lại, chứng minh kiểu bài gốc hưởng lợi rất ít từ việc có thêm dữ liệu, chỉ theo log (Finding 35): dấu vết thật mờ đi nhanh, nhưng bảo đảm thì không rẻ đi tương ứng.

→ *Biết đích, biết thước đo, biết cái gì quyết định dấu vết: vậy có cách nào vừa chứng minh vừa giữ mô hình không?*

---

## Phần V. Khi nào có được cả chứng minh lẫn mô hình? (Nguyên lý 3)

**11. Với mô hình một lớp: có, nhưng tiết kiệm ít.** Học tiếp tới gần điểm tối ưu (chỉ có một điểm tối ưu duy nhất) rồi thêm một chút nhiễu cố định (Định lý 10, chứng minh đầy đủ; ý tưởng đã có từ Guo 2020, Neel 2021). Độ chính xác mất tối đa 0,1 điểm (MNIST, CIFAR-10) và 0,2 điểm (CIFAR-100).

So với huấn luyện lại đến khi đủ chính xác (số lượt đọc dữ liệu, điều chuẩn λ = 1e-3):

| xoá | MNIST | CIFAR-10 | CIFAR-100 |
|---|---|---|---|
| 0,1% | rẻ hơn 1,3 lần | 1,6 lần | 1,6 lần |
| 1% | 1,1 lần | 1,5 lần | 1,6 lần |
| 10% | không rẻ hơn | 1,2 lần | 1,1 lần |

Với điều chuẩn mạnh hơn (λ = 1e-2): MNIST 1,3–1,8 lần, CIFAR-10 1,3–1,8 lần, CIFAR-100 không rẻ hơn (xoá 10% còn đắt hơn: 8 so với 5 lượt).

Mạng nhiều lớp có rất nhiều điểm tối ưu khác nhau, nên không chứng minh được rằng hai mô hình gần nhau. Đó là lý do bài gốc phải xoá sạch mô hình. Đây vẫn là câu hỏi mở.
- Bằng chứng (Finding 15, 16): xoá **một** mẫu trên mạng MNIST của bài thường chỉ làm trọng số lệch 0,5%, nhưng 1 trong 30 lần chạy lệch tới **77%** (nhảy sang "thung lũng" khác). Trên mạng 224 nghìn trọng số, xoá một mẫu không khác gì chạy lại với cùng dữ liệu (lệch 1,9% so với 1,8%).
- Mạng của bài sau khi huấn luyện cũng không co khoảng cách lại như mô hình một lớp (Finding 33), nên chứng minh ở mục 11 không dùng "cục bộ" được.
- Với mô hình một lớp, xoá cả một lớp vẫn làm được bằng vài bước Newton khi điều chuẩn đủ mạnh, còn điều chuẩn yếu thì 4 bước không đủ (Finding 20, chứng nhận kiểu Guo), nhưng tập xoá cùng một lớp hoặc được chọn có chủ đích làm mô hình lệch nhiều hơn hẳn tập ngẫu nhiên cùng cỡ (Finding 29). Xoá lớp khó hơn cả trong lý thuyết lẫn thực nghiệm (Phần III.8).

---

## Phần VI. Quên tới mức nào là đủ? (Nguyên lý 4)
Tuỳ người quan sát làm được gì:

| người quan sát thấy | phát hiện được | bỏ sót | ví dụ trong nghiên cứu này |
|---|---|---|---|
| chỉ câu trả lời | quên quá tay, từ chối lan sang chỗ khác | Phần riêng nằm trong độ tự tin | "Tôi không biết" từ chối cả người chưa từng được nhắc tới (III.9) |
| độ tự tin (xác suất) | Phần riêng qua membership | Phần riêng nằm trong đặc trưng | phép cộng: đúng 100% nhưng nhận ra 93% (II.6) |
| trọng số, hoặc dạy lại được | gần như tất cả | | xoá lớp: 0% nhưng dạy lại thì hơn đích 18–23 điểm (III.8) |
| chứng minh ε | đúng với mọi người quan sát | | cái giá: xoá sạch mô hình (Phần I) |

- Nếu chỉ lộ câu trả lời, che giấu có thể đủ, nhưng phải che sao cho *giống mô hình chưa từng học*; các cách hiện nay chưa làm được (quên quá tay, từ chối lan rộng).
- Nếu lộ xác suất hay trọng số (mô hình mở, bị rò rỉ, được tinh chỉnh tiếp) thì che giấu không đủ.
- Báo cáo này không khẳng định mức nào là bắt buộc; nó chỉ ra mức nào cần gì.

---

## Kết luận
| câu hỏi | trả lời | thí nghiệm |
|---|---|---|
| Bảo đảm của bài gốc có đúng không? | Code cho ε ≈ 7, không phải 1 | Phần I.1 |
| Có chứng minh mà vẫn giữ mô hình? | Không, với mạng nhiều lớp | Phần I.2, V |
| Mô hình cũ có giúp gì không? | Không, tới 45 triệu trọng số | Phần I.3, III.8 |
| Nhìn đúng/sai có đủ không? | Không, phải so độ tự tin với huấn luyện lại | Phần II |
| Đích đúng là gì? | Tuỳ loại thông tin và dữ liệu còn lại | Phần III |
| Điều gì quyết định dấu vết? | Lượng dữ liệu; cỡ mô hình là phụ | Phần IV |
| Quên tới mức nào là đủ? | Tuỳ người quan sát; chỉ chứng minh ε đúng với mọi trường hợp | Phần VI |

**Đã có người làm, không nêu là mới:** quên ở đầu ra nhưng bên trong còn nhớ; mô hình đã grok dễ quên hơn; bảo đảm không phụ thuộc điểm khởi đầu.
**Có thể là đóng góp riêng (cần thầy kiểm tra):** lỗi đổi ε trong code; đối chứng "mạng chưa học"; lưới cỡ lớp × tỉ lệ xoá × cỡ mạng; tách cỡ mô hình khỏi lượng dữ liệu; một người mang hai loại thông tin có đích ngược nhau.
**Giới hạn:** mạng và dữ liệu nhỏ hoặc vừa; mô hình ngôn ngữ dùng adapter và người bịa; phần lớn 3–5 lần chạy; toàn bộ do AI làm và AI kiểm tra, cần người có chuyên môn đọc lại chứng minh.

## Phụ lục
- A. Từ khoảng cách và nhiễu đến ε, và lỗi trong code: `report_appendix_epsilon.md`.
- B. Hai lỗi nhỏ trong bài: công thức (11) thừa ln 1,25 (sai khi T ≤ 3); Định lý 4.1 ghi phạm vi ε quá rộng (sai khi ε > 11). Chi tiết ở cuối `PROOFS.md`.
- C. Thiết kế viết trước khi chạy: `DESIGN_class.md`, `DESIGN_size_vs_data.md`, `DESIGN_lm.md`.
