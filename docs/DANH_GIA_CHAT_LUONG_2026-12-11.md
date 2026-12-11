# Đánh giá chất lượng đầu ra — mốc 11/12/2026

Mốc đo này dùng để so sánh trước và sau mỗi đợt sửa. Phạm vi gồm 14 tài liệu đang có trong CSDL:
DOC_001–DOC_011 đã chạy đủ OCR, dịch và tổng thuật; DOC_014–DOC_016 mới qua OCR.

Mọi phép đo chỉ đọc dữ liệu, không gọi LLM hay dịch vụ trả phí. Phần số liệu sinh lại được bằng:

```bash
python scripts/quality_snapshot.py --out <thư_mục>        # snapshot.json + snapshot.md
python scripts/quality_snapshot.py --out <thư_mục> --docs DOC_007 --skip-search
```

**Lưu ý về thời điểm:** lúc 12:22 ngày 11/12, bản dịch của 8 tài liệu (DOC_002, DOC_004–DOC_009,
DOC_011) vừa được sửa: dịch lại các đơn vị còn sót và chuyển nhãn chú thích sang tiếng Việt. Vì vậy,
bảng bản dịch ghi cả hai mốc. Số "trước" được tính trên bản sao lưu ngay trước đợt sửa, số "nay" là
trạng thái hiện tại.

## 1. Cách đo

| Hạng mục | Định nghĩa |
|---|---|
| Trang trống | Trang không còn chữ hay số nào sau khi bỏ thẻ HTML/ghi chú. |
| Trang OCR lỗi | Trang chỉ có placeholder «OCR không đọc được», cộng với `quality_report.ocr_failures`. |
| Tỷ lệ chữ viết | Tỷ lệ chữ cái Latin, Kirin và Hán trên toàn bộ markdown các trang (đã bỏ công thức và thẻ). |
| Đơn vị chưa sang tiếng Việt | Đơn vị dịch có dưới 20% số từ mang dấu riêng của tiếng Việt. Không chấm các đơn vị là công thức, tài liệu tham khảo, tên riêng/cơ quan, URL/email, dòng mục lục, mã, hoặc có dưới 3 từ. Với nguồn tiếng Pháp, các chữ à â è é ê ô ù không tính là dấu tiếng Việt. |
| Dòng nguyên ngữ trong đơn vị đã dịch | Dòng có từ 6 từ trở lên vẫn ở ngôn ngữ nguồn, nằm trong một khối đã được tính là dịch (chế độ `block_based` gộp nhiều phần tử vào một khối). |
| Dòng mục lục nguyên ngữ | Mục lục bị loại khỏi chỉ số trên nên được đếm riêng theo từng dòng. |
| Đơn vị sót chữ Nga/Hán | Đơn vị đã dịch nhưng vẫn còn từ 3 cụm chữ Kirin/Hán trở lên. |
| Lệnh TeX lộ | Tên lệnh LaTeX hiện thành chữ trong văn bản thuần mà PDF bố cục in ra (`inline_math_to_plain`), không tính các lệnh vốn in đúng tên của chúng (`\sin`, `\max`, `\arctg`…). Đếm riêng cho bản dịch và cho văn bản OCR gốc. |
| Nhãn chú thích nguyên ngữ | Dòng mở đầu bằng Figure/Fig./Table/Рис./Таблица/Tableau… thay vì Hình/Bảng. |
| Bao phủ §2.2 | `coverage_ratio` trong báo cáo chất lượng tổng thuật. |
| Mục tiêu từ khóa / hướng NC | Tính theo `utils/digest_format.digest_targets(số trang)`. Số từ khóa là số §2.3 thực sự in ra, sau bộ lọc trùng thư mục và trùng tiêu đề chương. |
| Tìm kiếm | Mỗi tài liệu lấy 5 cụm 4 từ phân bố đều từ đầu đến cuối văn bản (khoảng 10%, 30%, 50%, 70% và 90%), rồi kiểm tra `GET /api/v2/search` có trả về đúng tài liệu đó không. Văn bản gốc và bản dịch được kiểm riêng. |

## 2. OCR

| Tài liệu | Ngôn ngữ | Trang | Trang trống | Trang OCR lỗi | Ký tự/trang | Latin / Kirin / Hán | `pages.ocr_quality` |
|---|---|---|---|---|---|---|---|
| DOC_001 | en | 73 | 0 | 0 | 1 897 | 100% / 0% / 0% | ok 45, text_layer 28 |
| DOC_002 | en | 460 | 15 | 0 | 1 310 | 99,9% / 0% / 0% | blank 15, ok 235, text_layer 210 |
| DOC_003 | en | 56 | 0 | 0 | 1 534 | 100% / 0% / 0% | ok 15, text_layer 41 |
| DOC_004 | ru | 91 | 0 | 0 | 1 655 | 3,7% / 96,3% / 0% | ok 91 |
| DOC_005 | fr | 187 | 0 | 0 | 1 822 | 100% / 0% / 0% | ok 186, text_layer 1 |
| DOC_006 | en | 185 | 0 | 0 | 813 | 100% / 0% / 0% | ok 174, text_layer 11 |
| DOC_007 | ru | 633 | 3 | 0 | 1 992 | 1,2% / 98,8% / 0% | empty_text 1, ok 168, text_layer 464 |
| DOC_008 | en | 516 | 4 | 0 | 2 661 | 100% / 0% / 0% | blank 3, ok 62, text_layer 451 |
| DOC_009 | en | 266 | 0 | 0 | 1 840 | 100% / 0% / 0% | ok 266 |
| DOC_010 | en | 478 | 2 | 0 | 2 666 | 99,9% / 0% / 0% | empty_text 1, ok 146, text_layer 331 |
| DOC_011 | en | 468 | 1 | 0 | 1 943 | 100% / 0% / 0% | empty_text 1, ok 67, text_layer 400 |
| DOC_014 | en | 19 | 0 | 0 | 4 026 | 99,9% / 0% / 0% | ok 3, text_layer 16 |
| DOC_015 | en | 14 | 0 | 0 | 3 252 | 99,8% / 0% / 0% | ok 4, text_layer 10 |
| DOC_016 | en | 15 | 0 | 0 | 2 939 | 100% / 0% / 0% | ok 2, text_layer 13 |

- Không trang nào chỉ còn placeholder lỗi. `ocr_failures` cũng rỗng ở cả 14 tài liệu.
- Nhật ký worker trích xuất của đợt chạy 02/12 ghi 17 lần OCR rơi vào vòng lặp ở lượt đầu. Trong số
  đó, 8 lần phải chuyển sang đọc theo dải ảnh, và cuối cùng không trang nào bị bỏ. Dòng log không ghi mã
  tài liệu, còn các tài liệu lại chạy song song, nên không quy được số ca thoái hoá hay số trang cứu được
  cho từng tài liệu. Cột `pages.ocr_quality` vừa được bổ sung và điền lại cho trang cũ, nhưng với trang cũ
  thì chưa có giá trị `recovered`/`degenerate`.
- 15 trang trống của DOC_002 là mặt trái trước đầu chương: lớp chữ của PDF chỉ có số trang và tiêu đề
  chạy, nên không mất nội dung.
- DOC_007 trang 391 có chú thích «Рис. 7.29. Регулятор с добавлением напряжения…» trong lớp chữ PDF,
  nhưng markdown chỉ còn `<!-- image -->`, tức là chú thích bị mất. Trang 210 cũng chỉ còn ảnh, các nhãn
  trục số không giữ được.
- Ở hai tài liệu tiếng Nga, phần chữ Latin (1–4%) là ký hiệu trong công thức và tên linh kiện, không phải
  lỗi nhận dạng ngôn ngữ.

## 3. Bản dịch

Ô có dạng `trước → nay` là những chỗ đổi sau đợt sửa lúc 12:22. DOC_001, DOC_003 và DOC_010 không nằm
trong đợt sửa này.

| Tài liệu | Chế độ | Đơn vị chấm | Chưa sang tiếng Việt | Dòng nguyên ngữ trong đơn vị đã dịch | Dòng mục lục nguyên ngữ | Đơn vị sót chữ Nga | Lệnh TeX lộ (dịch / OCR) | Nhãn chú thích nguyên ngữ | `degraded_units` |
|---|---|---|---|---|---|---|---|---|---|
| DOC_001 | block_based | 394 | 2 (0,5%) | 1 | 0/49 | 0 | 0 / 0 | 0/72 | NULL |
| DOC_002 | block_based | 2 196 | 2 (0,1%) | 4 | 6/710 | 0 | 3 / 3 | 32 → 12 /442 | NULL |
| DOC_003 | element_based | 222 | 3 (1,4%) | 0 | 0/0 | 0 | 0 / 0 | 0/30 | NULL |
| DOC_004 | block_based | 216 | 1 → 0 | 1 | 0/28 | 28 | 0 / 0 | 0/63 | NULL |
| DOC_005 | block_based | 803 | 1 → 0 | 1 | 16/291 | 0 | 1 / 1 | 11/305 | NULL |
| DOC_006 | block_based | 1 389 | 1 (0,1%) | 0 | 0/0 | 0 | 0 / 0 | 0/291 | NULL |
| DOC_007 | block_based | 2 022 | 2 → 1 | 0 | 24/247 | 80 | 4 / 14 | 1 → 0 /423 | NULL |
| DOC_008 | block_based | 2 889 | 11 → 3 | 3 | 90/491 | 0 | 5 / 5 | 18 → 1 /782 | NULL |
| DOC_009 | block_based | 675 | 0 | 2 | 2/179 | 0 | 0 / 0 | 5 → 0 /170 | NULL |
| DOC_010 | block_based | 1 921 | 3 (0,2%) | 11 | 0/0 | 0 | 18 / 18 | 0/517 | NULL |
| DOC_011 | block_based | 2 355 | 6 → 5 | 2 | 0/3 | 0 | 1 / 1 | 2 → 0 /626 | NULL |
| DOC_014–016 | chưa dịch | – | – | – | – | – | – | – | – |

Nhận xét:

- **Mức đơn vị gần như đã dịch hết.** Hiện còn 20 trên 15 082 đơn vị được chấm (0,13%) chưa sang tiếng
  Việt, giảm từ 24 xuống 12 ở các tài liệu nằm trong đợt sửa. Đọc tay 20 đơn vị còn lại thì khoảng 2/3 là
  tên người, địa chỉ hoặc danh sách cơ quan mà bộ lọc tên riêng chưa bắt được, cùng vài mảnh OCR vụn
  ("en cs sn", công thức mất dấu `$`). Phần còn sót thật sự là nhãn và chú giải ngắn: «Small driver Jitter»
  và «Threaded stud diodes/thyristors» ở DOC_008, «2 SCR - Thyristor bridge; SM - Switched Mode» ở DOC_011.
- **Mục lục là chỗ còn nguyên ngữ nhiều nhất,** và đợt sửa 12:22 không đụng tới. DOC_008 còn 90/491
  dòng (18%, các trang 8–10 và 16–18). DOC_007 còn 24/247 dòng tiếng Nga (trang 6 và 8, ví dụ
  «6.5.3. Тиристорно-конденсаторные регуляторы… 342», «Контрольные вопросы 329»). DOC_005 còn 16/291
  dòng tiếng Pháp (trang 11–13 và 16). Trong mỗi trường hợp, một khối mục lục được dịch một phần rồi bỏ dở
  giữa chừng.
- **Ký hiệu viết tắt tiếng Nga** vẫn còn trong 80 đơn vị của DOC_007 và 28 đơn vị của DOC_004. Ở DOC_004,
  294/342 cụm Kirin là chữ viết tắt từ 4 ký tự trở xuống (УК, АИТ, АИН, АВН, ПК, НПЧ…). Ở DOC_007,
  606/888 cụm Kirin như vậy (ЦФТП, СУ, ФИУ, ОБР, КПД…). Phần còn lại là tên tác giả, nhà xuất bản và các
  dòng mục lục nói trên. Người đọc tiếng Việt không giải được những ký hiệu này.
- **Lệnh TeX lộ:** bản dịch in lộ 32 tên lệnh. Ở tài liệu nào, số chỗ lộ trong bản dịch cũng không vượt
  số chỗ lộ trong văn bản OCR, nên lỗi bắt nguồn từ OCR và bộ chuyển công thức chứ không phải bước dịch. Chủ yếu
  là `\begin{array}`/`\begin{aligned}` nằm trong công thức inline, khiến PDF bố cục in ra
  "beginarray…endarray" (DOC_010: 18, DOC_008: 4). Ngoài ra có `\Conduction`, `\iad` (lệnh rác do OCR),
  `\overline`, `\pi` trong phân số lồng nhau, `\cup` và `\bar`. Riêng DOC_007, văn bản OCR có 14 chỗ lộ,
  bản dịch còn 4.
- **Nhãn chú thích:** DOC_002 còn 12 nhãn, đều là kiểu đánh số có chữ cái («Fig. P 1.14», «Figure D.11»,
  «Figure A.9») mà đợt sửa chưa bắt. DOC_005 còn 11 dòng, nằm trong danh mục hình ở trang 16 vẫn để
  nguyên tiếng Pháp. DOC_008 còn 1 trường hợp, là câu mở đầu bằng «Figure 7.5.17 cho thấy…».
- **`degraded_units` đang NULL ở cả 11 bản dịch.** Tuy vậy, log của đợt dịch lại lúc 12:22 ghi một đơn vị
  của DOC_011 bị trả về văn bản gốc sau khi thử lại. Cần kiểm tra lại đường ghi `degraded_units` khi dịch
  lại từng đơn vị.

## 4. Tổng thuật

| Tài liệu | Mục thiếu | Bao phủ §2.2 | Số mục §2.2 | Từ khóa in ra / mục tiêu (kho) | Hướng NC / mục tiêu | Termbase | Cảnh báo |
|---|---|---|---|---|---|---|---|
| DOC_001 | – | 100% | 8 | 10/10 (15) | 4/4 | 108 | §2.2 chia theo khối lượng |
| DOC_002 | – | 98,1% | 19 | 27/27 (40) | 12/12 | 170 | – |
| DOC_003 | §1 thư mục | 100% | 8 | **7/10** (15) | 4/4 | 49 | §1 thiếu tác giả/NXB/ISBN |
| DOC_004 | – | 97,8% | 6 | 10/10 (14) | 4/4 | 56 | – |
| DOC_005 | – | **68,1%** | 7 | 11/11 (16) | 5/5 | 88 | – |
| DOC_006 | – | 96,4% | 10 | **7/11** (16) | 5/5 | 56 | – |
| DOC_007 | – | 95,8% | 27 | 36/37 (56) | 15/15 | 141 | – |
| DOC_008 | – | 99,3% | 10 | 30/30 (44) | 13/13 | 173 | – |
| DOC_009 | – | 94,5% | 8 | 16/16 (24) | 7/7 | 93 | – |
| DOC_010 | – | 100% | 26 | 28/28 (41) | 12/12 | 144 | thể loại «kỷ yếu» do LLM đoán |
| DOC_011 | – | 99,2% | 22 | 28/28 (42) | 12/12 | 156 | – |
| DOC_014–016 | chưa chạy | – | – | – | – | – | – |

- **Thiếu từ khóa vì bộ lọc trùng tiêu đề chương.** Ở DOC_003, kho có 15 từ khóa nhưng
  `drop_heading_keywords` bỏ 8. Ở DOC_006, kho có 16 và bị bỏ 9. Những từ bị bỏ lại chính là thuật ngữ
  trung tâm của tài liệu: «Bộ nghịch lưu đa bậc (Multilevel Inverter)», «Bộ biến đổi Flyback (Flyback
  Converter)», «Bộ biến đổi tăng áp (Boost Converter)»… Với sách có tên chương là thuật ngữ, kho dự phòng
  (`keyword_pool_size`) không đủ để bù. DOC_007 cũng thiếu 1/37 vì lý do này.
- DOC_003 có §1 trống: `bibliographic_metadata` chỉ có nhan đề, không có tác giả, NXB hay ISBN.
- DOC_005 có độ bao phủ §2.2 thấp nhất, 68,1%, vẫn trên ngưỡng 60%. §2.2 gồm 7 mục với trung vị
  33,7 nghìn ký tự mỗi mục.
- DOC_001 không nhận diện được tiêu đề chương, nên §2.2 phải chia theo khối lượng nội dung.
- DOC_010 bị xếp vào thể loại «kỷ yếu» theo suy đoán của LLM, trong khi §2.1 vẫn viết theo dạng sách.
- Số hướng nghiên cứu đạt mục tiêu ở cả 11 tài liệu. Termbase có từ 49 đến 173 thuật ngữ.
- **Chấm theo đáp án:** `datasets/` và `E2E_Test/` không có tệp đáp án (gold) nào cho 14 tài liệu này.
  Các thư mục `E2E_Test/results*` là đầu ra của hệ thống ở những lần chạy trước, không phải đáp án. Vì vậy,
  `scripts/eval_digest_quality.py` chưa chạy được.

## 5. Tìm kiếm

| Phạm vi | Cụm thử | Tìm đúng tài liệu |
|---|---|---|
| Văn bản gốc (14 tài liệu × 5 cụm) | 70 | 70 |
| Bản dịch (11 tài liệu; riêng DOC_006 chỉ lấy được 4 cụm vì văn bản nhiều công thức) | 54 | 54 |

Không phát hiện lỗ hổng chỉ mục: cụm lấy ở cuối văn bản (khoảng 90%) vẫn tìm thấy ở mọi tài liệu,
kể cả sách hơn 600 trang. Mỗi cụm trả về trung vị 5 tài liệu, nhiều nhất 11, nên các cụm không duy nhất
nhưng tài liệu đích luôn có trong kết quả.

## 6. Điểm yếu cần xử lý (xếp theo mức ảnh hưởng)

1. **Mục lục dịch dở:** 138 dòng mục lục còn nguyên ngữ, gồm DOC_008 (90), DOC_007 (24), DOC_005 (16),
   DOC_002 (6) và DOC_009 (2). Mục lục là phần người đọc gặp đầu tiên, và đợt sửa đơn vị sót không xử lý tới.
2. **Chữ viết tắt tiếng Nga còn nguyên** trong 108 đơn vị của hai tài liệu tiếng Nga. Cần một quy ước
   riêng, ví dụ giải nghĩa ở lần xuất hiện đầu hoặc đưa vào termbase, vì đây không phải lỗi dịch từng câu.
3. **Bộ lọc trùng tiêu đề chương làm hụt §2.3** (DOC_003 7/10, DOC_006 7/11) và loại đúng những thuật ngữ
   cốt lõi. Nên giữ lại từ khóa trùng tiêu đề khi kho không đủ, hoặc lấy kho lớn hơn.
4. **Lệnh TeX lộ trong PDF:** 32 chỗ trên 6 tài liệu, chủ yếu do môi trường `array`/`aligned` trong công
   thức inline. Sửa trong bộ chuyển `inline_math_to_plain` sẽ có lợi cho cả bản xuất OCR lẫn bản dịch.
5. **Nhãn chú thích còn sót:** DOC_002 còn 12 nhãn đánh số có chữ cái (P, A, D), DOC_005 còn danh mục hình
   tiếng Pháp ở trang 16.
6. **Từng chỗ thiếu trong tổng thuật:** §1 của DOC_003 trống, §2.2 của DOC_001 chia theo khối lượng,
   DOC_005 chỉ bao phủ 68%, thể loại của DOC_010 cần xác nhận.
7. **Truy vết OCR theo tài liệu:** log thoái hoá không có mã tài liệu, còn `degraded_units` không phản ánh
   lần dịch lại từng đơn vị. Cả hai khiến mốc sau khó so với mốc này. Ngoài ra, chú thích hình trang 391 của
   DOC_007 bị mất ở bước OCR.
8. DOC_014–DOC_016 chưa được dịch và tổng thuật, nên chưa có số liệu ở hai hạng mục đó.

Số liệu thô: `snapshot.json` (trạng thái hiện tại) và `translation_before_trq_fix.json` (bản dịch trước
đợt sửa 12:22), lưu cùng thư mục với lần chạy mốc này.
