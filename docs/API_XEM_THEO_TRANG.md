# Xem văn bản OCR và bản dịch theo từng trang: thay đổi API (10/12/2026)

Backend đã chạy trên máy chủ. Không đổi đường dẫn, không bỏ trường nào; chỉ thêm một tham số
truy vấn và hai trường trong phản hồi. Gọi như cũ (không có `page_from`) thì nội dung trả về
giữ nguyên.

## 1. Hai API

```
GET /api/v2/documents/{document_id}/text?preview_pages=N&page_from=K
GET /api/v2/documents/{document_id}/translations/{translation_id}?preview_pages=N&page_from=K
```

| Tham số | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `preview_pages` | số nguyên ≥ 1 | không có (trả toàn văn) | Số trang trả về |
| `page_from` (mới) | số nguyên ≥ 1 | `1` | Trang đầu tiên. Chỉ có tác dụng khi có `preview_pages` |

Có `preview_pages=N` thì API trả các trang `K … K+N-1`. Xem từng trang một: `preview_pages=1`,
`page_from` = số trang cần xem. `page_from` < 1 → 422.

## 2. Phản hồi

Các trường cũ giữ nguyên ý nghĩa:

- `/text`: `ocr_content`, `normalized_content` chỉ chứa các trang được yêu cầu.
- `/translations/{id}`: `translated_content` chỉ chứa các trang được yêu cầu.
- `total_pages`: tổng số trang của tài liệu (bản dịch theo phần tử: số trang lớn nhất có trong bản
  dịch; còn lại: số trang của tài liệu). `null` khi không xác định được.
- `truncated`: `true` khi phản hồi không phải toàn bộ tài liệu (gồm cả khi `page_from` > 1).

Trường mới (cả hai API):

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `page_from` | số nguyên | Trang đầu của phần trả về (bằng tham số `page_from`; không có `preview_pages` thì `1`) |
| `page_to` | số nguyên hoặc `null` | Trang cuối của phần trả về, đã cắt theo `total_pages`. `null` khi `page_from` vượt quá `total_pages` (hoặc khi trả toàn văn mà không biết `total_pages`) |

`page_from` vượt quá số trang không phải lỗi: trả 200, nội dung rỗng (`""`), `total_pages` đúng,
`page_to = null`, `truncated = true`.

Nhiều trang trong một phản hồi được nối bằng `\n\n---\n\n`. Văn bản cũ không có dấu ngắt trang
thì API cắt theo độ dài ký tự (khoảng 3000 ký tự/trang) và `page_from` dịch theo đó.

## 3. Ví dụ

```
GET /api/v2/documents/DOC_010/text?page_from=3&preview_pages=1
→ 200
{
  "document_id": "DOC_010",
  "ocr_content": "Powered by TCPDF (www.tcpdf.org)",
  "normalized_content": "Powered by TCPDF (www.tcpdf.org)",
  "truncated": true,
  "total_pages": 478,
  "page_from": 3,
  "page_to": 3
}

GET /api/v2/documents/DOC_010/translations/{translation_id}?page_from=500&preview_pages=1
→ 200
{
  "id": "…", "document_id": "DOC_010", "target_language": "vi",
  "translated_content": "",
  "translation_mode": "block_based", "status": "COMPLETED",
  "truncated": true,
  "total_pages": 478,
  "page_from": 500,
  "page_to": null,
  "created_at": "…", "updated_at": "…"
}
```

## 4. Xem một trang dạng file PDF (mới)

Trả đúng một trang, trông như trang đó trong file PDF tải xuống (ảnh, công thức, bảng, bố cục).
Phần văn bản ở mục 1–3 vẫn dùng được, ví dụ để sao chép.

```
GET /api/v2/documents/{document_id}/text/pages/{page}/view
GET /api/v2/documents/{document_id}/translations/{translation_id}/pages/{page}/view
```

| Tham số | Kiểu | Ý nghĩa |
|---|---|---|
| `page` (đường dẫn) | số nguyên ≥ 1 | Số trang, đánh số như `total_pages` ở mục 2 |

Không có tham số truy vấn.

- `/text/pages/{page}/view`: trang `page` của file PDF OCR tải xuống mặc định
  (`/text/download?format=pdf`, `pdf_mode=auto`, tức bản facsimile: trang gốc kèm lớp chữ ẩn).
- `/translations/{translation_id}/pages/{page}/view`: trang `page` của file PDF bản dịch tải
  xuống (`/translations/{id}/download?format=pdf`, bố cục `layout`).

Xác thực và quyền xem giống các API tải xuống: cần header `Authorization: Bearer <token>`.
Chủ tài liệu và ADMIN xem được; REVIEWER xem được tài liệu thuộc thư viện. Thẻ `iframe` không
gửi được header này, nên phải lấy trang bằng request có token (dạng Blob), rồi hiển thị qua
object URL (`blob:`). Chính sách CSP của trang web đã cho phép `frame-src 'self' blob:`.

### Phản hồi

`200`, `Content-Type: application/pdf`, `Content-Disposition: inline; filename="ocr_page_0120.pdf"`
(bản dịch: `translation_page_0120.pdf`). Nội dung là một file PDF có đúng 1 trang.

### Lỗi

| Mã | Khi nào |
|---|---|
| `401` | Thiếu token hoặc token hết hạn |
| `404` | Tài liệu không tồn tại hoặc không có quyền xem (hai trường hợp trả giống nhau) |
| `404` | Tài liệu chưa OCR; trang vượt quá số trang; bản dịch không tồn tại hoặc chưa xong (`status` khác `COMPLETED`) |
| `409` | Tài liệu không có bản xem theo trang: file gốc là Word (DOCX/DOC); văn bản OCR đã được thay bằng file tải lên; bản dịch dạng Word (`docx_inplace`) hoặc dạng văn bản (`tree`, `flat`). Khi đó dùng API văn bản ở mục 1 |
| `422` | `page` < 1 hoặc không phải số |

Body lỗi là JSON `{"detail": "…"}` như các API khác.

### Thời gian (đo trên sách 478 trang "Applications of Power Electronics")

- Khi file PDF đầy đủ đã có trong bộ nhớ đệm (bản dịch được dựng sẵn ngay khi dịch xong), API cắt
  một trang ra khỏi file: khoảng 0,05–0,07 giây mỗi trang, lần đầu và các lần sau như nhau.
- Khi chưa có file đầy đủ, API chỉ dựng riêng trang đó bằng cùng bộ dựng của file tải xuống,
  không dựng cả cuốn: OCR khoảng 0,05–0,07 giây; bản dịch 0,1–0,4 giây với trang thường, tới
  khoảng 5 giây với trang nhiều công thức/hình (trang 120).
- Trang lẻ không được lưu đệm riêng; mỗi request trả kết quả mới.
