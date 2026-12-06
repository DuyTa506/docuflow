# API: duyệt tài liệu, đồng bộ thư viện, sửa tổng thuật

Base URL: `/api/v2` (cùng origin với FE). Mọi request cần header
`Authorization: Bearer <access_token>` lấy từ `POST /api/v2/auth/login`.
Quyền: chủ tài liệu hoặc ADMIN; tài liệu của người khác trả về `404`.

## Tóm tắt

| Việc | Method | Đường dẫn |
|---|---|---|
| Xem trạng thái duyệt + đồng bộ | `GET` | `/documents/{id}/review` |
| Duyệt / bỏ duyệt | `PUT` | `/documents/{id}/review` |
| Đẩy sang thư viện | `POST` | `/documents/{id}/library-sync` |
| Sửa các trường tổng thuật | `PATCH` | `/documents/{id}/digest` |
| Xem tổng thuật (đã có) | `POST` | `/documents/{id}/digest` |

Danh sách (`GET /documents`), chi tiết (`GET /documents/{id}`) và tìm kiếm
(`GET /search`) nay có thêm các trường sau:

```json
{
  "display_title": "Engineer's Guide to Power Topologies (Hướng dẫn kỹ sư về các cấu trúc mạch công suất)",
  "review_status": "PENDING",
  "sync_status": "NOT_SYNCED",
  "library_record_id": null
}
```

- `display_title`: **tên sách** do tổng thuật đọc từ tài liệu, dạng «Tên gốc (Tên
  tiếng Việt)». FE hiển thị trường này thay cho `title`. Chưa chạy tổng thuật,
  hoặc tài liệu không có tên (vd. bản quét thiếu trang bìa), thì là `null` — FE
  hiển thị «Không có», **không** lấy tên file thay vào.
- `title` giữ nguyên như cũ: tên file bỏ đuôi (vd. `slyu036a`).
- Sửa tên sách: `PATCH .../digest` với `{"bibliographic": {"title_display": "..."}}`;
  danh sách cập nhật theo ngay.

## Trang đồng bộ: lọc tài liệu đã duyệt / đã đồng bộ

Không có endpoint riêng: danh sách và tìm kiếm nhận thêm 2 tham số lọc, nên trang
đồng bộ dùng lại đúng các tiêu chí tìm kiếm đang có.

| Tham số | Giá trị | |
|---|---|---|
| `review_status` | `APPROVED` \| `PENDING` | Trang đồng bộ luôn gửi `APPROVED` |
| `sync_status` | `SYNCED` \| `NOT_SYNCED` | Bỏ trống = tất cả; `SYNCED` = chỉ cái đã đồng bộ |

Giá trị khác 4 giá trị trên trả `422`.

```
# Chưa nhập từ khoá
GET /api/v2/documents?review_status=APPROVED                      # tất cả đã duyệt
GET /api/v2/documents?review_status=APPROVED&sync_status=SYNCED   # chỉ cái đã đồng bộ

# Có từ khoá — giữ nguyên search_in / language / page / limit như trang tìm kiếm
GET /api/v2/search?q=power&review_status=APPROVED
GET /api/v2/search?q=power&search_in=title,keywords&review_status=APPROVED&sync_status=SYNCED
```

Mỗi phần tử trả về như danh sách tài liệu (có `display_title`, `review_status`,
`sync_status`, `library_record_id`). Tìm theo `title` nay khớp cả tên sách
(`display_title`), không chỉ tên file.

## Trạng thái

| Trường | Giá trị | Ý nghĩa |
|---|---|---|
| `review_status` | `PENDING` | Chưa duyệt — kết quả AI (OCR, dịch, tổng thuật) mới là bản nháp |
| | `APPROVED` | Đã duyệt — tài liệu ổn, sẵn sàng đẩy sang thư viện |
| `sync_status` | `NOT_SYNCED` | Chưa đẩy sang thư viện |
| | `SYNCED` | Đã đẩy; `synced_at` là lần gần nhất |
| `library_record_id` | chuỗi / `null` | ID bản ghi bên thư viện. Đẩy lại thì **cập nhật** bản ghi này, không tạo mới |

Mỗi tài liệu chỉ có **một** cờ duyệt chung (không duyệt riêng OCR/dịch/tổng thuật).

## 1. Xem trạng thái

`GET /api/v2/documents/DOC_012/review`

```json
{
  "document_id": "DOC_012",
  "review_status": "APPROVED",
  "reviewed_by": "USR_003",
  "reviewed_at": "2026-12-02T10:15:00",
  "library_record_id": "LIB-2024-0042",
  "sync_status": "SYNCED",
  "synced_at": "2026-12-02T10:20:31"
}
```

## 2. Duyệt / bỏ duyệt

`PUT /api/v2/documents/DOC_012/review`

```json
{ "approved": true }
```

- `approved` bắt buộc, kiểu boolean (`true` duyệt, `false` bỏ duyệt).
- Trả về cùng dạng như mục 1.

| Mã | Khi nào |
|---|---|
| `200` | Thành công |
| `409` | Tài liệu chưa OCR xong (`processing_status` khác `EXTRACTED`) — `detail` có lý do |
| `422` | `approved` thiếu hoặc không phải boolean |
| `404` | Không có tài liệu / không có quyền |

## 3. Đẩy sang thư viện

`POST /api/v2/documents/DOC_012/library-sync` — không có body.

Ghi kết quả (thư mục, tóm tắt, chương, từ khoá, MARCXML, văn bản OCR, bản dịch)
vào CSDL thư viện. Thành công thì `sync_status` = `SYNCED`, `library_record_id`
= ID bên thư viện. Gọi lại (sau khi sửa tổng thuật) sẽ cập nhật đúng bản ghi cũ.

Trả về cùng dạng như mục 1.

| Mã | Khi nào |
|---|---|
| `200` | Đã ghi sang thư viện |
| `409` | Chưa duyệt, hoặc tài liệu không được gửi từ hệ thống thư viện |
| `503` | Máy chủ chưa cấu hình kết nối CSDL thư viện |
| `502` | Ghi sang thư viện thất bại (mất kết nối, sai quyền…) — thử lại được |

Lưu ý: tài liệu do hệ thống thư viện gửi qua API tích hợp, khi chạy xong mà
**chưa duyệt**, thì thư viện chỉ thấy tiến độ, chưa nhận nội dung. Sau khi duyệt,
FE gọi endpoint này để đẩy.

## 4. Sửa tổng thuật

`PATCH /api/v2/documents/DOC_012/digest`

Gửi **chỉ những trường cần sửa**. Trường dạng danh sách thì danh sách gửi lên
**thay toàn bộ** danh sách cũ, theo đúng thứ tự gửi. `bibliographic` và
`usage_scope` thì **gộp** theo từng khoá (khoá không gửi giữ nguyên).

```json
{
  "bibliographic": {
    "title_display": "Điều khiển số trong điện tử công suất (Digital Control in Power Electronics)",
    "authors": "S. Buso, P. Mattavelli",
    "publisher": "Morgan & Claypool",
    "year": "2006",
    "isbn": "978-1-59829-112-8",
    "doi": "",
    "pages": "159"
  },
  "abstract": "Tài liệu trình bày ...",
  "chapters": [
    { "number": 1, "title_vi": "Giới thiệu", "title_original": "Introduction", "content": "..." },
    { "number": 2, "title_vi": "Mô hình hoá", "title_original": "Modeling", "content": "..." }
  ],
  "keywords": [
    { "keyword": "digital control", "display": "Điều khiển số (Digital control)" },
    "PWM"
  ],
  "usage_scope": {
    "undergraduate": ["Kỹ thuật điện"],
    "master": ["Điện tử công suất"],
    "phd": [],
    "strong_research_groups": []
  },
  "research_directions": ["Điều khiển dự báo", "Bộ biến đổi DC-DC"]
}
```

| Trường | Kiểu | Ghi chú |
|---|---|---|
| `bibliographic` | object chuỗi | Khoá thường dùng: `title_display`, `authors`, `publisher`, `year`, `isbn`, `doi`, `pages` |
| `abstract` | string | Tóm tắt |
| `chapters` | mảng object | `number` bắt buộc; `title_vi`, `title_original`, `content` mặc định `""` |
| `keywords` | mảng | Phần tử là chuỗi, hoặc `{keyword, display}` (`display` = dạng song ngữ hiển thị) |
| `usage_scope` | object mảng chuỗi | Khoá: `undergraduate`, `master`, `phd`, `strong_research_groups` |
| `research_directions` | mảng chuỗi | Hướng nghiên cứu |

Thông tin quản trị (người tổng thuật, người duyệt, ngày nhập…) vẫn sửa qua
`PUT /documents/{id}/digest/admin` như cũ.

Phản hồi `200`: toàn bộ tổng thuật sau khi sửa (cùng dạng `POST .../digest`):

```json
{
  "document_id": "DOC_012",
  "title": "...",
  "source_language": "en",
  "original_filename": "...pdf",
  "bibliographic": { "...": "..." },
  "abstract": "...",
  "chapters": [ { "number": 1, "title_vi": "...", "title_original": "...", "content": "..." } ],
  "keywords": [ { "keyword": "...", "display": "...", "weight": 1.0 } ],
  "usage_scope": { "undergraduate": [], "master": [], "phd": [], "strong_research_groups": [] },
  "research_directions": [ { "direction_name": "...", "confidence": 1.0 } ],
  "digest_admin": { "reviewer": "", "reviewer_approved": "", "entry_date": "" },
  "missing": []
}
```

| Mã | Khi nào |
|---|---|
| `200` | Đã lưu; file tổng thuật tải về (`.../digest/download`) cũng cập nhật theo |
| `400` | Trường lạ hoặc sai kiểu — `detail` chỉ rõ trường nào, vd. `"keywords: Input should be a valid list"` |
| `404` | Không có tài liệu / không có quyền |

## Luồng gợi ý cho FE

1. Danh sách tài liệu: hiển thị `review_status`, `sync_status`.
2. Mở tài liệu → xem OCR / bản dịch / tổng thuật (`POST .../digest`).
3. Người duyệt sửa tổng thuật nếu cần → `PATCH .../digest`.
4. Ổn → `PUT .../review {"approved": true}`.
5. Đẩy sang thư viện → `POST .../library-sync`.
6. Sửa tiếp sau khi đã đẩy → `PATCH .../digest` rồi `POST .../library-sync` lần nữa (cập nhật bản ghi cũ).

Swagger đầy đủ: `http://<host>:8022/docs`.
