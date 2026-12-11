# Phân quyền "Hiệu đính, phê duyệt": thay đổi API (10/12/2026)

Backend đã chạy trên máy chủ. Không đổi cấu trúc CSDL, không đổi đường dẫn cũ; chỉ thêm một
giá trị quyền, một API, và một số API nay trả 403 với quyền không phù hợp.

## 1. Tài khoản

`role` (trong `/auth/me`, `/auth/users`, và claim `role` của JWT) nay có ba giá trị:

| `group` | `role` | Ý nghĩa |
|---|---|---|
| `LIBRARY` | `MEMBER` | Người tổng thuật |
| `LIBRARY` | `REVIEWER` | Người hiệu đính, phê duyệt (mới) |
| `TEACHER` | `MEMBER` | Giảng viên |
| bất kỳ | `ADMIN` | Quản trị |

**API mới (chỉ ADMIN):**

```
PUT /api/v2/auth/users/{user_id}/role
{"role": "MEMBER" | "REVIEWER" | "ADMIN"}
→ 200 UserResponse
→ 400 REVIEWER cho tài khoản không thuộc nhóm LIBRARY, hoặc admin tự đổi quyền của mình
→ 404 không có người dùng
→ 422 giá trị role sai
```

**Quy tắc nghiệp vụ nhóm × quyền**

| Nhóm \ Quyền | MEMBER | REVIEWER (Hiệu đính, phê duyệt) | ADMIN |
|---|---|---|---|
| TEACHER (Giảng viên) | được | **không** | được |
| LIBRARY (Thư viện) | được | được | được |

**API (chỉ ADMIN): sửa người dùng khác, gồm cả nhóm và quyền**

```
PATCH /api/v2/auth/users/{user_id}
{"full_name": "...", "email": "...",
 "group": "TEACHER" | "LIBRARY",
 "role": "MEMBER" | "REVIEWER" | "ADMIN"}      (trường nào bỏ trống thì giữ nguyên)
→ 200 UserResponse (đã mang nhóm và quyền mới)
→ 400 email đã có người dùng; cặp nhóm × quyền sai (REVIEWER ngoài LIBRARY); tự đổi quyền của mình
→ 403 không phải ADMIN
→ 404 không có người dùng
→ 422 giá trị group / role sai
```

Nhóm và quyền được kiểm tra theo **kết quả sau khi sửa**, nên đổi trong một lần gọi:
- Giảng viên/MEMBER → Thư viện/REVIEWER: `{"group": "LIBRARY", "role": "REVIEWER"}`
- Thư viện/REVIEWER → Giảng viên/MEMBER: `{"group": "TEACHER", "role": "MEMBER"}`

**API (chỉ ADMIN): tạo tài khoản**

```
POST /api/v2/auth/users
{"username": "3-50 ký tự", "password": "8-72 ký tự", "full_name": "...", "email": "...",
 "group": "TEACHER" | "LIBRARY",          (mặc định TEACHER)
 "role": "MEMBER" | "REVIEWER" | "ADMIN"} (mặc định MEMBER)
→ 201 UserResponse — tài khoản ACTIVE ngay, không cần duyệt
→ 400 username/email đã có; REVIEWER ngoài LIBRARY
→ 403 không phải ADMIN
→ 422 thiếu trường hoặc sai độ dài, sai giá trị group / role
```

`POST /api/v2/auth/register`:
- **Không có token admin** (người dùng tự đăng ký): chỉ MEMBER, trạng thái chờ duyệt;
  gửi `role` khác MEMBER → 403.
- **Có token của ADMIN** (form "Tạo người dùng" trong Quản lý người dùng): tài khoản ACTIVE
  ngay, nhận đúng `group` / `role` gửi kèm (cùng quy tắc nhóm × quyền, sai → 400).

Người dùng tự sửa thông tin của mình vẫn dùng `PATCH /api/v2/auth/me` (`full_name`, `email`).

Claim `role` trong JWT giữ giá trị cũ đến khi người dùng đăng nhập lại; API đọc quyền từ CSDL
ở mỗi request.

## 2. Ai thấy tài liệu nào

Áp dụng cho `GET /documents`, `GET /documents/{id}` và mọi API con, `GET /search`, luồng SSE:

- `ADMIN`: tất cả.
- `REVIEWER`: tài liệu của mọi tài khoản nhóm `LIBRARY`, gồm cả tài liệu do phần mềm thư viện gửi
  sang. **Không** thấy tài liệu của giảng viên (404).
- `MEMBER`: tài liệu của mình (như cũ).

## 3. Ai được ghi

| API | MEMBER (chủ tài liệu) | REVIEWER | ADMIN |
|---|---|---|---|
| `PUT /documents/{id}/review` (duyệt / bỏ duyệt) | **403** (trước đây được) | ✓ | ✓ |
| `POST /documents/{id}/library-sync` | **403** (trước đây được) | ✓ | ✓ |
| `POST/PATCH /documents/{id}/digest`, `PUT .../digest/admin`, `.../digest/termbase`, `.../digest/kind` | ✓ | ✓ | ✓ |
| Mọi lệnh ghi khác dưới `/documents` (tải lên, chạy OCR/dịch/tổng thuật, tải lên bản thay thế, xóa, hủy…) | ✓ | **403** | ✓ |
| Mọi lệnh đọc, tải xuống | ✓ | ✓ | ✓ |

`library-sync` giữ điều kiện cũ: 409 nếu tài liệu chưa duyệt hoặc không đến từ phần mềm thư viện.

## 4. Khối "Thông tin quản trị CSDL" của bản tổng thuật

`GET .../digest` (và DOCX/PDF xuất ra, dữ liệu đồng bộ) tự điền khi tài liệu **đã duyệt**:

- `digest_admin.reviewer` ("Người tổng thuật") = họ tên chủ tài liệu (trống với tài liệu tích hợp)
- `digest_admin.reviewer_approved` ("Người hiệu đính, phê duyệt") = họ tên người duyệt
- `digest_admin.entry_date` ("Ngày nhập CSDL Học liệu số") = ngày duyệt, `dd/mm/yyyy`, giờ Việt Nam

Chưa duyệt hoặc bỏ duyệt thì ba trường này trống (bản nháp). Giá trị nhập tay qua
`PUT .../digest/admin` luôn được ưu tiên.
