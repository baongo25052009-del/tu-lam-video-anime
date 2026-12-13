# Zero-Cost Anime Agent (100% 0 đồng vĩnh viễn)

Agent tự hành từ A→Z: **tự tìm anime hot → tự tải mọi nguồn web (Nyaa.si bất kể bản sạch/sub cứng/720p-1080p, Gofile, yt-dlp, trang web `.m3u8`/`.mp4`) → tự bóc softsub hoặc Whisper local → AI Gemini 3.5 Flash nhìn ảnh viết kịch bản tiếng Việt → lồng tiếng Ngọc Huyền 4.0 (hoặc Edge-TTS 0đ) → dựng 1080p30 0% lặp cảnh + thanh `--sub-bar` che luôn sub cứng gốc → AI Vision tự soi lỗi → tự đăng YouTube 1 phát tắt thông báo sub**.

## 1. Bật bộ não AI 0 đồng vĩnh viễn (không cần thẻ ngân hàng)

Tạo file `.env` trong `/home/antigravity/anime-agent/.env` (`chmod 600`) và dán ít nhất **1 key miễn phí** (dán càng nhiều provider, tự xoay vòng không bao giờ hết quota):

```env
# 1. Mạnh nhất + XEM ĐƯỢC ẢNH KHUNG HÌNH ANIME (Gemini 3.5 Flash / 3 Flash Preview / 3.5 Flash Lite)
# Có thể dán nhiều key từ nhiều Gmail cách nhau bằng dấu phẩy để nhân hạn mức ngày!
GEMINI_API_KEYS=key_gmail_1,key_gmail_2

# 2. Dự phòng siêu nhanh 14,400 req/ngày (0đ tại https://console.groq.com/keys)
GROQ_API_KEY=

# 3. Dự phòng 1 triệu token/ngày (0đ tại https://cloud.cerebras.ai)
CEREBRAS_API_KEY=

# 4. Dự phòng DeepSeek R1 / Qwen3 235B :free (0đ tại https://openrouter.ai/keys)
OPENROUTER_API_KEY=

# 5. Dự phòng GPT-4.1 / DeepSeek-R1 miễn phí (dùng GitHub Token miễn phí)
GITHUB_MODELS_TOKEN=

# 6. Chạy 100% offline không giới hạn (cài https://ollama.com trên máy PC có GPU)
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:14b
OLLAMA_VISION_MODEL=qwen2.5vl:7b
```

## 2. Lệnh dùng ngay

```bash
cd /home/antigravity/anime-agent

# Kiểm tra toàn bộ hệ thống & key 0đ
python3 agent.py doctor

# Tự săn top anime đang hot (AniList, 0 key)
python3 agent.py trending --limit 10

# Tìm nguồn tải anime (Nyaa.si, 0 key — ưu tiên 1080p, không có thì tự lấy bản sub/raw/720p bất kỳ)
python3 agent.py find "Solo Leveling" --ep 1

# Tự tải tập 1 đến 8 (hoặc đưa thẳng link Gofile / link web xem anime / magnet)
python3 agent.py download "Solo Leveling" --eps 1-8 --out ./downloads/solo

# Chạy trọn gói tự động từ tìm -> tải -> viết -> đọc -> dựng -> tự soi QA -> ghép Full
python3 agent.py run "Solo Leveling" --eps 1-8

# Hoặc chạy tự động kèm tự đăng YouTube 1 phát tắt thông báo lúc 09:00 sáng
python3 agent.py run "Solo Leveling" --eps 1-8 --upload --schedule-vn "2026-12-14 09:00"
```

## 3. Kho GitHub mã nguồn mở 0đ hay nhất để kết hợp (nếu cài trên máy cá nhân)
- **Tự tìm & tải anime web (IP nhà):** `pystardust/ani-cli`, `sdaqo/anipy-cli`
- **Tổng hợp 100+ API AI miễn phí cập nhật mỗi ngày:** `nejib1/Free-LLM`, `open-free-llm-api/awesome-freellm-apis`
- **Agent lập trình/tự hành mã nguồn mở 0đ:** `All-Hands-AI/OpenHands`, `anomalyco/opencode` (gắn key Gemini/Groq/Ollama 0đ vào chạy như Antigravity trên PC riêng!)
- **AI hiểu & dựng video mã nguồn mở:** `HKUDS/VideoAgent`, `FireRedTeam/FireRed-OpenStoryline`
