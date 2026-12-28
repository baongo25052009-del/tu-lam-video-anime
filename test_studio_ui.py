"""Browser regression suite (P0/P1/P2). All traffic, including GitHub writes, stays in a local fixture."""
import base64
import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent / "docs"
APP = "https://studio.invalid/"
FILM = "Sintel — Blender Foundation"
LINK = "https://archive.org/download/Sintel/sintel-2048-stereo.mp4"
MOVIES_P1 = [
    dict(
        title=dict(english=FILM, romaji="Sintel", native="シンテル"),
        id=42, episodes=1, status="FINISHED", popularity=90000, averageScore=84,
        studios=dict(nodes=[]), genres=["Fantasy"], coverImage=dict(large="./akame_avatar.jpg"),
    ),
    dict(
        title=dict(english="Re:ZERO -Starting Life in Another World- Season 4", romaji="Re:Zero kara Hajimeru Isekai Seikatsu 4th Season", native="リゼロ4期"),
        id=189046, episodes=19, status="RELEASING", popularity=120000, averageScore=88,
        nextAiringEpisode=dict(episode=13, airingAt=int(time.time()) + 86400),
        studios=dict(nodes=[]), genres=["Drama", "Fantasy"], coverImage=dict(large="./akame_kurumi_banner.jpg"),
    ),
    dict(
        title=dict(english="Black Clover Season 2", romaji="Black Clover 2nd Season", native="ブラッククローバー2期"),
        id=200002, episodes=12, status="FINISHED", popularity=110000, averageScore=82,
        studios=dict(nodes=[]), genres=["Action"], coverImage=dict(large="./akame_avatar.jpg"),
    ),
]
MOVIES_P2 = [
    # Intentional duplicate id=42 to verify catalog page deduplication!
    MOVIES_P1[0],
    dict(
        title=dict(english="Even the Student Council Has Its Holes!", romaji="Seitokai ni mo Ana wa Aru!", native="生徒会にも穴はある！"),
        id=191122, episodes=11, status="FINISHED", popularity=75000, averageScore=79,
        studios=dict(nodes=[]), genres=["Comedy"], coverImage=dict(large="./akame_kurumi_banner.jpg"),
    ),
]

MIXED_HISTORY = [
    {
        "id": "h_priv", "anime": "Re:ZERO Season 4", "ep_range": "Tập 1–12", "duration_min": 58,
        "privacy": "private", "youtube_id": "YT_PRIV_001", "youtube_url": "https://youtu.be/YT_PRIV_001",
        "studio_url": "https://studio.youtube.com/video/YT_PRIV_001/edit",
        "channel_title": "akame review", "created_at": "18:00 21/12/2026",
        "copyright": {
            "verdict": "needs_studio_check",
            "label": "Đã xử lý trên YouTube · Cần xem mục Kiểm tra trong Studio",
            "checked_at_vn": "18:05 21/12/2026",
        },
    },
    {
        "id": "h_pub", "anime": "Terror Man", "ep_range": "Tập 1–8", "duration_min": 42,
        "privacy": "public", "youtube_id": "YT_PUB_0001", "youtube_url": "https://youtu.be/YT_PUB_0001",
        "studio_url": "https://studio.youtube.com/video/YT_PUB_0001/edit",
        "channel_title": "akame review", "created_at": "19:00 18/12/2026",
        "copyright": {
            "verdict": "region_restricted",
            "label": "Giới hạn lãnh thổ: chỉ xem được ở 1 vùng (có Việt Nam)",
            "checked_at_vn": "19:10 18/12/2026",
        },
    },
    {
        "id": "h_prev", "anime": "Firefly Wedding", "ep_range": "Tập 1–11", "duration_min": 52,
        "privacy": "preview", "created_at": "16:30 21/12/2026",
    },
    {
        "id": "h_rem1", "anime": "Removed Old 1", "ep_range": "Tập 1–6", "duration_min": 31,
        "privacy": "removed", "created_at": "10:00 10/12/2026",
    },
    {
        "id": "h_rem2", "anime": "Removed Old 2", "ep_range": "Tập 1–4", "duration_min": 21,
        "privacy": "removed", "created_at": "10:00 09/12/2026",
    },
]

_NOW_UTC = time.time()
_CREATED_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_NOW_UTC - 3600))
_EXPIRES_ISO = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_NOW_UTC + 7 * 86400))
ARTIFACTS_MOCK = [
    {
        "id": 9001, "name": "akame-preview-50770445027", "size_in_bytes": 52_000_000,
        "expired": False, "created_at": _CREATED_ISO, "expires_at": _EXPIRES_ISO,
        "workflow_run": {"id": 50770445027},
    },
    {
        "id": 9002, "name": "akame-rescue-50770427438", "size_in_bytes": 68_000_000,
        "expired": False, "created_at": _CREATED_ISO, "expires_at": _EXPIRES_ISO,
        "workflow_run": {"id": 50770427438},
    },
]


def _make_responder(sends, *, fail_mode=None, slow_ms=0):
    def respond(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(APP):
            resource = ROOT / (path[1:] or "index.html")
            return route.fulfill(path=resource) if resource.is_file() else route.abort()
        if slow_ms > 0 and "api.github.com" in req.url:
            time.sleep(slow_ms / 1000.0)
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        def reply(obj, status=200):
            route.fulfill(status=status, headers=headers, json=obj)
        if req.method == "OPTIONS":
            return reply({})
        if fail_mode == "offline" and ("api.github.com" in req.url or "raw.githubusercontent.com" in req.url):
            return route.abort("internetdisconnected")
        if "anilist.co" in req.url:
            body = req.post_data_json or {}
            page_no = int(((body.get("variables") or {}).get("page")) or 1)
            if page_no == 1:
                return reply({"data": {"Page": {"pageInfo": {"hasNextPage": True}, "media": MOVIES_P1}}})
            return reply({"data": {"Page": {"pageInfo": {"hasNextPage": False}, "media": MOVIES_P2}}})
        if path.endswith("studio_config.json"):
            return reply({"auto_upload": True, "auto_pick_mode": False, "ep_count": 8})
        if path.endswith("copyright_blacklist.json"):
            return reply([{"anime": "Black Clover Season 2", "reason": "Giới hạn lãnh thổ JP (cảnh báo lịch sử)"}])
        if path.endswith("done_history.json"):
            return reply(MIXED_HISTORY)
        if path.endswith("tracked_series.json"):
            return reply([
                {
                    "anime": "Black Clover Season 2", "done_eps": [1, 2, 3, 4, 5, 6, 7, 8],
                    "done_up_to": 8, "missing_eps": [], "aired_episodes": 12, "total_episodes": 12,
                    "series_status": "FINISHED", "auto_follow": True,
                }
            ])
        if path.endswith("active_queue.json"):
            q = {
                "version": 3,
                "leases": [
                    {
                        "lease_id": "s2:50770427438:3",
                        "series_key": "anilist:189046",
                        "anilist_id": 189046,
                        "anime": "Re:ZERO -Starting Life in Another World- Season 4",
                        "aliases": ["Re:Zero kara Hajimeru Isekai Seikatsu 4th Season"],
                        "ep_start": 1, "ep_end": 19,
                        "server_id": "s2",
                        "owner_run_id": "50770427438",
                        "expires_at": int(time.time()) + 3600,
                    }
                ],
            }
            if "/contents/" in path:
                return reply({"content": base64.b64encode(json.dumps(q).encode()).decode()})
            return reply(q)
        if path.endswith("heal_status.json"):
            h = {
                "health": "healthy",
                "headline": "Hệ thống ổn định · YouTube (akame review) & AI sẵn sàng · Chế độ chỉ đăng riêng tư.",
                "checked_at": "18:05:00 21/12/2026",
                "checked_ts": int(time.time()) - 120,
                "youtube_ok": True,
                "youtube_channel": "akame review",
                "llm_ready": True,
                "llm_providers": ["gemini", "groq"],
                "roles": {
                    "coordinator": {"name": "Điều phối chống trùng", "status": "ok", "active_leases": 1},
                    "editorial_visual_qa": {"name": "Biên tập & QA hình", "status": "ok"},
                    "audio_asr_qa": {"name": "QA giọng & âm thanh", "status": "ok"},
                    "growth_analyst": {"name": "Phân tích tăng trưởng", "status": "scheduled"},
                },
                "actions_taken": ["Đã kiểm tra hàng đợi chung và 2 máy chủ — không phát hiện lỗi treo."],
                "audit_log": [
                    {"at": "18:00 21/12/2026", "role": "coordinator", "server": "s1", "anime": FILM, "action": "ghost_unlock", "root_cause": "Đã đối chiếu run_id"}
                ],
            }
            if "/contents/" in path:
                return reply({"content": base64.b64encode(json.dumps(h).encode()).decode()})
            return reply(h)
        if path.endswith("/dispatches"):
            sends.append((path, req.post_data_json["inputs"]))
            return route.fulfill(status=204, headers=headers)
        if path.endswith("/cancel"):
            sends.append(("CANCEL:" + path, {}))
            return route.fulfill(status=202, headers=headers)
        if req.headers.get("authorization") == "Bearer invalid":
            return reply({"message": "Bad credentials"}, 401)
        if path.endswith("/actions/workflows"):
            return reply({"workflows": [{"name": "test"}]})
        if path.endswith("/runs"):
            if fail_mode == "403":
                return reply({"message": "API rate limit exceeded"}, 403)
            if fail_mode == "429":
                return reply({"message": "Too Many Requests"}, 429)
            return reply({
                "workflow_runs": [{
                    "id": 42, "status": "completed", "conclusion": "failure",
                    "display_title": "Máy 1 · Sintel (Tập 1-1)", "html_url": "https://github.com/",
                }]
            })
        if path.endswith("_status.json"):
            data = {
                "run_id": "42", "status": "error", "source_verified": False, "downloaded_eps": 0,
                "found_eps": [], "total_eps": 1, "selected_start": 1, "selected_end": 1, "step": 1,
                "current_ep": 1, "publish_mode": "preview", "source_mode": "links", "anime": FILM,
                "updated_ts": int(time.time()) - (7200 if fail_mode == "stale" else 60),
                "updated_at": "17:00:00 21/12/2026",
                "logs": ["[17:00] Bắt đầu tải nguồn..."],
            }
            if path.endswith("s2_status.json"):
                data.update(
                    step=5, percent=72, source_verified=True, downloaded_eps=1, found_eps=[1],
                    source_mode="search", publish_mode="private", eta_sec=420,
                    error_detail="Tập 1: số khung hình khi xuất khác lịch cắt theo lời.",
                )
            if "/contents/" in path:
                return reply({"content": base64.b64encode(json.dumps(data).encode()).decode()})
            return reply(data)
        if path.endswith("/artifacts"):
            if fail_mode in ("403", "429"):
                return reply({"message": "Rate limited"}, int(fail_mode))
            return reply({"artifacts": ARTIFACTS_MOCK, "total_count": len(ARTIFACTS_MOCK)})
        if path.endswith(".json"):
            return reply([])
        return route.abort()
    return respond


def exercise_failure_modes(browser, width, fail_mode, block_storage=False):
    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=width < 650, is_mobile=width < 650)
    p = ctx.new_page()
    p.set_default_timeout(4500)
    errors, sends = [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    if block_storage:
        p.add_init_script("""for (const key of ["localStorage","sessionStorage"])
          Object.defineProperty(window, key, {get(){ throw Error("storage blocked") }});""")
    p.route("**/*", _make_responder(sends, fail_mode=fail_mode))
    p.goto(APP, wait_until="domcontentloaded")
    p.wait_for_selector("#view-home")
    assert p.evaluate("document.body.scrollWidth<=innerWidth+1"), f"overflow in fail_mode={fail_mode} width={width}"
    if fail_mode in ("403", "429", "offline"):
        p.wait_for_selector("#retryNet")
    if block_storage and fail_mode == "403":
        # Full offline-retry + bad key (401) + good key flow
        p.locator('[data-view="catalog"]:visible').first.click()
        p.wait_for_selector("#hotGrid [data-pick-title]")
        p.locator('[data-view="sources"]:visible').first.click()
        p.locator("#mName").fill(FILM)
        p.locator("#mUrls").fill(LINK)
        p.locator("#btnRunMan").click()
        p.wait_for_selector("#pendingBox")
        p.locator("#inKey").fill("invalid")
        p.locator("#btnSaveKey").click()
        p.wait_for_function("""document.querySelector('#keyNote').textContent.includes("Chưa lưu")""")
        assert p.is_disabled("#pendingRun")
        p.locator("#inKey").fill("fixture")
        p.locator("#btnSaveKey").click()
        p.wait_for_function("!document.querySelector('#pendingRun').disabled")
        assert not sends
        p.locator("#pendingRun").click()
        p.wait_for_selector("#view-home")
        assert len(sends) == 1 and sends[0][1]["publish_mode"] == "preview" and sends[0][1]["urls"] == LINK
    assert not errors, errors
    print(f"{width} PASS error resilience mode={fail_mode} block_storage={block_storage}")
    ctx.close()


def exercise_full(browser, width, shot_path=None):
    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=width < 650, is_mobile=width < 650)
    p = ctx.new_page()
    p.set_default_timeout(4500)
    errors, sends = [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    p.route("**/*", _make_responder(sends))

    def go(name):
        if name == "home":
            p.goto(APP, wait_until="domcontentloaded")
        else:
            p.locator(f'[data-view="{name}"]:visible').first.click()
        p.wait_for_selector("#view-" + name)
        assert p.evaluate("document.body.scrollWidth<=innerWidth+1"), f"Horizontal overflow on {name} at {width}px"

    def choose(group, mode):
        p.locator(f'#{group}PubGroup [data-pub="{mode}"]').click()

    def fill(key, v):
        p.locator("#" + key).fill(v)

    def save(v):
        fill("inKey", v)
        p.locator("#btnSaveKey").click()

    go("home")
    p.wait_for_selector("#btnRetry1")
    p.wait_for_selector("#btnRetry2")

    # 1. Verify top "Tạo video" CTA, "Chỉ riêng tư" pills, clean facts, separated status
    assert p.locator("#btnCreateTop").is_visible(), "Top 'Tạo video' CTA must be visible"
    assert "Xem trước MP4" in p.inner_text("#p1PolicyPill")
    assert "Chỉ riêng tư" in p.inner_text("#p2PolicyPill")
    assert "1/1 tập" not in p.inner_text("#p1Facts")
    assert p.inner_text("#p2StatePill") == "Lượt trước bị lỗi"
    assert "Máy 2 đang rảnh" in p.inner_text("#p2MachineNote")
    assert "Ghép hình với lời đọc" in p.inner_text("#p2StepNow")
    assert "Đã cập nhật cách ghép" in p.inner_text("#p2Sub")
    assert p.locator("#healRoles").is_visible()

    if shot_path:
        p.screenshot(path=str(shot_path), full_page=False)

    # 2. Verify secondary menu + destructive confirmation modal (#confirmModal)
    p.locator("#moreMenu1 summary").click()
    p.locator("#btnDiscard1").click()
    p.wait_for_selector("#confirmModal:not(.hidden)")
    p.locator("#confirmCancel").click()
    assert not sends, "Canceling destructive confirmation modal must not dispatch any write"

    # 3. Retry prefill & range validation (9 -> 2)
    p.locator("#btnRetry2").click()
    assert p.input_value("#mSrv") == "cloud"
    assert not sends
    p.locator('[data-view="home"]:visible').first.click()
    p.locator("#btnRetry1").click()
    assert p.input_value("#mName") == FILM
    assert p.input_value("#mEnd") == "1"

    # Validate 9 -> 2 blocks submit and shows error under range
    fill("mUrls", "")
    fill("mStart", "9")
    fill("mEnd", "2")
    assert p.is_disabled("#btnRunMan"), "9->2 MUST disable Run button"
    assert p.locator("#manRangeErr").is_visible(), "9->2 MUST display range error"

    # Validate invalid / duplicate URLs
    fill("mName", "")
    assert p.is_disabled("#btnRunMan")
    fill("mUrls", "incorrect")
    assert p.is_disabled("#btnRunMan")
    fill("mUrls", LINK + "\n" + LINK)
    assert p.is_disabled("#btnRunMan")

    # Safe publish modes: golden_hour (private test -> VN golden hour), private, and preview exist (NO blind public!)
    assert p.locator('#manPubGroup [data-pub="golden_hour"]').count() == 1
    assert p.locator('#manPubGroup [data-pub="public"]').count() == 0
    assert p.locator('#manPubGroup [data-pub="private"]').count() == 1
    assert p.locator('#manPubGroup [data-pub="preview"]').count() == 1

    # Save pending job while disconnected, connect key, then execute
    fill("mName", FILM)
    fill("mUrls", LINK)
    fill("mStart", "9")
    assert p.input_value("#mEnd") == "9"
    p.locator("#btnRunMan").click()
    p.wait_for_selector("#pendingBox")
    save("fixture")
    p.wait_for_function("!document.querySelector('#pendingRun').disabled")
    p.locator("#pendingRun").click()
    p.wait_for_selector("#view-home")
    assert len(sends) == 1 and sends[-1][1]["ep_end"] == "9"
    assert sends[-1][1]["urls"] == LINK and sends[-1][1]["auto_upload"] == "false"

    # 4. Catalog: Active queue badge (Máy 2 on Re:ZERO S4), Warning non-blocking, Dedupe on load more, Picker 9->2 + Open Progress
    go("catalog")
    p.wait_for_selector("#hotGrid [data-pick-title]")
    cat_text = p.inner_text("#hotGrid")
    assert "Đang dựng · Máy 2" in cat_text, f"Expected active queue badge for Máy 2 in catalog: {cat_text[:300]}"
    assert "Cảnh báo cũ" in cat_text, "Warning history should be visible without blocking"

    # Page 2 either auto-loads via IntersectionObserver sentinel or loads on clicking #btnLoadMoreCat
    if p.locator("#btnLoadMoreCat").is_visible():
        p.locator("#btnLoadMoreCat").click()
    p.wait_for_function("document.querySelectorAll('#hotGrid .poster-card').length === 4")
    assert "Even the Student Council" in p.inner_text("#hotGrid"), "Page 2 card must be appended without duplicating id=42"

    # Click active Re:ZERO S4 -> Picker MUST warn it's on Máy 2 & offer "Mở tiến độ"
    p.locator('#hotGrid [data-pick-title*="Re:ZERO"]').first.click()
    p.wait_for_selector("#pickModal:not(.hidden)")
    assert p.locator("#pickActiveWarn").is_visible()
    assert "Máy 2" in p.inner_text("#pickActiveText")
    assert p.locator('#pickPubGroup [data-pub="golden_hour"]').count() == 1
    assert p.locator('#pickPubGroup [data-pub="public"]').count() == 0

    # Test 9->2 inside Picker modal
    fill("pickStart", "9")
    fill("pickEnd", "2")
    assert p.is_disabled("#btnConfirmPick")
    assert p.locator("#pickRangeErr").is_visible()
    # Test "Mở tiến độ đang chạy" navigates to home
    p.locator("#btnOpenActiveProg").click()
    p.wait_for_selector("#view-home")

    # 5. Dispatch all 3 safe publish variants: golden_hour, private & preview on both manual and catalog picker
    for mode in ("golden_hour", "private", "preview"):
        for group in ("man", "pick"):
            go("home")
            p.wait_for_selector("#btnRetry1")
            if group == "man":
                go("sources")
                fill("mName", FILM)
                fill("mUrls", LINK)
                p.select_option("#mSrv", "cloud")
                button = "#btnRunMan"
            else:
                go("catalog")
                p.locator("#hotGrid [data-pick-title]").first.click()
                p.select_option("#pickSrv", "live")
                button = "#btnConfirmPick"
            choose(group, mode)
            count = len(sends)
            p.locator(button).click()
            p.wait_for_selector("#view-home")
            path, data = sends[-1]
            assert len(sends) == count + 1
            assert ("cloud_agent_1" in path) == (group == "pick")
            assert data["publish_mode"] == mode and data["auto_upload"] == str(mode != "preview").lower(), data
            assert data["anime"] == FILM
            assert data["urls"] == (LINK if group == "man" else "")

    # 6. Library ("Thư viện"): separate status counts, filters, truthful Studio text, akame-rescue-* + akame-preview-*
    go("videos")
    p.wait_for_selector("#libFilters [data-lib-filter]")
    # Must show BOTH akame-preview AND akame-rescue artifacts with VN expiry!
    p.wait_for_function('document.querySelector("#previewList").textContent.includes("akame-rescue")')
    prev_txt = p.inner_text("#previewList")
    assert "akame-preview" in prev_txt and "akame-rescue" in prev_txt
    assert "50770445027" in prev_txt and "50770427438" in prev_txt

    # Nav count MUST exclude the 2 removed items (only 3 active videos, not 5!)
    lib_filters_txt = p.inner_text("#libFilters")
    assert "Riêng tư" in lib_filters_txt and "Công khai" in lib_filters_txt and "Đã gỡ" in lib_filters_txt
    done_txt = p.inner_text("#doneList")
    assert "Sạch bản quyền" not in done_txt, "Must NEVER promise 'Sạch bản quyền'!"
    assert "Kiểm tra trong Studio" in done_txt

    # Filter to "Riêng tư" -> shows only Re:ZERO Season 4
    p.locator('#libFilters [data-lib-filter="private"]').click()
    priv_txt = p.inner_text("#doneList")
    assert "Re:ZERO Season 4" in priv_txt and "Removed Old 1" not in priv_txt
    # Filter to "Đã gỡ" -> shows removed items cleanly separated
    p.locator('#libFilters [data-lib-filter="removed"]').click()
    rem_txt = p.inner_text("#doneList")
    assert "Removed Old 1" in rem_txt and "Re:ZERO Season 4" not in rem_txt

    # 7. Settings view overflow + P0 policy callout check
    go("settings")
    assert "Chỉ đăng Riêng tư" in p.inner_text("#view-settings")
    assert not errors, errors
    print(f"{width} PASS full P0/P1/P2 mobile-first suite (0 overflow, private-only, queue, library, confirm modal)")
    ctx.close()


def exercise_truthfulness_dec21(browser, width=390):
    """Verify Dec 21 Item 4 truthfulness: historical golden_hour label, 429/503 AI status, real QA tiles, 0 private ytimg 404."""
    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=True, is_mobile=True)
    p = ctx.new_page()
    p.set_default_timeout(4500)
    errors, sends, requested_urls = [], [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    base_responder = _make_responder(sends)

    def custom_responder(route):
        req = route.request
        requested_urls.append(req.url)
        path = urlsplit(req.url).path
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        if req.method == "OPTIONS":
            return route.fulfill(status=200, headers=headers, json={})
        def _wrap(obj):
            if "/contents/" in path:
                return route.fulfill(status=200, headers=headers, json={"content": base64.b64encode(json.dumps(obj).encode()).decode()})
            return route.fulfill(status=200, headers=headers, json=obj)
        if path.endswith("s1_status.json"):
            st1 = {
                "run_id": "42", "status": "waiting_llm", "anime": "Re:ZERO -Starting Life in Another World- Season 4",
                "step": 3, "percent": 22, "current_ep": 1, "completed_eps": 0, "total_eps": 19,
                "selected_start": 1, "selected_end": 19, "source_verified": True, "downloaded_eps": 19,
                "found_eps": list(range(1, 20)), "publish_mode": "private", "source_mode": "search",
                "llm_state": "quota_exhausted", "retry_at_vn": "22:30 21/12/2026", "resumable": True,
                "updated_at": "21:24 21/12/2026", "error_detail": "HTTP 429 + 503 Gemini",
            }
            return _wrap(st1)
        if path.endswith("s2_status.json"):
            st2 = {
                "run_id": "42", "status": "error", "anime": "Even the Student Council Has Its Holes!",
                "step": 3, "percent": 22, "current_ep": 1, "completed_eps": 0, "total_eps": 11,
                "selected_start": 1, "selected_end": 11, "source_verified": True, "downloaded_eps": 11,
                "found_eps": list(range(1, 12)), "publish_mode": "golden_hour", "source_mode": "search",
                "updated_at": "21:21 21/12/2026", "error_detail": "HTTP 503 Service Unavailable",
            }
            return _wrap(st2)
        if path.endswith("heal_status.json"):
            h = {
                "health": "degraded",
                "headline": "Dịch vụ AI đang hết hạn mức (429) — dự kiến thử lại sau 22:30 21/12/2026.",
                "checked_at": "21:30 21/12/2026", "youtube_ok": True, "youtube_channel": "akame review",
                "llm_state": "quota_exhausted", "llm_ready": False, "llm_configured": True,
                "llm_providers": ["gemini"], "llm_retry_at_vn": "22:30 21/12/2026",
                "roles": {
                    "coordinator": {"status": "ok", "active_leases": 0},
                    "editorial_visual_qa": {"status": "not_run", "summary": "Chưa chạy QA hình ở lượt gần nhất"},
                    "audio_asr_qa": {"status": "not_run", "summary": "Chưa chạy QA âm thanh / ASR ở lượt gần nhất"},
                    "growth_analyst": {"schedule": "2 lần/tuần + chạy tay"},
                },
                "actions_taken": ["Tạm chờ AI hồi phục đến 22:30 21/12/2026."],
            }
            return _wrap(h)
        return base_responder(route)

    p.route("**/*", custom_responder)
    p.goto(APP, wait_until="domcontentloaded")
    p.wait_for_selector("#btnRetry2")
    p.wait_for_function("document.querySelector('#p1StatePill')?.textContent.includes('Chờ hạn mức AI')")
    p.wait_for_function("document.querySelector('#healFacts')?.textContent.includes('429')")

    # 1) golden_hour mode shown truthfully on Máy 2 (NOT mislabeled 'Chỉ riêng tư'!)
    assert "Test → Giờ vàng" in p.inner_text("#p2PolicyPill"), p.inner_text("#p2PolicyPill")
    assert "Test riêng tư → Đăng giờ vàng VN" in p.inner_text("#p2Facts"), p.inner_text("#p2Facts")
    # 2) waiting_llm shown truthfully on Máy 1 with retry_at_vn
    assert "Chờ hạn mức AI" in p.inner_text("#p1StatePill"), p.inner_text("#p1StatePill")
    assert "22:30 21/12/2026" in p.inner_text("#p1StepNow"), p.inner_text("#p1StepNow")
    facts = p.evaluate("""() => buildEpisodeFactsHtml({
        currentEp:0, completedEps:0, readyEps:7, selStart:1, selEnd:11, seriesTotal:12,
        sourceVerified:false, foundEps:[], missingEps:[], publishMode:"private", updatedAt:"", etaText:""
    })""")
    assert "7/11 tập" in facts and "0/11 tập" in facts and "Thiếu nguồn" not in facts, facts
    # 3) HealCard shows truthful 429 status + retry time + unverified QA tiles (NEVER 'Sẵn sàng' or 'So ASR'!)
    heal_facts = p.inner_text("#healFacts")
    heal_roles = p.inner_text("#healRoles")
    assert "Hết hạn mức (429)" in heal_facts and "22:30 21/12/2026" in heal_facts, heal_facts
    assert "AI sẵn sàng" not in heal_facts
    assert "Chưa chạy QA âm thanh / ASR" in heal_roles, heal_roles
    assert "So ASR · kiểm im lặng" not in heal_roles
    # 4) Library MUST NOT request i.ytimg.com for private YouTube video YT_PRIV_001 (0 private thumbnail 404s!)
    p.locator('[data-view="videos"]:visible').first.click()
    p.wait_for_selector("#doneList .vrow")
    priv_ytimg_hits = [u for u in requested_urls if "i.ytimg.com" in u and "YT_PRIV_001" in u]
    assert not priv_ytimg_hits, f"Private video thumbnail must NOT hit i.ytimg.com (404): {priv_ytimg_hits}"
    assert p.evaluate("document.body.scrollWidth<=innerWidth+1")
    assert not errors, errors
    print(f"{width} PASS Dec21 truthfulness suite (historical golden_hour, waiting_llm, 429 HealCard, real QA tiles, 0 private ytimg 404)")
    ctx.close()


def exercise_dec22_auth_draft_and_spaced_resume(browser, width=390):
    """Verify Dec 22 fixes: 401 never masked behind 429, draft vs episodes, earliest vs scheduled retry, retry cap, spaced Resume dedupe."""
    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=True, is_mobile=True)
    p = ctx.new_page()
    p.set_default_timeout(4500)
    errors, sends = [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    base_responder = _make_responder(sends)

    # Phase 1: 401 auth_error on Máy 1 + 429 draft-only with 2/2 exhausted retries on Máy 2
    def auth_draft_responder(route):
        req = route.request
        path = urlsplit(req.url).path
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        if req.method == "OPTIONS":
            return route.fulfill(status=200, headers=headers, json={})
        def _wrap(obj):
            if "/contents/" in path:
                return route.fulfill(status=200, headers=headers, json={"content": base64.b64encode(json.dumps(obj).encode()).decode()})
            return route.fulfill(status=200, headers=headers, json=obj)
        if path.endswith("s1_status.json"):
            return _wrap({
                "run_id": "42", "status": "waiting_llm", "anime": "Re:ZERO Season 4",
                "step": 1, "percent": 7, "current_ep": 0, "completed_eps": 0, "total_eps": 19,
                "selected_start": 1, "selected_end": 19, "source_verified": False,
                "publish_mode": "private", "source_mode": "search",
                # Simulate legacy b41e944 record where stale quota_exhausted + 14:59:59 masked live HTTP 401!
                "llm_state": "quota_exhausted", "retry_at_vn": "14:59:59 22/12/2026",
                "error_summary": "Hết hạn mức AI — thử lại lúc 14:59:59",
                "checkpoint_verified": False, "draft_cache_saved": False, "resumable": False,
                "updated_at": "08:24 22/12/2026", "error_detail": "gemini:gemini-3.1-flash-lite#k1: HTTP 401 (ACCESS_TOKEN_TYPE_UNSUPPORTED)",
            })
        if path.endswith("s2_status.json"):
            return _wrap({
                "run_id": "42", "status": "waiting_llm", "anime": "Even the Student Council Has Its Holes!",
                "step": 3, "percent": 22, "current_ep": 1, "completed_eps": 0, "total_eps": 11,
                "selected_start": 1, "selected_end": 11, "source_verified": True, "downloaded_eps": 11,
                "found_eps": list(range(1, 12)), "publish_mode": "private", "source_mode": "search",
                "llm_state": "quota_exhausted", "llm_quota_scope": "day",
                "retry_at_vn": "14:59 22/12/2026", "earliest_retry_at_vn": "14:59 22/12/2026", "scheduled_retry_at_vn": "",
                "checkpoint_kind": "draft_only", "checkpoint_verified": False, "draft_cache_saved": True, "resumable": False,
                "updated_at": "07:15 22/12/2026", "error_detail": "HTTP 429 quota_rpd_429",
            })
        if path.endswith("heal_status.json"):
            return _wrap({
                "health": "action_needed",
                "headline": "Lỗi xác thực khóa AI (HTTP 401) — không chờ đến chiều; cần kiểm tra hoặc thay GEMINI_API_KEY trong GitHub Secrets.",
                "checked_at": "08:46 22/12/2026", "youtube_ok": True, "youtube_channel": "akame review",
                "llm_state": "auth_error", "llm_ready": False, "llm_configured": True, "llm_providers": ["gemini"],
                "llm_key_states": {"gemini#k1": {"state": "auth_error"}},
                "llm_key_hygiene": [{"slot": "gemini#k1", "key_kind": "aq_auth", "format_ok": True, "had_whitespace": False}],
                "llm_detail": "gemini:gemini-3.1-flash-lite#k1: HTTP 401 (ACCESS_TOKEN_TYPE_UNSUPPORTED)",
                "earliest_retry_at_vn": "", "scheduled_retry_at_vn": "",
                "servers": {
                    "s2": {
                        "anime": "Even the Student Council Has Its Holes!",
                        "retries_used": 2, "retries_max": 2, "retries_exhausted": True,
                        "earliest_retry_at_vn": "14:59 22/12/2026", "scheduled_retry_at_vn": "",
                    }
                },
                "roles": {"coordinator": {"status": "ok", "active_leases": 0}},
                "actions_taken": ["Phát hiện lỗi xác thực khóa AI HTTP 401."],
            })
        return base_responder(route)

    p.route("**/*", auth_draft_responder)
    p.goto(APP, wait_until="domcontentloaded")
    p.wait_for_function("document.querySelector('#p1StatePill')?.textContent.includes('401')")
    p.wait_for_function("document.querySelector('#healFacts')?.textContent.includes('401')")
    assert "Lỗi xác thực AI (401)" in p.inner_text("#p1StatePill")
    assert "14:59" not in p.inner_text("#p1StepNow"), "401 MUST NOT display stale 14:59 wait time!"
    assert "14:59" not in p.inner_text("#p1Facts"), "401 MUST NOT display stale 14:59 in facts!"
    assert "GitHub Secrets" in p.inner_text("#p1StepNow")
    assert "401" in p.inner_text("#p1Sub"), f"Expected 401 humanized sub, got {p.inner_text('#p1Sub')!r}"
    assert not p.locator("#btnResume1").is_visible()
    p2_facts = p.inner_text("#p2Facts")
    assert "Chỉ bản nháp (0 tập hoàn chỉnh)" in p2_facts, p2_facts
    assert "Sớm nhất thử lại" in p2_facts and "Chưa đặt lịch" in p2_facts, p2_facts
    assert "2/2 (đã hết lượt tự thử)" in p2_facts, p2_facts
    heal_txt = p.inner_text("#healFacts")
    assert "HTTP 401" in heal_txt and "gemini#k1: 401 sai khóa" in heal_txt and "ACCESS_TOKEN_TYPE_UNSUPPORTED" in heal_txt, heal_txt
    assert "Đã hết lượt tự thử (2/2)" in heal_txt, heal_txt
    assert p.evaluate("document.body.scrollWidth<=innerWidth+1")

    # Phase 2: Spaced Resume click dedupe across page reload
    p.unroute("**/*")
    sends.clear()
    def resume_responder(route):
        req = route.request
        path = urlsplit(req.url).path
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        if req.method == "OPTIONS":
            return route.fulfill(status=200, headers=headers, json={})
        def _wrap(obj):
            if "/contents/" in path:
                return route.fulfill(status=200, headers=headers, json={"content": base64.b64encode(json.dumps(obj).encode()).decode()})
            return route.fulfill(status=200, headers=headers, json=obj)
        if path.endswith("/runs"):
            return route.fulfill(status=200, headers=headers, json={
                "workflow_runs": [{
                    "id": 55001, "status": "completed", "conclusion": "success",
                    "display_title": "Máy 1 · Bài thử 11 tập (Tập 1-11)", "html_url": "https://github.com/",
                }]
            })
        if path.endswith("s1_status.json"):
            return _wrap({
                "run_id": "55001", "status": "checkpoint_paused", "anime": "Bài thử 11 tập",
                "step": 5, "percent": 58, "current_ep": 7, "completed_eps": 6, "total_eps": 11,
                "selected_start": 1, "selected_end": 11, "source_verified": True, "downloaded_eps": 11,
                "found_eps": list(range(1, 12)), "done_eps": [1, 2, 3, 4, 5, 6],
                "publish_mode": "private", "source_mode": "search",
                "checkpoint_kind": "episodes", "checkpoint_verified": True, "resumable": True,
                "updated_at": "08:00 22/12/2026",
            })
        if path.endswith("active_queue.json"):
            return _wrap({"version": 1, "leases": []})
        return base_responder(route)

    p.route("**/*", resume_responder)
    p.goto(APP, wait_until="domcontentloaded")
    p.locator('[data-view="settings"]:visible').first.click()
    p.locator("#inKey").fill("fixture")
    p.locator("#btnSaveKey").click()
    p.wait_for_selector("#btnClearKey:visible")
    p.locator('[data-view="home"]:visible').first.click()
    p.wait_for_selector("#btnResume1:visible")
    assert "6 tập hoàn chỉnh" in p.inner_text("#p1Facts")
    p.locator("#btnResume1").click()
    p.wait_for_function("document.querySelector('#btnResume1').classList.contains('hidden')")
    assert len(sends) == 1 and sends[0][1]["resume"] == "true", sends
    # Simulate a spaced click after full page reload while GitHub still hasn't updated s1_status.json!
    p.reload(wait_until="domcontentloaded")
    p.wait_for_selector("#p1MachineNote")
    assert not p.locator("#btnResume1").is_visible(), "Spaced Resume after reload MUST remain hidden for already-resumed run_id!"
    assert "Đã gửi lệnh tiếp tục" in p.inner_text("#p1MachineNote")
    assert len(sends) == 1, f"Must have strictly 1 dispatch, got {sends}"
    assert not errors, errors
    print(f"{width} PASS Dec22 suite (401 vs 429, draft vs episodes, earliest vs scheduled, 2/2 cap, spaced Resume dedupe)")
    ctx.close()


def exercise_dec22_fhd_gemini_keys_and_truthful_ui(browser, width=390):
    """Verify Dec 22 Wave 3: Full HD 1080p labels, RAM-only SealedBox Gemini Key Manager (decrypted in PyNaCl),
    run_outcomes.json badges, Asia/Ho_Chi_Minh times, verifying_cache phase, ETA fix, Black Clover S2 max cap,
    manual form active-lease conflict, Firefly tracked aired cap, stale YT processing, and stale Self-Heal drift."""
    from nacl.public import PrivateKey, SealedBox

    sk = PrivateKey.generate()
    pk_b64 = base64.b64encode(bytes(sk.public_key)).decode("ascii")
    TEST_GEMINI_KEY = "AQ.MockBackupKeyForSealedBoxTest_9876543210abcdef"
    RAM_ADMIN_TOK = "ghp_ram_only_secrets_token_never_persisted_999"

    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=True, is_mobile=True)
    p = ctx.new_page()
    p.set_default_timeout(5000)
    errors, sends = [], []
    secret_puts = []
    secret_dels = []
    cfg_puts = []
    p.on("pageerror", lambda err: errors.append(str(err)))
    base_responder = _make_responder(sends)

    stored_secrets = {
        "GEMINI_API_KEY": {"name": "GEMINI_API_KEY", "updated_at": "2026-12-22T09:00:00Z"},
    }
    studio_cfg_state = {"auto_upload": True, "auto_pick_mode": False, "ep_count": 8, "disabled_gemini_slots": []}

    def wave3_responder(route):
        req = route.request
        path = urlsplit(req.url).path
        auth = req.headers.get("authorization", "")
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,DELETE,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        if req.method == "OPTIONS":
            return route.fulfill(status=200, headers=headers, json={})

        def _reply(obj, status=200):
            return route.fulfill(status=status, headers=headers, json=obj)

        def _wrap(obj):
            if "/contents/" in path:
                return _reply({"sha": "cfgsha1", "content": base64.b64encode(json.dumps(obj).encode()).decode()})
            return _reply(obj)

        # Actions Secrets endpoints (403 for normal token, 200/201/204 for RAM admin token)
        if "/actions/secrets" in path:
            if auth != f"Bearer {RAM_ADMIN_TOK}":
                return _reply({"message": "Resource not accessible by personal access token"}, 403)
            if path.endswith("/actions/secrets/public-key"):
                return _reply({"key_id": "key_test_2026", "key": pk_b64})
            if path.endswith("/actions/secrets"):
                return _reply({"total_count": len(stored_secrets), "secrets": list(stored_secrets.values())})
            sec_name = path.rsplit("/", 1)[-1]
            if req.method == "PUT":
                body = req.post_data_json or {}
                secret_puts.append((sec_name, body))
                stored_secrets[sec_name] = {"name": sec_name, "updated_at": "2026-12-22T12:15:00Z"}
                return route.fulfill(status=201, headers=headers)
            if req.method == "DELETE":
                secret_dels.append(sec_name)
                stored_secrets.pop(sec_name, None)
                return route.fulfill(status=204, headers=headers)

        if path.endswith("studio_config.json"):
            if req.method == "PUT":
                body = req.post_data_json or {}
                decoded = json.loads(base64.b64decode(body["content"]).decode("utf-8"))
                cfg_puts.append(decoded)
                studio_cfg_state.update(decoded)
                return _reply({"content": {"sha": "cfgsha2"}})
            return _wrap(studio_cfg_state)

        if path.endswith("run_outcomes.json"):
            return _wrap({
                "version": 1,
                "runs": {
                    "50975510344:1": {"run_id": "50975510344", "attempt": 1, "outcome": "waiting_llm", "detail": "HTTP 503"},
                    "50932710058:1": {"run_id": "50932710058", "attempt": 1, "outcome": "skipped_cron", "detail": "4 lỗi/24h"},
                },
            })

        if path.endswith("/runs"):
            return _reply({
                "workflow_runs": [
                    {
                        "id": 51052963799, "run_attempt": 1, "status": "in_progress", "conclusion": None,
                        "created_at": "2026-12-22T12:05:00Z", "run_started_at": "2026-12-22T12:05:00Z",
                        "display_title": "Máy 1 · Second Prettiest Girl (Tập 1-12)", "html_url": "https://github.com/run/1",
                    },
                    {
                        "id": 50975510344, "run_attempt": 1, "status": "completed", "conclusion": "success",
                        "created_at": "2026-12-22T12:05:00Z",
                        "display_title": "Máy 1 · Second Prettiest Girl (Tập 1-12)", "html_url": "https://github.com/run/2",
                    },
                    {
                        "id": 50932710058, "run_attempt": 1, "status": "completed", "conclusion": "success",
                        "created_at": "2026-12-22T10:30:00Z",
                        "display_title": "Máy 2 · Firefly Wedding", "html_url": "https://github.com/run/3",
                    },
                ]
            })

        if path.endswith("s1_status.json"):
            return _wrap({
                "run_id": "51052963799", "status": "running", "anime": "Second Prettiest Girl",
                "step": 5, "percent": 48, "phase": "verifying_cache", "current_ep": 1,
                "completed_eps": 5, "verified_cached_eps": 5, "newly_built_eps": 0, "eta_sec": None,
                "total_eps": 12, "selected_start": 1, "selected_end": 12, "selected_total_eps": 12,
                "source_verified": True, "downloaded_eps": 5, "found_eps": [1, 2, 3, 4, 5],
                "publish_mode": "preview", "source_mode": "search",
                "updated_ts": int(time.time()), "updated_at": "19:15 22/12/2026",
            })

        if path.endswith("s2_status.json"):
            return _wrap({
                "run_id": "51052963799", "status": "error", "anime": "Firefly Wedding",
                "step": 3, "percent": 22, "current_ep": 1, "completed_eps": 0, "total_eps": 11,
                "selected_start": 1, "selected_end": 11, "source_verified": True, "downloaded_eps": 1,
                "publish_mode": "private", "source_mode": "search",
                "updated_ts": int(time.time()), "updated_at": "19:20 22/12/2026",
                "error_detail": "HTTP 503 overloaded",
            })

        if path.endswith("heal_status.json"):
            # Older "healthy" snapshot from 10 minutes ago — MUST NOT paint green over newer live s2 error!
            return _wrap({
                "health": "healthy", "headline": "Hệ thống ổn định", "checked_at": "19:00 22/12/2026",
                "checked_ts": int(time.time()) - 600, "youtube_ok": True, "youtube_channel": "akame review",
                "llm_state": "available", "llm_ready": True, "llm_providers": ["gemini"],
                "llm_key_states": {"gemini#k1": {"state": "available"}},
                "llm_key_hygiene": [{"slot": "gemini#k1", "source_env": "GEMINI_API_KEY", "key_fp": "525634a0"}],
                "cron_skip_details": [{"anime": "Firefly Wedding", "failures_24h": 4, "reopen_at_vn": "18:00 23/12/2026"}],
                "roles": {"coordinator": {"status": "ok", "active_leases": 1}},
            })

        if path.endswith("done_history.json"):
            return _reply([
                {
                    "id": "h_ff_ep1", "anime": "Firefly Wedding", "episodes": 1, "ep_range": "Tập 1",
                    "total_episodes": 12, "privacy": "preview", "created_at": "15/12/2026",
                },
                {
                    "id": "h_stale_yt", "anime": "Old Processing Anime", "episodes": 8, "ep_range": "Tập 1–8",
                    "privacy": "private", "youtube_id": "YT_STALE_15", "youtube_url": "https://youtu.be/YT_STALE_15",
                    "created_at": "15/12/2026",
                    "copyright": {"verdict": "processing", "checked_text": "18:00 15/12/2026"},
                },
            ])

        if path.endswith("tracked_series.json"):
            return _reply([
                {
                    "anime": "Firefly Wedding", "done_eps": list(range(1, 11)), "done_up_to": 10,
                    "aired_episodes": 10, "total_episodes": 12, "series_status": "RELEASING", "auto_follow": True,
                }
            ])

        return base_responder(route)

    p.route("**/*", wave3_responder)
    p.goto(APP, wait_until="domcontentloaded")
    p.wait_for_function("document.querySelector('#p1Facts')?.textContent.includes('Đang xác minh mốc')")

    # 1. Verify Full HD 1080p branding (NO 2K/1440p text anywhere in UI!)
    home_txt = p.inner_text("#view-home")
    assert "Full HD 1080p" in home_txt and "2K" not in home_txt and "1440p" not in home_txt, home_txt[:300]

    # 2. Verify verifying_cache phase (NOT "Đang dựng: Tập 1") + no bogus ETA jump
    p1_facts = p.inner_text("#p1Facts")
    assert "Đang xác minh mốc: Tập 1" in p1_facts, p1_facts
    assert "Đang dựng: Tập 1" not in p1_facts, p1_facts
    assert "Nguồn sẵn sàng:" in p1_facts and "gồm 5 tập mốc" in p1_facts, p1_facts
    assert "Ước tính còn" not in p1_facts, f"Should not compute bogus ETA from cached eps: {p1_facts}"

    # 3. Verify run_outcomes.json badges (NO fake "Hoàn thành") + Asia/Ho_Chi_Minh time (19:05, NOT 12:05!)
    p.locator("#s1RunsWrap summary").click()
    runs_txt = p.inner_text("#s1RunsList")
    assert "19:05" in runs_txt and "12:05" not in runs_txt, f"Expected VN time 19:05, got: {runs_txt}"
    assert "Tạm chờ AI" in runs_txt and "Bỏ qua (chống lặp / lịch)" in runs_txt, runs_txt
    assert "Hoàn thành" not in runs_txt, f"waiting_llm / skipped_cron MUST NOT show 'Hoàn thành': {runs_txt}"

    # 4. Verify stale green Self-Heal does NOT mask live Máy 2 error + shows cron_skip_details
    assert "Lần quét cũ" in p.inner_text("#healBadge"), p.inner_text("#healBadge")
    assert "Tạm giãn chống lặp" in p.inner_text("#healFacts") and "18:00 23/12/2026" in p.inner_text("#healFacts")

    # 5. Catalog: Black Clover S2 (12 aired) MUST reject entering 13!
    p.locator('[data-view="catalog"]:visible').first.click()
    p.wait_for_selector('#hotGrid [data-pick-title*="Black Clover"]')
    p.locator('#hotGrid [data-pick-title*="Black Clover"]').first.click()
    p.wait_for_selector("#pickModal:not(.hidden)")
    p.locator("#pickEnd").fill("13")
    assert p.is_disabled("#btnConfirmPick"), "Black Clover S2 (12 aired) MUST block ep 13!"
    assert "12" in p.inner_text("#pickRangeErr"), p.inner_text("#pickRangeErr")
    p.locator("#btnClosePick").click()

    # 6. Manual form: typing active anime (Re:ZERO S4 leased on Máy 2) warns & blocks duplicate instead of suggesting Máy 1!
    p.locator('[data-view="sources"]:visible').first.click()
    assert "Mặc định thủ công" in p.inner_text('#manPubGroup [data-pub="preview"]')
    assert "Mặc định" not in p.inner_text('#manPubGroup [data-pub="private"]')
    p.locator("#mName").fill("Re:ZERO -Starting Life in Another World- Season 4")
    assert p.locator("#manActiveWarn").is_visible()
    assert "Máy 2" in p.inner_text("#manActiveText")
    assert p.is_disabled("#btnRunMan")
    assert "Trùng phim đang chạy" in p.inner_text("#manSummary")

    # 7. Library: Firefly Wedding ep 1 uses tracked aired 10 (NOT total 12!) + stale YouTube processing flagged
    p.locator('[data-view="videos"]:visible').first.click()
    p.wait_for_selector("#doneList .vrow")
    lib_txt = p.inner_text("#doneList")
    assert "Dựng lại (10 tập · Riêng tư)" in lib_txt and "12 tập" not in lib_txt, lib_txt
    assert "dữ liệu cũ · cần kiểm tra lại" in lib_txt, lib_txt

    # 8. Settings -> Gemini Key Manager: Read-only -> 403 -> RAM admin token -> SealedBox Encrypt/Save -> PyNaCl Decrypt -> Toggle -> Probe -> Delete
    p.locator('[data-view="settings"]:visible').first.click()
    p.wait_for_selector("#geminiKeyPanel")
    assert "Chế độ chỉ xem" in p.inner_text("#gemKeyMsg")
    assert p.is_disabled('[data-gem-open="GEMINI_BACKUP_KEY_1"]')
    assert p.locator("#linkGhSecretsFallback").is_visible()

    # Connect regular token (lacks Secrets scope -> HTTP 403 guidance shown)
    p.locator("#inKey").fill("fixture")
    p.locator("#btnSaveKey").click()
    p.wait_for_function("document.querySelector('#gemKeyMsg').textContent.includes('HTTP 403')")

    # Enter RAM-only Secrets admin token (NEVER saved to browser storage!)
    p.locator("#gemRamTokenBox summary").click()
    p.locator("#inGemAdminTok").fill(RAM_ADMIN_TOK)
    p.locator("#btnUseGemAdminTok").click()
    p.wait_for_function("document.querySelector('#gemKeyMsg').textContent.includes('Đã kết nối quyền đọc/ghi')")
    assert p.input_value("#inGemAdminTok") == ""

    # Open GEMINI_BACKUP_KEY_1 editor, save encrypted key via NaCl SealedBox!
    p.locator('[data-gem-open="GEMINI_BACKUP_KEY_1"]').click()
    p.locator("#inGemVal_GEMINI_BACKUP_KEY_1").fill(TEST_GEMINI_KEY)
    p.locator('[data-gem-save="GEMINI_BACKUP_KEY_1"]').click()
    p.wait_for_function("document.querySelector('[data-gem-slot=\"GEMINI_BACKUP_KEY_1\"]').textContent.includes('Đã lưu · Chưa kiểm tra thật')")

    # Cryptographic verification: decrypt the browser's PUT payload in Python with PyNaCl!
    assert len(secret_puts) == 1 and secret_puts[0][0] == "GEMINI_BACKUP_KEY_1", secret_puts
    put_body = secret_puts[0][1]
    assert put_body["key_id"] == "key_test_2026"
    decrypted = SealedBox(sk).decrypt(base64.b64decode(put_body["encrypted_value"])).decode("utf-8")
    assert decrypted == TEST_GEMINI_KEY, f"SealedBox mismatch: {decrypted!r}"

    # Zero-leak verification: neither raw Gemini key nor RAM admin token may appear in storage or DOM!
    ls_dump = p.evaluate("JSON.stringify(localStorage)")
    ss_dump = p.evaluate("JSON.stringify(sessionStorage)")
    dom_dump = p.inner_text("body")
    for leaked in (TEST_GEMINI_KEY, RAM_ADMIN_TOK):
        assert leaked not in ls_dump, "SECRET LEAKED TO localStorage!"
        assert leaked not in ss_dump, "SECRET LEAKED TO sessionStorage!"
        assert leaked not in dom_dump, "SECRET LEAKED TO DOM!"

    # Toggle backup slot disabled -> studio_config.json stores alias ONLY!
    p.locator('[data-gem-toggle="GEMINI_BACKUP_KEY_1"]').click()
    p.wait_for_function("document.querySelector('#saveStateSet')?.textContent.includes('Đã lưu')")
    p.wait_for_function("document.querySelector('[data-gem-slot=\"GEMINI_BACKUP_KEY_1\"]').textContent.includes('Đang tắt')")
    assert cfg_puts and cfg_puts[-1]["disabled_gemini_slots"] == ["GEMINI_BACKUP_KEY_1"], cfg_puts
    assert TEST_GEMINI_KEY not in json.dumps(cfg_puts)

    # Probe AI button -> dispatches read-only self_heal_agent.yml with auto_retry="false"
    sends.clear()
    p.locator("#btnProbeGemKeys").click()
    p.wait_for_function("true")
    time.sleep(0.2)
    assert any("self_heal_agent" in path and inp.get("auto_retry") == "false" for path, inp in sends), sends

    # Delete backup slot with confirmation modal
    p.locator('[data-gem-del="GEMINI_BACKUP_KEY_1"]').click()
    p.wait_for_selector("#confirmModal:not(.hidden)")
    p.locator("#confirmOk").click()
    p.wait_for_function("document.querySelector('[data-gem-slot=\"GEMINI_BACKUP_KEY_1\"]').textContent.includes('Chưa cấu hình')")
    assert secret_dels == ["GEMINI_BACKUP_KEY_1"], secret_dels

    assert p.evaluate("document.body.scrollWidth<=innerWidth+1"), f"Overflow on settings at {width}px"
    assert not errors, errors
    print(f"{width} PASS Dec22 Wave3 suite (1080p, SealedBox PyNaCl decrypt, zero-leak, run_outcomes, VN time, Black Clover cap, manual conflict, Firefly 10ep, stale YT & Heal drift)")
    ctx.close()


def exercise_golden_hour_and_autopick_dec27(browser, width=390):
    """Verify Dec 27 fixes: golden_hour Settings/Modal/Library, skipped_cron never hides paused job, 2x instant auto-pick routes S1->S2, OFF toast fixed."""
    ctx = browser.new_context(viewport={"width": width, "height": 844}, has_touch=True, is_mobile=True)
    p = ctx.new_page()
    p.set_default_timeout(4500)
    errors, sends, cfg_puts, requested_urls = [], [], [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    base_responder = _make_responder(sends)

    cfg_state = {
        "auto_pick_mode": True,
        "auto_follow_new_eps": True,
        "auto_clean_full": False,
        "auto_upload": True,
        "publish_mode": "golden_hour",
        "golden_hour_slot": "18:30",
        "cadence_days": 2,
        "ep_count": 0,
    }

    def dec27_responder(route):
        req = route.request
        requested_urls.append(req.url)
        path = urlsplit(req.url).path
        headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET,POST,PUT,OPTIONS",
            "Access-Control-Allow-Headers": "*,Authorization,Content-Type,Cache-Control,Pragma",
        }
        if req.method == "OPTIONS":
            return route.fulfill(status=200, headers=headers, json={})

        def _wrap(obj, sha="sha_dec27"):
            if "/contents/" in path:
                return route.fulfill(status=200, headers=headers, json={
                    "sha": sha,
                    "content": base64.b64encode(json.dumps(obj).encode()).decode(),
                })
            return route.fulfill(status=200, headers=headers, json=obj)

        if path.endswith("studio_config.json"):
            if req.method == "PUT":
                body = req.post_data_json or {}
                updated = json.loads(base64.b64decode(body["content"]).decode("utf-8"))
                cfg_state.clear()
                cfg_state.update(updated)
                cfg_puts.append(dict(updated))
                return route.fulfill(status=200, headers=headers, json={"content": {"sha": "sha_new"}})
            # Raw CDN deliberately returns stale auto_pick_mode=False; authenticated Contents API returns fresh cfg_state!
            if "raw.githubusercontent.com" in req.url:
                return route.fulfill(status=200, headers=headers, json={"auto_pick_mode": False, "publish_mode": "private"})
            return _wrap(cfg_state)

        if path.endswith("run_outcomes.json"):
            return _wrap({
                "runs": {
                    "52011718075:1": {"outcome": "skipped_cron", "detail": "Chưa tới lịch 2 ngày/lần"},
                    "51998787570:1": {"outcome": "waiting_llm", "anime": "Super Psychic Policeman Chojo"},
                }
            })

        if path.endswith("/actions/workflows/auto_anime.yml/runs"):
            return route.fulfill(status=200, headers=headers, json={
                "workflow_runs": [
                    {
                        "id": 52011718075, "run_attempt": 1, "event": "schedule",
                        "status": "completed", "conclusion": "success",
                        "display_title": "Máy 2 · Tự động canh tập mới / chọn phim",
                        "html_url": "https://github.com/example/runs/52011718075",
                        "created_at": "2026-12-26T21:32:00Z", "updated_at": "2026-12-26T21:32:30Z",
                    },
                    {
                        "id": 51998787570, "run_attempt": 1, "event": "workflow_dispatch",
                        "status": "completed", "conclusion": "success",
                        "display_title": "Máy 2 · Super Psychic Policeman Chojo (Tập 1-12)",
                        "html_url": "https://github.com/example/runs/51998787570",
                        "created_at": "2026-12-26T18:00:00Z", "updated_at": "2026-12-26T19:00:00Z",
                    },
                ]
            })

        if path.endswith("s2_status.json"):
            return _wrap({
                "run_id": "51998787570", "status": "waiting_llm",
                "anime": "Super Psychic Policeman Chojo",
                "step": 5, "percent": 62, "current_ep": 8, "completed_eps": 7, "total_eps": 12,
                "selected_start": 1, "selected_end": 12, "source_verified": True, "downloaded_eps": 12,
                "found_eps": list(range(1, 13)), "publish_mode": "golden_hour", "source_mode": "search",
                "llm_state": "overloaded", "retry_at_vn": "06:00 27/12/2026", "resumable": True,
                "checkpoint_verified": True, "updated_at": "02:15 27/12/2026",
            })

        if path.endswith("s1_status.json"):
            return _wrap({"run_id": "", "status": "idle", "anime": ""})

        if path.endswith("/actions/workflows/cloud_agent_1.yml/runs"):
            return route.fulfill(status=200, headers=headers, json={"workflow_runs": []})

        if path.endswith("done_history.json"):
            return _wrap([
                {
                    "id": "sched_01", "anime": "GNOSIA", "title": "Tóm Tắt GNOSIA Full 21 Tập",
                    "ep_range": "Tập 1–21", "episodes": 21, "duration_text": "1 giờ 45 phút",
                    "youtube_id": "YT_SCHED_GH1", "youtube_url": "https://youtu.be/YT_SCHED_GH1",
                    "publish_mode": "golden_hour", "privacy": "scheduled",
                    "golden_hour_scheduled": True, "scheduled_vn": "18:30 27/12/2026",
                    "publish_at": "2026-12-27T11:30:00Z",
                    "copyright": {"verdict": "needs_studio_check", "privacy": "private", "checked_text": "06:10 27/12/2026"},
                }
            ])

        return base_responder(route)

    p.route("**/*", dec27_responder)
    p.add_init_script("localStorage.setItem('anime_auto_key_v2', 'tok_dec27');")
    p.goto(APP, wait_until="domcontentloaded")

    # 1) skipped_cron (#52011718075) MUST NOT hide paused Chojo (#51998787570) on Máy 2!
    p.wait_for_function("document.querySelector('#p2Title')?.textContent.includes('Super Psychic Policeman Chojo')")
    assert "Tự động canh tập mới" not in p.inner_text("#p2Title"), p.inner_text("#p2Title")
    assert p.locator("#btnResume2").is_visible(), "Paused Chojo Resume button MUST stay visible after skipped_cron!"
    assert "Test → Giờ vàng" in p.inner_text("#p2PolicyPill"), p.inner_text("#p2PolicyPill")

    # 2) Authenticated Contents API loaded fresh golden_hour + auto_pick_mode=True (NOT stale Raw CDN!)
    p.wait_for_function("document.querySelector('#topPolicyPill')?.textContent.includes('Giờ vàng')")
    assert p.is_checked("#swAutoPickHome"), "Fresh Contents API auto_pick_mode=True must not be overwritten by stale Raw CDN"

    # 3) Instant auto-pick button dispatches mode="auto_pick" + publish_mode="golden_hour" to Máy 1, then 2nd click routes to Máy 2!
    p.locator("#btnSideAutoPick").click()
    p.wait_for_function("true")
    time.sleep(0.15)
    assert len(sends) == 1
    assert "cloud_agent_1.yml" in sends[0][0]
    assert sends[0][1]["mode"] == "auto_pick" and sends[0][1]["publish_mode"] == "golden_hour" and sends[0][1]["auto_upload"] == "true"

    p.locator("#btnSideAutoPick").click()
    time.sleep(0.15)
    assert len(sends) == 2
    assert "auto_anime.yml" in sends[1][0], f"2nd instant auto-pick click must route to idle Máy 2, got: {sends[1][0]}"
    assert sends[1][1]["mode"] == "auto_pick" and sends[1][1]["publish_mode"] == "golden_hour"

    # 4) Toggle auto-pick OFF -> accurate OFF toast (NOT 'chuyển sang tự chọn phim'!)
    p.locator("#swAutoPickHome").locator("..").click()
    p.wait_for_function("document.querySelector('#toast')?.textContent.includes('thủ công')")
    assert cfg_puts and cfg_puts[-1]["auto_pick_mode"] is False

    # 5) Settings: #selDefaultPub & #selGoldenSlot save cleanly
    p.locator('[data-view="settings"]:visible').first.click()
    p.wait_for_selector("#selDefaultPub")
    assert p.input_value("#selDefaultPub") == "golden_hour"
    p.select_option("#selGoldenSlot", "20:00")
    p.wait_for_function("document.querySelector('#topPolicyPill')?.textContent.includes('20:00')")
    p.wait_for_function("document.querySelector('#saveStateSet')?.textContent.includes('Đã lưu')")
    assert cfg_puts[-1]["golden_hour_slot"] == "20:00", cfg_puts

    # 6) Library: scheduled golden_hour video shows 'Hẹn giờ vàng · 18:30 27/12/2026' & 0 i.ytimg.com 404 requests!
    p.locator('[data-view="videos"]:visible').first.click()
    p.wait_for_selector("#doneList .vrow")
    done_txt = p.inner_text("#doneList")
    assert "Hẹn giờ vàng · 18:30 27/12/2026" in done_txt, done_txt
    assert not [u for u in requested_urls if "i.ytimg.com" in u and "YT_SCHED_GH1" in u]

    assert p.evaluate("document.body.scrollWidth<=innerWidth+1"), f"Overflow at {width}px"
    assert not errors, errors
    print(f"{width} PASS Dec27 golden_hour & auto_pick suite (skipped_cron guard, fresh Contents config, S1->S2 auto-pick, scheduled badge)")
    ctx.close()


def exercise_frame_extract_error_dec28(browser, width=390):
    ctx = browser.new_context(viewport=dict(width=width, height=844))
    errors = []
    raw_err = (
        "Command '['ffmpeg', '-y', '-v', 'error', '-i', "
        "'/tmp/akame_cloud1_work/raw/ep02.mkv', '-ss', '1421.475', "
        "'-frames:v', '1', '-threads', '1', '-q:v', '4', "
        "'/tmp/akame_cloud1_work/work/ep02/scene_evidence/beat_25/frame_1421725.jpg']' "
        "timed out after 40 seconds"
    )

    def respond(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(APP):
            res = ROOT / (path[1:] or "index.html")
            return route.fulfill(path=res) if res.is_file() else route.abort()
        hdr = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*,Authorization,Content-Type"}
        def reply(obj, st=200):
            route.fulfill(status=st, headers=hdr, json=obj)
        if req.method == "OPTIONS":
            return reply({})
        if path.endswith("s1_status.json"):
            return reply({
                "status": "error",
                "run_id": "52202048123",
                "anime": "Full Clearing Another World under a Goddess with Zero Believers",
                "selected_start": 1, "selected_end": 12,
                "completed_eps": 1, "done_eps": [1],
                "percent": 31, "step": 5, "step_name": "Cắt ghép dựng video",
                "publish_mode": "private",
                "resumable": True, "checkpoint_verified": True,
                # Deliberately stale misleading server summary from before fix!
                "error_summary": "Đã dừng ở bước Cắt ghép dựng video do kết nối quá thời gian chờ.",
                "error_detail": raw_err,
                "updated_at_vn": "08:34 28/12/2026",
            })
        if path.endswith("s2_status.json"):
            return reply({"status": "idle"})
        if path.endswith("active_queue.json"):
            return reply({"version": 1, "leases": []})
        if path.endswith("heal_status.json"):
            return reply({"youtube": {"ok": True}, "llm": {"state": "available"}})
        if path.endswith("studio_config.json"):
            return reply({"auto_pick_mode": True, "auto_upload": True, "publish_mode": "golden_hour"})
        if "anilist.co" in req.url:
            return reply({"data": {"Page": {"pageInfo": {"hasNextPage": False}, "media": MOVIES_P1}}})
        if path.endswith("done_history.json") or path.endswith("tracked_series.json") or path.endswith("pending_publish.json"):
            return reply([])
        if "/actions/runs" in path:
            return reply({"workflow_runs": []})
        if "/actions/artifacts" in path:
            return reply({"artifacts": []})
        return reply({})

    ctx.route("**/*", respond)
    p = ctx.new_page()
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto(APP)
    p.wait_for_function("document.querySelector('#p1Sub')?.textContent.includes('FFmpeg')")
    sub_txt = p.inner_text("#p1Sub")
    assert "FFmpeg" in sub_txt, sub_txt
    assert "tập 2" in sub_txt, sub_txt
    assert "1421.72s" in sub_txt, sub_txt
    assert "không phải lỗi mạng hay Gemini" in sub_txt, sub_txt
    assert "kết nối quá thời gian chờ" not in sub_txt, sub_txt
    assert not errors, errors
    print(f"{width} PASS Dec28 frame_extract error truthfulness (52202048123)")
    ctx.close()


def exercise_spirit_circle_storyboard_error_dec28(browser, width=390):
    ctx = browser.new_context(viewport=dict(width=width, height=844))
    errors = []

    def respond(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(APP):
            res = ROOT / (path[1:] or "index.html")
            return route.fulfill(path=res) if res.is_file() else route.abort()
        hdr = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*,Authorization,Content-Type"}
        def reply(obj, st=200):
            route.fulfill(status=st, headers=hdr, json=obj)
        if req.method == "OPTIONS":
            return reply({})
        if path.endswith("s1_status.json"):
            return reply({"status": "idle"})
        if path.endswith("s2_status.json"):
            return reply({
                "status": "waiting_llm",
                "run_id": "52292274926",
                "anime": "Spirit Circle",
                "selected_start": 1, "selected_end": 7,
                "completed_eps": 0, "done_eps": [],
                "percent": 23, "step": 3, "step_name": "Viết lời kể",
                "publish_mode": "private",
                "draft_cache_saved": True,
                "checkpoint_kind": "draft_only",
                "llm_state": "unverified",
                "error_summary": "Tạm chờ AI (chưa xác minh được phản hồi AI) · sớm nhất 19:20:36 28/12/2026",
                "error_detail": "Lời kể còn ngắn (968 từ). Giữ nháp để viết tiếp trước khi dựng.",
                "retry_at_vn": "19:20:36 28/12/2026",
                "updated_at": "19:15 28/12/2026",
            })
        if path.endswith("active_queue.json"):
            return reply({"version": 1, "leases": []})
        if path.endswith("heal_status.json"):
            return reply({
                "health": "healthy",
                "checked_at": "19:11 28/12/2026",
                "youtube": {"ok": True}, "llm": {"state": "available"},
                "servers": {
                    "s2": {
                        "anime": "Spirit Circle",
                        "last_run_id": "52290120618",
                        "scheduled_for_run_id": "52290120618",
                        "scheduled_retry_at_vn": "Đã kích hoạt lúc 19:11 28/12/2026",
                        "error_class": "storyboard_short",
                        "retries_used": 1,
                        "retries_max": 2,
                        "retries_exhausted": False,
                    }
                },
            })
        if path.endswith("studio_config.json"):
            return reply({"auto_pick_mode": True, "auto_upload": True, "publish_mode": "golden_hour"})
        if "anilist.co" in req.url:
            return reply({"data": {"Page": {"pageInfo": {"hasNextPage": False}, "media": MOVIES_P1}}})
        if path.endswith("done_history.json") or path.endswith("tracked_series.json") or path.endswith("pending_publish.json"):
            return reply([])
        if "/actions/runs" in path:
            return reply({"workflow_runs": []})
        if "/actions/artifacts" in path:
            return reply({"artifacts": []})
        return reply({})

    ctx.route("**/*", respond)
    p = ctx.new_page()
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.goto(APP)
    p.wait_for_function("document.querySelector('#p2StatePill')?.textContent.includes('Cần sửa kịch bản') && document.querySelector('#p2Facts')?.textContent.includes('Lần tự thử trước')")
    pill_txt = p.inner_text("#p2StatePill")
    sub_txt = p.inner_text("#p2Sub")
    facts_txt = p.inner_text("#p2Facts")
    step_txt = p.inner_text("#p2StepNow")
    assert "Cần sửa kịch bản" in pill_txt, pill_txt
    assert "Phản hồi AI chưa hợp lệ" not in pill_txt, pill_txt
    assert "lỗi kịch bản lời kể" in sub_txt and "không phải lỗi 429" in sub_txt, sub_txt
    assert "Lịch tự chạy: Chưa đặt lịch" in facts_txt, facts_txt
    assert "Lịch tự chạy: Đã kích hoạt lúc 19:11" not in facts_txt, facts_txt
    assert "Chưa đặt lịch" in step_txt and "19:11" not in step_txt, step_txt
    assert "Lần tự thử trước" in facts_txt and "52290120618" in facts_txt, facts_txt
    assert not errors, errors
    print(f"{width} PASS Dec28 Spirit Circle storyboard_invalid & stale schedule isolation (52292274926 vs 52290120618)")
    ctx.close()


if __name__ == "__main__":
    shots_dir = Path(os.environ["AKAME_UI_SHOTS_DIR"]) if os.environ.get("AKAME_UI_SHOTS_DIR") else None
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"), args=["--no-sandbox"])
        # Error / network / stale / blocked storage resilience checks
        exercise_failure_modes(browser, 390, "403", block_storage=True)
        exercise_failure_modes(browser, 412, "429")
        exercise_failure_modes(browser, 390, "offline")
        exercise_failure_modes(browser, 390, "stale")
        # Dec 21 & Dec 22 truthfulness + anti-duplicate Resume + Wave 3 SealedBox/1080p checks
        exercise_truthfulness_dec21(browser, 390)
        exercise_dec22_auth_draft_and_spaced_resume(browser, 390)
        exercise_dec22_fhd_gemini_keys_and_truthful_ui(browser, 360)
        exercise_dec22_fhd_gemini_keys_and_truthful_ui(browser, 390)
        exercise_golden_hour_and_autopick_dec27(browser, 390)
        exercise_frame_extract_error_dec28(browser, 390)
        exercise_spirit_circle_storyboard_error_dec28(browser, 390)
        # Responsive full suites across ALL 5 required viewports: 360, 390, 412, 768, 1366
        for w in (360, 390, 412, 768, 1366):
            shot = None
            if shots_dir:
                shots_dir.mkdir(parents=True, exist_ok=True)
                if w == 390:
                    shot = shots_dir / "after_mobile_390.png"
                elif w == 1366:
                    shot = shots_dir / "after_desktop_1366.png"
            exercise_full(browser, w, shot_path=shot)
        browser.close()

