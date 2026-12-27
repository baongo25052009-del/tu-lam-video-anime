#!/usr/bin/env python3
"""
YouTube Data API v3 CLI Uploader.

Supports both:
  - Desktop App OAuth 2.0 flow with PKCE (auth-url -> auth-exchange)
  - TV & Limited-Input Device OAuth 2.0 flow (auth-start -> auth-finish)

Credentials are loaded from environment variables (YOUTUBE_CLIENT_ID,
YOUTUBE_CLIENT_SECRET) or from ./client_secret.json.

Tokens are stored locally in token.json (mode 0600) and refreshed automatically
before each API call so uploads keep working long-term without re-logging in.
"""

import argparse
import base64
import hashlib
import http.client
import json
import mimetypes
import os
import secrets
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CLIENT_SECRET_FILE = BASE_DIR / "client_secret.json"
TOKEN_FILE = BASE_DIR / "token.json"
PENDING_DEVICE_FILE = BASE_DIR / "device_pending.json"
PENDING_OAUTH_FILE = BASE_DIR / "oauth_pending.json"

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
TOKEN_URL = "https://oauth2.googleapis.com/token"
YOUTUBE_UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos"
YOUTUBE_THUMBNAIL_URL = "https://www.googleapis.com/upload/youtube/v3/thumbnails/set"
YOUTUBE_CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"

YOUTUBE_SCOPE = "https://www.googleapis.com/auth/youtube"
DEFAULT_REDIRECT_URI = "http://localhost"

# Must be a multiple of 256 KB per Google Resumable Upload specification.
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB


def _bootstrap_env_files() -> None:
    """Restore client_secret.json and token.json from env secrets (chmod 600) on cloud runners."""
    for env_key, dst in (
        ("YOUTUBE_CLIENT_SECRET_JSON", CLIENT_SECRET_FILE),
        ("YOUTUBE_TOKEN_JSON", TOKEN_FILE),
    ):
        val = os.environ.get(env_key, "").strip()
        if val and not dst.exists():
            try:
                parsed = json.loads(val)
                if isinstance(parsed, dict) and parsed:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
                    os.chmod(dst, stat.S_IRUSR | stat.S_IWUSR)
            except Exception as exc:
                sys.stderr.write(f"Warning: Ignoring malformed {env_key}: {exc}\n")
        if not dst.exists():
            # Fallback to discrete env vars (YT_CLIENT_ID / YT_CLIENT_SECRET / YT_REFRESH_TOKEN)
            if dst == TOKEN_FILE:
                rt = (os.environ.get("YT_REFRESH_TOKEN") or os.environ.get("YOUTUBE_REFRESH_TOKEN") or "").strip()
                if rt:
                    _write_secure_json(dst, {"refresh_token": rt, "access_token": "", "expires_at": 0, "scope": YOUTUBE_SCOPE})
            elif dst == CLIENT_SECRET_FILE:
                cid = (os.environ.get("YOUTUBE_CLIENT_ID") or os.environ.get("YT_CLIENT_ID") or "").strip()
                csec = (os.environ.get("YOUTUBE_CLIENT_SECRET") or os.environ.get("YT_CLIENT_SECRET") or "").strip()
                if cid and csec:
                    _write_secure_json(dst, {"installed": {"client_id": cid, "client_secret": csec, "redirect_uris": [DEFAULT_REDIRECT_URI]}})


def _require_client_creds() -> tuple[str, str, str]:
    """Return (client_id, client_secret, redirect_uri) from client_secret.json or env."""
    _bootstrap_env_files()
    client_id = ""
    client_secret = ""
    redirect_uri = DEFAULT_REDIRECT_URI

    if CLIENT_SECRET_FILE.exists():
        try:
            raw = _read_json(CLIENT_SECRET_FILE)
            section = raw.get("installed") or raw.get("web") or raw
            client_id = str(section.get("client_id", "")).strip()
            client_secret = str(section.get("client_secret", "")).strip()
            uris = section.get("redirect_uris")
            if isinstance(uris, list) and uris:
                redirect_uri = str(uris[0]).strip()
        except Exception as exc:
            sys.stderr.write(f"Warning: Could not parse {CLIENT_SECRET_FILE.name}: {exc}\n")

    if not client_id:
        client_id = (os.environ.get("YOUTUBE_CLIENT_ID") or os.environ.get("YT_CLIENT_ID") or "").strip()
    if not client_secret:
        client_secret = (os.environ.get("YOUTUBE_CLIENT_SECRET") or os.environ.get("YT_CLIENT_SECRET") or "").strip()

    missing = []
    if not client_id:
        missing.append("YOUTUBE_CLIENT_ID")
    if not client_secret:
        missing.append("YOUTUBE_CLIENT_SECRET")
    if missing:
        sys.stderr.write(
            f"Error: Missing credentials ({', '.join(missing)}) and {CLIENT_SECRET_FILE.name} not found.\n"
        )
        sys.exit(2)
    return client_id, client_secret, redirect_uri


def _form_escape(value: str) -> str:
    """Percent-encode form-breaking characters."""
    return urllib.parse.quote(value, safe="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.~:")


def _post_form(url: str, fields: dict[str, str]) -> tuple[int, dict]:
    body = "&".join(f"{k}={_form_escape(v)}" for k, v in fields.items()).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw_error": raw}
        return exc.code, data


def _write_secure_json(path: Path, data: dict) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    os.chmod(tmp_path, stat.S_IRUSR | stat.S_IWUSR)
    tmp_path.replace(path)


def _read_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def cmd_auth_url(_args: argparse.Namespace) -> None:
    """Generate a Desktop-app OAuth 2.0 URL with PKCE for manual approval on any browser/phone."""
    client_id, _, redirect_uri = _require_client_creds()
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    state = secrets.token_urlsafe(16)

    pending = {
        "code_verifier": code_verifier,
        "redirect_uri": redirect_uri,
        "state": state,
        "created_at": int(time.time()),
    }
    _write_secure_json(PENDING_OAUTH_FILE, pending)

    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": YOUTUBE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )
    print(f"{AUTH_URL}?{params}")


def _extract_code(raw_input: str) -> tuple[str, str | None]:
    text = raw_input.strip()
    if "code=" in text:
        parsed = urllib.parse.urlsplit(text)
        qs = urllib.parse.parse_qs(parsed.query)
        code = (qs.get("code") or [""])[0].strip()
        state = (qs.get("state") or [None])[0]
        if code:
            return code, state
    return text, None


def cmd_auth_exchange(args: argparse.Namespace) -> None:
    """Exchange the authorization code (or full http://localhost/?code=... URL) for long-term tokens."""
    client_id, client_secret, default_redirect = _require_client_creds()
    if not PENDING_OAUTH_FILE.exists():
        sys.stderr.write("No pending OAuth state found. Run 'auth-url' first.\n")
        sys.exit(1)

    pending = _read_json(PENDING_OAUTH_FILE)
    code, returned_state = _extract_code(args.url_or_code)
    if not code:
        sys.stderr.write("Could not find authorization code in the provided input.\n")
        sys.exit(1)

    expected_state = pending.get("state")
    if returned_state and expected_state and returned_state != expected_state:
        sys.stderr.write("Warning: OAuth state mismatch; continuing only if code belongs to latest link.\n")

    fields = {
        "client_id": client_id,
        "client_secret": client_secret,
        "code": code,
        "code_verifier": pending["code_verifier"],
        "redirect_uri": pending.get("redirect_uri", default_redirect),
        "grant_type": "authorization_code",
    }
    status, data = _post_form(TOKEN_URL, fields)
    if status != 200 or "access_token" not in data:
        sys.stderr.write(f"Token exchange failed (HTTP {status}): {json.dumps(data)}\n")
        sys.exit(1)

    token_data = {
        "access_token": data["access_token"],
        "refresh_token": data.get("refresh_token"),
        "scope": data.get("scope", YOUTUBE_SCOPE),
        "token_type": data.get("token_type", "Bearer"),
        "expires_at": int(time.time()) + int(data.get("expires_in", 3600)) - 60,
        "refresh_token_expires_in": data.get("refresh_token_expires_in"),
    }
    _write_secure_json(TOKEN_FILE, token_data)
    if PENDING_OAUTH_FILE.exists():
        PENDING_OAUTH_FILE.unlink()

    channel = _get_channel_info(token_data["access_token"])
    print(
        json.dumps(
            {
                "status": "authorized",
                "has_refresh_token": bool(token_data["refresh_token"]),
                "refresh_token_expires_in": token_data["refresh_token_expires_in"],
                "channel": channel,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def cmd_auth_start(_args: argparse.Namespace) -> None:
    client_id, _, _ = _require_client_creds()
    status, data = _post_form(
        DEVICE_CODE_URL,
        {
            "client_id": client_id,
            "scope": YOUTUBE_SCOPE,
        },
    )
    if status != 200 or "device_code" not in data:
        sys.stderr.write(f"Failed to start device authorization (HTTP {status}): {json.dumps(data)}\n")
        sys.exit(1)

    now = int(time.time())
    pending = {
        "device_code": data["device_code"],
        "user_code": data["user_code"],
        "verification_url": data.get("verification_url", "https://www.google.com/device"),
        "interval": int(data.get("interval", 5)),
        "expires_at": now + int(data.get("expires_in", 1800)),
    }
    _write_secure_json(PENDING_DEVICE_FILE, pending)

    print(
        json.dumps(
            {
                "status": "pending",
                "verification_url": pending["verification_url"],
                "user_code": pending["user_code"],
                "expires_in_seconds": int(data.get("expires_in", 1800)),
            },
            indent=2,
        )
    )


def cmd_auth_finish(args: argparse.Namespace) -> None:
    client_id, client_secret, _ = _require_client_creds()
    if not PENDING_DEVICE_FILE.exists():
        sys.stderr.write("No pending authorization found. Run 'auth-start' first.\n")
        sys.exit(1)

    pending = _read_json(PENDING_DEVICE_FILE)
    device_code = pending["device_code"]
    interval = max(int(pending.get("interval", 5)), 5)
    deadline = min(int(pending.get("expires_at", time.time() + 60)), int(time.time()) + args.wait)

    while True:
        status, data = _post_form(
            TOKEN_URL,
            {
                "client_id": client_id,
                "client_secret": client_secret,
                "device_code": device_code,
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
            },
        )
        if status == 200 and "access_token" in data:
            token_data = {
                "access_token": data["access_token"],
                "refresh_token": data.get("refresh_token"),
                "scope": data.get("scope", YOUTUBE_SCOPE),
                "token_type": data.get("token_type", "Bearer"),
                "expires_at": int(time.time()) + int(data.get("expires_in", 3600)) - 60,
                "refresh_token_expires_in": data.get("refresh_token_expires_in"),
            }
            if not token_data["refresh_token"]:
                sys.stderr.write("Warning: No refresh_token returned by Google.\n")
            _write_secure_json(TOKEN_FILE, token_data)
            if PENDING_DEVICE_FILE.exists():
                PENDING_DEVICE_FILE.unlink()

            channel = _get_channel_info(token_data["access_token"])
            print(
                json.dumps(
                    {
                        "status": "authorized",
                        "has_refresh_token": bool(token_data["refresh_token"]),
                        "refresh_token_expires_in": token_data["refresh_token_expires_in"],
                        "channel": channel,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return

        err = data.get("error", "")
        if err in ("authorization_pending", "slow_down"):
            if err == "slow_down":
                interval += 5
            if time.time() + interval > deadline:
                sys.stderr.write("Still waiting for user approval on google.com/device.\n")
                sys.exit(3)
            time.sleep(interval)
            continue

        sys.stderr.write(f"Authorization failed (HTTP {status}): {json.dumps(data)}\n")
        sys.exit(1)


def _get_valid_access_token(force_refresh: bool = False) -> str:
    _bootstrap_env_files()
    if not TOKEN_FILE.exists():
        sys.stderr.write("Not authorized yet. Run authorization first.\n")
        sys.exit(1)

    token_data = _read_json(TOKEN_FILE)
    now = int(time.time())
    if not force_refresh and token_data.get("access_token") and now < int(token_data.get("expires_at", 0)):
        return token_data["access_token"]

    refresh_token = token_data.get("refresh_token")
    if not refresh_token:
        sys.stderr.write("Access token expired and no refresh_token is saved. Re-run auth.\n")
        sys.exit(1)

    client_id, client_secret, _ = _require_client_creds()
    status, data = _post_form(
        TOKEN_URL,
        {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
    )
    if status != 200 or "access_token" not in data:
        sys.stderr.write(f"Failed to refresh access token (HTTP {status}): {json.dumps(data)}\n")
        sys.exit(1)

    token_data["access_token"] = data["access_token"]
    token_data["expires_at"] = int(time.time()) + int(data.get("expires_in", 3600)) - 60
    if data.get("refresh_token"):
        token_data["refresh_token"] = data["refresh_token"]
    _write_secure_json(TOKEN_FILE, token_data)
    return token_data["access_token"]


def _get_channel_info(access_token: str) -> dict:
    url = f"{YOUTUBE_CHANNELS_URL}?part=snippet,statistics&mine=true"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return {"error": f"HTTP {exc.code}: {raw}"}

    items = payload.get("items", [])
    if not items:
        return {"warning": "No YouTube channel found on this Google account."}
    ch = items[0]
    snippet = ch.get("snippet", {})
    stats = ch.get("statistics", {})
    return {
        "id": ch.get("id"),
        "title": snippet.get("title"),
        "customUrl": snippet.get("customUrl"),
        "subscriberCount": stats.get("subscriberCount"),
        "videoCount": stats.get("videoCount"),
    }


def cmd_status(args: argparse.Namespace) -> None:
    token = _get_valid_access_token(force_refresh=args.refresh)
    channel = _get_channel_info(token)
    print(
        json.dumps(
            {
                "status": "connected",
                "channel": channel,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _initiate_resumable_upload(
    access_token: str,
    file_size: int,
    mime_type: str,
    metadata: dict,
    notify_subscribers: bool,
) -> str:
    params = urllib.parse.urlencode(
        {
            "uploadType": "resumable",
            "part": "snippet,status",
            "notifySubscribers": "true" if notify_subscribers else "false",
        }
    )
    url = f"{YOUTUBE_UPLOAD_URL}?{params}"
    body = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Length": str(file_size),
            "X-Upload-Content-Type": mime_type,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            location = resp.headers.get("Location")
            if not location:
                raise RuntimeError("Missing Location header in resumable upload response.")
            return location
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to initiate upload (HTTP {exc.code}): {raw}") from exc


def _put_chunk(
    upload_url: str,
    chunk: bytes,
    start: int,
    total_size: int,
    mime_type: str,
) -> tuple[int, dict | None, str | None]:
    parsed = urllib.parse.urlsplit(upload_url)
    end = start + len(chunk) - 1
    headers = {
        "Content-Type": mime_type,
        "Content-Length": str(len(chunk)),
        "Content-Range": f"bytes {start}-{end}/{total_size}",
    }
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")

    for attempt in range(1, 6):
        conn = http.client.HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=180)
        try:
            conn.request("PUT", path, body=chunk, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
            range_hdr = resp.getheader("Range")
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 5:
                raise RuntimeError(f"Network error uploading chunk at byte {start}: {exc}") from exc
            time.sleep(2 ** attempt)
            continue
        finally:
            conn.close()

        if status in (200, 201):
            return status, json.loads(raw) if raw else {}, range_hdr
        if status == 308:
            return status, None, range_hdr
        if status in (500, 502, 503, 504) and attempt < 5:
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"Chunk upload failed (HTTP {status}) at byte {start}: {raw}")

    raise RuntimeError(f"Exceeded retries uploading chunk at byte {start}")


def _upload_thumbnail(access_token: str, video_id: str, thumbnail_path: Path) -> dict:
    mime_type, _ = mimetypes.guess_type(str(thumbnail_path))
    if not mime_type:
        mime_type = "image/jpeg"
    data = thumbnail_path.read_bytes()
    params = urllib.parse.urlencode({"videoId": video_id, "uploadType": "media"})
    url = f"{YOUTUBE_THUMBNAIL_URL}?{params}"
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": mime_type,
            "Content-Length": str(len(data)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        return {"error": f"Thumbnail upload failed (HTTP {exc.code}): {raw}"}


def cmd_upload(args: argparse.Namespace) -> None:
    video_path = Path(args.file).expanduser().resolve()
    if not video_path.is_file():
        sys.stderr.write(f"Video file not found: {video_path}\n")
        sys.exit(1)

    file_size = video_path.stat().st_size
    if file_size == 0:
        sys.stderr.write("Video file is empty.\n")
        sys.exit(1)

    mime_type, _ = mimetypes.guess_type(str(video_path))
    if not mime_type or not mime_type.startswith("video/"):
        mime_type = "application/octet-stream"

    privacy = args.privacy
    status_obj: dict = {
        "privacyStatus": privacy,
        "selfDeclaredMadeForKids": bool(args.made_for_kids),
    }
    if args.publish_at:
        status_obj["privacyStatus"] = "private"
        status_obj["publishAt"] = args.publish_at

    snippet_obj: dict = {
        "title": args.title,
        "description": args.description,
        "categoryId": str(args.category),
    }
    if args.tags:
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        if tags:
            snippet_obj["tags"] = tags

    metadata = {
        "snippet": snippet_obj,
        "status": status_obj,
    }

    access_token = _get_valid_access_token()
    upload_url = _initiate_resumable_upload(
        access_token=access_token,
        file_size=file_size,
        mime_type=mime_type,
        metadata=metadata,
        notify_subscribers=not args.no_notify,
    )

    result_payload = None
    with open(video_path, "rb") as fh:
        offset = 0
        while offset < file_size:
            fh.seek(offset)
            chunk = fh.read(CHUNK_SIZE)
            if not chunk:
                break
            status, payload, range_hdr = _put_chunk(
                upload_url=upload_url,
                chunk=chunk,
                start=offset,
                total_size=file_size,
                mime_type=mime_type,
            )
            if status in (200, 201):
                result_payload = payload
                break
            if range_hdr and "-" in range_hdr:
                offset = int(range_hdr.split("-")[-1]) + 1
            else:
                offset += len(chunk)
            pct = min(100.0, (offset / file_size) * 100.0)
            sys.stderr.write(f"Uploaded {offset}/{file_size} bytes ({pct:.1f}%)\n")

    if not result_payload or "id" not in result_payload:
        sys.stderr.write("Upload completed without returning a video ID.\n")
        sys.exit(1)

    video_id = result_payload["id"]
    thumb_result = None
    if args.thumbnail:
        thumb_path = Path(args.thumbnail).expanduser().resolve()
        if not thumb_path.is_file():
            thumb_result = {"error": f"Thumbnail file not found: {thumb_path}"}
        else:
            thumb_result = _upload_thumbnail(access_token, video_id, thumb_path)

    verified = _verify_uploaded_video(access_token, video_id)
    v_snip = verified.get("snippet") or {}
    v_stat = verified.get("status") or {}
    is_verified = bool(verified and verified.get("id") == video_id)
    read_privacy = str(v_stat.get("privacyStatus") or "")
    read_channel_id = str(v_snip.get("channelId") or "")
    read_channel_title = str(v_snip.get("channelTitle") or "")
    expected_ch = os.environ.get("AKAME_EXPECTED_CHANNEL_ID", "").strip()
    channel_matches = (not expected_ch) or (read_channel_id == expected_ch)

    output = {
        "status": "uploaded",
        "video_id": video_id,
        "url": f"https://youtu.be/{video_id}",
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "title": v_snip.get("title") or (result_payload.get("snippet") or {}).get("title") or args.title,
        "channel_id": read_channel_id,
        "channel_title": read_channel_title,
        "requestedPrivacy": privacy,
        "privacyStatus": read_privacy if is_verified else "",
        "publishAt": str(v_stat.get("publishAt") or "") if is_verified else "",
        "uploadStatus": str(v_stat.get("uploadStatus") or ""),
        "verified": is_verified,
        "privacy_verified": bool(is_verified and read_privacy),
        "channel_verified": bool(is_verified and read_channel_id and channel_matches),
    }
    if thumb_result is not None:
        output["thumbnail"] = thumb_result

    print(json.dumps(output, indent=2, ensure_ascii=False))


def _verify_uploaded_video(access_token: str, video_id: str) -> dict:
    """Read back the uploaded video from YouTube Data API to verify channel, privacyStatus, and publishAt."""
    url = f"https://www.googleapis.com/youtube/v3/videos?part=snippet,status&id={urllib.parse.quote(video_id)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8")).get("items") or []
            return items[0] if items else {}
    except Exception:
        return {}


def cmd_find_recent(args: argparse.Namespace) -> None:
    """Reconcile recently uploaded videos on the authorized channel before retrying an interrupted upload."""
    _bootstrap_env_files()
    token = _get_valid_access_token()
    ch_url = f"{YOUTUBE_CHANNELS_URL}?part=snippet,contentDetails&mine=true"
    req = urllib.request.Request(ch_url, headers={"Authorization": f"Bearer {token}"}, method="GET")
    with urllib.request.urlopen(req, timeout=20) as resp:
        ch_items = json.loads(resp.read().decode("utf-8")).get("items") or []
    if not ch_items:
        print(json.dumps({"found": False, "matches": []}, ensure_ascii=False))
        return
    ch = ch_items[0]
    uploads_pl = ((ch.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads") or ""
    if not uploads_pl:
        print(json.dumps({"found": False, "matches": []}, ensure_ascii=False))
        return

    pl_url = (
        "https://www.googleapis.com/youtube/v3/playlistItems"
        f"?part=contentDetails&playlistId={urllib.parse.quote(uploads_pl)}&maxResults={max(1, min(30, int(args.limit)))}"
    )
    req2 = urllib.request.Request(pl_url, headers={"Authorization": f"Bearer {token}"}, method="GET")
    with urllib.request.urlopen(req2, timeout=20) as resp:
        pl_items = json.loads(resp.read().decode("utf-8")).get("items") or []
    vids = [it["contentDetails"]["videoId"] for it in pl_items if (it.get("contentDetails") or {}).get("videoId")]
    matches = []
    if vids:
        v_url = f"https://www.googleapis.com/youtube/v3/videos?part=snippet,status&id={urllib.parse.quote(','.join(vids))}"
        req3 = urllib.request.Request(v_url, headers={"Authorization": f"Bearer {token}"}, method="GET")
        with urllib.request.urlopen(req3, timeout=20) as resp:
            v_items = json.loads(resp.read().decode("utf-8")).get("items") or []
        marker = (args.marker or "").strip()
        title_q = (args.title or "").strip().lower()
        for it in v_items:
            snip = it.get("snippet") or {}
            stat = it.get("status") or {}
            desc = str(snip.get("description") or "")
            tit = str(snip.get("title") or "")
            hit = (bool(marker) and marker in desc) or (not marker and bool(title_q) and tit.strip().lower() == title_q)
            if hit:
                vid = it["id"]
                matches.append({
                    "video_id": vid,
                    "url": f"https://youtu.be/{vid}",
                    "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
                    "title": tit,
                    "channel_id": snip.get("channelId", ""),
                    "channel_title": snip.get("channelTitle", ""),
                    "privacyStatus": stat.get("privacyStatus", ""),
                    "publishAt": stat.get("publishAt") or "",
                    "uploadStatus": stat.get("uploadStatus", ""),
                    "publishedAt": snip.get("publishedAt", ""),
                })
    print(json.dumps({"found": bool(matches), "matches": matches}, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YouTube Data API v3 Uploader")
    sub = parser.add_subparsers(dest="command", required=True)

    p_url = sub.add_parser("auth-url", help="Generate OAuth 2.0 PKCE URL for Desktop app client")
    p_url.set_defaults(func=cmd_auth_url)

    p_ex = sub.add_parser("auth-exchange", help="Exchange redirect URL or auth code for tokens")
    p_ex.add_argument("url_or_code", help="Full http://localhost/?code=... URL or authorization code")
    p_ex.set_defaults(func=cmd_auth_exchange)

    p_start = sub.add_parser("auth-start", help="Start OAuth 2.0 Device Flow authorization")
    p_start.set_defaults(func=cmd_auth_start)

    p_finish = sub.add_parser("auth-finish", help="Finish OAuth 2.0 Device Flow authorization")
    p_finish.add_argument("--wait", type=int, default=20, help="Max seconds to poll Google")
    p_finish.set_defaults(func=cmd_auth_finish)

    p_status = sub.add_parser("status", help="Check connection & channel info")
    p_status.add_argument("--refresh", action="store_true", help="Force refresh access token")
    p_status.set_defaults(func=cmd_status)

    p_upload = sub.add_parser("upload", help="Upload a video to YouTube")
    p_upload.add_argument("--file", required=True, help="Path to video file")
    p_upload.add_argument("--title", required=True, help="Video title")
    p_upload.add_argument("--description", default="", help="Video description")
    p_upload.add_argument("--tags", default="", help="Comma-separated tags")
    p_upload.add_argument("--category", default="22", help="YouTube category ID (default: 22 People & Blogs)")
    p_upload.add_argument(
        "--privacy",
        choices=["public", "unlisted", "private"],
        default="private",
        help="Visibility (default: private)",
    )
    p_upload.add_argument("--publish-at", dest="publish_at", default=None, help="ISO-8601 UTC schedule time, e.g. 2026-12-08T12:00:00Z")
    p_upload.add_argument("--thumbnail", default=None, help="Optional path to thumbnail image")
    p_upload.add_argument("--made-for-kids", action="store_true", help="Mark video as made for kids")
    p_upload.add_argument("--no-notify", action="store_true", help="Do not notify subscribers")
    p_upload.set_defaults(func=cmd_upload)

    p_recent = sub.add_parser("find-recent", help="Reconcile recently uploaded videos by run marker or title")
    p_recent.add_argument("--marker", default="", help="Unique run/job marker in video description")
    p_recent.add_argument("--title", default="", help="Exact title fallback if no marker")
    p_recent.add_argument("--limit", type=int, default=15)
    p_recent.set_defaults(func=cmd_find_recent)

    p_check = sub.add_parser("check", help="Read-only processing/region/status check (never changes privacy)")
    p_check.add_argument("--video-id", required=True)
    p_check.add_argument("--wait", type=int, default=0, help="Max seconds to wait for YouTube processing")
    p_check.add_argument("--min-wait", dest="min_wait", type=int, default=0, help="Min seconds to poll status")
    p_check.set_defaults(func=cmd_check)

    p_sched = sub.add_parser("schedule", help="Schedule an already-uploaded private video for future golden-hour publication")
    p_sched.add_argument("--video-id", required=True)
    p_sched.add_argument("--publish-at", dest="publish_at", required=True, help="ISO-8601 UTC publishAt time, e.g. 2026-12-27T11:30:00Z")
    p_sched.add_argument("--made-for-kids", action="store_true", help="Mark video as made for kids")
    p_sched.set_defaults(func=cmd_schedule)

    p_del = sub.add_parser("delete", help="Delete a YouTube video (manual owner tool only)")
    p_del.add_argument("--video-id", required=True)
    p_del.set_defaults(func=cmd_delete)

    return parser


def cmd_schedule(args: argparse.Namespace) -> None:
    """Schedule a private test video for automatic public release at golden hour via videos.update (zero re-upload)."""
    _bootstrap_env_files()
    token = _get_valid_access_token()
    url = "https://www.googleapis.com/youtube/v3/videos?part=status"
    body = json.dumps({
        "id": args.video_id,
        "status": {
            "privacyStatus": "private",
            "publishAt": args.publish_at,
            "selfDeclaredMadeForKids": bool(args.made_for_kids),
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
        },
        method="PUT",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:400]
        sys.stderr.write(f"Schedule failed (HTTP {exc.code}): {raw}\n")
        print(json.dumps({
            "scheduled": False,
            "video_id": args.video_id,
            "status_code": exc.code,
            "error": raw,
        }, ensure_ascii=False))
        sys.exit(1)

    verified = _verify_uploaded_video(token, args.video_id)
    v_stat = (verified.get("status") or {}) if isinstance(verified, dict) else {}
    p_stat = (payload.get("status") or {}) if isinstance(payload, dict) else {}
    read_privacy = str(v_stat.get("privacyStatus") or p_stat.get("privacyStatus") or "")
    read_publish_at = str(v_stat.get("publishAt") or p_stat.get("publishAt") or "")
    is_verified = bool(verified and verified.get("id") == args.video_id and read_publish_at)
    print(json.dumps({
        "scheduled": bool(read_publish_at),
        "verified": is_verified,
        "video_id": args.video_id,
        "privacyStatus": read_privacy,
        "publishAt": read_publish_at,
        "requestedPublishAt": args.publish_at,
    }, ensure_ascii=False))


def cmd_delete(args: argparse.Namespace) -> None:
    _bootstrap_env_files()
    token = _get_valid_access_token()
    url = f"https://www.googleapis.com/youtube/v3/videos?id={urllib.parse.quote(args.video_id)}"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"}, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ok = resp.status in (200, 204)
            print(json.dumps({"deleted": ok, "video_id": args.video_id, "status": resp.status}))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")[:250]
        print(json.dumps({"deleted": exc.code == 404, "video_id": args.video_id, "status": exc.code, "detail": raw}))


REASON_VI = {
    "copyright": "Vi phạm bản quyền",
    "duplicate": "Trùng video đã có",
    "inappropriate": "Nội dung không phù hợp",
    "legal": "Vấn đề pháp lý",
    "termsOfUse": "Vi phạm điều khoản",
    "trademark": "Vi phạm nhãn hiệu",
    "uploaderAccountClosed": "Tài khoản bị đóng",
    "uploaderAccountSuspended": "Tài khoản bị tạm khóa",
    "length": "Video quá dài",
}


def interpret_video_status(item: dict, video_id: str) -> dict:
    """Pure parser for YouTube Data API v3 video resource.

    Correctly separates:
      - absent regionRestriction.allowed / .blocked keys vs empty arrays []
      - upload/processing state vs territorial restriction vs rejection/claim vs unverified Studio Checks
    Never labels uploadStatus=='processed' as 'Sạch bản quyền'.
    """
    snip = item.get("snippet") or {}
    st = item.get("status") or {}
    cd = item.get("contentDetails") or {}
    rr = cd.get("regionRestriction")
    rr = rr if isinstance(rr, dict) else {}
    pd = item.get("processingDetails") or {}

    upload_status = str(st.get("uploadStatus") or "")
    proc_status = str(pd.get("processingStatus") or "")
    rejection_reason = str(st.get("rejectionReason") or "")
    failure_reason = str(st.get("failureReason") or "")
    reason = rejection_reason or failure_reason

    allowed_present = "allowed" in rr and rr["allowed"] is not None
    blocked_present = "blocked" in rr and rr["blocked"] is not None
    allowed = sorted(str(x).upper() for x in (rr.get("allowed") or [])) if allowed_present else None
    blocked = sorted(str(x).upper() for x in (rr.get("blocked") or [])) if blocked_present else None

    # 1. Territorial restriction semantics per YouTube Data API v3:
    #    - allowed=[] (present & empty) => viewable NOWHERE (blocked worldwide)
    #    - allowed=[...] (non-empty)    => viewable ONLY in listed regions
    #    - blocked=[] (present & empty) => NO region blocked
    #    - blocked=[...] (non-empty)    => blocked in listed regions
    region_state = "unrestricted"
    region_label = ""
    if allowed_present:
        if len(allowed or []) == 0:
            region_state = "blocked_all"
            region_label = "Giới hạn lãnh thổ: không có quốc gia nào được phép xem (allowed=[])"
        elif "VN" not in (allowed or []):
            region_state = "blocked_vn"
            region_label = f"Giới hạn lãnh thổ: chỉ xem được ở {len(allowed or [])} vùng (không gồm Việt Nam)"
        else:
            region_state = "allowed_subset"
            region_label = f"Giới hạn lãnh thổ: chỉ xem được ở {len(allowed or [])} vùng (có Việt Nam)"
    elif blocked_present and len(blocked or []) > 0:
        if "VN" in (blocked or []):
            region_state = "blocked_vn"
            region_label = f"Giới hạn lãnh thổ: bị chặn xem ở Việt Nam ({len(blocked or [])} vùng bị chặn)"
        else:
            region_state = "blocked_some"
            region_label = f"Giới hạn lãnh thổ: bị chặn xem ở {len(blocked or [])} vùng"

    # 2. Processing & upload state
    if upload_status in ("rejected", "failed", "deleted"):
        processing_state = upload_status
    elif upload_status == "processed" and proc_status in ("", "succeeded"):
        processing_state = "succeeded"
    elif proc_status in ("failed", "terminated"):
        processing_state = "failed"
    elif upload_status in ("uploaded", "") or proc_status == "processing":
        processing_state = "processing"
    else:
        processing_state = "unknown"

    # 3. Claim/rejection state (Data API v3 does not expose Content ID claims directly!)
    if upload_status == "rejected" and rejection_reason == "copyright":
        claim_state = "rejected_copyright"
    elif upload_status in ("rejected", "failed"):
        claim_state = "rejected_other"
    else:
        claim_state = "unverified_needs_studio"

    res = {
        "video_id": video_id,
        "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        "channel_id": str(snip.get("channelId") or ""),
        "channel_title": str(snip.get("channelTitle") or ""),
        "title": str(snip.get("title") or ""),
        "upload_status": upload_status,
        "processing_status": proc_status,
        "processing_state": processing_state,
        "region_state": region_state,
        "claim_state": claim_state,
        "auth_error": False,
        "privacy": str(st.get("privacyStatus") or ""),
        "publish_at": str(st.get("publishAt") or ""),
        "reason": reason,
        "blocked_regions": blocked if blocked is not None else [],
        "allowed_regions": allowed if allowed is not None else [],
        "allowed_present": allowed_present,
        "blocked_present": blocked_present,
    }

    if processing_state in ("rejected", "failed", "deleted"):
        res["verdict"] = "rejected"
        res["label"] = f"YouTube từ chối/lỗi xử lý: {REASON_VI.get(reason, reason or processing_state)}"
    elif region_state == "blocked_all":
        res["verdict"] = "region_blocked_all"
        res["label"] = region_label
    elif region_state == "blocked_vn":
        res["verdict"] = "region_blocked_vn"
        res["label"] = region_label
    elif region_state in ("blocked_some", "allowed_subset"):
        res["verdict"] = "region_restricted"
        res["label"] = region_label
    elif processing_state == "succeeded":
        res["verdict"] = "needs_studio_check"
        res["label"] = "Đã xử lý trên YouTube · Cần xem mục Kiểm tra trong Studio"
    elif processing_state == "processing":
        res["verdict"] = "processing"
        res["label"] = "YouTube đang xử lý video"
    else:
        res["verdict"] = "unknown"
        res["label"] = "Chưa xác định trạng thái · Cần xem mục Kiểm tra trong Studio"
    return res


def _check_once(access_token: str, video_id: str) -> dict:
    url = (
        "https://www.googleapis.com/youtube/v3/videos"
        f"?part=snippet,status,contentDetails,processingDetails&id={urllib.parse.quote(video_id)}"
    )
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {access_token}"}, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    items = payload.get("items") or []
    if not items:
        return {
            "verdict": "removed",
            "processing_state": "deleted",
            "region_state": "unknown",
            "claim_state": "unknown",
            "auth_error": False,
            "label": "Video đã bị gỡ hoặc không còn tồn tại trên kênh",
            "video_id": video_id,
            "studio_url": f"https://studio.youtube.com/video/{video_id}/edit",
        }
    return interpret_video_status(items[0], video_id)


def cmd_check(args: argparse.Namespace) -> None:
    _bootstrap_env_files()
    start_t = time.time()
    deadline = start_t + max(0, args.wait)
    min_deadline = start_t + max(0, min(args.min_wait, args.wait))
    res: dict = {
        "verdict": "error",
        "processing_state": "unknown",
        "region_state": "unknown",
        "claim_state": "unknown",
        "auth_error": False,
        "label": "Không kiểm tra được trạng thái video trên YouTube",
        "video_id": args.video_id,
        "studio_url": f"https://studio.youtube.com/video/{args.video_id}/edit",
    }
    while True:
        try:
            token = _get_valid_access_token()
            res = _check_once(token, args.video_id)
        except urllib.error.HTTPError as exc:
            is_auth = exc.code in (401, 403)
            res = {
                "verdict": "auth_error" if is_auth else "error",
                "processing_state": "unknown",
                "region_state": "unknown",
                "claim_state": "unknown",
                "auth_error": is_auth,
                "label": f"Lỗi xác thực YouTube (HTTP {exc.code})" if is_auth else f"Lỗi kiểm tra YouTube (HTTP {exc.code})",
                "video_id": args.video_id,
                "studio_url": f"https://studio.youtube.com/video/{args.video_id}/edit",
            }
        except Exception as exc:
            low_e = str(exc).lower()
            is_auth = any(k in low_e for k in ("invalid_grant", "unauthorized", "not authorized", "token"))
            res = {
                "verdict": "auth_error" if is_auth else "error",
                "processing_state": "unknown",
                "region_state": "unknown",
                "claim_state": "unknown",
                "auth_error": is_auth,
                "label": f"Lỗi xác thực YouTube: {str(exc)[:140]}" if is_auth else f"Lỗi kiểm tra YouTube: {str(exc)[:140]}",
                "video_id": args.video_id,
                "studio_url": f"https://studio.youtube.com/video/{args.video_id}/edit",
            }
        if res["verdict"] in ("rejected", "region_blocked_all", "region_blocked_vn", "region_restricted", "removed", "auth_error"):
            break
        now = time.time()
        if now >= deadline:
            break
        if res["verdict"] == "needs_studio_check" and now >= min_deadline:
            break
        time.sleep(30)
    res["checked_at"] = int(time.time())
    print(json.dumps(res, ensure_ascii=False))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
