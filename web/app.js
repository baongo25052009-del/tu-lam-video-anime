const $ = (id) => document.getElementById(id);

let currentState = null;
let toastTimer = null;

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || "Có lỗi nhỏ, thử bấm lại nhé.");
  }
  return data;
}

function renderState(data) {
  currentState = data;
  const sys = data.system || {};

  // Top status
  const dot = $("sysDot");
  const sysText = $("sysText");
  dot.className = "dot " + (data.running ? "busy" : sys.ready ? "" : "off");
  if (data.running && data.active_job) {
    sysText.textContent = `Đang làm: ${data.active_job.anime} (${data.active_job.percent}%)`;
  } else if (sys.ready) {
    sysText.textContent = data.settings.repeat_daily
      ? "Sẵn sàng (đang bật tự chạy mỗi ngày)"
      : "Sẵn sàng hoạt động";
  } else {
    sysText.textContent = "Chưa sẵn sàng";
  }
  if (sys.voice_label) {
    $("voiceText").textContent = sys.voice_label;
  }

  // Sync settings controls without interrupting focus
  const s = data.settings || {};
  $("swAutoUpload").checked = !!s.auto_upload;
  $("swRepeatDaily").checked = !!s.repeat_daily;
  if (document.activeElement !== $("selEpCount")) {
    $("selEpCount").value = String(s.ep_count || 8);
  }
  if (document.activeElement !== $("selPostTime")) {
    $("selPostTime").value = s.post_time || "now";
  }

  // Disable start buttons while busy
  const busy = !!data.running;
  $("btnStartAuto").disabled = busy;
  $("btnStartAuto").textContent = busy
    ? "Máy đang tự làm phim..."
    : "Tự tìm phim hot & chạy ngay";
  $("btnStartManual").disabled = busy;

  // Render active or last job card
  const job = data.active_job || data.last_job;
  const pCard = $("progressCard");
  if (job) {
    pCard.classList.remove("hidden");
    const epTag = job.total_eps ? ` — Tập ${job.current_ep || 1}/${job.total_eps}` : "";
    $("jobTitle").textContent = `${job.anime}${job.status === "running" ? epTag : ""}`;
    $("jobMessage").textContent = job.message || "";
    const pct = job.status === "done" ? 100 : (job.percent || 0);
    const bar = $("barFill");
    bar.style.width = `${pct}%`;
    bar.className = "bar-fill" + (job.status === "done" ? " done" : "");
    $("btnStop").classList.toggle("hidden", !busy);

    const steps = data.steps || [];
    const curStep = job.step || 1;
    $("stepsList").innerHTML = steps
      .map((name, i) => {
        const num = i + 1;
        let cls = "step-pill";
        if (job.status === "done" || num < curStep) cls += " done";
        else if (num === curStep && job.status === "running") cls += " active";
        const icon = cls.includes("done") ? "✓" : String(num);
        return `<li class="${cls}"><span class="step-num">${icon}</span><span>${escapeHtml(name)}</span></li>`;
      })
      .join("");

    $("logLines").textContent = (job.logs || []).join("\n") || "Chưa có ghi nhận.";
  } else {
    pCard.classList.add("hidden");
  }

  // Completed videos
  const list = data.completed || [];
  $("doneCount").textContent = list.length ? `${list.length} video` : "";
  const wrap = $("completedList");
  if (!list.length) {
    wrap.innerHTML = `<p class="empty-note">Chưa có video nào hoàn thành. Bấm nút đỏ ở trên để máy tự làm bộ đầu tiên.</p>`;
  } else {
    wrap.innerHTML = list
      .map((item) => {
        const thumb = item.has_thumb
          ? `<img class="video-thumb" src="/media/${encodeURIComponent(item.id)}/thumb" alt="${escapeHtml(item.anime)}" loading="lazy" />`
          : `<div class="video-thumb"></div>`;
        const badge = item.youtube_url
          ? `<span class="badge-ok">${escapeHtml(item.status)}</span>`
          : `<span class="badge-wait">${escapeHtml(item.status)}</span>`;
        const ytBtn = item.youtube_url
          ? `<a class="btn btn-primary btn-sm" href="${escapeAttr(item.youtube_url)}" target="_blank" rel="noopener">Mở trên YouTube</a>`
          : `<button class="btn btn-primary btn-sm" type="button" onclick="uploadVideo('${escapeAttr(item.id)}')">Đăng lên YouTube ngay</button>`;
        const previewBtn = item.has_video
          ? `<button class="btn btn-secondary btn-sm" type="button" onclick="openPreview('${escapeAttr(item.id)}', '${escapeAttr(item.title)}')">Xem thử</button>`
          : "";
        const dlBtn = item.has_video
          ? `<a class="btn btn-secondary btn-sm" href="/media/${encodeURIComponent(item.id)}/video?download=1">Tải về máy</a>`
          : "";
        return `
          <article class="video-row">
            ${thumb}
            <div class="video-info">
              <h3>${escapeHtml(item.title)}</h3>
              <div class="video-meta">
                ${badge}
                <span>${item.episodes} tập</span>
                ${item.duration_text ? `<span>Thời lượng: ${escapeHtml(item.duration_text)}</span>` : ""}
                ${item.created_at ? `<span>Ngày: ${escapeHtml(item.created_at)}</span>` : ""}
              </div>
              <div class="video-actions">
                ${ytBtn}
                ${previewBtn}
                ${dlBtn}
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }
}

async function loadHot(query = "") {
  const grid = $("hotGrid");
  grid.innerHTML = `<p class="empty-note">Đang tìm phim...</p>`;
  try {
    const data = await api(`/api/hot?q=${encodeURIComponent(query)}`);
    const items = data.items || [];
    if (!items.length) {
      grid.innerHTML = `<p class="empty-note">Không tìm thấy phim nào khớp tên đó. Thử gõ tên tiếng Anh hoặc tên Nhật.</p>`;
      return;
    }
    grid.innerHTML = items
      .map((m) => {
        const meta = [
          m.episodes ? `${m.episodes} tập` : "Đang chiếu",
          m.score ? `Điểm ${m.score}` : "",
          m.year ? String(m.year) : "",
        ].filter(Boolean).join(" · ");
        const btnText = m.already_done ? "Làm lại phim này" : "Làm phim này";
        const eps = m.episodes ? Math.min(m.episodes, (currentState?.settings?.ep_count) || 8) : ((currentState?.settings?.ep_count) || 8);
        return `
          <article class="anime-item">
            <img class="anime-poster" src="${escapeAttr(m.cover)}" alt="${escapeAttr(m.title)}" loading="lazy" />
            <div class="anime-body">
              <div class="anime-name" title="${escapeAttr(m.title)}">${escapeHtml(m.title)}</div>
              <div class="anime-meta">${escapeHtml(meta)}</div>
              <button class="btn btn-secondary btn-sm" type="button" onclick="pickAnime('${escapeAttr(m.title)}', ${eps})">${btnText}</button>
            </div>
          </article>
        `;
      })
      .join("");
  } catch (err) {
    grid.innerHTML = `<p class="empty-note">${escapeHtml(err.message)}</p>`;
  }
}

async function refreshState() {
  try {
    const data = await api("/api/state");
    renderState(data);
  } catch (_) {}
}

async function saveSetting(patch, note) {
  try {
    await api("/api/settings", { method: "POST", body: JSON.stringify(patch) });
    if (note) showToast(note);
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
}

window.pickAnime = async function (title, eps) {
  try {
    await api("/api/start-anime", {
      method: "POST",
      body: JSON.stringify({ anime: title, ep_start: 1, ep_end: eps }),
    });
    showToast(`Đã bắt đầu tự động làm bộ: ${title}`);
    window.scrollTo({ top: 0, behavior: "smooth" });
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
};

window.uploadVideo = async function (jobId) {
  showToast("Đang đăng lên YouTube (tắt chuông người đăng ký cũ)...");
  try {
    const res = await api(`/api/upload/${encodeURIComponent(jobId)}`, { method: "POST" });
    showToast(res.message || "Đã đăng YouTube xong!");
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
};

window.openPreview = function (jobId, title) {
  $("modalTitle").textContent = title;
  const player = $("modalPlayer");
  player.src = `/media/${encodeURIComponent(jobId)}/video`;
  $("videoModal").classList.remove("hidden");
  player.play().catch(() => {});
};

function closeModal() {
  const player = $("modalPlayer");
  player.pause();
  player.removeAttribute("src");
  player.load();
  $("videoModal").classList.add("hidden");
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
}

// Event bindings
$("btnStartAuto").addEventListener("click", async () => {
  try {
    await api("/api/start-auto", { method: "POST" });
    showToast("Máy đã tự bắt đầu săn phim hot và làm từ A đến Z!");
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
});

$("btnStop").addEventListener("click", async () => {
  try {
    const res = await api("/api/stop", { method: "POST" });
    showToast(res.message || "Đang dừng lại...");
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
});

$("swAutoUpload").addEventListener("change", (e) => {
  saveSetting(
    { auto_upload: e.target.checked },
    e.target.checked ? "Đã bật: làm xong tự đăng YouTube (tắt chuông)." : "Đã tắt tự đăng — làm xong sẽ lưu lại để xem trước."
  );
});

$("swRepeatDaily").addEventListener("change", (e) => {
  saveSetting(
    { repeat_daily: e.target.checked },
    e.target.checked ? "Đã bật: tự động làm thêm 1 bộ mới mỗi ngày." : "Đã tắt chế độ tự chạy hằng ngày."
  );
});

$("selEpCount").addEventListener("change", (e) => {
  const n = Number(e.target.value);
  $("inEpEnd").value = String(n);
  saveSetting({ ep_count: n }, `Đã đổi thành ${n} tập mỗi video.`);
});

$("selPostTime").addEventListener("change", (e) => {
  saveSetting({ post_time: e.target.value }, "Đã lưu khung giờ tự đăng YouTube.");
});

$("tabHotBtn").addEventListener("click", () => {
  $("tabHotBtn").classList.add("active");
  $("tabHotBtn").setAttribute("aria-selected", "true");
  $("tabManualBtn").classList.remove("active");
  $("tabManualBtn").setAttribute("aria-selected", "false");
  $("panelHot").classList.remove("hidden");
  $("panelManual").classList.add("hidden");
});

$("tabManualBtn").addEventListener("click", () => {
  $("tabManualBtn").classList.add("active");
  $("tabManualBtn").setAttribute("aria-selected", "true");
  $("tabHotBtn").classList.remove("active");
  $("tabHotBtn").setAttribute("aria-selected", "false");
  $("panelManual").classList.remove("hidden");
  $("panelHot").classList.add("hidden");
});

$("searchForm").addEventListener("submit", (e) => {
  e.preventDefault();
  loadHot($("searchInput").value.trim());
});

$("panelManual").addEventListener("submit", async (e) => {
  e.preventDefault();
  const anime = $("inAnimeName").value.trim();
  const ep_start = Number($("inEpStart").value || 1);
  const ep_end = Number($("inEpEnd").value || 8);
  const urls = $("inUrls").value.trim();
  try {
    await api("/api/start-anime", {
      method: "POST",
      body: JSON.stringify({ anime, ep_start, ep_end, urls }),
    });
    showToast("Đã bắt đầu tự động làm phim!");
    window.scrollTo({ top: 0, behavior: "smooth" });
    refreshState();
  } catch (err) {
    showToast(err.message);
  }
});

$("btnCloseModal").addEventListener("click", closeModal);
$("videoModal").addEventListener("click", (e) => {
  if (e.target === $("videoModal")) closeModal();
});

// Boot
refreshState().then(() => loadHot());
setInterval(refreshState, 3000);
