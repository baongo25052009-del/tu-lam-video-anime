"""Browser regression suite. All traffic, including GitHub writes, stays in a local fixture."""
import base64
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent / "docs"
APP = "https://studio.invalid/"
FILM = "Sintel — Blender Foundation"
LINK = "https://archive.org/download/Sintel/sintel-2048-stereo.mp4"
MOVIE = dict(title=dict(english=FILM, romaji="Sintel"), id=42, episodes=1, status="FINISHED",
             studios=dict(nodes=[]), genres=["Fantasy"], coverImage=dict(large="./hero_3d.jpg"))


def exercise(browser, width, failed=False):
    ctx = browser.new_context(viewport={"width": width, "height": 812}, has_touch=width<650, is_mobile=width<650)
    p = ctx.new_page()
    p.set_default_timeout(3500)
    errors, sends = [], []
    p.on("pageerror", lambda err: errors.append(str(err)))
    if failed:
        p.add_init_script("""for (const key of ["localStorage","sessionStorage"])
          Object.defineProperty(window, key, {get(){ throw Error("storage blocked") }});""")
    def respond(route):
        req = route.request
        path = urlsplit(req.url).path
        if req.url.startswith(APP):
            resource = ROOT / (path[1:] or "index.html")
            return route.fulfill(path=resource) if resource.is_file() else route.abort()
        headers = {"Access-Control-Allow-Origin":"*", "Access-Control-Allow-Methods":"GET,POST,OPTIONS",
                   "Access-Control-Allow-Headers":"* ,Authorization,Content-Type,Cache-Control,Pragma"}
        def reply(obj, status=200):
            route.fulfill(status=status, headers=headers, json=obj)
        if req.method=="OPTIONS":return reply({})
        if "anilist.co" in req.url:
            return reply({"data":{"Page":{"pageInfo":{"hasNextPage":False},"media":[MOVIE]}}})
        if path.endswith("studio_config.json"):return reply({"auto_upload":True,"auto_pick_mode":True})
        if path.endswith("/dispatches"):
            sends.append((path,req.post_data_json["inputs"]))
            return route.fulfill(status=204,headers=headers)
        if req.headers.get('authorization')=='Bearer invalid':
            return reply({"message":"Bad credentials"},401)
        if path.endswith("/actions/workflows"):return reply({"workflows":[{"name":"test"}]})
        if path.endswith("/runs"):
            if failed:return reply({"message":"Rate limit"},403)
            return reply({"workflow_runs":[{"id":42,"status":"completed","conclusion":"failure",
                           "display_title":"Máy 1 · Sintel (Tập 1-1)","html_url":"https://github.com/"}]})
        if path.endswith("_status.json"):
            data = {"run_id":"42","status":"error","source_verified":False,"downloaded_eps":0,
                    "found_eps":[],"total_eps":1,"selected_start":1,"selected_end":1,"step":1,
                    "current_ep":1,"publish_mode":"preview","source_mode":"links","anime":FILM,"logs":[]}
            if path.endswith("s2_status.json"):
                data.update(step=5, source_verified=True, downloaded_eps=1, found_eps=[1],
                            source_mode="search", publish_mode="golden_hour",
                            error_detail="Tập 1: số khung hình khi xuất khác lịch cắt theo lời.")
            if '/contents/' in path:return reply({"content":base64.b64encode(json.dumps(data).encode()).decode()})
            return reply(data)
        if path.endswith("artifacts"):return reply({"artifacts":[],"total_count":0})
        if path.endswith(".json"):return reply([])
        return route.abort()
    p.route("**/*", respond)
    def go(name):
        if name=="home": p.goto(APP,wait_until="domcontentloaded")
        else: p.locator(f'[data-view="{name}"]:visible').first.click()
        p.wait_for_selector("#view-"+name)
        assert p.evaluate("document.body.scrollWidth<=innerWidth+1"), name
    def choose(group,mode):
        p.locator(f'#{group}PubGroup [data-pub="{mode}"]').click()
    def fill(key,v):
        p.locator("#"+key).fill(v)
    def save(v):
        fill("inKey",v)
        p.locator("#btnSaveKey").click()
    go("home")
    p.wait_for_selector("#btnRetry1")
    assert "1/1 tập" not in p.inner_text("#p1Facts")
    if failed:
        p.wait_for_selector("#retryNet")
        go("catalog")
        p.wait_for_selector("#hotGrid [data-pick-title]")
        go("sources")
        fill("mName",FILM)
        fill("mUrls",LINK)
        p.locator("#btnRunMan").click()
        p.wait_for_selector("#pendingBox")
        save("invalid")
        p.wait_for_function("""document.querySelector('#keyNote').textContent.includes("Chưa lưu")""")
        assert p.is_disabled("#pendingRun")
        save("fixture")
        p.wait_for_function("!document.querySelector('#pendingRun').disabled")
        assert not sends
        p.locator("#pendingRun").click()
        p.wait_for_selector("#view-home")
        assert len(sends)==1 and sends[0][1]["publish_mode"]=="preview" and sends[0][1]["urls"]==LINK
        assert not errors, errors
        print(width, "PASS blocked storage + GitHub failure + offline retry + bad and good key")
        ctx.close()
        return
    p.wait_for_selector("#btnRetry2")
    assert p.inner_text("#p2StatePill")=="Lượt trước bị lỗi"
    assert "Máy 2 đang rảnh" in p.inner_text("#p2MachineNote")
    assert "Ghép hình với lời đọc" in p.inner_text("#p2StepNow")
    assert "Đã cập nhật cách ghép" in p.inner_text("#p2Sub")
    p.locator("#btnRetry2").click()
    assert p.input_value("#mSrv")=="cloud"
    assert p.is_checked('input[name="manPub"][value="preview"]')
    assert not sends
    p.locator('[data-view="home"]:visible').first.click()
    p.locator("#btnRetry1").click()
    assert p.input_value("#mName")==FILM
    assert p.input_value("#mEnd")=="1"
    assert not sends
    fill("mName","")
    assert p.is_disabled("#btnRunMan")
    fill("mUrls","incorrect")
    assert p.is_disabled("#btnRunMan")
    fill("mUrls",LINK+"\n"+LINK)
    assert p.is_disabled("#btnRunMan")
    fill("mName",FILM)
    fill("mUrls",LINK)
    fill("mStart","9")
    assert p.input_value("#mEnd")=="9"
    p.locator("#btnRunMan").click()
    p.wait_for_selector("#pendingBox")
    assert not sends and "preview" in p.inner_text("#pendingDetails")
    save("fixture")
    p.wait_for_function("!document.querySelector('#pendingRun').disabled")
    p.locator("#pendingRun").click()
    p.wait_for_selector("#view-home")
    assert len(sends)==1 and sends[-1][1]["ep_end"]=="9"
    assert sends[-1][1]["urls"]==LINK and sends[-1][1]["auto_upload"]=="false"
    for mode in ["private","golden_hour","public","preview"]:
        for group in ["man","pick"]:
            go("home")
            p.wait_for_selector("#btnRetry1")
            if group=="man":
                go("sources")
                fill("mName",FILM)
                fill("mUrls",LINK)
                p.select_option("#mSrv","cloud")
                button = "#btnRunMan"
            else:
                go("catalog")
                p.locator("#hotGrid [data-pick-title]").first.click()
                p.select_option("#pickSrv","live")
                button = "#btnConfirmPick"
            choose(group,mode)
            count=len(sends)
            p.locator(button).click()
            p.wait_for_selector("#view-home")
            path, data = sends[-1]
            assert len(sends)==count+1
            assert ("cloud_agent_1" in path)==(group=="pick")
            assert data["publish_mode"]==mode and data["auto_upload"]==str(mode!="preview").lower(), data
            assert data["anime"]==FILM
            assert data["urls"]==(LINK if group=="man" else "")
            assert data["ep_end"]=="1"
    go("videos")
    p.wait_for_function('document.querySelector("#previewStatus").textContent.includes("Chưa có")')
    go("settings")
    assert not errors, errors
    print(width, "PASS navigation, retry, input validation, preserved job, 8 dispatch variants")
    ctx.close()


if __name__=="__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM", "/usr/bin/chromium"), args=["--no-sandbox"])
        exercise(browser, 390, failed=True)
        for w in (360, 1366):
            exercise(browser, w)
        browser.close()
