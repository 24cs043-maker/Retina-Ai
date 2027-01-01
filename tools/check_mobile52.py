"""Touch test. Start the Streamlit app on localhost port 8592 and run with Playwright Chromium."""

from playwright.sync_api import sync_playwright
import os

with sync_playwright() as pw:
    b = pw.chromium.launch(
        executable_path=os.environ.get("RETINAAI_TEST_CHROMIUM"),
        headless=True,
        args=["--disable-dev-shm-usage"],
    )
    p = b.new_page(
        viewport={"width": 390, "height": 844}, has_touch=True, is_mobile=True
    )
    p.route(
        "**/*",
        lambda r: (
            r.continue_()
            if r.request.url.startswith(("http://127.0.0.1", "data:", "blob:"))
            else r.abort()
        ),
    )
    p.goto("http://127.0.0.1:8592")
    p.get_by_text("Your workspace", exact=True).wait_for(timeout=40000)
    main = p.locator(".stMain")
    bar = p.locator(".st-key-topbar")
    links = p.locator(".st-key-navlinks a")

    def check(w):
        assert links.count() == 7
        sizes = links.evaluate_all(
            """links=>links.map(a=>{let r=a.getBoundingClientRect();return [r.left,r.top,r.right,r.bottom,a.contains(document.elementFromPoint(r.left+r.width/2,r.top+r.height/2)),a.scrollWidth-a.clientWidth]})"""
        )
        for i, (l, t, r, d, active, over) in enumerate(sizes):
            assert l >= 0 and r <= w + 0.5 and d - t >= 43.9 and active and over < 3, (
                w,
                i,
                sizes,
            )
            for x, y, X, Y, _, _ in sizes[:i]:
                assert min(r, X) - max(l, x) < 0.5 or min(d, Y) - max(t, y) < 0.5, sizes
        assert main.evaluate("e=>e.scrollWidth-e.clientWidth") < 3, (w, "overflow")

    for w, h in [
        (320, 640),
        (360, 740),
        (390, 844),
        (412, 915),
        (640, 800),
        (768, 1024),
        (820, 1180),
        (844, 390),
        (970, 820),
        (1051, 790),
        (1280, 850),
    ]:
        p.set_viewport_size(dict(width=w, height=h))
        main.evaluate("e=>e.scrollTop=0")
        p.wait_for_timeout(320)
        check(w)
        main.evaluate("e=>e.scrollTop=1000")
        p.wait_for_timeout(300)
        check(w)
        assert bar.bounding_box()["y"] >= -0.5
        print("layout", w, h, flush=True)
    p.set_viewport_size(dict(width=360, height=780))
    for index, key in [
        (1, "Register patient"),
        (2, "Patient"),
        (3, "Open screening"),
        (4, "Demo readings"),
        (5, "Check analysis service"),
        (6, "Data and privacy"),
        (0, "Your workspace"),
    ]:
        main.evaluate("e=>e.scrollTop=1000")
        p.wait_for_timeout(400)
        check(360)
        links.nth(index).tap(timeout=5000)
        p.get_by_text(key, exact=True).first.wait_for(timeout=20000)
        p.wait_for_timeout(450)
        print("navigation", index, key, p.url, flush=True)
        assert p.locator("[data-testid=stException]").count() == 0
    b.close()
