"""Open the built page in Chrome and exercise every tab, including the rankings toggle."""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
URL = (ROOT / "index.html").resolve().as_uri()


def main():
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        for tag, width, height in (("desktop", 1280, 800), ("mobile", 390, 844)):
            page = browser.new_page(viewport={"width": width, "height": height})
            page.on("pageerror", lambda e: errors.append(f"{tag} pageerror: {e}"))
            page.goto(URL + "#/", wait_until="domcontentloaded")
            page.wait_for_selector("a.club")
            clubs = page.locator("a.club").count()
            if clubs < 16:
                errors.append(f"{tag} home shows {clubs} clubs")
            page.locator("a.club").first.click()
            page.wait_for_selector("h1")
            if page.locator("h1").count() < 1:
                errors.append(f"{tag} club page has no heading")

            page.goto(URL + "#/finder")
            page.wait_for_selector("#rt")
            if "targets for" not in page.text_content("#rt"):
                errors.append(f"{tag} finder did not list targets")

            page.goto(URL + "#/replace")
            page.wait_for_selector("#rq")
            page.fill("#rq", "saka")
            page.wait_for_timeout(300)

            page.goto(URL + "#/rankings")
            page.wait_for_selector("#rkT")
            two = page.text_content("#rkT")
            two_count = page.text_content("#rkS")
            if "last 2 seasons" not in two:
                errors.append(f"{tag} rankings did not open on last 2 seasons ({two})")
            page.click("#rkSeason button[data-v=cur]")
            page.wait_for_timeout(200)
            cur = page.text_content("#rkT")
            cur_count = page.text_content("#rkS")
            if "this season" not in cur:
                errors.append(f"{tag} rankings toggle did not switch to this season ({cur})")
            if "season=cur" not in page.url:
                errors.append(f"{tag} rankings toggle did not update the URL ({page.url})")
            if cur_count == two_count:
                errors.append(f"{tag} rankings toggle left the player count unchanged ({cur_count})")
            page.click("#rkSeason button[data-v=two]")
            page.wait_for_timeout(200)
            back = page.text_content("#rkT")
            if "last 2 seasons" not in back:
                errors.append(f"{tag} rankings toggle did not switch back ({back})")

            ids = page.evaluate("""() => {
                const named = n => D.players.find(p => p[1].toLowerCase().includes(n));
                return [named('saka')[0], named('yamal')[0]];
            }""")
            page.goto(URL + f"#/compare?a={ids[0]}&b={ids[1]}")
            page.wait_for_selector("#cmp")
            if page.locator("#rad2").count() < 1:
                errors.append(f"{tag} compare chart is missing")
            page.click("#cpSeason button[data-v=cur]")
            page.wait_for_timeout(200)
            if "season=cur" not in page.url:
                errors.append(f"{tag} compare toggle did not update the URL")

            page.goto(URL + "#/about")
            page.wait_for_selector("h1")
            about = page.text_content("h1")
            if "How Scout Lab works" not in about:
                errors.append(f"{tag} method tab did not load ({about})")
            print(f"{tag}: clubs {clubs}, rankings '{two}' -> '{cur}', compare ok")
            page.close()
        browser.close()
    if errors:
        print("browser checks failed:")
        for e in errors:
            print(" -", e)
        return 1
    print("browser checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
