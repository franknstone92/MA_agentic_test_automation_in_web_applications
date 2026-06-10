from browser_use import Browser
from browser_use.actor.page import Page
import base64
from pathlib import Path

class BrowserManager:
    def __init__(self):
        self.browser = Browser(
            keep_alive=True, 
            headless=True,
        )
        self.is_started = False

    async def start(self):
        if not self.is_started:
            await self.browser.start()
            self.is_started = True

    async def stop(self):
        if self.is_started:
            await self.browser.stop()
            self.is_started = False

    async def get_browser(self) -> Browser:
        return self.browser
    
    async def goto(self, url: str):
        page = await self.browser.must_get_current_page()
        await page.goto(url)

    async def get_DOM(self) -> str:
        page = await self.browser.must_get_current_page()
        return await page.evaluate("() => document.documentElement.outerHTML")
    
    async def get_stripped_DOM(self) -> str:
        return await self.browser.get_state_as_text()
    
    async def get_URL(self) -> str:
        return await self.browser.get_current_page_url()
    
    async def screenshot(self, path: str):
        page = await self.browser.must_get_current_page()
        await self.save_screenshot(page, path)

    async def save_screenshot(self, page:Page, path: str, format: str = "png", quality: int | None = None):
        """
        Takes a screenshot using page.screenshot() and saves it to a file.
        """
        b64_data = await page.screenshot(format=format, quality=quality)
        image_data = base64.b64decode(b64_data)
        
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_bytes(image_data)