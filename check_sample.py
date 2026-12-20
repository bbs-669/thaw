"""Offline desktop and mobile smoke tests for the unpaired watch demo."""
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b=p.chromium.launch(executable_path=os.getenv('CHROMIUM'))
    for width,height in [(1440,960),(390,844)]:
        page=b.new_page(viewport={'width':width,'height':height})
        page.set_default_timeout(3500)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def intercept(r):
            req=r.request
            if req.url=='https://thaw.test/':
                return r.fulfill(path=Path('index.html'))
            if req.method=='OPTIONS':
                return r.fulfill(status=204,headers={'Access-Control-Allow-Origin':'*','Access-Control-Allow-Methods':'POST','Access-Control-Allow-Headers':'Content-Type'})
            if not req.url.endswith('/chat') or set(req.post_data_json)!={'session_id','camera_enabled','message'}:
                errors.append(req.url)
                return r.abort()
            r.fulfill(json={'action':'explore','reply':'Tell me more.', 'state':{'claims':[],'metrics':{}}},headers={'Access-Control-Allow-Origin':'*'})
        page.route('**/*',intercept)
        page.goto('https://thaw.test/')
        if width<950:page.click('#open')
        page.click('#wSample')
        assert 'Sample data' in page.inner_text('#wear')
        assert not page.is_checked('#watchShare')
        for field,msg,n in [('Sleep','I am tired',1),('','I am tired',1),('Steps','I walked today',2)]:
            if field:
                page.select_option('#watchField',field)
                page.check('#watchShare')
            if width<950:page.click('#close')
            page.fill('#m',msg)
            page.click('#send')
            page.wait_for_function('n => document.querySelectorAll(".healthNote").length===n && !document.querySelector("#send").disabled',arg=n)
            if width<950:page.click('#open')
            assert not page.is_checked('#watchShare')
        assert '3250' in page.text_content('#log') and '7 h 18 min' in page.text_content('#log')
        page.click('#wExit')
        assert page.is_visible('#wLink') and page.locator('.healthNote').count()==0
        assert not errors,errors
        page.close()
        print(width,'OK')
    b.close()
