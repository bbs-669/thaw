from test_bridge import *
import simulator,gzip,time,threading,os,sys
from playwright.sync_api import sync_playwright
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
with mock_aws(),sync_playwright() as p:
 t,api=setup()
 api.choose=lambda topic,metric,question:('How rested did you feel when you woke up?' if question else 'That duration alone can’t tell me how rested you feel.',False)
 t.put_item(Item={'pk':'site','content':gzip.compress(Path('index.html').read_bytes())})
 class AWS(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def serve(self):
        rid=self.path.split('/')[-1] if self.path.startswith('/health/requests/r_') or self.path.endswith('/current') else None
        event=dict(routeKey=self.command+' '+('/health/requests/{requestId}' if rid else self.path),pathParameters={'requestId':rid},headers=dict(self.headers),body=self.rfile.read(int(self.headers.get('content-length','0'))).decode())
        r=api.handler(event,None)
        self.send_response(r['statusCode']);self.end_headers();self.wfile.write(r['body'].encode())
    do_GET=do_POST=do_DELETE=serve
 server=ThreadingHTTPServer(('127.0.0.1',0),AWS)
 threading.Thread(target=server.serve_forever,daemon=True).start()
 b=p.chromium.launch(executable_path=os.getenv('CHROMIUM'),args=['--no-sandbox'])
 for width,height in [(1440,960),(390,844)]:
    errs=[]
    def launch(url):
        page=b.new_page(viewport={'width':width,'height':height})
        page.on('pageerror',lambda error:errs.append(str(error)))
        page.set_default_timeout(9500)
        page.goto(url)
        page.wait_for_selector('#wGet')
        chats=[]
        def chat(route):
            if route.request.method=='OPTIONS':
                return route.fulfill(status=204,headers={'Access-Control-Allow-Origin':'*','Access-Control-Allow-Headers':'Content-Type','Access-Control-Allow-Methods':'POST'})
            body=route.request.post_data_json;chats.append(body)
            assert set(body)=={'message','session_id','camera_enabled'}
            action='give_space' if 'stop' in body['message'] else 'explore'
            route.fulfill(json={'reply':'We can take it slow.' if action=='explore' else 'Of course.', 'action':action,'state':{'claims':[],'metrics':{}}},headers={'Access-Control-Allow-Origin':'*'})
        page.route('https://5txcce1m1f.execute-api.us-east-1.amazonaws.com/**',chat)
        page.click('#wGet');page.wait_for_selector('#watchShare')
        assert not page.is_checked('#watchShare')
        assert page.inner_text('#simflag')=='Sample data' and 'simulat' not in page.inner_text('#wear').lower()
        def send(t,yes):
            if yes:page.check('#watchShare')
            if width<950:page.click('#close')
            page.click('#m');page.keyboard.type(t);assert page.input_value('#m')==t;page.click('#send')
            page.wait_for_selector('#thinking',state='hidden')
            if width<950:page.click('#open')
        send('I am tired',False)
        assert page.locator('.healthNote').count()==0
        send('I am tired',True)
        page.wait_for_function("document.querySelector('.healthNote small')!=null")
        assert '7 h 18 min' in page.text_content('.healthNote')
        assert not page.is_checked('#watchShare')
        assert page.inner_text('#simflag')=='Sample data' and 'simulat' not in page.inner_text('#wear').lower()
        if width<950:page.click('#close')
        if width<950:page.click('#open')
        send('stop asking, I am tired',True)
        send('My friend is tired',True)
        assert page.locator('.healthNote').count()==1
        page.click('#wDrop');page.wait_for_selector('#wGrid',state='hidden')
        assert page.locator('.healthNote').count()==0
        page.on('dialog',lambda a:a.accept());page.click('#wExit')
        page.wait_for_timeout(300);print(errs);assert not errs
        page.close()
    simulator.session(t,'http://127.0.0.1:'+str(server.server_port),'LOCAL TEST',launch,interval=2,duration=60)
    assert t.scan()['Count']==1
 server.shutdown();b.close()
