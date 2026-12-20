"""Run python simulator.py with the same boto3 profile as deploy.py.
Uses the existing v0.2 stack and a dedicated 15-minute synthetic pairing.
No new infrastructure. Does not access anyone else's pairing.
"""
import base64,datetime as dt,hashlib,json,re,secrets,threading,time,urllib.error,urllib.request,webbrowser
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import boto3

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def remote(base,method,path,token='',data=None,consent=False):
    headers={}
    if token:headers['Authorization']='Bearer '+token
    if consent:headers['X-Thaw-Consent']='snapshot'
    if path=='/health/context':
        headers.update({'X-Thaw-Consent':'one-reply','Content-Type':'application/json'})
    elif data:headers.update({'Idempotency-Key':data['snapshotId'],'Content-Type':'application/json'})
    req=urllib.request.Request(base+path,method=method,headers=headers,data=json.dumps(data).encode() if data else None)
    try:
        with urllib.request.build_opener(NoRedirect).open(req,timeout=12) as r:return r.status,r.read()
    except urllib.error.HTTPError as e:return e.code,b''

def sample(rid,n):
    now=dt.datetime.now(dt.timezone.utc)
    return dict(schemaVersion=1,source='zepp_os',deviceModel='Amazfit Bip 6',requestId=rid,
        snapshotId='sim-'+secrets.token_hex(12),hasMetrics=True,synthetic=True,
        capturedAt=now.isoformat(timespec='seconds').replace('+00:00','Z'),localDate=now.date().isoformat(),timezoneOffsetMinutes=0,
        metrics={'SIMULATED':1,'heartRate':{'latestBpm':[72,78,74,70][n%4],'restingBpm':61,'todayByMinuteBpm':[None,70,71]},
          'spo2':{'latestPercent':[98,97,99][n%3]},'stress':{'latestScore':[26,33,29][n%3]},
          'sleep':{'totalMinutes':438},'steps':3250+17*n,'calories':{'todayKcal':214+n},'pai':{'total':48}},unavailable=[])

def decorate(page,session,mode):
    def change(a,b):
        nonlocal page
        if page.count(a)!=1:raise ValueError('This simulator requires the Thaw Zepp v0.2 page.')
        page=page.replace(a,b)
    change('<section id="wear"', '<section id="wear"')
    if 'watchShare' not in page:raise ValueError('Run python deploy.py deploy in this new folder first.')
    change('Amazfit Bip 6</div>', 'Amazfit Bip 6<span id="simflag">Sample data</span></div>')
    page=page.replace("if(result.simulated)div.append(el('strong','','Sample data'));","")
    page=page.replace("if(result.simulated)div.append(el('strong','','Simulated data · Example only'));","")
    page=page.replace("?'Simulated · '", "?'Sample · '").replace("?'Simulated watch'", "?'Sample data'")
    change('</style>', """#simflag{display:inline-block;border-radius:16px;padding:4px 10px;font-size:12px;line-height:18px;color:#285852;background:#e3f4ef;font-weight:700;margin-left:auto;white-space:nowrap}
#wear #wMsg{font-weight:700;color:#006e67}
#wear #wContact{font-size:13px}
#wear .title{margin-bottom:4px}
#wear #wGrid div{padding:8px 10px}
#wear #wGrid strong{font-size:19px}
#wear #wBody p{font-size:13px}
#wear #wBody button{min-height:36px}
#wear #wGet{margin-top:6px}
#wear #wExit{font-size:12px}
</style>""")
    change('Refresh requests one snapshot via Zepp. It may take a minute. Thaw keeps only the latest summary until replaced, deleted or the pairing expires.', 'Refresh generates a new sample. No personal readings are used.')
    change("if(result.available.length)div.append(el('p','','Available groups · '+result.available.join(', ')));","")
    change('Stored readings only. No live monitoring.', 'Updated')
    change('Last watch contact · ','Last refresh · ')
    change('No watch contact yet. Keep Zepp connected.', 'Refresh to load sample readings.')
    change('Waiting for the watch until ', 'Requesting a sample until ')
    page=page.replace('Disconnect &amp; delete pairing','End demo &amp; delete pairing')
    change('Private browser key','Demo session')
    change('Paste your browser key','Restart the demo to reconnect')
    change('const base=window.WATCH_API||location.origin;', 'const base=location.origin;')
    change("window.addEventListener('pagehide',clear);", """window.addEventListener('pagehide',clear);
    $('wLogin').hidden=true;
    $('wLogin').replaceChildren($('wKey'),el('p','','Session closed. Restart the demo to reconnect.')); $('wKey').hidden=true;
    key='"""+session+"""';run('requests/current');
    requestAnimationFrame(()=>requestAnimationFrame(()=>{if(matchMedia('(max-width:950px)').matches)drawer(true)}));
    """)
    return page.encode()

def session(table,base,mode='preview',launch=webbrowser.open,transport=remote,duration=900,interval=3):
    pagecode,source=transport(base,'GET','/')
    if pagecode!=200:raise RuntimeError('Could not load the deployed Thaw app.')
    sid=secrets.token_urlsafe(32)
    page=decorate(source.decode(),sid,mode)
    pair=secrets.token_urlsafe(16)
    web,device=[secrets.token_urlsafe(32) for _ in range(2)]
    sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
    pk='pair:'+pair
    stop=threading.Event()
    def api(method,path,dev=False,data=None,consent=False):
        return transport(base,method,path,pair+'.'+(device if dev else web),data,consent)
    def watch():
        n=0; saved=None
        while not stop.wait(interval):
            try:
                code,raw=api('GET','/health/requests/poll',True)
                if code==204:continue
                if code==401:
                    print('Pairing closed or expired.');stop.set();return
                if code!=200:print('Poll HTTP',code);continue
                req=json.loads(raw).get('request')
                if not req:continue
                if not saved or req['requestId']!=saved['requestId']:
                    saved=sample(req['requestId'],n)
                print('Simulated watch received a request.',flush=True)
                code,_=api('POST','/health/metrics',True,saved)
                print('Synthetic upload HTTP',code,flush=True)
                if code in (200,201):n+=1;saved=None
            except Exception:print('Temporary poll error. Retrying.',flush=True)

    class Bridge(BaseHTTPRequestHandler):
        def log_message(self,*a):pass
        def answer(self,code,body=b'',mime='application/json'):
            self.send_response(code)
            self.send_header('Content-Type',mime)
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def handle_call(self):
            if self.headers.get('Host')!=origin[7:] or self.headers.get('Origin',origin)!=origin:return self.answer(403)
            if self.command=='GET' and self.path=='/':
                if self.headers.get('Sec-Fetch-Site','none') not in ('none','same-origin'):return self.answer(403)
                return self.answer(200,page,'text/html; charset=utf-8')
            if self.headers.get('Authorization')!='Bearer '+sid:return self.answer(401)
            if self.path=='/health/context' and self.command=='POST':
                if self.headers.get('X-Thaw-Consent')!='one-reply':return self.answer(403)
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if not 1<=size<=512:return self.answer(400)
                    data=json.loads(self.rfile.read(size))
                    code,body=api('POST',self.path,data=data)
                    print('Watch note HTTP',code,flush=True)
                    return self.answer(code,body)
                except Exception:return self.answer(503)
            if not re.fullmatch(r'POST /health/requests|GET /health/requests/current|(?:GET|DELETE) /health/requests/r_[a-zA-Z0-9_-]{1,78}|DELETE /health/pair',self.command+' '+self.path):return self.answer(404)
            try:
                code,body=api(self.command,self.path,consent=self.headers.get('X-Thaw-Consent')=='snapshot')
            except Exception:return self.answer(503)
            self.answer(code,body)
            if self.path=='/health/pair' and code==204:stop.set()
        do_GET=do_POST=do_DELETE=handle_call
    with ThreadingHTTPServer(('127.0.0.1',0),Bridge) as server:
        origin='http://127.0.0.1:'+str(server.server_port)
        table.put_item(Item={'pk':pk,'device':sha(device),'web':sha(web),'rev':0,'done':{},'ttl':int(time.time())+duration},ConditionExpression='attribute_not_exists(pk)')
        try:
            threading.Thread(target=server.serve_forever,daemon=True).start()
            threading.Thread(target=watch,daemon=True).start()
            print('Thaw preview:',origin,'\nSynthetic pairing only. Press Ctrl+C to stop and delete.',flush=True)
            launch(origin)
            stop.wait(duration)
        except KeyboardInterrupt:pass
        finally:
            stop.set();server.shutdown()
            try:
                table.delete_item(Key={'pk':pk})
                print('Temporary pairing removed.',flush=True)
            except Exception:print('Cleanup failed. This pairing expires automatically. Pairing ID:',pair)

def main():
    region='us-east-1'
    cf=boto3.client('cloudformation',region_name=region)
    stack=cf.describe_stacks(StackName='thaw-zepp-ondemand')['Stacks'][0]
    if dict(Key='ThawZepp',Value='v02') not in stack.get('Tags',[]):raise SystemExit('Unexpected stack. Stopped.')
    out={i['OutputKey']:i['OutputValue'] for i in stack['Outputs']}
    if not re.fullmatch(r'https://[a-z0-9]+\.execute-api\.us-east-1\.amazonaws\.com',out['URL']):raise SystemExit('Unexpected API origin.')
    session(boto3.resource('dynamodb',region_name=region).Table(out['Table']),out['URL'])
if __name__=='__main__':main()
