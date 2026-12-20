"""Thaw watch bridge. One current job per pairing. No body or header logging."""
import base64, datetime as dt, gzip, hashlib, hmac, json, math, os, re, secrets, time
import boto3
from botocore.exceptions import ClientError
table=boto3.resource('dynamodb').Table(os.environ['TABLE'])
UTC=dt.timezone.utc
def iso(t):return dt.datetime.fromtimestamp(int(t),UTC).strftime('%Y-%m-%dT%H:%M:%SZ')
def sha(t):return hashlib.sha256(t.encode()).hexdigest()
def response(code,data=None):
    return {'statusCode':code,'headers':{'content-type':'application/json','cache-control':'no-store','x-content-type-options':'nosniff'},'body':json.dumps(data,default=int) if data is not None else ''}
def bad(*args): raise ValueError()
def unique(items):
    if len(dict(items))!=len(items):bad()
    return dict(items)
def ident(s):return isinstance(s,str) and re.fullmatch('[A-Za-z0-9_-]{1,80}',s)
def summary(obj):
    if not isinstance(obj,dict) or type(obj.get('schemaVersion'))!=int or obj['schemaVersion']!=1:bad()
    if obj.get('source')!='zepp_os' or obj.get('deviceModel')!='Amazfit Bip 6' or type(obj.get('hasMetrics'))!=bool:bad()
    if not ident(obj.get('snapshotId')) or not ident(obj.get('requestId')):bad()
    stamp=obj.get('capturedAt')
    if not isinstance(stamp,str) or len(stamp)>48 or 'T' not in stamp or not dt.datetime.fromisoformat(stamp.replace('Z','+00:00')).tzinfo:bad()
    if 'localDate' in obj:dt.date.fromisoformat(obj['localDate'])
    if 'timezoneOffsetMinutes' in obj and (type(obj['timezoneOffsetMinutes'])!=int or abs(obj['timezoneOffsetMinutes'])>840):bad()
    m=obj.get('metrics')
    if not isinstance(m,dict) or len(m)>60 or not isinstance(obj.get('unavailable',[]),list):bad()
    # Minimise data. Only expose named, unit-qualified scalars and category availability.
    def present(v,depth=0):
        if depth>12:bad()
        if isinstance(v,dict):return any(present(x,depth+1) for x in v.values())
        if isinstance(v,list):return any(present(x,depth+1) for x in v)
        return type(v) in (int,float) and math.isfinite(v)
    fields=[('Heart rate','bpm',['heartRate.latestBpm','heartRateBpm']),
            ('Resting heart rate','bpm',['heartRate.restingBpm','restingHeartRateBpm']),
            ('SpO₂','%',['spo2.latestPercent','bloodOxygen.latestPercent','spo2Percent']),
            ('Stress','',['stress.latest','stress.latestScore','stress.latestValue']),
            ('Sleep','min',['sleep.totalMinutes','sleep.durationMinutes']),
            ('Steps','',['steps','steps.today','steps.count','steps.total','activity.steps']),
            ('Calories','kcal',['calories','calories.kcal','calories.todayKcal','activity.caloriesKcal']),
            ('PAI','',['pai','pai.total','pai.score','pai.totalScore'])]
    values=[]
    for label,unit,paths in fields:
        for path in paths:
            v=m
            for part in path.split('.'):v=v.get(part) if isinstance(v,dict) else None
            if v is None or isinstance(v,(dict,list)):continue
            if type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1e9:bad()
            if unit=='%' and v>100:bad()
            if obj['hasMetrics'] and (v or unit not in ('bpm','%')):
                values.append([label,str(v),unit])
            break
    available=[k for k,v in m.items() if re.fullmatch('[a-zA-Z0-9_-]{1,40}',k) and present(v)] if obj['hasMetrics'] else []
    return {'simulated':bool(obj.get('synthetic') or obj['snapshotId'].startswith('sim-') or 'SIMULATED' in m),'capturedAt':stamp,'hasMetrics':obj['hasMetrics'],'readings':values,'available':available}
def handler(e,ctx):
    try:return run(e)
    except (ValueError,TypeError,OverflowError,RecursionError):return response(400,{'error':'invalid snapshot'})
    except Exception:return response(503,{'error':'temporarily unavailable'})
def run(e):
    route=e['routeKey']
    if route=='GET /':
        blob=table.get_item(Key={'pk':'site'},ConsistentRead=True)['Item']['content']
        return dict(statusCode=200,body=gzip.decompress(bytes(blob)).decode(),headers={'content-type':'text/html; charset=utf-8','cache-control':'no-store','referrer-policy':'no-referrer','x-frame-options':'DENY','content-security-policy':"frame-ancestors 'none'; base-uri 'none'; object-src 'none'"})
    h={k.lower():v for k,v in e.get('headers',{}).items()}
    device=route in ('GET /health/requests/poll','POST /health/metrics')
    role='device' if device else 'web'
    match=re.fullmatch(r'Bearer ([A-Za-z0-9_-]{22})\.([A-Za-z0-9_-]{43})',h.get('authorization',''),re.I)
    if not match:return response(401)
    pk={'pk':'pair:'+match[1]}
    proof=sha(match[2])
    upload=route=='POST /health/metrics'
    if upload:
        # Reject missing or revoked credentials before inspecting a health body.
        auth=table.get_item(Key=pk,ConsistentRead=True,ProjectionExpression='#d,#t',ExpressionAttributeNames={'#d':'device','#t':'ttl'}).get('Item',{})
        if auth.get('ttl',0)<=time.time() or not hmac.compare_digest(auth.get('device',''),proof):return response(401)
        if h.get('content-type','').split(';')[0].strip().lower()!='application/json':return response(415)
        raw=e.get('body') or ''
        if len(raw)>90000:return response(413)
        raw=base64.b64decode(raw,validate=True) if e.get('isBase64Encoded') else raw.encode()
        if len(raw)>65536:return response(413)
        obj=json.loads(raw.decode(),parse_constant=bad,object_pairs_hook=unique)
        result=summary(obj)
        if obj['snapshotId']!=h.get('idempotency-key'):return response(400)
    for attempt in range(5):
        now=int(time.time())
        item=table.get_item(Key=pk,ConsistentRead=True).get('Item',{})
        if item.get('ttl',0)<=now or not hmac.compare_digest(item.get(role,''),proof):return response(401)
        job=item.get('job',{})
        if route=='POST /health/context':return context_note(e,h,item,job,now,pk,proof)
        pending=job.get('status')=='pending' and job['until']>now
        contact=iso(item['seen']) if 'seen' in item else None
        rid=(e.get('pathParameters') or {}).get('requestId')
        def view(j):
            return {'requestId':j['id'],'expiresAt':iso(j['until']),'status':j['status'],'result':j.get('result'),'lastSeenAt':contact}
        if route=='GET /health/requests/poll':
            item['seen']=now
            ans=response(200,{'request':{'requestId':job['id'],'expiresAt':iso(job['until'])}}) if pending else response(204)
        elif upload:
            req=obj['requestId']
            if req in item['done']:return response(200,{'status':'complete'})
            if job.get('id')!=req:return response(404)
            if not pending:return response(410)
            fingerprint=sha(obj['snapshotId'])
            if fingerprint in item['done'].values():return response(409)
            job.update(status='complete',result=result)
            item['done'][req]=fingerprint
            item['seen']=now
            ans=response(201,{'status':'complete'})
        elif route=='POST /health/requests':
            if h.get('x-thaw-consent')!='snapshot':return response(403)
            if not pending:
                if len(item['done'])>=512 or item['ttl']<=now+10:return response(429)
                item['job']={'id':'r_'+secrets.token_urlsafe(18),'status':'pending','until':min(now+300,int(item['ttl']))}
            else:return response(202,view(job))
            ans=response(202,view(item['job']))
        elif route=='GET /health/requests/{requestId}':
            if rid=='current' and not job:return response(200,{'status':'idle','lastSeenAt':contact})
            if not job or rid not in (job['id'],'current'):return response(404)
            if job['status']=='pending' and not pending:job['status']='expired'
            return response(200,view(job))
        elif route=='DELETE /health/requests/{requestId}':
            if not job or rid!=job['id']:return response(404)
            item.pop('job')
            ans=response(204)
        elif route=='DELETE /health/pair':
            try:
                table.delete_item(Key=pk,ConditionExpression='#w=:w',ExpressionAttributeNames={'#w':'web'},ExpressionAttributeValues={':w':proof})
                return response(204)
            except ClientError:return response(503)
        else:return response(404)
        # One conditional write commits the job, receipt and summary together.
        rev=item['rev']
        item['rev']=rev+1
        try:
            table.put_item(Item=item,ConditionExpression='rev=:rev AND #ttl>:now',ExpressionAttributeNames={'#ttl':'ttl'},ExpressionAttributeValues={':rev':rev,':now':now})
            return ans
        except ClientError as err:
            if err.response['Error']['Code']!='ConditionalCheckFailedException':raise
    return response(503)

# No raw messages, identifiers or readings go into this model request.
def choose(topic,metric,question):
    import urllib.request
    options={
        ('rest',True):['How rested did you feel when you woke up?', 'Does that sleep record match what you remember?'],
        ('rest',False):['That duration alone can’t tell me how rested you feel.', 'How you felt on waking matters more than a sleep total.'],
        ('movement',True):['Does that count reflect the walking you mentioned?', 'How did the movement feel to you?'],
        ('movement',False):['Steps give a count, but they leave out how the activity felt.', 'That count may only cover part of your activity.']
    }[(topic,question)]
    try:
        secret=boto3.client('ssm').get_parameter(Name='/thaw/gemini-key',WithDecryption=True)['Parameter']['Value']
        prompt=('Choose the gentlest optional reflection for a chat about '+topic+
                ' with a '+metric+' record. Respect the speaker and avoid diagnosis. Return just A or B. A: '+options[0]+' B: '+options[1])
        data=json.dumps({'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'temperature':0}}).encode()
        req=urllib.request.Request('https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent',data=data,headers={'Content-Type':'application/json','x-goog-api-key':secret})
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args):return None
        with urllib.request.build_opener(NoRedirect).open(req,timeout=5) as resp:
            answer=json.load(resp)['candidates'][0]['content']['parts'][-1]['text'].strip()
        if answer in ('A','B'):return options[int(answer=='B')],True
    except Exception:pass
    return options[0],False

def context_note(e,h,item,job,now,pk,proof):
    if h.get('x-thaw-consent')!='one-reply':return response(403)
    if e.get('isBase64Encoded') or len(e.get('body',''))>512:return response(400)
    body=json.loads(e.get('body') or '{}',object_pairs_hook=unique)
    if not isinstance(body,dict) or set(body)!={'requestId','metric','topic','question'}:return response(400)
    metric=body['metric']
    if (metric,body['topic']) not in [('Sleep','rest'),('Steps','movement')] or type(body['question'])!=bool:return response(400)
    if job.get('status')!='complete' or job.get('id')!=body['requestId']:return response(404)
    result=job['result']
    stamp=dt.datetime.fromisoformat(result['capturedAt'].replace('Z','+00:00')).timestamp()
    if not -60<=now-stamp<900 or 'simulated' not in result:return response(410)
    if not any(name==metric and v.isdigit() and int(v)<=(1440 if name=='Sleep' else 200000) for name,v,u in result['readings']):return response(422)
    try:
        table.update_item(Key=pk,ConditionExpression='rev=:r AND #ttl>:now AND (attribute_not_exists(lastNote) OR lastNote<=:cut)',
            UpdateExpression='SET lastNote=:now ADD rev :one',ExpressionAttributeNames={'#ttl':'ttl'},
            ExpressionAttributeValues={':now':now,':cut':now-5,':one':1,':r':item['rev']})
    except ClientError:return response(429)
    text,ai=choose(body['topic'],metric,body['question'])
    check=table.get_item(Key=pk,ConsistentRead=True).get('Item',{})
    if check.get('ttl',0)<=time.time() or check.get('web')!=proof or check.get('job',{}).get('id')!=body['requestId'] or time.time()-stamp>=900:return response(410)
    return response(200,{'metric':metric,'simulated':result['simulated'],'text':text,'ai':ai})
