"""Isolated Thaw + Zepp v0.2 deployment. No health data is sent to chat."""
import argparse,base64,boto3,gzip,hashlib,json,re,secrets,time,urllib.request,urllib.error,zipfile
from pathlib import Path
from botocore.exceptions import ClientError
ROOT=Path(__file__).resolve().parent
NAME='thaw-zepp-ondemand'
REGION='us-east-1'
TAG={'Key':'ThawZepp','Value':'v02'}
def template(origin=None):
    options={'DefaultRouteSettings':{'ThrottlingBurstLimit':12,'ThrottlingRateLimit':5}}
    if origin:
        options['CorsConfiguration']=dict(AllowOrigins=[origin],AllowMethods=['GET','POST','DELETE','OPTIONS'],AllowHeaders=['authorization','x-thaw-consent','content-type'])
    routes=['GET /','GET /health/requests/poll','POST /health/metrics','POST /health/requests','GET /health/requests/{requestId}','DELETE /health/requests/{requestId}','DELETE /health/pair','POST /health/context']
    events={'Route'+str(i):dict(Type='HttpApi',Properties=dict(ApiId={'Ref':'Api'},Method=r.split()[0],Path=r.split()[1])) for i,r in enumerate(routes)}
    return {'Transform':'AWS::Serverless-2016-10-31','Resources':{
        'Api':dict(Type='AWS::Serverless::HttpApi',Properties=options),
        'Pairs':dict(Type='AWS::DynamoDB::Table',Properties=dict(BillingMode='PAY_PER_REQUEST',
            AttributeDefinitions=[dict(AttributeName='pk',AttributeType='S')],KeySchema=[dict(AttributeName='pk',KeyType='HASH')],
            SSESpecification=dict(SSEEnabled=True),TimeToLiveSpecification=dict(AttributeName='ttl',Enabled=True))),
        'Bridge':dict(Type='AWS::Serverless::Function',Properties=dict(Runtime='python3.12',Handler='index.handler',
            InlineCode=(ROOT/'receiver.py').read_text(encoding='utf8'),Timeout=12,MemorySize=256,
            Environment={'Variables':{'TABLE':{'Ref':'Pairs'}}},
            Policies=[{'Version':'2012-10-17','Statement':[dict(Effect='Allow',Action=['dynamodb:GetItem','dynamodb:PutItem','dynamodb:DeleteItem','dynamodb:UpdateItem'],Resource={'Fn::GetAtt':['Pairs','Arn']}),dict(Effect='Allow',Action=['ssm:GetParameter'],Resource={'Fn::Sub':'arn:${AWS::Partition}:ssm:${AWS::Region}:${AWS::AccountId}:parameter/thaw/gemini-key'})]}],
            Events=events))},'Outputs':{'Table':{'Value':{'Ref':'Pairs'}},'URL':{'Value':{'Fn::Sub':'https://${Api}.execute-api.${AWS::Region}.${AWS::URLSuffix}'}}}}
def pair(table,seconds):
    ident=secrets.token_urlsafe(16)
    web,device=[secrets.token_urlsafe(32) for _ in range(2)]
    sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
    table.put_item(Item={'pk':'pair:'+ident,'device':sha(device),'web':sha(web),'rev':0,'done':{},'ttl':int(time.time())+seconds},ConditionExpression='attribute_not_exists(pk)')
    return ident,ident+'.'+web,ident+'.'+device
def smoke(table,url):
    i,w,d=pair(table,300)
    def check(path,token,expect,method='GET',data=None):
        headers={'Authorization':'Bearer '+token,'X-Thaw-Consent':'snapshot'}
        if token and path=='context':headers.update({'Content-Type':'application/json','X-Thaw-Consent':'one-reply'})
        elif data:headers.update({'Content-Type':'application/json','Idempotency-Key':data['snapshotId']})
        req=urllib.request.Request(url+'/health/'+path,method=method,data=json.dumps(data).encode() if data else None,headers=headers)
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,*args):return None
        try:
            with urllib.request.build_opener(NoRedirect).open(req,timeout=16) as r:
                code=r.status;body=r.read()
        except urllib.error.HTTPError as e:code=e.code;body=b''
        if code!=expect:raise RuntimeError(f'{method} {path} got {code}, expected {expect}')
        time.sleep(.25)
        return json.loads(body or '{}')
    try:
        check('requests/poll',w,401)
        check('requests/poll',d,204)
        rid=check('requests',w,202,'POST')['requestId']
        if check('requests/poll',d,200)['request']['requestId']!=rid:raise RuntimeError('poll mismatch')
        data=dict(schemaVersion=1,source='zepp_os',deviceModel='Amazfit Bip 6',snapshotId='test-1',requestId=rid,hasMetrics=True,capturedAt=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),synthetic=True,metrics={'heartRate':{'latestBpm':72},'sleep':{'totalMinutes':438}})
        check('metrics',d,201,'POST',data)
        check('metrics',d,200,'POST',data)
        if check('requests/'+rid,w,200)['result']['readings'][0][1]!='72':raise RuntimeError('summary mismatch')
        note=check('context',w,200,'POST',dict(requestId=rid,metric='Sleep',topic='rest',question=True))
        if not note.get('simulated') or not note.get('text'):raise RuntimeError('Watch context check failed')
        print('Watch note verified with', 'Gemini selection' if note['ai'] else 'Local template (check SSM and model access)')
        check('pair',w,204,'DELETE')
        check('requests/poll',d,401)
    finally:table.delete_item(Key={'pk':'pair:'+i})
    print('Synthetic request, upload, retry, read and revocation passed.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['deploy','pair','test','revoke','remove'])
    p.add_argument('--origin',help='Optional exact HTTPS origin of the existing Amplify app')
    p.add_argument('--id',help='Pairing ID only, never a secret')
    args=p.parse_args()
    if args.origin and not re.fullmatch(r'https://[A-Za-z0-9.-]+',args.origin):p.error('Supply a bare HTTPS origin, without path or trailing slash')
    cf=boto3.client('cloudformation',region_name=REGION)
    def read():
        stack=cf.describe_stacks(StackName=NAME)['Stacks'][0]
        if TAG not in stack.get('Tags',[]):raise SystemExit('Unexpected stack tag. Stopped.')
        return stack
    if args.action=='deploy':
        if not args.origin:
            try:
                existing=read()
                old=cf.get_template(StackName=existing['StackId'],TemplateStage='Original')['TemplateBody']
                if isinstance(old,str):old=json.loads(old)
                cors=old['Resources']['Api']['Properties'].get('CorsConfiguration',{}).get('AllowOrigins',[])
                if cors:args.origin=cors[0]
            except ClientError as err:
                if err.response['Error']['Code']!='ValidationError':raise
        t=json.dumps(template(args.origin))
        opts=dict(StackName=NAME,TemplateBody=t,Capabilities=['CAPABILITY_IAM','CAPABILITY_AUTO_EXPAND'])
        try:
            cf.create_stack(**opts,Tags=[TAG]);mode='create'
        except ClientError as err:
            if err.response['Error']['Code']!='AlreadyExistsException':raise
            read()
            try:cf.update_stack(**opts);mode='update'
            except ClientError as err:
                if 'No updates are to be performed' not in str(err):raise
                mode=None
        if mode:
            print('Waiting for isolated Thaw watch stack...',flush=True)
            cf.get_waiter('stack_'+mode+'_complete').wait(StackName=NAME,WaiterConfig={'Delay':6,'MaxAttempts':110})
    stack=read()
    if args.action=='remove':
        if input('Delete this watch bridge and ALL pairings? Type REMOVE: ')=='REMOVE':
            cf.delete_stack(StackName=stack['StackId'])
            cf.get_waiter('stack_delete_complete').wait(StackName=stack['StackId'])
            print('Removed.')
        return
    out={a['OutputKey']:a['OutputValue'] for a in stack['Outputs']}
    url=out['URL']
    table=boto3.resource('dynamodb',region_name=REGION).Table(out['Table'])
    if args.action=='revoke':
        if not re.fullmatch('[A-Za-z0-9_-]{22}',args.id or ''):p.error('Provide --id with the pairing ID')
        table.delete_item(Key={'pk':'pair:'+args.id});print('Pairing and current summary removed.');return
    if args.action=='deploy':
        page=(ROOT/'index.html').read_bytes()
        table.put_item(Item={'pk':'site','content':gzip.compress(page)})
        if args.origin:
            with zipfile.ZipFile(ROOT/'thaw-health-amplify.zip','w',zipfile.ZIP_DEFLATED) as z:
                z.writestr('index.html',page.replace(b'<script>',b'<script>window.WATCH_API="'+url.encode()+b'";',1))
            print('Optional Amplify ZIP created for',args.origin)
        with urllib.request.urlopen(url+'/',timeout=20) as r:
            if r.read()!=page:raise RuntimeError('Frontend verification failed')
    if args.action in ('deploy','test'):smoke(table,url)
    if args.action=='test':return
    if args.action=='deploy':
        print('Updated Thaw watch app',url+'/')
        print('Run python deploy.py pair only if you need a new real pairing.')
        return
    i,w,d=pair(table,86400)
    print('Thaw + watch web app:',url+'/')
    print('Watch POST endpoint:',url+'/health/metrics')
    print('Watch GET poll:',url+'/health/requests/poll')
    print('Pairing ID:',i)
    print('Private credentials valid 24 hours. Do not share or screenshot.')
    print('Zepp device token:',d)
    print('Thaw browser key:',w)
if __name__=='__main__':main()
