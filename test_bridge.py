import os,unittest,importlib,json,gzip
from unittest.mock import patch
import boto3,deploy
from moto import mock_aws
from pathlib import Path
def invoke(api,route,key='',data=None,rid=None,consent=True):
    headers={'authorization':'Bearer '+key,'content-type':'application/json'}
    if consent:headers['x-thaw-consent']='snapshot'
    if data:headers['idempotency-key']=data.get('snapshotId','')
    res=api.handler(dict(routeKey=route,headers=headers,pathParameters={'requestId':rid},body=json.dumps(data)),None)
    return res['statusCode'],json.loads(res['body'] or '{}')
GET='GET /health/requests/{requestId}'
CANCEL='DELETE /health/requests/{requestId}'
ASK='POST /health/requests'
POLL='GET /health/requests/poll'
POST='POST /health/metrics'
def example(rid):
    return dict(schemaVersion=1,snapshotId='bip6-1',requestId=rid,source='zepp_os',deviceModel='Amazfit Bip 6',capturedAt='2026-12-20T12:00:00Z',hasMetrics=True,timezoneOffsetMinutes=330,metrics={'heartRate':{'latestBpm':72,'restingBpm':61,'todayByMinuteBpm':[None,70,71]},'steps':1337},unavailable=[])
def setup():
    os.environ.update(AWS_DEFAULT_REGION='us-east-1',TABLE='TestHealth')
    t=boto3.resource('dynamodb').create_table(TableName='TestHealth',AttributeDefinitions=[dict(AttributeName='pk',AttributeType='S')],KeySchema=[dict(AttributeName='pk',KeyType='HASH')],BillingMode='PAY_PER_REQUEST')
    import receiver
    importlib.reload(receiver)
    return t,receiver
@mock_aws
class Bridge(unittest.TestCase):
    def setUp(self):
        self.t,self.api=setup()
        self.id,self.w,self.d=deploy.pair(self.t,86400)
    def go(self,*a,**kw):return invoke(self.api,*a,**kw)
    def ask(self):return self.go(ASK,self.w)[1]['requestId']
    def test_flow(self):
        self.assertEqual(self.go(POLL,self.d)[0],204)
        r=self.ask()
        self.assertEqual(r,self.ask())
        for _ in range(2):self.assertEqual(self.go(POLL,self.d)[1]['request']['requestId'],r)
        body=example(r)
        self.assertEqual(self.go(POST,self.d,body)[0],201)
        body['metrics']['heartRate']['latestBpm']=94
        self.assertEqual(self.go(POST,self.d,body)[0],200)
        data=self.go(GET,self.w,rid=r)[1]
        self.assertEqual(data['result']['readings'][0][1],'72')
        self.assertNotIn('todayByMinute',str(self.t.scan()))
        self.assertEqual(self.go(POLL,self.d)[0],204)
        r2=self.ask()
        self.assertEqual(self.go(POST,self.d,body)[0],200)
        body['requestId']=r2
        self.assertEqual(self.go(POST,self.d,body)[0],409)
        body.update(snapshotId='another',hasMetrics=False,metrics={})
        self.assertEqual(self.go(POST,self.d,body)[0],201)
        self.assertEqual(self.go(GET,self.w,rid=r2)[1]['result']['readings'],[])
    def test_auth(self):
        _,web,watch=deploy.pair(self.t,60)
        r=self.ask()
        for a,b in [(POLL,self.w),(ASK,self.d),(ASK,'')]:self.assertEqual(self.go(a,b)[0],401)
        self.assertEqual(self.go(ASK,self.w,consent=False)[0],403)
        self.assertEqual(self.go(GET,web,rid=r)[0],404)
        self.assertEqual(self.go(POST,watch,example(r))[0],404)
        self.assertEqual(self.go('DELETE /health/pair',self.w)[0],204)
        self.assertEqual(self.go(POLL,self.d)[0],401)
    def test_cancel_expire(self):
        r=self.ask()
        self.assertEqual(self.go(CANCEL,self.w,rid=r)[0],204)
        self.assertEqual(self.go(POST,self.d,example(r))[0],404)
        r=self.ask()
        import time
        with patch('time.time',return_value=time.time()+310):
            self.assertEqual(self.go(POLL,self.d)[0],204)
            self.assertEqual(self.go(POST,self.d,example(r))[0],410)
            self.assertEqual(self.go(GET,self.w,rid=r)[1]['status'],'expired')
    def test_validate(self):
        r=self.ask()
        for bad in [{'schemaVersion':2},{'metrics':None},{'capturedAt':'bad'},{'requestId':None},{'snapshotId':''}]:
            self.assertEqual(self.go(POST,self.d,{**example(r),**bad})[0],400)
        self.assertEqual(self.go(POST,self.d,{**example(r),'history':'x'*66000})[0],413)
    def test_frontend(self):
        html=Path(__file__).with_name('index.html').read_bytes()
        self.t.put_item(Item={'pk':'site','content':gzip.compress(html)})
        self.assertEqual(self.api.handler({'routeKey':'GET /'},None)['body'].encode(),html)
if __name__=='__main__':unittest.main()
