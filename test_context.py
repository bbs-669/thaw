from test_bridge import setup,deploy,mock_aws,invoke,POST,ASK,example,patch,unittest,json
import time,io
@mock_aws
class Notes(unittest.TestCase):
    def setUp(self):
        self.table,self.api=setup()
        _,self.w,self.d=deploy.pair(self.table,3600)
        rid=invoke(self.api,ASK,self.w)[1]['requestId']
        obj=example(rid)
        obj.update(synthetic=True,capturedAt=self.api.iso(time.time()))
        obj['metrics']['sleep']={'totalMinutes':438}
        assert invoke(self.api,POST,self.d,obj)[0]==201
        self.e=dict(routeKey='POST /health/context',headers={'authorization':'Bearer '+self.w,'x-thaw-consent':'one-reply'},body=json.dumps(dict(metric='Sleep',topic='rest',requestId=rid,question=True)))
    def call(self):return self.api.handler(self.e,None)
    def test_consent_auth(self):
        with patch.object(self.api,'choose') as llm:
            self.e['headers'].pop('x-thaw-consent')
            self.assertEqual(self.call()['statusCode'],403)
            self.e['headers']['authorization']='Bearer '+self.d
            self.assertEqual(self.call()['statusCode'],401)
            llm.assert_not_called()
    def test_age(self):
        with patch('time.time',return_value=time.time()+950):
            self.assertEqual(self.call()['statusCode'],410)
    def test_other_pairing(self):
        _,w,d=deploy.pair(self.table,600)
        self.e['headers']['authorization']='Bearer '+w
        self.assertEqual(self.call()['statusCode'],404)
    def test_no_extra_fields(self):
        self.e['body']=json.dumps(dict(json.loads(self.e['body']),rawHistory=[10,20]))
        self.assertEqual(self.call()['statusCode'],400)
    def test_replaced(self):
        invoke(self.api,ASK,self.w)
        self.assertEqual(self.call()['statusCode'],404)
    def test_prompt(self):
        import urllib.request
        with patch('boto3.client') as client,patch('urllib.request.build_opener') as op:
            client.return_value.get_parameter.return_value={'Parameter':{'Value':'mock-key'}}
            op.return_value.open.return_value=io.BytesIO(b'{"candidates":[{"content":{"parts":[{"text":"B"}]}}]}')
            r=json.loads(self.call()['body'])
            self.assertTrue(r['ai'] and r['simulated'])
            sent=op.return_value.open.call_args.args[0].data.decode()
            for text in ['438','1337','heartRate',self.w,self.d,'capturedAt','requestId','mock-key']:
                self.assertNotIn(text,sent)
            self.assertEqual(self.call()['statusCode'],429)
    def test_outage(self):
        with patch('boto3.client',side_effect=RuntimeError()):
            r=json.loads(self.call()['body'])
            self.assertFalse(r['ai'])
if __name__=='__main__':unittest.main()
