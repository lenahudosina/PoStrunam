import json, tempfile, unittest, threading
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen, Request
import server
class PipelineTest(unittest.TestCase):
    def test_rows(self):
        r=server.normalize_rows([{'start_time':-1,'end_time':2,'chord':'C:maj'},{'start_time':2,'end_time':9,'chord':'A:min'}],4)
        self.assertEqual(r,[{'start':0,'end':2,'label':'C:maj'},{'start':2,'end':4,'label':'A:min'}])
    def test_independent_stages(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); src=p/'sample'; src.write_bytes(b'abc'); server.JOBS['test']={}; server.ACTIVE.acquire()
            with patch.object(server,'DB',p/'db'),patch.object(server,'LOG',p/'log'),patch.object(server,'decode',return_value=2),patch.object(server,'chords',side_effect=RuntimeError('no chords')),patch.object(server,'separate',side_effect=RuntimeError('no demucs')),patch.object(server,'transcribe',return_value={'text':'test','chunks':[]}):
                server.init(); server.process('test',src,'ru',False)
                r=server.JOBS['test']; self.assertEqual(r['status'],'done'); self.assertEqual(r['result']['lyrics']['text'],'test'); self.assertIn('chords',r['result']['errors']); self.assertFalse(src.exists()); self.assertTrue(r['result']['warnings'])
    def test_http(self):
        http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler); t=threading.Thread(target=http.serve_forever,daemon=True); t.start()
        try:
            url=f'http://127.0.0.1:{http.server_port}/api/health'; r=urlopen(Request(url,headers={'Host':'127.0.0.1:8000'})); self.assertTrue(json.load(r)['ok'])
        finally: http.shutdown(); http.server_close(); t.join()
if __name__=='__main__': unittest.main()
