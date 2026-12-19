import unittest, tempfile, time, json, sys, types
from pathlib import Path
from unittest.mock import patch
import server

class Update(unittest.TestCase):
    def test_stage_fraction(self):
        server.JOBS['t']={}; server.stage('t','a',.12345,audio_done=1,audio_total=8)
        self.assertEqual(server.JOBS['t']['fraction'],.12345)
        server.stage('t','b'); self.assertIsNone(server.JOBS['t']['fraction']); self.assertIsNone(server.JOBS['t']['audio_done'])
    def test_child_progress(self):
        server.JOBS['t']={}; server.run_child('t',[sys.executable,'-c','print(\'PO09 {"stage":"test","fraction":0.55,"rate":123}\',flush=True)'],5)
        self.assertEqual(server.JOBS['t']['fraction'],.55); self.assertEqual(server.JOBS['t']['rate'],123)
    def test_cancel(self):
        server.JOBS['t']={'cancelled':True}
        with self.assertRaises(InterruptedError): server.stage('t','test')
    def test_pipeline_partial_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'track.mp3'; src.write_bytes(b'X'); db=root/'songs.sqlite3'; server.JOBS['t']={}; server.ACTIVE.acquire()
            chords=[{'start':0,'end':10,'label':'C:maj'}]
            lyrics={'text':'hello','chunks':[{'text':'hello','timestamp':[0,1]}]}
            def fake_qwen(*args):
                self.assertEqual(server.JOBS['t']['result']['chords'],chords)
                raise RuntimeError('test fallback')
            with patch.object(server,'DB',db),patch.object(server,'LOG',root/'log'),patch.object(server,'decode',return_value=10),patch.object(server,'chords',return_value=chords),patch.object(server,'audio_metadata',return_value={}),patch.object(server,'lookup_lyrics',return_value=None),patch.object(server,'separate'),patch.object(server,'qwen',side_effect=fake_qwen),patch.object(server,'transcribe',return_value=lyrics):
                server.init();server.process('t',src,None,False,'track')
            self.assertEqual(server.JOBS['t']['status'],'done');self.assertEqual(server.JOBS['t']['result']['lyrics'],lyrics)
            self.assertEqual(server.JOBS['t']['result']['chords'],chords);self.assertFalse(src.exists())
    def test_whisper_windows(self):
        import numpy as np
        calls=[]; audio=np.zeros(35*16000,dtype=np.float32)
        class Model:
            def __init__(self,*a,**k): pass
            def transcribe(self,data,**kw):
                calls.append(kw)
                w=types.SimpleNamespace(start=4,end=5,word=' слово')
                return iter([types.SimpleNamespace(words=[w],text='слово')]),types.SimpleNamespace(language='ru')
        import os
        with patch.dict(sys.modules,{'faster_whisper':types.SimpleNamespace(WhisperModel=Model),'faster_whisper.audio':types.SimpleNamespace(decode_audio=lambda *a,**kw:audio)}),patch.dict(os.environ,{'WHISPER_MODEL':'test'}):
            r=server.transcribe('dummy',None,lambda *a,**kw:None)
        self.assertEqual(len(r['chunks']),2);self.assertEqual(r['chunks'][1]['timestamp'],[19,20]); self.assertFalse(calls[-1]['condition_on_previous_text']);self.assertIsNone(calls[-1]['hallucination_silence_threshold'])
    def test_download_watchdog_slow(self):
        w=server.DownloadWatch(window=10,min_bytes=100,max_seconds=100)
        w.observe({'stage':'Загрузка модели A','bytes_done':0},0)
        for t in range(1,10):
            w.observe({'stage':'Загрузка модели A','bytes_done':t},t); w.check(t)
        with self.assertRaises(TimeoutError): w.check(10)
    def test_download_watchdog_progress_and_stage(self):
        w=server.DownloadWatch(window=10,min_bytes=100,max_seconds=30)
        w.observe({'stage':'Загрузка модели A','bytes_done':0},0)
        w.observe({'stage':'Загрузка модели A','bytes_done':200},9); w.check(10)
        w.observe({'stage':'Загрузка модели B','bytes_done':0},11)
        w.observe({'stage':'Загрузка модели B','bytes_done':200},20); w.check(21)
        w.observe({'stage':'Распознаём слова','fraction':0},22); w.check(200)
    def test_download_watchdog_absolute_limit(self):
        w=server.DownloadWatch(window=10,min_bytes=100,max_seconds=20)
        w.observe({'stage':'Загрузка модели A','bytes_done':0},0)
        w.observe({'stage':'Загрузка модели A','bytes_done':1000},9); w.check(10)
        w.observe({'stage':'Загрузка модели A','bytes_done':2000},19)
        with self.assertRaises(TimeoutError): w.check(20)
    def test_duplicate_audio_reuses_result(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); src=root/'track.mp3'; src.write_bytes(b'X'); db=root/'songs.sqlite3'
            result={'chords':[{'start':0,'end':10,'label':'C:maj'}],'lyrics':{'text':'hello','chunks':[{'text':'hello','timestamp':[0,1]}]},'errors':{},'warnings':[],'duration':10,'cache_version':server.CACHE_VERSION}
            with patch.object(server,'DB',db),patch.object(server,'LOG',root/'log'),patch.object(server,'decode',side_effect=AssertionError('cache must skip decoding')):
                server.init(); server.save_result('old',server.audio_digest(src),result)
                server.JOBS['dup']={}; server.ACTIVE.acquire(); server.process('dup',src,None,False,'same song')
                self.assertEqual(server.JOBS['dup']['result'],result); self.assertEqual(server.JOBS['dup']['status'],'done'); self.assertFalse(src.exists())
    def test_cache_ignores_incomplete_lyrics(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(server,'DB',root/'songs.sqlite3'),patch.object(server,'LOG',root/'log'):
                server.init(); server.save_result('old','digest',{'chords':[1],'lyrics':None,'errors':{'lyrics':'failure'}})
                self.assertIsNone(server.read_cache('digest'))
    def test_cache_ignores_previous_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(server,'DB',root/'songs.sqlite3'),patch.object(server,'LOG',root/'log'):
                server.init()
                with server.sqlite3.connect(server.DB) as db:
                    db.execute('INSERT INTO audio_cache VALUES (?,?)',('digest',json.dumps({'chords':[1],'lyrics':{'text':'old'}})))
                self.assertIsNone(server.read_cache('digest'))
    def test_clean_download_site_suffix(self):
        self.assertEqual(server.clean_title('Artist - Song (hitmo.net)'),'Artist - Song')
    def test_lyrics_identity_ignores_timestamp_variants(self):
        a={'syncedLyrics':'[00:01.00]Тёмные дворы\n[00:04.00]Забывают ночь'}
        b={'syncedLyrics':'[00:01.20]Темные дворы\n[00:04.30]Забывают ночь'}
        self.assertEqual(server.lyrics_identity(a),server.lyrics_identity(b))
    def test_lrclib_line_has_bounded_interval(self):
        response=[{'trackName':'Song','artistName':'Artist','duration':20,'syncedLyrics':'[00:02.00]one two three\n[00:08.00]four','plainLyrics':'one two three\nfour'}]
        class Reply:
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def read(self): return json.dumps(response).encode()
        with patch.object(server,'urlopen',return_value=Reply()):
            result=server.lookup_lyrics('Artist Song',20)
        self.assertEqual(result['chunks'][0]['timestamp'],[2,8])
        self.assertEqual(result['chunks'][1]['timestamp'],[8,15])
    def test_qwen_receives_bundled_ffmpeg(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); env=root/'.venv-qwen'; (env/'bin').mkdir(parents=True); (env/'bin'/'python').write_text(''); (env/'po09-ready').touch()
            output=root/'out.json'; output.write_text('{"text":"ok"}')
            calls=[]
            def fake_run(*args,**kwargs): calls.append((args,kwargs))
            with patch.object(server,'ROOT',root),patch.object(server,'run_child',side_effect=fake_run),patch('imageio_ffmpeg.get_ffmpeg_exe',return_value='/bundled/ffmpeg'):
                self.assertEqual(server.qwen('t',root/'v.wav',output,root/'m.wav')['text'],'ok')
            self.assertEqual(calls[-1][1]['env']['PO_STRUNAM_FFMPEG'],'/bundled/ffmpeg')
    def test_cached_whisper_fallback_only(self):
        import os, numpy as np
        calls=[]
        class Model:
            def __init__(self,name,**kw):
                calls.append((name,kw));
                if name!='large-v3-turbo': raise RuntimeError('not cached')
            def transcribe(self,data,**kw):
                w=types.SimpleNamespace(start=0,end=.5,word=' слово')
                return iter([types.SimpleNamespace(words=[w],text='слово')]),types.SimpleNamespace(language='ru')
        with patch.dict(sys.modules,{'faster_whisper':types.SimpleNamespace(WhisperModel=Model),'faster_whisper.audio':types.SimpleNamespace(decode_audio=lambda *a,**kw:np.zeros(16000,dtype=np.float32))}),patch.dict(os.environ,{'WHISPER_MODEL':''}):
            r=server.transcribe('dummy',None,lambda *a,**kw:None)
        self.assertEqual([c[0] for c in calls],['large-v3','large-v3-turbo']); self.assertTrue(all(c[1]['local_files_only'] for c in calls)); self.assertIn('turbo',r['source'])
    def test_normal_upload_does_not_download_qwen(self):
        with patch.object(server,'qwen_cached',return_value=False),patch.object(server,'qwen',side_effect=AssertionError('download must not start')),patch.object(server,'transcribe',return_value={'text':'слова'}) as w:
            self.assertEqual(server.recognize_lyrics('t','v','mix','out'),({'text':'слова'},None)); self.assertFalse(w.call_args.kwargs['quality'])
    def test_prepared_qwen_and_quality_retry(self):
        with patch.object(server,'qwen_cached',return_value=True),patch.object(server,'qwen',return_value={'text':'слова'}) as q,patch.object(server,'transcribe',side_effect=AssertionError('Whisper must not start')):
            self.assertEqual(server.recognize_lyrics('t','v','mix','out'),({'text':'слова'},None)); q.assert_called_once()
        with patch.object(server,'qwen_cached',return_value=False),patch.object(server,'qwen',side_effect=RuntimeError('failed')),patch.object(server,'transcribe',return_value={'text':'слова'}) as w:
            self.assertIn('Whisper',server.recognize_lyrics('t','v','mix','out',quality=True)[1]); self.assertTrue(w.call_args.kwargs['quality'])
    def test_chord_and_vocal_caches(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); server.JOBS['t']={}; chord_rows=[{'start':0,'end':5,'label':'C:maj'}]
            def fake_sep(wav,target,notify): target.write_bytes(b'x'*100)
            with patch.object(server,'DB',root/'songs.sqlite3'),patch.object(server,'LOG',root/'log'),patch.object(server,'chords',return_value=chord_rows) as c,patch.object(server,'separate',side_effect=fake_sep) as v:
                server.init(); self.assertEqual(server.cached_chords('abc',5,root/'mix.wav'),chord_rows); self.assertEqual(server.cached_chords('abc',5,root/'mix.wav'),chord_rows); c.assert_called_once()
                a=server.cached_vocals('t','abc',root/'mix.wav',root/'target.wav'); b=server.cached_vocals('t','abc',root/'mix.wav',root/'target2.wav'); self.assertEqual(a,b); v.assert_called_once(); self.assertEqual(a.read_bytes(),b'x'*100)
if __name__=='__main__': unittest.main()
