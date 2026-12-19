"""Local-only HTTP server. No uploaded audio leaves this machine."""
import hashlib, shutil, signal, queue, platform, json, logging, math, os, re, sqlite3, ssl, subprocess, sys, tempfile, threading, time, uuid, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs, urlencode
from urllib.request import urlopen, Request
ROOT=Path(__file__).resolve().parent
DB=ROOT/'data'/'songs.sqlite3'
LOG=ROOT/'data'/'analysis.log'
MAX=50*1024*1024
CACHE_VERSION='0.13-line-alignment-restored-1'
JOBS={}; LOCK=threading.Lock(); ACTIVE=threading.Lock()

def configure_tls():
    """Use the CA bundle installed with the app's Python, including urllib/torch."""
    try:
        import certifi
        bundle=certifi.where()
        os.environ.setdefault('SSL_CERT_FILE',bundle)
        os.environ.setdefault('REQUESTS_CA_BUNDLE',bundle)
        return bundle
    except (ImportError,OSError):
        return None

def init():
    configure_tls()
    DB.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB) as db:
        db.execute('CREATE TABLE IF NOT EXISTS analyses (id TEXT PRIMARY KEY, result TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS audio_cache (digest TEXT PRIMARY KEY, result TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS chord_cache (digest TEXT PRIMARY KEY, duration REAL NOT NULL, chords TEXT NOT NULL)')
    logging.basicConfig(filename=LOG,level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')

def normalize_rows(rows, duration):
    out=[]
    for row in rows:
        a=float(row['start_time']); b=float(row['end_time']); name=str(row['chord'])
        if not math.isfinite(a) or not math.isfinite(b): continue
        a=max(0,min(duration,a)); b=max(0,min(duration,b))
        if b>a: out.append({'start':a,'end':b,'label':name})
    out.sort(key=lambda r:r['start'])
    if not out or not any(re.match(r'^[A-G]',x['label']) for x in out): raise ValueError('Модель не нашла аккорды в записи.')
    return out

def set_job(j, **kw):
    with LOCK: JOBS[j].update(kw)

def cancelled(j):
    with LOCK: return JOBS[j].get('cancelled',False)

def stage(j, text, fraction=None, **extra):
    if cancelled(j): raise InterruptedError('Отменено')
    fields=dict(stage=text,fraction=fraction,updated=time.time(),audio_done=None,audio_total=None,bytes_done=None,bytes_total=None,rate=None)
    fields.update(extra); set_job(j,**fields)

def progress(j,text,fraction=None,**extra):
    stage(j,text,fraction,**extra)

# The watchdog uses byte growth, not console chatter or UI estimates.
class DownloadWatch:
    def __init__(self,window=90,min_bytes=8*1024*1024,max_seconds=600):
        self.window=window; self.min_bytes=min_bytes; self.max_seconds=max_seconds
        self.name=None; self.started=None; self.anchor=None; self.base=0; self.latest=0
    def observe(self,event,now):
        name=event.get('stage','')
        if not name.startswith('Загрузка модели '):
            self.name=None; return
        count=max(0,int(event.get('bytes_done') or 0))
        if name!=self.name:
            self.name=name; self.started=now; self.anchor=now; self.base=count; self.latest=count
        else: self.latest=max(self.latest,count)
    def check(self,now):
        if self.name is None: return
        if now-self.started>=self.max_seconds: raise TimeoutError('Скачивание модели слишком долгое')
        if now-self.anchor>=self.window:
            if self.latest-self.base<self.min_bytes: raise TimeoutError('Скачивание модели не продвигается')
            self.anchor=now; self.base=self.latest

QWEN_RETRY_AFTER=0

def run_child(j,cmd,timeout,watch_download=False,env=None):
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True,env=env)
    messages=queue.Queue(); watch=DownloadWatch() if watch_download else None
    def reader():
        for line in proc.stdout: messages.put(line)
        messages.put(None)
    threading.Thread(target=reader,daemon=True).start(); start=time.monotonic(); eof=False
    try:
        while not eof:
            if cancelled(j): raise InterruptedError('Отменено')
            now=time.monotonic()
            if now-start>timeout: raise TimeoutError('Превышено время операции')
            if watch: watch.check(now)
            try: line=messages.get(timeout=.5)
            except queue.Empty: continue
            if line is None: eof=True; continue
            if line.startswith('PO09 '):
                event=json.loads(line[5:])
                if watch: watch.observe(event,now)
                stage(j,event.pop('stage'),event.pop('fraction',None),**event)
            else: logging.info('ASR: %s',line.rstrip())
        if proc.wait(timeout=10): raise RuntimeError('Дополнительный движок не запустился; подробности в analysis.log')
    finally:
        if proc.poll() is None:
            try: os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try: os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                proc.wait()
        if proc.stdout: proc.stdout.close()

def qwen_cached():
    if sys.platform!='darwin' or platform.machine()!='arm64': return False
    env=ROOT/'.venv-qwen'
    if not (env/'bin'/'python').exists() or not (env/'po09-ready').exists(): return False
    marker_dir=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache'/'huggingface')))/'po09-models'
    for repo in ('moona3k--mlx-qwen3-asr-1.7b-8bit','Qwen--Qwen3-ForcedAligner-0.6B'):
        try:
            saved=json.loads((marker_dir/(repo+'.json')).read_text()); local=Path(saved['path'])
            if not saved['files'] or not all((local/name).is_file() for name in saved['files']): return False
        except (OSError,ValueError,KeyError,TypeError): return False
    return True

def aligner_cached():
    if sys.platform!='darwin' or platform.machine()!='arm64': return False
    marker=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache'/'huggingface')))/'po09-models'/'Qwen--Qwen3-ForcedAligner-0.6B.json'
    try:
        saved=json.loads(marker.read_text()); local=Path(saved['path'])
        return bool(saved['files']) and all((local/name).is_file() for name in saved['files'])
    except (OSError,ValueError,KeyError,TypeError): return False

def qwen(j,path,output,original):
    global QWEN_RETRY_AFTER
    if sys.platform!='darwin' or platform.machine()!='arm64': raise RuntimeError('Qwen MLX требует Apple Silicon')
    if time.monotonic()<QWEN_RETRY_AFTER: raise RuntimeError('Qwen временно пропущен после ошибки загрузки')
    env=ROOT/'.venv-qwen'; exe=env/'bin'/'python'; ready=env/'po09-ready'
    try:
        if not ready.exists():
            stage(j,'Устанавливаем дополнительный движок Qwen')
            if not exe.exists(): run_child(j,[sys.executable,'-m','venv',str(env)],90)
            run_child(j,[str(exe),'-m','pip','install','--timeout','15','--retries','1','mlx-qwen3-asr==0.4.4','soundfile==0.12.1'],240)
            ready.touch()
        stage(j,'Подготавливаем Qwen · Apple Silicon')
        import imageio_ffmpeg
        child_env=os.environ.copy()
        child_env['PO_STRUNAM_FFMPEG']=imageio_ffmpeg.get_ffmpeg_exe()
        run_child(j,[str(exe),str(ROOT/'lyrics_qwen.py'),str(path),str(output),str(original)],1800,watch_download=True,env=child_env)
        return json.loads(output.read_text())
    except InterruptedError: raise
    except Exception:
        # Don't repeat an expensive failed download for every song in this session.
        QWEN_RETRY_AFTER=time.monotonic()+1800
        raise

def align_known_lyrics(j,path,lyrics,output):
    import imageio_ffmpeg
    text_file=output.with_suffix('.txt'); text_file.write_text(lyrics['text'],encoding='utf8')
    child_env=os.environ.copy(); child_env['PO_STRUNAM_FFMPEG']=imageio_ffmpeg.get_ffmpeg_exe()
    stage(j,'Синхронизируем слова с музыкой')
    run_child(j,[str(ROOT/'.venv-qwen'/'bin'/'python'),str(ROOT/'lyrics_qwen.py'),'--align',str(path),str(output),str(text_file)],300,env=child_env)
    return json.loads(output.read_text())

def decode(src, wav):
    import imageio_ffmpeg, soundfile as sf
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-i',str(src),'-t','601','-vn','-ac','2','-ar','44100','-c:a','pcm_s16le',str(wav)]
    subprocess.run(cmd,check=True,capture_output=True,timeout=120)
    duration=sf.info(str(wav)).duration
    if not 0.4<=duration<=600: raise ValueError('Поддерживаются записи от 0,4 секунды до 10 минут.')
    return duration

def chords(wav,duration):
    from lv_chordia.chord_recognition import chord_recognition
    return normalize_rows(chord_recognition(str(wav),chord_dict_name='submission'),duration)

def separate(wav, target, notify=None):
    import torch, soundfile as sf
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    model=get_model('htdemucs').cpu().eval()
    data,sr=sf.read(str(wav),dtype='float32',always_2d=True)
    if sr!=model.samplerate: raise ValueError('Неподдерживаемая частота модели')
    mix=torch.from_numpy(data.T.copy()); ref=mix.mean(0); mean=ref.mean(); std=ref.std().clamp(min=1e-8)
    import demucs.apply as apply_module
    original=apply_module.tqdm
    class Meter:
        @staticmethod
        def tqdm(iterable,**kwargs):
            total=len(iterable)
            if notify: notify(0,total)
            for i,item in enumerate(iterable,1):
                yield item
                if notify: notify(i,total)
    if notify: apply_module.tqdm=Meter
    try:
        with torch.inference_mode():
            stems=apply_model(model,((mix-mean)/std)[None],device='cpu',shifts=1,split=True,overlap=.25,progress=True)[0]*std+mean
    finally: apply_module.tqdm=original
    vocal=stems[model.sources.index('vocals')].cpu().numpy().T
    sf.write(str(target),vocal,sr,subtype='FLOAT')

def transcribe(path,language,notify,quality=True):
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    notify('Загружаем Whisper из памяти компьютера',None)
    override=os.environ.get('WHISPER_MODEL')
    candidates=[override] if override else (['large-v3','large-v3-turbo','medium','small','base','tiny'] if quality else ['large-v3-turbo','large-v3','medium','small','base','tiny'])
    model=None; model_id=None
    for candidate in candidates:
        try:
            model=WhisperModel(candidate,device='cpu',compute_type='int8',cpu_threads=min(6,os.cpu_count() or 2),local_files_only=True)
            model_id=candidate; break
        except Exception: logging.info('Whisper model not usable in local cache: %s',candidate,exc_info=True)
    if model is None: raise FileNotFoundError('Нет ранее скачанной модели Whisper. Проверь подключение к интернету и повтори попытку Qwen после перезапуска приложения.')
    audio=decode_audio(str(path),sampling_rate=16000); sr=16000; duration=len(audio)/sr
    chunks=[]; texts=[]; lang=language or None
    # Use a high-energy window to avoid detecting the language from a silent intro.
    if not lang and len(audio):
        windows=[audio[a:a+30*sr] for a in range(0,len(audio),30*sr)]
        loud=max(windows,key=lambda x:float(np.mean(x*x)))
        _,info=model.transcribe(loud,task='transcribe',vad_filter=False); lang=info.language
    window=(18 if quality else 24)*sr
    for a in range(0,len(audio),window):
        b=min(len(audio),a+window); left=max(0,a-3*sr); right=min(len(audio),b+3*sr)
        notify('Распознаём слова · Whisper',a/len(audio),audio_done=a/sr,audio_total=duration)
        part=audio[left:right]
        segs,info=model.transcribe(part,language=lang,task='transcribe',beam_size=5 if quality else 3,word_timestamps=True,condition_on_previous_text=False,vad_filter=False,no_speech_threshold=.8,temperature=(0.0,0.2,0.4) if quality else (0.0,0.2),hallucination_silence_threshold=None)
        block=[]
        for seg in segs:
            for w in seg.words or []:
                if w.start is None or w.end is None: continue
                x=float(w.start)+left/sr; y=float(w.end)+left/sr
                if a/sr<=(x+y)/2<b/sr and w.word.strip(): block.append({'text':w.word.strip(),'timestamp':[max(0,x),min(duration,y)]})
            if not seg.words and seg.text.strip():
                x=float(seg.start)+left/sr; y=float(seg.end)+left/sr
                if a/sr<=(x+y)/2<b/sr: block.append({'text':seg.text.strip(),'timestamp':[max(0,x),min(duration,y)]})
        chunks.extend(block); texts.append(' '.join(w['text'] for w in block))
        notify('Распознаём слова · Whisper',b/len(audio),audio_done=b/sr,audio_total=duration)
    if not chunks: raise ValueError('Модель не нашла разборчивого вокала.')
    return {'text':'\n'.join(x for x in texts if x),'chunks':chunks,'language':lang,'source':'Whisper '+str(model_id)+' · перекрывающиеся окна'}

def norm_title(text):
    return ' '.join(re.sub(r'[^\w]+',' ',str(text).casefold().replace('ё','е').replace('_',' ')).split())

def clean_title(text):
    text=re.sub(r'\s*\([^)]*(?:official|audio|lyrics|mp3|video|ремастер|(?:www\.)?[\w-]+\.(?:com|net|ru|org))[^)]*\)','',str(text),flags=re.I)
    return re.sub(r'\s+',' ',text.replace('_',' ')).strip(' -–—')

def lyrics_identity(row):
    text=row.get('plainLyrics') or re.sub(r'\[[^]]+\]',' ',row.get('syncedLyrics') or '')
    return norm_title(text)

def lookup_lyrics(title,duration):
    # Only the file title and duration are used; the audio is never sent.
    title=clean_title(title)
    if not title or len(title)>250: return None
    req=Request('https://lrclib.net/api/search?'+urlencode({'q':title}),headers={'User-Agent':'PoStrunam/0.8 (local lyrics lookup)'})
    bundle=configure_tls()
    context=ssl.create_default_context(cafile=bundle) if bundle else ssl.create_default_context()
    with urlopen(req,timeout=8,context=context) as f: rows=json.load(f)
    key=norm_title(title); matches=[]
    for row in rows:
        track=row.get('trackName',''); artist=row.get('artistName','')
        if row.get('syncedLyrics') and abs(float(row.get('duration') or 0)-duration)<=2 and key in {norm_title(track),norm_title(artist+' '+track),norm_title(track+' '+artist)}:
            matches.append(row)
    if not matches: return None
    # Album duplicates and harmless timestamp variants are fine; different words are not.
    if len({(norm_title(x.get('artistName','')),lyrics_identity(x)) for x in matches})!=1: return None
    matches.sort(key=lambda x:abs(float(x.get('duration') or 0)-duration))
    rows=[]
    raw=matches[0]['syncedLyrics']; off=re.search(r'\[offset:([+-]?\d+)\]',raw,re.I); offset=int(off[1])/1000 if off else 0
    for line in raw.splitlines():
        tags=list(re.finditer(r'\[(\d+):(\d+(?:\.\d+)?)\]',line))
        if not tags: continue
        text=line[tags[-1].end():].strip()
        for tag in tags:
            t=max(0,60*int(tag[1])+float(tag[2])+offset)
            if t<duration: rows.append((t,text))
    rows.sort(); chunks=[]
    for i,(t,text) in enumerate(rows):
        if text:
            following=rows[i+1][0] if i+1<len(rows) else t+7
            end=max(t+.1,min(duration,following,t+7))
            chunks.append({'text':text,'timestamp':[t,end]}) # line interval; word positions remain estimated
    if not chunks: return None
    return {'text':'\n'.join(c['text'] for c in chunks),'chunks':chunks,'source':'LRCLIB','language':None}

def audio_metadata(src):
    import imageio_ffmpeg
    p=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-i',str(src)],capture_output=True,text=True,timeout=15)
    out={}
    for line in p.stderr.splitlines():
        m=re.match(r'\s*(title|artist)\s*:\s*(.+)',line,re.I)
        if m: out[m[1].lower()]=m[2].strip()
    return out

def audio_digest(src):
    h=hashlib.sha256()
    with src.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read_cache(digest):
    with sqlite3.connect(DB) as db: row=db.execute('SELECT result FROM audio_cache WHERE digest=?',(digest,)).fetchone()
    if not row: return None
    result=json.loads(row[0])
    return result if result.get('cache_version')==CACHE_VERSION else None

def save_result(j,digest,result,only=False):
    result['cache_version']=CACHE_VERSION
    with sqlite3.connect(DB) as db:
        db.execute('INSERT OR REPLACE INTO analyses VALUES (?,?)',(j,json.dumps(result,ensure_ascii=False)))
        if not only and result.get('chords') and result.get('lyrics') and not result.get('errors'):
            db.execute('INSERT OR REPLACE INTO audio_cache VALUES (?,?)',(digest,json.dumps(result,ensure_ascii=False)))
        elif only and result.get('lyrics') and not result.get('errors'):
            old=db.execute('SELECT result FROM audio_cache WHERE digest=?',(digest,)).fetchone()
            if old:
                merged=json.loads(old[0]); merged['lyrics']=result['lyrics']; merged['warnings']=result.get('warnings',[])
                db.execute('UPDATE audio_cache SET result=? WHERE digest=?',(json.dumps(merged,ensure_ascii=False),digest))

def cached_chords(digest,duration,wav):
    with sqlite3.connect(DB) as db:
        row=db.execute('SELECT duration,chords FROM chord_cache WHERE digest=?',(digest,)).fetchone()
    if row and abs(row[0]-duration)<.05: return json.loads(row[1])
    result=chords(wav,duration)
    with sqlite3.connect(DB) as db: db.execute('INSERT OR REPLACE INTO chord_cache VALUES (?,?,?)',(digest,duration,json.dumps(result)))
    return result

def cached_vocals(j,digest,wav,target):
    directory=DB.parent/'vocal_cache'; directory.mkdir(exist_ok=True)
    cached=directory/(digest+'.wav')
    if cached.is_file() and cached.stat().st_size>44:
        os.utime(cached,None); return cached
    separate(wav,target,lambda n,total:stage(j,'Отделяем вокал · Demucs',n/max(1,total)))
    # Keep only two recent vocal stems; audio remains local. Failed writes do not create cache hits.
    if target.is_file() and target.stat().st_size>44:
        temp=directory/(digest+'.tmp')
        try:
            shutil.copyfile(target,temp); os.replace(temp,cached)
            for old in sorted(directory.glob('*.wav'),key=lambda x:x.stat().st_mtime,reverse=True)[2:]: old.unlink(missing_ok=True)
            return cached
        except OSError: logging.exception('Vocal cache'); temp.unlink(missing_ok=True)
    return target

def recognize_lyrics(j,vocals,wav,out,quality=False):
    notify=lambda text,fraction,**kw:stage(j,text,fraction,**kw)
    # A normal upload never waits for Qwen downloads when a local Whisper is available.
    # An explicit retry prefers quality and allows an attempt to prepare Qwen.
    if qwen_cached() or quality:
        try: return qwen(j,vocals,out,wav),None
        except InterruptedError: raise
        except Exception: logging.exception('Qwen')
        return transcribe(vocals,None,notify,quality=quality),'Текст распознан резервной моделью Whisper.'
    try: return transcribe(vocals,None,notify,quality=False),None
    except FileNotFoundError:
        return qwen(j,vocals,out,wav),None

def process(j, src, language, only, title="", force_audio=False):
    result={'chords':None,'lyrics':None,'errors':{},'warnings':[],'cache_version':CACHE_VERSION}
    try:
        stage(j,'Подготавливаем аудио'); digest=audio_digest(src)
        cached=read_cache(digest) if not only and not force_audio else None
        if cached:
            stage(j,'Сохраняем результат'); save_result(j,digest,cached)
            set_job(j,status='done',stage='Готово',fraction=1,progress=100,result=cached); return
        with tempfile.TemporaryDirectory(prefix='po-strunam-') as td:
            wav=Path(td)/'audio.wav'; vocals=Path(td)/'vocals.wav'
            stage(j,'Подготавливаем аудио'); duration=decode(src,wav); result['duration']=duration
            if not only:
                stage(j,'Распознаём аккорды · LV-Chordia')
                try: result['chords']=cached_chords(digest,duration,wav)
                except Exception as e: logging.exception('LV-Chordia'); result['errors']['chords']=str(e)
                set_job(j,result=json.loads(json.dumps(result)))
            stage(j,'Ищем текст песни')
            try:
                meta=audio_metadata(src); queries=[]
                if meta.get('title') and meta.get('artist'): queries.append(meta['artist']+' '+meta['title'])
                queries.append(title)
                for query in ([] if force_audio else dict.fromkeys(queries)):
                    result['lyrics']=lookup_lyrics(query,duration)
                    if result['lyrics']: break
            except Exception: logging.exception('LRCLIB unavailable')
            if not result['lyrics']:
                stage(j,'Отделяем вокал · Demucs')
                try: vocals=cached_vocals(j,digest,wav,vocals)
                except InterruptedError: raise
                except Exception:
                    logging.exception('Demucs'); result['warnings'].append('Не удалось отделить вокал; использована исходная запись.'); vocals=wav
                try:
                    result['lyrics'],warning=recognize_lyrics(j,vocals,wav,Path(td)/'qwen.json',quality=only)
                    if warning: result['warnings'].append(warning)
                except InterruptedError: raise
                except Exception as e: logging.exception('Lyrics'); result['errors']['lyrics']=str(e)
            stage(j,'Сохраняем результат')
            save_result(j,digest,result,only)
            set_job(j,status='done',stage='Готово',fraction=1,progress=100,result=result)
    except InterruptedError: set_job(j,status='cancelled',stage='Отменено')
    except Exception as e:
        logging.exception('Pipeline'); set_job(j,status='error',stage='Ошибка',error=str(e))
    finally:
        src.unlink(missing_ok=True); ACTIVE.release()

class PDFWithoutText(ValueError):
    pass


PDF_OCR = threading.Lock()


def read_graphic_tab(data):
    worker = ROOT / '.venv' / 'bin' / 'po-tab-ocr'
    if not worker.is_file():
        raise ValueError('Графические табы в этом запуске недоступны. Можно загрузить MusicXML (.mxl или .musicxml).')
    if not PDF_OCR.acquire(blocking=False):
        raise ValueError('Уже читается другой PDF. Попробуй чуть позже.')
    try:
        with tempfile.TemporaryDirectory(prefix='po-strunam-tab-') as tmp:
            source = Path(tmp) / 'tab.pdf'
            source.write_bytes(data)
            result = subprocess.run([str(worker), str(source)], capture_output=True, text=True,
                                    timeout=45, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError('Не успели прочитать табы. Попробуй загрузить меньше страниц.') from exc
    finally:
        PDF_OCR.release()
    if result.returncode or not result.stdout.strip():
        raise ValueError('Не удалось прочитать лады в PDF. Поддерживаются чёткие шестиструнные табы до 8 страниц. Для обычного нотного стана используй MusicXML.')
    return result.stdout


def notation_text(data, kind):
    import io
    if kind == 'mxl':
        import zipfile
        from xml.etree import ElementTree
        from pathlib import PurePosixPath

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            container = archive.getinfo('META-INF/container.xml')
            if container.file_size > 65536:
                raise ValueError('Список файлов MusicXML слишком большой.')
            root = ElementTree.fromstring(archive.read(container))
            entry = next(root.iterfind('.//{*}rootfile'), None)
            if entry is None:
                raise ValueError('В архиве MXL не найдена партитура.')
            name = entry.get('full-path', '')
            path = PurePosixPath(name)
            if not name or path.is_absolute() or '..' in path.parts:
                raise ValueError('В архиве MXL указан неверный путь к партитуре.')
            members = archive.getinfo(name)
            if members.file_size > 3 * 1024 * 1024:
                raise ValueError('Партитура внутри MXL больше 3 МБ.')
            return archive.read(members).decode('utf-8-sig')

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise ValueError('PDF защищён паролем. Открой незашифрованную копию.')
    if len(reader.pages) > 40:
        raise ValueError('PDF слишком длинный. Выбери до 40 страниц.')
    pages = []
    total_chars = 0
    for page in reader.pages:
        page_text = page.extract_text(extraction_mode='layout', layout_mode_space_vertically=False)
        total_chars += len(page_text)
        if total_chars > 300000:
            raise ValueError('Слишком много текста в PDF.')
        pages.append(page_text)
    text = '\n\n'.join(pages)
    if not text.strip():
        raise PDFWithoutText('В PDF нет текстовых табов. Для обычных нот подойдёт MusicXML.')
    return text



class Handler(BaseHTTPRequestHandler):
    def reply(self,obj,code=200):
        body=json.dumps(obj,ensure_ascii=False).encode(); self.send_response(code); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body)
    def trusted(self):
        host=self.headers.get('Host',''); origin=self.headers.get('Origin','')
        return host in ('127.0.0.1:8000','localhost:8000') and origin in ('','http://127.0.0.1:8000','http://localhost:8000')
    def do_GET(self):
        if not self.trusted(): return self.reply({'error':'Forbidden'},403)
        path=urlsplit(self.path).path
        if path=='/':
            body=(ROOT/'index.html').read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(body); return
        if path=='/favicon.svg':
            body=(ROOT/'favicon.svg').read_bytes(); self.send_response(200); self.send_header('Content-Type','image/svg+xml'); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','public, max-age=86400'); self.end_headers(); self.wfile.write(body); return
        if path=='/api/health': return self.reply({'ok':True})
        if path.startswith('/api/jobs/'):
            j=path.rsplit('/',1)[-1]
            with LOCK: data=JOBS.get(j); data=json.loads(json.dumps(data)) if data else None
            if data: return self.reply(data)
            with sqlite3.connect(DB) as db: row=db.execute('SELECT result FROM analyses WHERE id=?',(j,)).fetchone()
            return self.reply({'status':'done','progress':100,'result':json.loads(row[0])} if row else {'error':'Задача не найдена'},200 if row else 404)
        return self.reply({'error':'Not found'},404)
    def do_POST(self):
        if not self.trusted(): return self.reply({'error':'Forbidden'},403)
        url=urlsplit(self.path)
        if url.path == '/api/notation':
            return self.import_notation(url.query)
        if url.path.startswith('/api/cancel/'):
            j=url.path.rsplit('/',1)[-1]
            with LOCK:
                if j in JOBS: JOBS[j]['cancelled']=True
            return self.reply({'ok':True})
        if url.path!='/api/analyze': return self.reply({'error':'Not found'},404)
        q=parse_qs(url.query); lang=q.get('language',[''])[0]; only=q.get('only',[''])[0]=='lyrics'
        if lang not in ('','ru','en','uk','es','fr'): return self.reply({'error':'Неизвестный язык'},400)
        try: n=int(self.headers.get('Content-Length','0'))
        except ValueError: n=0
        if not 0<n<=MAX: return self.reply({'error':'Файл пустой или больше 50 МБ'},400)
        if not ACTIVE.acquire(blocking=False): return self.reply({'error':'Предыдущая обработка ещё завершается. Попробуй чуть позже.'},409)
        src=None
        try:
            fd,name=tempfile.mkstemp(prefix='po-strunam-',suffix='.audio'); src=Path(name)
            with os.fdopen(fd,'wb') as f:
                left=n
                while left:
                    chunk=self.rfile.read(min(left,1024*1024))
                    if not chunk: raise ValueError('Загрузка прервалась')
                    f.write(chunk); left-=len(chunk)
            j=uuid.uuid4().hex; set_new={'status':'running','stage':'Загрузка завершена','progress':2,'fraction':None,'started':time.time(),'updated':time.time()}
            with LOCK: JOBS[j]=set_new
            threading.Thread(target=process,args=(j,src,lang,only,q.get('title',[''])[0],q.get('force',['0'])[0]=='1'),daemon=True).start(); return self.reply({'id':j},202)
        except Exception as e:
            if src: src.unlink(missing_ok=True)
            ACTIVE.release(); return self.reply({'error':str(e)},500)

    def import_notation(self, query):
        kind = parse_qs(query).get('kind', [''])[0]
        if kind not in ('pdf', 'mxl', 'pdf-tab'):
            return self.reply({'error': 'Выбери PDF или MXL.'}, 400)
        try:
            size = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            size = 0
        if not 0 < size <= 10 * 1024 * 1024:
            return self.reply({'error': 'Файл пустой или больше 10 МБ.'}, 400)
        try:
            self.connection.settimeout(15)
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError('Загрузка прервалась.')
            if kind == 'pdf-tab':
                text, graphic = read_graphic_tab(data), True
            else:
                try:
                    text, graphic = notation_text(data, kind), False
                except PDFWithoutText:
                    text, graphic = read_graphic_tab(data), True
        except ValueError as exc:
            return self.reply({'error': str(exc)}, 422)
        except ImportError:
            return self.reply({'error': 'Для PDF недоступен модуль чтения. Перезапусти приложение через Запуск.command.'}, 503)
        except Exception:
            logging.exception('Notation import (%s)', kind)
            return self.reply({'error': f'Не удалось прочитать {kind.upper()}. Проверь, открывается ли файл.'}, 422)
        return self.reply({'text': text, 'graphic': graphic})
    def log_message(self,*args): pass

if __name__=='__main__':
    init(); server=ThreadingHTTPServer(('127.0.0.1',8000),Handler)
    print('По струнам: http://127.0.0.1:8000\nНе закрывайте это окно во время работы.',flush=True)
    threading.Timer(.5,lambda:webbrowser.open('http://127.0.0.1:8000')).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
