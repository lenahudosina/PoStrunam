"""Optional isolated Apple Silicon worker. JSON progress lines, result to file."""
import json, sys, os, inspect, subprocess
from pathlib import Path
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT','15')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT','10')
ASR_REPO='moona3k/mlx-qwen3-asr-1.7b-8bit'
ALIGN_REPO='Qwen/Qwen3-ForcedAligner-0.6B'

def emit(**data): print('PO09 '+json.dumps(data,ensure_ascii=False),flush=True)

def download(repo,notify=emit):
    from huggingface_hub import snapshot_download, hf_hub_download, HfApi
    from tqdm.auto import tqdm
    marker=Path(os.environ.get('HF_HOME',str(Path.home()/'.cache'/'huggingface')))/'po09-models'/(repo.replace('/','--')+'.json')
    try:
        saved=json.loads(marker.read_text()); local=Path(saved['path'])
        if saved['files'] and all((local/name).is_file() for name in saved['files']): return str(local)
    except (OSError,ValueError,KeyError,TypeError): pass
    notify(stage='Загрузка модели '+repo.split('/')[-1],fraction=None,bytes_done=0)
    info=HfApi().model_info(repo,files_metadata=True,timeout=20)
    files=[f for f in info.siblings if not f.rfilename.startswith('.') and not f.rfilename.lower().endswith(('.md','.png','.jpg','.pdf'))]
    total=sum(f.size or 0 for f in files); completed=0
    for f in files:
        name=f.rfilename; size=f.size or 0; base=completed
        class Meter(tqdm):
            def update(self,n=1):
                super().update(n)
                if getattr(self,'unit',None)=='B' and total:
                    rate=self.format_dict.get('rate')
                    notify(stage='Загрузка модели '+repo.split('/')[-1],fraction=min(1,(base+self.n)/total),bytes_done=min(total,base+self.n),bytes_total=total,rate=rate)
        kw={'tqdm_class':Meter} if 'tqdm_class' in inspect.signature(hf_hub_download).parameters else {}
        # Exact revision makes a cached snapshot consistent across files.
        hf_hub_download(repo,name,revision=info.sha,**kw); completed+=size
        notify(stage='Загрузка модели '+repo.split('/')[-1],fraction=completed/total if total else None,bytes_done=completed,bytes_total=total,rate=None)
    local=snapshot_download(repo,revision=info.sha,local_files_only=True)
    # Preserve the main ref for libraries that resolve the default aligner by repo ID.
    # The worker explicitly passes the downloaded local aligner instead.
    marker.parent.mkdir(parents=True,exist_ok=True); marker.write_text(json.dumps({'path':local,'files':[f.rfilename for f in files]}))
    return local

def resample(audio, source_rate, target_rate=16000):
    """Resample with the app's bundled FFmpeg; the worker has no system ffmpeg."""
    if source_rate==target_rate: return audio
    import numpy as np
    exe=os.environ.get('PO_STRUNAM_FFMPEG')
    if not exe or not Path(exe).is_file():
        raise RuntimeError('Встроенный FFmpeg недоступен для Qwen')
    cmd=[exe,'-nostdin','-v','error','-f','f32le','-ac','1','-ar',str(source_rate),'-i','pipe:0','-f','f32le','-ac','1','-ar',str(target_rate),'pipe:1']
    raw=subprocess.run(cmd,input=np.ascontiguousarray(audio,dtype=np.float32).tobytes(),capture_output=True,check=True,timeout=180).stdout
    return np.frombuffer(raw,dtype=np.float32).copy()

def align_main():
    from mlx_qwen3_asr import ForcedAligner
    import soundfile as sf, numpy as np
    path,out,text_path=sys.argv[2:5]
    align_local=download(ALIGN_REPO)
    emit(stage='Загружаем синхронизацию слов',fraction=None)
    data,sr=sf.read(path,dtype='float32',always_2d=True); data=resample(data.mean(axis=1),sr)
    text=Path(text_path).read_text(encoding='utf8')
    words=ForcedAligner(model_path=align_local).align(np.ascontiguousarray(data),text,'Russian')
    chunks=[{'text':w.text,'timestamp':[float(w.start_time),float(w.end_time)]} for w in words if str(w.text).strip()]
    if not chunks: raise RuntimeError('Не удалось синхронизировать слова')
    Path(out).write_text(json.dumps({'text':text,'chunks':chunks,'language':'Russian','source':'LRCLIB + синхронизация слов'},ensure_ascii=False),encoding='utf8')

def main():
    from mlx_qwen3_asr import Session, ForcedAligner
    import wave, soundfile as sf, numpy as np
    path,out,original=sys.argv[1:4]
    # Pre-cache both public repositories so installation/download is distinct from inference.
    local=download(ASR_REPO); align_local=download(ALIGN_REPO)
    emit(stage='Загружаем Qwen в память',fraction=None)
    session=Session(model=local)
    aligner=ForcedAligner(model_path=align_local)
    data,sr=sf.read(path,dtype='float32',always_2d=True); data=data.mean(axis=1); duration=len(data)/sr
    data=resample(data,sr); sr=16000
    mix=None
    if original!=path:
        mix,mix_sr=sf.read(original,dtype='float32',always_2d=True)
        mix=resample(mix.mean(axis=1),mix_sr)
    chunks=[]; language=None; texts=[]; truncated=False
    rms=float(np.sqrt(np.mean(data*data)))
    for a in range(0,len(data),24*sr):
        b=min(len(data),a+24*sr); left=max(0,a-3*sr); right=min(len(data),b+3*sr)
        emit(stage='Распознаём слова · Qwen',fraction=a/len(data),audio_done=a/sr,audio_total=duration)
        result=session.transcribe((np.ascontiguousarray(data[left:right]),sr),return_timestamps=True,language=language,forced_aligner=aligner)
        if result.language and not language and result.text.strip(): language=result.language
        truncated=truncated or bool(getattr(result,'truncated',False))
        if result.text.strip() and not result.segments: raise RuntimeError('Qwen не вернул временные метки')
        selected=[]
        for w in result.segments or []:
            start=float(w['start'])+left/sr; end=float(w['end'])+left/sr; mid=(start+end)/2
            if a/sr<=mid<b/sr and str(w['text']).strip():
                selected.append({'text':str(w['text']).strip(),'timestamp':[max(0,start),min(duration,end)]})
        if not selected and mix is not None and float(np.sqrt(np.mean(data[a:b]**2)))>max(.001,.15*rms):
            emit(stage='Перепроверяем пропущенный фрагмент · Qwen',fraction=a/len(data),audio_done=a/sr,audio_total=duration)
            retry=session.transcribe((np.ascontiguousarray(mix[left:right]),sr),return_timestamps=True,language=language,forced_aligner=aligner)
            if not getattr(retry,'truncated',False):
                for w in retry.segments or []:
                    start=float(w['start'])+left/sr; end=float(w['end'])+left/sr
                    if a/sr<=(start+end)/2<b/sr and str(w['text']).strip():
                        selected.append({'text':str(w['text']).strip(),'timestamp':[max(0,start),min(duration,end)]})
        chunks.extend(selected); texts.append(' '.join(w['text'] for w in selected))
        emit(stage='Распознаём слова · Qwen',fraction=b/len(data),audio_done=b/sr,audio_total=duration)
    if not chunks or truncated: raise RuntimeError('Qwen вернул неполный результат')
    with open(out,'w',encoding='utf8') as f: json.dump({'text':'\n'.join(x for x in texts if x),'chunks':chunks,'language':language,'source':'Qwen3-ASR 1.7B 8-bit + MLX'},f,ensure_ascii=False)
if __name__=='__main__': align_main() if len(sys.argv)>1 and sys.argv[1]=='--align' else main()
