"""So hai bản chép lời độc lập và đánh dấu đúng vị trí cùng bị nghi ngờ."""
import hashlib,json
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import soundfile as sf
import soxr
from importlib.metadata import version
from ke_chuyen import edits,repeated_run_count,tokens
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps

def normal(s):
    if any(c.isdigit() for c in s):s=' '.join(normalize_to_chunks_v3_with_gaps(s,max_chars=180)[0])
    return s
def diff(reference,observed):
    src=tokens(reference);other=tokens(normal(observed));positions=set()
    for tag,a,b,c,d in SequenceMatcher(None,src,other,autojunk=False).get_opcodes():
        if tag=='insert':positions.add(2*a-1)
        elif tag!='equal':positions.update(2*i for i in range(a,b))
    return positions

class Checker:
    def __init__(self,primary,second,folder):
        from doc_dai import sha,key
        self.folder=folder;folder.mkdir(exist_ok=True)
        self.models={};self.names=[primary]+([second] if second and second!=primary else [])
        self.versions={}
        for n in self.names:
            root=Path(n)
            sig={p.name:sha(p) for p in sorted(root.glob('*')) if p.is_file()} if root.is_dir() else n
            self.versions[n]=key([1,sig,version('faster-whisper')])

    def transcribe(self,n,h,audio_path):
        from doc_dai import read,save,key
        dest=self.folder/(key([self.versions[n],h])+'.json')
        try:
            txt=read(dest)['text']
            if isinstance(txt,str):return txt
        except (ValueError,OSError,KeyError):pass
        from faster_whisper import WhisperModel
        if n not in self.models:self.models[n]=WhisperModel(n,device='cpu',compute_type='int8',cpu_threads=2)
        w,rate=sf.read(audio_path,dtype='float32')
        data=np.pad(soxr.resample(w,rate,16000),(3200,1920))
        segments,_=self.models[n].transcribe(data,language='vi',temperature=0,beam_size=3,condition_on_previous_text=False,
                                             word_timestamps=True,max_new_tokens=max(40,round(len(w)/rate*13)))
        text=' '.join(word.word.strip() for s in segments for word in s.words if word.start<.20+len(w)/rate and word.end>word.start)
        save(dest,dict(text=text));return text

    def assess(self,row,cache):
        words=tokens(row['text'])
        outputs=[self.transcribe(n,row['hash'],cache/(row['hash']+'.wav')) for n in self.names]
        errors=[edits(row['text'],normal(v)) for v in outputs]
        overlaps=set.intersection(*(diff(row['text'],v) for v in outputs))
        reps=min(repeated_run_count(row['text'],normal(v)) for v in outputs)
        safety=len(row['acoustic']);suspects=len(overlaps)
        return dict(heard=outputs,edits=errors,focus=[words[i//2] if i%2==0 else f'khe {(i+1)//2}' for i in sorted(overlaps)],
                    review=bool(safety or suspects or reps),rank=[safety,int(suspects+2*reps),sum(errors),-round(row['voice_cosine'] or 0,3)])
