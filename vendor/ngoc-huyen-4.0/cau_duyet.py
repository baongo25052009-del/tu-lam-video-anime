"""Khi đọc lại, dùng câu thoại đã duyệt ở đúng ranh giới câu và sắc thái."""
import json,re
import numpy as np
import soundfile as sf
from ke_chuyen import Passage
from nhip_doc import join_passages,_trim_edges,pause_cost
from thu_am import RATE,embedding

def repair(reader,part,seed,turn,root):
    entries=json.loads((root/'Cau-da-duyet.json').read_text(encoding='utf-8'))
    table={x['text'].casefold():x['file'] for x in entries if x['mood']==part.mood}
    sentences=re.split(r'(?<=[.!?…])\s+',part.text.strip())
    if not any(t.casefold() in table for t in sentences):
        return reader.render(part,seed,turn)
    groups=[]
    for sentence in sentences:
        name=table.get(sentence.casefold())
        if not name and groups and groups[-1][0] is None:
            groups[-1]=(None,groups[-1][1]+' '+sentence)
        else:groups.append((name,sentence))
    clips=[]
    for j,(name,sentence) in enumerate(groups):
        if name:
            wav,sr=sf.read(root/name,dtype='float32')
            if sr!=RATE or wav.ndim!=1 or not len(wav) or not np.isfinite(wav).all():
                raise ValueError('Câu thoại đã duyệt cần là WAV mono 48 kHz.')
        else:
            wav,_=reader.render(Passage(sentence,part.mood,part.pause),seed+19*j,turn)
        clips.append(wav)
    w,h,t=_trim_edges(join_passages(clips,RATE,[.26]*(len(clips)-1)),RATE)
    sim=float(embedding(reader.engine,w)@reader.center) if len(w)>=2.2*RATE else None
    flags=[]
    if sim is not None and sim<reader.floor:flags.append('am_sac')
    if pause_cost(w,RATE,part.text)>.50:flags.append('ngat_dai')
    if len(part.text.split())>=6 and not 2.1<=len(part.text.split())*RATE/len(w)<=7.4:flags.append('toc_do')
    return w,dict(frames=len(w),head=int(h),tail=int(t),voice_cosine=sim,voice_floor=reader.floor,acoustic=flags,
                  approved=[n for n,_ in groups if n])
