"""Đối chiếu lại lời trên WAV hoàn chỉnh khi các câu đứng trong mạch kể."""
import argparse
from pathlib import Path
from filelock import FileLock
import soundfile as sf
import soxr
from faster_whisper import WhisperModel
from doc_dai import read,save,sha
from kiem_loi_dai import diff
from ke_chuyen import tokens

def verify(project,model_name):
    report=read(project/'bao-cao.json')
    if not report.get('checked'):raise ValueError('Hãy chạy bước kiểm từng đoạn trước.')
    wav=project/report['audio_file']
    if sha(wav)!=report['sha256']:raise ValueError('Bản WAV khác báo cáo hiện hành.')
    model=WhisperModel(model_name,device='cpu',compute_type='int8',cpu_threads=3)
    index=0;results=[];rows=report['passages']
    with sf.SoundFile(wav) as fd:
        while index<len(rows):
            first=index
            while index+1<len(rows) and rows[index+1]['end_s']-rows[first]['start_s']<26:
                index+=1
            group=rows[first:index+1];index+=1
            start=group[0]['start_sample'];last=group[-1];end=last['start_sample']+last['frames']
            fd.seek(start);w=soxr.resample(fd.read(end-start,dtype='float32'),fd.samplerate,16000)
            seg,_=model.transcribe(w,language='vi',beam_size=3,temperature=0,condition_on_previous_text=False)
            heard=' '.join(s.text.strip() for s in seg)
            mistakes=diff(' '.join(row['text'] for row in group),heard)
            offset=0
            for row in group:
                expected=tokens(row['text'])
                local=set.intersection(*(diff(row['text'],h) for h in row['heard']))
                within={i-2*offset for i in mistakes if 2*offset-1<=i<2*(offset+len(expected))}
                shared=local&within
                # Một đoạn rơi hẳn khỏi bản ghép vẫn được ưu tiên ngay cả khi từng tệp riêng khớp.
                large=sum(i%2==0 for i in within)>=max(4,len(expected)*.65)
                needed=bool(shared or row['acoustic'] or large)
                focus=[expected[i//2] if i%2==0 else f'khe {(i+1)//2}' for i in sorted(shared)]
                results.append(dict(number=row['number'],start_s=row['start_s'],end_s=row['end_s'],
                                    text=row['text'],focus=focus,review=needed,acoustic=row['acoustic'],large_gap=large))
                offset+=len(expected)
    result=dict(audio_file=wav.name,sha256=report['sha256'],model=model_name,
                review=[r['number'] for r in results if r['review']],passages=results)
    save(project/'nghe-lai.json',result)
    print('Đoạn ưu tiên nghe trong bản ghép:',result['review'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('thu_muc',type=Path);parser.add_argument('--asr',default='small')
    args=parser.parse_args()
    with FileLock(str(args.thu_muc/'dang-chay.lock'),timeout=0):verify(args.thu_muc,args.asr)
