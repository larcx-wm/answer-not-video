"""Lists the RoboArena files and session notes (tree.json, metas.json) for real_get.py.   real_index.py <folder outside git>
The notes hold the names and e-mail addresses of the people who judged the attempts. Never put them in git."""
import json,sys,time,re,urllib.request,urllib.error,concurrent.futures as cf,os
out=sys.argv[1]
R='RoboArena/DataDump_07-17-2026'
def get(u):
    for a in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'python-urllib'}),timeout=40) as r: return r.read(),r.headers
        except urllib.error.HTTPError as e:
            if e.code==429: time.sleep(60)
            else: raise
        except Exception: time.sleep(3)
    raise RuntimeError(u)
u=f'https://huggingface.co/api/datasets/{R}/tree/main?recursive=true&limit=1000'
tree=[]
while u:
    b,h=get(u); tree+=json.loads(b)
    m=re.search(r'<([^>]+)>; rel="next"',h.get('link') or ''); u=m.group(1) if m else None
json.dump(tree,open(out+'/tree.json','w'))
metas=[x['path'] for x in tree if x['path'].endswith('metadata.yaml') and x['path'].startswith('evaluation_sessions/')]
def one(p):
    b,_=get(f'https://huggingface.co/datasets/{R}/resolve/main/{p}'); return p.split('/')[1],b.decode()
res={}
with cf.ThreadPoolExecutor(8) as ex:
    futs=[ex.submit(one,p) for p in metas]
    for f in cf.as_completed(futs):
        try: k,v=f.result(); res[k]=v
        except Exception as e: print('err',e)
json.dump(res,open(out+'/metas.json','w'))
print(len(metas),len(res))
