"""Repeat selected shots with the identical real parent and no refresh."""
import sys,json
import hr_talk50 as t

h=t.h
for arg in sys.argv[1:]:
    n=int(arg)
    p=next(h.root.glob(f'*_Shot{n}/meta.json'))
    meta=json.loads(p.read_text(encoding='utf8'))
    g=h.make(n-1,meta['parent_clip_id'],control=True)
    g['92']['inputs']['value']=meta['prompt']
    g['105']['inputs']['filename_prefix']=h.project+f'/control{n:02d}'
    del g['376']
    assert g['366']['inputs']['anchor_sink_mode'].startswith('Off')
    h.run(g)
