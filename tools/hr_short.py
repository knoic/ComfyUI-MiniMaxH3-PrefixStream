"""Seven-step HR regression, local ComfyUI. Limit each invocation to one child."""
import ast, json, shutil, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file
import hr_minute as h

bins=h.root.parent
bank=Path('output')
source=Path('pipeline/anchor_sink.py').read_text(encoding='utf8')
J=np.array(ast.literal_eval(source.split('_H3_LATENT_RGB_FACTORS = torch.tensor(')[1].split(', dtype=torch.float32')[0]))
U=np.linalg.qr(J)[0]
P=U@U.T
area=np.s_[...,10:22,15:24]

def tail(v):
    return v[0,:,-12:-2].transpose(1,2,3,0).astype(float)

def split(x):
    rgb=x@P
    grad=np.sqrt(sum((q*q).sum(-1) for q in np.gradient(rgb,axis=(1,2))))
    return x-rgb,grad

def predictions(folder,v):
    import torch
    s=torch.load(folder/'sigmas.pt',map_location='cpu',weights_only=True).numpy()
    assert len(s)==8 and abs(s[5]-.7064)<.001
    states=[tail(torch.load(folder/f'x_step{i:03d}.pt',weights_only=True,map_location='cpu')['video']
                 .flatten()[:v.size].reshape(v.shape).float().numpy()) for i in range(7)]+[tail(v)]
    return [a+(b-a)*s[i]/(s[i]-s[i+1]) for i,(a,b) in enumerate(zip(states,states[1:]))]

def norms(x):
    return np.linalg.norm(x,axis=-1)

def setup(first):
    global edges,limits
    z,g=split(tail(load_file(str(first/'latent.safetensors'))['video']))
    edges=np.quantile(g,np.arange(1,8)/8)
    b=np.digitize(g,edges)
    limits=np.array([np.quantile(norms(z)[b==k],.9) for k in range(8)])

def stat(x):
    z,g=split(x)
    b=np.digitize(g,edges)
    f=(norms(z)/limits[b])[area][b[area]<4]
    return np.round([100*np.mean(f>1),np.median(f),np.sqrt(np.mean(z.mean(0)[10:22,15:24]**2))],4)

def history(parent):
    src=h.root/parent
    dest=bins/(h.project+'_history')/parent
    dest.mkdir(parents=True,exist_ok=True)
    t=load_file(str(src/'latent.safetensors'))
    v=t['video']
    x=tail(v)
    z,g=split(x)
    if mode=='Static':
        b=np.digitize(g,edges)
        excess=np.maximum(0,1-limits[b]/np.maximum(norms(z),1e-8))
        weight=np.mean((b<4)*np.minimum(excess,.25),axis=0)*.75
        delta=-weight[...,None]*z.mean(0)
    else:
        predictions0=predictions(bank/('HR_Snap7' if n==1 else h.project)/str(n),v)
        for j,y in enumerate(predictions0):print('prediction',j+1,stat(y))
        delta=.5*(split(predictions0[5])[0]-z)
    y=x+delta
    change=norms(y-x)
    print('input',stat(x),'edited',stat(y),'relative',np.linalg.norm(y-x)/np.linalg.norm(x),flush=True)
    assert np.isfinite(change).all() and np.max(abs((y-x)@J))<1e-5
    w=v.copy()
    w[0,:,-12:-2]=y.transpose(3,0,1,2)
    t['video']=w
    save_file(t,str(dest/'latent.safetensors'))
    for name in ['meta.json','tail_frame.png','first_frame.png']:
        shutil.copyfile(src/name,dest/name)
    return str(dest.resolve())

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('Static','Mid','Base')
    h.project='HR_'+mode+'7'
    h.root=bins/h.project
    original=bins/'HR_Snap7'
    first=next(original.glob('*_Shot1'))
    setup(first)
    if not h.root.exists():
        index=json.loads((original/'.bin_index.json').read_text(encoding='utf8'))
        assert index['total_clips']==1
        index['project_name']=index['clips'][0]['project_name']=h.project
        dest=h.root/first.name
        shutil.copytree(first,dest)
        (dest/'meta.json').write_text(json.dumps(index['clips'][0]),encoding='utf8')
        (h.root/'.bin_index.json').write_text(json.dumps(index),encoding='utf8')
    clips=sorted(h.root.glob('*/meta.json'))
    n=len(clips)
    assert 1<=n<4
    h.history=history
    g=h.make(n,clips[-1].parent.name,control=mode=='Base')
    g['510']=dict(class_type='H3TrajectoryBank',inputs=dict(sampler=['75',0],every_n=1,dump_dir=str((bank/h.project/str(n+1)).resolve())))
    g['79']['inputs']['sampler']=['510',0]
    h.run(g)
    latest=next(h.root.glob(f'*_Shot{n+1}'))
    print(latest,stat(tail(load_file(str(latest/'latent.safetensors'))['video'])))
