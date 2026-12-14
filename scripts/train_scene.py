import argparse,json,os,random,zipfile
from pathlib import Path
from collections import Counter
os.environ.update(TF_CPP_MIN_LOG_LEVEL='3',TF_NUM_INTRAOP_THREADS='4',TF_NUM_INTEROP_THREADS='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
import cv2,numpy as np,tensorflow as tf
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
parser=argparse.ArgumentParser(description="Train a frame-level classifier using a frozen MobileNetV2 backbone.")
parser.add_argument("--realwaste",type=Path,required=True,help="UCI RealWaste ZIP")
parser.add_argument("--exclude",type=Path,required=True,help="JSON array of all held-out basenames; no held-out images are trained on")
parser.add_argument("--backbone",type=Path,default=Path("waste_model.h5"))
parser.add_argument("--output",type=Path,default=Path("scene-training"))
args=parser.parse_args()
root=args.output
root.mkdir(parents=True,exist_ok=True)
exclude=set(json.loads(args.exclude.read_text()))
if not exclude:
    raise ValueError("Provide a locked held-out split")
groups={'Cardboard':0,'Food Organics':0,'Glass':1,'Metal':1,'Miscellaneous Trash':2,'Paper':0,'Plastic':1,'Textile Trash':2,'Vegetation':0}
cat=list(groups); labels=np.array(list(groups.values()))
rng=random.Random(2816)
cv2.setNumThreads(1)
model=tf.keras.models.load_model(args.backbone,compile=False)
base=model.layers[0]
encoder=tf.keras.Sequential((base,tf.keras.layers.GlobalAveragePooling2D()))
@tf.function(input_signature=[tf.TensorSpec(shape=[None,224,224,3],dtype=tf.float32)],reduce_retracing=True)
def encode(x):return encoder(x,training=False)
def prepare(im):
 im=cv2.resize(im,(224,224),interpolation=cv2.INTER_LINEAR)
 return cv2.cvtColor(im,cv2.COLOR_BGR2RGB).astype(np.float32)/127.5-1.0
def feats(z,fs,bs=20):
 yy=[]
 for i in range(0,len(fs),bs):
    images=[cv2.imdecode(np.frombuffer(z.read(f),np.uint8),cv2.IMREAD_COLOR) for f in fs[i:i+bs]]
    yy.append(encode(np.stack([prepare(f) for f in images])).numpy())
 return np.concatenate(yy)
manifest={}
Xs=[];Ys=[];split=[]
with zipfile.ZipFile(args.realwaste) as z:
 files=[x for x in z.namelist() if x.lower().endswith('.jpg') and '__MACOSX' not in x]
 # Exclude the locked image IDs and near duplicates of prior evaluation inputs. Hashing uses low-res grayscale DCT,
 # not labels, predictions or metrics. No held-out image is passed through the trainable model here.
 def phash(raw):
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
    if im is None:return None
    a=cv2.dct(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32))[:8,:8].ravel()[1:]
    return int.from_bytes(np.packbits(a>np.median(a)).tobytes(),'big')
 quarantine=[phash(z.read(x)) for x in files if Path(x).name in exclude]
 quarantine=[x for x in quarantine if x is not None]
 for i,kind in enumerate(cat):
    chosen=sorted(p for p in files if Path(p).parent.name==kind and Path(p).name not in exclude)
    rng.shuffle(chosen)
    keep=[]
    for f in chosen:
      v=phash(z.read(f))
      if v is not None and not any((v^q).bit_count()<=3 for q in quarantine):keep.append(f)
      if len(keep)>=280:break
    assert len(keep)>=120,(kind,len(keep))
    vals,tr=keep[:45],keep[45:]
    manifest[kind]={'val':[Path(v).name for v in vals],'train':[Path(f).name for f in tr]}
    v=feats(z, vals+tr)
    Xs.append(v);Ys.extend([i]*len(keep));split.extend([0]*len(vals)+[1]*len(tr))
    print(kind,len(tr),len(vals),flush=True)
    np.savez_compressed(root/'scene_features_checkpoint.npz',features=np.concatenate(Xs),targets=Ys,split=split)
X=np.concatenate(Xs).astype(np.float64);Y=np.asarray(Ys);tr=np.asarray(split)==1
mu=X[tr].mean(0);std=np.maximum(X[tr].std(0),.12);Xs=np.clip((X-mu)/std,-8,8)
nx=Xs.shape[1];nc=len(cat)
xt=Xs[tr]; yt=Y[tr]; xv=Xs[~tr]; yv=Y[~tr]
w_i=1.0/np.bincount(yt)[yt];w_i/=w_i.sum()
gt=np.eye(nc)[yt]
best=None
for l2 in (.003,.01,.03):
 def f(u):
    ww=u[:-nc].reshape(nx,nc);bb=u[-nc:]; z=xt@ww+bb
    a=np.exp(z-logsumexp(z,axis=1,keepdims=True)); g=(a-gt)*w_i[:,None]
    return ((logsumexp(z,axis=1)-z[np.arange(len(yt)),yt])@w_i + .5*l2*(ww**2).sum(),np.r_[((xt.T@g)+l2*ww).ravel(),g.sum(0)])
 sol=minimize(f,np.zeros(nx*nc+nc),jac=True,method='L-BFGS-B',options={'maxiter':140,'ftol':1e-10})
 ww=sol.x[:-nc].reshape(nx,nc);bb=sol.x[-nc:]
 sm=softmax(xv@ww+bb,axis=1); mat=np.stack([sm[:,labels==g].sum(1) for g in range(3)],1)
 actual=labels[yv]
 cls=mat.argmax(1);conf=mat.max(1)
 for cut in (.48,.53,.58,.63,.68):
    pred=np.where(conf>=cut,cls,2)
    per=[float(np.mean(pred[actual==k]==k)) for k in range(3)]
    rec=float(np.mean(per))
    # Tie-break toward unknown recognition and higher abstention thresholds.
    score=(rec,float(per[2]),cut)
    if best is None or score>best[0]:best=(score,ww,bb,l2,cut,per,float(np.mean(yv==sm.argmax(1))))
score,ww,bb,l2,cut,per,matacc=best
np.savez_compressed(root/'scene-head.npz',mean=mu.astype('float32'),scale=std.astype('float32'),weights=ww.astype('float32'),bias=bb.astype('float32'),threshold=np.float32(cut),group=labels.astype('int8'),class_names=np.array(cat))
prov={'algorithm':'Frozen existing MobileNetV2 backbone + class-balanced multinomial logistic head','training_exclusions':sorted(exclude),'seed':2816,'dedupe':'64-bit grayscale DCT Hamming distance ≤3 from prior RealWaste evaluation inputs excluded','split':manifest,'validation':{'regularization':l2,'group_threshold':cut,'group_macro_recall':score[0],'recall_by_group':per,'material_accuracy':matacc},'trained':int(tr.sum()),'validated':int((~tr).sum())}
(root/'scene_manifest.json').write_text(json.dumps(prov,indent=2))
print(json.dumps({k:v for k,v in prov.items() if k not in ('split','training_exclusions')},indent=2),flush=True)
