import json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
from sklearn.ensemble import ExtraTreesRegressor
from scipy.interpolate import RBFInterpolator
from crs_v05.spatial50 import operators,fill,spatial_predict
from crs_v05.localtransfer import predict
out=Path('results/seca50')
def load(name,key):
    f=Path(matplotlib.get_data_path())/'sample_data'/(name+'.npz')
    print(name,hashlib.sha256(f.read_bytes()).hexdigest())
    return np.load(f)[key].astype(float)
def regions(a,k):
    h,w=np.array(a.shape)//k
    B=a[:h*k,:w*k].reshape(h,k,w,k).transpose(0,2,1,3)
    return [B[i][:,j].reshape(-1,k,k) for i in np.array_split(np.arange(h),2) for j in np.array_split(np.arange(w),2)]
def run():
    from sklearn.datasets import load_sample_images
    maps=[image.astype(float).mean(2)/255 for image in load_sample_images().images]
    rows=[]
    for k in (6,8):
        mask,H,I=operators(k)
        R=RBFInterpolator(np.argwhere(~mask),np.eye(H.shape[0]),kernel='thin_plate_spline')(np.argwhere(mask)).T
        C=RBFInterpolator(np.argwhere(~mask),np.eye(H.shape[0]),kernel="cubic")(np.argwhere(mask)).T
        for i,a in enumerate(maps):
            groups=regions(a,k)
            for j,g in enumerate(groups):
                rng=np.random.default_rng((5099 if k in (6,8) else 5083)+j)
                B=g[rng.permutation(len(g))[:416]]
                X,Y=B[:16,~mask],B[:16,mask]
                V,Z=B[16:,~mask],B[16:,mask]
                for cross in (False,True):
                    src=regions(maps[1-i],k) if cross else groups[:j]+groups[j+1:]
                    b=np.concatenate(src)
                    b=b[rng.choice(len(b),min(128,len(b)),replace=False)]
                    S,A=b[:,~mask],b[:,mask]
                    p,w,Q=fill(S,A,X,Y,V,k)
                    final,w,Q2=spatial_predict(S,A,X,Y,V,k)
                    full=np.vstack((S,X))
                    labels=np.vstack((A,Y))
                    tree=ExtraTreesRegressor(n_estimators=128,random_state=5011).fit(full,labels.ravel() if labels.shape[1]==1 else labels).predict(V).reshape(Z.shape)
                    old=predict(S,A,X,Y,V,5011)
                    preds=dict(idw=V@I,thin=V@R,biharmonic=V@H,trees=tree,dev49=old,linear=Q[:,:,1],local=Q[:,:,2],adaptive=p,cubic=V@C,target=Q2[:,:,4],final=final)
                    errors={key:float(np.sqrt(np.mean((v-Z)**2))) for key,v in preds.items()}
                    rows.append(dict(map=i,quadrant=j,k=k,cross=cross,train=len(X),source=len(S),test=len(Z),weights=w.tolist(),rmse=errors))
                    (out/'photos.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':run()
