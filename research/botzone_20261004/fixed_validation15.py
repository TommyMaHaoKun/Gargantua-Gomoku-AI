"""Same-protocol full fixed-smoke validation comparison; no optimizer, no gate."""
from arena_core import *
import sys,collections

def evaluate(checkpoint,output,data):
    import torch
    sys.path.insert(0,str(R/'source/python'))
    from load_model import load_model
    from metrics_pytorch import Metrics
    from data_processing_pytorch import read_npz_training_data
    assert torch.cuda.is_available()
    data=Path(data)
    with np.load(data) as z:n=len(z['globalTargetsNC'])
    sources=[(data,128)];rem=n%128
    if rem:
        tail=output.with_suffix('.tail.npz')
        with np.load(data) as z:np.savez_compressed(tail,**{k:z[k][-rem:] for k in z.files})
        sources.append((tail,rem))
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model,_,_=load_model(str(checkpoint),False,torch.device('cuda'),pos_len=20);model.eval();sums=collections.defaultdict(float);count=0
    with torch.no_grad():
        for path,batchsize in sources:
            metrics=Metrics(batchsize,1,model)
            for batch in read_npz_training_data([str(path)],batchsize,1,0,pos_len=20,device=torch.device('cuda'),randomize_symmetries=False,model_config=model.config):
                post=model.postprocess_output(model(batch['binaryInputNCHW'],batch['globalInputNC']))
                result=metrics.metrics_dict_batchwise(model,post,batch,is_training=False,soft_policy_weight_scale=1.,value_loss_scale=1.,td_value_loss_scales=[.4,.4,.4],main_loss_scale=1.,intermediate_loss_scale=None)
                for key,value in result.items():
                    if key.endswith('_sum'):
                        x=float(value.detach().cpu()) if torch.is_tensor(value) else float(value);assert math.isfinite(x);sums[key]+=x
                count+=batchsize
    assert count==n
    out={'complete':True,'rows':n,'checkpoint_sha':sha(checkpoint),'data_sha':sha(data),'metrics':{k[:-4]:v/n for k,v in sums.items()},'scope':'Fixed production heldout, all rows including tail, raw checkpoint FP32, fixed stored orientation, no SWA/no optimizer; deterioration monitor, not strength evidence'}
    write_json(output,out);return out
