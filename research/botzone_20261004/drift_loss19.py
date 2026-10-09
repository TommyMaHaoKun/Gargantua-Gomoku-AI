"""Full historical 19x19 loss probe in cloud CUDA, including the final partial batch."""
from arena_core import *
import sys,collections

def evaluate(checkpoint,output):
    import torch
    assert torch.cuda.is_available(),'This diagnostic runs on the cloud GPU'
    sys.path.insert(0,str(R/'source/python'))
    from load_model import load_model
    from metrics_pytorch import Metrics
    from data_processing_pytorch import read_npz_training_data
    W=R/'reference19';manifest=json.loads((W/'assets.json').read_text());datafile=W/'gen29_audited.npz'
    assert sha(datafile)==manifest['files']['gen29_audited.npz']['sha']
    model_sha=sha(checkpoint)
    if output.exists():
        result=json.loads(output.read_text());assert result['checkpoint_sha']==model_sha and result['data_sha']==sha(datafile);return result
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model,_,_=load_model(str(checkpoint),False,torch.device('cuda'),pos_len=20);model.eval()
    n=manifest['rows'];remainder=n%128
    sources=[(datafile,128)]
    if remainder:
        tail=W/'tail.npz'
        with np.load(datafile) as z:np.savez_compressed(tail,**{k:z[k][-remainder:] for k in z.files})
        sources.append((tail,remainder))
    sums=collections.defaultdict(float);weights=collections.defaultdict(int);count=0
    with torch.no_grad():
        for path,batchsize in sources:
            metrics_obj=Metrics(batchsize,1,model)
            for batch in read_npz_training_data([str(path)],batchsize,1,0,pos_len=20,device=torch.device('cuda'),randomize_symmetries=False,model_config=model.config):
                post=model.postprocess_output(model(batch['binaryInputNCHW'],batch['globalInputNC']))
                metrics=metrics_obj.metrics_dict_batchwise(model,post,batch,is_training=False,soft_policy_weight_scale=1.,value_loss_scale=1.,td_value_loss_scales=[.4,.4,.4],main_loss_scale=1.,intermediate_loss_scale=None)
                for name,value in metrics.items():
                    if name.endswith('_sum'):
                        x=float(value.detach().cpu()) if torch.is_tensor(value) else float(value)
                        assert math.isfinite(x),(name,x);sums[name]+=x;weights[name]+=batchsize
                count+=batchsize
    assert count==n==23825 and all(p.grad is None for p in model.parameters())
    result={'complete':True,'training':False,'rows':count,'tail_rows_included':remainder,'checkpoint_sha':model_sha,'data_sha':sha(datafile),'metrics':{k[:-4]:sums[k]/weights[k] for k in sums},'scope':'Historical Gen29 selfplay loss probe, not new heldout validation. Native metrics, all23825rows, FP32, fixed stored orientation/no D4 randomness, no SWA, no optimizer; comparable only within this exact protocol.'}
    write_json(output,result);return result

if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1]),Path(sys.argv[2]))),flush=True)
