
from IPython.display import display

import matplotlib
matplotlib.use('Agg')
from tqdm import tqdm

print('\n===== EXECUTING CELL 1 =====', flush=True)

import os, math, copy, random, time, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from skimage.metrics import structural_similarity
import matplotlib.pyplot as plt
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ROOT = Path('RESIDE-6K') # EDIT on each machine
OUT = Path('phase_results'); OUT.mkdir(exist_ok=True)
SIZE=256
SEED=42
print(DEVICE, torch.__version__)
def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_image(p):
    with Image.open(p) as im: return torch.from_numpy(np.array(im.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255).permute(2,0,1)
def metrics(y,g):
    y=y.detach().float().cpu().clamp(0,1); g=g.detach().float().cpu()
    mse=(y-g).square().mean().item()
    return {'psnr':-10*np.log10(max(mse,1e-12)), 'ssim':structural_similarity(g.permute(1,2,0).numpy(),y.permute(1,2,0).numpy(),data_range=1.,channel_axis=2)}
class Pairs(Dataset):
    def __init__(self,df): self.df=df.reset_index(drop=True)
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; return read_image(ROOT/r.hazy),read_image(ROOT/r.clear)
def manifest():
    f=OUT/'manifest.csv'; assert f.exists(), 'Run Phase 0 pairing first or obtain approved manifest from Person 1'
    return pd.read_csv(f,dtype={'scene':str})
def sync():
    if DEVICE.type=='cuda': torch.cuda.synchronize()


print('===== CELL 1 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 2 =====', flush=True)

class RepVGGBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.in_channels, self.out_channels, self.stride = in_channels, out_channels, stride
        self.is_deployed = False 
        self.branch_3x3 = nn.Conv2d(in_channels, out_channels, 3, padding=1, stride=stride)
        self.branch_1x1 = nn.Conv2d(in_channels, out_channels, 1, stride=stride)
        self.identity = nn.Identity() if in_channels == out_channels and stride == 1 else None
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.is_deployed: return self.act(self.branch_reparam(x))
        out = self.branch_3x3(x) + self.branch_1x1(x)
        if self.identity: out += self.identity(x)
        return self.act(out)

    def switch_to_deploy(self):
        if self.is_deployed: return
        # Reparameterization math: Fusion of 3x3, 1x1, and Identity into one 3x3
        k3, b3 = self.branch_3x3.weight.data, self.branch_3x3.bias.data
        k1, b1 = self.branch_1x1.weight.data, self.branch_1x1.bias.data
        k1_padded = F.pad(k1, (1, 1, 1, 1))
        kid = torch.zeros_like(k3)
        if self.identity:
            for i in range(self.in_channels): kid[i, i, 1, 1] = 1.0
        self.branch_reparam = nn.Conv2d(self.in_channels, self.out_channels, 3, stride=self.stride, padding=1)
        self.branch_reparam.weight.data = k3 + k1_padded + kid
        self.branch_reparam.bias.data = b3 + b1
        self.is_deployed = True

class SpectralGatingBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), 
            nn.Conv2d(dim, dim//8, 1), 
            nn.ReLU(), 
            nn.Conv2d(dim//8, dim, 1), 
            nn.Sigmoid()
        )
        self.spatial = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        x_fft = torch.fft.rfft2(x, norm='backward')
        mag, pha = torch.abs(x_fft), torch.angle(x_fft)
        mag_filtered = mag * self.gate(mag)
        x_fft_filtered = torch.fft.irfft2(torch.polar(mag_filtered, pha), s=x.shape[-2:], norm='backward')
        return self.spatial(x) + x_fft_filtered

class SpectralRepCL(nn.Module):
    def __init__(self, use_spectral=True):
        super().__init__()
        self.enc1 = RepVGGBlock(3, 32)
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), RepVGGBlock(32, 64))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), RepVGGBlock(64, 128))
        self.bottleneck = SpectralGatingBlock(128) if use_spectral else nn.Conv2d(128, 128, 3, padding=1)
        self.up3 = nn.Sequential(nn.Conv2d(128, 256, 1), nn.PixelShuffle(2), RepVGGBlock(64, 64))
        self.up2 = nn.Sequential(nn.Conv2d(128, 128, 1), nn.PixelShuffle(2), RepVGGBlock(32, 32))
        self.final = nn.Sequential(RepVGGBlock(64, 32), nn.Conv2d(32, 3, 3, padding=1), nn.Tanh())

    def forward(self, x):
        x1 = self.enc1(x); x2 = self.enc2(x1); x3 = self.enc3(x2)
        x_neck = self.bottleneck(x3)
        d3 = self.up3(x_neck)
        d2 = self.up2(torch.cat([d3, x2], dim=1))
        return self.final(torch.cat([d2, x1], dim=1))

    def deploy(self):
        for m in self.modules():
            if hasattr(m, 'switch_to_deploy'): m.switch_to_deploy()
# [P1] THE ARCHITECTURE CHANGE: FFT-free spectral gate (exact, same weights, exportable to ONNX/TensorRT)
class SpectralGatingBlockDFT(nn.Module):
    """|X|*g*e^{j*phase} == g*X, so the gate scales Re and Im equally; rfft2/irfft2 become fixed matmuls.
    Parameter names are identical to SpectralGatingBlock -> your checkpoint loads with strict=True."""
    def __init__(self, dim, H, W):
        super().__init__()
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim // 8, 1), nn.ReLU(),
                                  nn.Conv2d(dim // 8, dim, 1), nn.Sigmoid())
        self.spatial = nn.Conv2d(dim, dim, 3, padding=1)
        self.H, self.W, self.record = H, W, False
        h = torch.arange(H, dtype=torch.float64); a_h = h[:, None] * h[None, :] * 2 * math.pi / H
        k = torch.arange(W // 2 + 1, dtype=torch.float64); n = torch.arange(W, dtype=torch.float64)
        a_w = k[:, None] * n[None, :] * 2 * math.pi / W                 # (W/2+1, W)
        wk = torch.full((W // 2 + 1,), 2.0, dtype=torch.float64); wk[0] = 1.0; wk[-1] = 1.0
        for name, t in dict(Ch=a_h.cos(), Sh=a_h.sin(), Cw=a_w.cos(), Sw=a_w.sin(), wk=wk).items():
            self.register_buffer(name, t.float(), persistent=False)
        self.register_buffer("max_mag", torch.zeros(()), persistent=False)

    def forward(self, x):
        re = x @ self.Cw.t(); im = -(x @ self.Sw.t())                     # rfft along W
        re, im = self.Ch @ re + self.Sh @ im, self.Ch @ im - self.Sh @ re   # fft along H
        mag = torch.sqrt(re * re + im * im)
        if self.record: self.max_mag = torch.maximum(self.max_mag, mag.max().float())
        g = self.gate(mag)                                                 # (B,C,1,1) - same as original
        re, im = re * g, im * g
        re, im = (self.Ch @ re - self.Sh @ im) / self.H, (self.Ch @ im + self.Sh @ re) / self.H   # ifft along H
        y = ((re * self.wk) @ self.Cw - (im * self.wk) @ self.Sw) / self.W   # irfft along W
        return self.spatial(x) + y


class InverseFree(SpectralGatingBlock):
    def forward(self,x):
        z=torch.fft.rfft2(x.float()); g=self.gate(z.abs()); return self.spatial(x)+g*x
class NormalizedEquivalent(SpectralGatingBlock):
    def forward(self,x):
        z=torch.fft.rfft2(x.float(),norm='ortho'); g=self.gate(z.abs()*math.sqrt(x.shape[-2]*x.shape[-1])); return self.spatial(x)+g*x

def load_original(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    sd=ck.get('model_state_dict',ck.get('state_dict',ck))
    m=SpectralRepCL(); m.load_state_dict(sd,strict=True); return m.to(DEVICE).eval()
def swap(m,block):
    q=copy.deepcopy(m); q.bottleneck=block.to(DEVICE); q.bottleneck.load_state_dict(m.bottleneck.state_dict(),strict=True); return q.eval()
def fuse(m):
    q=copy.deepcopy(m).eval(); q.deploy()
    for block in q.modules():
        if isinstance(block,RepVGGBlock):
            del block.branch_3x3,block.branch_1x1,block.identity
    return q.to(DEVICE)
@torch.no_grad()
def evaluate(m,df):
    rows=[]; m.eval()
    for i,(x,y) in enumerate(DataLoader(Pairs(df),batch_size=1)):
        z=m(x.to(DEVICE)); assert torch.isfinite(z).all(), 'Nonfinite output'
        rows.append({'hazy':df.iloc[i].hazy,**metrics(z[0],y[0])})
    return pd.DataFrame(rows)


print('===== CELL 2 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 3 =====', flush=True)

class BandGate(nn.Module):
    def __init__(self,dim=128,bands=3,norm='ortho',phase=False):
        super().__init__(); self.bands=bands; self.norm=norm; self.phase=phase
        self.spatial=nn.Conv2d(dim,dim,3,padding=1)
        self.gate=nn.Sequential(nn.Conv2d(dim*bands,dim//8,1),nn.ReLU(),nn.Conv2d(dim//8,dim*bands*(2 if phase else 1),1))
        nn.init.zeros_(self.gate[-1].weight); nn.init.zeros_(self.gate[-1].bias)
    def forward(self,x):
        h,w=x.shape[-2:]; z=torch.fft.rfft2(x.float(),norm=self.norm)
        fy=torch.fft.fftfreq(h,device=x.device)[:,None]; fx=torch.fft.rfftfreq(w,device=x.device)[None,:]; r=(fy.square()+fx.square()).sqrt()
        edges=torch.linspace(0,math.sqrt(.5)+1e-5,self.bands+1,device=x.device)
        masks=torch.stack([(r>=edges[i])&(r<edges[i+1]) for i in range(self.bands)]).float()
        desc=torch.einsum('bchw,khw->bck',z.abs().log1p(),masks)/masks.sum((1,2)).clamp_min(1)
        g=self.gate(desc.flatten(1)[:,:,None,None]).reshape(x.shape[0],-1,self.bands)
        amp,ph=(g.chunk(2,dim=1) if self.phase else (g,None)); gain=torch.einsum('bck,khw->bchw',1+.9*amp.tanh(),masks)
        z=z*gain
        if ph is not None:
            # Odd phase correction preserves conjugate symmetry; zero Nyquist axes.
            sign=torch.sign(fy).expand_as(r).clone(); sign[0]=0
            if h%2==0: sign[h//2]=0
            angle=torch.einsum('bck,khw->bchw',.25*ph.tanh(),masks)*sign
            z=z*torch.polar(torch.ones_like(angle),angle)
        return self.spatial(x)+torch.fft.irfft2(z,s=(h,w),norm=self.norm).to(x.dtype)
def factory(kind):
    m=SpectralRepCL()
    if kind=='spatial': m.bottleneck=nn.Conv2d(128,128,3,padding=1)
    elif kind=='inverse_free': m.bottleneck=InverseFree(128)
    elif kind=='band3': m.bottleneck=BandGate(bands=3,norm='backward')
    elif kind=='band8': m.bottleneck=BandGate(bands=8,norm='backward')
    elif kind=='stable3': m.bottleneck=BandGate(bands=3,norm='ortho')
    elif kind=='phase3': m.bottleneck=BandGate(bands=3,norm='ortho',phase=True)
    return m
for k in ['original','inverse_free','spatial','band3','band8','stable3','phase3']:
    m=factory(k); x=torch.rand(1,3,32,32); y=m(x); y.mean().backward(); assert y.shape==x.shape and torch.isfinite(y).all(); assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None); print(k,sum(p.numel() for p in m.parameters()))


print('===== CELL 3 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 4 =====', flush=True)

from torchvision import models
class InnovationLoss(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.vgg = nn.Sequential(*list(vgg.children())[:20]).to(device).eval()
        for p in self.vgg.parameters(): p.requires_grad = False
        self.l1 = nn.L1Loss()

    def forward(self, res, clear, hazy):
        # 1. Perceptual/Contrastive (Standard but necessary)
        f_res, f_clr, f_hzy = self.vgg(res), self.vgg(clear), self.vgg(hazy)
        l_con = torch.mean((f_res - f_clr)**2) / (torch.mean((f_res - f_hzy)**2) + 1e-7)

        # 2. NOVEL: Frequency Reconstruction Loss (FFT Loss)
        # This forces the model to fix the "blurriness" in the frequency domain
        res_fft = torch.fft.rfft2(res)
        clr_fft = torch.fft.rfft2(clear)
        l_freq = self.l1(torch.abs(res_fft), torch.abs(clr_fft))

        # 3. NOVEL: Sobel Edge Loss
        # Ensures surveillance-critical details (license plates, faces) are sharp
        l_edge = self.gradient_loss(res, clear)

        return self.l1(res, clear) + (0.1 * l_con) + (0.05 * l_freq) + (0.05 * l_edge)

    def gradient_loss(self, pred, gt):
        def grad(x):
            h_grad = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
            w_grad = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
            return h_grad, w_grad
        ph, pw = grad(pred)
        gh, gw = grad(gt)
        return F.mse_loss(ph, gh.detach()) + F.mse_loss(pw, gw.detach())
# [Yuvika] added accum (gradient accumulation), amp (mixed precision with the bottleneck kept in FP32), max_batches (benchmark),
# and logging of GPU name / peak VRAM / seconds per epoch. Defaults (accum=1, amp=False) reproduce the original function exactly.
def fp32_bottleneck(m):
    f=m.bottleneck.forward
    def g(x):
        with torch.autocast(DEVICE.type,enabled=False): return f(x.float())
    m.bottleneck.forward=g; return m
def train_variant(name, factory, epochs=5, batch=4, seed=42, loss_kind='l1', accum=1, amp=False, max_batches=None, out_root=None):
    seed_all(seed); df=manifest(); tr=df[df.split=='train']; va=df[df.split=='val']; assert len(tr) and len(va)
    m=factory().to(DEVICE)
    if amp: fp32_bottleneck(m)
    scaler=torch.amp.GradScaler(DEVICE.type,enabled=amp); opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=1e-2)
    criterion=nn.L1Loss() if loss_kind=='l1' else InnovationLoss(str(DEVICE))
    folder=(out_root or OUT)/f'{name}_seed{seed}_{epochs}ep_{loss_kind}'; folder.mkdir(parents=True,exist_ok=False)
    config=dict(name=name,epochs=epochs,batch=batch,seed=seed,loss=loss_kind,lr=1e-4,manifest_sha=digest(OUT/'manifest.csv'),torch=torch.__version__,device=str(DEVICE),size=SIZE,accum=accum,effective_batch=batch*accum,amp=amp,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',person=PERSON,params=sum(p.numel() for p in m.parameters()))
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    hist=[]; best=-float('inf'); start=time.time()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    for ep in range(epochs):
        m.train(); losses=[]; opt.zero_grad(set_to_none=True); t_ep=time.time()
        for bi,(x,y) in enumerate(DataLoader(Pairs(tr),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed+ep))):
            if max_batches and bi>=max_batches: break
            x,y=x.to(DEVICE),y.to(DEVICE)
            with torch.autocast(DEVICE.type,enabled=amp):
                z=m(x); l=criterion(z.float(),y) if loss_kind=='l1' else criterion(z.float(),y,x)
            assert torch.isfinite(l), 'Nonfinite loss'; scaler.scale(l/accum).backward(); losses.append(l.item())
            if (bi+1)%accum==0: scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if max_batches: sync(); return dict(sec_per_batch=(time.time()-t_ep)/max_batches,peak_vram_mb=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else 0,folder=str(folder))
        v=evaluate(m,va); row=dict(epoch=ep+1,loss=np.mean(losses),psnr=v.psnr.mean(),ssim=v.ssim.mean(),seconds=time.time()-start,train_seconds=time.time()-t_ep,
                 peak_vram_mb=torch.cuda.max_memory_allocated()/2**20 if torch.cuda.is_available() else 0); hist.append(row); print(row)
        pd.DataFrame(hist).to_csv(folder/'history.csv',index=False)
        state=dict(model_state_dict=m.state_dict(),optimizer=opt.state_dict(),epoch=ep+1)
        torch.save(state,folder/'last.pt')
        if row['psnr']>best:
            best=row['psnr']; torch.save(state,folder/'best.pt'); v.to_csv(folder/'best_validation.csv',index=False)
    return folder


print('===== CELL 4 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 5 =====', flush=True)

# ===== SETTINGS =====
PERSON='Advi'
SEEDS=[42,43,44]
MANIFEST_SHA='cc8c99a331737b07cff560e8e1e08597ee63d8984aedb80c75a78a313488f113'
print('dataset',ROOT,'| results',OUT.resolve())
assert digest(OUT/'manifest.csv')==MANIFEST_SHA, 'manifest differs from the frozen one'
_m=manifest(); assert (ROOT/_m.hazy.iloc[0]).exists() and (ROOT/_m.clear.iloc[0]).exists(), 'dataset not found: edit ROOT in the first code cell'
def finished(name,seed,epochs=5):
    f=OUT/f'{name}_seed{seed}_{epochs}ep_l1'
    try: return len(pd.read_csv(f/'history.csv'))==epochs and json.loads((f/'config.json').read_text())['effective_batch']==4 and (f/'best.pt').exists()
    except Exception: return False
def train_list(configs,epochs):
    todo=[(s,n,f) for s in SEEDS for n,f in configs if not finished(n,s,epochs)]
    print(len(configs)*len(SEEDS)-len(todo),'runs already finished,',len(todo),'to train')
    for i,(s,n,f) in enumerate(todo):
        d=OUT/f'{n}_seed{s}_{epochs}ep_l1'
        if d.exists(): d.rename(d.with_name(d.name+f'_incomplete_{int(time.time())}')); print('moved an unfinished run aside:',d.name)
        print(f'==== {i+1}/{len(todo)}: {n} seed {s}'); train_variant(n,f,epochs=epochs,batch=4,accum=1,amp=False,seed=s,loss_kind='l1')


print('===== CELL 5 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 6 =====', flush=True)

# [shared] Phase 2b-4 model code. IDENTICAL in Advi's and Yuvika's notebooks (built by scripts/build_phase2b_4_notebooks.py).
# ---- Phase 2b: compensated, FP16-safe band gates -------------------------------------------------------------------------
# The old stable3 (C06) fed its gate log1p(|X_ortho|) = log1p(|X| / sqrt(HW)): 64x too small at 64x64, which cost ~1.08 dB vs band3.
# Fix: log1p(sqrt(HW)*|X_ortho|) computed as log(sqrt(HW)) + log(|X_ortho| + 1/sqrt(HW)) (exact identity, never forms the big number),
# with |X| from the scaled magnitude. With the same weights this equals band3 (C04) exactly, but stays finite in FP16.
def safe_mag(re,im):
    # (re/a)^2+(im/a)^2 lies in [1,2] whenever a>0, so the clamp changes nothing there; it keeps sqrt away from 0 (infinite
    # gradient) when a channel is all zeros, which otherwise turns the training loss into NaN.
    a=torch.maximum(re.abs(),im.abs()); s=a.clamp_min(torch.finfo(a.dtype).tiny)
    return a*((re/s).square()+(im/s).square()).clamp_min(1).sqrt()
def comp_log(m,s):
    """log1p(s*m) without forming s*m."""
    return torch.log(m+1/s)+math.log(s)
class CompBandGate(BandGate):
    """Band gate on an orthonormal FFT with a compensated gate input.
    desc='band'   : one log-magnitude statistic per band and channel (C06c / C07c)
    desc='global' : one Fourier statistic per channel, copied to every band (D03 control)
    desc='spatial': one spatial statistic per channel, same functional form, copied to every band (D01 control)
    tie=True      : one shared gain per channel instead of one per band (D02 control)
    phase_off=True: phase gate built (same parameters, same initial weights) but its rotation is not applied (D06 control)"""
    def __init__(self,dim=128,bands=3,phase=False,phase_off=False,desc='band',tie=False):
        super().__init__(dim,bands,norm='ortho',phase=phase); self.phase_off,self.desc,self.tie=phase_off,desc,tie
    def spectral(self,x):
        h,w=x.shape[-2:]; s=math.sqrt(h*w); z=torch.fft.rfft2(x.float(),norm='ortho')
        fy=torch.fft.fftfreq(h,device=x.device)[:,None]; fx=torch.fft.rfftfreq(w,device=x.device)[None,:]; r=(fy.square()+fx.square()).sqrt()
        edges=torch.linspace(0,math.sqrt(.5)+1e-5,self.bands+1,device=x.device)
        masks=torch.stack([(r>=edges[i])&(r<edges[i+1]) for i in range(self.bands)]).float()
        if self.desc=='band':
            desc=torch.einsum('bchw,khw->bck',comp_log(safe_mag(z.real,z.imag),s),masks)/masks.sum((1,2)).clamp_min(1)
        elif self.desc=='global':
            desc=comp_log(safe_mag(z.real,z.imag),s).mean((-2,-1))[...,None].expand(-1,-1,self.bands)
        elif self.desc=='spatial':
            desc=comp_log(x.float().abs(),s).mean((-2,-1))[...,None].expand(-1,-1,self.bands)
        else: raise ValueError(self.desc)
        g=self.gate(desc.flatten(1)[:,:,None,None]).reshape(x.shape[0],-1,self.bands)
        amp,ph=(g.chunk(2,dim=1) if self.phase else (g,None))
        if self.phase_off: ph=None
        if self.tie: amp=amp.mean(-1,keepdim=True).expand_as(amp)
        z=z*torch.einsum('bck,khw->bchw',1+.9*amp.tanh(),masks)
        if ph is not None:
            sign=torch.sign(fy).expand_as(r).clone(); sign[0]=0
            if h%2==0: sign[h//2]=0
            angle=torch.einsum('bck,khw->bchw',.25*ph.tanh(),masks)*sign
            z=z*torch.polar(torch.ones_like(angle),angle)
        return torch.fft.irfft2(z,s=(h,w),norm='ortho').to(x.dtype)
    def forward(self,x): return self.spatial(x)+self.spectral(x)
def factory2b(kind):
    """Phase 2b designs. Unknown names fall back to the original factory (original, inverse_free, spatial, band3, band8, stable3, phase3)."""
    spec=dict(stable3c=dict(bands=3), phase3c=dict(bands=3,phase=True), phase3c_off=dict(bands=3,phase=True,phase_off=True),
              band1c=dict(bands=1), band8c=dict(bands=8), tied3c=dict(bands=3,tie=True), global3c=dict(bands=3,desc='global'),
              spatial1c=dict(bands=1,desc='spatial'))
    if kind not in spec: return factory(kind)
    m=SpectralRepCL(); m.bottleneck=CompBandGate(**spec[kind]); return m

# ---- Phases 3-4: three experts as bottleneck branches ---------------------------------------------------------------------
# The original block is already "spatial branch + Fourier branch": spatial(x) + g*x. Each expert below is one branch acting on the
# 128-channel 64x64 bottleneck features. Parallel = sum of branches (so S+F-c02 is exactly C02, and S alone is exactly C03);
# sequential = branches applied one after another in the given order.
class FourierC02(nn.Module):
    """Fourier expert 'c02': C02's frequency branch, g(|FFT(x)|) * x."""
    def __init__(self,dim=128):
        super().__init__(); self.gate=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(dim,dim//8,1),nn.ReLU(),nn.Conv2d(dim//8,dim,1),nn.Sigmoid())
    def forward(self,x): return self.gate(torch.fft.rfft2(x.float()).abs())*x
class BandExpert(CompBandGate):
    """Fourier experts 'c06c' / 'c07c': the band gate's frequency branch only (no spatial conv)."""
    def __init__(self,**kw): super().__init__(**kw); del self.spatial
    def forward(self,x): return self.spectral(x)
def haar_dwt(x):
    a,b,c,d=x[...,0::2,0::2],x[...,0::2,1::2],x[...,1::2,0::2],x[...,1::2,1::2]
    return (a+b+c+d)/2,(a-b+c-d)/2,(a+b-c-d)/2,(a-b-c+d)/2
def haar_idwt(ll,lh,hl,hh):
    a,b,c,d=(ll+lh+hl+hh)/2,(ll-lh+hl-hh)/2,(ll+lh-hl-hh)/2,(ll-lh-hl+hh)/2
    return F.pixel_shuffle(torch.stack([a,b,c,d],2).flatten(1,2),2)
class WaveletExpert(nn.Module):
    """Wavelet expert on the features (orthonormal Haar, 64x64 -> four 32x32 bands -> back).
    'wll' : 3x3 conv on LL only, detail bands dropped (a learned low-frequency correction)
    'wall': 3x3 conv on LL + per-band 1x1 conv on LH, HL, HH
    'wgd' : 3x3 conv on LL + detail bands scaled by a gate computed from LL (LL-guided high-frequency restoration)"""
    def __init__(self,dim=128,kind='wll'):
        super().__init__(); self.kind=kind; self.ll=nn.Conv2d(dim,dim,3,padding=1)
        if kind=='wall': self.hf=nn.Conv2d(3*dim,3*dim,1,groups=3)
        elif kind=='wgd': self.hg=nn.Conv2d(dim,3*dim,1)
        elif kind!='wll': raise ValueError(kind)
    def forward(self,x):
        ll,lh,hl,hh=haar_dwt(x)
        if self.kind=='wll': h=[torch.zeros_like(lh)]*3
        elif self.kind=='wall': h=list(self.hf(torch.cat([lh,hl,hh],1)).chunk(3,1))
        else: g=torch.sigmoid(self.hg(ll)).chunk(3,1); h=[lh*g[0],hl*g[1],hh*g[2]]
        return haar_idwt(self.ll(ll),*h)
def make_expert(name,dim=128):
    if name=='S': return nn.Conv2d(dim,dim,3,padding=1)
    if name=='F-c02': return FourierC02(dim)
    if name=='F-c06c': return BandExpert(dim=dim,bands=3)
    if name=='F-c07c': return BandExpert(dim=dim,bands=3,phase=True)
    if name in ['W-wll','W-wall','W-wgd']: return WaveletExpert(dim,name[2:])
    raise ValueError(name)
class ExpertBottleneck(nn.Module):
    def __init__(self,experts,mode='par'):
        super().__init__(); assert mode in ['par','seq']; self.mode=mode; self.experts=nn.ModuleList([make_expert(e) for e in experts])
    def forward(self,x):
        if self.mode=='par': return sum(e(x) for e in self.experts)
        for e in self.experts: x=e(x)
        return x
def factory_x(mode,experts):
    m=SpectralRepCL(); m.bottleneck=ExpertBottleneck(experts,mode); return m
def run_name(mode,experts): return 'X_'+mode+'_'+'_'.join(experts)
def phase3_configs(fourier):
    return [('par',['S']),('par',['F-'+fourier]),('par',['W-wll']),('par',['W-wall']),('par',['W-wgd'])]
def phase4_configs(fourier,wavelet):
    S,Fx,W=['S'],['F-'+fourier],[wavelet]
    par=[S,Fx,W,S+Fx,S+W,Fx+W,S+Fx+W]
    import itertools
    seq=[list(p) for p in itertools.permutations(S+Fx+W)]
    return [('par',e) for e in par]+[('seq',e) for e in seq]

# ---- provenance: environment + SHA256 of result files, written next to the results ---------------------------------------
def environment():
    import platform, subprocess, sys
    try: pkgs=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,timeout=120).stdout.splitlines()
    except Exception as e: pkgs=[f'pip freeze failed: {e}']
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),person=globals().get('PERSON','?'),python=sys.version,platform=platform.platform(),
                torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),device=str(DEVICE),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',manifest_sha256=digest(OUT/'manifest.csv'),packages=pkgs)
def write_provenance(folder,label):
    folder=Path(folder); env=environment()
    env['files']={str(f.relative_to(folder)).replace('\\','/'):digest(f) for f in sorted(folder.rglob('*'))
                  if f.is_file() and f.suffix in ['.csv','.json','.png','.txt'] and 'provenance' not in f.name}
    out=folder/f'provenance_{label}_{time.strftime("%Y%m%d_%H%M%S")}.json'; out.write_text(json.dumps(env,indent=1))
    print('provenance ->',out,'|',len(env['files']),'files hashed'); return out

# ---- training helper with a safe "skip if finished" ----------------------------------------------------------------------
def run_done(name,seed):
    f=OUT/f'{name}_seed{seed}_5ep_l1'; h,c=f/'history.csv',f/'config.json'
    if not (h.exists() and c.exists()): return False
    cfg=json.loads(c.read_text()); return len(pd.read_csv(h))==5 and cfg.get('effective_batch',cfg.get('batch'))==4
def train_all(configs,seeds):
    """configs: list of (run name, factory callable). Shared protocol: batch 4, FP32, L1, AdamW 1e-4 / 1e-2, 5 epochs."""
    for seed in seeds:
        for name,fac in configs:
            f=OUT/f'{name}_seed{seed}_5ep_l1'
            if run_done(name,seed): print('skip (done)',name,seed); continue
            if f.exists(): f.rename(f.with_name(f.name+f'_incomplete_{int(time.time())}')); print('moved an unfinished run aside:',f.name)
            print('==== training',name,'seed',seed); train_variant(name,fac,epochs=5,batch=4,accum=1,amp=False,seed=seed,loss_kind='l1')


print('===== CELL 6 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 7 =====', flush=True)

# Routers. Same three experts and same starting weights as the Phase 4 models; the ONLY difference is where the mixing weights come from.
#   fixed  : 3 learned numbers, the same for every image (no routing)
#   image  : a small network reads the features and gives 3 numbers per image
#   region : the same network gives 3 numbers for each cell of an 8x8 grid (32x32 pixel regions)
#   par: out = sum_k w_k*expert_k(x), w = 3*softmax(logits)           -> starts exactly as the parallel S+F+W model
#   seq: x <- x + a_k*(expert_k(x)-x) for S, W, F; a = 1+tanh(logits) -> starts exactly as the S->W->F model (a=0 skips an expert)
class RouterBottleneck(nn.Module):
    def __init__(self,mode,kind,dim=128,hidden=16):
        super().__init__(); assert mode in ['par','seq'] and kind in ['fixed','image','region']
        self.mode,self.kind,self.grid=mode,kind,(8 if kind=='region' else 1)
        self.experts=nn.ModuleList([make_expert(e) for e in (['S','F-c02','W-wll'] if mode=='par' else ['S','W-wll','F-c02'])])
        if kind=='fixed': self.logits=nn.Parameter(torch.zeros(1,3,1,1))
        else:
            self.norm=nn.LayerNorm(3*dim); self.net=nn.Sequential(nn.Conv2d(3*dim,hidden,1),nn.ReLU(),nn.Conv2d(hidden,3,1))
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.override=None; self.last=None                  # used only by the swap test: override replaces the weights
    def weights(self,x):
        if self.kind=='fixed': z=self.logits.expand(len(x),-1,-1,-1)
        else:
            mu=F.adaptive_avg_pool2d(x,self.grid); sd=(F.adaptive_avg_pool2d(x.square(),self.grid)-mu.square()).clamp_min(1e-6).sqrt()
            z=torch.cat([mu,sd,x.mean((2,3),keepdim=True).expand_as(mu)],1); z=self.net(self.norm(z.permute(0,2,3,1)).permute(0,3,1,2))
        return 3*z.softmax(1) if self.mode=='par' else 1+z.tanh()
    def forward(self,x):
        w=self.weights(x) if self.override is None else self.override
        self.last=w.detach()
        if w.shape[-1]>1: w=F.interpolate(w,size=x.shape[-2:],mode='bilinear',align_corners=False)
        if self.mode=='par': return sum(w[:,k:k+1]*e(x) for k,e in enumerate(self.experts))
        for k,e in enumerate(self.experts): x=x+w[:,k:k+1]*(e(x)-x)
        return x
def factory_r(mode,kind): m=SpectralRepCL(); m.bottleneck=RouterBottleneck(mode,kind); return m
# Controls: is the Fourier expert's gain really about Fourier?
class SpatialGate(FourierC02):
    """Same block and same parameters as the Fourier expert, but the gate reads the plain spatial average |x| (x64 = sqrt(HW), the
    FFT's own scale) instead of |FFT(x)|."""
    def forward(self,x): return self.gate(x.abs()*math.sqrt(x.shape[-2]*x.shape[-1]))*x
def factory_k(kind):
    m=SpectralRepCL()
    if kind=='identity': m.bottleneck=nn.Identity()
    elif kind=='spatialgate': m.bottleneck=SpatialGate()
    elif kind=='seq_S_W_spatialgate': m.bottleneck=nn.Sequential(make_expert('S'),make_expert('W-wll'),SpatialGate())
    return m
ROUTERS=[(f'R_{m}_{k}',lambda m=m,k=k:factory_r(m,k)) for m in ['par','seq'] for k in ['fixed','image','region']]
CONTROLS=[(f'K_{k}',lambda k=k:factory_k(k)) for k in ['identity','spatialgate','seq_S_W_spatialgate']]
# Checks (seconds): every design runs and trains; before training, every router equals its Phase 4 parent exactly.
xs=torch.rand(2,3,256,256); rows=[]
def built(f): seed_all(0); return f().eval()
with torch.no_grad(): parent={'par':built(lambda:factory_x('par',['S','F-c02','W-wll']))(xs),'seq':built(lambda:factory_x('seq',['S','W-wll','F-c02']))(xs)}
for n,f in ROUTERS+CONTROLS:
    m=built(f); y=m(xs); y.mean().backward(); err=(y-parent[n.split('_')[1]]).abs().max().item() if n[0]=='R' else float('nan')
    assert torch.isfinite(y).all() and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None),n
    assert n[0]!='R' or err<1e-5,(n,err); rows.append(dict(design=n,params=sum(p.numel() for p in m.parameters()),difference_from_parent=err))
display(pd.DataFrame(rows)); print('all checks passed')


print('===== CELL 7 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 9 =====', flush=True)

# CELL 9: Corrected swap tests
# No retraining. Uses existing best.pt checkpoints.

import os
import gc
from tqdm import tqdm

REPRO_TOL = 0.02


@torch.no_grad()
def swap_test(name, fac, seed, va, tr10, groups):

    d = OUT / f'{name}_seed{seed}_5ep_l1'

    print("\n" + "=" * 65, flush=True)
    print(f"SWAP TEST: {name} | seed {seed}", flush=True)
    print("=" * 65, flush=True)

    # Load trained checkpoint
    m = fac()

    checkpoint = torch.load(
        d / 'best.pt',
        map_location='cpu',
        weights_only=True
    )

    m.load_state_dict(
        checkpoint['model_state_dict'],
        strict=True
    )

    del checkpoint

    m = m.to(DEVICE).eval()
    b = m.bottleneck

    def run(df, W=None, evaluate_psnr=True,
            collect_weights=True, label="Evaluation"):

        ps, ws = [], []

        try:
            for i, row in enumerate(
                tqdm(
                    df.itertuples(),
                    total=len(df),
                    desc=label
                )
            ):

                # Use original image preprocessing directly
                x = read_image(ROOT / row.hazy)
                x = x.unsqueeze(0).to(DEVICE)

                b.override = (
                    None if W is None
                    else W[i:i+1].to(DEVICE)
                )

                z = m(x)

                assert torch.isfinite(z).all().item(), (
                    name, seed, row.hazy,
                    "Nonfinite prediction"
                )

                if collect_weights:
                    ws.append(
                        b.last.detach().cpu().clone()
                    )

                if evaluate_psnr:

                    target = read_image(
                        ROOT / row.clear
                    ).float().cpu()

                    pred = (
                        z[0]
                        .detach()
                        .float()
                        .cpu()
                        .clamp(0, 1)
                    )

                    mse = (
                        (pred - target)
                        .square()
                        .mean()
                        .item()
                    )

                    ps.append(
                        -10.0 * np.log10(
                            max(mse, 1e-12)
                        )
                    )

        finally:
            b.override = None

        return (
            np.asarray(ps, dtype=np.float64)
            if evaluate_psnr else None,

            torch.cat(ws)
            if collect_weights else None
        )

    # --------------------------------------------------
    # 1. Reproduce original validation PSNR
    # --------------------------------------------------

    own, W = run(
        va,
        label=f"{name} seed {seed}: own"
    )

    saved_df = pd.read_csv(
        d / 'best_validation.csv'
    )

    assert saved_df['hazy'].is_unique
    assert va['hazy'].is_unique

    saved = (
        saved_df
        .set_index('hazy')
        .psnr.loc[va.hazy]
        .values
    )

    assert len(own) == len(saved) == len(va)
    assert np.isfinite(own).all()
    assert np.isfinite(saved).all()

    diff = np.abs(own - saved)
    gap = float(diff.max())
    worst = int(diff.argmax())

    print("\nREPRODUCIBILITY CHECK", flush=True)
    print(f"Saved mean PSNR:      {saved.mean():.8f}")
    print(f"Recomputed mean PSNR: {own.mean():.8f}")
    print(f"Mean absolute gap:    {diff.mean():.8f}")
    print(f"Maximum absolute gap: {gap:.8f}")
    print(f"Worst image:          {va.iloc[worst].hazy}")
    print(f"Saved worst PSNR:     {saved[worst]:.8f}")
    print(f"New worst PSNR:       {own[worst]:.8f}")

    assert gap < REPRO_TOL, (
        name,
        seed,
        "Does not reproduce saved PSNR",
        gap
    )

    print("REPRODUCIBILITY CHECK PASSED", flush=True)

    r = pd.DataFrame({
        'hazy': va.hazy,
        'own': own
    })

    # --------------------------------------------------
    # 2. Average routing weights from training images
    # --------------------------------------------------

    _, train_W = run(
        tr10,
        evaluate_psnr=False,
        collect_weights=True,
        label=f"{name} seed {seed}: training weights"
    )

    mean_W = train_W.mean(
        (0, 2, 3),
        keepdim=True
    ).expand_as(W)

    del train_W

    r['mean'], _ = run(
        va,
        W=mean_W,
        collect_weights=False,
        label=f"{name} seed {seed}: mean"
    )

    del mean_W

    # --------------------------------------------------
    # 3. Flatten regional routing weights
    # --------------------------------------------------

    if W.shape[-1] > 1:

        flat_W = W.mean(
            (2, 3),
            keepdim=True
        ).expand_as(W)

        r['flat'], _ = run(
            va,
            W=flat_W,
            collect_weights=False,
            label=f"{name} seed {seed}: flat"
        )

        del flat_W

    # --------------------------------------------------
    # 4. Swap weights between different scenes
    # --------------------------------------------------

    sw = []

    for k in range(3):

        rng = np.random.default_rng(k)
        q = rng.permutation(len(va))

        # Preserve the original different-scene constraint
        for attempt in range(10000):

            bad = np.flatnonzero(
                groups[q] == groups
            )

            if bad.size == 0:
                break

            for i in bad:
                j = rng.integers(len(q))
                q[i], q[j] = q[j], q[i]

        assert np.all(groups[q] != groups), (
            "Failed to construct different-scene swaps"
        )

        assert len(np.unique(q)) == len(q)

        swapped_W = W[torch.as_tensor(q)]

        swapped_psnr, _ = run(
            va,
            W=swapped_W,
            collect_weights=False,
            label=f"{name} seed {seed}: swap {k+1}/3"
        )

        sw.append(swapped_psnr)

        del swapped_W

    r['swap'] = np.mean(sw, axis=0)

    # --------------------------------------------------
    # 5. Routing weight statistics
    # --------------------------------------------------

    v = W.mean((2, 3)).numpy()

    r[['w1', 'w2', 'w3']] = v

    r['w_spatial_sd'] = (
        W.flatten(2)
        .std(2, unbiased=False)
        .mean(1)
        .numpy()
    )

    # --------------------------------------------------
    # 6. Validate and safely save results
    # --------------------------------------------------

    assert len(r) == len(va)
    assert r['hazy'].is_unique

    numeric = r.select_dtypes(include=[np.number])

    assert np.isfinite(
        numeric.to_numpy()
    ).all(), "Nonfinite swap-test results"

    # Write temporary file first.
    # Prevent interrupted runs leaving incomplete CSVs.

    temp_path = d / 'swap_test.tmp.csv'
    final_path = d / 'swap_test.csv'

    r.to_csv(temp_path, index=False)
    os.replace(temp_path, final_path)

    print("\nSWAP TEST COMPLETE", flush=True)
    print("Architecture:", name)
    print("Seed:", seed)
    print("Own PSNR:", round(r.own.mean(), 6))

    print(
        "Own - mean:",
        round((r.own - r['mean']).mean(), 6)
    )

    print(
        "Own - swap:",
        round((r.own - r.swap).mean(), 6)
    )

    if 'flat' in r.columns:
        print(
            "Own - flat:",
            round((r.own - r.flat).mean(), 6)
        )

    print("Mean weights:", v.mean(0).round(3))
    print("Weight SD:", v.std(0).round(3))
    print("Saved:", final_path)

    del m, b, W, r, sw

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================
# Load frozen manifest
# ======================================================

va = (
    manifest()
    .query("split == 'val'")
    .reset_index(drop=True)
)

tr10 = (
    manifest()
    .query("split == 'train'")
    .iloc[::10]
    .reset_index(drop=True)
)

groups = pd.factorize(va.scene_group)[0]

assert len(va) == 900
assert len(tr10) == 510

print("Validation images:", len(va))
print("Training reference images:", len(tr10))


# ======================================================
# Check previously completed swap tests
# ======================================================

def swap_finished(name, seed):

    path = (
        OUT /
        f'{name}_seed{seed}_5ep_l1' /
        'swap_test.csv'
    )

    if not path.exists():
        return False

    try:
        df = pd.read_csv(path)

        required = {
            'hazy', 'own', 'mean', 'swap',
            'w1', 'w2', 'w3', 'w_spatial_sd'
        }

        if 'region' in name:
            required.add('flat')

        return (
            len(df) == len(va)
            and df['hazy'].is_unique
            and required.issubset(df.columns)
            and set(df.hazy) == set(va.hazy)
            and np.isfinite(
                df.select_dtypes(
                    include=[np.number]
                ).to_numpy()
            ).all()
        )

    except Exception:
        return False


todo = [
    (n, f, s)
    for s in SEEDS
    for n, f in ROUTERS
    if 'fixed' not in n
    and finished(n, s)
    and not swap_finished(n, s)
]

print("\nCompleted swap tests:", 12 - len(todo), "/ 12")
print("Remaining swap tests:", len(todo))


# Release old image caches from the previous cell
for var in ['VX', 'VY', 'TX']:
    globals().pop(var, None)

gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()


# ======================================================
# Execute remaining swap tests
# ======================================================

for idx, (n, f, s) in enumerate(todo, 1):

    print(
        f"\nSWAP EXPERIMENT {idx}/{len(todo)}",
        flush=True
    )

    swap_test(n, f, s, va, tr10, groups)


print("\nALL PHASE 5 SWAP TESTS COMPLETE")

print('===== CELL 9 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 10 =====', flush=True)

# VERDICT. The rule was fixed on 2026-12-26, BEFORE any router was trained. Do not change it after seeing results.
# A router PASSES only if ALL hold (seed-averaged per-image PSNR; CIs resample scenes; 98.75% CI because 4 routers are tested):
#   1. beats the same model with fixed weights by >= 0.2 dB, CI above 0, and on every seed
#   2. beats S->W->F, the best design without routing, by >= 0.2 dB, CI above 0, and on every seed
#   3. in the swap test, own weights beat both the average weights and another image's weights: CI above 0, and on every seed
from scipy.stats import wilcoxon
def verdict(base):
    man=manifest(); grp=dict(zip(man.hazy,man.scene_group)); S3=[42,43,44]
    def L(n,col='psnr',f='best_validation.csv'):
        try: return pd.concat([pd.read_csv(base/f'{n}_seed{s}_5ep_l1'/f).set_index('hazy')[col] for s in S3],axis=1,keys=S3).sort_index()
        except (FileNotFoundError,KeyError): return None
    def cmp(what,A,B,level):
        if A is None or B is None: return dict(comparison=what,note='missing runs')
        D=A-B; assert not D.isna().any().any(); d=D.mean(1); g=d.groupby(d.index.map(grp)); a,c=g.sum().values,g.count().values; ix=np.random.default_rng(0).integers(0,len(a),(4000,len(a))); bt=a[ix].sum(1)/c[ix].sum(1); q=(100-level)/2
        lo,hi=np.percentile(bt,[q,100-q]); p=D.mean(); return dict(comparison=what,mean=d.mean(),ci_low=lo,ci_high=hi,ci=level,**{f's{s}':p[s] for s in S3},images_better=(d>0).mean(),p=wilcoxon(d).pvalue if (d!=0).any() else 1.,every_seed=bool((p>0).all()))
    good=lambda r,m=0.: 'mean' in r and r['mean']>=m and r['ci_low']>0 and r['every_seed']
    rows=[]; out={}; best=L('X_seq_S_W-wll_F-c02')
    for mode in ['par','seq']:
        for kind in ['image','region']:
            n=f'R_{mode}_{kind}'; A=L(n); t=lambda c:L(n,c,'swap_test.csv'); own=t('own')
            c=[cmp(n+' vs fixed weights',A,L(f'R_{mode}_fixed'),98.75),cmp(n+' vs S->W->F',A,best,98.75),cmp(n+': own vs average weights',own,t('mean'),98.75),cmp(n+': own vs swapped weights',own,t('swap'),98.75)]
            if kind=='region': c.append(cmp(n+': own vs same weights everywhere in the image',own,t('flat'),98.75))
            rows+=c; ok=[good(c[0],.2),good(c[1],.2),good(c[2]) and good(c[3])]
            out[n]='INCOMPLETE' if any('mean' not in r for r in c) else 'PASS' if all(ok) else 'adapts, but the gain is too small or not repeatable' if ok[2] else 'no useful routing learned'
    for w,a,b in [('Fourier gate vs spatial gate','X_par_F-c02','K_spatialgate'),('S->W->F vs S->W->spatial gate','X_seq_S_W-wll_F-c02','K_seq_S_W_spatialgate'),('Fourier gate vs no bottleneck at all','X_par_F-c02','K_identity'),('S->W->F vs no bottleneck at all','X_seq_S_W-wll_F-c02','K_identity')]: rows.append(cmp('control: '+w,L(a),L(b),95))
    names=['X_par_S','X_par_F-c02','X_par_W-wll','X_par_S_F-c02','X_par_S_F-c02_W-wll','X_seq_S_W-wll_F-c02']+[n for n,_ in ROUTERS+CONTROLS]; tab=[(n,L(n)) for n in names]
    tab=pd.DataFrame([dict(design=n,mean=A.values.mean(),seed_sd=A.mean().std(),**{f's{s}':A[s].mean() for s in S3}) for n,A in tab if A is not None])
    return tab.sort_values('mean',ascending=False) if len(tab) else tab,pd.DataFrame(rows),out
tab,comp,out=verdict(OUT); pd.set_option('display.width',220); pd.set_option('display.max_colwidth',70); display(tab.round(3)); display(comp.round(4))
for k,v in out.items(): print(f'{k:14s} {v}')
print('\nROUTING VERDICT:','INCOMPLETE: some runs are missing' if 'INCOMPLETE' in out.values() else 'NEEDED (then confirm at 30 epochs)' if 'PASS' in out.values() else 'NOT NEEDED at this training budget -> report as a negative result')
tab.to_csv(OUT/'phase5_designs.csv',index=False); comp.to_csv(OUT/'phase5_comparisons.csv',index=False); (OUT/'phase5_verdict.json').write_text(json.dumps(out,indent=1))


print('===== CELL 10 COMPLETE =====', flush=True)


print('\n===== EXECUTING CELL 11 =====', flush=True)

# Package the results for Yuvika (no checkpoints). KEEP your phase_results folder: the best.pt files are needed later.
import zipfile
zpath=OUT.parent/f'Phase5_share_with_yuvika_{time.strftime("%Y%m%d_%H%M%S")}.zip'; n=0
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as zf:
    for d in sorted(OUT.glob('*_seed*_5ep_l1')):
        if d.name.startswith(('R_', 'K_')):
            for f in ['config.json','history.csv','best_validation.csv','swap_test.csv']:
                if (d/f).exists(): zf.write(d/f,f'{d.name}/{f}'); n+=1
    for f in ['phase5_designs.csv', 'phase5_comparisons.csv', 'phase5_verdict.json']:
        if (OUT/f).exists(): zf.write(OUT/f,f); n+=1
    zf.writestr('environment_advi.json',json.dumps(environment(),indent=1)); n+=1
print(n,'files ->',zpath.resolve(),'\nSend this zip to Yuvika.')


print('===== CELL 11 COMPLETE =====', flush=True)
