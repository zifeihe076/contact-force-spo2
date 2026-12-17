# test_mae_physics.py
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as TF
from threadpoolctl import threadpool_limits

import native_core as nc  # Import native core before mae_physics.
import mae_physics as mp

CONFIG = Path(__file__).resolve().parent/"config_mae.json"
SEED = 2026
ATOL = 1e-5


def fixture():
    rng = np.random.default_rng(SEED)
    s = np.repeat([1,2,3,4], [12,16,20,24])
    n = len(s)
    raw = rng.uniform(.5,2.,size=(n,5)).astype(np.float32)
    raw[:,4] = rng.uniform(.45,.65,n)
    F = rng.uniform(.2,2.8,n).astype(np.float32).reshape(-1,1)
    y = (110.-25.*raw[:,4]+.2*F[:,0]).astype(np.float32)
    ids = 100+3*np.arange(n)
    return raw,F,y,s,ids


def forward(model,raw,F):
    return model(raw,F)


def get_native(model):
    return model.base


def subset(data,idx):
    return tuple(x[idx] for x in data[:4])


class TestMAEPhysics(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not CONFIG.is_file():
            raise FileNotFoundError(CONFIG)
        specs = json.loads(CONFIG.read_text())["datasets"]
        cls.configs = {}
        for name,cfg in specs.items():
            cfg = dict(cfg)
            cfg.setdefault("dataset",name)
            trainer = (CONFIG.parent/cfg["trainer"]).resolve()
            if not trainer.is_file():
                raise FileNotFoundError(trainer)
            cfg["trainer"] = str(trainer)
            cls.configs[name] = cfg
        if not cls.configs:
            raise ValueError("No configured datasets")
        torch.set_num_threads(1)
        cls.threads = threadpool_limits(limits=1)
        cls.data = fixture()
        cls.tr = np.flatnonzero(cls.data[3]!=4)
        cls.va = np.flatnonzero(cls.data[3]==4)

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def args(self,name,mode,seed=SEED):
        return nc.initialize_args(
            self.data,self.tr,self.configs[name],mode,seed)

    def model(self,name,mode,seed=SEED):
        args,kwargs = self.args(name,mode,seed)
        torch.manual_seed(seed)
        return mp.initialize_model(*args,**kwargs)

    def fit(self,name,mode,seed=SEED,epochs=None):
        args,kwargs = self.args(name,mode,seed)
        return mp.fit(
            subset(self.data,self.tr),
            None if epochs is not None else subset(self.data,self.va),
            name,.1,args,kwargs,forward,get_native,
            seed=seed,refit_epochs=epochs,smooth_l1_beta=.5)

    def test_native_adapter(self):
        raw,F,y,_,_ = self.data
        for name in self.configs:
            with self.subTest(dataset=name):
                args,kwargs = self.args(name,"full")
                self.assertEqual(len(args),7)
                self.assertEqual(kwargs,{})
                trainer,x,f,t,p,seed,mode = args
                self.assertEqual(seed,SEED)
                self.assertEqual(mode,"full")
                for a,shape in ((x,(len(self.tr),5)),
                                (f,(len(self.tr),1)),
                                (t,(len(self.tr),1))):
                    self.assertEqual(tuple(a.shape),shape)
                    self.assertEqual(a.dtype,torch.float32)
                    self.assertEqual(a.device.type,"cpu")
                np.testing.assert_array_equal(x.numpy(),raw[self.tr])
                np.testing.assert_array_equal(f.numpy(),F[self.tr])
                np.testing.assert_array_equal(t.numpy().ravel(),y[self.tr])

    def test_parameter_count_and_mapping(self):
        raw,F,_,_,_ = self.data
        for name in self.configs:
            for mode in ("full","no_force"):
                with self.subTest(dataset=name,mode=mode):
                    m = self.model(name,mode)
                    n = sum(p.numel() for p in m.parameters()
                            if p.requires_grad)
                    self.assertEqual(n,339)
                    p = mp.predict(m,raw,F,forward)
                    b = m.base
                    alpha = float((TF.softplus(b.alpha_raw)+1e-6).item())
                    lo,hi = b.cfg.spo2_min,b.cfg.spo2_max
                    rc = torch.as_tensor(p["r_corr"])
                    expected = lo+(hi-lo)*torch.sigmoid(
                        -(alpha*rc+float(b.beta.item())))
                    np.testing.assert_allclose(p["y"],expected.numpy(),
                                               atol=ATOL,rtol=0)
                    np.testing.assert_array_equal(p["delta"],0.)
                    np.testing.assert_array_equal(p["y"],p["spo2_phys"])

    def test_balanced_weights(self):
        s = self.data[3][self.tr]
        w = mp.subject_weights(s)
        self.assertAlmostEqual(w.sum(),1.)
        for person in np.unique(s):
            self.assertAlmostEqual(w[s==person].sum(),1./len(np.unique(s)))

    def test_median_initialization(self):
        tr = mp.prepare(subset(self.data,self.tr))
        stats = mp.training_statistics(tr)
        for name in self.configs:
            for mode in ("full","no_force"):
                with self.subTest(dataset=name,mode=mode):
                    m = self.model(name,mode)
                    init = mp.initialize_median(m,m.base,tr,forward,stats)
                    p = mp.predict(m,tr[0],tr[1],forward)
                    w = mp.subject_weights(tr[3])
                    median = mp.weighted_median(p["y"],w)
                    b = m.base
                    alpha = float((TF.softplus(b.alpha_raw)+1e-6).item())
                    lo,hi = b.cfg.spo2_min,b.cfg.spo2_max
                    q = np.clip((stats["training_median"]-lo)/(hi-lo),
                                mp.EPS,1.-mp.EPS)
                    expected_beta = -np.log(q/(1.-q))-alpha*init["initial_median_Rc"]
                    self.assertAlmostEqual(b.beta.item(),expected_beta,places=5)
                    # Discrete weighted medians can differ at exact half-mass.
                    self.assertLessEqual(
                        abs(median-init["initial_target"]),
                        float(np.ptp(p["y"]))+ATOL)
                    rc = torch.tensor(init["initial_median_Rc"])
                    target = lo+(hi-lo)*torch.sigmoid(-(alpha*rc+b.beta))
                    self.assertAlmostEqual(target.item(),init["initial_target"],places=4)

    def test_no_force_invariance(self):
        raw,F,_,_,_ = self.data
        tr = mp.prepare(subset(self.data,self.tr))
        stats = mp.training_statistics(tr)
        for name in self.configs:
            with self.subTest(dataset=name):
                m,a = self.fit(name,"no_force",epochs=2)
                p = mp.predict(m,raw,F,forward)
                for f in (F+1.,F[::-1].copy(),np.zeros_like(F)):
                    q = mp.predict(m,raw,f,forward)
                    for k in ("y","r_corr"):
                        np.testing.assert_allclose(p[k],q[k],atol=ATOL,rtol=0)
                _,audit = mp.objective(m,tr,forward,stats,.1,.5)
                self.assertAlmostEqual(audit["force_penalty"],0.,places=10)

    def test_native_budgets(self):
        self.assertEqual(mp.EPOCHS,{"wf":150,"cf":240})
        self.assertEqual(mp.WARMUP,30)
        self.assertEqual(mp.PATIENCE,25)
        self.assertEqual(mp.step_budget(150),270)
        self.assertEqual(mp.step_budget(240),450)
        self.assertEqual(mp.step_budget(30),30)
        self.assertEqual(mp.step_budget(31),32)
        self.assertEqual(mp.GRAD_CLIP_NORM,5.)
        self.assertEqual(mp.LR,.003)
        self.assertEqual(mp.WD,.001)

    def test_short_inner_fit(self):
        for name in self.configs:
            with self.subTest(dataset=name):
                with patch.dict(mp.EPOCHS,{name:4}):
                    m,a = self.fit(name,"full")
                self.assertEqual(a["epochs_completed"],4)
                self.assertEqual(a["optimizer_steps"],4)
                self.assertEqual(a["smooth_l1_beta"],.5)
                self.assertTrue(a["best_state_restored"])
                self.assertEqual(a["best_step"],mp.step_budget(a["best_epoch"]))
                va = mp.prepare(subset(self.data,self.va))
                self.assertAlmostEqual(mp.evaluate(m,va,forward),
                                       a["best_val_MAE"],places=5)
                for h in a["history"][1:]:
                    self.assertTrue(np.isfinite(h["loss"]))
                    self.assertTrue(np.isfinite(h["grad_norm_preclip"]))

    def test_refit_and_checkpoint_replay(self):
        raw,F,_,_,_ = self.data
        for name in self.configs:
            for mode in ("full","no_force"):
                with self.subTest(dataset=name,mode=mode):
                    with patch.object(mp,"WARMUP",1):
                        m,a = self.fit(name,mode,seed=2027,epochs=3)
                    self.assertEqual(a["optimizer_steps"],5)
                    self.assertEqual(a["epochs_completed"],3)
                    self.assertEqual(a["best_epoch"],3)
                    self.assertEqual(a["best_step"],5)
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp)/"model.pt"
                        torch.save(m.state_dict(),path)
                        restored = self.model(name,mode,seed=2027)
                        restored.load_state_dict(torch.load(
                            path,map_location="cpu",weights_only=True),strict=True)
                        for k,v in m.state_dict().items():
                            torch.testing.assert_close(
                                v,restored.state_dict()[k],atol=0.,rtol=0.)
                        for ref in (None,a["force_reference"]):
                            p = mp.predict(m,raw,F,forward,ref)
                            q = mp.predict(restored,raw,F,forward,ref)
                            self.assertEqual(set(p),set(q))
                            for k in p:
                                np.testing.assert_array_equal(p[k],q[k])


if __name__=="__main__":
    unittest.main(verbosity=2)

# Run: python -m unittest test_mae_physics -v
# Requires real trainer paths in config_mae.json datasets entries.
# Relative trainer paths resolve against the config directory.
# Missing config/trainer files fail explicitly rather than silently skipping.
# Short fits exercise actual native models, not mocked model architectures.
# Warmup is temporarily shortened to test the two-step transition.
# Full native epoch budgets are checked arithmetically, not executed.
# Replay checks exact state and natural/neutral predictions.
# Requires the latest mae_physics.py and native_core.py patches.
# Native trainer integration and these tests remain execution-untested.
