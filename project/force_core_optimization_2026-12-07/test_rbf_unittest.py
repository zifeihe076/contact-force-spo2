# test_rbf_force.py
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits

import rbf_force_core as fc
import run_rbf_force as runner
import run_force_core as base
import force_variability as fv
from extract_r import sha256


def fixture():
    rng = np.random.default_rng(2026)
    s = np.repeat(np.arange(1,5),24)
    raw = rng.uniform(.5,2.,(len(s),5))
    raw[:,4] = rng.uniform(.45,.65,len(s))
    F = rng.uniform([.2,.01],[2.8,.15],(len(s),2))
    y = 110.-25.*raw[:,4]*np.exp(.01*np.log(raw[:,0])+.015*F[:,0]+.04*F[:,1])
    return raw,F,y,s


def save_npz(path,raw,F,y,s,sd=True):
    a = dict(phys_feat_segments=raw.astype(np.float32),
             contact_force_mean=F[:,0].astype(np.float32),
             SpO2_mean=y.astype(np.float32),Sub=s,row_id=100+3*np.arange(len(s)))
    if sd: a["contact_force_sd"] = F[:,1]
    np.savez(path,**a)
    return a


def split_rows(s,ids):
    rows = []
    for fold,held in enumerate(np.unique(s),1):
        def add(mask,role,k):
            rows.extend(dict(seed=2026,Fold=fold,test_subject=int(held),
                inner_fold=k,role=role,row_id=int(r),subject=int(p))
                for r,p in zip(ids[mask],s[mask]))
        add(s!=held,"outer_train",0)
        add(s==held,"outer_test",0)
        for k,val in enumerate(np.array_split(np.unique(s[s!=held]),3),1):
            add((s!=held)&~np.isin(s,val),"inner_train",k)
            add(np.isin(s,val),"inner_val",k)
    return pd.DataFrame(rows)


class TestRBF(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limit = threadpool_limits(limits=1)
        cls.addClassCleanup(cls.limit.restore_original_limits)
        cls.raw,cls.F,cls.y,cls.s = fixture()
        cls.models = {k:fc.fit(cls.raw,cls.F,cls.y,cls.s,k,1e-3) for k in fc.KINDS}

    def test_invariants(self):
        counts = dict(no_force=18,force_mean=32,force_dynamics=47,staged=47)
        for kind,m in self.models.items():
            with self.subTest(kind=kind):
                self.assertEqual(m["n_parameters"],counts[kind])
                self.assertEqual(np.shape(m["centers"]),(12,5))
                self.assertTrue(fc.verify_anchor(m,self.raw,self.F))
                anchor = np.broadcast_to(m["F_mean"],self.F.shape)
                p = fc.predict(m,self.raw,anchor)
                np.testing.assert_array_equal(p["force_log_correction"],0.)
                np.testing.assert_array_equal(p["r_corr_preclip"],p["r_optical"])
                np.testing.assert_array_equal(p["delta"],0.)
                np.testing.assert_array_equal(p["y"],110.-25.*p["r_corr"])
                runner.verify_optimality(m)
        for kind,change in (("no_force",[2.,.5]),("force_mean",[0.,.5])):
            m = self.models[kind]
            a,b = [fc.predict(m,self.raw,f) for f in (self.F,self.F+change)]
            for k in a: np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(self.models["staged"]["optical_coef"],
                                      self.models["no_force"]["optical_coef"])

    def test_bounds_json(self):
        for kind,m in self.models.items():
            m = dict(m,bounds=[90.,100.])
            m["optical_coef"] = np.zeros(m["n_optical_parameters"])
            m["force_coef"] = np.zeros(m["n_force_parameters"])
            raw = self.raw.copy()
            raw[:2,4] = [.1,2.]
            restored = json.loads(json.dumps(base.jsonable(m),allow_nan=False))
            p,q = [fc.predict(x,raw,self.F) for x in (m,restored)]
            for k in p: np.testing.assert_array_equal(p[k],q[k])
            np.testing.assert_allclose(p["y"][:2],[100.,90.],atol=1e-10)
            np.testing.assert_allclose(p["r_corr"],np.clip(p["r_corr_preclip"],.4,.8))
            self.assertTrue(p["clipped"][:2].all())
            self.assertTrue(fc.verify_anchor(restored,raw,self.F))

    def test_missing_sd(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"data.npz"
            a = save_npz(path,self.raw,self.F,self.y,self.s,sd=False)
            data,audit = runner.load_data(path)
            np.testing.assert_array_equal(data[1][:,1],0.)
            np.testing.assert_array_equal(data[1][:,0],a["contact_force_mean"])
            np.testing.assert_array_equal(data[4],a["row_id"])
            self.assertTrue(audit["force_sd_zero_filled"])
            self.assertFalse(audit["force_sd_available"])

    def test_gradient_and_fallback(self):
        rng = np.random.default_rng(7)
        X = np.column_stack([np.ones(80),rng.normal(size=(80,4))])
        target = rng.normal(0,.04,80)
        target[:5] += .3
        w = np.full(80,1./80)
        penalty = np.array([0.,1.,1.,1.,1.])
        args = X,target,w,1e-4,penalty
        fun = lambda b: fc.huber_objective_gradient(b,*args)[0]
        jac = lambda b: fc.huber_objective_gradient(b,*args)[1]
        for b in (np.zeros(5),rng.normal(0,.02,5)):
            self.assertLess(check_grad(fun,jac,b),1e-7)
        with patch.object(fc,"MAX_ITER",0):
            b,a = fc.robust_fit(*args)
        self.assertTrue(a["fallback_used"])
        self.assertTrue(a["optimality_verified"])
        self.assertLessEqual(np.max(abs(jac(b))),fc.GRAD_TOL)
        self.assertLessEqual(fun(b),a["initial_objective"]+1e-12)
        self.assertAlmostEqual(a["objective"],fun(b),places=12)

    def test_preserved_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"raw"/"p1"/"record.csv"
            path.parent.mkdir(parents=True)
            x = np.array([100.,2.,4.,6.,8.,8.,-3.],dtype=np.float32)
            pd.DataFrame({"Pressure":x}).to_csv(path,index=False)
            a = dict(row_id=np.array([90,10,50]),Sub=np.ones(3,dtype=np.int32),
                SpO2_mean=np.array([96.2,97.1,95.8],dtype=np.float32),
                contact_force_mean=np.array([[.3],[.7],[1.2]],dtype=np.float32),
                phys_feat_segments=np.arange(15,dtype=np.float32).reshape(3,5))
            np.savez(root/"data.npz",**a)
            pd.DataFrame(dict(row_id=[10,50,90],subject=[1]*3,
                data_file=["p1/record.csv"]*3,sample_start=[4,6,1],
                sample_end_inclusive=[5,6,3])).to_csv(root/"prov.csv",index=False)
            out = root/"out"
            self.cli(fv,"--raw",root/"raw","--provenance",root/"prov.csv",
                     "--npz",root/"data.npz","--out",out)
            pressure = x*np.float32(fv.PRESSURE_FACTOR)
            expected = [np.std(pressure[1:4].astype(float)),0.,0.]
            self.assertEqual(fv.pressure_statistics(pressure,1,3)["n_samples"],3)
            with np.load(out/"data.npz",allow_pickle=False) as z:
                self.assertEqual(set(z.files),set(a)|{"contact_force_sd"})
                for k,v in a.items():
                    self.assertEqual(z[k].dtype,v.dtype)
                    self.assertEqual(z[k].shape,v.shape)
                    self.assertEqual(z[k].tobytes(),v.tobytes())
                np.testing.assert_array_equal(z["contact_force_sd"].ravel(),expected)
            np.testing.assert_array_equal(self.read(out,"force_variability").row_id,a["row_id"])
            self.verify_hashes(out)

    def test_nested_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = save_npz(root/"data.npz",self.raw,self.F,self.y,self.s)
            splits = split_rows(self.s,a["row_id"])
            splits.sample(frac=1,random_state=2026).to_csv(root/"splits.csv",index=False)
            cfg = dict(datasets=dict(synthetic=dict(npz="data.npz",
                       splits="splits.csv",bounds=[90.,100.])))
            (root/"config.json").write_text(json.dumps(cfg))
            out = root/"results"
            self.cli(runner,"--config",root/"config.json","--out",out)
            r,tr,t,v,s = [self.read(out,k) for k in ("test_predictions",
                "training_person_metrics","tuning_results","tuning_inner_person_metrics","selected_params")]
            self.assertEqual((len(r),len(tr),len(t),len(v),len(s)),(384,96,64,192,16))
            self.assertFalse((out/"train_predictions.csv").exists())
            self.assertFalse((out/"predictions.csv").exists())
            self.assertFalse(r.duplicated(["model","row_id"]).any())
            self.assertTrue(tr.subject.ne(tr.test_subject).all())
            data,_ = runner.load_data(root/"data.npz")
            lookup = pd.Series(np.arange(len(self.s)),index=data[4])
            for row in s.itertuples():
                path = out/row.model_path
                self.assertEqual(sha256(path),row.sha256)
                ck = json.loads(path.read_text())
                runner.verify_optimality(ck["model"])
                for role in ("train","test"):
                    ids = splits.loc[splits.Fold.eq(row.Fold)&splits.role.eq("outer_"+role),"row_id"]
                    np.testing.assert_array_equal(sorted(ck[role+"_row_ids"]),sorted(ids))
                g = r[r.model.eq(row.model)&r.Fold.eq(row.Fold)].set_index("row_id")
                g = g.loc[ck["test_row_ids"]]
                idx = lookup.loc[g.index].to_numpy(int)
                for neutral,col in ((False,"y_hat"),(True,"neutral_y_hat")):
                    p = runner.predict(ck["model"],data,idx,neutral)
                    np.testing.assert_allclose(p["y"],g[col],atol=1e-10,rtol=0)
                h = t[t.model.eq(row.model)&t.Fold.eq(row.Fold)]
                self.assertEqual(row.lam,h.sort_values(["val_MAE","lam"],ascending=[True,False]).iloc[0].lam)
            self.verify_hashes(out)

    def cli(self,module,*args):
        p = subprocess.run([sys.executable,str(Path(module.__file__).resolve()),*map(str,args)],
                           capture_output=True,text=True,timeout=300)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)

    @staticmethod
    def read(out,name):
        return pd.read_csv(out/f"{name}.csv",float_precision="round_trip")

    def verify_hashes(self,out):
        h = json.loads((out/"hashes.json").read_text())
        for name,digest in h["outputs"].items(): self.assertEqual(sha256(out/name),digest)
        for e in h["inputs"].values(): self.assertEqual(sha256(e["path"]),e["sha256"])


if __name__=="__main__":
    unittest.main(verbosity=2)

