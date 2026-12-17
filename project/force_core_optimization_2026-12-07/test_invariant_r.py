# test_invariant_r.py
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from scipy.special import expit
from threadpoolctl import threadpool_limits

import invariant_r as ir
from extract_r import sha256

ROOT = Path(__file__).resolve().parent
SEED = 2026
BOUNDS = (90.,100.)
ATOL = 1e-10


def fixture():
    rng = np.random.default_rng(SEED)
    s = np.repeat(np.arange(1,5),24)
    g = np.tile(np.repeat([0,1],12),4)
    F = np.tile(np.linspace(.2,2.8,12),8)
    z = (F-F.mean())/F.std()
    R = .55+.015*s+.02*g+.025*z+.01*z*z
    raw = rng.uniform(.5,2.,(len(s),5))
    raw[:,4] = R
    y = 90.+10.*expit(-(.8*z-1.))
    ids = 100+3*np.arange(len(s))
    return raw,F,y,s,g,ids


def split_rows(s,ids):
    rows = []
    for fold,held in enumerate(np.unique(s),1):
        tr,te = np.flatnonzero(s!=held),np.flatnonzero(s==held)
        def add(idx,role,k):
            rows.extend(dict(seed=SEED,Fold=fold,test_subject=held,
                inner_fold=k,role=role,row_id=ids[i],subject=s[i]) for i in idx)
        add(tr,"outer_train",0)
        add(te,"outer_test",0)
        for k,v in enumerate(np.unique(s[tr]),1):
            add(tr[s[tr]!=v],"inner_train",k)
            add(tr[s[tr]==v],"inner_val",k)
    return pd.DataFrame(rows)


class TestInvariantR(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.threads = threadpool_limits(limits=1)
        cls.raw,cls.F,cls.y,cls.s,cls.g,cls.ids = fixture()
        cls.models = {k:ir.fit(cls.raw,cls.F,cls.y,cls.s,cls.g,
                              k,.01,1.,BOUNDS) for k in ir.KINDS}

    @classmethod
    def tearDownClass(cls):
        cls.threads.restore_original_limits()

    def fit(self,kind,strength=1.,y=None):
        return ir.fit(self.raw,self.F,self.y if y is None else y,
                      self.s,self.g,kind,.01,strength,BOUNDS)

    def test_label_free_distortion(self):
        for kind in ir.KINDS:
            with self.subTest(kind=kind):
                a = self.models[kind]
                b = self.fit(kind,y=self.y[::-1].copy())
                np.testing.assert_array_equal(
                    a["distortion_coef"],b["distortion_coef"])
                self.assertEqual(a["distortion_audit"],b["distortion_audit"])
                self.assertFalse(a["distortion_audit"]["labels_used"])
                self.assertTrue(a["distortion_frozen"])

    def test_group_offsets(self):
        R = self.raw[:,4]
        offset = .03*self.s+.02*self.g
        for kind in ("R_force","logR_force"):
            with self.subTest(kind=kind):
                changed = R+offset if kind=="R_force" else R*np.exp(offset)
                a,b = [ir.fit_distortion(x,self.F,self.s,self.g,kind,.01)
                       for x in (R,changed)]
                np.testing.assert_allclose(a["distortion_coef"],
                    b["distortion_coef"],atol=ATOL,rtol=0)
                self.assertEqual(a["distortion_audit"]["n_groups"],8)
                self.assertEqual(a["distortion_audit"]["centered_design_rank"],2)

    def test_quadratic_recovery(self):
        w = ir.subject_weights(self.s)
        fm,fs = ir.weighted_stats(self.F,w)
        z = (self.F-fm)/fs
        target = .55+.02*self.s+.01*self.g+.025*z+.01*z*z
        for kind,R in (("R_force",target),("logR_force",np.exp(target))):
            m = ir.fit_distortion(R,self.F,self.s,self.g,kind,0.)
            np.testing.assert_allclose(m["distortion_coef"],
                                       [.025,.01],atol=ATOL,rtol=0)
            self.assertLess(m["distortion_audit"]["centered_MSE_after"],ATOL)

    def test_anchor_and_scaling(self):
        w = ir.subject_weights(self.s)
        rm,rs = ir.weighted_stats(self.raw[:,4],w)
        fm,fs = ir.weighted_stats(self.F,w)
        for kind,m in self.models.items():
            with self.subTest(kind=kind):
                self.assertTrue(ir.verify_anchor(m,self.raw,self.F))
                p = ir.predict(m,self.raw,np.full_like(self.F,fm))
                np.testing.assert_array_equal(p["r_corr"],self.raw[:,4])
                np.testing.assert_array_equal(p["applied_distortion"],0.)
                np.testing.assert_array_equal(p["force_distortion"],0.)
                for k,v in (("R_mean",rm),("R_sd",rs),("R_scale",rs),
                            ("force_mean",fm),("force_sd",fs)):
                    self.assertAlmostEqual(m[k],v,places=12)
                self.assertEqual(m["n_parameters"],2 if kind=="no_force" else 4)

    def test_monotonicity(self):
        raw = self.raw.copy()
        raw[:,4] = np.linspace(.2,1.2,len(raw))
        for kind,m in self.models.items():
            with self.subTest(kind=kind):
                for force in (m["force_mean"],.2,2.8):
                    p = ir.predict(m,raw,np.full(len(raw),force))
                    self.assertTrue(np.all(np.diff(p["r_corr"])>=-ATOL))
                    self.assertTrue(np.all(np.diff(p["y"])<=ATOL))
                    self.assertTrue(np.all((p["y"]>=90)&(p["y"]<=100)))
                    self.assertGreaterEqual(m["alpha"],0.)
                    np.testing.assert_array_equal(p["delta"],0.)
                    np.testing.assert_array_equal(p["y"],p["spo2_phys"])

    def test_zero_strength(self):
        ref = ir.predict(self.models["no_force"],self.raw,self.F)
        for kind in ir.KINDS:
            m = self.fit(kind,strength=0.)
            for F in (self.F,self.F[::-1],self.F+1.):
                p = ir.predict(m,self.raw,F)
                np.testing.assert_array_equal(p["r_corr"],self.raw[:,4])
                np.testing.assert_array_equal(p["applied_distortion"],0.)
                np.testing.assert_allclose(p["y"],ref["y"],atol=ATOL,rtol=0)

    def test_json_replay(self):
        for kind,m in self.models.items():
            restored = json.loads(json.dumps(m,allow_nan=False))
            self.assertEqual(restored,m)
            for F in (self.F,np.full_like(self.F,m["force_mean"])):
                p,q = [ir.predict(x,self.raw,F) for x in (m,restored)]
                self.assertEqual(set(p),set(q))
                for k in p:
                    np.testing.assert_array_equal(p[k],q[k])

    def test_gradient_and_optimality(self):
        w = ir.subject_weights(self.s)
        for kind,m in self.models.items():
            Rc = ir.predict(m,self.raw,self.F)["r_corr"]
            z = (Rc-m["R_mean"])/m["R_scale"]
            args = (z,self.y,w,*BOUNDS)
            fun = lambda t: ir.sigmoid_objective(t,*args)[0]
            jac = lambda t: ir.sigmoid_objective(t,*args)[1]
            for theta in (np.array([.2,-.5]),np.array([1.2,.3])):
                self.assertLess(check_grad(fun,jac,theta),1e-6)
            theta = np.array([m["alpha"],m["beta"]])
            pg = ir.projected_gradient(theta,jac(theta),((0.,50.),(-50.,50.)))
            self.assertLessEqual(pg,ir.GRAD_TOL)
            self.assertAlmostEqual(fun(theta),m["sigmoid_audit"]["objective"],places=12)
            a = m["distortion_audit"]
            self.assertLessEqual(a["centered_MSE_after"],a["centered_MSE_before"]+ATOL)
            self.assertLessEqual(a["gradient_inf"],ir.GRAD_TOL)

    def test_split_run_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw,F,y,s,g,ids = fixture()
            np.savez(root/"data.npz",phys_feat_segments=raw.astype(np.float32),
                     contact_force_mean=F.astype(np.float32),
                     SpO2_mean=y.astype(np.float32),Sub=s,row_id=ids)
            split_rows(s,ids).sample(frac=1,random_state=SEED).to_csv(
                root/"splits.csv",index=False)
            pd.DataFrame(dict(row_id=ids,subject=s,data_file=g.astype(str))).to_csv(
                root/"prov.csv",index=False)
            spec = dict(npz="data.npz",splits="splits.csv",bounds=list(BOUNDS))
            (root/"config.json").write_text(json.dumps(dict(datasets={"cf":spec,"wf":spec})))
            out = root/"out"
            subprocess.run([sys.executable,str(ROOT/"run_invariant.py"),
                "--config",str(root/"config.json"),"--prov",str(root/"prov.csv"),
                "--out",str(out)],cwd=ROOT,check=True,timeout=300)
            self.verify_smoke(out,ids,s)

    def verify_smoke(self,out,ids,s):
        read = lambda k: pd.read_csv(out/f"{k}.csv",float_precision="round_trip")
        r,t,v,p,a,tr = map(read,("test_predictions","tuning_results",
            "tuning_inner_person_metrics","selected_params","split_audit",
            "training_person_metrics"))
        self.assertEqual(len(r),2*3*len(ids))
        self.assertEqual(len(t),104)
        self.assertEqual(len(v),312)
        self.assertEqual(len(p),24)
        self.assertEqual(len(a),24)
        self.assertEqual(len(tr),144)
        self.assertTrue(tr.subject.ne(tr.test_subject).all())
        self.assertFalse(r.duplicated(["dataset","model","row_id"]).any())
        for _,x in r.groupby(["dataset","model"]):
            np.testing.assert_array_equal(np.sort(x.row_id),np.sort(ids))
        for k in ("outer_disjoint","inner_disjoint","group_disjoint",
                  "json_replay_verified","neutral_replay_verified"):
            self.assertTrue(a[k].eq(True).all())
        for row in p.itertuples():
            path = out/row.model_path
            self.assertEqual(sha256(path),row.sha256)
            ck = json.loads(path.read_text())
            self.assertFalse(set(ck["train_row_ids"])&set(ck["test_row_ids"]))
            self.assertFalse(set(ck["train_subjects"])&set(ck["test_subjects"]))
            self.assertFalse(set(ck["train_groups"])&set(ck["test_groups"]))
        summary = json.loads((out/"summary.json").read_text())
        self.assertEqual(summary["status"],"pass")
        self.assertEqual(summary["n_inner_fits"],312)
        self.assertEqual(summary["n_models_replayed"],24)
        h = json.loads((out/"hashes.json").read_text())
        for name,digest in h["outputs"].items():
            self.assertEqual(sha256(out/name),digest)
        for ev in h["inputs"].values():
            self.assertEqual(sha256(ev["path"]),ev["sha256"])


if __name__=="__main__":
    unittest.main(verbosity=2)

# Run: python -m unittest test_invariant_r -v
#
# Smoke coverage: two synthetic datasets, four subjects each.
# 104 grid candidates, 312 inner fits, 24 outer refits and JSON replays.
# CF uses person groups; WF uses two recording groups per person.
# Group-offset tests cover additive R and multiplicative log-R offsets.
# Monotonicity is checked while holding force fixed.
# Gradient checks verify the analytic sigmoid objective gradient and
# constrained first-order stationarity, not global optimality.
# No real research data or native neural trainer is required.
# Assumes the latest invariant_r.py and run_invariant.py interfaces.
# Not execution-tested.
