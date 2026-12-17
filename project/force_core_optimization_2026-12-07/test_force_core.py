# test_force_core.py
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import force_core as fc
import run_force_core as runner
from extract_r import sha256


def fixture(n_subjects=4, n_rows=12):
    rng = np.random.default_rng(2026)
    s = np.repeat(np.arange(1,n_subjects+1),n_rows)
    n = len(s)
    raw = rng.uniform(0.5,2.,size=(n,5))
    raw[:,4] = rng.uniform(0.45,0.65,n)
    F = np.tile(np.linspace(0.2,2.4,n_rows),n_subjects)
    Rc = raw[:,4]+0.01*np.log(raw[:,0])+0.015*(F-F.mean())
    y = 110.-25.*Rc
    return raw,F,y,s


class TestForceCore(unittest.TestCase):

    def setUp(self):
        self.raw,self.F,self.y,self.s = fixture()

    def fit(self,kind="interaction",lam=1e-3,bounds=None):
        return fc.fit(self.raw,self.F,self.y,self.s,kind,lam,bounds=bounds)

    def test_anchor_all_kinds(self):
        for kind in fc.KINDS:
            with self.subTest(kind=kind):
                m = self.fit(kind)
                p = fc.predict(m,self.raw,np.full(len(self.F),m["F_mean"]))
                np.testing.assert_array_equal(p["force_correction"],0.)
                np.testing.assert_array_equal(p["r_corr_preclip"],p["r_optical"])
                np.testing.assert_array_equal(p["r_corr"],p["r_optical"])
                np.testing.assert_array_equal(p["y"],110.-25.*p["r_corr"])
                np.testing.assert_array_equal(p["delta"],0.)
                self.assertTrue(fc.verify_anchor(m,self.raw,self.F))

    def test_no_force_invariance(self):
        m = self.fit("no_force")
        a = fc.predict(m,self.raw,self.F)
        for F in (self.F+10.,-self.F,np.zeros_like(self.F)):
            b = fc.predict(m,self.raw,F)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k])
        self.assertEqual(m["n_force_parameters"],0)

    def test_parameter_counts(self):
        expected = dict(no_force=6,additive=8,interaction=13,staged=13)
        for kind,n in expected.items():
            self.assertEqual(self.fit(kind)["n_parameters"],n)

    def test_bounds_and_preclip(self):
        m = self.fit(bounds=[90.,100.])
        raw = self.raw.copy()
        raw[:2,4] = [-10.,10.]
        p = fc.predict(m,raw,self.F)
        expected = np.clip(p["r_corr_preclip"],0.4,0.8)
        np.testing.assert_array_equal(p["r_corr"],expected)
        np.testing.assert_array_equal(p["y"],110.-25.*expected)
        np.testing.assert_array_equal(p["clipped"],expected!=p["r_corr_preclip"])
        np.testing.assert_array_equal(
            p["clip_adjustment_R"],expected-p["r_corr_preclip"])
        np.testing.assert_array_equal(
            p["r_corr_preclip"],p["r_optical"]+p["force_correction"])
        self.assertTrue(p["clipped"].any())
        self.assertTrue(np.all((p["y"]>=90.-1e-10)&(p["y"]<=100.+1e-10)))
        self.assertTrue(fc.verify_anchor(m,raw,self.F))

    def test_bounds_do_not_change_fit(self):
        a,b = self.fit(),self.fit(bounds=[90.,100.])
        for k in ("optical_coef","force_coef"):
            np.testing.assert_array_equal(a[k],b[k])
        p,q = [fc.predict(m,self.raw,self.F) for m in (a,b)]
        np.testing.assert_array_equal(p["r_corr_preclip"],q["r_corr_preclip"])
        np.testing.assert_array_equal(p["clip_adjustment_R"],0.)

    def test_json_replay(self):
        for kind in fc.KINDS:
            m = self.fit(kind,bounds=[90.,100.])
            restored = json.loads(json.dumps(runner.jsonable(m),allow_nan=False))
            a = fc.predict(m,self.raw,self.F)
            b = fc.predict(restored,self.raw,self.F)
            for k in a:
                np.testing.assert_array_equal(a[k],b[k],err_msg=k)
            self.assertTrue(fc.verify_anchor(restored,self.raw,self.F))

    def test_staged_optical_equality(self):
        a,b = self.fit("no_force"),self.fit("staged")
        for k in ("optical_coef","optical_mean","optical_scale"):
            np.testing.assert_array_equal(a[k],b[k])
        p,q = [fc.predict(m,self.raw,self.F) for m in (a,b)]
        np.testing.assert_array_equal(p["r_optical"],q["r_optical"])
        self.assertTrue(b["fit_audit"]["optical"]["converged"])
        self.assertTrue(b["fit_audit"]["force"]["converged"])

    def test_subject_weights(self):
        s = np.array([1,2,2,2,3,3])
        w = fc.subject_weights(s)
        self.assertAlmostEqual(w.sum(),1.)
        for person in np.unique(s):
            self.assertAlmostEqual(w[s==person].sum(),1./3.)
        mean,_ = fc.weighted_stats(np.array([1.,4.,4.,4.,7.,7.]),w)
        self.assertAlmostEqual(float(mean),4.)

    def test_subject_replication_invariance(self):
        # Replicating one person's entire trace must not change the fit.
        idx = np.r_[np.arange(len(self.s)),np.tile(np.flatnonzero(self.s==1),4)]
        a = self.fit()
        b = fc.fit(self.raw[idx],self.F[idx],self.y[idx],
                   self.s[idx],"interaction",1e-3)
        for k in ("optical_coef","force_coef","optical_mean","optical_scale"):
            np.testing.assert_allclose(a[k],b[k],atol=1e-7,rtol=0)
        self.assertAlmostEqual(a["F_mean"],b["F_mean"],places=10)

    def test_unpenalized_intercept(self):
        raw = self.raw.copy()
        raw[:,4] = 0.5
        y = np.full(len(raw),110.-25.*0.6)
        m = fc.fit(raw,self.F,y,self.s,"no_force",100.)
        np.testing.assert_allclose(m["optical_coef"][0],0.1,atol=1e-10)
        np.testing.assert_allclose(m["optical_coef"][1:],0.,atol=1e-10)
        np.testing.assert_allclose(fc.predict(m,raw,self.F)["y"],y,atol=1e-10)

    def test_bad_inputs(self):
        args = [self.raw,self.F,self.y,self.s,"additive",1e-3]
        cases = [(0,self.raw[:,:4]),(1,self.F[:-1]),(2,self.y[:-1]),
                 (3,self.s[:-1]),(4,"unknown"),(5,-1.),(5,np.nan)]
        for i,value in cases:
            with self.subTest(argument=i):
                bad = args.copy()
                bad[i] = value
                with self.assertRaises(ValueError):
                    fc.fit(*bad)
        for bounds in ([100,90],[90,90],[90,np.nan],[90],[90,95,100]):
            with self.assertRaises(ValueError):
                fc.fit(*args,bounds=bounds)
        for i in range(4):
            bad = args.copy()
            bad[i] = np.asarray(bad[i],float).copy()
            bad[i].flat[0] = np.nan
            with self.assertRaises(ValueError):
                fc.fit(*bad)


def saved_split_rows(subject,ids):
    records = []
    for fold,held in enumerate(np.unique(subject),1):
        others = np.unique(subject[subject!=held])

        def add(mask,role,k):
            records.extend(dict(
                seed=2026,Fold=fold,test_subject=int(held),
                inner_fold=k,role=role,row_id=int(r),subject=int(s))
                for r,s in zip(ids[mask],subject[mask]))

        add(subject!=held,"outer_train",0)
        add(subject==held,"outer_test",0)
        for k,val in enumerate(np.array_split(others,3),1):
            add((subject!=held)&~np.isin(subject,val),"inner_train",k)
            add(np.isin(subject,val),"inner_val",k)
    return pd.DataFrame(records)


class TestNestedRun(unittest.TestCase):

    def test_saved_split_smoke(self):
        raw,F,y,s = fixture(n_subjects=4,n_rows=12)
        # Noncontiguous IDs test row-ID lookup rather than positional indexing.
        ids = 100+3*np.arange(len(y))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/"data.npz",phys_feat_segments=raw.astype(np.float32),
                     contact_force_mean=F.astype(np.float32),
                     SpO2_mean=y.astype(np.float32),Sub=s,row_id=ids)
            splits = saved_split_rows(s,ids)
            splits.to_csv(root/"splits.csv",index=False)
            cfg = dict(datasets=dict(synthetic=dict(
                npz="data.npz",splits="splits.csv",bounds=[90.,100.])))
            (root/"config.json").write_text(json.dumps(cfg))
            out = root/"results"
            result = subprocess.run(
                [sys.executable,str(Path(runner.__file__).resolve()),
                 "--config",str(root/"config.json"),"--out",str(out)],
                capture_output=True,text=True,timeout=120)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.verify_run(out,raw,F,y,s,ids,splits)

    def verify_run(self,out,raw,F,y,s,ids,splits):
        def read(name):
            return pd.read_csv(out/f"{name}.csv",float_precision="round_trip")

        p = read("predictions")
        test,train = read("test_predictions"),read("train_predictions")
        selected,tuning = read("selected_params"),read("tuning_results")
        inner,audit = read("tuning_inner_person_metrics"),read("split_audit")
        n,k = len(y),len(fc.KINDS)
        folds = len(np.unique(s))
        self.assertEqual(len(selected),folds*k)
        self.assertEqual(len(tuning),folds*k*4)
        self.assertEqual(len(inner),folds*k*4*(folds-1))
        self.assertEqual(len(audit),folds*k)
        self.assertEqual(len(test),n*k)
        self.assertEqual(len(train),n*k*(folds-1))
        self.assertEqual(len(p),len(test)+len(train))
        self.assertEqual(set(p.seed),{2026})
        self.assertEqual(set(p.model),set(fc.KINDS))
        self.assertEqual(set(tuning.lam),set(runner.LAMBDAS))
        self.assertFalse(p.duplicated(["model","Fold","split","row_id"]).any())

        for col in ("outer_disjoint","inner_disjoint","inner_coverage",
                    "anchor_verified","zero_delta_verified","train_only_fit"):
            self.assertTrue(audit[col].all())

        np.testing.assert_array_equal(p.delta,0.)
        np.testing.assert_array_equal(p.neutral_force_correction,0.)
        np.testing.assert_array_equal(p.y_hat,110.-25.*p.r_corr)
        np.testing.assert_array_equal(p.neutral_y_hat,110.-25.*p.neutral_r_corr)
        self.assertTrue(p.y_hat.between(90.-1e-10,100.+1e-10).all())

        exact_y = y.astype(np.float32).astype(float)
        lookup = pd.Series(np.arange(n),index=ids)
        np.testing.assert_array_equal(p.y_true,exact_y[lookup.loc[p.row_id]])
        np.testing.assert_array_equal(p.error,p.y_hat-p.y_true)

        for _,g in test.groupby("model"):
            np.testing.assert_array_equal(np.sort(g.row_id),np.sort(ids))

        for r in selected.itertuples():
            self.verify_checkpoint(out,r,p,raw,F,ids,splits,tuning,inner)

        summary = json.loads((out/"summary.json").read_text())
        self.assertEqual(summary["status"],"pass")
        self.assertEqual(summary["n_repeated_seed_fits"],0)
        self.assertEqual(summary["n_refits"],folds*k)
        self.assertEqual(summary["n_inner_fits"],folds*k*4*3)
        self.assertTrue(summary["split_checks_passed"])

        manifest = json.loads((out/"hashes.json").read_text())
        for name,digest in manifest["outputs"].items():
            self.assertEqual(sha256(out/name),digest)
        for ev in manifest["inputs"].values():
            self.assertEqual(sha256(ev["path"]),ev["sha256"])

    def verify_checkpoint(self,out,r,p,raw,F,ids,splits,tuning,inner):
        path = out/r.model_path
        self.assertEqual(sha256(path),r.sha256)
        ckpt = json.loads(path.read_text())
        m = ckpt["model"]
        self.assertEqual(m["bounds"],[90.,100.])
        self.assertEqual(m["kind"],r.model)
        g = p[p.model.eq(r.model)&p.Fold.eq(r.Fold)]
        saved = splits[splits.Fold.eq(r.Fold)]
        for role in ("train","test"):
            expected = saved.loc[saved.role.eq("outer_"+role),"row_id"]
            actual = g.loc[g.split.eq(role),"row_id"]
            np.testing.assert_array_equal(np.sort(actual),np.sort(expected))
            np.testing.assert_array_equal(
                np.sort(ckpt[role+"_row_ids"]),np.sort(expected))

        self.assertFalse(set(ckpt["train_row_ids"])&set(ckpt["test_row_ids"]))
        idx = pd.Series(np.arange(len(ids)),index=ids).loc[g.row_id].to_numpy()
        x = raw.astype(np.float32).astype(float)[idx]
        f = F.astype(np.float32).astype(float)[idx]
        natural = fc.predict(m,x,f)
        neutral = fc.predict(m,x,np.full(len(idx),m["F_mean"]))
        for pred,col in ((natural,"y_hat"),(neutral,"neutral_y_hat")):
            np.testing.assert_allclose(pred["y"],g[col],atol=1e-10,rtol=0)

        t = tuning[tuning.model.eq(r.model)&tuning.Fold.eq(r.Fold)]
        v = inner[inner.model.eq(r.model)&inner.Fold.eq(r.Fold)]
        for lam,h in v.groupby("lam"):
            self.assertFalse(h.subject.duplicated().any())
            self.assertNotIn(r.test_subject,set(h.subject))
            score = t.loc[t.lam.eq(lam),"val_MAE"].iloc[0]
            self.assertAlmostEqual(score,h.MAE.mean(),places=10)
        best = t.sort_values(["val_MAE","lam"],ascending=[True,False]).iloc[0]
        self.assertEqual(r.lam,best.lam)

    def test_split_leakage_rejected(self):
        raw,F,y,s = fixture()
        ids = np.arange(len(y))
        d = saved_split_rows(s,ids)
        # Move an inner-validation row into inner training.
        idx = d.index[d.role.eq("inner_val")][0]
        d.loc[idx,"role"] = "inner_train"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad_splits.csv"
            d.to_csv(path,index=False)
            data = raw,F,y,s,ids
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                runner.folds(runner.load_splits(path,data),data)


if __name__=="__main__":
    unittest.main(verbosity=2)

# Run: python -m unittest test_force_core -v
#
# Smoke-test expected coverage:
# 4 subjects × 4 models = 16 outer refits.
# 16 × 4 lambdas = 64 tuning candidates.
# 64 × 3 inner folds = 192 inner fits.
# 192 outer-test predictions and 576 outer-train predictions.
#
# All data and saved splits are synthetic.
# Temporary files are automatically removed.
# Requires latest bounds patches in force_core.py and run_force_core.py.
# JSON replay uses exact equality for identical batches and numerical
# tolerance for predictions replayed in differently sized batches.
# Tests are not execution-verified.

