import unittest, os, tempfile, json
from pathlib import Path
from fastapi.testclient import TestClient
from app import app, CONFIG
from engine import run

class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.old=os.environ.get("DEMO_DB")
        os.environ["DEMO_DB"]=str(Path(self.tmp.name)/"test.sqlite3")
        self.client=TestClient(app)
        self.sample=CONFIG["sample"].copy()
        self.clean=json.loads((Path(__file__).parents[1]/"examples/clean.json").read_text())
    def tearDown(self):
        self.client.close()
        if self.old is None:os.environ.pop("DEMO_DB",None)
        else:os.environ["DEMO_DB"]=self.old
        self.tmp.cleanup()
    def create(self,data=None):
        response=self.client.post("/api/runs",json=data if data is not None else self.sample)
        self.assertEqual(response.status_code,201,response.text[:300])
        return response.json()
    def act(self,r,action):
        return self.client.post("/api/runs/"+r["id"]+"/action",json={"action":action})
    def test_health_config_home(self):
        self.assertEqual(self.client.get("/health").json()["status"],"ok")
        self.assertEqual(self.client.get("/api/config").json()["sample"],self.sample)
        self.assertEqual(self.client.get("/").status_code,200)
    def test_sample_review_export_history(self):
        r=self.create()
        self.assertTrue(r["actions"])
        self.assertTrue(r["table"]["rows"])
        self.assertEqual(self.act(r,"Unsafe action").status_code,409)
        action=r["actions"][0]
        accepted=self.act(r,action)
        self.assertEqual(accepted.status_code,200)
        result=accepted.json()
        self.assertNotEqual(result["status"],r["status"])
        self.assertEqual(result["actions"],[])
        self.assertEqual(self.act(r,action).status_code,409)
        self.assertEqual(self.client.get("/api/runs").json()[0]["status"],result["status"])
        response=self.client.get("/api/runs/"+r["id"]+"/download")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["id"],r["id"])
        self.assertIn("attachment",response.headers["content-disposition"])
    def test_invalid_input_and_missing_run(self):
        self.assertEqual(self.client.post("/api/runs",json={}).status_code,422)
        self.assertEqual(self.client.get("/api/runs/missing/download").status_code,404)
        self.assertEqual(self.client.post("/api/runs/missing/action",json={"action":"x"}).status_code,404)
    def test_mixed_cohort_ranking_and_mrr(self):
        r=run(self.sample)
        self.assertEqual(r["counts"],{"High":2,"Moderate":1,"Low":2})
        self.assertEqual(r["high_risk_mrr_cents"],59800)
        self.assertEqual(r["total_mrr_cents"],131500)
        self.assertEqual(len(r["accounts"]),5)
        scores=[x["risk_score"] for x in r["accounts"]]
        self.assertEqual(scores,sorted(scores,reverse=True))
        self.assertEqual(len(r["accounts"][0]["drivers"]),5)
    def test_healthy_cohort(self):
        r=run(self.clean)
        self.assertEqual(r["status"],"Routine monitoring plan")
        self.assertEqual(r["counts"]["Low"],2)
        self.assertEqual(r["high_risk_mrr_cents"],0)
    def test_fitted_score_behavior(self):
        from engine import model
        m=model()
        self.assertEqual(m.validation["training_rows"],2560)
        self.assertEqual(m.validation["synthetic_holdout_rows"],640)
        self.assertTrue(0<=m.validation["synthetic_holdout_brier"]<=1)
        low=run({"accounts":"DEMO-X,100,30,30,0,0,0,12"})["accounts"][0]
        high=run({"accounts":"DEMO-X,100,0,30,30,5,3,12"})["accounts"][0]
        self.assertLess(low["risk_score"],high["risk_score"])
    def test_money_is_not_a_model_feature(self):
        a=run({"accounts":"DEMO-A,100.02,1,30,30,5,3,2"})
        b=run({"accounts":"DEMO-A,200.03,1,30,30,5,3,2"})
        self.assertEqual(a["accounts"][0]["risk_score"],b["accounts"][0]["risk_score"])
        self.assertEqual(a["high_risk_mrr_cents"],10002)
        self.assertEqual(b["high_risk_mrr_cents"],20003)
    def test_invalid_and_duplicate_ids(self):
        valid="DEMO-A,99,1,30,30,5,3,2"
        for invalid in [valid+"\n"+valid,"REAL-A,99,1,30,30,5,3,2","DEMO-A,99.001,1,30,30,5,3,2","DEMO-A,99,-1,30,30,5,3,2","DEMO-A,99,1,30,30,5,3","DEMO-A,NaN,1,30,30,5,3,2"]:
            self.assertEqual(self.client.post("/api/runs",json={"accounts":invalid}).status_code,422)
    def test_review_preserves_data(self):
        r=self.create()
        reviewed=self.act(r,"Record retention review plan").json()
        self.assertEqual(reviewed["accounts"],r["accounts"])
        self.assertTrue(all(t["state"]=="Recorded (demo)" for t in reviewed["tasks"]))
