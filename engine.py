"""Cohort churn risk estimation with deterministic model and human-reviewed retention plans."""
from decimal import Decimal
from functools import lru_cache
import csv,io,re
import numpy as np
from common import required,identifier,whole,train_logistic,sigmoid,tier,pct,result

FEATURES=["Usage decline","Days inactive","Support tickets","Failed payments","Short tenure"]
SAMPLE=[
    ["DEMO-ACCT-101",249,4,28,23,5,2,3],
    ["DEMO-ACCT-102",129,16,32,14,3,1,11],
    ["DEMO-ACCT-103",499,35,32,1,0,0,28],
    ["DEMO-ACCT-104",349,2,21,28,3,3,5],
    ["DEMO-ACCT-105",89,14,16,3,1,0,7],
]
CLEAN=[["DEMO-ACCT-201",99,24,22,1,0,0,16],["DEMO-ACCT-202",199,18,18,2,0,0,24]]

def features(last,prior,inactive,tickets,failed,tenure):
    decline=(prior-last)/max(prior,1) if prior else (-1 if last else 0)
    return np.clip(np.array([decline,inactive/30,tickets/5,failed/3,1/(1+tenure/6)]),[-1,0,0,0,0],[1,3,4,4,1])

@lru_cache(maxsize=1)
def model():
    rng=np.random.default_rng(3102);x=[];y=[]
    for _ in range(3200):
        prior=int(rng.integers(1,70));last=max(0,int(prior*rng.uniform(.03,1.4)))
        inactive=int(rng.integers(0,45));tickets=int(rng.poisson(1.7));failed=int(rng.binomial(3,.27));tenure=int(rng.integers(1,37))
        f=features(last,prior,inactive,tickets,failed,tenure)
        p=sigmoid(-3.65+f@np.array([2.6,2.,1.30,1.8,1.2]))
        x.append(f);y.append(int(rng.random()<p))
    return train_logistic(x,y)

def money_cents(v):
    if not re.fullmatch(r"\d{1,7}(?:\.\d{1,2})?",v):
        raise ValueError("MRR must be a nonnegative USD value with up to 2 decimals")
    return int(Decimal(v)*100)

def usd(cents):return f"${Decimal(cents)/100:,.2f}"

def parse(d):
    rows=[];seen=set()
    try:
        for row in csv.reader(io.StringIO(required(d,"accounts")),strict=True):
            if not row or not any(v.strip() for v in row):continue
            if len(row)!=8:raise ValueError("Each account needs 8 columns: ID, MRR, recent sessions, prior sessions, inactive days, tickets, failed payments, tenure")
            row=[v.strip() for v in row]
            ident=identifier(row[0])
            if ident in seen:raise ValueError("Duplicate fictional account ID: "+ident)
            seen.add(ident)
            vals=[whole(v,k,0,hi) for v,k,hi in zip(row[2:],["Recent sessions","Prior sessions","Inactive days","Support tickets","Failed payments","Tenure months"],[10000,10000,365,100,50,240])]
            rows.append((ident,money_cents(row[1]),*vals))
            if len(rows)>20:raise ValueError("Maximum 20 fictional accounts")
    except csv.Error as exc:raise ValueError("Malformed CSV") from exc
    if not rows:raise ValueError("Provide at least one fictional account")
    return rows

def recommendation(level,driver):
    if level=="Low":return "Routine check-in; monitor engagement"
    return {"Usage decline":"Draft product adoption check-in","Days inactive":"Draft re-engagement check-in","Support tickets":"Review unresolved support friction","Failed payments":"Review billing support options","Short tenure":"Draft onboarding assistance"}[driver]

def run(d):
    accounts=parse(d);m=model();out=[]
    for ident,mrr,last,prior,inactive,tickets,failed,tenure in accounts:
        f=features(last,prior,inactive,tickets,failed,tenure)
        score,contrib=m.predict(f);level=tier(score)
        top=FEATURES[int(np.argmax(contrib))]
        out.append(dict(id=ident,mrr_cents=mrr,risk_score=round(score,5),risk_tier=level,driver=top,
                        recommendation=recommendation(level,top),usage_change=f"{(last-prior)/prior*100:+.0f}%" if prior else "No prior usage",
                        drivers=[{"label":k,"contribution":round(float(v),3)} for k,v in sorted(zip(FEATURES,contrib),key=lambda pair:-pair[1])]))
    out.sort(key=lambda x:(-x["risk_score"],x["id"]))
    counts={k:sum(x["risk_tier"]==k for x in out) for k in ["High","Moderate","Low"]}
    high_mrr=sum(x["mrr_cents"] for x in out if x["risk_tier"]=="High")
    total=sum(x["mrr_cents"] for x in out)
    review=[x for x in out if x["risk_tier"]!="Low"]
    tasks=[{"title":x["id"]+": "+x["recommendation"],"owner":"Customer success reviewer","state":"Pending review"} for x in (review or out[:1])]
    return result("Customer retention risk review","Rank fictional accounts by model score, examine contributing signals, and record a local retention review. No messages, discounts or account changes are sent.",
                  [["Accounts reviewed",str(len(out))],["High-risk accounts",str(counts["High"])],["High-risk MRR",usd(high_mrr)]],
                  [["Cohort MRR",usd(total)],["Moderate-risk accounts",str(counts["Moderate"])],["Low-risk accounts",str(counts["Low"])],["Top priority",out[0]["id"]+" · "+pct(out[0]["risk_score"])],["MRR interpretation","Monthly recurring revenue of flagged accounts, not predicted loss"]],
                  ["Validate fictional cohort","Score each account & explain signals","Prepare retention review"],"Retention review required" if review else "Routine monitoring plan",["Record retention review plan"],
                  {"kind":"method","label":"Fitted logistic regression","detail":"Model trained on generated 30-day churn outcomes; scores are not validated on real customers.","validation":m.validation},
                  table={"title":"Ranked retention queue","headers":["Account","Demo risk","Tier","MRR","Usage change","Top model signal","Suggested action"],"rows":[[x["id"],pct(x["risk_score"]),x["risk_tier"],usd(x["mrr_cents"]),x["usage_change"],x["driver"],x["recommendation"]] for x in out]},
                  bars={"title":"Account risk distribution","items":[{"label":k,"value":v,"suffix":" accounts"} for k,v in counts.items()]},
                  accounts=out,counts=counts,high_risk_mrr_cents=high_mrr,total_mrr_cents=total,tasks=tasks)

def transition(r,action):
    if action!="Record retention review plan":raise ValueError("Unsupported action")
    r.update(title="Retention review recorded",status="Review plan recorded (demo)",summary="The proposed actions were recorded in local history. No customer outreach or account changes occurred.",actions=[])
    r["tasks"]=[dict(t,state="Recorded (demo)") for t in r["tasks"]]
    return r
