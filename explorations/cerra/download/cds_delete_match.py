"""Delete OUR queued/running CDS CERRA-Land requests for exactly one given month (YEAR MONTH), created in the last N minutes.
Used only when switching a monthly job to the yearly downloader; never touches multi-month (yearly) or one-day requests.
Credentials from ~/.cdsapirc, never printed. usage: cds_delete_match.py YEAR MONTH MINUTES"""
import os, re, sys, datetime as dt
from ecmwf.datastores import Client
t = open(os.path.expanduser("~/.cdsapirc")).read()
c = Client(url=re.search(r"url:\s*(\S+)", t).group(1), key=re.search(r"key:\s*(\S+)", t).group(1))
Y, M, N = sys.argv[1], sys.argv[2], float(sys.argv[3]); cut = dt.datetime.utcnow() - dt.timedelta(minutes=N)
for j in c.get_jobs(limit=20, sortby="-created").json["jobs"]:
    if j.get("status") not in ("accepted", "running") or dt.datetime.fromisoformat(j["created"][:26]) <= cut: continue
    if j.get("processID") != "reanalysis-cerra-land": continue
    r = c.get_remote(j["jobID"]).json.get("metadata", {}).get("request", {}).get("ids", {})
    if r.get("year") == [Y] and r.get("month") == [M] and len(r.get("day", [])) > 1:
        c.delete(j["jobID"]); print("deleted", j["jobID"][:8], Y, M, j["status"], j["created"][:19], flush=True)
    else:
        print("kept", j["jobID"][:8], r.get("year"), r.get("month"), flush=True)
