"""Delete OUR queued/running CDS requests created in the last N minutes (used once, when restarting the precipitation
job between months). Credentials read from ~/.cdsapirc, never printed."""
import os, re, sys, datetime as dt
from ecmwf.datastores import Client
t = open(os.path.expanduser("~/.cdsapirc")).read()
c = Client(url=re.search(r"url:\s*(\S+)", t).group(1), key=re.search(r"key:\s*(\S+)", t).group(1))
cut = dt.datetime.utcnow() - dt.timedelta(minutes=float(sys.argv[1]))
for j in c.get_jobs(limit=10, sortby="-created").json["jobs"]:
    if j.get("status") in ("accepted", "running") and dt.datetime.fromisoformat(j["created"][:26]) > cut:
        days = c.get_remote(j["jobID"]).json.get("metadata", {}).get("request", {}).get("ids", {}).get("day", [])
        if len(days) < 2: print("kept (probe)", j["jobID"], flush=True); continue  # never delete the one-day probe
        c.delete(j["jobID"]); print("deleted", j["jobID"], j["status"], j["created"], flush=True)
