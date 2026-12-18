"""Which index symbols does the Twelve Data plan serve? (report.yml module=probe_td)"""
import json, os, urllib.parse, urllib.request
key = os.environ["TWELVEDATA_API_KEY"]
import time
for s in ["SPX", "GDAXI", "DAX", "NDX", "IXIC", "DJI", "SPY", "QQQ", "EWG", "DAX:XETR", "US500", "DE40", "GER40", "SPX500"]:
    q = urllib.parse.urlencode({"symbol": s, "interval": "1h", "outputsize": 3, "timezone": "America/New_York", "apikey": key})
    try:
        d = json.loads(urllib.request.urlopen(f"https://api.twelvedata.com/time_series?{q}", timeout=20).read())
        print(s, d.get("status"), (d.get("meta") or {}).get("exchange"), (d.get("values") or [{}])[0], d.get("message", "")[:120])
    except Exception as e:
        print(s, "ERR", e)
    time.sleep(8)
