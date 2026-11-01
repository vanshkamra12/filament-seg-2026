"""Which public GONG H-alpha endpoints are reachable from a Kaggle session? (connectivity probe)"""
import subprocess, sys, time
import requests
URLS = [
    "https://gong2.nso.edu/HA/hag/201406/20140609/",
    "http://gong2.nso.edu/HA/hag/201406/20140609/",
    "https://gong.nso.edu/data/HA/",
    "https://nispdata.nso.edu/ftp/HA/haf/201406/20140609/",
    "http://nispdata.nso.edu/ftp/HA/haf/201406/20140609/",
    "https://gong.nso.edu/",
    "https://www.nso.edu/",
    "https://vso.nso.edu/",
    "https://sdac.virtualsolar.org/",
]
for u in URLS:
    t = time.time()
    try:
        r = requests.get(u, timeout=20)
        print(f"{r.status_code} {len(r.content):>9d}B {time.time()-t:5.1f}s {u}  {r.text[:150]!r}", flush=True)
    except Exception as e:
        print(f"FAIL {time.time()-t:5.1f}s {u} {type(e).__name__}", flush=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sunpy[net]", "zeep", "drms"], check=False)
try:
    from sunpy.net import Fido, attrs as a
    res = Fido.search(a.Time("2014-06-09 19:50", "2014-06-09 20:10"), a.Instrument("GONG"), a.Physobs("intensity"), a.Wavelength(6562.8 * a.u.AA if hasattr(a, "u") else 6562.8))
    print("VSO search:", res)
except Exception as e:
    print("VSO search failed:", repr(e)[:400])
    try:
        import astropy.units as u
        from sunpy.net import Fido, attrs as a
        res = Fido.search(a.Time("2014-06-09 19:50", "2014-06-09 20:10"), a.Instrument("GONG"), a.Wavelength(6562 * u.AA, 6564 * u.AA))
        print("VSO search (2):", res)
        if len(res[0]):
            f = Fido.fetch(res[0][:1], path="/kaggle/working/{file}")
            print("fetched:", f)
    except Exception as e2:
        print("VSO search (2) failed:", repr(e2)[:400])
