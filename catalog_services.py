"""Bounded, independent catalog requests and in-session failover.

No Qt or mutable astroquery singleton is used here. SIMBAD's synchronous TAP
interface is queried directly to bound connection/read timeouts and avoid
schema introspection (which otherwise makes multiple network calls per target).
"""
from collections import OrderedDict
from io import BytesIO
from threading import Lock
from time import monotonic
from urllib.parse import quote
import logging

import requests
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

log = logging.getLogger(__name__)
SIMBAD_HOSTS = ("simbad.cds.unistra.fr", "simbad.harvard.edu", "simbad.idia.ac.za")
VIZIER_HOSTS = ("vizier.cds.unistra.fr", "vizier.cfa.harvard.edu", "vizier.idia.ac.za")
TIMEOUT = (4, 10)
COOLDOWN = 60
_lock = Lock()
_unavailable_until = {}
_preferred = {}
_cache = OrderedDict()
CACHE_TTL = 3600
CACHE_LIMIT = 256


class CatalogUnavailable(RuntimeError):
    pass


def _try_mirrors(service, hosts, operation):
    """Skip temporarily unhealthy mirrors; retry on a healthy alternative."""
    now = monotonic()
    with _lock:
        preferred = _preferred.get(service)
        ordered = sorted(hosts, key=lambda host: host != preferred)
        ready = [host for host in ordered if _unavailable_until.get(host, 0) <= now]
    # Do not poison a whole batch with repeated timeouts while all mirrors fail.
    if not ready:
        raise CatalogUnavailable(f"{service}: all mirrors temporarily unavailable; retry in a minute.")
    errors = []
    for host in ready:
        try:
            result = operation(host)
        except Exception as exc:
            errors.append(f"{host}: {type(exc).__name__}")
            log.warning("%s request failed at %s: %s", service, host, exc)
            # Invalid ADQL is not an outage. Other query forms must remain usable.
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status not in (400, 422) and isinstance(exc, (requests.RequestException, OSError)):
                with _lock:
                    _unavailable_until[host] = monotonic() + COOLDOWN
            continue
        with _lock:
            _preferred[service] = host
            _unavailable_until.pop(host, None)
        return result
    raise CatalogUnavailable(f"{service} unavailable ({'; '.join(errors)}).")


def query_tap(adql):
    def request(host):
        result = requests.post(f"https://{host}/simbad/sim-tap/sync",
                               data={"REQUEST": "doQuery", "LANG": "ADQL",
                                     "FORMAT": "votable", "QUERY": adql},
                               timeout=TIMEOUT)
        result.raise_for_status()
        # TAP can return HTTP 200 with an error VOTable. Table.read raises
        # when no table is present instead of treating it as an empty result.
        return Table.read(BytesIO(result.content), format="votable")
    return _try_mirrors("SIMBAD", SIMBAD_HOSTS, request)


def _literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def _cached(key, fetch):
    with _lock:
        hit = _cache.get(key)
        if hit and monotonic() - hit[0] < CACHE_TTL:
            _cache.move_to_end(key)
            return hit[1]
    result = fetch()
    # Never cache failures or empty results, which may be temporary.
    if result is not None and len(result):
        with _lock:
            _cache[key] = (monotonic(), result)
            _cache.move_to_end(key)
            while len(_cache) > CACHE_LIMIT:
                _cache.popitem(last=False)
    return result


class SimbadService:
    query_tap = staticmethod(query_tap)

    def query_object(self, name):
        def fetch():
            where = f" FROM basic AS b JOIN ident AS i ON b.oid=i.oidref WHERE i.id={_literal(name)}"
            try:
                return query_tap("SELECT TOP 1 b.main_id,b.ra,b.dec,f.V AS V FROM basic AS b "
                                 "JOIN ident AS i ON b.oid=i.oidref "
                                 "LEFT OUTER JOIN allfluxes AS f ON b.oid=f.oidref "
                                 f"WHERE i.id={_literal(name)}")
            except CatalogUnavailable:
                # Coordinates must not depend on a photometry column/schema.
                return query_tap("SELECT TOP 1 b.main_id,b.ra,b.dec" + where)
        return _cached(("object", name.casefold()), fetch)

    def query_objectids(self, name):
        return _cached(("ids", name.casefold()), lambda: query_tap(
            "SELECT TOP 200 ident.id FROM ident AS id_typed JOIN ident USING(oidref) "
            f"WHERE id_typed.id={_literal(name)}"))

    def query_region(self, coord, radius):
        ra, dec, rad = float(coord.icrs.ra.deg), float(coord.icrs.dec.deg), float(radius.to_value(u.deg))
        region = (f" FROM basic AS b WHERE 1=CONTAINS(POINT('ICRS',b.ra,b.dec),"
                  f"CIRCLE('ICRS',{ra},{dec},{rad}))")
        order = f" ORDER BY DISTANCE(POINT('ICRS',b.ra,b.dec),POINT('ICRS',{ra},{dec}))"
        try:
            return query_tap("SELECT TOP 100 b.main_id,b.ra,b.dec,f.V AS V" +
                             region.replace(" FROM basic AS b", " FROM basic AS b LEFT OUTER JOIN allfluxes AS f ON b.oid=f.oidref") + order)
        except CatalogUnavailable:
            return query_tap("SELECT TOP 100 b.main_id,b.ra,b.dec" + region + order)


class VizierService:
    def query_region(self, coord, *, radius, catalog):
        from astroquery.vizier import Vizier
        def query(host):
            client = Vizier(columns=["*"], row_limit=200, timeout=10, vizier_server=host)
            return client.query_region(coord, radius=radius, catalog=catalog)
        return _try_mirrors("VizieR", VIZIER_HOSTS, query)


def sesame_coordinates(name):
    """Independent Sesame fallback (SIMBAD/NED/VizieR) with bounded requests."""
    import re
    urls = ("https://cds.unistra.fr/cgi-bin/nph-sesame/SNV?",
            "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/SNV?")
    for url in urls:
        with _lock:
            if _unavailable_until.get(url, 0) > monotonic():
                continue
        try:
            response = requests.get(url + quote(name, safe=""), timeout=TIMEOUT)
            response.raise_for_status()
            match = re.search(r"^%J\s+([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)",
                              response.text, re.MULTILINE)
            if match:
                return SkyCoord(float(match[1]), float(match[2]), unit="deg", frame="icrs")
        except (requests.RequestException, ValueError) as exc:
            log.warning("Sesame fallback failed: %s", exc)
            if isinstance(exc, requests.RequestException):
                with _lock:
                    _unavailable_until[url] = monotonic() + COOLDOWN
    raise CatalogUnavailable("Name not found or name services unavailable; enter RA/Dec directly.")
