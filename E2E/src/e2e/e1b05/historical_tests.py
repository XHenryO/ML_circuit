"""Resolve the historical 2.1.0 installation from its byte-identical offline snapshot."""
def pytest_configure(config):
    from .common import ARCHIVE,historical,check,read,V
    for k,h in read(V/'environment.json')['skill_sha256'].items():check(ARCHIVE/k,h)
    historical.SKILL=ARCHIVE
