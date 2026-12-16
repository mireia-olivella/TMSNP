"""WSGI entry point for production (e.g. gunicorn behind Apache/nginx on rarevariants.org).

Example:
    TMSNP_DB=/srv/tmsnp/data/tmsnp.sqlite TMSNP_BEHIND_PROXY=1 \
        gunicorn --chdir webapp2027 -w 2 -b 127.0.0.1:8010 wsgi:app

The reverse proxy must forward the sub-path, e.g. for nginx:
    location /TMSNP/ {
        proxy_pass http://127.0.0.1:8010/;
        proxy_set_header X-Forwarded-Prefix /TMSNP;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
"""
from app import app  # noqa: F401
