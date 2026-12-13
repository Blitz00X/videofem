# videofem-api (quilt-vps)

`app.py` + recon işçisi tek konteynerde. Statik site `videofem-twin`'de kalır; ön Caddy
(`qpa-caddy`) `/api/*` isteklerini `videofem-api:8000`'e yollar.

```bash
cd ~/apps/videofem
git -C repo pull
cp repo/deploy/recon-api/compose.api.yaml .
mkdir -p recon-jobs recon-models && sudo chown 1000:1000 recon-jobs recon-models
sudo docker compose -f compose.api.yaml up -d --build
```

Ön Caddy (`~/apps/quilt-pattern-draft-auditor/Caddyfile`, videofem bloğu, catch-all `handle`'dan önce):

```
	handle /api/recon/* {
		request_body {
			max_size 16MB
		}
		reverse_proxy videofem-api:8000
	}
```
