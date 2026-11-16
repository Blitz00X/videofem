# VideoFEM MVP — 1 Kasım 2026

Kullanıcı önceki altı adımlı MVP önerisinden sonra burada geliştirmeye başlanmasını istedi.
Yerel çalışan Python uygulaması: video karelerini tarayıcıda çıkar; seçili karede dört
köşe kaydet; ölçülmüş en/boy/kalınlıkla dikdörtgen 3B katı oluştur; malzeme ve üst yüzey
toplam yükünü al; alt yüzeyi sabitle; gerçek lineer elastik FEM çöz; renkli sonuçları göster.
Fotoğraf köşeleri görsel kayıt içindir: perspektiften otomatik metrik 3B çıkarımı yoktur.
Video sunucuya yüklenmez; tarayıcıda kalır. Çatlak, açıklık ve tam bina bu sürümde yoktur.

## Implementation plan
> For agentic workers: execute inline task-by-task with red/green verification.

Goal: one downloadable runnable MVP, not another plan-only package.
Architecture: standard-library localhost HTTP server, NumPy/SciPy 3D tetra FEM,
offline vanilla JavaScript Canvas UI. No API key, CDN, GPU or paid service.
Spec: this document plus preceding user-approved MVP scope.

Global constraints: SI backend; UI m/MPa/kN; isotropic small-strain static 3D elasticity;
linear 4-node tetrahedra; fixed bottom; uniform traction on top and optional gravity;
stress is volume-weighted nodal display average, not a concrete failure criterion.

Review focus: invalid/NaN/oversized inputs; correct total force; stale UI results;
video seek/export failures; offline startup/reproducibility.

### Task 1 — Numerical core
Files: fem.py, tests/test_fem.py. Interface solve(dict)->JSON-safe dict.
- [ ] Write/run failing tests: axial nu=0 exact extension, reaction balance, gravity,
  mesh volume, linear force/E scaling, rigid-body invariance of element.
- [ ] Implement structured six-tetra-per-brick mesh, B/D assembly, sparse solution,
  reaction/moment/residual, surface triangles and stress/displacement arrays.
- [ ] Verify unittest suite; record actual tolerance/errors.

### Task 2 — Local transport
Files: app.py, tests/test_api.py. GET /, /app.js, /style.css, /api/health;
POST /api/solve JSON. Body and mesh limits; server bound to loopback.
- [ ] Write/run failing live HTTP tests (success, invalid JSON, invalid physics).
- [ ] Implement safe routing and JSON errors; run full suite.

### Task 3 — Demo interface and delivery
Files: web/*, README.md, requirements.txt, run.sh, examples/demo.json.
- [ ] Implement video frame selection, corner records, parameters, rotating 3D mesh,
  color legend, displacement amplification, result invalidation and export.
- [ ] Check JavaScript syntax; perform browser test if browser available.
- [ ] Run complete tests, launch local HTTP smoke test, package and save ZIP.

## Decisions
Native Python implementation replaces uninstalled CalculiX/Gmsh for this MVP.
C3D4 can be stiff in bending; no claim of bending convergence without mesh study.
Depth mesh >=2 cells and bounded resolution; no automatic reconstruction claim.
No physical experiment or independent commercial-solver comparison available yet.
