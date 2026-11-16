"""Small-strain 3D isotropic elasticity using linear tetrahedral elements.

Engineering strain order xx, yy, zz, xy, yz, xz. SI throughout.
Educational MVP, not a structural certification tool.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import time
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve


def finite_number(v, name):
    if isinstance(v,bool) or not isinstance(v,(float,int)):
        raise ValueError(f'{name}: sonlu bir sayı girin.')
    try:
        v=float(v)
    except (ValueError,OverflowError) as exc:
        raise ValueError(f'{name}: sayı çok büyük.') from exc
    if not math.isfinite(v):
        raise ValueError(f'{name}: sonlu bir sayı girin.')
    return v


def validate(p):
    if not isinstance(p, dict):
        raise ValueError('Girdiler JSON nesnesi olmalı.')
    out = {}
    for name in ('width', 'height', 'thickness', 'young', 'poisson', 'density'):
        out[name] = finite_number(p.get(name),name)
    if not all(.001 <= out[n] <= 100 for n in ('width', 'height', 'thickness')):
        raise ValueError('Her boyut 0.001–100 metre arasında olmalı.')
    if not 1000 <= out['young'] <= 1e14:
        raise ValueError('Elastisite modülü 1000–1e14 Pa arasında olmalı.')
    if not -0.95 < out['poisson'] < .49:
        raise ValueError('Bu eleman için -0.95 < Poisson < 0.49 olmalı.')
    if not 0 <= out['density'] <= 100000:
        raise ValueError('Yoğunluk 0–100000 kg/m³ arasında olmalı.')
    for n, upper in [('nx',24), ('ny',32), ('nz',8)]:
        v = p.get(n)
        if type(v) is not int or not 2 <= v <= upper:
            raise ValueError(f'{n}: 2–{upper} arasında tam sayı olmalı.')
        out[n] = v
    if out['nx'] * out['ny'] * out['nz'] > 1200:
        raise ValueError('En fazla 1200 hacim hücresi (7200 tetra) seçilebilir.')
    if type(p.get('gravity')) is not bool:
        raise ValueError('gravity alanı true/false olmalı.')
    out['gravity'] = p['gravity']
    if out['gravity'] and out['density'] <= 0:
        raise ValueError('Öz ağırlık için pozitif yoğunluk gerekli.')
    f = p.get('force')
    if not isinstance(f, list) or len(f) != 3:
        raise ValueError('force: üç sonlu kuvvet bileşeni gerekli (N; |F| ≤ 1e9).')
    out['force'] = [finite_number(v,'force') for v in f]
    if any(abs(v)>1e9 for v in out['force']):
        raise ValueError('Her kuvvet bileşeni için |F| ≤ 1e9 N olmalı.')
    sizes = [out['width']/out['nx'],out['height']/out['ny'],out['thickness']/out['nz']]
    if max(sizes)/min(sizes) > 1000:
        raise ValueError('Eleman boyut oranı çok büyük; boyutları/ağı düzeltin.')
    return out


def mesh(width, height, thickness, nx, ny, nz):
    xyz = np.array([[x,y,z] for y in np.linspace(0,height,ny+1)
                    for z in np.linspace(0,thickness,nz+1)
                    for x in np.linspace(0,width,nx+1)])
    def idx(i,j,k):
        return (j*(nz+1)+k)*(nx+1)+i
    tets = []
    for j in range(ny):
        for k in range(nz):
            for i in range(nx):
                a, b = idx(i,j,k), idx(i+1,j+1,k+1)
                ring = [idx(i+1,j,k),idx(i+1,j+1,k),idx(i,j+1,k),
                        idx(i,j+1,k+1),idx(i,j,k+1),idx(i+1,j,k+1)]
                for n in range(6):
                    tets.append([a,ring[n],ring[(n+1)%6],b])
    counts = defaultdict(int)
    for t in tets:
        for face in ((t[0],t[1],t[2]),(t[0],t[1],t[3]),
                     (t[0],t[2],t[3]),(t[1],t[2],t[3])):
            counts[tuple(sorted(face))] += 1
    return xyz, np.array(tets,dtype=int), np.array([f for f,c in counts.items() if c==1])


def material(young, poisson):
    mu = young/(2*(1+poisson))
    lam = young*poisson/((1+poisson)*(1-2*poisson))
    d = np.zeros((6,6))
    d[:3,:3] = lam
    d[np.arange(3),np.arange(3)] += 2*mu
    d[3:,3:] = np.eye(3)*mu
    return d


def element(x, young, poisson):
    a = np.column_stack((np.ones(4),x))
    volume = abs(np.linalg.det(a))/6
    grad = np.linalg.inv(a)[1:,:].T
    b = np.zeros((6,12))
    for i,(dx,dy,dz) in enumerate(grad):
        b[:,3*i:3*i+3] = [[dx,0,0],[0,dy,0],[0,0,dz],
                           [dy,dx,0],[0,dz,dy],[dz,0,dx]]
    return volume*(b.T@material(young,poisson)@b), b, volume


def solve(params):
    start = time.perf_counter()
    p = validate(params)
    xyz,tets,faces = mesh(*(p[k] for k in ('width','height','thickness','nx','ny','nz')))
    count = len(xyz)
    rows,cols,values,operators,volumes = [],[],[],[],[]
    f = np.zeros(count*3)
    for t in tets:
        ke,b,v = element(xyz[t],p['young'],p['poisson'])
        dofs = (t[:,None]*3+np.arange(3)).ravel()
        rows.extend(np.repeat(dofs,12)); cols.extend(np.tile(dofs,12)); values.extend(ke.ravel())
        operators.append(b); volumes.append(v)
        if p['gravity']:
            f[t*3+1] -= p['density']*9.81*v/4
    # Uniform traction on top; integrate each linear triangle exactly.
    top_faces = [face for face in faces if np.allclose(xyz[face,1],p['height'],rtol=0,atol=1e-10)]
    traction = np.array(p['force'])/(p['width']*p['thickness'])
    for face in top_faces:
        a,b,c = xyz[face]
        area = np.linalg.norm(np.cross(b-a,c-a))/2
        for node in face:
            f[node*3:node*3+3] += traction*area/3
    k = coo_matrix((values,(rows,cols)),shape=(3*count,3*count)).tocsr()
    fixed_nodes = np.flatnonzero(xyz[:,1]==0)
    fixed = (fixed_nodes[:,None]*3+np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(3*count),fixed)
    u = np.zeros(3*count)
    with warnings.catch_warnings():
        warnings.simplefilter('error',MatrixRankWarning)
        try:
            u[free] = spsolve(k[free][:,free],f[free])
        except MatrixRankWarning as exc:
            raise ValueError('Tekil sistem; boyutları ve malzemeyi kontrol edin.') from exc
    if not np.isfinite(u).all():
        raise ValueError('Çözüm sonlu değil; girdi ölçeklerini kontrol edin.')
    residual = k@u-f
    reaction = np.zeros_like(f)
    reaction[fixed] = residual[fixed]
    loads = f.reshape(-1,3)
    reactions = reaction.reshape(-1,3)
    total_force = loads.sum(axis=0)
    total_reaction = reactions.sum(axis=0)
    denom = max(np.linalg.norm(loads,axis=1).sum(),1e-12)
    balance = np.linalg.norm(total_force+total_reaction)/denom
    free_residual = np.linalg.norm(residual[free])/max(np.linalg.norm(f),1e-12)
    if free_residual > 1e-5 or balance > 1e-5:
        raise ValueError('Sayısal denge hatası yüksek; farklı bir ağ/boyut deneyin.')
    d = material(p['young'],p['poisson'])
    stresses = np.array([d@b@u[(t[:,None]*3+np.arange(3)).ravel()]
                         for t,b in zip(tets,operators)])
    sxx,syy,szz,sxy,syz,sxz = stresses.T
    vm = np.sqrt(.5*((sxx-syy)**2+(syy-szz)**2+(szz-sxx)**2)+3*(sxy**2+syz**2+sxz**2))
    nodal_vm = np.zeros(count); weights = np.zeros(count)
    for t,v,s in zip(tets,volumes,vm):
        nodal_vm[t] += v*s; weights[t] += v
    nodal_vm /= weights
    disp = u.reshape(-1,3)
    norm = np.linalg.norm(disp,axis=1)
    if not all(np.isfinite(v).all() for v in (stresses,vm,nodal_vm,norm,reactions)):
        raise ValueError('Sonuçlarda sonlu olmayan değer var; boyutları ve malzemeyi kontrol edin.')
    notes = ['Alt yüzey: ux=uy=uz=0. Üst yüzey: üniform yayılı toplam kuvvet.',
             'C3D4 doğrusal tetra: özellikle ince eleman eğilmesinde ağ yakınsaması gerekir.',
             'Renkler yapı güvenliği veya çatlak tahmini değildir.',
             'Gerilme görünümü hacim ağırlıklı düğüm ortalamasıdır.']
    if norm.max()/min(p['width'],p['height'],p['thickness']) > .01:
        notes.append('Yer değiştirme/boyut oranı %1 üstünde; küçük şekil değiştirme varsayımını inceleyin.')
    return dict(version='0.1.0', solver='VideoFEM linear 3D tetra4', inputs=p,
                input_sha256=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest(),
                created_at=datetime.now(timezone.utc).isoformat(), nodes=xyz.tolist(),
                tetrahedra=tets.tolist(),surface_triangles=faces.tolist(),
                displacement=disp.tolist(),displacement_magnitude=norm.tolist(),
                von_mises_nodal=nodal_vm.tolist(),stress_element_Pa=stresses.tolist(),
                von_mises_element_Pa=vm.tolist(),max_displacement_m=float(norm.max()),
                max_von_mises_Pa=float(vm.max()),applied_force=total_force.tolist(),
                reaction_force=total_reaction.tolist(),force_balance_relative=float(balance),
                free_residual_relative=float(free_residual),
                moment_balance_absolute_Nm=float(np.linalg.norm(np.cross(xyz,loads+reactions).sum(axis=0))),
                volume_m3=float(sum(volumes)),node_count=count,element_count=len(tets),
                elapsed_seconds=time.perf_counter()-start,notes=notes)
