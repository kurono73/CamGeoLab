"""Cached mesh reconstruction in a separate environment; never imports bpy."""
import json,os,subprocess,sys,time,uuid,venv,sysconfig
from pathlib import Path
import numpy as np
try:
    from .core import write_json
    from .runtime_support import environment_python,setup_lock
except ImportError:
    from core import write_json
    from runtime_support import environment_python,setup_lock

MESH_SCHEMA=3
MESH_PACKAGES=('open3d==0.20.0','scikit-image==0.25.2')


def mesh_environment(job,status):
    """Layer new wheels over the model's read-only packages in an owned venv."""
    parent=Path(sys.prefix).resolve()
    if parent==Path(sys.base_prefix).resolve():
        raise ValueError('Mesh reconstruction requires a dedicated depth environment')
    root=parent.with_name(parent.name+'-mesh')
    expected=dict(schema=1,parent=str(parent),python=list(sys.version_info[:2]),packages=list(MESH_PACKAGES))
    marker=root/'mesh_build.json';owner=root/'mesh_owned.json';python=environment_python(root)
    env=os.environ.copy();env['PYTHONUTF8']='1'
    with setup_lock(root):
        if marker.is_file() and python.is_file() and json.loads(marker.read_text(encoding='utf-8'))==expected:return python
        if not job.get('allow_setup',True):raise ValueError('Install reconstruction packages before running')
        if not job.get('online',False):raise ValueError('Enable online access for mesh environment setup')
        if root.exists() and any(root.iterdir()) and not owner.is_file():
            raise ValueError('Mesh environment folder contains unrelated files; choose another depth runtime')
        if owner.is_file() and json.loads(owner.read_text(encoding='utf-8'))!=expected:
            raise ValueError('Mesh environment uses another interpreter; choose another depth runtime')
        root.mkdir(parents=True,exist_ok=True);write_json(owner,expected)
        status(job,'Preparing mesh environment',.01)
        venv.EnvBuilder(with_pip=True,symlinks=os.name!='nt').create(root)
        purelib=Path(subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True,encoding='utf-8',env=env).strip())
        # pip installs only into this new environment. Existing depth packages
        # remain outside its prefix and cannot be uninstalled by this pip.
        (purelib/'geocalib_depth_runtime.pth').write_text(sysconfig.get_path('purelib')+'\n',encoding='utf-8')
        subprocess.run([str(python),'-m','pip','--isolated','--disable-pip-version-check','--no-input',
                        'install',*MESH_PACKAGES],check=True,env=env)
        subprocess.run([str(python),'-c','import open3d,skimage,torch,cv2,scipy'],check=True,env=env)
        write_json(marker,expected)
    return python


def project_faces(vertices,triangles,depth,valid,ks,poses):
    """Select a visible, supported input image; store UVs per face corner."""
    import open3d as o3d
    h,w=depth.shape[1:];centers=vertices[triangles].mean(1)
    normals=np.cross(vertices[triangles[:,1]]-vertices[triangles[:,0]],vertices[triangles[:,2]]-vertices[triangles[:,0]])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    caster=o3d.t.geometry.RaycastingScene()
    caster.add_triangles(o3d.t.geometry.TriangleMesh(o3d.core.Tensor(vertices.astype(np.float32)),o3d.core.Tensor(triangles.astype(np.int64))))
    best=np.full(len(triangles),-np.inf);owners=np.full(len(triangles),-1,np.int32)
    for j,(k,e) in enumerate(zip(ks,poses)):
        inverse=np.linalg.inv(e);origin=inverse[:3,3]
        p=centers@e[:3,:3].T+e[:3,3];z=p[:,2]
        uv=p[:,:2]/np.maximum(z[:,None],1e-12)*np.array([k[0,0],k[1,1]])+k[:2,2]
        ids=np.flatnonzero((z>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h))
        if not len(ids):continue
        x=np.floor(uv[ids,0]).astype(int);y=np.floor(uv[ids,1]).astype(int)
        observed=depth[j,y,x];supported=valid[j,y,x]&(abs(observed-z[ids])<.2*observed)
        direction=centers[ids]-origin;distance=np.linalg.norm(direction,axis=1)
        direction/=np.maximum(distance[:,None],1e-12)
        rays=np.c_[np.broadcast_to(origin,direction.shape),direction].astype(np.float32)
        first=caster.cast_rays(o3d.core.Tensor(rays))['primitive_ids'].numpy()
        facing=abs(np.einsum('ij,ij->i',normals[ids],direction))
        # Visibility takes priority over distance. Depth support breaks ties
        # when a tiny face was visible only at an interior probe, not its centre.
        score=4*(first==ids)+2*supported+facing/(1+distance/np.maximum(np.median(distance),1e-10))
        chosen=score>best[ids];best[ids[chosen]]=score[chosen];owners[ids[chosen]]=j
    missing=owners<0
    if missing.any():
        # Faces crossing a frustum edge can have their centre outside every
        # image. Use the camera that sees most of their three vertices.
        counts=np.full(len(triangles),-1)
        for j,(k,e) in enumerate(zip(ks,poses)):
            ids=np.flatnonzero(missing);p=vertices[triangles[ids]]@e[:3,:3].T+e[:3,3]
            uv=p[...,:2]/np.maximum(p[...,2:],1e-12)*np.array([k[0,0],k[1,1]])+k[:2,2]
            inside=(p[...,2]>0)&(uv[...,0]>=0)&(uv[...,0]<w)&(uv[...,1]>=0)&(uv[...,1]<h)
            score=inside.sum(1);chosen=score>counts[ids]
            owners[ids[chosen]]=j;counts[ids[chosen]]=score[chosen]
    loop_uv=np.empty((len(triangles),3,2),np.float32)
    for j,(k,e) in enumerate(zip(ks,poses)):
        ids=np.flatnonzero(owners==j);p=vertices[triangles[ids]]@e[:3,:3].T+e[:3,3]
        if (p[...,2]<=0).any():raise ValueError('A projection face crosses behind its source camera')
        uv=p[...,:2]/p[...,2:]*np.array([k[0,0],k[1,1]])+k[:2,2]
        loop_uv[ids]=uv/np.array([w,h]);loop_uv[ids,:,1]=1-loop_uv[ids,:,1]
    return owners,loop_uv,dict(projection_fallback_faces=int(missing.sum()))


def reconstruct(depth,valid,ks,poses,images,settings,progress=lambda message:None,depth_ready=None):
    import cv2,open3d as o3d
    try:
        from .scene_correspondence import image_correspondences,optimize
        from .scene_volume import extract
        from .scene_visibility import prune_fused
    except ImportError:
        from scene_correspondence import image_correspondences,optimize
        from scene_volume import extract
        from scene_visibility import prune_fused
    started=time.monotonic();report={}
    depth=np.asarray(depth,np.float32).copy();valid=np.asarray(valid,bool).copy()
    valid&=np.isfinite(depth)&(depth>0)
    if not valid.any():raise ValueError('No valid depth pixels')
    depth[~valid]=0
    if len(depth)>1 and settings.get('refine',True):
        progress('Matching images for depth refinement')
        matches,info=image_correspondences(images,depth,valid,ks,poses);report['image_matches']=info
        if matches is not None and len(matches['i'])>=12:
            progress('Refining depth from image correspondences')
            depth,report['image_refinement']=optimize(depth,valid,ks,poses,matches,joint=False,limit=.5)
        else:report['image_refinement']={'status':'Insufficient image correspondences; cached depth retained'}
    if depth_ready is not None:depth_ready(depth,valid)
    progress('Fusing a shared volume')
    import torch
    try:
        from .runtime_support import select_device
    except ImportError:
        from runtime_support import select_device
    device,warning=select_device(torch,settings.get('device','AUTO'))
    if warning:report['warning']=warning
    vertices,triangles,report['volume']=extract(depth,valid,ks,poses,resolution=settings['resolution'],band=.1,soft=True,device=device,
        completion=True,sigma=1.,projective_support=True,support_margin=1,depth_nearest=True,free_space_reject=True,progress=progress)
    progress('Simplifying the fused mesh')
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(triangles))
    mesh=mesh.filter_smooth_taubin(number_of_iterations=3)
    if len(triangles)>settings['triangles']:mesh=mesh.simplify_quadric_decimation(settings['triangles'])
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_unreferenced_vertices()
    if len(mesh.vertices)>1_000_000:
        mesh=mesh.simplify_quadric_decimation(min(settings['triangles'],1_000_000//3))
        mesh.remove_unreferenced_vertices();report['vertex_limited']=True
    vertices=np.asarray(mesh.vertices).copy();triangles=np.asarray(mesh.triangles).copy()
    _,indices=np.unique(np.sort(triangles,axis=1),axis=0,return_index=True);triangles=triangles[np.sort(indices)]
    before=len(triangles)
    if settings.get('cleanup',True):
        progress('Removing surfaces hidden from all input cameras')
        vertices,triangles,report['visibility']=prune_fused(vertices,triangles,ks,poses,depth.shape[1:],include_native=True)
    if not len(triangles):raise ValueError('No mesh faces; check the mask and depth edge limit')
    progress('Selecting projection images')
    owners,loop_uv,projection=project_faces(vertices,triangles,depth,valid,ks,poses)
    report.update(projection,method='VOLUME',source_faces=before,duplicate_faces=before-len(triangles),
                  retained_faces=len(triangles),seconds=time.monotonic()-started)
    return vertices,triangles,owners,loop_uv,report


def grid_with_cleanup(depth,valid,ks,poses,reference,settings,mask=None,mask_intrinsics=None):
    try:
        from .scene_surfaces import surface_mesh
        from .scene_visibility import prune_fused
    except ImportError:
        from scene_surfaces import surface_mesh
        from scene_visibility import prune_fused
    v,uv,faces,owners,report=surface_mesh(depth,valid,ks,poses,reference,settings['step'],1.,settings['edge_limit'],
                                       settings['tolerance'],mask,mask_intrinsics)
    if not len(faces):raise ValueError('No mesh faces; check the mask and depth edge limit')
    centers=np.array([v[f].mean(0) for f in faces]);offset=len(v)
    parents=np.repeat(np.arange(len(faces)),[len(f) for f in faces])
    triangles=np.array([[f[i],f[(i+1)%len(f)],offset+j] for j,f in enumerate(faces) for i in range(len(f))],np.int32)
    proxy=np.concatenate([v,centers]);inverse=np.linalg.inv(poses[reference])
    world=proxy@inverse[:3,:3].T+inverse[:3,3]
    visible,info=prune_fused(world,triangles,ks,poses,depth.shape[1:],include_native=True,return_mask=True)
    keep=np.unique(parents[visible]);removed=len(faces)-len(keep)
    # Keep whole original polygons if ANY part is visible. Grid topology,
    # vertex positions and UVs survive; proxy triangles are never exported.
    retained=[faces[i] for i in keep]
    used=np.unique(np.concatenate(retained));remap=np.full(len(v),-1,np.int32);remap[used]=np.arange(len(used))
    retained=[remap[f] for f in retained]
    report.update(method='GRID',visibility=info,visibility_removed=removed,
                  retained_faces=len(retained),duplicate_faces=report['duplicate_faces']+removed)
    return v[used],uv[used],retained,owners[keep],report


def run(job,status):
    output=job['settings'].get('output','MESH')
    if not job.get('mesh_child') and output!='POINTS':
        python=mesh_environment(job,status)
        folder=Path(job['output']).parent;child=dict(job,mesh_child=True)
        path=folder/'mesh_job.json';write_json(path,child)
        # The child writes a useful error to the same output JSON. Preserve it
        # instead of replacing it with CalledProcessError's command string.
        Path(job['output']).unlink(missing_ok=True)
        completed=subprocess.run([str(python),str(Path(__file__).with_name('scene_worker.py')),str(path)],env=dict(os.environ,PYTHONUTF8='1'))
        if completed.returncode:
            try:error=json.loads(Path(job['output']).read_text(encoding='utf-8')).get('error')
            except (OSError,ValueError):error=None
            raise ValueError(error or f'Mesh worker exited with code {completed.returncode}; open the last log')
        return
    import cv2
    base=job['base'];settings=job['settings']
    with np.load(base['surfaces'],allow_pickle=False) as a:
        depth,valid,ks,poses=[a[k].copy() for k in ('depth','valid','intrinsics','extrinsics')]
    images=[cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR) for p in base['surface_textures']]
    if any(im is None or im.shape[:2]!=depth.shape[1:] for im in images):raise ValueError('Projection texture does not match cached depth')
    mask=None
    if job.get('mask'):
        with np.load(job['mask'],allow_pickle=False) as a:mask=a['mask']
    folder=Path(job['result_dir']);folder.mkdir(parents=True,exist_ok=True)
    point_report={}
    def save_points(d,good):
        from scene_points import point_arrays,srgb_to_linear
        colors=[srgb_to_linear(im[...,::-1]/255) for im in images]
        arrays=point_arrays(d,good,ks,poses,colors,base['target_view'],settings['point_step'],settings['point_size'],mask,base['intrinsics'],report=point_report)
        path=folder/(uuid.uuid4().hex+'-points.npz');np.savez_compressed(path,**arrays)
        return str(path)
    if output=='POINTS':
        info={}
        if settings.get('refine',True):
            from scene_correspondence import image_correspondences,optimize
            status(job,'Matching images for depth refinement',.2)
            matches,info['matches']=image_correspondences(images,depth,valid,ks,poses)
            if matches is not None and len(matches['i'])>=12:depth,info['refinement']=optimize(depth,valid,ks,poses,matches,joint=False,limit=.5)
        status(job,'Creating point cloud',.8)
        path=save_points(depth,valid)
        info['point_sampling']=dict(point_report)
        write_json(job['output'],dict(key=job['key'],schema=MESH_SCHEMA,points=path,report=info))
        status(job,'Point cloud ready',1);return
    if settings.get('method')=='GRID':
        mask=None
        if job.get('mask'):
            with np.load(job['mask'],allow_pickle=False) as a:mask=a['mask']
        status(job,'Removing surfaces hidden from all input cameras',.4)
        v,uv,faces,owners,report=grid_with_cleanup(depth,valid,ks,poses,base['target_view'],settings,mask,base['intrinsics'])
        folder=Path(job['result_dir']);folder.mkdir(parents=True,exist_ok=True)
        path=folder/(uuid.uuid4().hex+'-grid.npz')
        np.savez_compressed(path,vertices=v,uv=uv,face_sizes=np.array([len(f) for f in faces]),face_indices=np.concatenate(faces),face_views=owners)
        document=dict(key=job['key'],schema=MESH_SCHEMA,mesh=str(path),report=report)
        if output=='BOTH':
            document['points']=save_points(depth,valid)
            report['point_sampling']=dict(point_report)
        write_json(job['output'],document)
        status(job,'Mesh ready',1);return
    point_path=[]
    callback=(lambda d,good:point_path.append(save_points(d,good))) if output=='BOTH' else None
    v,t,owners,uv,report=reconstruct(depth,valid,ks,poses,images,settings,lambda message:status(job,message,.5),depth_ready=callback)
    if point_path:report['point_sampling']=dict(point_report)
    # Convert world coordinates to the same reference-CV space as the grid mode.
    ref=poses[base['target_view']];v=v@ref[:3,:3].T+ref[:3,3]
    if job.get('mask'):
        with np.load(job['mask'],allow_pickle=False) as a:mask=a['mask']
        fx,fy,cx,cy=base['intrinsics'];samples=np.concatenate([v[t],v[t].mean(1)[:,None]],axis=1)
        z=samples[...,2];x=samples[...,0]/np.maximum(z,1e-12)*fx+cx;y=samples[...,1]/np.maximum(z,1e-12)*fy+cy
        inside=(z>0)&(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
        kept=np.zeros(inside.shape,bool);ids=np.nonzero(inside)
        kept[ids]=mask[np.floor(y[ids]).astype(int),np.floor(x[ids]).astype(int)]
        use=kept.all(1);t,owners,uv=t[use],owners[use],uv[use]
        report.update(mask_removed=int((~use).sum()),retained_faces=len(t))
    if not len(t):raise ValueError('No mesh faces; check the mask and depth edge limit')
    used=np.unique(t);remap=np.full(len(v),-1,np.int32);remap[used]=np.arange(len(used))
    v=v[used];t=remap[t]
    folder=Path(job['result_dir']);folder.mkdir(parents=True,exist_ok=True)
    path=folder/(uuid.uuid4().hex+'-mesh.npz')
    np.savez_compressed(path,vertices=v,triangles=t,face_views=owners,loop_uv=uv)
    document=dict(key=job['key'],schema=MESH_SCHEMA,mesh=str(path),report=report)
    if point_path:document['points']=point_path[0]
    write_json(job['output'],document);status(job,'Mesh ready',1)
